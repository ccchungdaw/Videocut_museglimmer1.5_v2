"""Zero-dependency local Studio Web UI server for Videocut_museglimmer1.5_v2."""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from check_env import run_check
from videocut.config import DEFAULT_MAX_CHARS_PER_LINE, EditPaths, build_paths, load_dotenv
from videocut.edit_decision import save_edl_and_markdown
from videocut.pipeline import approve_preview, render_stage, resolve_input_paths, run_preview_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
UI_INDEX = PROJECT_ROOT / "ui" / "index.html"

_STATE_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_ACTIVE_EDIT_DIRS: set[Path] = set()


def _register_edit_dir(edit_dir: Path) -> None:
    with _STATE_LOCK:
        _ACTIVE_EDIT_DIRS.add(edit_dir.resolve())


def _is_allowed_media(path: Path) -> bool:
    resolved = path.resolve()
    with _STATE_LOCK:
        allowed_roots = list(_ACTIVE_EDIT_DIRS)
    return any(resolved == root or root in resolved.parents for root in allowed_roots)


def _create_job(kind: str, label: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    with _STATE_LOCK:
        _JOBS[job_id] = {
            "id": job_id,
            "kind": kind,
            "label": label,
            "status": "running",
            "started_at": time.time(),
            "finished_at": None,
            "logs": [f"[{kind}] 已啟動：{label}"],
            "result": None,
            "error": None,
        }
    return job_id


def _update_job(job_id: str, **kwargs: Any) -> None:
    with _STATE_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        log_msg = kwargs.pop("log", None)
        if log_msg:
            job["logs"].append(str(log_msg))
        job.update(kwargs)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _collect_state(paths: EditPaths) -> dict[str, Any]:
    _register_edit_dir(paths.edit_dir)
    transcript = _read_json_if_exists(paths.transcript_json)
    edl = _read_json_if_exists(paths.edl_json)
    approval = _read_json_if_exists(paths.approval_file)

    qa_reports: dict[str, Any] = {}
    if paths.qa_dir.is_dir():
        for rp in sorted(paths.qa_dir.glob("*_report.json")):
            key = rp.stem.replace("_report", "")
            data = _read_json_if_exists(rp)
            if data:
                qa_reports[key] = data

    videos: list[dict[str, str]] = []
    for name in (
        "preview.mp4",
        "preview_portrait.mp4",
        "preview_landscape.mp4",
        "final.mp4",
        "final_portrait.mp4",
        "final_landscape.mp4",
    ):
        fp = paths.edit_dir / name
        if fp.is_file():
            videos.append({"name": name, "path": str(fp.resolve())})

    return {
        "source_video": str(paths.source_video),
        "edit_dir": str(paths.edit_dir),
        "project_md": paths.project_md.read_text(encoding="utf-8") if paths.project_md.is_file() else "",
        "transcript": transcript,
        "edl": edl,
        "approval": approval,
        "qa_reports": qa_reports,
        "videos": videos,
    }


def _paths_from_payload(payload: dict[str, Any], allow_download: bool = False) -> EditPaths:
    video = str(payload.get("video", "")).strip()
    edit_dir_raw = str(payload.get("edit_dir", "")).strip() or None
    if not video and not edit_dir_raw:
        raise ValueError("請提供影片路徑 / YouTube URL 或 edit 目錄。")
    if allow_download and video:
        return resolve_input_paths(video, edit_dir_raw)
    if video:
        return build_paths(video, edit_dir_raw)
    # Only edit_dir provided
    ed = Path(edit_dir_raw).resolve()  # type: ignore[arg-type]
    return EditPaths(source_video=ed, edit_dir=ed)


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "VideocutStudio/0.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Keep terminal clean

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_media(self, file_path: Path) -> None:
        if not file_path.is_file():
            self._send_json({"error": "Media file not found."}, status=404)
            return
        if not _is_allowed_media(file_path):
            self._send_json({"error": "Access denied for this path."}, status=403)
            return

        total = file_path.stat().st_size
        ctype, _ = mimetypes.guess_type(str(file_path))
        ctype = ctype or "application/octet-stream"
        range_header = self.headers.get("Range")

        if range_header and range_header.startswith("bytes="):
            spec = range_header.replace("bytes=", "", 1).split(",", 1)[0].strip()
            start_s, end_s = spec.split("-", 1)
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else total - 1
            end = min(end, total - 1)
            if start > end or start >= total:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{total}")
                self.end_headers()
                return
            length = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with file_path.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(total))
        self.end_headers()
        with file_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                self.wfile.write(chunk)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path

        if route in ("/", "/index.html"):
            if not UI_INDEX.is_file():
                self._send_json({"error": "ui/index.html not found."}, status=404)
                return
            raw = UI_INDEX.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if route == "/api/env":
            self._send_json(run_check())
            return

        if route.startswith("/api/jobs/"):
            job_id = route.rsplit("/", 1)[-1]
            with _STATE_LOCK:
                job = _JOBS.get(job_id)
            if not job:
                self._send_json({"error": "Job not found."}, status=404)
                return
            self._send_json(job)
            return

        if route == "/api/media":
            qs = parse_qs(parsed.query)
            raw_path = (qs.get("path") or [""])[0]
            if not raw_path:
                self._send_json({"error": "Missing path parameter."}, status=400)
                return
            self._serve_media(Path(raw_path))
            return

        self._send_json({"error": "Not found."}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        route = urlparse(self.path).path
        try:
            payload = self._read_json_body()
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON payload: {exc}"}, status=400)
            return

        try:
            if route == "/api/project/load":
                paths = _paths_from_payload(payload, allow_download=False)
                self._send_json(_collect_state(paths))
                return

            if route == "/api/edl/save":
                paths = _paths_from_payload(payload, allow_download=False)
                edl = payload.get("edl")
                if not isinstance(edl, dict) or not isinstance(edl.get("segments"), list):
                    self._send_json({"error": "EDL must be an object containing a segments list."}, status=400)
                    return
                save_edl_and_markdown(edl, paths.edl_json, paths.corrected_transcript_md)
                self._send_json({"saved": True, "state": _collect_state(paths)})
                return

            if route == "/api/approve":
                paths = _paths_from_payload(payload, allow_download=False)
                note = str(payload.get("note", "Approved via Videocut Studio UI"))
                approve_preview(paths, note=note)
                self._send_json({"approved": True, "state": _collect_state(paths)})
                return

            if route == "/api/run-preview":
                video = str(payload.get("video", "")).strip()
                if not video:
                    self._send_json({"error": "請輸入本機影片路徑或 YouTube URL。"}, status=400)
                    return
                job_id = _create_job("run-preview", video)

                def _worker() -> None:
                    try:
                        tr_raw = str(payload.get("transcript", "")).strip()
                        tr_path = Path(tr_raw) if tr_raw else None
                        summary = run_preview_pipeline(
                            source_video=video,
                            edit_dir=str(payload.get("edit_dir", "")).strip() or None,
                            aspect=str(payload.get("aspect", "portrait")),
                            provider=str(payload.get("provider", "whisper")),
                            transcript_file=tr_path,
                            whisper_model=str(payload.get("whisper_model", "small")),
                            google_model=str(payload.get("google_model", "gemini-transcribe-1")),
                            language=str(payload.get("language", "zh")),
                            allow_upload=bool(payload.get("allow_upload", False)),
                            use_ollama=bool(payload.get("use_ollama", True)),
                            max_chars=int(payload.get("max_chars", DEFAULT_MAX_CHARS_PER_LINE)),
                        )
                        paths = build_paths(summary["source_video"], summary["edit_dir"])
                        state = _collect_state(paths)
                        _update_job(
                            job_id,
                            status="done",
                            finished_at=time.time(),
                            result={"summary": summary, "state": state},
                            log="預覽渲染與 QA 檢查完成。",
                        )
                    except Exception as exc:
                        _update_job(
                            job_id,
                            status="error",
                            finished_at=time.time(),
                            error=str(exc),
                            log=f"錯誤：{exc}",
                        )

                threading.Thread(target=_worker, daemon=True).start()
                self._send_json({"job_id": job_id}, status=202)
                return

            if route in ("/api/render-preview", "/api/render-final"):
                stage = "preview" if route.endswith("preview") else "final"
                paths = _paths_from_payload(payload, allow_download=False)
                _register_edit_dir(paths.edit_dir)
                aspect = str(payload.get("aspect", "portrait"))
                max_chars = int(payload.get("max_chars", DEFAULT_MAX_CHARS_PER_LINE))
                job_id = _create_job(f"render-{stage}", f"{paths.source_video.name} ({aspect})")

                def _render_worker() -> None:
                    try:
                        qa = render_stage(
                            paths,
                            stage=stage,
                            aspect=aspect,
                            max_chars=max_chars,
                        )
                        state = _collect_state(paths)
                        _update_job(
                            job_id,
                            status="done",
                            finished_at=time.time(),
                            result={"qa": qa, "state": state},
                            log=f"{stage} 輸出完成（QA: {'PASS' if qa.get('passed') else 'FAIL'}）。",
                        )
                    except Exception as exc:
                        _update_job(
                            job_id,
                            status="error",
                            finished_at=time.time(),
                            error=str(exc),
                            log=f"錯誤：{exc}",
                        )

                threading.Thread(target=_render_worker, daemon=True).start()
                self._send_json({"job_id": job_id}, status=202)
                return

            self._send_json({"error": "Not found."}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    load_dotenv()
    return ThreadingHTTPServer((host, port), StudioHandler)


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the Videocut Studio local Web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically.")
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"Videocut Studio running at {url}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Videocut Studio.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

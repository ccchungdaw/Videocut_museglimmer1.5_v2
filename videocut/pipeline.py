"""End-to-end orchestration for init, transcribe, decide, preview, approve, and final."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .captions import build_timeline_captions, write_ass, write_srt
from .config import (
    ASPECT_PRESETS,
    DEFAULT_FONT_NAME,
    DEFAULT_MAX_CHARS_PER_LINE,
    EditPaths,
    build_paths,
    expand_aspects,
)
from .edit_decision import build_edl, save_edl_and_markdown
from .probe import probe_media, sha256_prefix
from .qa import run_qa
from .render import render_from_edl
from .transcribe import (
    load_transcript_file,
    save_transcript,
    transcribe_with_elevenlabs,
    transcribe_with_faster_whisper,
    transcribe_with_google,
)
from .youtube import download_youtube_video, is_youtube_url


def resolve_input_paths(video_or_url: str | Path, edit_dir: str | Path | None = None) -> EditPaths:
    """Accept either a local file path or a YouTube URL (downloaded into edit/downloads/)."""
    raw = str(video_or_url).strip()
    if is_youtube_url(raw):
        target_edit = Path(edit_dir).resolve() if edit_dir else (Path.cwd() / "edit").resolve()
        downloaded = download_youtube_video(raw, target_edit / "downloads")
        return EditPaths(source_video=downloaded, edit_dir=target_edit)
    return build_paths(raw, edit_dir)


def init_project(paths: EditPaths, aspect: str = "portrait") -> dict:
    if not paths.source_video.exists():
        raise FileNotFoundError(f"Source video not found: {paths.source_video}")
    paths.ensure_dirs()
    info = probe_media(paths.source_video)
    fingerprint = sha256_prefix(paths.source_video)

    md = "\n".join(
        [
            "# 剪輯專案設定（Project）",
            "",
            f"- 原始影片：`{paths.source_video.name}`",
            f"- SHA-256 前 16 碼：`{fingerprint}`",
            f"- 解析度：{info['width']}x{info['height']}（{info['fps']} fps）",
            f"- 時長：{info['duration_sec']}s",
            f"- 音訊軌：{'有' if info['has_audio'] else '無'}",
            f"- 輸出比例預設：`{aspect}`",
            "- 原檔原則：唯讀保護，所有產物僅寫入 `edit/`。",
            "",
        ]
    )
    paths.project_md.write_text(md, encoding="utf-8")
    return {"probe": info, "sha256_prefix": fingerprint}


def run_transcribe_step(
    paths: EditPaths,
    provider: str = "whisper",
    transcript_file: Path | None = None,
    whisper_model: str = "small",
    google_model: str = "gemini-2.5-flash",
    language: str = "zh",
    allow_upload: bool = False,
) -> dict:
    paths.ensure_dirs()
    if transcript_file is not None:
        transcript = load_transcript_file(transcript_file)
    elif provider == "whisper":
        transcript = transcribe_with_faster_whisper(
            paths.source_video, model_size=whisper_model, language=language
        )
    elif provider == "google":
        google_lang = "zh-TW" if language == "zh" else language
        transcript = transcribe_with_google(
            paths.source_video,
            allow_upload=allow_upload,
            model=google_model,
            language=google_lang,
        )
    elif provider == "elevenlabs":
        transcript = transcribe_with_elevenlabs(
            paths.source_video, allow_upload=allow_upload, language_code="zho" if language.startswith("zh") else language
        )
    else:
        raise ValueError(f"Unknown transcription provider: {provider}")

    save_transcript(transcript, paths.transcript_json)
    return transcript


def run_decide_step(
    paths: EditPaths,
    use_ollama: bool = True,
    ollama_url: str | None = None,
    ollama_model: str | None = None,
) -> dict:
    transcript = json.loads(paths.transcript_json.read_text(encoding="utf-8"))
    edl = build_edl(transcript, use_ollama=use_ollama, base_url=ollama_url, model=ollama_model)
    save_edl_and_markdown(edl, paths.edl_json, paths.corrected_transcript_md)
    return edl


def _render_single_aspect(
    paths: EditPaths,
    stage: str,
    aspect: str,
    multi: bool,
    max_chars: int,
    font_name: str,
) -> dict:
    info = probe_media(paths.source_video)
    edl = json.loads(paths.edl_json.read_text(encoding="utf-8"))
    resolution = ASPECT_PRESETS[aspect][stage]

    captions = build_timeline_captions(edl, max_chars=max_chars)
    write_srt(captions, paths.master_srt)
    ass_path = paths.stage_ass_path(aspect, multi=multi)
    write_ass(captions, ass_path, play_res=resolution, font_name=font_name)

    out_video = paths.stage_video_path(stage, aspect, multi=multi)
    render_from_edl(
        source_video=paths.source_video,
        edl=edl,
        clips_dir=paths.clips_dir / aspect if multi else paths.clips_dir,
        out_video=out_video,
        resolution=resolution,
        ass_path=ass_path,
        has_audio=info["has_audio"],
    )
    qa_label = f"{stage}_{aspect}" if multi else stage
    return run_qa(
        video_path=out_video,
        qa_dir=paths.qa_dir,
        expected_resolution=resolution,
        expect_audio=info["has_audio"],
        label=qa_label,
    )


def render_stage(
    paths: EditPaths,
    stage: str = "preview",
    aspect: str = "portrait",
    max_chars: int = DEFAULT_MAX_CHARS_PER_LINE,
    font_name: str = DEFAULT_FONT_NAME,
    require_approval: bool = True,
) -> dict:
    aspects = expand_aspects(aspect)
    if stage not in ("preview", "final"):
        raise ValueError(f"Unsupported render stage: {stage}")

    if stage == "final" and require_approval and not paths.approval_file.exists():
        raise PermissionError(
            "Final render requires preview approval first. Run `python cli.py approve ...` after checking preview video(s)."
        )

    multi = len(aspects) > 1
    if not multi:
        return _render_single_aspect(paths, stage, aspects[0], False, max_chars, font_name)

    reports = {}
    for asp in aspects:
        reports[asp] = _render_single_aspect(paths, stage, asp, True, max_chars, font_name)
    return {
        "stage": stage,
        "aspect": "both",
        "passed": all(r["passed"] for r in reports.values()),
        "reports": reports,
    }


def approve_preview(paths: EditPaths, note: str = "Approved by user") -> Path:
    candidates = [paths.preview_mp4, paths.edit_dir / "preview_portrait.mp4", paths.edit_dir / "preview_landscape.mp4"]
    existing = [str(p) for p in candidates if p.exists()]
    if not existing:
        raise FileNotFoundError(f"No preview video found in: {paths.edit_dir}")
    payload = {
        "approved_at": datetime.now(timezone.utc).isoformat(),
        "preview_videos": existing,
        "note": note,
    }
    paths.approval_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths.approval_file


def run_preview_pipeline(
    source_video: str | Path,
    edit_dir: str | Path | None = None,
    aspect: str = "portrait",
    provider: str = "whisper",
    transcript_file: Path | None = None,
    whisper_model: str = "small",
    google_model: str = "gemini-2.5-flash",
    language: str = "zh",
    allow_upload: bool = False,
    use_ollama: bool = True,
    ollama_url: str | None = None,
    ollama_model: str | None = None,
    max_chars: int = DEFAULT_MAX_CHARS_PER_LINE,
    font_name: str = DEFAULT_FONT_NAME,
) -> dict:
    paths = resolve_input_paths(source_video, edit_dir)
    init_info = init_project(paths, aspect=aspect)
    transcript = run_transcribe_step(
        paths,
        provider=provider,
        transcript_file=transcript_file,
        whisper_model=whisper_model,
        google_model=google_model,
        language=language,
        allow_upload=allow_upload,
    )
    edl = run_decide_step(
        paths,
        use_ollama=use_ollama,
        ollama_url=ollama_url,
        ollama_model=ollama_model,
    )
    qa_report = render_stage(
        paths,
        stage="preview",
        aspect=aspect,
        max_chars=max_chars,
        font_name=font_name,
    )
    return {
        "source_video": str(paths.source_video),
        "edit_dir": str(paths.edit_dir),
        "source_sha256_prefix": init_info["sha256_prefix"],
        "transcript_segments": len(transcript["segments"]),
        "edl_provider": edl["decision_provider"],
        "edl_kept": len(edl["segments"]),
        "edl_removed": len(edl["removed_ids"]),
        "qa": qa_report,
    }

"""End-to-end smoke tests using a synthetic FFmpeg test video."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

import requests

from ui_server import _register_edit_dir, create_server

from videocut.captions import build_timeline_captions
from videocut.config import build_paths, load_dotenv
from videocut.edit_decision import _extract_json_object, _rule_based_edl
from videocut.pipeline import approve_preview, render_stage, run_preview_pipeline
from videocut.probe import sha256_prefix
from videocut.transcribe import _parse_gemini_json, transcribe_with_google
from videocut.youtube import is_youtube_url


def _generate_synthetic_video(out_path: Path, duration_sec: int = 6) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration_sec}:size=1280x720:rate=30",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration_sec}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8")
    return out_path


class VideocutSmokeTests(unittest.TestCase):
    def test_caption_max_chars(self) -> None:
        edl = {
            "segments": [
                {"id": 1, "start": 0.0, "end": 4.0, "text": "今天教你用AI自動剪短影音，超級省時間！", "zoom": True}
            ]
        }
        caps = build_timeline_captions(edl, max_chars=8)
        self.assertGreaterEqual(len(caps), 2)
        for c in caps:
            self.assertLessEqual(len(c["text"]), 8)

    def test_extract_json_strips_reasoning(self) -> None:
        raw = '<reasoning>thinking...</reasoning>\n```json\n{"summary":"ok","notes":[],"segments":[{"id":1,"role":"hook","zoom":true,"reason":"strong"}]}\n```'
        parsed = _extract_json_object(raw)
        self.assertEqual(parsed["summary"], "ok")
        self.assertEqual(parsed["segments"][0]["id"], 1)

    def test_rule_based_removes_filler_only(self) -> None:
        segs = [
            {"id": 1, "start": 0.0, "end": 0.8, "text": "嗯啊"},
            {"id": 2, "start": 0.8, "end": 3.0, "text": "這是主要內容。"},
        ]
        edl = _rule_based_edl(segs, "test")
        self.assertEqual(edl["removed_ids"], [1])
        self.assertEqual([s["id"] for s in edl["segments"]], [2])

    def test_full_pipeline_preview_approve_final(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _generate_synthetic_video(root / "sample.mp4", duration_sec=6)
            before_hash = sha256_prefix(src)

            tr_path = root / "sample.json"
            tr_path.write_text(
                json.dumps(
                    {
                        "provider": "test-fixture",
                        "language": "zh",
                        "segments": [
                            {"id": 1, "start": 0.0, "end": 1.0, "text": "嗯"},
                            {"id": 2, "start": 1.0, "end": 3.5, "text": "今天測試自動剪片流程，非常順暢。"},
                            {"id": 3, "start": 3.5, "end": 5.8, "text": "第二步加上單行字幕與淡入淡出。"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            edit_dir = root / "edit"
            summary = run_preview_pipeline(
                source_video=src,
                edit_dir=edit_dir,
                aspect="portrait",
                transcript_file=tr_path,
                use_ollama=False,
            )
            self.assertTrue(summary["qa"]["passed"])
            self.assertEqual(summary["qa"]["actual_resolution"], [720, 1280])
            self.assertEqual(summary["edl_removed"], 1)

            paths = build_paths(src, edit_dir)
            # Final render must refuse before approval
            with self.assertRaises(PermissionError):
                render_stage(paths, stage="final", aspect="portrait")

            approve_preview(paths, note="Smoke test approval")
            final_qa = render_stage(paths, stage="final", aspect="portrait")
            self.assertTrue(final_qa["passed"])
            self.assertEqual(final_qa["actual_resolution"], [1080, 1920])
            self.assertTrue(paths.final_mp4.exists())
            self.assertTrue(paths.master_srt.exists())
            self.assertTrue(paths.captions_ass.exists())
            self.assertTrue((paths.qa_dir / "final_report.md").exists())

            # Source video must remain untouched
            self.assertEqual(sha256_prefix(src), before_hash)

    def test_youtube_url_detection(self) -> None:
        self.assertTrue(is_youtube_url("https://www.youtube.com/watch?v=qnLqVbmYtTY"))
        self.assertTrue(is_youtube_url("https://youtu.be/qnLqVbmYtTY"))
        self.assertFalse(is_youtube_url(r"D:\videos\sample.mp4"))
        self.assertFalse(is_youtube_url("https://example.com/watch?v=123"))

    def test_load_dotenv_respects_existing_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                '# comment\nTEST_VC_NEW="hello"\nTEST_VC_EXIST=from_file\nexport TEST_VC_EXP=ok\n',
                encoding="utf-8",
            )
            os.environ["TEST_VC_EXIST"] = "from_env"
            os.environ.pop("TEST_VC_NEW", None)
            os.environ.pop("TEST_VC_EXP", None)
            try:
                loaded = load_dotenv(env_file)
                self.assertEqual(loaded, 2)
                self.assertEqual(os.environ.get("TEST_VC_NEW"), "hello")
                self.assertEqual(os.environ.get("TEST_VC_EXP"), "ok")
                self.assertEqual(os.environ.get("TEST_VC_EXIST"), "from_env")
            finally:
                os.environ.pop("TEST_VC_NEW", None)
                os.environ.pop("TEST_VC_EXP", None)
                os.environ.pop("TEST_VC_EXIST", None)

    def test_google_transcribe_consent_and_json_parser(self) -> None:
        with self.assertRaises(PermissionError):
            transcribe_with_google(Path("dummy.mp4"), allow_upload=False)
        with self.assertRaises(PermissionError):
            transcribe_with_google(Path("dummy.mp4"), allow_upload=False, model="gemini-transcribe-1")
        parsed = _parse_gemini_json(
            '```json\n{"segments":[{"id":1,"start":0.0,"end":2.0,"text":"你好世界"}]}\n```'
        )
        self.assertEqual(parsed["segments"][0]["text"], "你好世界")

    def test_both_aspects_portrait_and_landscape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _generate_synthetic_video(root / "sample.mp4", duration_sec=4)
            tr_path = root / "sample.json"
            tr_path.write_text(
                json.dumps(
                    {
                        "provider": "test-fixture",
                        "language": "zh",
                        "segments": [
                            {"id": 1, "start": 0.0, "end": 3.5, "text": "測試直式與橫式雙比例輸出。"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            edit_dir = root / "edit"
            summary = run_preview_pipeline(
                source_video=src,
                edit_dir=edit_dir,
                aspect="both",
                transcript_file=tr_path,
                use_ollama=False,
            )
            self.assertTrue(summary["qa"]["passed"])
            self.assertEqual(summary["qa"]["reports"]["portrait"]["actual_resolution"], [720, 1280])
            self.assertEqual(summary["qa"]["reports"]["landscape"]["actual_resolution"], [1280, 720])

            paths = build_paths(src, edit_dir)
            approve_preview(paths, note="Both aspects approved")
            final = render_stage(paths, stage="final", aspect="both")
            self.assertTrue(final["passed"])
            self.assertEqual(final["reports"]["portrait"]["actual_resolution"], [1080, 1920])
            self.assertEqual(final["reports"]["landscape"]["actual_resolution"], [1920, 1080])
            self.assertTrue((edit_dir / "final_portrait.mp4").exists())
            self.assertTrue((edit_dir / "final_landscape.mp4").exists())

    def test_ui_server_index_env_and_range_media(self) -> None:
        server = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            r_index = requests.get(f"{base}/", timeout=5)
            self.assertEqual(r_index.status_code, 200)
            self.assertIn("Videocut Studio", r_index.text)

            r_env = requests.get(f"{base}/api/env", timeout=10)
            self.assertEqual(r_env.status_code, 200)
            env_json = r_env.json()
            self.assertIn("ollama", env_json)
            self.assertIn("google_api_key_configured", env_json)

            with tempfile.TemporaryDirectory() as tmp:
                edit_dir = Path(tmp) / "edit"
                edit_dir.mkdir()
                media = edit_dir / "sample.bin"
                media.write_bytes(b"0123456789abcdef")

                # Unregistered path must be denied
                r_deny = requests.get(f"{base}/api/media", params={"path": str(media)}, timeout=5)
                self.assertEqual(r_deny.status_code, 403)

                # Registered edit_dir allows HTTP Range streaming
                _register_edit_dir(edit_dir)
                r_range = requests.get(
                    f"{base}/api/media",
                    params={"path": str(media)},
                    headers={"Range": "bytes=2-5"},
                    timeout=5,
                )
                self.assertEqual(r_range.status_code, 206)
                self.assertEqual(r_range.content, b"2345")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()

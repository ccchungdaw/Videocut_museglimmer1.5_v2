"""Command-line entry point for Videocut_museglimmer1.5_v2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from videocut.config import DEFAULT_FONT_NAME, DEFAULT_MAX_CHARS_PER_LINE, load_dotenv
from videocut.pipeline import (
    approve_preview,
    init_project,
    render_stage,
    resolve_input_paths,
    run_decide_step,
    run_preview_pipeline,
    run_transcribe_step,
)


def _add_common_io(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "video",
        help="Path to the source video (read-only) OR a YouTube URL (downloaded to edit/downloads/).",
    )
    parser.add_argument("--edit-dir", default=None, help="Output directory (default: <video_dir>/edit).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="videocut",
        description="AI short-video auto-editing pipeline powered by Muse Glimmer 1.5 (Ollama) + FFmpeg.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Inspect source video and create edit/project.md.")
    _add_common_io(p_init)
    p_init.add_argument("--aspect", choices=["portrait", "landscape", "both"], default="portrait")

    p_tr = sub.add_parser("transcribe", help="Generate or import normalized transcript JSON.")
    _add_common_io(p_tr)
    p_tr.add_argument("--provider", choices=["whisper", "google", "elevenlabs"], default="whisper")
    p_tr.add_argument("--transcript", default=None, help="Import existing JSON/SRT transcript instead of STT.")
    p_tr.add_argument("--whisper-model", default="small")
    p_tr.add_argument("--google-model", default="gemini-2.5-flash")
    p_tr.add_argument("--language", default="zh")
    p_tr.add_argument(
        "--allow-upload",
        action="store_true",
        help="Explicit consent to upload media to Google API or ElevenLabs.",
    )

    p_dec = sub.add_parser("decide", help="Generate edl.json and corrected-transcript.md.")
    _add_common_io(p_dec)
    p_dec.add_argument("--no-ollama", action="store_true", help="Skip Ollama and use rule-based filtering.")
    p_dec.add_argument("--ollama-url", default=None)
    p_dec.add_argument("--ollama-model", default=None)

    p_prev = sub.add_parser("render-preview", help="Render 720p preview(s) with ASS captions and run QA.")
    _add_common_io(p_prev)
    p_prev.add_argument("--aspect", choices=["portrait", "landscape", "both"], default="portrait")
    p_prev.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS_PER_LINE)
    p_prev.add_argument("--font", default=DEFAULT_FONT_NAME)

    p_app = sub.add_parser("approve", help="Record explicit approval of preview video(s).")
    _add_common_io(p_app)
    p_app.add_argument("--note", default="Approved by user")

    p_fin = sub.add_parser("render-final", help="Render 1080p final video(s) (requires approval) and run QA.")
    _add_common_io(p_fin)
    p_fin.add_argument("--aspect", choices=["portrait", "landscape", "both"], default="portrait")
    p_fin.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS_PER_LINE)
    p_fin.add_argument("--font", default=DEFAULT_FONT_NAME)

    p_all = sub.add_parser("run-preview", help="Run init -> transcribe -> decide -> 720p preview + QA.")
    _add_common_io(p_all)
    p_all.add_argument("--aspect", choices=["portrait", "landscape", "both"], default="portrait")
    p_all.add_argument("--provider", choices=["whisper", "google", "elevenlabs"], default="whisper")
    p_all.add_argument("--transcript", default=None)
    p_all.add_argument("--whisper-model", default="small")
    p_all.add_argument("--google-model", default="gemini-2.5-flash")
    p_all.add_argument("--language", default="zh")
    p_all.add_argument("--allow-upload", action="store_true")
    p_all.add_argument("--no-ollama", action="store_true")
    p_all.add_argument("--ollama-url", default=None)
    p_all.add_argument("--ollama-model", default=None)
    p_all.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS_PER_LINE)
    p_all.add_argument("--font", default=DEFAULT_FONT_NAME)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run-preview":
        tr_file = Path(args.transcript) if args.transcript else None
        result = run_preview_pipeline(
            source_video=args.video,
            edit_dir=args.edit_dir,
            aspect=args.aspect,
            provider=args.provider,
            transcript_file=tr_file,
            whisper_model=args.whisper_model,
            google_model=args.google_model,
            language=args.language,
            allow_upload=args.allow_upload,
            use_ollama=not args.no_ollama,
            ollama_url=args.ollama_url,
            ollama_model=args.ollama_model,
            max_chars=args.max_chars,
            font_name=args.font,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    paths = resolve_input_paths(args.video, args.edit_dir)

    if args.command == "init":
        result = init_project(paths, aspect=args.aspect)
    elif args.command == "transcribe":
        tr_file = Path(args.transcript) if args.transcript else None
        result = run_transcribe_step(
            paths,
            provider=args.provider,
            transcript_file=tr_file,
            whisper_model=args.whisper_model,
            google_model=args.google_model,
            language=args.language,
            allow_upload=args.allow_upload,
        )
    elif args.command == "decide":
        result = run_decide_step(
            paths,
            use_ollama=not args.no_ollama,
            ollama_url=args.ollama_url,
            ollama_model=args.ollama_model,
        )
    elif args.command == "render-preview":
        result = render_stage(
            paths,
            stage="preview",
            aspect=args.aspect,
            max_chars=args.max_chars,
            font_name=args.font,
        )
    elif args.command == "approve":
        approval = approve_preview(paths, note=args.note)
        result = {"approved": True, "approval_file": str(approval)}
    elif args.command == "render-final":
        result = render_stage(
            paths,
            stage="final",
            aspect=args.aspect,
            max_chars=args.max_chars,
            font_name=args.font,
        )
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

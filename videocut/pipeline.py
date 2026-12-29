"""End-to-end orchestration for init, transcribe, decide, preview, approve, and final."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .captions import build_timeline_captions, write_ass, write_srt
from .config import ASPECT_PRESETS, DEFAULT_FONT_NAME, DEFAULT_MAX_CHARS_PER_LINE, EditPaths, build_paths
from .edit_decision import build_edl, save_edl_and_markdown
from .probe import probe_media, sha256_prefix
from .qa import run_qa
from .render import render_from_edl
from .transcribe import (
    load_transcript_file,
    save_transcript,
    transcribe_with_elevenlabs,
    transcribe_with_faster_whisper,
)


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


def render_stage(
    paths: EditPaths,
    stage: str = "preview",
    aspect: str = "portrait",
    max_chars: int = DEFAULT_MAX_CHARS_PER_LINE,
    font_name: str = DEFAULT_FONT_NAME,
    require_approval: bool = True,
) -> dict:
    if aspect not in ASPECT_PRESETS:
        raise ValueError(f"Unsupported aspect preset: {aspect}")
    if stage not in ("preview", "final"):
        raise ValueError(f"Unsupported render stage: {stage}")

    if stage == "final" and require_approval and not paths.approval_file.exists():
        raise PermissionError(
            "Final render requires preview approval first. Run `python cli.py approve ...` after checking preview.mp4."
        )

    info = probe_media(paths.source_video)
    edl = json.loads(paths.edl_json.read_text(encoding="utf-8"))
    resolution = ASPECT_PRESETS[aspect][stage]

    captions = build_timeline_captions(edl, max_chars=max_chars)
    write_srt(captions, paths.master_srt)
    write_ass(captions, paths.captions_ass, play_res=resolution, font_name=font_name)

    out_video = paths.preview_mp4 if stage == "preview" else paths.final_mp4
    render_from_edl(
        source_video=paths.source_video,
        edl=edl,
        clips_dir=paths.clips_dir,
        out_video=out_video,
        resolution=resolution,
        ass_path=paths.captions_ass,
        has_audio=info["has_audio"],
    )
    qa_report = run_qa(
        video_path=out_video,
        qa_dir=paths.qa_dir,
        expected_resolution=resolution,
        expect_audio=info["has_audio"],
        label=stage,
    )
    return qa_report


def approve_preview(paths: EditPaths, note: str = "Approved by user") -> Path:
    if not paths.preview_mp4.exists():
        raise FileNotFoundError(f"Preview video not found: {paths.preview_mp4}")
    payload = {
        "approved_at": datetime.now(timezone.utc).isoformat(),
        "preview_video": str(paths.preview_mp4),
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
    language: str = "zh",
    allow_upload: bool = False,
    use_ollama: bool = True,
    ollama_url: str | None = None,
    ollama_model: str | None = None,
    max_chars: int = DEFAULT_MAX_CHARS_PER_LINE,
    font_name: str = DEFAULT_FONT_NAME,
) -> dict:
    paths = build_paths(source_video, edit_dir)
    init_info = init_project(paths, aspect=aspect)
    transcript = run_transcribe_step(
        paths,
        provider=provider,
        transcript_file=transcript_file,
        whisper_model=whisper_model,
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
        "edit_dir": str(paths.edit_dir),
        "source_sha256_prefix": init_info["sha256_prefix"],
        "transcript_segments": len(transcript["segments"]),
        "edl_provider": edl["decision_provider"],
        "edl_kept": len(edl["segments"]),
        "edl_removed": len(edl["removed_ids"]),
        "qa": qa_report,
    }

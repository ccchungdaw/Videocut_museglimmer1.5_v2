"""Configuration and workspace path layout helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:21434/v1"
DEFAULT_OLLAMA_MODEL = "muse-glimmer-1.5:codex-1m"
DEFAULT_MAX_CHARS_PER_LINE = 8
DEFAULT_FADE_SEC = 0.08
DEFAULT_FONT_NAME = "Microsoft JhengHei"

ASPECT_PRESETS = {
    "portrait": {"preview": (720, 1280), "final": (1080, 1920)},
    "landscape": {"preview": (1280, 720), "final": (1920, 1080)},
}


def expand_aspects(aspect: str) -> list[str]:
    if aspect == "both":
        return ["portrait", "landscape"]
    if aspect in ASPECT_PRESETS:
        return [aspect]
    raise ValueError(f"Unsupported aspect preset: {aspect} (use portrait, landscape, or both)")


@dataclass(frozen=True)
class EditPaths:
    """All generated artifacts live inside `edit_dir`, leaving the source video untouched."""

    source_video: Path
    edit_dir: Path

    @property
    def project_md(self) -> Path:
        return self.edit_dir / "project.md"

    @property
    def transcripts_dir(self) -> Path:
        return self.edit_dir / "transcripts"

    @property
    def transcript_json(self) -> Path:
        return self.transcripts_dir / f"{self.source_video.stem}.json"

    @property
    def corrected_transcript_md(self) -> Path:
        return self.edit_dir / "corrected-transcript.md"

    @property
    def edl_json(self) -> Path:
        return self.edit_dir / "edl.json"

    @property
    def master_srt(self) -> Path:
        return self.edit_dir / "master.srt"

    @property
    def captions_ass(self) -> Path:
        return self.edit_dir / "captions.ass"

    @property
    def clips_dir(self) -> Path:
        return self.edit_dir / "clips"

    @property
    def qa_dir(self) -> Path:
        return self.edit_dir / "qa"

    @property
    def approval_file(self) -> Path:
        return self.edit_dir / "approval.json"

    @property
    def preview_mp4(self) -> Path:
        return self.edit_dir / "preview.mp4"

    @property
    def final_mp4(self) -> Path:
        return self.edit_dir / "final.mp4"

    @property
    def downloads_dir(self) -> Path:
        return self.edit_dir / "downloads"

    def stage_video_path(self, stage: str, aspect: str, multi: bool = False) -> Path:
        if not multi:
            return self.preview_mp4 if stage == "preview" else self.final_mp4
        return self.edit_dir / f"{stage}_{aspect}.mp4"

    def stage_ass_path(self, aspect: str, multi: bool = False) -> Path:
        if not multi:
            return self.captions_ass
        return self.edit_dir / f"captions_{aspect}.ass"

    def ensure_dirs(self) -> None:
        for folder in (self.edit_dir, self.transcripts_dir, self.clips_dir, self.qa_dir, self.downloads_dir):
            folder.mkdir(parents=True, exist_ok=True)


def build_paths(source_video: str | Path, edit_dir: str | Path | None = None) -> EditPaths:
    src = Path(source_video).resolve()
    target = Path(edit_dir).resolve() if edit_dir else src.parent / "edit"
    if target == src:
        raise ValueError("edit_dir must not be the same path as the source video.")
    return EditPaths(source_video=src, edit_dir=target)


def get_ollama_config(base_url: str | None = None, model: str | None = None) -> tuple[str, str]:
    url = (base_url or os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    tag = model or os.environ.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL
    return url, tag


def load_dotenv(env_path: str | Path | None = None) -> int:
    """Load KEY=VALUE pairs from a local .env file without overriding existing env vars.

    Returns the number of newly loaded variables. Never prints values.
    """
    candidates = (
        [Path(env_path)]
        if env_path is not None
        else [Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"]
    )
    target = next((p for p in candidates if p.is_file()), None)
    if target is None:
        return 0

    loaded = 0
    for raw_line in target.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if key not in os.environ:
            os.environ[key] = value
            loaded += 1
    return loaded

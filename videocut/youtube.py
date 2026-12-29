"""YouTube URL detection and download helper backed by yt-dlp."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "music.youtube.com",
}


def is_youtube_url(value: str) -> bool:
    """Return True if `value` looks like an HTTP(S) YouTube URL."""
    raw = str(value).strip()
    if not raw.startswith(("http://", "https://")):
        return False
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    return host in YOUTUBE_HOSTS


def _yt_dlp_cmd() -> list[str]:
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    try:
        import yt_dlp  # noqa: F401

        return [sys.executable, "-m", "yt_dlp"]
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is not installed. Run `pip install yt-dlp` (or install the yt-dlp binary) "
            "to use YouTube URLs as input."
        ) from exc


def download_youtube_video(
    url: str,
    downloads_dir: Path,
    max_height: int = 1080,
) -> Path:
    """Download a YouTube video into `downloads_dir` as MP4 and return the local path."""
    if not is_youtube_url(url):
        raise ValueError(f"Not a valid YouTube URL: {url}")

    downloads_dir.mkdir(parents=True, exist_ok=True)
    cmd = _yt_dlp_cmd() + [
        "--no-playlist",
        "--merge-output-format",
        "mp4",
        "-f",
        f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b",
        "-o",
        str(downloads_dir / "%(id)s.%(ext)s"),
        "--print",
        "after_move:filepath",
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"yt-dlp download failed: {err}")

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if lines:
        candidate = Path(lines[-1])
        if candidate.exists():
            return candidate.resolve()

    # Fallback: locate the most recently modified mp4 in downloads_dir
    mp4s = sorted(downloads_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not mp4s:
        raise RuntimeError("yt-dlp finished but no MP4 file was found in downloads_dir.")
    return mp4s[0].resolve()

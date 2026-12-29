"""Media inspection helpers backed by ffprobe."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


def probe_media(path: Path) -> dict:
    """Return structured metadata from ffprobe for a media file."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
    raw = json.loads(proc.stdout)
    streams = raw.get("streams", [])
    fmt = raw.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = float(fmt.get("duration", 0.0) or 0.0)
    fps = 0.0
    if video_stream:
        rate = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1"
        if "/" in rate:
            num, den = rate.split("/", 1)
            fps = float(num) / float(den) if float(den) else 0.0
        else:
            fps = float(rate)

    return {
        "path": str(path),
        "filename": path.name,
        "size_bytes": int(fmt.get("size", 0) or 0),
        "duration_sec": round(duration, 3),
        "has_video": video_stream is not None,
        "has_audio": audio_stream is not None,
        "width": int(video_stream.get("width", 0)) if video_stream else 0,
        "height": int(video_stream.get("height", 0)) if video_stream else 0,
        "video_codec": video_stream.get("codec_name") if video_stream else None,
        "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
        "fps": round(fps, 3),
    }


def sha256_prefix(path: Path, length: int = 16) -> str:
    """Compute a short SHA-256 fingerprint to verify source files remain untouched."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:length]

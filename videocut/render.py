"""FFmpeg rough-cut, audio fade/normalization, zoom accent, and ASS subtitle renderer."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .config import DEFAULT_FADE_SEC


def _ffmpeg_filter_path(path: Path) -> str:
    """Escape a local path for FFmpeg filter arguments (Windows drive colon safe)."""
    posix = path.resolve().as_posix()
    return posix.replace(":", r"\:").replace("'", r"\'")


def _video_scale_crop_filter(width: int, height: int, zoom: bool) -> str:
    # Fill target aspect ratio cleanly without stretching.
    base = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}"
    )
    if zoom:
        zw = int(round(width * 1.08 / 2) * 2)
        zh = int(round(height * 1.08 / 2) * 2)
        return (
            f"scale={zw}:{zh}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height}"
        )
    return base


def cut_segment_clip(
    source_video: Path,
    out_clip: Path,
    start: float,
    end: float,
    resolution: tuple[int, int],
    zoom: bool = False,
    fade_sec: float = DEFAULT_FADE_SEC,
    has_audio: bool = True,
) -> Path:
    duration = max(0.05, float(end) - float(start))
    fade = min(fade_sec, duration / 3.0)
    width, height = resolution
    vf = f"{_video_scale_crop_filter(width, height, zoom)},fps=30,format=yuv420p"

    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(source_video),
        "-t",
        f"{duration:.3f}",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
    ]
    if has_audio:
        fade_out_start = max(0.0, duration - fade)
        af = (
            f"afade=t=in:st=0:d={fade:.3f},"
            f"afade=t=out:st={fade_out_start:.3f}:d={fade:.3f},"
            "aresample=48000"
        )
        cmd.extend(["-af", af, "-c:a", "aac", "-b:a", "160k", "-ac", "2"])
    else:
        cmd.extend(["-an"])

    out_clip.parent.mkdir(parents=True, exist_ok=True)
    cmd.append(str(out_clip))
    subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8")
    return out_clip


def concat_and_burn_subtitles(
    clips: list[Path],
    out_video: Path,
    ass_path: Path | None = None,
    has_audio: bool = True,
) -> Path:
    if not clips:
        raise ValueError("No segment clips provided for concatenation.")

    concat_list = out_video.parent / "_concat_list.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in clips]
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
        ]
        if ass_path is not None and ass_path.exists():
            escaped = _ffmpeg_filter_path(ass_path)
            cmd.extend(["-vf", f"ass='{escaped}'"])
        cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"])
        if has_audio:
            cmd.extend(["-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k"])
        else:
            cmd.extend(["-an"])
        cmd.extend(["-movflags", "+faststart", str(out_video)])
        subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8")
    finally:
        if concat_list.exists():
            concat_list.unlink()

    return out_video


def render_from_edl(
    source_video: Path,
    edl: dict,
    clips_dir: Path,
    out_video: Path,
    resolution: tuple[int, int],
    ass_path: Path | None = None,
    has_audio: bool = True,
    fade_sec: float = DEFAULT_FADE_SEC,
) -> list[Path]:
    clips_dir.mkdir(parents=True, exist_ok=True)
    # Clean previous clip files for this render pass
    for old in clips_dir.glob("clip_*.mp4"):
        old.unlink()

    clips: list[Path] = []
    for idx, seg in enumerate(edl.get("segments", []), start=1):
        clip_path = clips_dir / f"clip_{idx:03d}_id{seg['id']}.mp4"
        cut_segment_clip(
            source_video=source_video,
            out_clip=clip_path,
            start=float(seg["start"]),
            end=float(seg["end"]),
            resolution=resolution,
            zoom=bool(seg.get("zoom", False)),
            fade_sec=fade_sec,
            has_audio=has_audio,
        )
        clips.append(clip_path)

    concat_and_burn_subtitles(clips=clips, out_video=out_video, ass_path=ass_path, has_audio=has_audio)
    return clips

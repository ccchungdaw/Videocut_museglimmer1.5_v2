"""Single-line subtitle segmentation (max 8 chars default) and SRT/ASS writers."""

from __future__ import annotations

import re
from pathlib import Path

from .config import DEFAULT_FONT_NAME, DEFAULT_MAX_CHARS_PER_LINE

PUNCT_SPLIT_RE = re.compile(r"([，。！？；：、,.!?;:])")


def _wrap_single_line(text: str, max_chars: int) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    # Prefer splitting on punctuation first, then slice into <= max_chars chunks.
    parts = [p.strip() for p in PUNCT_SPLIT_RE.split(cleaned) if p.strip()]
    merged: list[str] = []
    for part in parts:
        if PUNCT_SPLIT_RE.fullmatch(part) and merged:
            # Strip trailing punctuation for cleaner short-video captions
            continue
        merged.append(part)

    chunks: list[str] = []
    for phrase in merged:
        phrase = phrase.strip()
        while len(phrase) > max_chars:
            chunks.append(phrase[:max_chars].strip())
            phrase = phrase[max_chars:].strip()
        if phrase:
            chunks.append(phrase)
    return chunks


def build_timeline_captions(edl: dict, max_chars: int = DEFAULT_MAX_CHARS_PER_LINE) -> list[dict]:
    """Map kept EDL segments onto the concatenated output timeline as single-line captions."""
    captions: list[dict] = []
    cursor = 0.0
    for seg in edl.get("segments", []):
        seg_dur = max(0.0, float(seg["end"]) - float(seg["start"]))
        if seg_dur <= 0:
            continue
        chunks = _wrap_single_line(str(seg.get("text", "")), max_chars=max_chars)
        if not chunks:
            cursor += seg_dur
            continue
        total_len = sum(max(1, len(c)) for c in chunks)
        t = cursor
        for i, chunk in enumerate(chunks):
            share = seg_dur * (max(1, len(chunk)) / total_len)
            end_t = (cursor + seg_dur) if i == len(chunks) - 1 else (t + share)
            captions.append(
                {
                    "index": len(captions) + 1,
                    "start": round(t, 3),
                    "end": round(end_t, 3),
                    "text": chunk,
                    "emphasize": bool(seg.get("zoom", False)),
                }
            )
            t = end_t
        cursor += seg_dur
    return captions


def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hh, rem = divmod(ms_total, 3600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def _fmt_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hh, rem = divmod(cs_total, 3600_00)
    mm, rem = divmod(rem, 60_00)
    ss, cs = divmod(rem, 100)
    return f"{hh}:{mm:02d}:{ss:02d}.{cs:02d}"


def write_srt(captions: list[dict], out_path: Path) -> Path:
    lines: list[str] = []
    for c in captions:
        lines.extend(
            [
                str(c["index"]),
                f"{_fmt_srt_time(c['start'])} --> {_fmt_srt_time(c['end'])}",
                c["text"],
                "",
            ]
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def write_ass(
    captions: list[dict],
    out_path: Path,
    play_res: tuple[int, int],
    font_name: str = DEFAULT_FONT_NAME,
) -> Path:
    width, height = play_res
    is_portrait = height > width
    font_size = int(round(width * 0.085)) if is_portrait else int(round(height * 0.075))
    margin_v = int(round(height * 0.16)) if is_portrait else int(round(height * 0.08))

    header = f"""[Script Info]
Title: Videocut_museglimmer1.5_v2
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},&H00FFFFFF,&H0000FFFF,&H00141414,&H80000000,-1,0,0,0,100,100,1,0,1,4,2,2,40,40,{margin_v},1
Style: Accent,{font_name},{int(font_size * 1.12)},&H0038E0FF,&H0000FFFF,&H00141414,&H80000000,-1,0,0,0,100,100,1,0,1,5,2,2,40,40,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for c in captions:
        style = "Accent" if c.get("emphasize") else "Default"
        safe_text = str(c["text"]).replace("{", "(").replace("}", ")")
        # Subtle pop-in animation using ASS override tags
        pop = r"{\fscx88\fscy88\t(0,90,\fscx100\fscy100)}"
        events.append(
            f"Dialogue: 0,{_fmt_ass_time(c['start'])},{_fmt_ass_time(c['end'])},{style},,0,0,0,,{pop}{safe_text}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_path

"""Speech-to-text adapters: local faster-whisper, ElevenLabs Scribe v2, or imported transcript."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import requests


def _normalize_segments(raw_segments: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    for idx, seg in enumerate(raw_segments, start=1):
        text = str(seg.get("text", "")).strip()
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        if not text or end <= start:
            continue
        item = {
            "id": int(seg.get("id", idx)),
            "start": round(start, 3),
            "end": round(end, 3),
            "text": text,
        }
        if "words" in seg and isinstance(seg["words"], list):
            item["words"] = seg["words"]
        normalized.append(item)
    return normalized


def _parse_srt_time(ts: str) -> float:
    hh, mm, rest = ts.strip().split(":")
    ss, ms = rest.replace(".", ",").split(",")
    return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0


def load_transcript_file(path: Path) -> dict:
    """Import an existing JSON or SRT transcript into the normalized format."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "segments" in data:
            segs = _normalize_segments(data["segments"])
            return {
                "provider": data.get("provider", "imported-json"),
                "language": data.get("language", "zh"),
                "segments": segs,
            }
        raise ValueError("JSON transcript must contain a 'segments' list.")

    if suffix == ".srt":
        content = path.read_text(encoding="utf-8-sig")
        blocks = re.split(r"\r?\n\r?\n+", content.strip())
        segments: list[dict] = []
        for idx, block in enumerate(blocks, start=1):
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if len(lines) < 2:
                continue
            time_line = lines[1] if "-->" in lines[1] else lines[0]
            text_lines = lines[2:] if time_line == lines[1] else lines[1:]
            if "-->" not in time_line:
                continue
            start_s, end_s = [p.strip() for p in time_line.split("-->", 1)]
            segments.append(
                {
                    "id": idx,
                    "start": _parse_srt_time(start_s),
                    "end": _parse_srt_time(end_s),
                    "text": " ".join(text_lines),
                }
            )
        return {
            "provider": "imported-srt",
            "language": "zh",
            "segments": _normalize_segments(segments),
        }

    raise ValueError(f"Unsupported transcript file type: {suffix}")


def transcribe_with_faster_whisper(
    media_path: Path,
    model_size: str = "small",
    language: str = "zh",
    device: str = "auto",
) -> dict:
    """Transcribe locally with faster-whisper (no cloud upload)."""
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Run `pip install faster-whisper` "
            "or pass `--transcript <path.json|path.srt>`."
        ) from exc

    compute_type = "int8" if device == "cpu" else "auto"
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    raw_segments, info = model.transcribe(
        str(media_path),
        language=language,
        vad_filter=True,
        word_timestamps=True,
    )
    segments: list[dict] = []
    for idx, seg in enumerate(raw_segments, start=1):
        words = []
        if seg.words:
            words = [
                {"start": round(float(w.start), 3), "end": round(float(w.end), 3), "text": w.word.strip()}
                for w in seg.words
                if w.word.strip()
            ]
        segments.append(
            {
                "id": idx,
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": seg.text.strip(),
                "words": words,
            }
        )
    return {
        "provider": f"faster-whisper:{model_size}",
        "language": getattr(info, "language", language),
        "segments": _normalize_segments(segments),
        "confidence_note": "Local Whisper timestamps may need extra boundary QA.",
    }


def transcribe_with_elevenlabs(
    media_path: Path,
    allow_upload: bool = False,
    language_code: str = "zho",
) -> dict:
    """Transcribe via ElevenLabs Scribe v2 REST API (requires explicit consent)."""
    if not allow_upload:
        raise PermissionError(
            f"Refusing to upload {media_path.name} to ElevenLabs without explicit consent (--allow-upload)."
        )
    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        raise RuntimeError("ELEVENLABS_API_KEY is not set in the environment.")

    url = "https://api.elevenlabs.io/v1/speech-to-text"
    headers = {"xi-api-key": api_key}
    data = {"model_id": "scribe_v2", "language_code": language_code, "timestamps_granularity": "word"}
    with media_path.open("rb") as fh:
        files = {"file": (media_path.name, fh, "application/octet-stream")}
        resp = requests.post(url, headers=headers, data=data, files=files, timeout=300)
    resp.raise_for_status()
    payload = resp.json()

    words = payload.get("words", [])
    segments: list[dict] = []
    if words:
        buf_words: list[dict] = []
        seg_start: float | None = None
        for w in words:
            if w.get("type") == "spacing":
                continue
            token = str(w.get("text", "")).strip()
            if not token:
                continue
            w_start = float(w.get("start", 0.0))
            w_end = float(w.get("end", w_start))
            if seg_start is None:
                seg_start = w_start
            buf_words.append({"start": round(w_start, 3), "end": round(w_end, 3), "text": token})
            if token[-1] in "。！？.!?":
                segments.append(
                    {
                        "id": len(segments) + 1,
                        "start": round(seg_start, 3),
                        "end": round(w_end, 3),
                        "text": "".join(x["text"] for x in buf_words),
                        "words": buf_words,
                    }
                )
                buf_words = []
                seg_start = None
        if buf_words and seg_start is not None:
            segments.append(
                {
                    "id": len(segments) + 1,
                    "start": round(seg_start, 3),
                    "end": buf_words[-1]["end"],
                    "text": "".join(x["text"] for x in buf_words),
                    "words": buf_words,
                }
            )
    elif payload.get("text"):
        segments.append({"id": 1, "start": 0.0, "end": 1.0, "text": str(payload["text"]).strip()})

    return {
        "provider": "elevenlabs:scribe_v2",
        "language": payload.get("language_code", language_code),
        "segments": _normalize_segments(segments),
    }


def save_transcript(transcript: dict, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path

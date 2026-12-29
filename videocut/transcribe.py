"""Speech-to-text adapters: local faster-whisper, Google Gemini API, ElevenLabs Scribe v2, or imported transcript."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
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


def _extract_audio_mp3(media_path: Path, out_mp3: Path) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "64k",
        str(out_mp3),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8")
    return out_mp3


def _parse_gemini_json(text: str) -> dict:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence.group(1) if fence else cleaned
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Google API response did not contain a valid JSON object.")
    return json.loads(candidate[start : end + 1])


def transcribe_with_google(
    media_path: Path,
    allow_upload: bool = False,
    model: str = "gemini-2.5-flash",
    language: str = "zh-TW",
) -> dict:
    """Transcribe via Google Gemini Files + generateContent REST API (requires explicit consent)."""
    if not allow_upload:
        raise PermissionError(
            f"Refusing to upload {media_path.name} to Google API without explicit consent (--allow-upload)."
        )
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in the environment.")

    uploaded_name: str | None = None
    with tempfile.TemporaryDirectory() as tmp:
        audio_path = _extract_audio_mp3(media_path, Path(tmp) / "audio.mp3")
        audio_bytes = audio_path.read_bytes()

        # 1) Upload audio to Gemini Files API (simple media upload)
        upload_resp = requests.post(
            "https://generativelanguage.googleapis.com/upload/v1beta/files",
            params={"key": api_key, "uploadType": "media"},
            headers={"Content-Type": "audio/mpeg"},
            data=audio_bytes,
            timeout=180,
        )
        upload_resp.raise_for_status()
        file_info = upload_resp.json().get("file", {})
        file_uri = file_info.get("uri")
        uploaded_name = file_info.get("name")
        if not file_uri:
            raise RuntimeError("Google Files API upload did not return a file URI.")

        try:
            # Wait briefly if the file is still processing
            state = file_info.get("state", "ACTIVE")
            attempts = 0
            while state == "PROCESSING" and uploaded_name and attempts < 15:
                time.sleep(2)
                poll = requests.get(
                    f"https://generativelanguage.googleapis.com/v1beta/{uploaded_name}",
                    params={"key": api_key},
                    timeout=30,
                )
                poll.raise_for_status()
                state = poll.json().get("state", "ACTIVE")
                attempts += 1

            if model.startswith("gemini-transcribe-"):
                inter_resp = requests.post(
                    "https://generativelanguage.googleapis.com/v1beta/interactions",
                    params={"key": api_key},
                    json={
                        "model": model,
                        "input": [
                            {
                                "type": "audio",
                                "uri": file_uri,
                                "mime_type": "audio/mpeg",
                            }
                        ],
                    },
                    timeout=300,
                )
                inter_resp.raise_for_status()
                payload = inter_resp.json()
                # Extract text / outputs flexibly across Interactions API shapes
                out_text = payload.get("output_text") or ""
                if not out_text:
                    outputs = payload.get("outputs") or payload.get("output") or []
                    if isinstance(outputs, list):
                        parts = [str(item.get("text", "")) for item in outputs if isinstance(item, dict)]
                        out_text = "\n".join(p for p in parts if p).strip()
                if not out_text and isinstance(payload.get("candidates"), list):
                    out_text = payload["candidates"][0]["content"]["parts"][0]["text"]
                raw_segs = payload.get("segments")
                if isinstance(raw_segs, list) and raw_segs:
                    segments = _normalize_segments(raw_segs)
                else:
                    try:
                        parsed = _parse_gemini_json(out_text)
                        segments = _normalize_segments(parsed.get("segments", []))
                    except Exception:
                        cleaned_text = out_text.strip()
                        segments = (
                            [{"id": 1, "start": 0.0, "end": 1.0, "text": cleaned_text}]
                            if cleaned_text
                            else []
                        )
                return {
                    "provider": f"google:{model}",
                    "language": language,
                    "segments": segments,
                    "raw_text": out_text.strip(),
                }

            prompt = (
                f"請將這段音訊逐句轉寫為時間碼逐字稿（語言偏好：{language}）。"
                "請只回傳單一 JSON 物件，格式為："
                '{"segments": [{"id": 1, "start": 0.0, "end": 2.5, "text": "..."}]}。'
                "start 與 end 單位為秒（浮點數），不要加入額外說明文字。"
            )
            gen_resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                params={"key": api_key},
                json={
                    "contents": [
                        {
                            "parts": [
                                {"file_data": {"mime_type": "audio/mpeg", "file_uri": file_uri}},
                                {"text": prompt},
                            ]
                        }
                    ],
                    "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
                },
                timeout=300,
            )
            gen_resp.raise_for_status()
            payload = gen_resp.json()
            text = payload["candidates"][0]["content"]["parts"][0]["text"]
            parsed = _parse_gemini_json(text)
            segments = _normalize_segments(parsed.get("segments", []))
            return {
                "provider": f"google:{model}",
                "language": language,
                "segments": segments,
            }
        finally:
            if uploaded_name:
                try:
                    requests.delete(
                        f"https://generativelanguage.googleapis.com/v1beta/{uploaded_name}",
                        params={"key": api_key},
                        timeout=15,
                    )
                except Exception:
                    pass


def save_transcript(transcript: dict, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path

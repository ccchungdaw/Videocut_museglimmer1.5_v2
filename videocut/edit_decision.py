"""AI edit decision logic (Muse Glimmer 1.5 via Ollama) with rule-based fallback."""

from __future__ import annotations

import json
import re
from pathlib import Path

import requests

from .config import get_ollama_config

FILLER_ONLY_RE = re.compile(r"^[嗯啊呃哦喔唉嘿哈就是那個這個\s，,。\.！!？?]+$")


def _format_segments_for_prompt(segments: list[dict]) -> str:
    lines = []
    for s in segments:
        lines.append(f"[{s['id']}] {s['start']:.2f}s-{s['end']:.2f}s | {s['text']}")
    return "\n".join(lines)


def _extract_json_object(text: str) -> dict:
    # Strip optional <reasoning> blocks emitted by reasoning models
    cleaned = re.sub(r"<reasoning>.*?</reasoning>", "", text, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence.group(1) if fence else cleaned
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model response did not contain a valid JSON object.")
    return json.loads(candidate[start : end + 1])


def _rule_based_edl(segments: list[dict], reason: str) -> dict:
    keep_segments = []
    removed_ids = []
    for s in segments:
        text = s["text"].strip()
        if not text or (len(text) <= 4 and FILLER_ONLY_RE.match(text)):
            removed_ids.append(s["id"])
            continue
        keep_segments.append(
            {
                "id": s["id"],
                "start": s["start"],
                "end": s["end"],
                "text": text,
                "role": "content",
                "zoom": False,
                "reason": "kept by rule-based filter",
            }
        )
    if not keep_segments and segments:
        s = segments[0]
        keep_segments.append(
            {
                "id": s["id"],
                "start": s["start"],
                "end": s["end"],
                "text": s["text"],
                "role": "content",
                "zoom": False,
                "reason": "fallback keep first segment",
            }
        )
        removed_ids = [x["id"] for x in segments[1:]]
    return {
        "decision_provider": f"rule-based ({reason})",
        "summary": "保留主要語句並移除空白或純語助詞段落。",
        "notes": ["未改動原始台詞，僅進行刪減決策。"],
        "removed_ids": removed_ids,
        "segments": keep_segments,
    }


def _validate_and_hydrate_edl(raw: dict, original_segments: list[dict], provider: str) -> dict:
    by_id = {int(s["id"]): s for s in original_segments}
    selected = raw.get("segments", [])
    if not isinstance(selected, list) or not selected:
        raise ValueError("EDL 'segments' must be a non-empty list.")

    hydrated = []
    kept_ids = set()
    for item in selected:
        seg_id = int(item.get("id", -1))
        if seg_id not in by_id or seg_id in kept_ids:
            continue
        orig = by_id[seg_id]
        kept_ids.add(seg_id)
        hydrated.append(
            {
                "id": seg_id,
                "start": orig["start"],
                "end": orig["end"],
                "text": orig["text"],  # Never alter original spoken words
                "role": str(item.get("role", "content")),
                "zoom": bool(item.get("zoom", False)),
                "reason": str(item.get("reason", "")),
            }
        )
    if not hydrated:
        raise ValueError("No valid segment IDs remained after validating model EDL.")

    removed_ids = [int(s["id"]) for s in original_segments if int(s["id"]) not in kept_ids]
    return {
        "decision_provider": provider,
        "summary": str(raw.get("summary", "")).strip(),
        "notes": list(raw.get("notes", [])) if isinstance(raw.get("notes"), list) else [],
        "removed_ids": removed_ids,
        "segments": hydrated,
    }


def build_edl(
    transcript: dict,
    use_ollama: bool = True,
    base_url: str | None = None,
    model: str | None = None,
    timeout: int = 180,
) -> dict:
    """Create an EDL JSON deciding which segments to keep, reorder, or emphasize."""
    segments = transcript.get("segments", [])
    if not segments:
        raise ValueError("Transcript has no segments to edit.")

    if not use_ollama:
        return _rule_based_edl(segments, "disabled")

    url, tag = get_ollama_config(base_url, model)
    system_prompt = (
        "你是短影音剪輯師。只能保留、刪除或重排既有段落 ID，絕對不可改寫原話。"
        "請輸出單一 JSON 物件，欄位包含："
        "summary (字串), notes (字串陣列), segments (陣列，每項含 id, role[hook|context|challenge|action|takeaway|content], zoom[boolean], reason)。"
    )
    user_prompt = (
        "請幫我決定要保留的段落（可刪掉純語助詞、口吃、重複段落），"
        "並在需要強調重點的那 1-2 段標記 zoom: true。\n\n"
        f"{_format_segments_for_prompt(segments)}\n\n"
        "請只回傳 JSON。"
    )
    try:
        resp = requests.post(
            f"{url}/chat/completions",
            json={
                "model": tag,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = _extract_json_object(content)
        return _validate_and_hydrate_edl(parsed, segments, provider=f"ollama:{tag}")
    except Exception as exc:
        return _rule_based_edl(segments, f"ollama fallback: {type(exc).__name__}")


def save_edl_and_markdown(edl: dict, edl_path: Path, md_path: Path) -> None:
    edl_path.parent.mkdir(parents=True, exist_ok=True)
    edl_path.write_text(json.dumps(edl, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 剪輯後逐字稿（Corrected Transcript）",
        "",
        f"- 決策來源：`{edl.get('decision_provider', 'unknown')}`",
        f"- 摘要：{edl.get('summary', '')}",
        f"- 移除段落 ID：{edl.get('removed_ids', [])}",
        "",
        "## 保留段落",
        "",
    ]
    for i, seg in enumerate(edl.get("segments", []), start=1):
        zoom_tag = " `[ZOOM]`" if seg.get("zoom") else ""
        lines.append(
            f"{i}. `[#{seg['id']} {seg['start']:.2f}s–{seg['end']:.2f}s | {seg.get('role', 'content')}]`{zoom_tag} {seg['text']}"
        )
    if edl.get("notes"):
        lines.extend(["", "## 剪輯建議", ""])
        for n in edl["notes"]:
            lines.append(f"- {n}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

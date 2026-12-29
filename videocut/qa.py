"""Automated QA checks and sample frame extraction for preview/final videos."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .probe import probe_media


def _full_decode_check(video_path: Path) -> tuple[bool, str]:
    cmd = ["ffmpeg", "-v", "error", "-i", str(video_path), "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    err = proc.stderr.strip()
    return (proc.returncode == 0 and not err), err


def _extract_sample_frames(video_path: Path, qa_dir: Path, duration: float, prefix: str) -> list[str]:
    if duration <= 0:
        return []
    qa_dir.mkdir(parents=True, exist_ok=True)
    timestamps = sorted({round(duration * r, 2) for r in (0.1, 0.5, 0.9)})
    saved: list[str] = []
    for i, ts in enumerate(timestamps, start=1):
        out_img = qa_dir / f"{prefix}_frame_{i}.png"
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{ts:.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(out_img),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8")
        if out_img.exists():
            saved.append(out_img.name)
    return saved


def run_qa(
    video_path: Path,
    qa_dir: Path,
    expected_resolution: tuple[int, int],
    expect_audio: bool = True,
    label: str = "preview",
) -> dict:
    info = probe_media(video_path)
    decode_ok, decode_err = _full_decode_check(video_path)
    frames = _extract_sample_frames(video_path, qa_dir, info["duration_sec"], prefix=label)

    exp_w, exp_h = expected_resolution
    checks = {
        "exists_and_nonempty": video_path.exists() and info["size_bytes"] > 0,
        "has_video": info["has_video"],
        "has_audio": (info["has_audio"] if expect_audio else True),
        "resolution_match": (info["width"], info["height"]) == (exp_w, exp_h),
        "duration_positive": info["duration_sec"] > 0,
        "full_decode_ok": decode_ok,
    }
    passed = all(checks.values())

    report = {
        "label": label,
        "video": str(video_path),
        "passed": passed,
        "expected_resolution": [exp_w, exp_h],
        "actual_resolution": [info["width"], info["height"]],
        "duration_sec": info["duration_sec"],
        "size_bytes": info["size_bytes"],
        "checks": checks,
        "decode_error": decode_err,
        "sample_frames": frames,
    }
    qa_dir.mkdir(parents=True, exist_ok=True)
    json_path = qa_dir / f"{label}_report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# QA 報告（{label}）",
        "",
        f"- 狀態：**{'PASS' if passed else 'FAIL'}**",
        f"- 檔案：`{video_path.name}`（{info['size_bytes']} bytes）",
        f"- 解析度：{info['width']}x{info['height']}（預期 {exp_w}x{exp_h}）",
        f"- 時長：{info['duration_sec']}s",
        f"- 代表畫面：{', '.join(frames) if frames else '無'}",
        "",
        "## 檢查項目",
        "",
    ]
    for k, v in checks.items():
        md_lines.append(f"- [{'x' if v else ' '}] `{k}`")
    if decode_err:
        md_lines.extend(["", "## 解碼錯誤", "", f"```text\n{decode_err}\n```"])
    (qa_dir / f"{label}_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report

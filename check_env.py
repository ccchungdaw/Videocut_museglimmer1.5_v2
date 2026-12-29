"""Windows-friendly environment checker for Videocut_museglimmer1.5_v2."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import requests

from videocut.config import load_dotenv


def _check_cmd(name: str) -> dict:
    path = shutil.which(name)
    return {"name": name, "available": path is not None, "path": path}


def _check_pkg(name: str) -> dict:
    found = importlib.util.find_spec(name) is not None
    return {"name": name, "available": found}


def _check_cjk_fonts() -> list[str]:
    candidates = [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
        Path("/usr/share/fonts"),
        Path("/Library/Fonts"),
    ]
    keywords = ("notosanstc", "sourcehansans", "msjh", "noto sans tc")
    found: list[str] = []
    for folder in candidates:
        if not folder.exists():
            continue
        for entry in folder.iterdir():
            low = entry.name.lower()
            if any(k in low for k in keywords):
                found.append(str(entry))
    return sorted(found)[:10]


def _check_ollama() -> dict:
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:21434/v1").rstrip("/")
    model = os.environ.get("OLLAMA_MODEL", "muse-glimmer-1.5:codex-1m")
    # Convert .../v1 -> .../api/tags for Ollama model listing
    root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
    try:
        resp = requests.get(f"{root_url}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        return {
            "reachable": True,
            "base_url": base_url,
            "default_model": model,
            "model_available": model in models,
            "model_count": len(models),
        }
    except Exception as exc:
        return {
            "reachable": False,
            "base_url": base_url,
            "default_model": model,
            "model_available": False,
            "error": str(exc),
        }


def run_check() -> dict:
    return {
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "ok": sys.version_info >= (3, 10),
        },
        "commands": [
            _check_cmd("ffmpeg"),
            _check_cmd("ffprobe"),
            _check_cmd("yt-dlp"),
            _check_cmd("node"),
        ],
        "packages": [
            _check_pkg("requests"),
            _check_pkg("PIL"),
            _check_pkg("faster_whisper"),
            _check_pkg("whisper"),
            _check_pkg("yt_dlp"),
        ],
        "cjk_fonts": _check_cjk_fonts(),
        "ollama": _check_ollama(),
        "google_api_key_configured": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
        "elevenlabs_key_configured": bool(os.environ.get("ELEVENLABS_API_KEY")),
        "workspace_writable": os.access(Path.cwd(), os.W_OK),
    }


def main() -> int:
    load_dotenv()
    report = run_check()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    required_ok = (
        report["python"]["ok"]
        and all(c["available"] for c in report["commands"] if c["name"] in ("ffmpeg", "ffprobe"))
        and all(p["available"] for p in report["packages"] if p["name"] in ("requests", "PIL"))
        and report["workspace_writable"]
    )
    if not required_ok:
        print("\n[FAIL] Missing required tools or packages.", file=sys.stderr)
        return 1
    print("\n[OK] Core environment is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

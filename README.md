# Videocut_museglimmer1.5_v2

以 **Muse Glimmer 1.5（Ollama）+ FFmpeg + Python** 在 Windows 上實作的自動短影音剪輯管線（MVP）。

參考概念來自 *ChatGPT Codex 自動剪片教學（Jaycheng1103/chatgpt-video-editing-skills）*，並針對 **Windows 環境、本地免費離線方案、原檔保護與嚴格 QA 閘門** 進行調整。

## 核心特色

- **保護原始素材**：原始影片唯讀，所有產物僅寫入 `<video_dir>/edit/`（或 `--edit-dir`）。
- **支援本機檔案與 YouTube URL**：可直接傳入本機影片路徑或 YouTube 網址（透過 `yt-dlp` 下載至 `edit/downloads/`）。
- **可切換語音轉寫後端**：
  - `whisper`（`faster-whisper` 本地離線，需另行安裝）
  - `google`（Google Gemini API REST 轉寫，支援 `gemini-transcribe-1` 與 `gemini-2.5-flash`，必須明確加上 `--allow-upload` 且設定 `GEMINI_API_KEY` 或 `GOOGLE_API_KEY`）
  - `elevenlabs`（Scribe v2 雲端 API，必須明確加上 `--allow-upload` 且設定 `ELEVENLABS_API_KEY`）
  - `--transcript <file.json|file.srt>`（匯入既有逐字稿）
- **AI 剪輯決策（EDL）**：呼叫 Ollama 相容端點（預設 `http://127.0.0.1:21434/v1`、`muse-glimmer-1.5:codex-1m`）決定保留、刪除、順序與 `zoom` 強調段落；**絕不改寫原始台詞**。離線時自動降級為規則式過濾。
- **單行短影音字幕**：預設每行最多 **8 字**，輸出 `master.srt` 與帶彈出動畫／強調色的 `captions.ass`（支援 Windows 內建 `Microsoft JhengHei` / `Noto Sans TC`）。
- **雙比例輸出（直式 + 橫式）**：支援 `--aspect portrait`（預覽 `720×1280` → 正式 `1080×1920`）、`--aspect landscape`（預覽 `1280×720` → 正式 `1920×1080`），以及 `--aspect both` 一次產出直式與橫式兩個版本。
- **預覽核准閘門與 QA**：必須先產出 720p `preview.mp4` 並執行 `approve`，才允許輸出 1080p `final.mp4`。每次渲染都會產生 `edit/qa/<stage>_report.json` / `.md` 與代表影格 PNG，並執行完整解碼檢查。

## 目錄結構

```text
Videocut_museglimmer1.5_v2/
├── check_env.py            # Windows 環境檢查（Python / FFmpeg / 字體 / Ollama）
├── cli.py                  # 命令列入口
├── requirements.txt
├── .env.example
├── videocut/
│   ├── config.py           # 路徑與安全設定
│   ├── probe.py            # ffprobe 規格與 SHA-256 指紋
│   ├── transcribe.py       # faster-whisper / ElevenLabs / JSON/SRT 匯入
│   ├── edit_decision.py    # Muse Glimmer 1.5 EDL 決策與規則式 fallback
│   ├── captions.py         # 單行 <= 8 字斷句、SRT / ASS 生成
│   ├── render.py           # FFmpeg 裁切、淡入淡出、zoom、燒錄字幕
│   ├── qa.py               # 完整解碼與代表影格抽樣 QA
│   └── pipeline.py         # 完整流程編排
└── tests/
    └── test_smoke.py       # 端到端煙霧測試（自動產生測試影片）
```

## 快速開始

### 0. 啟動 Studio Web UI（推薦）

零額外依賴、免打包，自動載入 `.env` 並開啟瀏覽器：

```powershell
python ui_server.py
```

### 1. 檢查環境

```powershell
python -m pip install -r requirements.txt
python check_env.py
```

若要使用本地語音辨識：

```powershell
python -m pip install faster-whisper
```

### 2. 一鍵產生 720p 預覽與 QA 報告

使用本地 Whisper（直式）：

```powershell
python cli.py run-preview "D:\videos\sample.mp4" --aspect portrait
```

使用 Google Gemini API 轉寫（需明確同意上傳並設定 `GEMINI_API_KEY`）：

```powershell
python cli.py run-preview "D:\videos\sample.mp4" --provider google --allow-upload --aspect both
```

直接輸入 YouTube URL（需先 `pip install yt-dlp`）：

```powershell
python cli.py run-preview "https://www.youtube.com/watch?v=VIDEO_ID" --provider google --allow-upload --aspect both
```

或匯入既有逐字稿（JSON/SRT）：

```powershell
python cli.py run-preview "D:\videos\sample.mp4" --transcript "D:\videos\sample.srt" --aspect both
```

### 3. 檢查 `edit/preview.mp4` 後核准並輸出正式檔

```powershell
python cli.py approve "D:\videos\sample.mp4" --note "字幕與剪點確認無誤"
python cli.py render-final "D:\videos\sample.mp4" --aspect portrait
```

## 輸出產物（`edit/`）

```text
edit/
├── project.md
├── transcripts/<source>.json
├── corrected-transcript.md
├── edl.json
├── master.srt
├── captions.ass
├── clips/
├── qa/
│   ├── preview_report.json
│   ├── preview_report.md
│   ├── preview_frame_*.png
│   ├── final_report.json
│   └── final_report.md
├── approval.json
├── preview.mp4
└── final.mp4
```

## 測試

```powershell
python -m unittest tests/test_smoke.py -v
```

## 環境變數（見 `.env.example`）

- `OLLAMA_BASE_URL`：預設 `http://127.0.0.1:21434/v1`
- `OLLAMA_MODEL`：預設 `muse-glimmer-1.5:codex-1m`
- `GEMINI_API_KEY`（或 `GOOGLE_API_KEY`）：選用，僅在使用 `--provider google --allow-upload` 時讀取
- `ELEVENLABS_API_KEY`：選用，僅在使用 `--provider elevenlabs --allow-upload` 時讀取

請勿將 `.env` 或 API Key 提交到 Git。

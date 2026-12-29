<h1 align="center">LiveScribe</h1>

<p align="center">
  <strong>Zero-Disk-Bloat Live Stream Transcriber, LAN Distributed Whisper Pool &amp; AI Insight Workbench</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Core%20Dependencies-0%20(stdlib%20only)-0F766E" alt="Zero Core Dependencies">
  <img src="https://img.shields.io/badge/RAM%20Buffer-Zero%20Disk%20Bloat-15803D" alt="Zero Disk Bloat">
  <img src="https://img.shields.io/badge/Search-SQLite%20FTS5-B45309" alt="SQLite FTS5">
  <img src="https://img.shields.io/badge/License-MIT-475569" alt="MIT License">
</p>

<p align="center">
  <a href="README.md">中文文档</a> ·
  <a href="https://gitee.com/zhulielie_admin/LiveScribe">Gitee Mirror</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture &amp; Protocol</a>
</p>

---

## Why LiveScribe?

Running 24/7 live-stream, lecture, or conference transcription on a NAS or home server quickly hits three practical problems:

1. **Unbounded Disk Growth**: Recording full video streams around the clock can easily burn 100+ GB per day and thrash mechanical drives.
2. **Low-Power Capture vs. Heavy ASR**: A quiet NAS is ideal for 24/7 stream capture, while idle desktop GPUs sit unused on the same LAN.
3. **Boundary Cutoffs & Domain Jargon Errors**: Rolling chunks slice sentences across boundaries, ASR garbles technical terminology (`vLLM`, `PagedAttention`, `KV Cache`, `LSM-Tree`, `EBITDA`), and plain text dumps are hard to search later.

**LiveScribe** solves the full loop with a clean, **zero-dependency Python 3.11+ core**:

- **Zero-Disk-Bloat RAM Buffer Guard**: Auto-detects `/dev/shm` (`tmpfs`) on Linux (gracefully falling back to temp storage on Windows/macOS), removes buffered audio after atomic transcript commits, and runs an independent background watchdog with cross-process SQLite queue protection enforcing `--max-disk-mb` eviction caps.
- **8-Second Tail-Overlap Stitching & Sealed Segment Publication**: Live capture publishes sealed chunks explicitly via FFmpeg `-segment_list` and caches a compact (~256 KB) 8-second overlap tail (`--overlap-seconds`) for the next chunk in both local and distributed modes, minimizing boundary cutoffs.
- **Pluggable ASR & Distributed LAN GPU Worker Pool**: Supports local `whisper.cpp` (CUDA / ROCm / Metal / CPU), optional `faster-whisper`, and any OpenAI-compatible `/v1/audio/transcriptions` API. Built-in pull-lease worker server/client (`livescribe worker --server ...`) with Bearer token auth, heartbeats, automatic lease-expiry requeue, and a cross-process GPU serialization lock to reduce concurrent VRAM contention.
- **Domain-Pluggable Glossary Packs**: Built-in `tech`, `lecture`, `finance`, and `general` packs (plus custom JSON/YAML packs via `--packs-dir`) power both Whisper `--prompt` hotword biasing and post-ASR exact/fuzzy correction with inline diff highlights.
- **OpenAI-Compatible AI Insights & SQLite FTS5 Search**: Works with OpenAI, DeepSeek, Ollama, or vLLM (with an automatic offline heuristic fallback) to generate executive summaries, clickable chapter timelines, timestamped quotes, and action items — backed by instant SQLite FTS5 search and Markdown / SRT / TXT export.

---

## Live Screenshots (Rendered from `--demo` Synthetic Sandbox)

<p align="center">
  <img src="docs/screenshots/desktop-workbench.png" alt="LiveScribe Warm Paper Workbench" width="100%">
  <br><em>Warm Paper Light Mode — Live rolling subtitles with inline glossary correction diffs and RAM Guard telemetry</em>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/desktop-insights-dark.png" alt="LiveScribe Dark Mode AI Insights" width="100%">
      <p align="center"><em>Night Studio Dark Mode — Structured AI Insights, clickable chapter timeline, and timestamped quotes</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/desktop-cluster.png" alt="LiveScribe Distributed LAN GPU Cluster" width="100%">
      <p align="center"><em>Distributed LAN GPU Cluster — Worker cards, GPU scores, active task leases, and one-line join command</em></p>
    </td>
  </tr>
</table>

---

## 3-Second Instant Demo (`--demo`)

Requires only **Python 3.11+** — no `pip install`, no FFmpeg, no API keys:

```bash
git clone https://github.com/zhulielie/LiveScribe.git
cd LiveScribe
python -m livescribe --demo
```

The demo runs inside a self-cleaning temporary directory pre-populated with 3 synthetic sessions (Tech Keynote, Distributed Systems Lecture, Public Earnings Call), 3 virtual LAN GPU workers, and an interactive **Simulate Live Segment** trigger.

---

## Quick Usage

> **ASR Backend Prerequisites**: LiveScribe loads `.env` automatically. The default `whisper_cpp` backend expects `whisper-cli` and `LIVESCRIBE_WHISPER_CPP_MODEL=/path/to/ggml-model.bin`; alternatively pass `--asr-backend faster_whisper` (with `pip install ".[faster-whisper]"`) or `--asr-backend openai_api` for any OpenAI-compatible `/v1/audio/transcriptions` endpoint.

```bash
# 1. Start the local workbench (binds 127.0.0.1:8765 by default)
python -m livescribe serve --max-disk-mb 512 --open

# 2. Capture an HLS/RTMP/FLV stream directly into the RAM buffer (audio-only)
python -m livescribe record "https://stream.example.org/live/stage.m3u8" --channel "Summit Stage" --domain tech

# 3. Watch an external recorder folder (e.g. DouyinLiveRecorder downloads)
python -m livescribe watch /dev/shm/recordings --domain tech --delete-after

# 4. Run a LAN GPU worker pointing at your central LiveScribe server
python -m livescribe worker --server http://<SERVER_IP>:8765 --token "<CLUSTER_TOKEN>" --gpu-class "RTX 4090" --gpu-score 240

# 5. Transcribe a local file + generate Markdown insights
python -m livescribe transcribe ./talk.mp4 --domain lecture --analyze -o ./talk-notes.md

# 6. Full-text search across all stored sessions via SQLite FTS5
python -m livescribe search "PagedAttention"
```

### Docker Compose (with `tmpfs` RAM buffer mount)

> Note: The slim container image bundles Python 3.12 + `ffmpeg` and defaults the optional `worker` profile to `openai_api`. For bare-metal CUDA / ROCm / Metal GPU inference with `whisper.cpp`, run `livescribe worker` natively on your GPU host.

```bash
export LIVESCRIBE_API_TOKEN="replace-with-a-strong-random-token"
docker compose up -d
```

---

## Security Guarantees

- **Loopback by default**: Refuses to bind `0.0.0.0` or any non-loopback address unless `--token` / `LIVESCRIBE_API_TOKEN` is set.
- **Strict Bearer Token Auth & CSRF Defense**: All worker endpoints require constant-time verified Bearer tokens; browser mutating routes enforce `Origin` / `Host` / `Sec-Fetch-Site` checks.
- **No Shell Execution & Strict Path Containment**: Subprocesses run exclusively in list form (`shell=False`) with stream URL scheme validation; file cleanup and downloads are jailed via `Path.resolve().is_relative_to(...)`.
- **Automatic Secret Redaction**: Tokens, API keys, and URL credentials are scrubbed from logs and API error messages.

---

## Running Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## License & Acknowledgements

- Licensed under the [MIT License](LICENSE).
- External watch-directory integration is inspired by [ihmily/DouyinLiveRecorder](https://github.com/ihmily/DouyinLiveRecorder) (loosely coupled via `--watch-dir`; no upstream platform-scraping code is included).
- ASR backend adapters integrate with [ggerganov/whisper.cpp](https://github.com/ggml-org/whisper.cpp) and [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper).

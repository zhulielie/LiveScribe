# LiveScribe Architecture & Protocol Specification

## 1. System Overview

LiveScribe is designed for **24/7 continuous live-stream transcription on low-power servers / NAS devices** without suffering unbounded disk growth.

```mermaid
flowchart LR
    S[HLS / RTMP / Watch Folder] -->|Audio-only 16kHz rolling segments| B[RAM Buffer Guard\n/dev/shm or tmpfs\n--max-disk-mb cap]
    B -->|8s tail-overlap stitch| P{Dispatch Mode}
    P -->|Local| ASR[Pluggable ASR\nwhisper.cpp / faster-whisper / OpenAI API]
    P -->|Distributed| Q[Worker Lease Queue\nBearer Token + Lease Timeout]
    Q -->|Pull + Range Download| W1[LAN GPU Worker #1\nCUDA / ROCm]
    Q -->|Pull + Range Download| W2[LAN GPU Worker #2\nApple Metal]
    ASR --> G[Domain Glossary Pack\nHotwords + Exact/Fuzzy Diff]
    W1 --> G
    W2 --> G
    G --> DB[(SQLite + FTS5\nSubtitles & Insights)]
    G -->|Post-ASR Auto-Cleanup| B
    DB --> LLM[OpenAI-Compatible LLM\nSummary / Chapters / Quotes / Actions]
    DB --> UI[Responsive Web Workbench\nWarm Paper & Dark Mode]
```

## 2. Zero-Disk-Bloat RAM Buffer Guard (`livescribe/ram_buffer.py`)

Continuous 24-hour recording of video streams can consume 100+ GB per day and prematurely wear NAS disks. LiveScribe enforces three independent guardrails:

1. **RAM-First Buffering**: Automatically probes `/dev/shm` and `/run/shm` on Linux (falling back cleanly to temp storage on Windows/macOS).
2. **Post-Commit Cleanup**: As soon as a sealed audio segment is transcribed and durably committed to SQLite (locally via an atomic batch transaction, or remotely via a lease-validated worker completion transaction), buffered-source retention policy (`auto_cleanup` and `preserved_channels`, resolved against the authoritative session channel) is enforced independently from generation deduplication: durable path-level eviction immunity is recorded in a dedicated `retained_paths` table *before* local transcription starts for retention-eligible buffered sources (decoupled from `watched_files` so delayed preflight retention intents can never invalidate newer completed generations), while per-generation exactly-once completion (`(file_path, size_bytes, mtime_ns, sha256)`) is recorded atomically in `completed_file_generations` inside the segment/worker commit transaction across watched, direct (both retained and non-retained), and distributed worker paths so concurrent or repeated ingestion of an identical generation never duplicates segments or inflates stored/reconstructed session cursors (`duplicate_suppressed=1` completions are excluded from both timeline reconstruction and schema cursor backfill while legitimate silent chunks preserve their duration), and repeated `livescribe transcribe` CLI invocations resolve to the existing session's transcript while refusing to overwrite `--output` when the matched session has no transcript segments; failed runs remain retryable and temporary leases are released cleanly. Eligible deletions then revalidate all retained paths, active claims, per-operation leases, recording leases, and worker tasks under a SQLite `BEGIN IMMEDIATE` write lock (`delete_file_if_unprotected_serialized()` / refcounted `RamBufferGuard`) and verify source generation SHA-256 so replacement recordings are never deleted. For external `--watch-dir` files dispatched to distributed workers with `--delete-watched`, the original is retained until worker completion commits (when `--watch-dir` is configured on the server).
3. **Background Budget Watchdog (`--max-disk-mb`)**: An independent background thread enforces the configured buffer cap even if ASR stalls. Unsealed FFmpeg recordings (via fail-closed `recording_leases` with expiry-guarded renewal, a single cumulative monotonic deadline bounding Python lock + SQLite busy waits, termination-budgeted safety margins, rejection of premature watcher ingestion inside `claim_watched_file()`, mandatory affirmative exit confirmation before authorized final unlisted handoff, and automatic fail-closed transition of expired or failed-termination leases to `status='unresolved'` that remain protected across reconciliation, claims, eviction, and deletion until affirmative exit confirmation or explicit administrative recovery), live cross-process `claiming` sources, per-operation direct transcription leases (`active_temp_paths` keyed by `(rel_path, lease_id)`), mid-staging snapshots/outputs, retained originals, and SQLite-queued worker segments are read from a single consistent SQLite WAL snapshot (`buffer_protection_snapshot()`) and revalidated + unlinked under a short SQLite `BEGIN IMMEDIATE` write lock (`evict_buffer_file_serialized()`), serializing against concurrent claim/lease acquisition (noting that filesystem `unlink` and SQLite commit are lock-serialized rather than crash-atomic across hard power loss). Recovery quarantine files (`.livescribe_del_*`, left intact if an atomic no-overwrite restoration fails) are excluded from ordinary budget eviction under an explicit manual-recovery policy. If protection status cannot be queried, eviction fails conservatively; if an extended worker outage forces Pass-2 emergency eviction over 100% cap, affected queued tasks are marked `failed` under the same serialized write lock.

## 3. Tail-Overlap Segment Stitching (`livescribe/pipeline.py`)

Cutting a continuous stream every $N$ seconds (default `180s`) risks slicing words in half at segment boundaries.

- For live `record` capture, FFmpeg publishes finalized chunks explicitly via `-segment_list` and holds an active recording lease so actively recording files are protected from premature ingestion; authorized unlisted handoff of the final segment occurs only after FFmpeg process exit is confirmed.
- After preparing each segment, LiveScribe caches a compact (~256 KB) 16 kHz mono tail WAV (`--overlap-seconds`, default `8.0s`) under `.overlap_tails/` independently of full-segment retention, making tail-overlap available in both local and distributed modes.
- After ASR completes, timestamped utterances ending within `overlap_used + 0.20s` are dropped as already transcribed in segment $k-1$, and all remaining timestamps are shifted onto the continuous global session timeline. Text-only ASR replies without timestamps are preserved rather than dropped.

## 4. Distributed LAN GPU Worker Protocol (`livescribe/workers.py`)

A low-power NAS can ingest multiple live streams while offloading Whisper inference to idle LAN GPU workstations:

| Endpoint | Method | Auth | Purpose |
| :--- | :---: | :--- | :--- |
| `/api/workers/register` | `POST` | Cluster Bearer Token | Register worker capabilities (`gpu_class`, `gpu_score`, `max_concurrency`) and receive a per-worker Bearer token |
| `/api/workers/heartbeat` | `POST` | Worker / Cluster Token | Renew active task leases and report worker load & GPU metrics |
| `/api/workers/pull` | `POST` | Worker / Cluster Token | Lease the highest-priority pending segment task (with `initial_prompt` from the session's Domain Pack) |
| `/api/workers/tasks/{id}/audio` | `GET` | Worker / Cluster Token | Stream the audio segment with HTTP `Range` resume support (strictly jailed inside allowed buffer/media roots) |
| `/api/workers/tasks/{id}/callback` | `POST` | Worker / Cluster Token | Report progress, submit transcribed segments, or report failures; triggers glossary correction & post-ASR cleanup |

- **Lease Timeout Recovery**: Every leased task receives a `lease_expires_at` timestamp (default `300s`). If a worker sleeps or crashes without heartbeats, `release_expired_leases()` automatically returns the task to `pending` (up to `max_attempts`).
- **GPU Serialization Lock**: `livescribe/gpu_lock.py` uses `fcntl.flock` (POSIX) or `msvcrt.locking` (Windows) plus an in-process thread lock to serialize heavy Whisper runs on one GPU and reduce concurrent VRAM OOM risk.
- **Atomic & Idempotent Completion**: Worker callbacks commit segments, FTS5 indexes, and task completion in a single SQLite `BEGIN IMMEDIATE` transaction before deleting the buffered audio segment; duplicate retries return idempotently without duplicating subtitles.

## 5. Domain-Pluggable Glossary Packs (`livescribe/glossary.py`)

Each JSON or YAML domain pack (`tech`, `lecture`, `finance`, `general`, or custom files in `--packs-dir`) drives two stages:

1. **Pre-ASR Prompt Bias**: Compiles `prompt_prefix` + `hotwords` + canonical rule terms into a concise Whisper `--prompt` string.
2. **Post-ASR Term Correction with Diff Spans**: Runs longest-alias-first exact matching plus bounded fuzzy matching for Latin technical identifiers, recording exact `(original, corrected, category, start, end)` spans for visual highlighting in the Web Workbench.

## 6. Security Model (`livescribe/security.py`, `livescribe/server.py`)

- **Loopback by Default**: Binds `127.0.0.1:8765`. Binding any non-loopback address (`0.0.0.0`, LAN IP) fails closed in both `serve` and `--demo` unless `--token` / `LIVESCRIBE_API_TOKEN` is explicitly configured.
- **No Shell Execution**: All FFmpeg / whisper.cpp subprocesses use list arguments (`shell=False`); stream URLs reject leading `-` flags and non-media schemes (`file://`, etc.).
- **Path Containment**: Buffer cleanups, watched-folder deletions, and worker audio downloads are constrained via `ensure_within_root()` using `Path.resolve().is_relative_to(...)`, with RFC 5987 UTF-8 `Content-Disposition` headers for non-ASCII filenames.
- **CSRF & Protocol-Aware Redaction**: Browser mutating routes verify `Origin` / `Host` / `Sec-Fetch-Site`; logs, `source_ref` persistence, and API errors scrub Bearer tokens, API keys, RTMP/RTSP/HTTP userinfo credentials, and signed query parameters.

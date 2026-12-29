"""Rolling audio segment capture, watch-folder ingest, reliable tail-overlap stitching, and auto-cleanup."""

from __future__ import annotations

import collections
import logging
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .asr import ASRAdapter, ASRSegment, create_asr_adapter
from .config import AppConfig
from .glossary import GlossaryRegistry
from .ram_buffer import MEDIA_SUFFIXES, RamBufferGuard
from .security import (
    compute_file_sha256,
    ensure_within_root,
    redact_secrets,
    safe_delete_matching_file,
    sanitize_identifier,
    validate_stream_url,
)
from .storage import LiveScribeStore

logger = logging.getLogger(__name__)

SEGMENT_NAME_RE = re.compile(r"^(?P<base>.+)_(?P<index>\d{3,})\.(?P<ext>[^.]+)$")


def parse_segment_identity(path: Path) -> tuple[str, int, str]:
    """Extract ``(base_name, segment_index, extension)`` from rolling segment filenames."""
    match = SEGMENT_NAME_RE.match(path.name)
    if not match:
        return path.stem, 0, path.suffix.lstrip(".")
    return match.group("base"), int(match.group("index")), match.group("ext")


def _natural_segment_sort_key(path: Path) -> tuple[str, str, int, str]:
    """Sort segments numerically by chunk index so chunk_1000 follows chunk_999."""
    base, idx, _ext = parse_segment_identity(path)
    return (str(path.parent), base, idx, path.name)


def trim_overlap_segments(
    raw_segments: list[ASRSegment],
    *,
    overlap_used: float,
    prior_duration: float,
    segment_duration: float = 0.0,
    guard_margin: float = 0.20,
) -> list[ASRSegment]:
    """Drop duplicated tail-overlap utterances and shift remaining timestamps onto global timeline."""
    adjusted: list[ASRSegment] = []
    for seg in raw_segments:
        text = seg.text.strip()
        if not text:
            continue
        if not seg.has_timestamps:
            est_dur = max(segment_duration, seg.end, 1.0)
            adjusted.append(
                ASRSegment(
                    start=prior_duration,
                    end=prior_duration + est_dur,
                    text=text,
                    confidence=seg.confidence,
                    has_timestamps=False,
                )
            )
            continue
        if overlap_used > 0.0 and seg.end <= overlap_used + guard_margin:
            continue
        start = prior_duration + max(0.0, seg.start - overlap_used)
        end = prior_duration + max(start - prior_duration, seg.end - overlap_used)
        adjusted.append(ASRSegment(start=start, end=end, text=text, confidence=seg.confidence, has_timestamps=True))
    return adjusted


class TranscriptionPipeline:
    """Coordinates audio extraction, immutable per-task staging, overlap caching, ASR, and safe cleanup."""

    def __init__(
        self,
        store: LiveScribeStore,
        ram_buffer: RamBufferGuard,
        glossary: GlossaryRegistry,
        config: AppConfig,
        *,
        asr_adapter: Optional[ASRAdapter] = None,
    ) -> None:
        self.store = store
        self.ram_buffer = ram_buffer
        self.glossary = glossary
        self.config = config
        self.asr = asr_adapter or create_asr_adapter(config)

    def _tail_cache_path(self, session_id: str) -> Path:
        tail_dir = self.ram_buffer.buffer_dir / ".overlap_tails"
        tail_dir.mkdir(parents=True, exist_ok=True)
        return tail_dir / f"{sanitize_identifier(session_id)}.tail.wav"

    def clear_overlap_tail(self, session_id: str) -> None:
        tail = self._tail_cache_path(session_id)
        tail.unlink(missing_ok=True)

    def _save_overlap_tail(self, source_media: Path, session_id: str, duration: float) -> Optional[Path]:
        """Persist a compact (~256 KB) 16kHz mono tail WAV; always invalidate stale tail on any error."""
        tail_path: Optional[Path] = None
        tmp_path: Optional[Path] = None
        try:
            tail_path = self._tail_cache_path(session_id)
            tmp_path = tail_path.with_suffix(".tmp.wav")
            overlap = self.config.overlap_seconds
            if overlap <= 0.0 or duration <= 0.0 or shutil.which(self.config.ffmpeg_bin) is None:
                tail_path.unlink(missing_ok=True)
                return None
            tail_len = min(overlap, duration)
            start_at = max(0.0, duration - tail_len)
            cmd = [
                self.config.ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start_at:.3f}",
                "-i",
                str(source_media),
                "-vn",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(tmp_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 44:
                tmp_path.replace(tail_path)
                return tail_path
        except Exception as exc:
            logger.warning("Overlap tail extraction failed for %s: %s", session_id, redact_secrets(str(exc)))
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        if tail_path is not None:
            try:
                tail_path.unlink(missing_ok=True)
            except OSError:
                pass
        return None

    def probe_duration(self, media_path: Path) -> float:
        try:
            proc = subprocess.run(
                [
                    self.config.ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(media_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return max(0.0, float(proc.stdout.strip()))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        return 0.0

    def prepare_wav_with_overlap(
        self,
        segment_path: Path,
        previous_path: Optional[Path],
        work_dir: Path,
        *,
        overlap_seconds: Optional[float] = None,
        output_name: Optional[str] = None,
    ) -> tuple[Path, float, float]:
        """Convert *segment_path* to 16kHz mono PCM WAV, optionally prepending tail audio from *previous_path*."""
        overlap = self.config.overlap_seconds if overlap_seconds is None else max(0.0, float(overlap_seconds))
        current_duration = self.probe_duration(segment_path)
        output_wav = work_dir / (output_name or f"{segment_path.stem}.16k.wav")

        if segment_path.suffix.lower() == ".wav" and (
            previous_path is None or not previous_path.exists() or overlap <= 0
        ):
            if shutil.which(self.config.ffmpeg_bin) is None:
                shutil.copyfile(segment_path, output_wav)
                return output_wav, 0.0, current_duration

        if previous_path is None or not previous_path.exists() or overlap <= 0:
            cmd = [
                self.config.ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(segment_path),
                "-vn",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(output_wav),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg decode failed: {redact_secrets(proc.stderr[-300:])}")
            return output_wav, 0.0, current_duration

        prev_duration = self.probe_duration(previous_path)
        overlap_used = min(overlap, prev_duration)
        if overlap_used <= 0.0:
            return self.prepare_wav_with_overlap(
                segment_path,
                None,
                work_dir,
                overlap_seconds=0.0,
                output_name=output_name,
            )

        prev_start = max(0.0, prev_duration - overlap_used)
        cmd = [
            self.config.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{prev_start:.3f}",
            "-i",
            str(previous_path),
            "-i",
            str(segment_path),
            "-filter_complex",
            "[0:a][1:a]concat=n=2:v=0:a=1[out]",
            "-map",
            "[out]",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg overlap concat failed: {redact_secrets(proc.stderr[-300:])}")
        return output_wav, overlap_used, current_duration

    def _should_delete_source(
        self,
        resolved: Path,
        *,
        in_buffer: bool,
        cleanup_source: bool,
        channel_name: Optional[str],
    ) -> bool:
        """Enforce buffered auto_cleanup & preserved_channels retention policy while keeping external watch deletion separate (R10-P1-02)."""
        if not cleanup_source:
            return False
        if in_buffer:
            if not self.ram_buffer.auto_cleanup:
                return False
            if self.ram_buffer._is_preserved(resolved, channel_name):
                return False
        return True

    def cleanup_media_file(
        self,
        media_path: Path,
        *,
        session_id: str,
        channel_name: Optional[str] = None,
        allowed_external_roots: Optional[list[Path]] = None,
        expected_generation: Optional[tuple[int, int, str]] = None,
        authorized_recording_lease_id: Optional[str] = None,
    ) -> int:
        """Delete a transcribed media file safely, honoring buffer retention policy & all active leases (R9-P0-01, R9-P1-02, R10-P1-02)."""
        resolved = Path(media_path).resolve()
        if not resolved.exists():
            return 0

        in_buffer = False
        try:
            ensure_within_root(resolved, [self.ram_buffer.buffer_dir])
            in_buffer = True
        except (ValueError, PermissionError):
            in_buffer = False

        # Apply buffered retention policy BEFORE selecting either deletion branch (fixes R10-P1-02!)
        if in_buffer:
            if not self.ram_buffer.auto_cleanup or self.ram_buffer._is_preserved(resolved, channel_name):
                return 0
            if self.ram_buffer.is_active(resolved):
                return 0

        if expected_generation is not None:
            roots: list[Path] = [self.ram_buffer.buffer_dir]
            if allowed_external_roots:
                roots.extend(allowed_external_roots)
            freed, _reason = self.store.delete_file_if_unprotected_serialized(
                resolved,
                allowed_roots=roots,
                buffer_dir=self.ram_buffer.buffer_dir,
                expected_generation=expected_generation,
                authorized_recording_lease_id=authorized_recording_lease_id,
            )
            if freed > 0:
                self.store.update_session(session_id, cleaned_bytes_delta=freed)
                self.store.record_cleanup_event(
                    {
                        "reason": "post_transcription",
                        "deleted_count": 1,
                        "freed_bytes": freed,
                        "remaining_bytes": self.ram_buffer.current_usage_bytes(),
                    }
                )
            return freed

        if not in_buffer:
            return 0

        try:
            if self.ram_buffer._evict_callback is not None:
                report = self.ram_buffer.cleanup_after_transcription(resolved, channel_name=channel_name)
                if report.freed_bytes > 0:
                    self.store.update_session(session_id, cleaned_bytes_delta=report.freed_bytes)
                return report.freed_bytes
            freed, _reason = self.store.delete_file_if_unprotected_serialized(
                resolved,
                allowed_roots=[self.ram_buffer.buffer_dir],
                buffer_dir=self.ram_buffer.buffer_dir,
                authorized_recording_lease_id=authorized_recording_lease_id,
            )
            if freed > 0:
                self.store.update_session(session_id, cleaned_bytes_delta=freed)
                self.store.record_cleanup_event(
                    {
                        "reason": "post_transcription",
                        "deleted_count": 1,
                        "freed_bytes": freed,
                        "remaining_bytes": self.ram_buffer.current_usage_bytes(),
                    }
                )
            return freed
        except (ValueError, PermissionError):
            return 0

    def process_segment(
        self,
        session_id: str,
        segment_path: Path,
        *,
        chunk_index: int = 0,
        previous_path: Optional[Path] = None,
        prior_duration: float = 0.0,
        cleanup_source: bool = True,
        allowed_external_roots: Optional[list[Path]] = None,
        dispatch_to_workers: bool = False,
        source_identity: Optional[tuple[Path, int, int, str, str]] = None,
        is_retry: bool = False,
        authorized_recording_lease_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Transcribe one sealed audio/video segment locally or stage an immutable task for LAN GPU workers."""
        session = self.store.get_session(session_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")

        resolved = Path(segment_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Segment file not found: {resolved}")

        in_buffer = False
        try:
            resolved.relative_to(self.ram_buffer.buffer_dir)
            in_buffer = True
        except ValueError:
            in_buffer = False

        # Prefer independent cached overlap tail (never use a newer unrelated tail on retries!)
        cached_tail = self._tail_cache_path(session_id)
        if is_retry:
            effective_prev: Optional[Path] = None
        elif cached_tail.is_file():
            effective_prev = cached_tail
        elif previous_path is not None and previous_path.exists():
            effective_prev = previous_path
        else:
            effective_prev = None

        if dispatch_to_workers:
            # Always stage into immutable, unique per-task paths with a pre-registered SQLite 'staging'
            # reservation protecting BOTH the private snapshot and the final output path (R6-P1-04)
            # plus a renewable staging lease heartbeat for long FFmpeg conversions (R6-P1-01).
            task_id = f"tsk_{uuid.uuid4().hex[:12]}"
            staged_dir = self.ram_buffer.buffer_dir / "queued" / sanitize_identifier(session_id)
            staged_dir.mkdir(parents=True, exist_ok=True)
            will_convert = bool(effective_prev is not None and self.config.overlap_seconds > 0 and shutil.which(self.config.ffmpeg_bin))
            ext = ".16k.wav" if will_convert else (resolved.suffix.lower() or ".wav")
            staged_name = f"{task_id}_{chunk_index:04d}{ext}"
            target = staged_dir / staged_name
            rel_path = str(target.relative_to(self.ram_buffer.buffer_dir))
            snapshot_path = staged_dir / f".snap_{task_id}{resolved.suffix.lower() or '.wav'}"
            snapshot_rel = str(snapshot_path.relative_to(self.ram_buffer.buffer_dir))

            if source_identity is not None:
                src_path_str = str(source_identity[0].resolve())
                src_size = int(source_identity[1])
                src_mtime = int(source_identity[2])
                src_sha256 = str(source_identity[3])
                src_claim = str(source_identity[4])
            else:
                st = resolved.stat()
                src_path_str = str(resolved)
                src_size = st.st_size
                src_mtime = st.st_mtime_ns
                src_sha256 = compute_file_sha256(resolved)
                src_claim = ""

            allow_delete_original = self._should_delete_source(
                resolved,
                in_buffer=in_buffer,
                cleanup_source=cleanup_source,
                channel_name=session["channel_name"],
            )
            # Phase 1: Durably reserve BOTH final and snapshot paths in SQLite BEFORE writing bytes!
            self.store.enqueue_worker_task(
                session_id=session_id,
                chunk_index=chunk_index,
                segment_rel_path=rel_path,
                staging_snapshot_rel_path=snapshot_rel,
                duration_sec=0.0,
                time_offset_sec=prior_duration,
                overlap_sec=0.0,
                domain_pack=session["domain_pack"],
                source_file_path=src_path_str,
                source_size_bytes=src_size,
                source_mtime_ns=src_mtime,
                source_sha256=src_sha256,
                source_claim_id=src_claim,
                delete_original_on_complete=allow_delete_original,
                initial_status="staging",
                task_id=task_id,
            )

            stage_hb_stop = threading.Event()
            stage_lease_lost = threading.Event()
            stage_ttl = 180.0
            stage_interval = 45.0
            stage_safety = 10.0

            def _renew_staging_lease() -> None:
                deadline = time.monotonic() + stage_ttl
                attempt = 0
                wait_sec = stage_interval
                while not stage_hb_stop.wait(wait_sec):
                    now_pre = time.monotonic()
                    safe_deadline = deadline - stage_safety
                    if now_pre >= safe_deadline:
                        logger.error("Staging lease lifetime exhausted before renewal for %s", task_id)
                        stage_lease_lost.set()
                        break
                    attempt_deadline = min(safe_deadline, now_pre + 5.0)
                    try:
                        ok = self.store.renew_staged_worker_task(
                            task_id,
                            staging_ttl_seconds=int(stage_ttl),
                            deadline_monotonic=attempt_deadline,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Staging lease renewal error for %s: %s",
                            task_id,
                            redact_secrets(str(exc)),
                        )
                        remaining = deadline - time.monotonic()
                        if remaining <= stage_safety:
                            logger.error("Staging lease renewal exhausted before expiry for %s", task_id)
                            stage_lease_lost.set()
                            break
                        attempt += 1
                        wait_sec = min(2.0 * (2 ** (attempt - 1)), max(0.05, (remaining - stage_safety) / 2.0))
                        continue
                    if not ok or time.monotonic() >= deadline:
                        logger.error("Staging lease ownership lost for %s", task_id)
                        stage_lease_lost.set()
                        break
                    deadline = time.monotonic() + stage_ttl
                    attempt = 0
                    wait_sec = stage_interval

            stage_hb_thread = threading.Thread(
                target=_renew_staging_lease,
                name="livescribe-staging-hb",
                daemon=True,
            )
            stage_hb_thread.start()

            published = False
            self.ram_buffer.mark_active(snapshot_path)
            try:
                # Copy source into the pre-reserved private snapshot FIRST and verify SHA-256 matches
                # the claimed generation before FFmpeg conversion or publication (R5-P1-03 & R6-P1-04).
                shutil.copyfile(resolved, snapshot_path)
                if compute_file_sha256(snapshot_path) != src_sha256:
                    raise RuntimeError(f"Source file changed during staging: {resolved.name}")

                overlap_used = 0.0
                if will_convert:
                    target, overlap_used, seg_duration = self.prepare_wav_with_overlap(
                        snapshot_path,
                        effective_prev,
                        staged_dir,
                        output_name=staged_name,
                    )
                else:
                    seg_duration = self.probe_duration(snapshot_path)
                    snapshot_path.replace(target)

                # Phase 2: Publish staged task to 'pending' atomically
                if stage_lease_lost.is_set():
                    raise PermissionError(f"Staging lease lost before publishing {task_id}")
                task = self.store.publish_staged_worker_task(
                    task_id,
                    duration_sec=seg_duration,
                    overlap_sec=overlap_used,
                )
                published = True
                stage_hb_stop.set()

                # Refresh overlap tail from the exact un-concatenated verified chunk (fixes R6-P2-01!):
                # when will_convert=True, snapshot_path is the exact current chunk (duration == seg_duration);
                # when will_convert=False, target IS the un-concatenated snapshot (overlap_used == 0.0).
                if not is_retry:
                    try:
                        tail_source = snapshot_path if (will_convert and snapshot_path.is_file()) else target
                        self._save_overlap_tail(tail_source, session_id, seg_duration)
                    except Exception as exc:
                        logger.warning("Post-publish overlap tail refresh skipped: %s", redact_secrets(str(exc)))
            except Exception:
                stage_hb_stop.set()
                if not published:
                    self.store.abort_staged_worker_task(task_id)
                    for cleanup_p in (snapshot_path, target):
                        try:
                            cleanup_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                raise
            finally:
                stage_hb_stop.set()
                stage_hb_thread.join(timeout=1.0)
                self.ram_buffer.unmark_active(snapshot_path)
                try:
                    snapshot_path.unlink(missing_ok=True)
                except OSError:
                    pass

            try:
                self.ram_buffer.enforce_budget()
            except Exception as exc:
                logger.debug("Post-dispatch budget check skipped: %s", exc)

            return {
                "mode": "distributed",
                "task": task,
                "segment_duration_sec": round(seg_duration, 2),
                "overlap_used_sec": round(overlap_used, 2),
                "cleaned_bytes": 0,
            }

        # Local transcription mode (fixes R6-P1-02 & R6-P1-03):
        # Always copy resolved into a private verified snapshot BEFORE FFmpeg/ASR and overlap-tail extraction,
        # register buffer-resident work files in active_temp_paths for cross-process eviction immunity,
        # and renew both the watch claim and temp-path lease on a 45s heartbeat.
        # Capture source generation for direct local transcription as well (fixes R10-P1-03!)
        if source_identity is not None:
            local_src_size = int(source_identity[1])
            local_src_mtime = int(source_identity[2])
            expected_sha = str(source_identity[3])
        else:
            pre_st = resolved.stat()
            local_src_size = pre_st.st_size
            local_src_mtime = pre_st.st_mtime_ns
            expected_sha = compute_file_sha256(resolved)

        should_persist_retention = bool(
            in_buffer
            and (
                not self.ram_buffer.auto_cleanup
                or self.ram_buffer._is_preserved(resolved, session["channel_name"])
            )
        )
        # Persist durable retention intent BEFORE starting transcription for protected buffered originals
        # so even a crash or failed post-commit promotion past the 180s temp-lease TTL can never lose protection (R13-P1-01!)
        if should_persist_retention:
            self.store.mark_retained_original(
                resolved,
                session_id=session_id,
                size_bytes=local_src_size,
                mtime_ns=local_src_mtime,
                sha256=expected_sha,
                mark_completed=False,
            )

        temp_base = self.ram_buffer.buffer_dir / ".work" if self.ram_buffer.buffer_dir.exists() else None
        if temp_base is not None:
            temp_base.mkdir(parents=True, exist_ok=True)

        work_dir = Path(tempfile.mkdtemp(prefix="ls_seg_", dir=temp_base))
        snapshot_path = work_dir / f"snap{resolved.suffix.lower() or '.wav'}"
        wav_name = f"{resolved.stem}.16k.wav"
        expected_wav_path = work_dir / wav_name

        local_lease_id = f"loc_{uuid.uuid4().hex[:10]}"
        temp_rels: list[str] = []
        nondisposable_rels: list[str] = []
        active_buffer_paths: list[Path] = []
        w_path = source_identity[0] if (source_identity is not None and source_identity[4]) else None
        w_claim = source_identity[4] if (source_identity is not None and source_identity[4]) else ""
        if in_buffer:
            self.ram_buffer.mark_active(resolved)
            active_buffer_paths.append(resolved)
            # Direct (non-watcher) local processing of a buffered recording registers its own per-operation
            # non-disposable lease so concurrent operations never cancel each other's protection (R8-P1-01).
            if not w_claim:
                try:
                    nondisposable_rels.append(str(resolved.relative_to(self.ram_buffer.buffer_dir)))
                except ValueError:
                    pass
        if temp_base is not None:
            for p in (snapshot_path, expected_wav_path):
                try:
                    temp_rels.append(str(p.resolve().relative_to(self.ram_buffer.buffer_dir)))
                    self.ram_buffer.mark_active(p)
                    active_buffer_paths.append(p)
                except (ValueError, PermissionError):
                    pass
            if temp_rels:
                self.store.register_temp_paths(temp_rels, lease_id=local_lease_id, ttl_seconds=180, disposable=True)
        if nondisposable_rels:
            self.store.register_temp_paths(nondisposable_rels, lease_id=local_lease_id, ttl_seconds=180, disposable=False)

        all_temp_rels = temp_rels + nondisposable_rels
        expected_temp_count = len(set(all_temp_rels))
        claim_hb_stop = threading.Event()
        local_lease_lost = threading.Event()
        local_lease_error: list[str] = []
        claim_hb_thread: Optional[threading.Thread] = None
        if w_claim or all_temp_rels:
            local_ttl = 180.0
            local_interval = 45.0
            local_safety = 10.0

            def _renew_local_leases() -> None:
                deadline = time.monotonic() + local_ttl
                attempt = 0
                wait_sec = local_interval
                while not claim_hb_stop.wait(wait_sec):
                    now_pre = time.monotonic()
                    safe_deadline = deadline - local_safety
                    if now_pre >= safe_deadline:
                        msg = "Local lease lifetime exhausted before renewal"
                        logger.error(msg)
                        local_lease_error.append(msg)
                        local_lease_lost.set()
                        break
                    # Single shared absolute monotonic deadline across both temp-path and watch-claim renewals (R11-P1-02)
                    attempt_deadline = min(safe_deadline, now_pre + 5.0)
                    try:
                        if all_temp_rels:
                            renewed_cnt = self.store.renew_temp_paths(
                                all_temp_rels,
                                lease_id=local_lease_id,
                                ttl_seconds=int(local_ttl),
                                deadline_monotonic=attempt_deadline,
                            )
                            if renewed_cnt < expected_temp_count:
                                msg = f"Local temp lease ownership lost ({renewed_cnt}/{expected_temp_count})"
                                logger.error(msg)
                                local_lease_error.append(msg)
                                local_lease_lost.set()
                                break
                        if w_path is not None and w_claim:
                            if not self.store.renew_watched_file_claim(
                                w_path,
                                w_claim,
                                deadline_monotonic=attempt_deadline,
                            ):
                                msg = "Local watched-file claim ownership lost during renewal"
                                logger.error(msg)
                                local_lease_error.append(msg)
                                local_lease_lost.set()
                                break
                    except Exception as exc:
                        redacted = redact_secrets(str(exc))
                        logger.warning("Local lease renewal transient error: %s", redacted)
                        remaining = deadline - time.monotonic()
                        if remaining <= local_safety:
                            msg = f"Local lease renewal failed before expiry: {redacted}"
                            logger.error(msg)
                            local_lease_error.append(msg)
                            local_lease_lost.set()
                            break
                        attempt += 1
                        wait_sec = min(2.0 * (2 ** (attempt - 1)), max(0.05, (remaining - local_safety) / 2.0))
                        continue
                    if time.monotonic() >= deadline:
                        msg = "Local lease renewal completed past deadline"
                        logger.error(msg)
                        local_lease_error.append(msg)
                        local_lease_lost.set()
                        break
                    deadline = time.monotonic() + local_ttl
                    attempt = 0
                    wait_sec = local_interval

            claim_hb_thread = threading.Thread(target=_renew_local_leases, name="livescribe-claim-hb", daemon=True)
            claim_hb_thread.start()

        temp_leases_released = False
        retention_persist_failed = False

        pack = self.glossary.get(session["domain_pack"])
        initial_prompt = pack.build_whisper_prompt()
        try:
            shutil.copyfile(resolved, snapshot_path)
            if expected_sha and compute_file_sha256(snapshot_path) != expected_sha:
                raise RuntimeError(f"Source file changed before local transcription: {resolved.name}")

            wav_path, overlap_used, seg_duration = self.prepare_wav_with_overlap(
                snapshot_path,
                effective_prev,
                work_dir,
                output_name=wav_name,
            )
            asr_res = self.asr.transcribe(
                wav_path,
                language=self.config.whisper_language,
                initial_prompt=initial_prompt,
            )
            if local_lease_lost.is_set():
                raise PermissionError(local_lease_error[0] if local_lease_error else "Local protection lease lost")

            trimmed = trim_overlap_segments(
                asr_res.segments,
                overlap_used=overlap_used,
                prior_duration=prior_duration,
                segment_duration=seg_duration,
            )

            # Single atomic transaction: verify continued claim ownership -> commit segments ->
            # advance monotonic session media_cursor_sec (even for silent chunks, R6-P1-03) -> complete claim.
            batch_items: list[dict[str, Any]] = []
            for seg in trimmed:
                corrected, spans = self.glossary.correct_text(seg.text, session["domain_pack"])
                batch_items.append(
                    {
                        "text": corrected,
                        "raw_text": seg.text,
                        "start_sec": seg.start,
                        "end_sec": seg.end,
                        "chunk_index": chunk_index,
                        "corrections": [sp.to_dict() for sp in spans],
                        "confidence": seg.confidence,
                    }
                )
            watch_tuple = (
                (source_identity[0], source_identity[1], source_identity[2], source_identity[4])
                if (source_identity is not None and source_identity[4])
                else None
            )
            direct_gen = (
                (resolved, local_src_size, local_src_mtime, expected_sha)
                if watch_tuple is None
                else None
            )
            dup_info: dict[str, Any] = {}
            ingested_segments = self.store.add_segments_batch(
                session_id,
                batch_items,
                chunk_index=chunk_index,
                watch_completion=watch_tuple,
                direct_generation=direct_gen,
                persist_retention=should_persist_retention,
                duplicate_out=dup_info,
                expected_chunk_offset_sec=prior_duration,
                chunk_end_sec=prior_duration + seg_duration,
                chunk_duration_sec=seg_duration,
            )

            # Extract overlap tail from the verified private snapshot (never re-reading mutable resolved, R6-P1-02!)
            if not is_retry:
                try:
                    self._save_overlap_tail(snapshot_path, session_id, seg_duration)
                except Exception as exc:
                    logger.warning("Post-commit overlap tail refresh skipped: %s", redact_secrets(str(exc)))

            # Atomically promote temporary lease -> durable retain_original=1 in ONE write transaction BEFORE
            # surrendering temporary protection so zero eviction gap exists (fixes R12-P1-01!).
            if should_persist_retention:
                try:
                    self.store.promote_temp_lease_to_retained_original(
                        resolved,
                        temp_rel_paths=all_temp_rels,
                        lease_id=local_lease_id,
                        session_id=session_id,
                        size_bytes=local_src_size,
                        mtime_ns=local_src_mtime,
                        sha256=expected_sha,
                    )
                    temp_leases_released = True
                except Exception:
                    retention_persist_failed = True
                    raise
        finally:
            claim_hb_stop.set()
            if claim_hb_thread is not None:
                claim_hb_thread.join(timeout=1.0)
            for p in active_buffer_paths:
                # If durable retention persistence failed, keep in-memory protection on the original too
                if retention_persist_failed and p == resolved:
                    continue
                self.ram_buffer.unmark_active(p)
            if not temp_leases_released:
                rels_to_release = temp_rels if retention_persist_failed else all_temp_rels
                if rels_to_release:
                    try:
                        self.store.unregister_temp_paths(rels_to_release, lease_id=local_lease_id)
                    except Exception:
                        pass
            shutil.rmtree(work_dir, ignore_errors=True)

        cleaned_bytes = 0
        if cleanup_source:
            try:
                # Always supply verified generation (size, mtime_ns, sha256) so post-snapshot replacements survive (R10-P1-03!)
                gen = (local_src_size, local_src_mtime, expected_sha)
                cleaned_bytes = self.cleanup_media_file(
                    resolved,
                    session_id=session_id,
                    channel_name=session["channel_name"],
                    allowed_external_roots=allowed_external_roots,
                    expected_generation=gen,
                    authorized_recording_lease_id=authorized_recording_lease_id,
                )
            except Exception as exc:
                logger.warning("Post-commit local cleanup skipped: %s", redact_secrets(str(exc)))
        try:
            self.ram_buffer.enforce_budget()
        except Exception as exc:
            logger.debug("Post-commit budget check skipped: %s", exc)

        return {
            "mode": "local",
            "backend": asr_res.backend,
            "model": asr_res.model,
            "segment_duration_sec": round(seg_duration, 2),
            "overlap_used_sec": round(overlap_used, 2),
            "ingested_count": len(ingested_segments),
            "cleaned_bytes": cleaned_bytes,
            "duplicate": bool(dup_info.get("duplicate", False)),
            "existing_session_id": str(dup_info.get("existing_session_id") or ""),
            "segments": ingested_segments,
        }


class StreamCaptureWorker:
    """Audio-only rolling HLS/RTMP/FLV segment recorder backed by FFmpeg segment_list publication."""

    def __init__(
        self,
        *,
        stream_url: str,
        channel_name: str,
        session_id: str,
        ram_buffer: RamBufferGuard,
        config: AppConfig,
        store: Optional[LiveScribeStore] = None,
        lease_ttl_seconds: int = 120,
        lease_renew_interval: Optional[float] = None,
        lease_retry_backoff: float = 2.0,
        terminate_timeout: float = 5.0,
        kill_wait_timeout: float = 3.0,
        clock: Any = None,
        utc_now_provider: Optional[Any] = None,
    ) -> None:
        self.stream_url = validate_stream_url(stream_url)
        self.channel_name = channel_name
        self.session_id = session_id
        self.ram_buffer = ram_buffer
        self.config = config
        self.store = store
        self.lease_ttl_seconds = max(30, int(lease_ttl_seconds))
        self.lease_renew_interval = (
            max(0.01, float(lease_renew_interval))
            if lease_renew_interval is not None
            else max(10.0, self.lease_ttl_seconds / 4.0)
        )
        self.lease_retry_backoff = max(0.01, float(lease_retry_backoff))
        self.terminate_timeout = max(0.05, float(terminate_timeout))
        self.kill_wait_timeout = max(0.05, float(kill_wait_timeout))
        self._clock = clock or time.monotonic
        self._utc_now_provider = utc_now_provider
        self.output_dir = ram_buffer.buffer_dir / sanitize_identifier(session_id)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.segment_list_path = self.output_dir / ".sealed_segments.list"
        self._proc: Optional[subprocess.Popen[str]] = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._drain_thread: Optional[threading.Thread] = None
        self._recording_lease_id: Optional[str] = None
        self._lease_stop = threading.Event()
        self._lease_lost = threading.Event()
        self._termination_failed = threading.Event()
        self._lease_error: str = ""
        self._last_lease_renewed_at: float = 0.0
        self._lease_thread: Optional[threading.Thread] = None

    @property
    def recording_lease_id(self) -> Optional[str]:
        return self._recording_lease_id

    @property
    def lease_lost(self) -> bool:
        return self._lease_lost.is_set()

    @property
    def termination_failed(self) -> bool:
        return self._termination_failed.is_set()

    @property
    def process_exited(self) -> bool:
        return self._proc is None or self._proc.poll() is not None

    @property
    def lease_error(self) -> str:
        return self._lease_error

    @property
    def last_lease_renewed_at(self) -> float:
        return self._last_lease_renewed_at

    def build_ffmpeg_command(self) -> list[str]:
        """Build safe list-form FFmpeg command publishing sealed segments explicitly via -segment_list."""
        prefix = sanitize_identifier(self.channel_name, "stream")
        pattern = str(self.output_dir / f"{prefix}_%03d.wav")
        return [
            self.config.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-reconnect_delay_max",
            "5",
            "-i",
            self.stream_url,
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            "-f",
            "segment",
            "-segment_time",
            str(self.config.segment_seconds),
            "-segment_list",
            str(self.segment_list_path),
            "-segment_list_type",
            "flat",
            "-reset_timestamps",
            "1",
            pattern,
        ]

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                cleaned = redact_secrets(line.rstrip())
                if cleaned:
                    self._stderr_tail.append(cleaned)
                    logger.debug("ffmpeg[%s]: %s", self.session_id, cleaned)
        except OSError:
            pass

    def _terminate_ffmpeg_only(self) -> bool:
        """Terminate FFmpeg and wait for confirmed exit (including wait() after kill(), fixes R10-P0-01)."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return True
        try:
            proc.terminate()
            proc.wait(timeout=self.terminate_timeout)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=self.kill_wait_timeout)
            except (subprocess.TimeoutExpired, OSError):
                pass
        except OSError:
            pass
        confirmed = proc.poll() is not None
        if not confirmed:
            self._termination_failed.set()
        return confirmed

    def _persist_unresolved_with_retries(self) -> bool:
        """Persist non-expiring unresolved live-writer state with bounded transient retries (fixes R13-P0-01)."""
        if not self._recording_lease_id or self.store is None:
            self._lease_error = f"Recording lease {self._recording_lease_id} unavailable to mark unresolved"
            logger.error("%s (session=%s)", self._lease_error, self.session_id)
            return False
        last_err = ""
        for attempt in range(5):
            try:
                if self.store.mark_recording_lease_unresolved(self._recording_lease_id):
                    logger.error(
                        "FFmpeg exit not confirmed for session %s; marked recording lease %s unresolved until confirmed exit or admin recovery",
                        self.session_id,
                        self._recording_lease_id,
                    )
                    return True
                last_err = f"Recording lease {self._recording_lease_id} could not be marked unresolved"
                break
            except Exception as exc:
                last_err = f"Failed to persist unresolved recording lease: {redact_secrets(str(exc))}"
                logger.warning("%s (session=%s, attempt=%d)", last_err, self.session_id, attempt + 1)
                if attempt < 4:
                    time.sleep(min(0.8, 0.05 * (2 ** attempt)))
        if last_err:
            self._lease_error = last_err
            logger.error("%s (session=%s)", self._lease_error, self.session_id)
        return False

    def _terminate_or_mark_unresolved(self) -> bool:
        """Terminate FFmpeg; if exit is not confirmed, immediately persist unresolved lease state (fixes R13-P0-01)."""
        exited = self._terminate_ffmpeg_only()
        if not exited:
            self._persist_unresolved_with_retries()
        return exited

    def _current_utc_iso(self) -> Optional[str]:
        if callable(self._utc_now_provider):
            return str(self._utc_now_provider())
        return None

    def acquire_recording_lease(self, *, now_iso: Optional[str] = None) -> Optional[str]:
        """Register a renewable cross-process recording lease BEFORE FFmpeg writes unsealed segments (R8-P0-01, R9-P1-01, R10-P1-01)."""
        if self.store is None:
            return None
        if self._recording_lease_id is not None:
            return self._recording_lease_id
        out_abs = self.output_dir.resolve()
        list_abs = self.segment_list_path.resolve()
        out_rel = str(out_abs.relative_to(self.ram_buffer.buffer_dir))
        list_rel = str(list_abs.relative_to(self.ram_buffer.buffer_dir))
        eff_now = now_iso if now_iso is not None else self._current_utc_iso()
        lid = self.store.register_recording_lease(
            session_id=self.session_id,
            output_dir_rel=out_rel,
            output_dir_abs=str(out_abs),
            segment_list_rel=list_rel,
            segment_list_abs=str(list_abs),
            ttl_seconds=self.lease_ttl_seconds,
            now_iso=eff_now,
        )
        self._recording_lease_id = lid
        self._lease_stop.clear()
        self._lease_lost.clear()
        self._termination_failed.clear()
        self._lease_error = ""
        self._last_lease_renewed_at = float(self._clock())
        # Safety margin explicitly accounts for graceful + kill process termination budget (fixes R10-P1-01)
        termination_budget = self.terminate_timeout + self.kill_wait_timeout
        safety_margin = min(max(termination_budget + 2.0, 5.0), self.lease_ttl_seconds * 0.4)

        def _renew_loop() -> None:
            deadline = self._last_lease_renewed_at + float(self.lease_ttl_seconds)
            attempt = 0
            wait_sec = self.lease_renew_interval
            while not self._lease_stop.wait(wait_sec):
                now_pre = float(self._clock())
                safe_deadline = deadline - safety_margin
                if now_pre >= safe_deadline:
                    self._lease_error = "Recording lease remaining lifetime dropped inside termination safety margin"
                    logger.error("%s (session=%s); stopping capture safely", self._lease_error, self.session_id)
                    self._lease_lost.set()
                    self._terminate_or_mark_unresolved()
                    break
                # Single absolute monotonic deadline bounding Python lock + SQLite busy wait cumulatively (R11-P1-02)
                attempt_deadline = min(safe_deadline, now_pre + 5.0)
                try:
                    ok = bool(
                        self.store is not None
                        and self.store.renew_recording_lease(
                            lid,
                            ttl_seconds=self.lease_ttl_seconds,
                            now_iso=self._current_utc_iso(),
                            deadline_monotonic=attempt_deadline,
                            clock=self._clock,
                        )
                    )
                except Exception as exc:
                    redacted = redact_secrets(str(exc))
                    logger.warning("Recording lease renewal transient error for %s: %s", self.session_id, redacted)
                    remaining = deadline - float(self._clock())
                    if remaining <= safety_margin:
                        self._lease_error = f"Recording lease renewal failed before expiry: {redacted}"
                        logger.error("%s (session=%s); stopping capture safely", self._lease_error, self.session_id)
                        self._lease_lost.set()
                        self._terminate_or_mark_unresolved()
                        break
                    attempt += 1
                    wait_sec = min(
                        self.lease_retry_backoff * (2 ** (attempt - 1)),
                        max(0.01, (remaining - safety_margin) / 2.0),
                    )
                    continue

                now_after = float(self._clock())
                if not ok or now_after >= deadline:
                    self._lease_error = f"Recording lease {lid} expired, missing, or revoked"
                    logger.error("%s (session=%s); stopping capture safely", self._lease_error, self.session_id)
                    self._lease_lost.set()
                    self._terminate_or_mark_unresolved()
                    break

                self._last_lease_renewed_at = now_after
                deadline = self._last_lease_renewed_at + float(self.lease_ttl_seconds)
                attempt = 0
                wait_sec = self.lease_renew_interval

        self._lease_thread = threading.Thread(
            target=_renew_loop,
            name=f"recording-lease-{self.session_id}",
            daemon=True,
        )
        self._lease_thread.start()
        return lid

    def _stop_lease_heartbeat_only(self) -> None:
        self._lease_stop.set()
        if self._lease_thread is not None and self._lease_thread is not threading.current_thread():
            self._lease_thread.join(timeout=1.5)
            self._lease_thread = None

    def release_recording_lease(self, *, force: bool = False) -> bool:
        """Release the recording lease ONLY after confirmed FFmpeg exit unless ``force=True`` (fixes R11-P0-01)."""
        if not force and not self.process_exited:
            return False
        self._stop_lease_heartbeat_only()
        lid = self._recording_lease_id
        self._recording_lease_id = None
        if lid and self.store is not None:
            try:
                self.store.release_recording_lease(lid)
            except Exception as exc:
                logger.debug("Recording lease release skipped for %s: %s", lid, redact_secrets(str(exc)))
        return True

    def start(self) -> subprocess.Popen[str]:
        cmd = self.build_ffmpeg_command()
        logger.info("Starting audio-only segment capture for session %s into %s", self.session_id, self.output_dir)
        self.acquire_recording_lease()
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        except Exception:
            self.release_recording_lease(force=True)
            raise
        self._drain_thread = threading.Thread(
            target=self._drain_stderr,
            args=(self._proc,),
            name=f"ffmpeg-stderr-{self.session_id}",
            daemon=True,
        )
        self._drain_thread.start()
        return self._proc

    def is_running(self) -> bool:
        """Return True whenever FFmpeg process is still alive (decoupled from lease_lost, fixes R10-P0-01)."""
        return self._proc is not None and self._proc.poll() is None

    @property
    def returncode(self) -> Optional[int]:
        return self._proc.poll() if self._proc is not None else None

    @property
    def recent_stderr(self) -> str:
        return "\n".join(self._stderr_tail)

    def stop(self, *, release_lease: bool = True) -> bool:
        """Stop FFmpeg; release recording lease ONLY if exit is confirmed, else persist non-expiring unresolved state (R12-P0-01 & R13-P0-01)."""
        exited = self._terminate_or_mark_unresolved()
        if self._drain_thread is not None:
            self._drain_thread.join(timeout=2.0)
        if release_lease:
            if exited:
                self.release_recording_lease()
            else:
                self._stop_lease_heartbeat_only()
        return exited


class WatchFolderIngester:
    """Watches a local folder or FFmpeg segment_list for sealed segments with durable generation claims."""

    def __init__(
        self,
        watch_dir: Path,
        pipeline: TranscriptionPipeline,
        *,
        domain_pack: str = "tech",
        stability_seconds: float = 2.0,
        poll_interval: float = 2.0,
        dispatch_to_workers: bool = False,
        delete_after_transcribe: bool = False,
        fixed_session_id: Optional[str] = None,
        segment_list_path: Optional[Path] = None,
        recording_lease_provider: Optional[Any] = None,
        can_ingest_unlisted: Optional[Any] = None,
    ) -> None:
        self.watch_dir = Path(watch_dir).resolve()
        self.pipeline = pipeline
        self.domain_pack = domain_pack
        self.stability_seconds = max(0.1, float(stability_seconds))
        self.poll_interval = max(0.5, float(poll_interval))
        self.dispatch_to_workers = dispatch_to_workers
        self.delete_after_transcribe = delete_after_transcribe
        self.fixed_session_id = fixed_session_id
        self.segment_list_path = Path(segment_list_path).resolve() if segment_list_path else None
        if recording_lease_provider is not None and not callable(can_ingest_unlisted):
            raise ValueError(
                "can_ingest_unlisted affirmative exit callback is required when recording_lease_provider is configured"
            )
        self._recording_lease_provider = recording_lease_provider
        self._can_ingest_unlisted = can_ingest_unlisted
        self._seen_sizes: dict[Path, tuple[int, int, float]] = {}
        self._sessions_by_base: dict[str, tuple[str, float]] = {}
        self._stop_event = threading.Event()

    def _read_sealed_segment_names(self) -> set[str]:
        if self.segment_list_path is None or not self.segment_list_path.is_file():
            return set()
        try:
            return {
                Path(line.strip()).name
                for line in self.segment_list_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                if line.strip()
            }
        except OSError:
            return set()

    def flush_deferred_cleanup(self) -> int:
        """Remove any temporary compact overlap-tail files for tracked sessions."""
        for sid, _ in self._sessions_by_base.values():
            self.pipeline.clear_overlap_tail(sid)
        return 0

    def scan_once(
        self,
        *,
        wait_for_stability: bool = False,
        include_unlisted: bool = False,
    ) -> list[dict[str, Any]]:
        results = self._scan_pass(include_unlisted=include_unlisted)
        if wait_for_stability and self._seen_sizes:
            time.sleep(self.stability_seconds + 0.05)
            results.extend(self._scan_pass(include_unlisted=include_unlisted))
        return results

    def _is_internal_artifact_path(self, resolved: Path) -> bool:
        """Exclude LiveScribe internal work, staging-queue, and overlap-cache trees from watcher ingestion (fixes R7-P1-03)."""
        buf_dir = self.pipeline.ram_buffer.buffer_dir.resolve()
        for internal_root in (
            (buf_dir / ".work").resolve(),
            (buf_dir / "queued").resolve(),
            (buf_dir / ".overlap_tails").resolve(),
        ):
            if resolved == internal_root or resolved.is_relative_to(internal_root):
                return True
        try:
            rel_parts = resolved.relative_to(self.watch_dir).parts
        except ValueError:
            rel_parts = resolved.parts
        return any(part.startswith(".") for part in rel_parts)

    def _unlisted_exit_confirmed(self) -> bool:
        """Fail closed whenever recording-lease authorization is configured without an affirmative exit callback (R11-P1-01)."""
        if self._recording_lease_provider is not None:
            return callable(self._can_ingest_unlisted) and bool(self._can_ingest_unlisted())
        if callable(self._can_ingest_unlisted):
            return bool(self._can_ingest_unlisted())
        return True

    def _scan_pass(self, *, include_unlisted: bool = False) -> list[dict[str, Any]]:
        if not self.watch_dir.exists():
            return []
        # Never allow authorized unlisted ingestion unless FFmpeg termination is affirmatively confirmed (R10-P0-01 & R11-P1-01)
        allow_unlisted = bool(include_unlisted) and self._unlisted_exit_confirmed()

        now = time.monotonic()
        results: list[dict[str, Any]] = []
        sealed_names = self._read_sealed_segment_names() if (self.segment_list_path and not allow_unlisted) else None

        candidates = sorted(
            (
                p.resolve()
                for p in self.watch_dir.rglob("*")
                if p.is_file()
                and p.suffix.lower() in MEDIA_SUFFIXES
                and not self._is_internal_artifact_path(p.resolve())
            ),
            key=_natural_segment_sort_key,
        )
        for path in candidates:
            if sealed_names is not None and path.name not in sealed_names:
                continue
            try:
                st = path.stat()
            except OSError:
                continue
            if st.st_size <= 0:
                continue
            if sealed_names is None:
                prev = self._seen_sizes.get(path)
                if prev is None or prev[0] != st.st_size or prev[1] != st.st_mtime_ns:
                    self._seen_sizes[path] = (st.st_size, st.st_mtime_ns, now)
                    continue
                if now - prev[2] < self.stability_seconds:
                    continue

            # Include content SHA-256 in the completed-generation check so equal-size + equal-mtime
            # replacements are NEVER silently skipped (fixes R5-P1-02!).
            try:
                file_sha256 = compute_file_sha256(path)
            except OSError:
                continue
            if self.pipeline.store.is_watched_file_processed(path, st.st_size, st.st_mtime_ns, sha256=file_sha256):
                self._seen_sizes.pop(path, None)
                continue

            base, idx, _ext = parse_segment_identity(path)
            channel_name = path.parent.name if path.parent != self.watch_dir else base
            key = self.fixed_session_id or f"{channel_name}::{base}"

            # Resolve authoritative fixed-session channel BEFORE computing durable retain_original (fixes R11-P1-03!)
            effective_channel = channel_name
            if self.fixed_session_id:
                fixed_sess = self.pipeline.store.get_session(self.fixed_session_id)
                if fixed_sess and fixed_sess.get("channel_name"):
                    effective_channel = str(fixed_sess["channel_name"])

            in_buf_watch = False
            try:
                ensure_within_root(path, [self.pipeline.ram_buffer.buffer_dir])
                in_buf_watch = True
            except (ValueError, PermissionError):
                in_buf_watch = False
            should_retain = not self.pipeline._should_delete_source(
                path,
                in_buffer=in_buf_watch,
                cleanup_source=self.delete_after_transcribe,
                channel_name=effective_channel,
            )
            auth_rec_lease = (
                self._recording_lease_provider()
                if (allow_unlisted and callable(self._recording_lease_provider) and self._unlisted_exit_confirmed())
                else None
            )
            claim_info = self.pipeline.store.claim_watched_file(
                path,
                st.st_size,
                st.st_mtime_ns,
                self.fixed_session_id or "",
                sha256=file_sha256,
                retain_original=should_retain,
                authorized_recording_lease_id=auth_rec_lease,
            )
            if not claim_info:
                self._seen_sizes.pop(path, None)
                continue

            claim_id = str(claim_info["claim_id"])
            preserved_offset = claim_info["preserved_offset_sec"]
            preserved_sid = claim_info["preserved_session_id"]

            try:
                if key not in self._sessions_by_base:
                    target_sid = self.fixed_session_id or preserved_sid
                    if target_sid and self.pipeline.store.get_session(target_sid) is not None:
                        # Reconstruct cursor from ALL durable records (committed + pending tasks + silent chunks, R5-P1-05!)
                        self._sessions_by_base[key] = (
                            target_sid,
                            self.pipeline.store.get_session_timeline_cursor(target_sid),
                        )
                    else:
                        sess = self.pipeline.store.create_session(
                            title=f"{channel_name} — {base}",
                            channel_name=channel_name,
                            source_type="watch_folder",
                            source_ref=str(path.parent),
                            domain_pack=self.domain_pack,
                            status="live",
                            asr_backend=self.pipeline.asr.name,
                            asr_model=self.pipeline.asr.model_name,
                        )
                        self._sessions_by_base[key] = (sess["session_id"], 0.0)

                session_id, _cached_cursor = self._sessions_by_base[key]
                is_retry = preserved_offset is not None
                # Probe duration upfront so concurrent fresh claims reserve disjoint timeline intervals
                # atomically inside attach_claim_timeline() (fixes R24-P1-01, R25-P1-01 & R25-P1-02!).
                probed_dur = max(0.0, float(self.pipeline.probe_duration(path) or 0.0))
                chunk_offset = self.pipeline.store.attach_claim_timeline(
                    path,
                    claim_id,
                    session_id=session_id,
                    chunk_offset_sec=float(preserved_offset) if is_retry else None,
                    chunk_duration_sec=probed_dur,
                )
                self._sessions_by_base[key] = (session_id, chunk_offset)

                res = self.pipeline.process_segment(
                    session_id,
                    path,
                    chunk_index=idx,
                    previous_path=None,
                    prior_duration=chunk_offset,
                    cleanup_source=self.delete_after_transcribe,
                    allowed_external_roots=[self.watch_dir],
                    dispatch_to_workers=self.dispatch_to_workers,
                    source_identity=(path, st.st_size, st.st_mtime_ns, file_sha256, claim_id),
                    is_retry=is_retry,
                    authorized_recording_lease_id=auth_rec_lease,
                )
            except Exception:
                self.pipeline.store.release_watched_file_claim(path, claim_id=claim_id)
                raise

            self._seen_sizes.pop(path, None)
            seg_dur = float(res.get("segment_duration_sec") or 0.0)
            if not res.get("duplicate"):
                self.pipeline.store.attach_claim_timeline(
                    path,
                    claim_id,
                    session_id=session_id,
                    chunk_offset_sec=chunk_offset,
                    chunk_duration_sec=seg_dur,
                )
            next_cursor = self.pipeline.store.get_session_timeline_cursor(session_id)
            self._sessions_by_base[key] = (session_id, next_cursor)
            results.append({"path": str(path), "session_id": session_id, **res})
        return results

    def stop(self) -> None:
        self._stop_event.set()

    def run_forever(self, *, stop_when: Optional[Any] = None) -> None:
        logger.info("Watching %s for sealed media segments (domain=%s)", self.watch_dir, self.domain_pack)
        try:
            while not self._stop_event.is_set():
                try:
                    self.scan_once()
                except Exception as exc:
                    logger.warning("Watch-folder scan error: %s", redact_secrets(str(exc)))
                if callable(stop_when) and stop_when():
                    if self._unlisted_exit_confirmed():
                        self.scan_once(wait_for_stability=True, include_unlisted=True)
                    break
                self._stop_event.wait(self.poll_interval)
        finally:
            self.flush_deferred_cleanup()

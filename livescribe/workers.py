"""Pull-based Distributed LAN GPU Worker coordinator and standalone worker client."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import re
import shutil
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from .asr import ASRAdapter, ASRSegment, create_asr_adapter
from .config import AppConfig
from .glossary import GlossaryRegistry
from .pipeline import trim_overlap_segments
from .ram_buffer import RamBufferGuard
from .security import (
    constant_time_equals,
    ensure_existing_within_roots,
    ensure_within_root,
    generate_token,
    redact_secrets,
    safe_delete_matching_file,
    safe_filename,
    validate_safe_id,
)
from .storage import LiveScribeStore

logger = logging.getLogger(__name__)

_CONTENT_RANGE_TOTAL_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+)$")


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def bind_cross_process_buffer_protection(store: LiveScribeStore, ram_buffer: RamBufferGuard) -> None:
    """Attach single-snapshot protection, recording leases, SQLite-serialized eviction, and abandoned-staging cleanup."""
    store.attach_buffer_dir(ram_buffer.buffer_dir)

    def _protection_snapshot() -> tuple[set[Path], set[Path]]:
        snap = store.buffer_protection_snapshot()
        queued: set[Path] = set()
        immutable: set[Path] = set()
        for rel in snap["queued_rel"]:
            try:
                queued.add(ensure_within_root(rel, [ram_buffer.buffer_dir]))
            except (ValueError, PermissionError):
                continue
        for rel in snap["immutable_rel"]:
            try:
                immutable.add(ensure_within_root(rel, [ram_buffer.buffer_dir]))
            except (ValueError, PermissionError):
                continue
        for raw_abs in snap["immutable_abs"]:
            try:
                immutable.add(ensure_within_root(raw_abs, [ram_buffer.buffer_dir]))
            except (ValueError, PermissionError):
                continue
        # Protect unsealed active FFmpeg recordings covered by unexpired recording_leases (fixes R8-P0-01)
        for lease in snap.get("recording_leases") or []:
            out_abs = str(lease.get("output_dir_abs") or "").strip()
            out_rel = str(lease.get("output_dir_rel") or "").strip()
            out_dir: Optional[Path] = None
            try:
                if out_abs:
                    out_dir = ensure_within_root(out_abs, [ram_buffer.buffer_dir])
                elif out_rel:
                    out_dir = ensure_within_root(out_rel, [ram_buffer.buffer_dir])
            except (ValueError, PermissionError):
                continue
            if out_dir is None or not out_dir.is_dir():
                continue
            sealed = store._read_sealed_names_from_lease(
                ram_buffer.buffer_dir,
                str(lease.get("segment_list_rel") or ""),
                str(lease.get("segment_list_abs") or ""),
            )
            for candidate in out_dir.rglob("*"):
                if candidate.is_file() and candidate.name not in sealed:
                    immutable.add(candidate.resolve())
        return queued, immutable

    def _serialized_evict(candidate_path: Path, allow_queued: bool) -> bool:
        evicted, _reason = store.evict_buffer_file_serialized(
            candidate_path,
            buffer_dir=ram_buffer.buffer_dir,
            allow_queued_eviction=allow_queued,
        )
        return evicted

    ram_buffer.set_protected_paths_provider(
        None,
        snapshot_provider=_protection_snapshot,
        evict_callback=_serialized_evict,
        on_emergency_evict=store.fail_tasks_for_evicted_segment,
        on_reconcile=lambda: store.reconcile_abandoned_staging_tasks(buffer_dir=ram_buffer.buffer_dir),
    )


class WorkerCoordinator:
    """Server-side coordinator for pull-based LAN GPU Whisper workers."""

    def __init__(
        self,
        store: LiveScribeStore,
        ram_buffer: RamBufferGuard,
        glossary: GlossaryRegistry,
        *,
        cluster_token: str,
        lease_seconds: int = 300,
        heartbeat_timeout_seconds: int = 90,
        extra_media_roots: Optional[list[Path]] = None,
    ) -> None:
        if not cluster_token or not cluster_token.strip():
            raise ValueError("WorkerCoordinator requires a non-empty cluster_token")
        self.store = store
        self.ram_buffer = ram_buffer
        self.glossary = glossary
        self.cluster_token = cluster_token.strip()
        self.lease_seconds = max(30, int(lease_seconds))
        self.heartbeat_timeout_seconds = max(15, int(heartbeat_timeout_seconds))
        # Strictly separate read roots (which may include a read-only legacy fallback)
        # from writable deletion roots (NEVER includes the read-only legacy fallback, fixing R5-P1-04!)
        self.delete_roots: list[Path] = [ram_buffer.buffer_dir]
        if extra_media_roots:
            self.delete_roots.extend(Path(p).resolve() for p in extra_media_roots if p is not None)

        self.read_roots: list[Path] = list(self.delete_roots)
        legacy_tmp = (Path(tempfile.gettempdir()) / "livescribe_buffer").resolve()
        if legacy_tmp.exists() and legacy_tmp not in self.read_roots:
            self.read_roots.append(legacy_tmp)
        self.media_roots: list[Path] = self.read_roots

        bind_cross_process_buffer_protection(store, ram_buffer)

    def verify_cluster_token(self, provided_token: Optional[str]) -> bool:
        return constant_time_equals(provided_token, self.cluster_token)

    def verify_worker_auth(self, worker_id: str, provided_token: Optional[str]) -> dict[str, Any]:
        """Strictly require a valid Bearer token (cluster token or registered per-worker token)."""
        if not provided_token:
            raise PermissionError("Missing Bearer token")
        wid = validate_safe_id(worker_id, "worker_id")
        worker = self.store.get_worker(wid)
        if worker is None:
            raise KeyError(f"Worker not registered: {wid}")
        if self.verify_cluster_token(provided_token):
            return worker
        expected_hash = self.store.get_worker_token_hash(wid)
        if expected_hash and constant_time_equals(hash_token(provided_token), expected_hash):
            return worker
        raise PermissionError("Invalid worker token")

    def register_worker(
        self,
        payload: dict[str, Any],
        *,
        cluster_token: Optional[str],
        ip_address: str = "",
    ) -> dict[str, Any]:
        if not self.verify_cluster_token(cluster_token):
            raise PermissionError("Invalid cluster registration token")

        worker_id = validate_safe_id(str(payload.get("worker_id") or ""), "worker_id")
        display_name = str(payload.get("display_name") or worker_id).strip()[:80]
        gpu_class = str(payload.get("gpu_class") or "CPU").strip()[:80]
        gpu_score = max(1, min(1000, int(payload.get("gpu_score") or 50)))
        max_concurrency = max(1, min(16, int(payload.get("max_concurrency") or 1)))
        asr_backend = str(payload.get("asr_backend") or "whisper_cpp").strip()[:40]
        plat = str(payload.get("platform") or "linux").strip()[:40]
        metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}

        worker_token = generate_token("lsw")
        worker = self.store.upsert_worker(
            worker_id=worker_id,
            display_name=display_name,
            gpu_class=gpu_class,
            gpu_score=gpu_score,
            max_concurrency=max_concurrency,
            asr_backend=asr_backend,
            platform=plat,
            token_hash=hash_token(worker_token),
            ip_address=ip_address,
            status="online",
            metrics=metrics,
        )
        return {
            "status": "registered",
            "lease_seconds": self.lease_seconds,
            "worker_token": worker_token,
            "worker": worker,
        }

    def heartbeat(self, payload: dict[str, Any], *, provided_token: Optional[str]) -> dict[str, Any]:
        worker_id = str(payload.get("worker_id") or "")
        self.verify_worker_auth(worker_id, provided_token)
        raw_active = payload.get("active_tasks") or []
        active_tasks = list(raw_active) if isinstance(raw_active, list) else []
        current_load = int(payload.get("current_load") if payload.get("current_load") is not None else len(active_tasks))
        metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}

        renewed = self.store.renew_worker_leases(worker_id, active_tasks, lease_seconds=self.lease_seconds)
        worker = self.store.update_worker_heartbeat(worker_id, current_load=current_load, metrics=metrics)
        requeued = self.store.release_expired_leases()
        return {
            "status": "ok",
            "lease_seconds": self.lease_seconds,
            "renewed_leases": renewed,
            "requeued_expired": len(requeued),
            "worker": worker,
        }

    def pull_task(self, payload: dict[str, Any], *, provided_token: Optional[str]) -> dict[str, Any]:
        worker_id = str(payload.get("worker_id") or "")
        worker = self.verify_worker_auth(worker_id, provided_token)
        self.store.release_expired_leases()

        current_load = int(payload.get("current_load") if payload.get("current_load") is not None else worker["current_load"])
        if current_load >= int(worker["max_concurrency"]):
            return {"task": None, "reason": "worker_at_capacity"}

        task = self.store.lease_next_task(worker_id, lease_seconds=self.lease_seconds)
        if task is None:
            return {"task": None}

        pack = self.glossary.get(task["domain_pack"])
        task["download_url"] = f"/api/workers/tasks/{task['task_id']}/audio"
        task["initial_prompt"] = pack.build_whisper_prompt()
        return {"task": task, "lease_seconds": self.lease_seconds}

    def resolve_task_audio_path(
        self,
        task_id: str,
        *,
        worker_id: Optional[str],
        provided_token: Optional[str],
        lease_token: Optional[str] = None,
    ) -> Path:
        """Authorize a worker and enforce active non-expired lease + lease_token before audio download."""
        if not provided_token:
            raise PermissionError("Missing Bearer token")
        tid = validate_safe_id(task_id, "task_id")

        if worker_id:
            self.verify_worker_auth(worker_id, provided_token)
            task = self.store.verify_task_download_lease(tid, worker_id=worker_id, lease_token=lease_token)
        else:
            task = self.store.verify_task_download_lease(tid, worker_id=None, lease_token=lease_token)
            if not self.verify_cluster_token(provided_token):
                assigned = task.get("assigned_worker_id")
                if not assigned:
                    raise PermissionError("Invalid download token")
                self.verify_worker_auth(assigned, provided_token)

        return ensure_existing_within_roots(task["segment_rel_path"], self.read_roots)

    def _cleanup_post_commit_files(self, task: dict[str, Any]) -> None:
        """Best-effort cleanup executed strictly AFTER atomic SQLite task completion."""
        sess = self.store.get_session(task["session_id"])
        channel_name = sess["channel_name"] if sess else None

        # 1. Clean immutable disposable staged audio copy (NEVER touches original media directly!)
        try:
            audio_path = ensure_within_root(task["segment_rel_path"], [self.ram_buffer.buffer_dir])
            orig_resolved = Path(task["source_file_path"]).resolve() if task.get("source_file_path") else None
            # Extra safeguard: only clean staged copy unconditionally when it is distinct from source_file_path
            if orig_resolved is None or audio_path != orig_resolved:
                report = self.ram_buffer.cleanup_after_transcription(audio_path, channel_name=channel_name)
                if report.freed_bytes > 0:
                    self.store.update_session(task["session_id"], cleaned_bytes_delta=report.freed_bytes)
        except Exception as exc:
            logger.debug("Buffered segment cleanup skipped/deferred for %s: %s", task["task_id"], exc)

        # 2. Clean original media ONLY if deletion was opted in, buffered retention policy permits,
        # serialized protection passes, AND atomic quarantine verifies exact generation + SHA-256 (R10-P1-02)!
        orig_str = str(task.get("source_file_path") or "").strip()
        if orig_str and task.get("delete_original_on_complete"):
            try:
                orig_path = Path(orig_str).resolve()
                in_buf_orig = False
                try:
                    ensure_within_root(orig_path, [self.ram_buffer.buffer_dir])
                    in_buf_orig = True
                except (ValueError, PermissionError):
                    in_buf_orig = False
                if in_buf_orig and (
                    not self.ram_buffer.auto_cleanup
                    or self.ram_buffer._is_preserved(orig_path, channel_name)
                ):
                    return
                freed, _reason = self.store.delete_file_if_unprotected_serialized(
                    orig_path,
                    allowed_roots=self.delete_roots,
                    buffer_dir=self.ram_buffer.buffer_dir,
                    expected_generation=(
                        int(task.get("source_size_bytes") or 0),
                        int(task.get("source_mtime_ns") or 0),
                        str(task.get("source_sha256") or ""),
                    ),
                )
                if freed > 0:
                    self.store.update_session(task["session_id"], cleaned_bytes_delta=freed)
                    self.store.record_cleanup_event(
                        {
                            "reason": "distributed_post_transcription",
                            "deleted_count": 1,
                            "freed_bytes": freed,
                            "remaining_bytes": self.ram_buffer.current_usage_bytes(),
                        }
                    )
            except Exception as exc:
                logger.warning("Post-commit original cleanup skipped for %s: %s", task["task_id"], exc)

    def submit_callback(
        self,
        task_id: str,
        payload: dict[str, Any],
        *,
        provided_token: Optional[str],
    ) -> dict[str, Any]:
        tid = validate_safe_id(task_id, "task_id")
        worker_id = str(payload.get("worker_id") or "")
        self.verify_worker_auth(worker_id, provided_token)

        task = self.store.get_worker_task(tid)
        if task is None:
            raise KeyError(f"Task not found: {tid}")

        status = str(payload.get("status") or "").strip().lower()
        if status not in {"processing", "completed", "failed"}:
            raise ValueError("Callback status must be processing, completed, or failed")

        lease_token = str(payload["lease_token"]) if payload.get("lease_token") is not None else None

        if status == "completed":
            raw_segments = payload.get("segments") or []
            if not isinstance(raw_segments, list):
                raise ValueError("segments must be a list")

            asr_segs: list[ASRSegment] = []
            for seg in raw_segments:
                if not isinstance(seg, dict):
                    continue
                raw_text = str(seg.get("text") or "").strip()
                if not raw_text:
                    continue
                asr_segs.append(
                    ASRSegment(
                        start=float(seg.get("start") or 0.0),
                        end=float(seg.get("end") or seg.get("start") or 0.0),
                        text=raw_text,
                        confidence=float(seg.get("confidence") or 0.95),
                        has_timestamps=bool(seg.get("has_timestamps", True)),
                    )
                )

            # Keep trimmed timestamps segment-relative (prior_duration=0.0) so complete_worker_task_atomic()
            # converts relative -> absolute ONCE using the authoritative in-transaction task offset (fixes R23-P1-01!).
            trimmed = trim_overlap_segments(
                asr_segs,
                overlap_used=float(task.get("overlap_sec") or 0.0),
                prior_duration=0.0,
                segment_duration=float(task.get("duration_sec") or 0.0),
            )

            prepared_records: list[dict[str, Any]] = []
            for seg in trimmed:
                corrected, spans = self.glossary.correct_text(seg.text, task["domain_pack"])
                prepared_records.append(
                    {
                        "raw_text": seg.text,
                        "text": corrected,
                        "start_sec": seg.start,
                        "end_sec": seg.end,
                        "corrections": [s.to_dict() for s in spans],
                        "confidence": seg.confidence,
                    }
                )

            # Step 1: Atomic, lease-validated, generation-checked SQLite commit FIRST
            updated, ingested, already_completed = self.store.complete_worker_task_atomic(
                tid,
                worker_id=worker_id,
                segments=prepared_records,
                lease_token=lease_token,
                segments_are_relative=True,
            )

            # Step 2: Post-commit best-effort cleanup (NEVER fails the already-committed response)
            if not already_completed:
                self._cleanup_post_commit_files(updated)

            return {
                "status": "ok",
                "task": updated,
                "ingested_segments": ingested,
                "idempotent_replay": already_completed,
            }

        updated = self.store.update_worker_task(
            tid,
            worker_id=worker_id,
            status=status,
            progress=payload.get("progress"),
            error_message=str(payload.get("error_message") or ""),
            lease_token=lease_token,
        )
        return {"status": "ok", "task": updated, "ingested_segments": 0}

    def cluster_overview(self, *, mark_stale: bool = True) -> dict[str, Any]:
        requeued = self.store.release_expired_leases()
        if mark_stale:
            self.store.mark_stale_workers_offline(self.heartbeat_timeout_seconds)
        workers = self.store.list_workers()
        tasks = self.store.list_worker_tasks(limit=30)
        counts = self.store.task_status_counts()
        return {
            "lease_seconds": self.lease_seconds,
            "requeued_expired": len(requeued),
            "workers": workers,
            "tasks": tasks,
            "summary": {
                "total_workers": len(workers),
                "online_workers": sum(1 for w in workers if w["status"] in {"online", "busy"}),
                "pending_tasks": counts["pending"],
                "active_tasks": counts["active"],
                "completed_tasks": counts["completed"],
                "failed_tasks": counts["failed"],
            },
        }


class WorkerAgent:
    """Standalone LAN GPU worker client (`livescribe worker --server ...`)."""

    def __init__(
        self,
        *,
        server_url: str,
        cluster_token: str,
        worker_id: Optional[str] = None,
        display_name: Optional[str] = None,
        gpu_class: str = "Local GPU",
        gpu_score: int = 100,
        max_concurrency: int = 1,
        asr_adapter: Optional[ASRAdapter] = None,
        config: Optional[AppConfig] = None,
        poll_interval: float = 3.0,
        heartbeat_interval: float = 25.0,
        temp_dir: Optional[Path] = None,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.cluster_token = cluster_token.strip()
        self.worker_token = self.cluster_token
        self.worker_id = validate_safe_id(
            worker_id or f"worker-{platform.node().lower().replace(' ', '-') or 'node'}",
            "worker_id",
        )
        self.display_name = display_name or self.worker_id
        self.gpu_class = gpu_class
        self.gpu_score = int(gpu_score)
        self.max_concurrency = max(1, int(max_concurrency))
        self.config = config or AppConfig.from_env()
        self.asr = asr_adapter or create_asr_adapter(self.config)
        self.poll_interval = max(0.5, float(poll_interval))
        self.heartbeat_interval = max(5.0, float(heartbeat_interval))
        self.temp_dir = Path(temp_dir) if temp_dir else Path(tempfile.gettempdir()) / "livescribe_worker_tmp"
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self._active_leases: dict[str, str] = {}
        self._stop_event = threading.Event()
        self._hb_running = False

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[dict[str, Any]] = None,
        *,
        token: Optional[str] = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        url = f"{self.server_url}{path}"
        headers = {
            "Authorization": f"Bearer {token or self.worker_token}",
            "Content-Type": "application/json",
            "X-Worker-Id": self.worker_id,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def register(self) -> dict[str, Any]:
        resp = self._request_json(
            "POST",
            "/api/workers/register",
            {
                "worker_id": self.worker_id,
                "display_name": self.display_name,
                "gpu_class": self.gpu_class,
                "gpu_score": self.gpu_score,
                "max_concurrency": self.max_concurrency,
                "asr_backend": self.asr.name,
                "platform": platform.system().lower(),
            },
            token=self.cluster_token,
        )
        if resp.get("worker_token"):
            self.worker_token = str(resp["worker_token"])
        return resp

    def send_heartbeat(self) -> dict[str, Any]:
        active_items = [{"task_id": tid, "lease_token": lt} for tid, lt in list(self._active_leases.items())]
        return self._request_json(
            "POST",
            "/api/workers/heartbeat",
            {
                "worker_id": self.worker_id,
                "active_tasks": active_items,
                "current_load": len(active_items),
                "metrics": {"platform": platform.system().lower()},
            },
        )

    def pull_task(self) -> Optional[dict[str, Any]]:
        resp = self._request_json(
            "POST",
            "/api/workers/pull",
            {
                "worker_id": self.worker_id,
                "current_load": len(self._active_leases),
            },
        )
        return resp.get("task")

    def download_task_audio(self, task: dict[str, Any], dest_dir: Path, *, max_retries: int = 3) -> Path:
        """Download task audio with strict 206 Content-Range offset/length & full-size validation."""
        url = f"{self.server_url}{task['download_url']}"
        filename = safe_filename(Path(task["segment_rel_path"]).name, f"{task['task_id']}.wav")
        local_path = dest_dir / filename
        lease_token = str(task.get("lease_token") or "")
        last_exc: Optional[Exception] = None

        for attempt in range(max_retries):
            try:
                resume_pos = local_path.stat().st_size if local_path.exists() else 0
                headers = {
                    "Authorization": f"Bearer {self.worker_token}",
                    "X-Worker-Id": self.worker_id,
                }
                if lease_token:
                    headers["X-Lease-Token"] = lease_token
                if resume_pos > 0:
                    headers["Range"] = f"bytes={resume_pos}-"

                req = urllib.request.Request(url, headers=headers, method="GET")
                with urllib.request.urlopen(req, timeout=120.0) as resp:
                    raw_cl = resp.headers.get("Content-Length")
                    expected_chunk_len = int(raw_cl.strip()) if (raw_cl and raw_cl.strip().isdigit()) else None

                    if resp.status == 206:
                        cr = (resp.headers.get("Content-Range") or "").strip()
                        m = _CONTENT_RANGE_TOTAL_RE.match(cr)
                        if not m:
                            raise IOError(f"HTTP 206 response missing valid Content-Range header: '{cr}'")
                        r_start, r_end, r_total = int(m.group(1)), int(m.group(2)), int(m.group(3))
                        if r_start != resume_pos or r_end < r_start or r_total <= r_end:
                            raise IOError(
                                f"Inconsistent Content-Range '{cr}' for resume offset {resume_pos}"
                            )
                        range_expected_len = r_end - r_start + 1
                        if expected_chunk_len is not None and expected_chunk_len != range_expected_len:
                            raise IOError(
                                f"Content-Length ({expected_chunk_len}) conflicts with Content-Range length ({range_expected_len})"
                            )
                        expected_chunk_len = range_expected_len
                        expected_total_size: Optional[int] = r_total
                        mode = "ab" if resume_pos > 0 else "wb"
                    elif resp.status == 200:
                        expected_total_size = expected_chunk_len
                        mode = "wb"
                    else:
                        raise IOError(f"Unexpected HTTP status {resp.status} during audio download")

                    received = 0
                    with local_path.open(mode) as handle:
                        while True:
                            chunk = resp.read(65536)
                            if not chunk:
                                break
                            handle.write(chunk)
                            received += len(chunk)

                    if expected_chunk_len is not None and received != expected_chunk_len:
                        raise IOError(
                            f"Truncated audio download: received {received} bytes, expected {expected_chunk_len}"
                        )
                    final_size = local_path.stat().st_size
                    if expected_total_size is not None and final_size != expected_total_size:
                        raise IOError(
                            f"Incomplete audio file: size {final_size} bytes, expected total {expected_total_size}"
                        )
                    if final_size <= 0:
                        raise IOError("Downloaded audio file is empty")
                return local_path
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= max_retries:
                    raise
                self._stop_event.wait(min(5.0, float(2**attempt)))
        raise RuntimeError(f"Audio download failed: {last_exc}")

    def run_once(self) -> str:
        """Pull and process at most one task (with automatic lease heartbeat renewal during long runs).

        Returns ``"idle"`` when queue is empty, ``"completed"`` on success, or ``"failed"`` on error.
        """
        task = self.pull_task()
        if not task:
            return "idle"

        task_id = str(task["task_id"])
        lease_token = str(task.get("lease_token") or "")
        self._active_leases[task_id] = lease_token
        task_dir = self.temp_dir / f"task_{safe_filename(task_id, 'job')}"
        task_dir.mkdir(parents=True, exist_ok=True)
        completion_submitted = False

        local_hb_stop: Optional[threading.Event] = None
        local_hb_thread: Optional[threading.Thread] = None
        if not self._hb_running:
            local_hb_stop = threading.Event()

            def _single_task_hb() -> None:
                assert local_hb_stop is not None
                while not local_hb_stop.wait(self.heartbeat_interval):
                    try:
                        self.send_heartbeat()
                    except Exception as exc:
                        logger.debug("Single-task heartbeat failed: %s", redact_secrets(str(exc)))

            local_hb_thread = threading.Thread(target=_single_task_hb, name="livescribe-once-hb", daemon=True)
            local_hb_thread.start()

        try:
            local_audio = self.download_task_audio(task, task_dir)
            self._request_json(
                "POST",
                f"/api/workers/tasks/{task_id}/callback",
                {
                    "worker_id": self.worker_id,
                    "lease_token": lease_token,
                    "status": "processing",
                    "progress": 30,
                },
            )
            result = self.asr.transcribe(
                local_audio,
                language=self.config.whisper_language,
                initial_prompt=str(task.get("initial_prompt") or ""),
            )
            self._request_json(
                "POST",
                f"/api/workers/tasks/{task_id}/callback",
                {
                    "worker_id": self.worker_id,
                    "lease_token": lease_token,
                    "status": "completed",
                    "progress": 100,
                    "segments": [s.to_dict() for s in result.segments],
                },
            )
            completion_submitted = True
            shutil.rmtree(task_dir, ignore_errors=True)
            return "completed"
        except Exception as exc:
            logger.error("Worker task %s failed: %s", task_id, redact_secrets(str(exc)))
            if not completion_submitted:
                try:
                    self._request_json(
                        "POST",
                        f"/api/workers/tasks/{task_id}/callback",
                        {
                            "worker_id": self.worker_id,
                            "lease_token": lease_token,
                            "status": "failed",
                            "error_message": redact_secrets(str(exc))[:400],
                        },
                    )
                except Exception:
                    pass
            shutil.rmtree(task_dir, ignore_errors=True)
            return "failed"
        finally:
            if local_hb_stop is not None:
                local_hb_stop.set()
            if local_hb_thread is not None:
                local_hb_thread.join(timeout=1.0)
            self._active_leases.pop(task_id, None)

    def stop(self) -> None:
        self._stop_event.set()

    def run_forever(self, *, on_idle: Optional[Callable[[], None]] = None) -> None:
        self.register()
        logger.info("Worker '%s' registered against %s", self.worker_id, self.server_url)
        self._hb_running = True

        def _heartbeat_loop() -> None:
            while not self._stop_event.wait(self.heartbeat_interval):
                try:
                    self.send_heartbeat()
                except Exception as exc:
                    logger.warning("Heartbeat failed: %s", redact_secrets(str(exc)))

        hb_thread = threading.Thread(target=_heartbeat_loop, name="livescribe-worker-hb", daemon=True)
        hb_thread.start()

        backoff = self.poll_interval
        try:
            while not self._stop_event.is_set():
                try:
                    outcome = self.run_once()
                    backoff = self.poll_interval
                    if outcome == "idle":
                        if on_idle:
                            on_idle()
                        self._stop_event.wait(self.poll_interval)
                except (urllib.error.URLError, OSError) as exc:
                    logger.warning("Worker poll error, retrying in %.1fs: %s", backoff, redact_secrets(str(exc)))
                    self._stop_event.wait(backoff)
                    backoff = min(30.0, backoff * 1.5)
        finally:
            self._hb_running = False

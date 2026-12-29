"""Zero-Disk-Bloat RAM/Temp Buffer Manager with background watchdog and cross-process protection."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from .security import QUARANTINE_PREFIX, ensure_within_root

logger = logging.getLogger(__name__)

MEDIA_SUFFIXES = {
    ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".ts", ".mp4", ".flv", ".mkv", ".webm",
}


@dataclass
class BufferCandidate:
    path: str
    kind: str  # "ramfs" | "temp"
    available: bool
    free_mb: float = 0.0
    total_mb: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind,
            "available": self.available,
            "free_mb": round(self.free_mb, 1),
            "total_mb": round(self.total_mb, 1),
            "error": self.error,
        }


@dataclass
class CleanupReport:
    dry_run: bool
    deleted_files: list[str] = field(default_factory=list)
    freed_bytes: int = 0
    preserved_files: int = 0
    remaining_bytes: int = 0
    cap_bytes: int = 0
    reason: str = "policy"

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "deleted_count": len(self.deleted_files),
            "deleted_files": self.deleted_files[:50],
            "freed_bytes": self.freed_bytes,
            "freed_mb": round(self.freed_bytes / (1024 * 1024), 2),
            "preserved_files": self.preserved_files,
            "remaining_bytes": self.remaining_bytes,
            "remaining_mb": round(self.remaining_bytes / (1024 * 1024), 2),
            "cap_mb": round(self.cap_bytes / (1024 * 1024), 1),
            "reason": self.reason,
        }


def probe_memory_storage_candidates() -> list[BufferCandidate]:
    """Probe POSIX shared-memory mounts (/dev/shm, /run/shm) and system temp directory."""
    probes: list[tuple[Path, str]] = []
    if os.name != "nt":
        probes.extend([
            (Path("/dev/shm"), "ramfs"),
            (Path("/run/shm"), "ramfs"),
        ])
    probes.append((Path(tempfile.gettempdir()), "temp"))

    results: list[BufferCandidate] = []
    seen: set[str] = set()
    for base, kind in probes:
        key = str(base)
        if key in seen:
            continue
        seen.add(key)
        if not base.exists() or not base.is_dir():
            results.append(BufferCandidate(path=key, kind=kind, available=False, error="not found"))
            continue
        try:
            usage = shutil.disk_usage(base)
            with tempfile.NamedTemporaryFile(dir=base, prefix=".livescribe_probe_", delete=True):
                pass
            results.append(
                BufferCandidate(
                    path=key,
                    kind=kind,
                    available=True,
                    free_mb=usage.free / (1024 * 1024),
                    total_mb=usage.total / (1024 * 1024),
                )
            )
        except OSError as exc:
            results.append(BufferCandidate(path=key, kind=kind, available=False, error=str(exc)))
    return results


def select_best_buffer_dir(
    explicit_dir: Optional[Path] = None,
    *,
    prefer_ram_disk: bool = True,
    min_free_mb: float = 128.0,
    namespace: Optional[str] = None,
) -> tuple[Path, str]:
    """Select the active segment buffer directory and return ``(path, storage_kind)``."""
    if explicit_dir is not None:
        resolved = Path(explicit_dir).resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        kind = "ramfs" if str(resolved).startswith(("/dev/shm", "/run/shm")) else "custom"
        return resolved, kind

    leaf = f"livescribe_buffer_{namespace}" if namespace else "livescribe_buffer"
    candidates = probe_memory_storage_candidates()
    if prefer_ram_disk:
        for cand in candidates:
            if cand.kind == "ramfs" and cand.available and cand.free_mb >= min_free_mb:
                target = (Path(cand.path) / leaf).resolve()
                target.mkdir(parents=True, exist_ok=True)
                return target, "ramfs"

    fallback = (Path(tempfile.gettempdir()) / leaf).resolve()
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback, "temp"


class RamBufferGuard:
    """Manages rolling audio/video segments with automatic post-ASR cleanup and budget watchdog."""

    def __init__(
        self,
        buffer_dir: Optional[Path] = None,
        *,
        max_disk_mb: int = 512,
        auto_cleanup: bool = True,
        prefer_ram_disk: bool = True,
        preserved_channels: Optional[Iterable[str]] = None,
        on_cleanup_event: Optional[Callable[[dict[str, Any]], None]] = None,
        protected_paths_provider: Optional[Callable[[], set[Path]]] = None,
        immutable_paths_provider: Optional[Callable[[], set[Path]]] = None,
        protection_snapshot_provider: Optional[Callable[[], tuple[set[Path], set[Path]]]] = None,
        on_emergency_evict: Optional[Callable[[str], None]] = None,
        active_write_grace_seconds: float = 5.0,
        namespace: Optional[str] = None,
    ) -> None:
        self.buffer_dir, self.storage_kind = select_best_buffer_dir(
            buffer_dir,
            prefer_ram_disk=prefer_ram_disk,
            namespace=namespace,
        )
        self.max_disk_mb = max(16, int(max_disk_mb))
        self.auto_cleanup = bool(auto_cleanup)
        self.preserved_channels: set[str] = {
            c.strip().lower() for c in (preserved_channels or []) if c and c.strip()
        }
        self._on_cleanup_event = on_cleanup_event
        self._protected_paths_provider = protected_paths_provider
        self._immutable_paths_provider = immutable_paths_provider
        self._protection_snapshot_provider = protection_snapshot_provider
        self._evict_callback: Optional[Callable[[Path, bool], bool]] = None
        self._on_emergency_evict = on_emergency_evict
        self._on_reconcile: Optional[Callable[[], Any]] = None
        self._active_write_grace_seconds = max(0.0, float(active_write_grace_seconds))
        self._lock = threading.RLock()
        self._active_counts: dict[Path, int] = {}
        self._total_cleaned_files: int = 0
        self._total_freed_bytes: int = 0
        self._last_cleanup_at: Optional[float] = None
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None

    @property
    def max_bytes(self) -> int:
        return self.max_disk_mb * 1024 * 1024

    def set_max_disk_mb(self, max_disk_mb: int) -> None:
        with self._lock:
            self.max_disk_mb = max(16, int(max_disk_mb))

    def set_protected_paths_provider(
        self,
        provider: Optional[Callable[[], set[Path]]],
        *,
        immutable_provider: Optional[Callable[[], set[Path]]] = None,
        snapshot_provider: Optional[Callable[[], tuple[set[Path], set[Path]]]] = None,
        evict_callback: Optional[Callable[[Path, bool], bool]] = None,
        on_emergency_evict: Optional[Callable[[str], None]] = None,
        on_reconcile: Optional[Callable[[], Any]] = None,
    ) -> None:
        with self._lock:
            self._protected_paths_provider = provider
            if immutable_provider is not None:
                self._immutable_paths_provider = immutable_provider
            self._protection_snapshot_provider = snapshot_provider
            self._evict_callback = evict_callback
            if on_emergency_evict is not None:
                self._on_emergency_evict = on_emergency_evict
            if on_reconcile is not None:
                self._on_reconcile = on_reconcile

    @property
    def _active_paths(self) -> set[Path]:
        return set(self._active_counts.keys())

    def is_active(self, path: Path) -> bool:
        try:
            resolved = ensure_within_root(path, [self.buffer_dir])
        except (ValueError, PermissionError):
            return False
        with self._lock:
            return self._active_counts.get(resolved, 0) > 0

    def mark_active(self, path: Path) -> None:
        """Reference-counted active protection for a currently recording or transcribing file."""
        resolved = ensure_within_root(path, [self.buffer_dir])
        with self._lock:
            self._active_counts[resolved] = self._active_counts.get(resolved, 0) + 1

    def unmark_active(self, path: Path) -> None:
        try:
            resolved = ensure_within_root(path, [self.buffer_dir])
        except (ValueError, PermissionError):
            return
        with self._lock:
            cnt = self._active_counts.get(resolved, 0)
            if cnt <= 1:
                self._active_counts.pop(resolved, None)
            else:
                self._active_counts[resolved] = cnt - 1

    def start_watchdog(self, interval_seconds: float = 10.0) -> None:
        """Start an independent periodic budget enforcer decoupled from ASR progress."""
        with self._lock:
            if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
                return
            self._watchdog_stop.clear()
            interval = max(1.0, float(interval_seconds))

            def _loop() -> None:
                while not self._watchdog_stop.wait(interval):
                    if self._on_reconcile is not None:
                        try:
                            self._on_reconcile()
                        except Exception as exc:  # pragma: no cover
                            logger.debug("Abandoned staging reconcile error: %s", exc)
                    try:
                        self.enforce_budget(dry_run=False)
                    except Exception as exc:  # pragma: no cover
                        logger.debug("Buffer watchdog error: %s", exc)

            self._watchdog_thread = threading.Thread(
                target=_loop,
                name="livescribe-buffer-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()

    def stop_watchdog(self) -> None:
        self._watchdog_stop.set()
        thread = self._watchdog_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        self._watchdog_thread = None

    def _is_preserved(self, path: Path, channel_hint: Optional[str] = None) -> bool:
        if not self.preserved_channels:
            return False
        if channel_hint and channel_hint.strip().lower() in self.preserved_channels:
            return True
        lowered = str(path).lower()
        return any(ch in lowered for ch in self.preserved_channels)

    def _external_protected_paths(self, *, fail_closed: bool = False) -> set[Path]:
        if self._protection_snapshot_provider is not None:
            return self._get_protection_sets(fail_closed=fail_closed)[0]
        if self._protected_paths_provider is None:
            return set()
        try:
            return {Path(p).resolve() for p in self._protected_paths_provider()}
        except Exception as exc:
            logger.warning("Protected paths provider error: %s", exc)
            if fail_closed:
                raise RuntimeError(f"Unable to determine protected queued paths: {exc}") from exc
            return set()

    def _external_immutable_paths(self, *, fail_closed: bool = False) -> set[Path]:
        """Paths that MUST NEVER be evicted in either Pass 1 or Pass 2 (retained originals & active staging)."""
        if self._protection_snapshot_provider is not None:
            return self._get_protection_sets(fail_closed=fail_closed)[1]
        if self._immutable_paths_provider is None:
            return set()
        try:
            return {Path(p).resolve() for p in self._immutable_paths_provider()}
        except Exception as exc:
            logger.warning("Immutable paths provider error: %s", exc)
            if fail_closed:
                raise RuntimeError(f"Unable to determine retained/staging paths: {exc}") from exc
            return set()

    def _get_protection_sets(self, *, fail_closed: bool = False) -> tuple[set[Path], set[Path]]:
        """Read (queued_protected, immutable_protected) atomically from a single snapshot provider when configured."""
        if self._protection_snapshot_provider is not None:
            try:
                queued, immutable = self._protection_snapshot_provider()
                return (
                    {Path(p).resolve() for p in queued},
                    {Path(p).resolve() for p in immutable},
                )
            except Exception as exc:
                logger.warning("Protection snapshot provider error: %s", exc)
                if fail_closed:
                    raise RuntimeError(f"Unable to determine protected paths snapshot: {exc}") from exc
                return set(), set()
        return (
            self._external_protected_paths(fail_closed=fail_closed),
            self._external_immutable_paths(fail_closed=fail_closed),
        )

    @staticmethod
    def _is_quarantine_file(path: Path) -> bool:
        """Recovery quarantine files (e.g. failed no-overwrite restore) are immune to ordinary budget eviction."""
        return path.name.startswith(QUARANTINE_PREFIX)

    def _list_managed_files(self) -> list[tuple[Path, os.stat_result]]:
        entries: list[tuple[Path, os.stat_result]] = []
        if not self.buffer_dir.exists():
            return entries
        for item in self.buffer_dir.rglob("*"):
            if not item.is_file():
                continue
            if item.suffix.lower() not in MEDIA_SUFFIXES:
                continue
            try:
                stat = item.stat()
            except OSError:
                continue
            entries.append((item.resolve(), stat))
        entries.sort(key=lambda pair: (pair[1].st_mtime, str(pair[0])))
        return entries

    def current_usage_bytes(self) -> int:
        return sum(stat.st_size for _, stat in self._list_managed_files())

    def is_over_hard_limit(self, *, factor: float = 1.0) -> bool:
        return self.current_usage_bytes() >= int(self.max_bytes * factor)

    def cleanup_after_transcription(
        self,
        segment_path: Path,
        *,
        channel_name: Optional[str] = None,
        force: bool = False,
        dry_run: bool = False,
    ) -> CleanupReport:
        """Delete a single media segment after successful transcription, respecting other active leases (R9-P1-02)."""
        with self._lock:
            resolved = ensure_within_root(segment_path, [self.buffer_dir])

            report = CleanupReport(
                dry_run=dry_run,
                cap_bytes=self.max_bytes,
                reason="post_transcription",
            )
            if not resolved.exists():
                report.remaining_bytes = self.current_usage_bytes()
                return report

            if not force and (self._active_counts.get(resolved, 0) > 0 or self._is_quarantine_file(resolved)):
                report.preserved_files = 1
                report.remaining_bytes = self.current_usage_bytes()
                return report

            if not force and not self.auto_cleanup:
                report.preserved_files = 1
                report.remaining_bytes = self.current_usage_bytes()
                return report

            if not force and self._is_preserved(resolved, channel_name):
                report.preserved_files = 1
                report.remaining_bytes = self.current_usage_bytes()
                return report

            size = resolved.stat().st_size
            rel = str(resolved.relative_to(self.buffer_dir))
            if dry_run:
                if self._protection_snapshot_provider is not None:
                    try:
                        q_set, imm_set = self._get_protection_sets(fail_closed=True)
                    except RuntimeError:
                        report.preserved_files = 1
                        report.remaining_bytes = self.current_usage_bytes()
                        return report
                    if resolved in q_set or resolved in imm_set:
                        report.preserved_files = 1
                        report.remaining_bytes = self.current_usage_bytes()
                        return report
                report.deleted_files.append(rel)
                report.freed_bytes = size
                report.remaining_bytes = max(0, self.current_usage_bytes() - size)
                return report

            if self._evict_callback is not None:
                try:
                    evicted = bool(self._evict_callback(resolved, False))
                except Exception as exc:
                    logger.warning("Serialized post-transcription cleanup aborted for %s: %s", rel, exc)
                    report.preserved_files = 1
                    report.remaining_bytes = self.current_usage_bytes()
                    return report
                if not evicted:
                    report.preserved_files = 1
                    report.remaining_bytes = self.current_usage_bytes()
                    return report
            else:
                try:
                    resolved.unlink()
                except FileNotFoundError:
                    report.remaining_bytes = self.current_usage_bytes()
                    return report
                except OSError as exc:
                    logger.warning("Failed to remove transcribed segment %s: %s", resolved, exc)
                    report.preserved_files = 1
                    report.remaining_bytes = self.current_usage_bytes()
                    return report

            report.deleted_files.append(rel)
            report.freed_bytes = size
            self._total_cleaned_files += 1
            self._total_freed_bytes += size
            self._last_cleanup_at = time.time()
            report.remaining_bytes = self.current_usage_bytes()
            self._emit_event(report)
            return report

    def enforce_budget(
        self,
        *,
        dry_run: bool = False,
        target_ratio: float = 0.85,
        max_age_seconds: Optional[float] = None,
        override_max_disk_mb: Optional[int] = None,
        allow_evict_queued_on_emergency: bool = True,
    ) -> CleanupReport:
        """Evict oldest inactive media segments until usage drops below the cap."""
        with self._lock:
            entries = self._list_managed_files()
            total_bytes = sum(stat.st_size for _, stat in entries)
            effective_mb = max(16, int(override_max_disk_mb)) if override_max_disk_mb is not None else self.max_disk_mb
            cap = effective_mb * 1024 * 1024
            target_bytes = int(cap * max(0.1, min(1.0, target_ratio)))
            now = time.time()
            try:
                queued_protected, immutable_protected = self._get_protection_sets(fail_closed=True)
            except RuntimeError:
                # Fail conservatively: never evict files if active-task or retention state cannot be queried.
                return CleanupReport(
                    dry_run=dry_run,
                    preserved_files=len(entries),
                    remaining_bytes=total_bytes,
                    cap_bytes=cap,
                    reason="budget_guard_deferred",
                )

            report = CleanupReport(
                dry_run=dry_run,
                cap_bytes=cap,
                reason="budget_guard",
            )

            def _try_evict(path: Path, stat: os.stat_result, *, notify_evict: bool = False) -> bool:
                nonlocal total_bytes
                rel = str(path.relative_to(self.buffer_dir))
                if dry_run:
                    report.deleted_files.append(rel)
                    report.freed_bytes += stat.st_size
                    total_bytes -= stat.st_size
                    return True
                if self._evict_callback is not None:
                    # Serialized SQLite BEGIN IMMEDIATE revalidation + coordinated unlink (fixes R8-P0-02!)
                    try:
                        evicted = bool(self._evict_callback(path, notify_evict))
                    except Exception as exc:
                        logger.warning("Serialized eviction aborted for %s: %s", rel, exc)
                        report.preserved_files += 1
                        return False
                    if not evicted:
                        report.preserved_files += 1
                        return False
                else:
                    # Standalone fallback (no SQLite store attached): sync DB before unlink
                    if notify_evict and self._on_emergency_evict is not None:
                        try:
                            self._on_emergency_evict(rel)
                        except Exception as exc:
                            logger.warning("Emergency eviction aborted (DB sync failed) for %s: %s", rel, exc)
                            report.preserved_files += 1
                            return False
                    try:
                        path.unlink()
                    except OSError as exc:
                        logger.warning("Failed to delete buffered segment %s: %s", path, exc)
                        report.preserved_files += 1
                        return False
                report.deleted_files.append(rel)
                report.freed_bytes += stat.st_size
                total_bytes -= stat.st_size
                self._total_cleaned_files += 1
                self._total_freed_bytes += stat.st_size
                self._last_cleanup_at = time.time()
                return True

            # Pass 1: Evict unprotected, inactive, non-queued segments first.
            deferred_queued: list[tuple[Path, os.stat_result]] = []
            for path, stat in entries:
                too_old = max_age_seconds is not None and (now - stat.st_mtime) >= max_age_seconds
                over_budget = total_bytes > cap or (bool(report.deleted_files) and total_bytes > target_bytes)
                if not too_old and not over_budget:
                    break
                recently_written = self._active_write_grace_seconds > 0 and (now - stat.st_mtime) < self._active_write_grace_seconds
                if (
                    path in self._active_paths
                    or path in immutable_protected
                    or self._is_quarantine_file(path)
                    or recently_written
                    or self._is_preserved(path)
                ):
                    report.preserved_files += 1
                    continue
                if path in queued_protected:
                    deferred_queued.append((path, stat))
                    continue
                _try_evict(path, stat)

            # Pass 2 (Emergency cap safeguard): if usage STILL exceeds 100% of cap during an
            # extended worker outage, evict oldest queued files and mark their durable task failed.
            if allow_evict_queued_on_emergency and total_bytes > cap and deferred_queued:
                for path, stat in deferred_queued:
                    if total_bytes <= target_bytes:
                        break
                    _try_evict(path, stat, notify_evict=True)
            else:
                report.preserved_files += len(deferred_queued)

            report.remaining_bytes = max(0, total_bytes) if dry_run else self.current_usage_bytes()
            if not dry_run and report.deleted_files:
                self._emit_event(report)
            return report

    def status(self, *, seeded_cleaned_files: int = 0, seeded_freed_bytes: int = 0) -> dict[str, Any]:
        """Return live telemetry for Web UI and CLI diagnostics."""
        with self._lock:
            entries = self._list_managed_files()
            used_bytes = sum(stat.st_size for _, stat in entries)
            disk = shutil.disk_usage(self.buffer_dir)
            cleaned_files = self._total_cleaned_files + seeded_cleaned_files
            freed_bytes = self._total_freed_bytes + seeded_freed_bytes
            utilization = min(100.0, (used_bytes / self.max_bytes) * 100.0) if self.max_bytes else 0.0
            queued_p, imm_p = self._get_protection_sets(fail_closed=False)
            protected_total = len(self._active_paths | queued_p | imm_p)
            return {
                "buffer_dir": str(self.buffer_dir),
                "storage_kind": self.storage_kind,
                "auto_cleanup": self.auto_cleanup,
                "max_disk_mb": self.max_disk_mb,
                "used_bytes": used_bytes,
                "used_mb": round(used_bytes / (1024 * 1024), 2),
                "utilization_pct": round(utilization, 1),
                "buffered_files": len(entries),
                "active_protected_files": protected_total,
                "preserved_channels": sorted(self.preserved_channels),
                "total_cleaned_files": cleaned_files,
                "total_freed_bytes": freed_bytes,
                "total_freed_mb": round(freed_bytes / (1024 * 1024), 1),
                "total_freed_gb": round(freed_bytes / (1024**3), 2),
                "mount_free_gb": round(disk.free / (1024**3), 2),
                "mount_total_gb": round(disk.total / (1024**3), 2),
                "candidates": [c.to_dict() for c in probe_memory_storage_candidates()],
            }

    def _emit_event(self, report: CleanupReport) -> None:
        if self._on_cleanup_event is None:
            return
        try:
            self._on_cleanup_event(report.to_dict())
        except Exception as exc:  # pragma: no cover
            logger.debug("Cleanup callback failed: %s", exc)

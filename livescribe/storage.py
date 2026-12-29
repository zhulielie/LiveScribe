"""SQLite + FTS5 storage layer for LiveScribe sessions, subtitles, insights, and workers."""

from __future__ import annotations

import contextlib
import json
import re
import secrets
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from .security import (
    QUARANTINE_PREFIX,
    ensure_within_root,
    redact_secrets,
    safe_delete_matching_file,
    sanitize_url,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_utc_iso(ts: Optional[str]) -> datetime:
    if not ts:
        return datetime.now(timezone.utc).replace(microsecond=0)
    raw = str(ts).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0)


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_srt_timestamp(seconds: float) -> str:
    millis = int(round(max(0.0, seconds) * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _sanitize_fts_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_\u4e00-\u9fff]+", query or "")
    if not tokens:
        return ""
    return " ".join(f'"{tok}"' for tok in tokens[:12])


class LiveScribeStore:
    """Thread-safe SQLite + FTS5 repository for LiveScribe."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._fts_enabled = False
        self._buffer_dir: Optional[Path] = None
        self._init_schema()

    def attach_buffer_dir(self, buffer_dir: Path) -> None:
        """Register the active buffer directory for deterministic post-commit abandoned-staging cleanup."""
        with self._lock:
            self._buffer_dir = Path(buffer_dir).resolve()

    @staticmethod
    def _remaining_budget(
        deadline_monotonic: Optional[float],
        fallback_timeout: Optional[float] = None,
        clock: Any = None,
    ) -> Optional[float]:
        """Compute remaining time before a single absolute monotonic deadline (fixes R11-P1-02)."""
        if deadline_monotonic is not None:
            now_m = float((clock or time.monotonic)())
            rem = float(deadline_monotonic) - now_m
            if rem <= 0.0:
                raise TimeoutError("Renewal deadline exhausted before completing storage operation")
            return rem
        return fallback_timeout

    @contextlib.contextmanager
    def _acquire_lock(self, timeout: Optional[float] = None) -> Iterator[None]:
        if timeout is None:
            with self._lock:
                yield
            return
        if float(timeout) <= 0.0:
            raise TimeoutError("Store lock acquisition budget already exhausted")
        acquired = self._lock.acquire(timeout=max(0.005, float(timeout)))
        if not acquired:
            raise TimeoutError("Store lock acquisition timed out before lease deadline")
        try:
            yield
        finally:
            self._lock.release()

    @contextlib.contextmanager
    def _connect(self, *, timeout: Optional[float] = None) -> Iterator[sqlite3.Connection]:
        if timeout is not None and float(timeout) <= 0.0:
            raise TimeoutError("SQLite connection budget already exhausted")
        eff_timeout = max(0.01, float(timeout)) if timeout is not None else 30.0
        conn = sqlite3.connect(str(self.db_path), timeout=eff_timeout, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout={int(eff_timeout * 1000)}")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS store_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    channel_name TEXT NOT NULL,
                    source_type TEXT NOT NULL DEFAULT 'stream',
                    source_ref TEXT NOT NULL DEFAULT '',
                    domain_pack TEXT NOT NULL DEFAULT 'tech',
                    status TEXT NOT NULL DEFAULT 'live',
                    asr_backend TEXT NOT NULL DEFAULT 'whisper_cpp',
                    asr_model TEXT NOT NULL DEFAULT 'large-v3-turbo',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT,
                    total_segments INTEGER NOT NULL DEFAULT 0,
                    total_duration_sec REAL NOT NULL DEFAULT 0.0,
                    media_cursor_sec REAL NOT NULL DEFAULT 0.0,
                    correction_count INTEGER NOT NULL DEFAULT 0,
                    cleaned_bytes INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS segments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    start_sec REAL NOT NULL DEFAULT 0.0,
                    end_sec REAL NOT NULL DEFAULT 0.0,
                    raw_text TEXT NOT NULL,
                    text TEXT NOT NULL,
                    corrections_json TEXT NOT NULL DEFAULT '[]',
                    speaker TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.95,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_segments_session_start
                    ON segments(session_id, start_sec, id);

                CREATE TABLE IF NOT EXISTS insights (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
                    domain_pack TEXT NOT NULL,
                    provider TEXT NOT NULL DEFAULT 'heuristic',
                    model TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    key_takeaways_json TEXT NOT NULL DEFAULT '[]',
                    chapters_json TEXT NOT NULL DEFAULT '[]',
                    quotes_json TEXT NOT NULL DEFAULT '[]',
                    action_items_json TEXT NOT NULL DEFAULT '[]',
                    topics_json TEXT NOT NULL DEFAULT '[]',
                    markdown TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workers (
                    worker_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    gpu_class TEXT NOT NULL DEFAULT 'CPU',
                    gpu_score INTEGER NOT NULL DEFAULT 50,
                    max_concurrency INTEGER NOT NULL DEFAULT 1,
                    current_load INTEGER NOT NULL DEFAULT 0,
                    asr_backend TEXT NOT NULL DEFAULT 'whisper_cpp',
                    platform TEXT NOT NULL DEFAULT 'linux',
                    token_hash TEXT NOT NULL DEFAULT '',
                    ip_address TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'online',
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    completed_tasks INTEGER NOT NULL DEFAULT 0,
                    failed_tasks INTEGER NOT NULL DEFAULT 0,
                    registered_at TEXT NOT NULL,
                    last_heartbeat_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS worker_tasks (
                    task_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    segment_rel_path TEXT NOT NULL,
                    staging_snapshot_rel_path TEXT NOT NULL DEFAULT '',
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    time_offset_sec REAL NOT NULL DEFAULT 0.0,
                    overlap_sec REAL NOT NULL DEFAULT 0.0,
                    domain_pack TEXT NOT NULL DEFAULT 'tech',
                    priority INTEGER NOT NULL DEFAULT 100,
                    status TEXT NOT NULL DEFAULT 'pending',
                    assigned_worker_id TEXT,
                    lease_token TEXT NOT NULL DEFAULT '',
                    lease_expires_at TEXT,
                    source_file_path TEXT NOT NULL DEFAULT '',
                    source_size_bytes INTEGER NOT NULL DEFAULT 0,
                    source_mtime_ns INTEGER NOT NULL DEFAULT 0,
                    source_sha256 TEXT NOT NULL DEFAULT '',
                    source_claim_id TEXT NOT NULL DEFAULT '',
                    delete_original_on_complete INTEGER NOT NULL DEFAULT 0,
                    duplicate_suppressed INTEGER NOT NULL DEFAULT 0,
                    offset_shift_sec REAL NOT NULL DEFAULT 0.0,
                    progress INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    error_message TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_worker_tasks_status
                    ON worker_tasks(status, priority DESC, created_at ASC);

                CREATE TABLE IF NOT EXISTS watched_files (
                    file_path TEXT PRIMARY KEY,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    sha256 TEXT NOT NULL DEFAULT '',
                    session_id TEXT NOT NULL DEFAULT '',
                    claim_id TEXT NOT NULL DEFAULT '',
                    chunk_offset_sec REAL,
                    chunk_duration_sec REAL NOT NULL DEFAULT 0.0,
                    retain_original INTEGER NOT NULL DEFAULT 0,
                    duplicate_suppressed INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'completed',
                    claimed_at TEXT NOT NULL DEFAULT '',
                    processed_at TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS cleanup_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reason TEXT NOT NULL,
                    deleted_count INTEGER NOT NULL DEFAULT 0,
                    freed_bytes INTEGER NOT NULL DEFAULT 0,
                    remaining_bytes INTEGER NOT NULL DEFAULT 0,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS active_temp_paths (
                    rel_path TEXT NOT NULL,
                    lease_id TEXT NOT NULL DEFAULT '',
                    expires_at TEXT NOT NULL,
                    disposable INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY (rel_path, lease_id)
                );

                CREATE TABLE IF NOT EXISTS recording_leases (
                    lease_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    output_dir_rel TEXT NOT NULL,
                    output_dir_abs TEXT NOT NULL DEFAULT '',
                    segment_list_rel TEXT NOT NULL DEFAULT '',
                    segment_list_abs TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS abandoned_staging_files (
                    rel_path TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS retained_paths (
                    file_path TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS completed_file_generations (
                    file_path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    sha256 TEXT NOT NULL DEFAULT '',
                    session_id TEXT NOT NULL DEFAULT '',
                    completed_at TEXT NOT NULL,
                    PRIMARY KEY (file_path, size_bytes, mtime_ns, sha256)
                );

                CREATE TABLE IF NOT EXISTS session_media_intervals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    source_kind TEXT NOT NULL DEFAULT 'direct',
                    source_ref TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_media_intervals_session
                    ON session_media_intervals(session_id, start_sec, end_sec);
                """
            )
            atp_cols = {row["name"] for row in conn.execute("PRAGMA table_info(active_temp_paths)").fetchall()}
            if "disposable" not in atp_cols:
                conn.execute("ALTER TABLE active_temp_paths ADD COLUMN disposable INTEGER NOT NULL DEFAULT 1")
            if "lease_id" not in atp_cols:
                conn.executescript(
                    """
                    CREATE TABLE active_temp_paths_v2 (
                        rel_path TEXT NOT NULL,
                        lease_id TEXT NOT NULL DEFAULT '',
                        expires_at TEXT NOT NULL,
                        disposable INTEGER NOT NULL DEFAULT 1,
                        PRIMARY KEY (rel_path, lease_id)
                    );
                    INSERT OR IGNORE INTO active_temp_paths_v2 (rel_path, lease_id, expires_at, disposable)
                    SELECT rel_path, 'legacy', expires_at, COALESCE(disposable, 1) FROM active_temp_paths;
                    DROP TABLE active_temp_paths;
                    ALTER TABLE active_temp_paths_v2 RENAME TO active_temp_paths;
                    """
                )

            rl_cols = {row["name"] for row in conn.execute("PRAGMA table_info(recording_leases)").fetchall()}
            for col_name, col_def in [
                ("output_dir_abs", "TEXT NOT NULL DEFAULT ''"),
                ("segment_list_abs", "TEXT NOT NULL DEFAULT ''"),
                ("status", "TEXT NOT NULL DEFAULT 'active'"),
            ]:
                if col_name not in rl_cols:
                    conn.execute(f"ALTER TABLE recording_leases ADD COLUMN {col_name} {col_def}")

            sess_cols = {row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()}
            had_media_cursor = "media_cursor_sec" in sess_cols
            if not had_media_cursor:
                conn.execute("ALTER TABLE sessions ADD COLUMN media_cursor_sec REAL NOT NULL DEFAULT 0.0")

            wt_cols = {row["name"] for row in conn.execute("PRAGMA table_info(worker_tasks)").fetchall()}
            had_wt_dup_col = "duplicate_suppressed" in wt_cols
            for col_name, col_def in [
                ("staging_snapshot_rel_path", "TEXT NOT NULL DEFAULT ''"),
                ("time_offset_sec", "REAL NOT NULL DEFAULT 0.0"),
                ("overlap_sec", "REAL NOT NULL DEFAULT 0.0"),
                ("lease_token", "TEXT NOT NULL DEFAULT ''"),
                ("source_file_path", "TEXT NOT NULL DEFAULT ''"),
                ("source_size_bytes", "INTEGER NOT NULL DEFAULT 0"),
                ("source_mtime_ns", "INTEGER NOT NULL DEFAULT 0"),
                ("source_sha256", "TEXT NOT NULL DEFAULT ''"),
                ("source_claim_id", "TEXT NOT NULL DEFAULT ''"),
                ("delete_original_on_complete", "INTEGER NOT NULL DEFAULT 0"),
                ("duplicate_suppressed", "INTEGER NOT NULL DEFAULT 0"),
                ("offset_shift_sec", "REAL NOT NULL DEFAULT 0.0"),
            ]:
                if col_name not in wt_cols:
                    conn.execute(f"ALTER TABLE worker_tasks ADD COLUMN {col_name} {col_def}")

            wf_cols = {row["name"] for row in conn.execute("PRAGMA table_info(watched_files)").fetchall()}
            had_wf_dup_col = "duplicate_suppressed" in wf_cols
            for col_name, col_def in [
                ("sha256", "TEXT NOT NULL DEFAULT ''"),
                ("claim_id", "TEXT NOT NULL DEFAULT ''"),
                ("chunk_offset_sec", "REAL"),
                ("chunk_duration_sec", "REAL NOT NULL DEFAULT 0.0"),
                ("retain_original", "INTEGER NOT NULL DEFAULT 0"),
                ("duplicate_suppressed", "INTEGER NOT NULL DEFAULT 0"),
                ("status", "TEXT NOT NULL DEFAULT 'completed'"),
                ("claimed_at", "TEXT NOT NULL DEFAULT ''"),
            ]:
                if col_name not in wf_cols:
                    conn.execute(f"ALTER TABLE watched_files ADD COLUMN {col_name} {col_def}")

            # When upgrading a database that already tracked sessions.media_cursor_sec (and completed_file_generations)
            # but lacked duplicate_suppressed flags, classify provable historical duplicate completions
            # (completed generation already present whose offset+duration exceeded the session's durable media_cursor_sec)
            # BEFORE running the cursor backfill, while preserving legitimate silent chunks (fixes R21-P1-02!).
            if had_media_cursor and not had_wt_dup_col:
                conn.execute(
                    """
                    UPDATE worker_tasks
                       SET duplicate_suppressed = 1
                     WHERE status = 'completed'
                       AND source_file_path != ''
                       AND (time_offset_sec + duration_sec) > COALESCE(
                           (SELECT s.media_cursor_sec FROM sessions s WHERE s.session_id = worker_tasks.session_id),
                           0.0
                       )
                       AND EXISTS (
                           SELECT 1
                             FROM completed_file_generations cfg
                            WHERE cfg.file_path = worker_tasks.source_file_path
                              AND cfg.size_bytes = worker_tasks.source_size_bytes
                              AND cfg.mtime_ns = worker_tasks.source_mtime_ns
                              AND (
                                  worker_tasks.source_sha256 = ''
                                  OR cfg.sha256 = ''
                                  OR cfg.sha256 = worker_tasks.source_sha256
                              )
                       )
                    """
                )
            if had_media_cursor and not had_wf_dup_col:
                conn.execute(
                    """
                    UPDATE watched_files
                       SET duplicate_suppressed = 1
                     WHERE status = 'completed'
                       AND chunk_offset_sec IS NOT NULL
                       AND (chunk_offset_sec + chunk_duration_sec) > COALESCE(
                           (SELECT s.media_cursor_sec FROM sessions s WHERE s.session_id = watched_files.session_id),
                           0.0
                       )
                       AND EXISTS (
                           SELECT 1
                             FROM completed_file_generations cfg
                            WHERE cfg.file_path = watched_files.file_path
                              AND cfg.size_bytes = watched_files.size_bytes
                              AND cfg.mtime_ns = watched_files.mtime_ns
                              AND (
                                  watched_files.sha256 = ''
                                  OR cfg.sha256 = ''
                                  OR cfg.sha256 = watched_files.sha256
                              )
                       )
                    """
                )

            # Transactionally backfill sessions.media_cursor_sec on schema upgrade so silent-chunk history
            # stored in older databases survives replacement generations while excluding duplicate-suppressed
            # completions (fixes R7-P1-02, R20-P1-01 & R21-P1-02!).
            conn.execute(
                """
                UPDATE sessions
                   SET media_cursor_sec = MAX(
                       COALESCE(media_cursor_sec, 0.0),
                       COALESCE(total_duration_sec, 0.0),
                       COALESCE(
                           (SELECT MAX(chunk_offset_sec + chunk_duration_sec)
                              FROM watched_files
                             WHERE watched_files.session_id = sessions.session_id
                               AND watched_files.status = 'completed'
                               AND COALESCE(watched_files.duplicate_suppressed, 0) = 0
                               AND watched_files.chunk_offset_sec IS NOT NULL),
                           0.0
                       ),
                       COALESCE(
                           (SELECT MAX(time_offset_sec + duration_sec)
                              FROM worker_tasks
                             WHERE worker_tasks.session_id = sessions.session_id
                               AND worker_tasks.status = 'completed'
                               AND COALESCE(worker_tasks.duplicate_suppressed, 0) = 0),
                           0.0
                       ),
                       COALESCE(
                           (SELECT MAX(end_sec)
                              FROM session_media_intervals
                             WHERE session_media_intervals.session_id = sessions.session_id),
                           0.0
                       )
                   )
                """
            )

            init_now = utc_now_iso()
            conn.execute(
                """
                INSERT OR IGNORE INTO retained_paths (file_path, session_id, created_at)
                SELECT file_path, session_id, COALESCE(NULLIF(processed_at, ''), NULLIF(claimed_at, ''), ?)
                  FROM watched_files
                 WHERE retain_original = 1
                """,
                (init_now,),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO completed_file_generations (
                    file_path, size_bytes, mtime_ns, sha256, session_id, completed_at
                )
                SELECT file_path, size_bytes, mtime_ns, COALESCE(sha256, ''), session_id,
                       COALESCE(NULLIF(processed_at, ''), ?)
                  FROM watched_files
                 WHERE status = 'completed'
                """,
                (init_now,),
            )

            try:
                conn.executescript(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
                        segment_id UNINDEXED,
                        session_id UNINDEXED,
                        channel_name,
                        text,
                        tokenize='unicode61'
                    );
                    CREATE VIRTUAL TABLE IF NOT EXISTS insights_fts USING fts5(
                        session_id UNINDEXED,
                        title,
                        summary,
                        markdown,
                        tokenize='unicode61'
                    );
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            conn.commit()

    # ------------------------------------------------------------------
    # Persistent Datastore Metadata (e.g., pinned buffer_dir across restarts)
    # ------------------------------------------------------------------
    def get_meta(self, key: str) -> Optional[str]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value FROM store_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO store_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Watch-folder atomic durable claims with SHA-256 generation & retry timeline persistence
    # ------------------------------------------------------------------
    @staticmethod
    def _record_completed_generation_in_txn(
        conn: sqlite3.Connection,
        key: str,
        size_bytes: int,
        mtime_ns: int,
        sha256: str,
        session_id: str,
        now: str,
    ) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO completed_file_generations (
                file_path, size_bytes, mtime_ns, sha256, session_id, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (key, int(size_bytes), int(mtime_ns), str(sha256 or ""), session_id, now),
        )

    @classmethod
    def _try_record_completed_generation_once_in_txn(
        cls,
        conn: sqlite3.Connection,
        key: str,
        size_bytes: int,
        mtime_ns: int,
        sha256: str,
        session_id: str,
        now: str,
    ) -> bool:
        """Atomically claim exactly-once generation completion inside BEGIN IMMEDIATE; returns False if already committed (R18-P1-01)."""
        if cls._is_generation_completed_in_txn(conn, key, int(size_bytes), int(mtime_ns), sha256):
            return False
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO completed_file_generations (
                file_path, size_bytes, mtime_ns, sha256, session_id, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (key, int(size_bytes), int(mtime_ns), str(sha256 or ""), session_id, now),
        )
        return cur.rowcount == 1

    @staticmethod
    def _get_completed_generation_in_txn(
        conn: sqlite3.Connection,
        key: str,
        size_bytes: int,
        mtime_ns: int,
        sha256: str = "",
    ) -> Optional[dict[str, Any]]:
        hit = conn.execute(
            """
            SELECT file_path, size_bytes, mtime_ns, sha256, session_id, completed_at
              FROM completed_file_generations
             WHERE file_path = ?
               AND size_bytes = ?
               AND mtime_ns = ?
               AND (? = '' OR sha256 = '' OR sha256 = ?)
             ORDER BY completed_at ASC
             LIMIT 1
            """,
            (key, int(size_bytes), int(mtime_ns), sha256, sha256),
        ).fetchone()
        if hit is not None:
            return {
                "file_path": str(hit["file_path"] or ""),
                "size_bytes": int(hit["size_bytes"] or 0),
                "mtime_ns": int(hit["mtime_ns"] or 0),
                "sha256": str(hit["sha256"] or ""),
                "session_id": str(hit["session_id"] or ""),
                "completed_at": str(hit["completed_at"] or ""),
            }
        row = conn.execute(
            "SELECT file_path, size_bytes, mtime_ns, sha256, session_id, processed_at, status FROM watched_files WHERE file_path = ?",
            (key,),
        ).fetchone()
        if row is None or row["status"] != "completed":
            return None
        if int(row["size_bytes"]) != int(size_bytes) or int(row["mtime_ns"]) != int(mtime_ns):
            return None
        if sha256 and row["sha256"] and str(row["sha256"]) != sha256:
            return None
        return {
            "file_path": str(row["file_path"] or ""),
            "size_bytes": int(row["size_bytes"] or 0),
            "mtime_ns": int(row["mtime_ns"] or 0),
            "sha256": str(row["sha256"] or ""),
            "session_id": str(row["session_id"] or ""),
            "completed_at": str(row["processed_at"] or ""),
        }

    @classmethod
    def _is_generation_completed_in_txn(
        cls,
        conn: sqlite3.Connection,
        key: str,
        size_bytes: int,
        mtime_ns: int,
        sha256: str = "",
    ) -> bool:
        return cls._get_completed_generation_in_txn(conn, key, int(size_bytes), int(mtime_ns), sha256) is not None

    def get_completed_generation(
        self,
        file_path: Path,
        size_bytes: int,
        mtime_ns: int,
        *,
        sha256: str = "",
    ) -> Optional[dict[str, Any]]:
        key = str(Path(file_path).resolve())
        with self._lock, self._connect() as conn:
            return self._get_completed_generation_in_txn(conn, key, int(size_bytes), int(mtime_ns), sha256)

    def delete_empty_session(self, session_id: str) -> bool:
        """Delete a throwaway session ONLY if it has zero segments, zero worker tasks, and zero insights."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            has_seg = conn.execute("SELECT 1 FROM segments WHERE session_id = ? LIMIT 1", (session_id,)).fetchone()
            has_task = conn.execute("SELECT 1 FROM worker_tasks WHERE session_id = ? LIMIT 1", (session_id,)).fetchone()
            has_ins = conn.execute("SELECT 1 FROM insights WHERE session_id = ? LIMIT 1", (session_id,)).fetchone()
            if has_seg is not None or has_task is not None or has_ins is not None:
                conn.rollback()
                return False
            cur = conn.execute("DELETE FROM sessions WHERE session_id = ? AND total_segments = 0", (session_id,))
            conn.commit()
            return cur.rowcount > 0

    def is_path_retained(self, file_path: Path) -> bool:
        key = str(Path(file_path).resolve())
        with self._lock, self._connect() as conn:
            hit = conn.execute("SELECT 1 FROM retained_paths WHERE file_path = ? LIMIT 1", (key,)).fetchone()
            if hit is not None:
                return True
            wf = conn.execute(
                "SELECT 1 FROM watched_files WHERE file_path = ? AND retain_original = 1 LIMIT 1",
                (key,),
            ).fetchone()
            return wf is not None

    def is_watched_file_processed(
        self,
        file_path: Path,
        size_bytes: int,
        mtime_ns: int,
        *,
        sha256: str = "",
    ) -> bool:
        key = str(Path(file_path).resolve())
        with self._lock, self._connect() as conn:
            return self._is_generation_completed_in_txn(conn, key, int(size_bytes), int(mtime_ns), sha256)

    def register_temp_paths(
        self,
        rel_paths: list[str],
        *,
        lease_id: Optional[str] = None,
        ttl_seconds: int = 180,
        disposable: bool = True,
        now_iso: Optional[str] = None,
    ) -> str:
        """Register temp or active-source buffer paths under an independent per-operation lease_id (fixes R8-P1-01)."""
        lid = (lease_id or "").strip() or f"tmp_{secrets.token_hex(8)}"
        cleaned = [str(p).strip() for p in rel_paths if str(p or "").strip()]
        if not cleaned:
            return lid
        disp_flag = 1 if disposable else 0
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now_dt = _parse_utc_iso(now_iso)
            expires = datetime.fromtimestamp(
                now_dt.timestamp() + max(30, int(ttl_seconds)),
                tz=timezone.utc,
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            for rel in cleaned:
                conn.execute(
                    "INSERT INTO active_temp_paths (rel_path, lease_id, expires_at, disposable) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(rel_path, lease_id) DO UPDATE SET expires_at = excluded.expires_at, "
                    "disposable = MIN(active_temp_paths.disposable, excluded.disposable)",
                    (rel, lid, expires, disp_flag),
                )
            conn.commit()
        return lid

    def renew_temp_paths(
        self,
        rel_paths: list[str],
        *,
        lease_id: str,
        ttl_seconds: int = 180,
        now_iso: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        deadline_monotonic: Optional[float] = None,
        clock: Any = None,
    ) -> int:
        cleaned = [str(p).strip() for p in rel_paths if str(p or "").strip()]
        if not cleaned or not lease_id:
            return 0
        updated = 0
        lock_budget = self._remaining_budget(deadline_monotonic, timeout_seconds, clock)
        with self._acquire_lock(lock_budget):
            db_budget = self._remaining_budget(deadline_monotonic, timeout_seconds, clock)
            with self._connect(timeout=db_budget) as conn:
                conn.execute("BEGIN IMMEDIATE")
                self._remaining_budget(deadline_monotonic, None, clock)
                now_dt = _parse_utc_iso(now_iso)
                now = now_dt.isoformat().replace("+00:00", "Z")
                expires = datetime.fromtimestamp(
                    now_dt.timestamp() + max(30, int(ttl_seconds)),
                    tz=timezone.utc,
                ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
                for rel in cleaned:
                    cur = conn.execute(
                        "UPDATE active_temp_paths SET expires_at = ? WHERE rel_path = ? AND lease_id = ? AND expires_at > ?",
                        (expires, rel, lease_id, now),
                    )
                    updated += cur.rowcount
                conn.commit()
        return updated

    def unregister_temp_paths(self, rel_paths: list[str], *, lease_id: Optional[str] = None) -> None:
        cleaned = [str(p).strip() for p in rel_paths if str(p or "").strip()]
        if not cleaned:
            return
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for rel in cleaned:
                if lease_id is not None:
                    conn.execute(
                        "DELETE FROM active_temp_paths WHERE rel_path = ? AND lease_id = ?",
                        (rel, lease_id),
                    )
                else:
                    conn.execute("DELETE FROM active_temp_paths WHERE rel_path = ?", (rel,))
            conn.commit()

    def register_recording_lease(
        self,
        *,
        session_id: str,
        output_dir_rel: str,
        segment_list_rel: str = "",
        output_dir_abs: str = "",
        segment_list_abs: str = "",
        ttl_seconds: int = 120,
        lease_id: Optional[str] = None,
        now_iso: Optional[str] = None,
    ) -> str:
        """Register a renewable cross-process lease protecting unsealed FFmpeg recordings (fixes R8-P0-01 & R9-P0-01)."""
        lid = (lease_id or "").strip() or f"rec_{secrets.token_hex(8)}"
        out_rel = output_dir_rel.strip()
        list_rel = segment_list_rel.strip()
        out_abs = str(Path(output_dir_abs).resolve()) if output_dir_abs else ""
        list_abs = str(Path(segment_list_abs).resolve()) if segment_list_abs else ""
        if not out_abs and out_rel and self._buffer_dir is not None:
            try:
                out_abs = str(ensure_within_root(out_rel, [self._buffer_dir]))
            except (ValueError, PermissionError):
                out_abs = ""
        if not list_abs and list_rel and self._buffer_dir is not None:
            try:
                list_abs = str(ensure_within_root(list_rel, [self._buffer_dir]))
            except (ValueError, PermissionError):
                list_abs = ""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now_dt = _parse_utc_iso(now_iso)
            now = now_dt.isoformat().replace("+00:00", "Z")
            expires = datetime.fromtimestamp(
                now_dt.timestamp() + max(30, int(ttl_seconds)),
                tz=timezone.utc,
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            conn.execute(
                """
                INSERT INTO recording_leases (
                    lease_id, session_id, output_dir_rel, output_dir_abs,
                    segment_list_rel, segment_list_abs, status, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?)
                ON CONFLICT(lease_id) DO UPDATE SET
                    output_dir_rel = excluded.output_dir_rel,
                    output_dir_abs = excluded.output_dir_abs,
                    segment_list_rel = excluded.segment_list_rel,
                    segment_list_abs = excluded.segment_list_abs,
                    status = 'active',
                    expires_at = excluded.expires_at
                """,
                (lid, session_id, out_rel, out_abs, list_rel, list_abs, expires, now),
            )
            conn.commit()
        return lid

    def renew_recording_lease(
        self,
        lease_id: str,
        *,
        ttl_seconds: int = 120,
        now_iso: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        deadline_monotonic: Optional[float] = None,
        clock: Any = None,
    ) -> bool:
        """Renew an unexpired recording lease under one cumulative monotonic deadline (fixes R10-P1-01 & R11-P1-02)."""
        if not lease_id:
            return False
        lock_budget = self._remaining_budget(deadline_monotonic, timeout_seconds, clock)
        with self._acquire_lock(lock_budget):
            db_budget = self._remaining_budget(deadline_monotonic, timeout_seconds, clock)
            with self._connect(timeout=db_budget) as conn:
                conn.execute("BEGIN IMMEDIATE")
                self._remaining_budget(deadline_monotonic, None, clock)
                now_dt = _parse_utc_iso(now_iso)
                now = now_dt.isoformat().replace("+00:00", "Z")
                expires = datetime.fromtimestamp(
                    now_dt.timestamp() + max(30, int(ttl_seconds)),
                    tz=timezone.utc,
                ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
                cur = conn.execute(
                    "UPDATE recording_leases SET expires_at = ? WHERE lease_id = ? AND status = 'active' AND expires_at > ?",
                    (expires, lease_id, now),
                )
                conn.commit()
                return cur.rowcount > 0

    def mark_recording_lease_unresolved(
        self,
        lease_id: str,
        *,
        now_iso: Optional[str] = None,
    ) -> bool:
        """Persist a non-expiring ``unresolved`` live-writer state after failed FFmpeg termination (fixes R12-P0-01).

        Unresolved recording rows are excluded from automatic expiration and reaping and remain protected
        across snapshots, watcher claims, serialized eviction, and cleanup until cleared after confirmed
        writer exit or explicit administrative recovery via ``release_recording_lease()``.
        """
        if not lease_id:
            return False
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            _ = _parse_utc_iso(now_iso)
            cur = conn.execute(
                "UPDATE recording_leases SET status = 'unresolved' WHERE lease_id = ?",
                (lease_id,),
            )
            conn.commit()
            return cur.rowcount > 0

    def promote_temp_lease_to_retained_original(
        self,
        file_path: Path,
        *,
        temp_rel_paths: list[str],
        lease_id: str,
        session_id: str = "",
        size_bytes: int = 0,
        mtime_ns: int = 0,
        sha256: str = "",
        complete_retained_generation: bool = True,
    ) -> None:
        """Atomically persist durable path retention in ``retained_paths`` and release temp lease without mutating generation completion state (R12-P1-01 & R17-P1-01)."""
        key = str(Path(file_path).resolve())
        cleaned = [str(p).strip() for p in temp_rel_paths if str(p or "").strip()]
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO retained_paths (file_path, session_id, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    session_id = CASE WHEN retained_paths.session_id = '' THEN excluded.session_id ELSE retained_paths.session_id END
                """,
                (key, session_id, now),
            )
            conn.execute(
                """
                UPDATE watched_files
                   SET retain_original = 1,
                       session_id = CASE WHEN session_id = '' THEN ? ELSE session_id END
                 WHERE file_path = ?
                """,
                (session_id, key),
            )
            for rel in cleaned:
                conn.execute(
                    "DELETE FROM active_temp_paths WHERE rel_path = ? AND lease_id = ?",
                    (rel, lease_id),
                )
            conn.commit()

    def mark_retained_original(
        self,
        file_path: Path,
        *,
        session_id: str = "",
        size_bytes: int = 0,
        mtime_ns: int = 0,
        sha256: str = "",
        mark_completed: bool = True,
    ) -> None:
        """Durably persist eviction immunity in ``retained_paths`` completely decoupled from ``watched_files`` generation state (R11-P1-03, R13-P1-01, R17-P1-01).

        - When ``mark_completed=False`` (pre-ASR retention intent), ONLY writes ``retained_paths`` and
          elevates ``retain_original=1`` on any existing ``watched_files`` row without altering its
          generation metadata or completion status, so stale/delayed retention intents can NEVER
          invalidate a newer completed generation.
        - When ``mark_completed=True``, additionally records the generation in ``completed_file_generations``
          and installs a ``watched_files`` completed row only when no active claim or completed row would be clobbered.
        """
        key = str(Path(file_path).resolve())
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO retained_paths (file_path, session_id, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    session_id = CASE WHEN retained_paths.session_id = '' THEN excluded.session_id ELSE retained_paths.session_id END
                """,
                (key, session_id, now),
            )
            row = conn.execute("SELECT * FROM watched_files WHERE file_path = ?", (key,)).fetchone()
            if not mark_completed:
                if row is not None:
                    conn.execute(
                        """
                        UPDATE watched_files
                           SET retain_original = 1,
                               session_id = CASE WHEN session_id = '' THEN ? ELSE session_id END
                         WHERE file_path = ?
                        """,
                        (session_id, key),
                    )
            else:
                if size_bytes > 0 or sha256:
                    self._record_completed_generation_in_txn(
                        conn,
                        key,
                        int(size_bytes),
                        int(mtime_ns),
                        sha256,
                        session_id,
                        now,
                    )
                if row is None:
                    conn.execute(
                        """
                        INSERT INTO watched_files (
                            file_path, size_bytes, mtime_ns, sha256, session_id,
                            claim_id, chunk_offset_sec, chunk_duration_sec, retain_original,
                            status, claimed_at, processed_at
                        ) VALUES (?, ?, ?, ?, ?, '', NULL, 0.0, 1, 'completed', '', ?)
                        """,
                        (key, int(size_bytes), int(mtime_ns), sha256, session_id, now),
                    )
                elif str(row["status"] or "") in {"claiming", "completed"}:
                    conn.execute(
                        """
                        UPDATE watched_files
                           SET retain_original = 1,
                               session_id = CASE WHEN session_id = '' THEN ? ELSE session_id END
                         WHERE file_path = ?
                        """,
                        (session_id, key),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE watched_files
                           SET size_bytes = ?,
                               mtime_ns = ?,
                               sha256 = ?,
                               session_id = ?,
                               claim_id = '',
                               retain_original = 1,
                               status = 'completed',
                               claimed_at = '',
                               processed_at = ?
                         WHERE file_path = ?
                        """,
                        (
                            int(size_bytes),
                            int(mtime_ns),
                            sha256,
                            session_id or str(row["session_id"] or ""),
                            now,
                            key,
                        ),
                    )
            conn.commit()

    def release_recording_lease(self, lease_id: str) -> None:
        if not lease_id:
            return
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM recording_leases WHERE lease_id = ?", (lease_id,))
            conn.commit()

    def release_expired_recording_leases(
        self,
        *,
        confirm_writer_exited: bool = False,
        now_iso: Optional[str] = None,
    ) -> int:
        """Explicit administrative recovery for expired/unresolved recording leases ONLY after confirming writers exited (R14-P0-01)."""
        if not confirm_writer_exited:
            raise PermissionError("Refusing to release expired/unresolved recording leases without confirm_writer_exited=True")
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = _parse_utc_iso(now_iso).isoformat().replace("+00:00", "Z")
            cur = conn.execute(
                "DELETE FROM recording_leases WHERE status = 'unresolved' OR expires_at <= ?",
                (now,),
            )
            conn.commit()
            return cur.rowcount

    @staticmethod
    def _read_sealed_names_from_lease(
        buffer_dir: Optional[Path],
        segment_list_rel: str,
        segment_list_abs: str = "",
    ) -> set[str]:
        """Return sealed segment basenames for a recording lease; fail closed (empty set) if unreadable."""
        list_path: Optional[Path] = None
        try:
            if segment_list_abs:
                list_path = Path(segment_list_abs).resolve()
            elif segment_list_rel and buffer_dir is not None:
                list_path = ensure_within_root(segment_list_rel, [buffer_dir])
            if list_path is None or not list_path.is_file():
                return set()
            return {
                Path(line.strip()).name
                for line in list_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                if line.strip()
            }
        except (OSError, ValueError, PermissionError):
            return set()

    @classmethod
    def _is_protected_by_recording_leases(
        cls,
        candidate: Path,
        buffer_dir: Optional[Path],
        leases: list[dict[str, str]],
        *,
        ignore_lease_id: Optional[str] = None,
    ) -> bool:
        resolved_cand = candidate.resolve()
        for lease in leases:
            lid = str(lease.get("lease_id") or "").strip()
            if ignore_lease_id and lid == ignore_lease_id:
                continue
            out_abs = str(lease.get("output_dir_abs") or "").strip()
            out_rel = str(lease.get("output_dir_rel") or "").strip()
            out_dir: Optional[Path] = None
            try:
                if out_abs:
                    out_dir = Path(out_abs).resolve()
                elif out_rel and buffer_dir is not None:
                    out_dir = ensure_within_root(out_rel, [buffer_dir])
            except (OSError, ValueError, PermissionError):
                continue
            if out_dir is None:
                continue
            if resolved_cand == out_dir or resolved_cand.is_relative_to(out_dir):
                sealed = cls._read_sealed_names_from_lease(
                    buffer_dir,
                    str(lease.get("segment_list_rel") or ""),
                    str(lease.get("segment_list_abs") or ""),
                )
                if resolved_cand.name not in sealed:
                    return True
        return False

    def _reap_abandoned_staging_in_txn(
        self,
        conn: sqlite3.Connection,
        now_iso: str,
        staging_cutoff: str,
    ) -> list[dict[str, Any]]:
        """Atomically reap expired staging reservations & temp paths, release claims, and queue file cleanup."""
        abandoned = conn.execute(
            """
            SELECT * FROM worker_tasks
             WHERE status = 'staging'
               AND (
                   (lease_expires_at IS NOT NULL AND lease_expires_at != '' AND lease_expires_at <= ?)
                   OR ((lease_expires_at IS NULL OR lease_expires_at = '') AND created_at <= ?)
               )
            """,
            (now_iso, staging_cutoff),
        ).fetchall()

        recovered: list[dict[str, Any]] = []
        affected_sessions: set[str] = set()
        for a_row in abandoned:
            conn.execute("DELETE FROM worker_tasks WHERE task_id = ?", (a_row["task_id"],))
            disposable: list[str] = []
            for col in ("segment_rel_path", "staging_snapshot_rel_path"):
                rel = str(a_row[col] or "").strip()
                if rel:
                    conn.execute(
                        "INSERT OR IGNORE INTO abandoned_staging_files (rel_path, created_at) VALUES (?, ?)",
                        (rel, now_iso),
                    )
                    disposable.append(rel)
            self._release_claim_for_task_in_txn(conn, a_row)
            affected_sessions.add(str(a_row["session_id"]))
            recovered.append(
                {
                    "task_id": str(a_row["task_id"]),
                    "session_id": str(a_row["session_id"]),
                    "disposable_paths": disposable,
                }
            )

        expired_temps = conn.execute(
            "SELECT rel_path, disposable FROM active_temp_paths WHERE expires_at <= ?",
            (now_iso,),
        ).fetchall()
        if expired_temps:
            conn.execute("DELETE FROM active_temp_paths WHERE expires_at <= ?", (now_iso,))
            for t_row in expired_temps:
                rel = str(t_row["rel_path"] or "").strip()
                if rel and int(t_row["disposable"]):
                    still_leased = conn.execute(
                        "SELECT 1 FROM active_temp_paths WHERE rel_path = ? AND expires_at > ? LIMIT 1",
                        (rel, now_iso),
                    ).fetchone()
                    if still_leased is None:
                        conn.execute(
                            "INSERT OR IGNORE INTO abandoned_staging_files (rel_path, created_at) VALUES (?, ?)",
                            (rel, now_iso),
                        )

        # Fail closed on recording lease expiry: transition expired active leases to 'unresolved'
        # instead of deleting them so a potentially live FFmpeg writer never loses protection before
        # affirmative exit confirmation or explicit administrative recovery (fixes R14-P0-01!).
        conn.execute(
            "UPDATE recording_leases SET status = 'unresolved' WHERE status = 'active' AND expires_at <= ?",
            (now_iso,),
        )

        for sid in affected_sessions:
            self._reconcile_session_in_txn(conn, sid, now_iso)
        return recovered

    def cleanup_abandoned_staging_files(self, buffer_dir: Optional[Path] = None) -> list[str]:
        """Deterministically unlink post-commit abandoned staging/snapshot files within *buffer_dir*."""
        target_root = Path(buffer_dir).resolve() if buffer_dir is not None else self._buffer_dir
        if target_root is None or not target_root.exists():
            return []

        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT rel_path FROM abandoned_staging_files").fetchall()
        if not rows:
            return []

        rel_imm, abs_imm = self.immutable_protected_paths()
        protected_abs: set[Path] = set()
        for rel in rel_imm:
            try:
                protected_abs.add(ensure_within_root(rel, [target_root]))
            except (ValueError, PermissionError):
                continue
        for raw in abs_imm:
            try:
                protected_abs.add(Path(raw).resolve())
            except OSError:
                continue

        deleted: list[str] = []
        done_rows: list[str] = []
        for r in rows:
            rel = str(r["rel_path"] or "").strip()
            if not rel:
                done_rows.append(rel)
                continue
            try:
                resolved = ensure_within_root(rel, [target_root])
            except (ValueError, PermissionError):
                done_rows.append(rel)
                continue
            if resolved in protected_abs:
                done_rows.append(rel)
                continue
            try:
                if resolved.is_file():
                    resolved.unlink()
                    deleted.append(rel)
                done_rows.append(rel)
                # Best-effort remove empty temp subdirs created under .work/
                parent = resolved.parent
                if parent != target_root and parent.parent == target_root / ".work":
                    try:
                        parent.rmdir()
                    except OSError:
                        pass
            except OSError:
                continue

        if done_rows:
            with self._lock, self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                for rel in done_rows:
                    conn.execute("DELETE FROM abandoned_staging_files WHERE rel_path = ?", (rel,))
                conn.commit()
        return deleted

    def reconcile_abandoned_staging_tasks(
        self,
        *,
        now_iso: Optional[str] = None,
        staging_ttl_seconds: int = 180,
        buffer_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Consolidated recovery for expired staging reservations, claims, sessions, and leftover staging files."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now_dt = _parse_utc_iso(now_iso)
            now = now_dt.isoformat().replace("+00:00", "Z")
            staging_cutoff = datetime.fromtimestamp(
                now_dt.timestamp() - max(30, int(staging_ttl_seconds)),
                tz=timezone.utc,
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            recovered = self._reap_abandoned_staging_in_txn(conn, now, staging_cutoff)
            conn.commit()
        deleted = self.cleanup_abandoned_staging_files(buffer_dir=buffer_dir)
        return {"recovered_tasks": recovered, "deleted_files": deleted}

    def claim_watched_file(
        self,
        file_path: Path,
        size_bytes: int,
        mtime_ns: int,
        session_id: str = "",
        *,
        sha256: str = "",
        retain_original: bool = False,
        stale_after_seconds: int = 900,
        staging_ttl_seconds: int = 180,
        now_iso: Optional[str] = None,
        authorized_recording_lease_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Atomically claim a watched file generation and return claim metadata (or None if already owned/done).

        - Rejects unsealed files covered by an active recording lease unless ``authorized_recording_lease_id``
          matches that lease (fixes R9-P0-01).
        - Active pending/leased/processing distributed tasks keep claims alive indefinitely (P1-01).
        - Abandoned ``staging`` reservations whose lease expired are atomically reaped TOGETHER with
          their associated ``watched_files`` claims, reconciled sessions, and post-commit file cleanup (R6-P1-01).
        - Retries of failed generations preserve their original ``chunk_offset_sec`` (P1-02).
        - ``retain_original=True`` persists durable eviction immunity for buffer-backed originals (R5-P0-01).
        """
        resolved_target = Path(file_path).resolve()
        key = str(resolved_target)
        new_claim_id = f"clm_{secrets.token_hex(10)}"

        result: Optional[dict[str, Any]] = None
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now_dt = _parse_utc_iso(now_iso)
            now = now_dt.isoformat().replace("+00:00", "Z")
            stale_cutoff = datetime.fromtimestamp(
                now_dt.timestamp() - max(30, int(stale_after_seconds)),
                tz=timezone.utc,
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            staging_cutoff = datetime.fromtimestamp(
                now_dt.timestamp() - max(30, int(staging_ttl_seconds)),
                tz=timezone.utc,
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")

            # Consolidated transactional recovery of abandoned staging reservations + their claims (fixes R6-P1-01!)
            self._reap_abandoned_staging_in_txn(conn, now, staging_cutoff)

            # Fail closed: protect ALL active or unresolved recording leases across expiry until explicit exit/recovery (R14-P0-01!)
            rl_rows = conn.execute(
                """
                SELECT lease_id, output_dir_rel, output_dir_abs, segment_list_rel, segment_list_abs
                  FROM recording_leases
                 WHERE status IN ('active', 'unresolved')
                """
            ).fetchall()
            active_rec_leases = [
                {
                    "lease_id": str(r["lease_id"] or ""),
                    "output_dir_rel": str(r["output_dir_rel"] or ""),
                    "output_dir_abs": str(r["output_dir_abs"] or ""),
                    "segment_list_rel": str(r["segment_list_rel"] or ""),
                    "segment_list_abs": str(r["segment_list_abs"] or ""),
                }
                for r in rl_rows
            ]
            blocked_by_recorder = bool(
                active_rec_leases
                and self._is_protected_by_recording_leases(
                    resolved_target,
                    self._buffer_dir,
                    active_rec_leases,
                    ignore_lease_id=authorized_recording_lease_id,
                )
            )

            row = conn.execute("SELECT * FROM watched_files WHERE file_path = ?", (key,)).fetchone()
            same_generation = (
                row is not None
                and int(row["size_bytes"]) == int(size_bytes)
                and int(row["mtime_ns"]) == int(mtime_ns)
                and (not sha256 or not row["sha256"] or str(row["sha256"]) == sha256)
            )
            preserved_offset: Optional[float] = None
            preserved_session: str = session_id
            rejected = blocked_by_recorder or self._is_generation_completed_in_txn(
                conn,
                key,
                int(size_bytes),
                int(mtime_ns),
                sha256,
            )

            if not rejected and same_generation and row is not None:
                if row["status"] == "completed":
                    rejected = True
                elif row["status"] == "claiming":
                    existing_cid = str(row["claim_id"] or "")
                    active_task = None
                    if existing_cid:
                        active_task = conn.execute(
                            """
                            SELECT 1 FROM worker_tasks
                             WHERE source_file_path = ?
                               AND source_claim_id = ?
                               AND (
                                   status IN ('pending', 'leased', 'processing')
                                   OR (
                                       status = 'staging'
                                       AND (
                                           (lease_expires_at IS NOT NULL AND lease_expires_at != '' AND lease_expires_at > ?)
                                           OR ((lease_expires_at IS NULL OR lease_expires_at = '') AND created_at > ?)
                                       )
                                   )
                               )
                             LIMIT 1
                            """,
                            (key, existing_cid, now, staging_cutoff),
                        ).fetchone()
                    if active_task is not None or (row["claimed_at"] or "") > stale_cutoff:
                        rejected = True
                if not rejected:
                    if not preserved_session and row["session_id"]:
                        preserved_session = str(row["session_id"])
                    if row["chunk_offset_sec"] is not None:
                        cand_off = float(row["chunk_offset_sec"])
                        cand_dur = float(row["chunk_duration_sec"] or 0.0)
                        if preserved_session and self._has_timeline_overlap_in_txn(
                            conn,
                            preserved_session,
                            cand_off,
                            cand_dur,
                            exclude_file_path=key,
                        ):
                            preserved_offset = None
                        else:
                            preserved_offset = cand_off

            if not rejected:
                retain_flag = 1 if retain_original else 0
                if retain_original:
                    conn.execute(
                        """
                        INSERT INTO retained_paths (file_path, session_id, created_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(file_path) DO UPDATE SET
                            session_id = CASE WHEN retained_paths.session_id = '' THEN excluded.session_id ELSE retained_paths.session_id END
                        """,
                        (key, preserved_session, now),
                    )
                conn.execute(
                    """
                    INSERT INTO watched_files (
                        file_path, size_bytes, mtime_ns, sha256, session_id,
                        claim_id, chunk_offset_sec, chunk_duration_sec, retain_original,
                        status, claimed_at, processed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0.0, ?, 'claiming', ?, '')
                    ON CONFLICT(file_path) DO UPDATE SET
                        size_bytes = excluded.size_bytes,
                        mtime_ns = excluded.mtime_ns,
                        sha256 = excluded.sha256,
                        session_id = excluded.session_id,
                        claim_id = excluded.claim_id,
                        chunk_offset_sec = excluded.chunk_offset_sec,
                        chunk_duration_sec = CASE WHEN excluded.chunk_offset_sec IS NULL THEN 0.0 ELSE watched_files.chunk_duration_sec END,
                        retain_original = MAX(watched_files.retain_original, excluded.retain_original),
                        duplicate_suppressed = 0,
                        status = 'claiming',
                        claimed_at = excluded.claimed_at,
                        processed_at = ''
                    """,
                    (
                        key,
                        int(size_bytes),
                        int(mtime_ns),
                        sha256,
                        preserved_session,
                        new_claim_id,
                        preserved_offset,
                        retain_flag,
                        now,
                    ),
                )
                result = {
                    "claim_id": new_claim_id,
                    "preserved_offset_sec": preserved_offset,
                    "preserved_session_id": preserved_session or None,
                }
            conn.commit()

        # Always run deterministic post-commit cleanup even on rejected claims (fixes R7-P2-01!)
        try:
            self.cleanup_abandoned_staging_files()
        except Exception:
            pass
        return result

    @staticmethod
    def _has_timeline_overlap_in_txn(
        conn: sqlite3.Connection,
        session_id: str,
        start_sec: float,
        duration_sec: float,
        *,
        exclude_file_path: str = "",
        exclude_task_id: str = "",
    ) -> bool:
        """Return True if any non-duplicate committed or active media in session_id overlaps [start_sec, start_sec + dur)."""
        eps = 1e-6
        s0 = max(0.0, float(start_sec))
        s1 = s0 + (float(duration_sec) if float(duration_sec) > eps else 1e-3)
        if conn.execute(
            "SELECT 1 FROM segments WHERE session_id = ? AND end_sec > ? AND start_sec < ? LIMIT 1",
            (session_id, s0 + eps, s1 - eps),
        ).fetchone():
            return True
        if conn.execute(
            "SELECT 1 FROM session_media_intervals WHERE session_id = ? AND end_sec > ? AND start_sec < ? LIMIT 1",
            (session_id, s0 + eps, s1 - eps),
        ).fetchone():
            return True
        if conn.execute(
            """
            SELECT 1 FROM worker_tasks
             WHERE session_id = ?
               AND (? = '' OR task_id != ?)
               AND (? = '' OR source_file_path != ?)
               AND status IN ('staging', 'pending', 'leased', 'processing', 'completed')
               AND COALESCE(duplicate_suppressed, 0) = 0
               AND (time_offset_sec + CASE WHEN duration_sec > 0 THEN duration_sec ELSE 1e-3 END) > ?
               AND time_offset_sec < ?
             LIMIT 1
            """,
            (session_id, exclude_task_id, exclude_task_id, exclude_file_path, exclude_file_path, s0 + eps, s1 - eps),
        ).fetchone():
            return True
        if conn.execute(
            """
            SELECT 1 FROM watched_files
             WHERE session_id = ?
               AND (? = '' OR file_path != ?)
               AND chunk_offset_sec IS NOT NULL
               AND status IN ('claiming', 'completed')
               AND COALESCE(duplicate_suppressed, 0) = 0
               AND (chunk_offset_sec + CASE WHEN chunk_duration_sec > 0 THEN chunk_duration_sec ELSE 1e-3 END) > ?
               AND chunk_offset_sec < ?
             LIMIT 1
            """,
            (session_id, exclude_file_path, exclude_file_path, s0 + eps, s1 - eps),
        ).fetchone():
            return True
        return False

    def _reap_expired_session_claims_in_txn(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        *,
        exclude_file_path: str = "",
        stale_after_seconds: int = 900,
        staging_ttl_seconds: int = 180,
        now_iso: Optional[str] = None,
    ) -> int:
        """Transactionally recover expired abandoned claims in session_id while preserving active worker ownership (fixes R26-P1-03)."""
        now_dt = _parse_utc_iso(now_iso)
        now = now_dt.isoformat().replace("+00:00", "Z")
        stale_cutoff = datetime.fromtimestamp(
            now_dt.timestamp() - max(30, int(stale_after_seconds)),
            tz=timezone.utc,
        ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        staging_cutoff = datetime.fromtimestamp(
            now_dt.timestamp() - max(30, int(staging_ttl_seconds)),
            tz=timezone.utc,
        ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        self._reap_abandoned_staging_in_txn(conn, now, staging_cutoff)
        cur = conn.execute(
            """
            UPDATE watched_files
               SET status = 'failed',
                   claim_id = ''
             WHERE session_id = ?
               AND (? = '' OR file_path != ?)
               AND status = 'claiming'
               AND (claimed_at = '' OR claimed_at <= ?)
               AND NOT EXISTS (
                   SELECT 1 FROM worker_tasks wt
                    WHERE wt.source_file_path = watched_files.file_path
                      AND wt.source_claim_id = watched_files.claim_id
                      AND (
                          wt.status IN ('pending', 'leased', 'processing')
                          OR (
                              wt.status = 'staging'
                              AND (
                                  (wt.lease_expires_at IS NOT NULL AND wt.lease_expires_at != '' AND wt.lease_expires_at > ?)
                                  OR ((wt.lease_expires_at IS NULL OR wt.lease_expires_at = '') AND wt.created_at > ?)
                              )
                          )
                      )
               )
            """,
            (session_id, exclude_file_path, exclude_file_path, stale_cutoff, now, staging_cutoff),
        )
        return int(cur.rowcount or 0)

    def _has_unresolved_zero_duration_claim_in_txn(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        *,
        exclude_file_path: str = "",
        stale_after_seconds: int = 900,
        staging_ttl_seconds: int = 180,
        now_iso: Optional[str] = None,
    ) -> bool:
        """Return True if another live active claim in session_id holds an attached offset without a positive duration."""
        self._reap_expired_session_claims_in_txn(
            conn,
            session_id,
            exclude_file_path=exclude_file_path,
            stale_after_seconds=stale_after_seconds,
            staging_ttl_seconds=staging_ttl_seconds,
            now_iso=now_iso,
        )
        return (
            conn.execute(
                """
                SELECT 1 FROM watched_files
                 WHERE session_id = ?
                   AND (? = '' OR file_path != ?)
                   AND status = 'claiming'
                   AND chunk_offset_sec IS NOT NULL
                   AND COALESCE(chunk_duration_sec, 0.0) <= 0.0
                 LIMIT 1
                """,
                (session_id, exclude_file_path, exclude_file_path),
            ).fetchone()
            is not None
        )

    def attach_claim_timeline(
        self,
        file_path: Path,
        claim_id: str,
        *,
        session_id: str,
        chunk_offset_sec: Optional[float] = None,
        chunk_duration_sec: float = 0.0,
        stale_after_seconds: int = 900,
        now_iso: Optional[str] = None,
    ) -> float:
        """Atomically resolve, validate against collisions/unresolved zero-duration claims, and attach a claim offset in one BEGIN IMMEDIATE txn (fixes R24-P1-01, R25-P1-01, R25-P1-02 & R26-P1-02/03)."""
        key = str(Path(file_path).resolve())
        req_dur = max(0.0, float(chunk_duration_sec or 0.0))
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, chunk_offset_sec, chunk_duration_sec FROM watched_files WHERE file_path = ? AND claim_id = ?",
                (key, claim_id),
            ).fetchone()
            is_active_claim = row is None or str(row["status"] or "") == "claiming"
            existing_off = float(row["chunk_offset_sec"]) if (row is not None and row["chunk_offset_sec"] is not None) else None
            existing_dur = float(row["chunk_duration_sec"] or 0.0) if row is not None else 0.0
            eff_dur = req_dur if req_dur > 0.0 else existing_dur

            if not is_active_claim:
                resolved_offset = existing_off if existing_off is not None else (float(chunk_offset_sec) if chunk_offset_sec is not None else 0.0)
                conn.execute(
                    """
                    UPDATE watched_files
                       SET session_id = ?,
                           chunk_duration_sec = CASE WHEN ? > 0 THEN ? ELSE chunk_duration_sec END
                     WHERE file_path = ? AND claim_id = ?
                    """,
                    (session_id, req_dur, req_dur, key, claim_id),
                )
                conn.commit()
                return resolved_offset

            reallocate = False
            tail_cursor = self._get_session_timeline_cursor_in_txn(conn, session_id, exclude_file_path=key)
            if existing_off is not None:
                # Unknown-duration retries MUST NOT reuse a bounded historical hole ahead of later media (fixes R26-P1-02!)
                if eff_dur <= 0.0 and existing_off < tail_cursor - 1e-6:
                    reallocate = True
                elif self._has_timeline_overlap_in_txn(conn, session_id, existing_off, eff_dur, exclude_file_path=key):
                    reallocate = True
                else:
                    resolved_offset = existing_off
            elif chunk_offset_sec is not None:
                cand_off = float(chunk_offset_sec)
                if eff_dur <= 0.0 and cand_off < tail_cursor - 1e-6:
                    reallocate = True
                elif self._has_timeline_overlap_in_txn(conn, session_id, cand_off, eff_dur, exclude_file_path=key):
                    reallocate = True
                else:
                    resolved_offset = cand_off
            else:
                reallocate = True

            if reallocate:
                # Reap expired abandoned claims first, then serialize against any LIVE unresolved zero-duration claim (R25-P1-02 & R26-P1-03!).
                if self._has_unresolved_zero_duration_claim_in_txn(
                    conn,
                    session_id,
                    exclude_file_path=key,
                    stale_after_seconds=stale_after_seconds,
                    now_iso=now_iso,
                ):
                    conn.rollback()
                    raise PermissionError(
                        "Retryable timeline contention: another active claim in this session has an unresolved zero duration"
                    )
                resolved_offset = self._get_session_timeline_cursor_in_txn(conn, session_id, exclude_file_path=key)

            conn.execute(
                """
                UPDATE watched_files
                   SET session_id = ?,
                       chunk_offset_sec = ?,
                       chunk_duration_sec = CASE WHEN ? > 0 THEN ? ELSE chunk_duration_sec END
                 WHERE file_path = ? AND claim_id = ?
                """,
                (session_id, resolved_offset, req_dur, req_dur, key, claim_id),
            )
            conn.commit()
        return resolved_offset

    def renew_watched_file_claim(
        self,
        file_path: Path,
        claim_id: str,
        *,
        stale_after_seconds: int = 900,
        now_iso: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        deadline_monotonic: Optional[float] = None,
        clock: Any = None,
    ) -> bool:
        """Renew an unexpired local ASR claim timestamp under one cumulative deadline (R10-P1-01 & R11-P1-02)."""
        key = str(Path(file_path).resolve())
        lock_budget = self._remaining_budget(deadline_monotonic, timeout_seconds, clock)
        with self._acquire_lock(lock_budget):
            db_budget = self._remaining_budget(deadline_monotonic, timeout_seconds, clock)
            with self._connect(timeout=db_budget) as conn:
                conn.execute("BEGIN IMMEDIATE")
                self._remaining_budget(deadline_monotonic, None, clock)
                now_dt = _parse_utc_iso(now_iso)
                now = now_dt.isoformat().replace("+00:00", "Z")
                stale_cutoff = datetime.fromtimestamp(
                    now_dt.timestamp() - max(30, int(stale_after_seconds)),
                    tz=timezone.utc,
                ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
                cur = conn.execute(
                    "UPDATE watched_files SET claimed_at = ? WHERE file_path = ? AND claim_id = ? AND status = 'claiming' AND claimed_at > ?",
                    (now, key, claim_id, stale_cutoff),
                )
                conn.commit()
                return cur.rowcount > 0

    def release_watched_file_claim(
        self,
        file_path: str | Path,
        *,
        claim_id: Optional[str] = None,
    ) -> None:
        """Mark a failed claim retryable while preserving its durable logical chunk offset."""
        key = str(Path(file_path).resolve())
        with self._lock, self._connect() as conn:
            if claim_id:
                conn.execute(
                    "UPDATE watched_files SET status = 'failed', claim_id = '' WHERE file_path = ? AND claim_id = ? AND status = 'claiming'",
                    (key, claim_id),
                )
            else:
                conn.execute(
                    "UPDATE watched_files SET status = 'failed', claim_id = '' WHERE file_path = ? AND status = 'claiming'",
                    (key,),
                )
            conn.commit()

    # ------------------------------------------------------------------
    # Sessions & Segments
    # ------------------------------------------------------------------
    def create_session(
        self,
        *,
        title: str,
        channel_name: str,
        source_type: str = "stream",
        source_ref: str = "",
        domain_pack: str = "tech",
        status: str = "live",
        asr_backend: str = "whisper_cpp",
        asr_model: str = "large-v3-turbo",
        session_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        created_at: Optional[str] = None,
    ) -> dict[str, Any]:
        sid = session_id or f"ses_{uuid.uuid4().hex[:12]}"
        now = created_at or utc_now_iso()
        safe_ref = sanitize_url(redact_secrets(source_ref))
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, title, channel_name, source_type, source_ref,
                    domain_pack, status, asr_backend, asr_model,
                    created_at, updated_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    title.strip() or channel_name.strip() or sid,
                    channel_name.strip() or "Default Channel",
                    source_type,
                    safe_ref,
                    domain_pack,
                    status,
                    asr_backend,
                    asr_model,
                    now,
                    now,
                    json.dumps(metadata or {}, ensure_ascii=False),
                ),
            )
            conn.commit()
        return self.get_session(sid) or {}

    def update_session(
        self,
        session_id: str,
        *,
        status: Optional[str] = None,
        domain_pack: Optional[str] = None,
        title: Optional[str] = None,
        completed: bool = False,
        cleaned_bytes_delta: int = 0,
        metadata_updates: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            now = utc_now_iso()
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            if row is None:
                return None
            next_status = status or row["status"]
            next_pack = domain_pack or row["domain_pack"]
            next_title = title or row["title"]
            next_completed = now if completed else row["completed_at"]
            next_cleaned = int(row["cleaned_bytes"] or 0) + max(0, int(cleaned_bytes_delta))
            meta = json.loads(row["metadata_json"] or "{}")
            if metadata_updates:
                meta.update(metadata_updates)
            conn.execute(
                """
                UPDATE sessions
                   SET title = ?,
                       domain_pack = ?,
                       status = ?,
                       updated_at = ?,
                       completed_at = ?,
                       cleaned_bytes = ?,
                       metadata_json = ?
                 WHERE session_id = ?
                """,
                (
                    next_title,
                    next_pack,
                    next_status,
                    now,
                    next_completed,
                    next_cleaned,
                    json.dumps(meta, ensure_ascii=False),
                    session_id,
                ),
            )
            conn.commit()
        return self.get_session(session_id)

    def _reconcile_session_in_txn(self, conn: sqlite3.Connection, session_id: str, now: str) -> None:
        row = conn.execute("SELECT status, metadata_json FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if row is None:
            return
        meta = json.loads(row["metadata_json"] or "{}")
        if not meta.get("capture_ended"):
            return
        counts = conn.execute(
            """
            SELECT
                SUM(CASE WHEN status IN ('staging', 'pending', 'leased', 'processing') THEN 1 ELSE 0 END) AS active_cnt,
                SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_cnt
              FROM worker_tasks
             WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()
        active_cnt = int(counts["active_cnt"] or 0)
        failed_cnt = int(counts["failed_cnt"] or 0)
        if active_cnt > 0:
            conn.execute(
                "UPDATE sessions SET status = 'processing', updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
        elif failed_cnt > 0 or meta.get("capture_failed"):
            conn.execute(
                "UPDATE sessions SET status = 'failed', updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
        else:
            conn.execute(
                "UPDATE sessions SET status = 'completed', completed_at = COALESCE(completed_at, ?), updated_at = ? WHERE session_id = ?",
                (now, now, session_id),
            )

    def mark_capture_ended(self, session_id: str, *, capture_failed: bool = False) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = utc_now_iso()
            row = conn.execute("SELECT metadata_json FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            if row is None:
                conn.rollback()
                return None
            meta = json.loads(row["metadata_json"] or "{}")
            meta["capture_ended"] = True
            if capture_failed:
                meta["capture_failed"] = True
            conn.execute(
                "UPDATE sessions SET metadata_json = ?, updated_at = ? WHERE session_id = ?",
                (json.dumps(meta, ensure_ascii=False), now, session_id),
            )
            self._reconcile_session_in_txn(conn, session_id, now)
            conn.commit()
        return self.get_session(session_id)

    def add_segments_batch(
        self,
        session_id: str,
        items: list[dict[str, Any]],
        *,
        chunk_index: int = 0,
        created_at: Optional[str] = None,
        watch_completion: Optional[tuple[Path, int, int, str]] = None,
        direct_retained_generation: Optional[tuple[Path, int, int, str]] = None,
        direct_generation: Optional[tuple[Path, int, int, str]] = None,
        persist_retention: bool = False,
        duplicate_out: Optional[dict[str, Any]] = None,
        expected_chunk_offset_sec: Optional[float] = None,
        chunk_end_sec: float = 0.0,
        chunk_duration_sec: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Atomically verify claim ownership, commit segments once per generation, advance monotonic cursor, and complete claim/generation."""
        saved: list[dict[str, Any]] = []
        effective_direct = direct_generation if direct_generation is not None else direct_retained_generation
        should_retain = bool(persist_retention or (direct_retained_generation is not None))
        claim_offset_delta = 0.0
        effective_chunk_end = float(chunk_end_sec or 0.0)
        interval_source_kind = "direct"
        interval_source_ref = ""
        interval_auth_offset: Optional[float] = None
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = created_at or utc_now_iso()

            # Enforce continued claim ownership and exactly-once generation completion BEFORE inserting any segment
            # (fixes P1-01, R6-P1-03, R14-P1-01, R16-P1-01, R17-P1-01, R18-P1-01, R19-P1-01, R23-P1-03 & R26-P1-01/02!)
            if watch_completion is not None:
                w_path, w_size, w_mtime_ns, w_claim_id = watch_completion
                w_key = str(Path(w_path).resolve())
                interval_source_kind = "watched"
                interval_source_ref = w_key
                w_row = conn.execute(
                    """
                    SELECT sha256, chunk_offset_sec FROM watched_files
                     WHERE file_path = ?
                       AND size_bytes = ?
                       AND mtime_ns = ?
                       AND claim_id = ?
                       AND status = 'claiming'
                    """,
                    (w_key, int(w_size), int(w_mtime_ns), w_claim_id),
                ).fetchone()
                if w_row is None:
                    conn.rollback()
                    raise PermissionError("Watch claim lost or superseded before local commit")
                w_sha = str(w_row["sha256"] or "")
                prior_gen = self._get_completed_generation_in_txn(conn, w_key, int(w_size), int(w_mtime_ns), w_sha)
                inserted_gen = (
                    False
                    if prior_gen is not None
                    else self._try_record_completed_generation_once_in_txn(
                        conn,
                        w_key,
                        int(w_size),
                        int(w_mtime_ns),
                        w_sha,
                        session_id,
                        now,
                    )
                )
                # Commit-time collision validation for watched completions (fixes R26-P1-02!):
                # if an unknown-duration or expanding claim now collides with committed/active media, reallocate to free tail!
                final_w_offset = float(w_row["chunk_offset_sec"]) if w_row["chunk_offset_sec"] is not None else None
                final_w_dur = float(chunk_duration_sec or 0.0)
                if inserted_gen and final_w_offset is not None:
                    base_ref_off = float(expected_chunk_offset_sec) if expected_chunk_offset_sec is not None else final_w_offset
                    raw_span_end = max(
                        (
                            max(float(it.get("start_sec") or 0.0), float(it.get("end_sec") or it.get("start_sec") or 0.0))
                            for it in items
                            if str(it.get("text") or "").strip()
                        ),
                        default=0.0,
                    )
                    inferred_dur = max(float(chunk_duration_sec or 0.0), max(0.0, raw_span_end - base_ref_off))
                    final_w_dur = inferred_dur
                    if inferred_dur > 1e-6 and self._has_timeline_overlap_in_txn(
                        conn,
                        session_id,
                        final_w_offset,
                        inferred_dur,
                        exclude_file_path=w_key,
                    ):
                        final_w_offset = self._get_session_timeline_cursor_in_txn(conn, session_id, exclude_file_path=w_key)
                    interval_auth_offset = final_w_offset
                    claim_offset_delta = final_w_offset - base_ref_off
                    if inferred_dur > 1e-6:
                        effective_chunk_end = max(0.0, final_w_offset + inferred_dur)
                    elif abs(claim_offset_delta) > 1e-6:
                        effective_chunk_end = max(0.0, effective_chunk_end + claim_offset_delta)

                cur = conn.execute(
                    """
                    UPDATE watched_files
                       SET status = 'completed',
                           processed_at = ?,
                           session_id = ?,
                           duplicate_suppressed = ?,
                           chunk_offset_sec = CASE WHEN ? IS NOT NULL THEN ? ELSE chunk_offset_sec END,
                           chunk_duration_sec = CASE WHEN ? > chunk_duration_sec THEN ? ELSE chunk_duration_sec END
                     WHERE file_path = ?
                       AND size_bytes = ?
                       AND mtime_ns = ?
                       AND claim_id = ?
                       AND status = 'claiming'
                    """,
                    (
                        now,
                        session_id,
                        0 if inserted_gen else 1,
                        final_w_offset,
                        final_w_offset,
                        final_w_dur,
                        final_w_dur,
                        w_key,
                        int(w_size),
                        int(w_mtime_ns),
                        w_claim_id,
                    ),
                )
                if cur.rowcount != 1:
                    conn.rollback()
                    raise PermissionError("Watch claim lost or superseded before local commit")
                if not inserted_gen:
                    # Same generation was already committed by a concurrent operation: finalize claim idempotently,
                    # reconcile any queued/completed successor offsets that incorporated this duplicate slot,
                    # and return without inserting duplicate segments or advancing the cursor (R18-P1-01 & R22-P1-01!).
                    if w_row["chunk_offset_sec"] is not None and float(chunk_duration_sec) > 0:
                        self._reconcile_suppressed_duplicate_gap_in_txn(
                            conn,
                            session_id,
                            float(w_row["chunk_offset_sec"]),
                            float(chunk_duration_sec),
                            exclude_file_path=w_key,
                            now=now,
                        )
                    if duplicate_out is not None:
                        duplicate_out["duplicate"] = True
                        duplicate_out["existing_session_id"] = str((prior_gen or {}).get("session_id") or "")
                    conn.commit()
                    return []
            elif effective_direct is not None:
                interval_source_ref = str(Path(effective_direct[0]).resolve())
                # Atomically deduplicate direct generation completion in completed_file_generations regardless of
                # retention eligibility; persist retained_paths / retain_original ONLY when should_retain=True;
                # roll back BEFORE inserting segments if a DIFFERENT generation holds an active watcher claim, and
                # return idempotently without duplicating segments if the SAME generation was already committed
                # (fixes R14-P1-01, R16-P1-01, R17-P1-01, R18-P1-01 & R19-P1-01!).
                r_path, r_size, r_mtime_ns, r_sha = effective_direct
                r_key = str(Path(r_path).resolve())
                existing = conn.execute(
                    "SELECT status, size_bytes, mtime_ns, sha256 FROM watched_files WHERE file_path = ?",
                    (r_key,),
                ).fetchone()
                if existing is not None and str(existing["status"]) == "claiming":
                    same_gen = (
                        int(existing["size_bytes"]) == int(r_size)
                        and int(existing["mtime_ns"]) == int(r_mtime_ns)
                        and (not r_sha or str(existing["sha256"]) == r_sha)
                    )
                    if not same_gen:
                        conn.rollback()
                        raise PermissionError(
                            "Retryable generation conflict: cannot commit direct transcription while another generation owns file_path"
                        )
                    prior_gen = self._get_completed_generation_in_txn(conn, r_key, int(r_size), int(r_mtime_ns), r_sha)
                    inserted_gen = (
                        False
                        if prior_gen is not None
                        else self._try_record_completed_generation_once_in_txn(
                            conn,
                            r_key,
                            int(r_size),
                            int(r_mtime_ns),
                            r_sha,
                            session_id,
                            now,
                        )
                    )
                    if should_retain:
                        conn.execute(
                            """
                            INSERT INTO retained_paths (file_path, session_id, created_at)
                            VALUES (?, ?, ?)
                            ON CONFLICT(file_path) DO UPDATE SET
                                session_id = CASE WHEN retained_paths.session_id = '' THEN excluded.session_id ELSE retained_paths.session_id END
                            """,
                            (r_key, session_id, now),
                        )
                        conn.execute(
                            "UPDATE watched_files SET retain_original = 1 WHERE file_path = ?",
                            (r_key,),
                        )
                    if not inserted_gen:
                        if duplicate_out is not None:
                            duplicate_out["duplicate"] = True
                            duplicate_out["existing_session_id"] = str((prior_gen or {}).get("session_id") or "")
                        conn.commit()
                        return []
                else:
                    prior_gen = self._get_completed_generation_in_txn(conn, r_key, int(r_size), int(r_mtime_ns), r_sha)
                    inserted_gen = (
                        False
                        if prior_gen is not None
                        else self._try_record_completed_generation_once_in_txn(
                            conn,
                            r_key,
                            int(r_size),
                            int(r_mtime_ns),
                            r_sha,
                            session_id,
                            now,
                        )
                    )
                    retain_flag = 1 if should_retain else 0
                    if should_retain:
                        conn.execute(
                            """
                            INSERT INTO retained_paths (file_path, session_id, created_at)
                            VALUES (?, ?, ?)
                            ON CONFLICT(file_path) DO UPDATE SET
                                session_id = CASE WHEN retained_paths.session_id = '' THEN excluded.session_id ELSE retained_paths.session_id END
                            """,
                            (r_key, session_id, now),
                        )
                    if existing is None:
                        conn.execute(
                            """
                            INSERT INTO watched_files (
                                file_path, size_bytes, mtime_ns, sha256, session_id,
                                claim_id, chunk_offset_sec, chunk_duration_sec, retain_original,
                                status, claimed_at, processed_at
                            ) VALUES (?, ?, ?, ?, ?, '', NULL, ?, ?, 'completed', '', ?)
                            """,
                            (
                                r_key,
                                int(r_size),
                                int(r_mtime_ns),
                                r_sha,
                                session_id,
                                float(chunk_duration_sec),
                                retain_flag,
                                now,
                            ),
                        )
                    elif str(existing["status"]) != "completed":
                        conn.execute(
                            """
                            UPDATE watched_files
                               SET size_bytes = ?,
                                   mtime_ns = ?,
                                   sha256 = ?,
                                   session_id = ?,
                                   claim_id = '',
                                   chunk_duration_sec = CASE WHEN ? > 0 THEN ? ELSE chunk_duration_sec END,
                                   retain_original = MAX(retain_original, ?),
                                   duplicate_suppressed = ?,
                                   status = 'completed',
                                   claimed_at = '',
                                   processed_at = ?
                             WHERE file_path = ?
                            """,
                            (
                                int(r_size),
                                int(r_mtime_ns),
                                r_sha,
                                session_id,
                                float(chunk_duration_sec),
                                float(chunk_duration_sec),
                                retain_flag,
                                0 if inserted_gen else 1,
                                now,
                                r_key,
                            ),
                        )
                    elif should_retain:
                        conn.execute(
                            """
                            UPDATE watched_files
                               SET retain_original = 1,
                                   session_id = CASE WHEN session_id = '' THEN ? ELSE session_id END
                             WHERE file_path = ?
                            """,
                            (session_id, r_key),
                        )
                    if not inserted_gen:
                        if duplicate_out is not None:
                            duplicate_out["duplicate"] = True
                            duplicate_out["existing_session_id"] = str((prior_gen or {}).get("session_id") or "")
                        conn.commit()
                        return []

            sess = conn.execute(
                "SELECT channel_name, total_duration_sec, media_cursor_sec FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if sess is None:
                conn.rollback()
                raise KeyError(f"Session not found: {session_id}")

            max_end = float(sess["total_duration_sec"] or 0.0)
            prev_cursor = float(sess["media_cursor_sec"] or 0.0)
            batch_max_end = 0.0
            batch_min_start: Optional[float] = None
            total_corr = 0
            for item in items:
                cleaned = str(item.get("text") or "").strip()
                if not cleaned:
                    continue
                raw = str(item.get("raw_text") if item.get("raw_text") is not None else cleaned).strip()
                start_sec = max(0.0, float(item.get("start_sec") or 0.0) + claim_offset_delta)
                end_val = max(start_sec, float(item.get("end_sec") or item.get("start_sec") or 0.0) + claim_offset_delta)
                corr_list = list(item.get("corrections") or [])
                speaker = str(item.get("speaker") or "")
                confidence = float(item.get("confidence") or 0.95)
                cur = conn.execute(
                    """
                    INSERT INTO segments (
                        session_id, chunk_index, start_sec, end_sec,
                        raw_text, text, corrections_json, speaker, confidence, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        int(item.get("chunk_index", chunk_index)),
                        start_sec,
                        end_val,
                        raw,
                        cleaned,
                        json.dumps(corr_list, ensure_ascii=False),
                        speaker,
                        confidence,
                        now,
                    ),
                )
                seg_id = int(cur.lastrowid)
                if self._fts_enabled:
                    conn.execute(
                        "INSERT INTO segments_fts (segment_id, session_id, channel_name, text) VALUES (?, ?, ?, ?)",
                        (seg_id, session_id, sess["channel_name"], cleaned),
                    )
                max_end = max(max_end, end_val)
                batch_max_end = max(batch_max_end, end_val)
                batch_min_start = start_sec if batch_min_start is None else min(batch_min_start, start_sec)
                total_corr += len(corr_list)
                saved.append(
                    {
                        "id": seg_id,
                        "session_id": session_id,
                        "chunk_index": int(item.get("chunk_index", chunk_index)),
                        "start_sec": round(start_sec, 2),
                        "end_sec": round(end_val, 2),
                        "timestamp_label": format_timestamp(start_sec),
                        "raw_text": raw,
                        "text": cleaned,
                        "corrections": corr_list,
                        "speaker": speaker,
                        "confidence": round(confidence, 3),
                        "created_at": now,
                    }
                )

            # Persist authoritative committed media interval boundaries for ALL non-duplicate Direct & Watched
            # completions (including trailing/full silence) independently of mutable watched_files paths so
            # replacement generations never erase silent media occupancy (fixes R23-P1-02 & R26-P1-01!).
            iv_end = max(effective_chunk_end, batch_max_end)
            if iv_end > 0.0:
                if interval_auth_offset is not None:
                    iv_start = max(0.0, interval_auth_offset)
                elif float(chunk_duration_sec) > 0.0:
                    iv_start = max(0.0, iv_end - float(chunk_duration_sec))
                elif batch_min_start is not None:
                    iv_start = batch_min_start
                else:
                    iv_start = min(prev_cursor, iv_end)
                conn.execute(
                    """
                    INSERT INTO session_media_intervals (
                        session_id, start_sec, end_sec, source_kind, source_ref, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, iv_start, iv_end, interval_source_kind, interval_source_ref, now),
                )

            next_cursor = max(prev_cursor, max_end, effective_chunk_end)
            if saved or next_cursor > prev_cursor:
                conn.execute(
                    """
                    UPDATE sessions
                       SET total_segments = total_segments + ?,
                           total_duration_sec = ?,
                           media_cursor_sec = ?,
                           correction_count = correction_count + ?,
                           updated_at = ?
                     WHERE session_id = ?
                    """,
                    (len(saved), max_end, next_cursor, total_corr, now, session_id),
                )
            conn.commit()
        return saved

    def add_segment(
        self,
        session_id: str,
        *,
        text: str,
        raw_text: Optional[str] = None,
        start_sec: float = 0.0,
        end_sec: float = 0.0,
        chunk_index: int = 0,
        corrections: Optional[list[dict[str, Any]]] = None,
        speaker: str = "",
        confidence: float = 0.95,
        created_at: Optional[str] = None,
    ) -> dict[str, Any]:
        batch = self.add_segments_batch(
            session_id,
            [
                {
                    "text": text,
                    "raw_text": raw_text if raw_text is not None else text,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "chunk_index": chunk_index,
                    "corrections": corrections or [],
                    "speaker": speaker,
                    "confidence": confidence,
                }
            ],
            chunk_index=chunk_index,
            created_at=created_at,
        )
        if not batch:
            raise ValueError("Segment text cannot be empty")
        return batch[0]

    def list_sessions(self, *, domain_pack: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if domain_pack:
                rows = conn.execute(
                    """
                    SELECT s.*, (SELECT COUNT(*) FROM insights i WHERE i.session_id = s.session_id) AS has_insight
                      FROM sessions s
                     WHERE s.domain_pack = ?
                     ORDER BY CASE s.status WHEN 'live' THEN 0 WHEN 'processing' THEN 1 ELSE 2 END, s.updated_at DESC
                     LIMIT ?
                    """,
                    (domain_pack, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT s.*, (SELECT COUNT(*) FROM insights i WHERE i.session_id = s.session_id) AS has_insight
                      FROM sessions s
                     ORDER BY CASE s.status WHEN 'live' THEN 0 WHEN 'processing' THEN 1 ELSE 2 END, s.updated_at DESC
                     LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [self._row_to_session(r) for r in rows]

    def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.*, (SELECT COUNT(*) FROM insights i WHERE i.session_id = s.session_id) AS has_insight
                  FROM sessions s
                 WHERE s.session_id = ?
                """,
                (session_id,),
            ).fetchone()
        return self._row_to_session(row) if row else None

    def get_segments(
        self,
        session_id: str,
        *,
        after_id: int = 0,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        order_clause = "ORDER BY id ASC" if int(after_id) > 0 else "ORDER BY start_sec ASC, id ASC"
        with self._lock, self._connect() as conn:
            if limit is None:
                rows = conn.execute(
                    f"SELECT * FROM segments WHERE session_id = ? AND id > ? {order_clause}",
                    (session_id, int(after_id)),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT * FROM segments WHERE session_id = ? AND id > ? {order_clause} LIMIT ?",
                    (session_id, int(after_id), max(1, int(limit))),
                ).fetchall()
        return [self._row_to_segment(r) for r in rows]

    # ------------------------------------------------------------------
    # Insights
    # ------------------------------------------------------------------
    def save_insight(self, session_id: str, insight: dict[str, Any]) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            now = utc_now_iso()
            sess = conn.execute("SELECT title, domain_pack FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            if sess is None:
                raise KeyError(f"Session not found: {session_id}")

            domain_pack = str(insight.get("domain_pack") or sess["domain_pack"])
            provider = str(insight.get("provider") or "heuristic")
            model = str(insight.get("model") or "")
            summary = str(insight.get("summary") or "")
            takeaways = list(insight.get("key_takeaways") or [])
            chapters = list(insight.get("chapters") or [])
            quotes = list(insight.get("timestamped_quotes") or [])
            actions = list(insight.get("action_items") or [])
            topics = list(insight.get("topics") or [])
            markdown = str(insight.get("markdown") or "")

            conn.execute(
                """
                INSERT INTO insights (
                    session_id, domain_pack, provider, model, summary,
                    key_takeaways_json, chapters_json, quotes_json,
                    action_items_json, topics_json, markdown, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    domain_pack = excluded.domain_pack,
                    provider = excluded.provider,
                    model = excluded.model,
                    summary = excluded.summary,
                    key_takeaways_json = excluded.key_takeaways_json,
                    chapters_json = excluded.chapters_json,
                    quotes_json = excluded.quotes_json,
                    action_items_json = excluded.action_items_json,
                    topics_json = excluded.topics_json,
                    markdown = excluded.markdown,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    domain_pack,
                    provider,
                    model,
                    summary,
                    json.dumps(takeaways, ensure_ascii=False),
                    json.dumps(chapters, ensure_ascii=False),
                    json.dumps(quotes, ensure_ascii=False),
                    json.dumps(actions, ensure_ascii=False),
                    json.dumps(topics, ensure_ascii=False),
                    markdown,
                    now,
                ),
            )

            if self._fts_enabled:
                conn.execute("DELETE FROM insights_fts WHERE session_id = ?", (session_id,))
                conn.execute(
                    "INSERT INTO insights_fts (session_id, title, summary, markdown) VALUES (?, ?, ?, ?)",
                    (session_id, sess["title"], summary, markdown),
                )
            conn.commit()
        return self.get_insight(session_id) or {}

    def get_insight(self, session_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM insights WHERE session_id = ?", (session_id,)).fetchone()
        if not row:
            return None
        return {
            "session_id": row["session_id"],
            "domain_pack": row["domain_pack"],
            "provider": row["provider"],
            "model": row["model"],
            "summary": row["summary"],
            "key_takeaways": json.loads(row["key_takeaways_json"] or "[]"),
            "chapters": json.loads(row["chapters_json"] or "[]"),
            "timestamped_quotes": json.loads(row["quotes_json"] or "[]"),
            "action_items": json.loads(row["action_items_json"] or "[]"),
            "topics": json.loads(row["topics_json"] or "[]"),
            "markdown": row["markdown"],
            "updated_at": row["updated_at"],
        }

    # ------------------------------------------------------------------
    # SQLite FTS5 Search (+ CJK substring fallback)
    # ------------------------------------------------------------------
    def search(self, query: str, *, limit: int = 30) -> dict[str, Any]:
        cleaned = (query or "").strip()
        if not cleaned:
            return {"query": "", "engine": "fts5" if self._fts_enabled else "like", "hits": []}

        hits: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        fts_query = _sanitize_fts_query(cleaned)

        with self._lock, self._connect() as conn:
            if self._fts_enabled and fts_query:
                try:
                    rows = conn.execute(
                        """
                        SELECT seg.id, seg.session_id, seg.start_sec, seg.text,
                               s.title, s.channel_name, s.domain_pack,
                               bm25(segments_fts) AS rank
                          FROM segments_fts
                          JOIN segments seg ON seg.id = segments_fts.segment_id
                          JOIN sessions s ON s.session_id = seg.session_id
                         WHERE segments_fts MATCH ?
                         ORDER BY rank ASC
                         LIMIT ?
                        """,
                        (fts_query, limit),
                    ).fetchall()
                    for r in rows:
                        key = ("segment", str(r["id"]))
                        seen_keys.add(key)
                        hits.append(
                            {
                                "type": "segment",
                                "segment_id": r["id"],
                                "session_id": r["session_id"],
                                "title": r["title"],
                                "channel_name": r["channel_name"],
                                "domain_pack": r["domain_pack"],
                                "start_sec": round(float(r["start_sec"]), 2),
                                "timestamp_label": format_timestamp(float(r["start_sec"])),
                                "snippet": r["text"],
                            }
                        )

                    insight_rows = conn.execute(
                        """
                        SELECT i.session_id, i.summary, s.title, s.channel_name, s.domain_pack,
                               bm25(insights_fts) AS rank
                          FROM insights_fts
                          JOIN insights i ON i.session_id = insights_fts.session_id
                          JOIN sessions s ON s.session_id = i.session_id
                         WHERE insights_fts MATCH ?
                         ORDER BY rank ASC
                         LIMIT ?
                        """,
                        (fts_query, max(5, limit // 3)),
                    ).fetchall()
                    for r in insight_rows:
                        key = ("insight", r["session_id"])
                        seen_keys.add(key)
                        hits.append(
                            {
                                "type": "insight",
                                "session_id": r["session_id"],
                                "title": r["title"],
                                "channel_name": r["channel_name"],
                                "domain_pack": r["domain_pack"],
                                "start_sec": 0.0,
                                "timestamp_label": "Insight",
                                "snippet": r["summary"],
                            }
                        )
                except sqlite3.OperationalError:
                    pass

            if len(hits) < limit:
                like_pat = f"%{cleaned}%"
                rows = conn.execute(
                    """
                    SELECT seg.id, seg.session_id, seg.start_sec, seg.text,
                           s.title, s.channel_name, s.domain_pack
                      FROM segments seg
                      JOIN sessions s ON s.session_id = seg.session_id
                     WHERE seg.text LIKE ? OR seg.raw_text LIKE ? OR s.title LIKE ?
                     ORDER BY seg.id DESC
                     LIMIT ?
                    """,
                    (like_pat, like_pat, like_pat, limit),
                ).fetchall()
                for r in rows:
                    key = ("segment", str(r["id"]))
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    hits.append(
                        {
                            "type": "segment",
                            "segment_id": r["id"],
                            "session_id": r["session_id"],
                            "title": r["title"],
                            "channel_name": r["channel_name"],
                            "domain_pack": r["domain_pack"],
                            "start_sec": round(float(r["start_sec"]), 2),
                            "timestamp_label": format_timestamp(float(r["start_sec"])),
                            "snippet": r["text"],
                        }
                    )
                    if len(hits) >= limit:
                        break

                if len(hits) < limit:
                    i_rows = conn.execute(
                        """
                        SELECT i.session_id, i.summary, s.title, s.channel_name, s.domain_pack
                          FROM insights i
                          JOIN sessions s ON s.session_id = i.session_id
                         WHERE i.summary LIKE ? OR i.markdown LIKE ?
                         ORDER BY i.updated_at DESC
                         LIMIT ?
                        """,
                        (like_pat, like_pat, limit - len(hits)),
                    ).fetchall()
                    for r in i_rows:
                        key = ("insight", r["session_id"])
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        hits.append(
                            {
                                "type": "insight",
                                "session_id": r["session_id"],
                                "title": r["title"],
                                "channel_name": r["channel_name"],
                                "domain_pack": r["domain_pack"],
                                "start_sec": 0.0,
                                "timestamp_label": "Insight",
                                "snippet": r["summary"],
                            }
                        )

        return {
            "query": cleaned,
            "engine": "sqlite-fts5" if self._fts_enabled else "sqlite-like",
            "total": len(hits),
            "hits": hits[:limit],
        }

    # ------------------------------------------------------------------
    # Export helpers (TXT / SRT / Markdown)
    # ------------------------------------------------------------------
    def export_session(self, session_id: str, fmt: str = "markdown") -> tuple[str, str]:
        session = self.get_session(session_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")
        segments = self.get_segments(session_id, limit=None)
        insight = self.get_insight(session_id)
        normalized = fmt.strip().lower()

        if normalized == "txt":
            lines = [f"[{s['timestamp_label']}] {s['text']}" for s in segments]
            return "\n".join(lines) + ("\n" if lines else ""), "text/plain; charset=utf-8"

        if normalized == "srt":
            blocks = []
            for idx, seg in enumerate(segments, start=1):
                blocks.append(
                    f"{idx}\n"
                    f"{format_srt_timestamp(seg['start_sec'])} --> {format_srt_timestamp(seg['end_sec'])}\n"
                    f"{seg['text']}\n"
                )
            return "\n".join(blocks), "text/plain; charset=utf-8"

        md_lines = [
            f"# {session['title']}",
            "",
            f"- **Channel**: {session['channel_name']}",
            f"- **Domain Pack**: `{session['domain_pack']}`",
            f"- **Status**: `{session['status']}`",
            f"- **Duration**: {format_timestamp(session['total_duration_sec'])}",
            f"- **Glossary Corrections**: {session['correction_count']}",
            "",
        ]
        if insight and insight.get("markdown"):
            md_lines.append(insight["markdown"].strip())
            md_lines.append("")
        md_lines.append("## Timestamped Transcript")
        md_lines.append("")
        for seg in segments:
            speaker = f"**{seg['speaker']}**: " if seg.get("speaker") else ""
            md_lines.append(f"- `{seg['timestamp_label']}` {speaker}{seg['text']}")
        return "\n".join(md_lines) + "\n", "text/markdown; charset=utf-8"

    # ------------------------------------------------------------------
    # Distributed Workers & Two-Phase Staging + In-Lock Lease Validation
    # ------------------------------------------------------------------
    def upsert_worker(
        self,
        *,
        worker_id: str,
        display_name: str,
        gpu_class: str,
        gpu_score: int,
        max_concurrency: int,
        asr_backend: str,
        platform: str,
        token_hash: str,
        ip_address: str = "",
        status: str = "online",
        metrics: Optional[dict[str, Any]] = None,
        completed_tasks: Optional[int] = None,
        failed_tasks: Optional[int] = None,
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            now = utc_now_iso()
            existing = conn.execute("SELECT * FROM workers WHERE worker_id = ?", (worker_id,)).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE workers
                       SET display_name = ?,
                           gpu_class = ?,
                           gpu_score = ?,
                           max_concurrency = ?,
                           asr_backend = ?,
                           platform = ?,
                           token_hash = CASE WHEN ? != '' THEN ? ELSE token_hash END,
                           ip_address = CASE WHEN ? != '' THEN ? ELSE ip_address END,
                           status = ?,
                           metrics_json = ?,
                           completed_tasks = COALESCE(?, completed_tasks),
                           failed_tasks = COALESCE(?, failed_tasks),
                           last_heartbeat_at = ?
                     WHERE worker_id = ?
                    """,
                    (
                        display_name,
                        gpu_class,
                        int(gpu_score),
                        max(1, int(max_concurrency)),
                        asr_backend,
                        platform,
                        token_hash,
                        token_hash,
                        ip_address,
                        ip_address,
                        status,
                        json.dumps(metrics or {}, ensure_ascii=False),
                        completed_tasks,
                        failed_tasks,
                        now,
                        worker_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO workers (
                        worker_id, display_name, gpu_class, gpu_score, max_concurrency,
                        current_load, asr_backend, platform, token_hash, ip_address,
                        status, metrics_json, completed_tasks, failed_tasks,
                        registered_at, last_heartbeat_at
                    ) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        worker_id,
                        display_name,
                        gpu_class,
                        int(gpu_score),
                        max(1, int(max_concurrency)),
                        asr_backend,
                        platform,
                        token_hash,
                        ip_address,
                        status,
                        json.dumps(metrics or {}, ensure_ascii=False),
                        int(completed_tasks or 0),
                        int(failed_tasks or 0),
                        now,
                        now,
                    ),
                )
            conn.commit()
        return self.get_worker(worker_id) or {}

    def get_worker(self, worker_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM workers WHERE worker_id = ?", (worker_id,)).fetchone()
        return self._row_to_worker(row) if row else None

    def get_worker_token_hash(self, worker_id: str) -> Optional[str]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT token_hash FROM workers WHERE worker_id = ?", (worker_id,)).fetchone()
        return str(row["token_hash"]) if row else None

    def list_workers(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM workers ORDER BY gpu_score DESC, worker_id ASC").fetchall()
        return [self._row_to_worker(r) for r in rows]

    def mark_stale_workers_offline(self, timeout_seconds: int = 90) -> int:
        with self._lock, self._connect() as conn:
            cutoff = datetime.fromtimestamp(
                datetime.now(timezone.utc).timestamp() - max(15, int(timeout_seconds)),
                tz=timezone.utc,
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            cur = conn.execute(
                """
                UPDATE workers
                   SET status = 'offline', current_load = 0
                 WHERE status IN ('online', 'busy')
                   AND last_heartbeat_at < ?
                """,
                (cutoff,),
            )
            conn.commit()
            return cur.rowcount

    def update_worker_heartbeat(
        self,
        worker_id: str,
        *,
        current_load: int = 0,
        metrics: Optional[dict[str, Any]] = None,
        status: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            now = utc_now_iso()
            row = conn.execute("SELECT * FROM workers WHERE worker_id = ?", (worker_id,)).fetchone()
            if row is None:
                return None
            next_status = status or ("busy" if current_load > 0 else "online")
            conn.execute(
                """
                UPDATE workers
                   SET current_load = ?,
                       status = ?,
                       metrics_json = ?,
                       last_heartbeat_at = ?
                 WHERE worker_id = ?
                """,
                (
                    max(0, int(current_load)),
                    next_status,
                    json.dumps(metrics or {}, ensure_ascii=False),
                    now,
                    worker_id,
                ),
            )
            conn.commit()
        return self.get_worker(worker_id)

    def enqueue_worker_task(
        self,
        *,
        session_id: str,
        chunk_index: int,
        segment_rel_path: str,
        staging_snapshot_rel_path: str = "",
        duration_sec: float = 0.0,
        time_offset_sec: float = 0.0,
        overlap_sec: float = 0.0,
        domain_pack: str = "tech",
        priority: int = 100,
        source_file_path: str = "",
        source_size_bytes: int = 0,
        source_mtime_ns: int = 0,
        source_sha256: str = "",
        source_claim_id: str = "",
        delete_original_on_complete: bool = False,
        initial_status: str = "pending",
        staging_ttl_seconds: int = 180,
        task_id: Optional[str] = None,
        now_iso: Optional[str] = None,
    ) -> dict[str, Any]:
        if initial_status not in {"staging", "pending"}:
            raise ValueError("initial_status must be 'staging' or 'pending'")
        tid = task_id or f"tsk_{uuid.uuid4().hex[:12]}"
        norm_source = str(Path(source_file_path).resolve()) if source_file_path else ""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now_dt = _parse_utc_iso(now_iso)
            now = now_dt.isoformat().replace("+00:00", "Z")
            staging_expires: Optional[str] = None
            snap_rel = ""
            if initial_status == "staging":
                staging_expires = datetime.fromtimestamp(
                    now_dt.timestamp() + max(30, int(staging_ttl_seconds)),
                    tz=timezone.utc,
                ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
                snap_rel = str(staging_snapshot_rel_path or "").strip()
            # Resolve authoritative claim offset transactionally so duplicate suppression occurring between
            # claim creation and worker enqueue never leaves a stale offset on the task (fixes R23-P1-03!).
            effective_time_offset = float(time_offset_sec)
            if norm_source and source_claim_id:
                wf_off = conn.execute(
                    """
                    SELECT chunk_offset_sec FROM watched_files
                     WHERE file_path = ? AND claim_id = ? AND status = 'claiming'
                    """,
                    (norm_source, source_claim_id),
                ).fetchone()
                if wf_off is not None and wf_off["chunk_offset_sec"] is not None:
                    effective_time_offset = float(wf_off["chunk_offset_sec"])
            conn.execute(
                """
                INSERT INTO worker_tasks (
                    task_id, session_id, chunk_index, segment_rel_path,
                    staging_snapshot_rel_path,
                    duration_sec, time_offset_sec, overlap_sec,
                    domain_pack, priority, status, lease_expires_at,
                    source_file_path, source_size_bytes, source_mtime_ns,
                    source_sha256, source_claim_id, delete_original_on_complete,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    session_id,
                    int(chunk_index),
                    segment_rel_path,
                    snap_rel,
                    float(duration_sec),
                    effective_time_offset,
                    float(overlap_sec),
                    domain_pack,
                    int(priority),
                    initial_status,
                    staging_expires,
                    norm_source,
                    int(source_size_bytes),
                    int(source_mtime_ns),
                    source_sha256,
                    source_claim_id,
                    1 if delete_original_on_complete else 0,
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_worker_task(tid) or {}

    def renew_staged_worker_task(
        self,
        task_id: str,
        *,
        staging_ttl_seconds: int = 180,
        now_iso: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        deadline_monotonic: Optional[float] = None,
        clock: Any = None,
    ) -> bool:
        """Renew an unexpired staging reservation lease under one cumulative deadline (R10-P1-01 & R11-P1-02)."""
        lock_budget = self._remaining_budget(deadline_monotonic, timeout_seconds, clock)
        with self._acquire_lock(lock_budget):
            db_budget = self._remaining_budget(deadline_monotonic, timeout_seconds, clock)
            with self._connect(timeout=db_budget) as conn:
                conn.execute("BEGIN IMMEDIATE")
                self._remaining_budget(deadline_monotonic, None, clock)
                now_dt = _parse_utc_iso(now_iso)
                now = now_dt.isoformat().replace("+00:00", "Z")
                expires = datetime.fromtimestamp(
                    now_dt.timestamp() + max(30, int(staging_ttl_seconds)),
                    tz=timezone.utc,
                ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
                row = conn.execute(
                    """
                    SELECT source_file_path, source_claim_id FROM worker_tasks
                     WHERE task_id = ?
                       AND status = 'staging'
                       AND (lease_expires_at IS NULL OR lease_expires_at = '' OR lease_expires_at > ?)
                    """,
                    (task_id, now),
                ).fetchone()
                if row is None:
                    conn.rollback()
                    return False
                conn.execute(
                    "UPDATE worker_tasks SET lease_expires_at = ?, updated_at = ? WHERE task_id = ? AND status = 'staging'",
                    (expires, now, task_id),
                )
                if row["source_file_path"] and row["source_claim_id"]:
                    conn.execute(
                        "UPDATE watched_files SET claimed_at = ? WHERE file_path = ? AND claim_id = ? AND status = 'claiming'",
                        (now, row["source_file_path"], row["source_claim_id"]),
                    )
                conn.commit()
                return True

    def publish_staged_worker_task(
        self,
        task_id: str,
        *,
        duration_sec: float,
        overlap_sec: float,
    ) -> dict[str, Any]:
        """Atomically promote a pre-reserved ``staging`` task to ``pending`` once its audio file is written."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = utc_now_iso()
            cur = conn.execute(
                """
                UPDATE worker_tasks
                   SET status = 'pending',
                       duration_sec = ?,
                       overlap_sec = ?,
                       lease_expires_at = NULL,
                       staging_snapshot_rel_path = '',
                       updated_at = ?
                 WHERE task_id = ? AND status = 'staging'
                """,
                (float(duration_sec), float(overlap_sec), now, task_id),
            )
            if cur.rowcount != 1:
                conn.rollback()
                raise RuntimeError(f"Unable to publish staged task {task_id}")
            conn.commit()
        return self.get_worker_task(task_id) or {}

    def abort_staged_worker_task(self, task_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM worker_tasks WHERE task_id = ? AND status = 'staging'", (task_id,))
            conn.commit()

    def get_worker_task(self, task_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM worker_tasks WHERE task_id = ?", (task_id,)).fetchone()
        return self._row_to_task(row) if row else None

    def list_worker_tasks(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM worker_tasks ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_task(r) for r in rows]

    @staticmethod
    def _get_session_timeline_cursor_in_txn(
        conn: sqlite3.Connection,
        session_id: str,
        *,
        exclude_file_path: str = "",
        exclude_task_id: str = "",
    ) -> float:
        s_row = conn.execute(
            "SELECT total_duration_sec, media_cursor_sec FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        t_row = conn.execute(
            """
            SELECT MAX(time_offset_sec + duration_sec) AS max_end
              FROM worker_tasks
             WHERE session_id = ?
               AND (? = '' OR task_id != ?)
               AND status IN ('staging', 'pending', 'leased', 'processing', 'completed')
               AND COALESCE(duplicate_suppressed, 0) = 0
            """,
            (session_id, exclude_task_id, exclude_task_id),
        ).fetchone()
        w_row = conn.execute(
            """
            SELECT MAX(chunk_offset_sec + chunk_duration_sec) AS max_end
              FROM watched_files
             WHERE session_id = ?
               AND (? = '' OR file_path != ?)
               AND chunk_offset_sec IS NOT NULL
               AND status IN ('claiming', 'completed')
               AND COALESCE(duplicate_suppressed, 0) = 0
            """,
            (session_id, exclude_file_path, exclude_file_path),
        ).fetchone()
        iv_row = conn.execute(
            "SELECT MAX(end_sec) AS max_end FROM session_media_intervals WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        vals = [
            float(s_row["total_duration_sec"] or 0.0) if s_row else 0.0,
            float(s_row["media_cursor_sec"] or 0.0) if s_row else 0.0,
            float(t_row["max_end"] or 0.0) if (t_row and t_row["max_end"] is not None) else 0.0,
            float(w_row["max_end"] or 0.0) if (w_row and w_row["max_end"] is not None) else 0.0,
            float(iv_row["max_end"] or 0.0) if (iv_row and iv_row["max_end"] is not None) else 0.0,
        ]
        return max(vals)

    def get_session_timeline_cursor(self, session_id: str) -> float:
        """Reconstruct monotonic session timeline cursor from session high-water mark, pending tasks, and claims."""
        with self._lock, self._connect() as conn:
            return self._get_session_timeline_cursor_in_txn(conn, session_id)

    def buffer_protection_snapshot(
        self,
        *,
        stale_claim_seconds: int = 900,
        now_iso: Optional[str] = None,
    ) -> dict[str, Any]:
        """Read queued, immutable, and active recording-lease protection from ONE consistent SQLite WAL snapshot.

        Prevents staging->pending promotion races (R7-P1-01), protects live cross-process local
        ``claiming`` recordings respecting claim expiry (R7-P0-01), and protects unsealed FFmpeg
        recordings via renewable ``recording_leases`` (R8-P0-01).
        """
        queued_rel: list[str] = []
        immutable_rel: list[str] = []
        immutable_abs: list[str] = []
        rec_leases: list[dict[str, str]] = []
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN DEFERRED")
            now_dt = _parse_utc_iso(now_iso)
            now = now_dt.isoformat().replace("+00:00", "Z")
            stale_cutoff = datetime.fromtimestamp(
                now_dt.timestamp() - max(30, int(stale_claim_seconds)),
                tz=timezone.utc,
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")

            task_rows = conn.execute(
                """
                SELECT status, segment_rel_path, staging_snapshot_rel_path,
                       source_file_path, delete_original_on_complete
                  FROM worker_tasks
                 WHERE status IN ('staging', 'pending', 'leased', 'processing')
                    OR (source_file_path != '' AND delete_original_on_complete = 0)
                """
            ).fetchall()
            temp_rows = conn.execute(
                "SELECT DISTINCT rel_path FROM active_temp_paths WHERE expires_at > ?",
                (now,),
            ).fetchall()
            wf_rows = conn.execute(
                """
                SELECT file_path FROM watched_files
                 WHERE retain_original = 1
                    OR (status = 'claiming' AND claimed_at > ?)
                """,
                (stale_cutoff,),
            ).fetchall()
            rp_rows = conn.execute("SELECT file_path FROM retained_paths").fetchall()
            rl_rows = conn.execute(
                """
                SELECT lease_id, output_dir_rel, output_dir_abs, segment_list_rel, segment_list_abs
                  FROM recording_leases
                 WHERE status IN ('active', 'unresolved')
                """
            ).fetchall()
            conn.commit()

        for r in task_rows:
            st = str(r["status"] or "")
            seg_rel = str(r["segment_rel_path"] or "").strip()
            snap_rel = str(r["staging_snapshot_rel_path"] or "").strip()
            src_abs = str(r["source_file_path"] or "").strip()
            if st == "staging":
                if seg_rel:
                    immutable_rel.append(seg_rel)
                if snap_rel:
                    immutable_rel.append(snap_rel)
                if src_abs:
                    immutable_abs.append(src_abs)
            elif st in {"pending", "leased", "processing"}:
                if seg_rel:
                    queued_rel.append(seg_rel)
                if src_abs:
                    immutable_abs.append(src_abs)
            elif src_abs and int(r["delete_original_on_complete"] or 0) == 0:
                immutable_abs.append(src_abs)

        for r in temp_rows:
            rel = str(r["rel_path"] or "").strip()
            if rel:
                immutable_rel.append(rel)
        for r in wf_rows:
            fp = str(r["file_path"] or "").strip()
            if fp:
                immutable_abs.append(fp)
        for r in rp_rows:
            fp = str(r["file_path"] or "").strip()
            if fp:
                immutable_abs.append(fp)
        for r in rl_rows:
            out_rel = str(r["output_dir_rel"] or "").strip()
            out_abs = str(r["output_dir_abs"] or "").strip()
            if out_rel or out_abs:
                rec_leases.append(
                    {
                        "lease_id": str(r["lease_id"] or "").strip(),
                        "output_dir_rel": out_rel,
                        "output_dir_abs": out_abs,
                        "segment_list_rel": str(r["segment_list_rel"] or "").strip(),
                        "segment_list_abs": str(r["segment_list_abs"] or "").strip(),
                    }
                )

        return {
            "queued_rel": queued_rel,
            "immutable_rel": immutable_rel,
            "immutable_abs": immutable_abs,
            "recording_leases": rec_leases,
        }

    def evict_buffer_file_serialized(
        self,
        candidate_path: Path,
        *,
        buffer_dir: Path,
        allow_queued_eviction: bool = False,
        stale_claim_seconds: int = 900,
        now_iso: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Serialize destructive buffer eviction against protection acquisition using SQLite BEGIN IMMEDIATE (fixes R8-P0-02).

        Revalidates watched-file claims/retention, per-operation temp leases, active recording leases,
        and worker tasks inside a single write transaction and performs the coordinated ``unlink()``
        before releasing the lock so no newly committed protection can race with deletion.
        """
        buf_root = Path(buffer_dir).resolve()
        resolved = ensure_within_root(candidate_path, [buf_root])
        if resolved.name.startswith(QUARANTINE_PREFIX):
            return False, "quarantine"
        rel = str(resolved.relative_to(buf_root))
        rel_posix = rel.replace("\\", "/")
        rel_win = rel.replace("/", "\\")

        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now_dt = _parse_utc_iso(now_iso)
            now = now_dt.isoformat().replace("+00:00", "Z")
            stale_cutoff = datetime.fromtimestamp(
                now_dt.timestamp() - max(30, int(stale_claim_seconds)),
                tz=timezone.utc,
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")

            # 1. Revalidate durable retained_paths and watched_files retention / active local claims
            rp_hit = conn.execute(
                "SELECT 1 FROM retained_paths WHERE file_path = ? LIMIT 1",
                (str(resolved),),
            ).fetchone()
            if rp_hit is not None:
                conn.rollback()
                return False, "immutable_retained_path"
            wf_hit = conn.execute(
                """
                SELECT 1 FROM watched_files
                 WHERE file_path = ?
                   AND (retain_original = 1 OR (status = 'claiming' AND claimed_at > ?))
                 LIMIT 1
                """,
                (str(resolved), stale_cutoff),
            ).fetchone()
            if wf_hit is not None:
                conn.rollback()
                return False, "immutable_watch_claim"

            # 2. Revalidate per-operation active_temp_paths leases
            tmp_hit = conn.execute(
                """
                SELECT 1 FROM active_temp_paths
                 WHERE rel_path IN (?, ?) AND expires_at > ?
                 LIMIT 1
                """,
                (rel_posix, rel_win, now),
            ).fetchone()
            if tmp_hit is not None:
                conn.rollback()
                return False, "immutable_temp_lease"

            # 3. Fail closed: revalidate ALL active or unresolved recording_leases across expiry (R14-P0-01!)
            rl_rows = conn.execute(
                """
                SELECT lease_id, output_dir_rel, output_dir_abs, segment_list_rel, segment_list_abs
                  FROM recording_leases
                 WHERE status IN ('active', 'unresolved')
                """
            ).fetchall()
            leases = [
                {
                    "lease_id": str(r["lease_id"] or "").strip(),
                    "output_dir_rel": str(r["output_dir_rel"] or "").strip(),
                    "output_dir_abs": str(r["output_dir_abs"] or "").strip(),
                    "segment_list_rel": str(r["segment_list_rel"] or "").strip(),
                    "segment_list_abs": str(r["segment_list_abs"] or "").strip(),
                }
                for r in rl_rows
            ]
            if leases and self._is_protected_by_recording_leases(resolved, buf_root, leases):
                conn.rollback()
                return False, "immutable_recording_lease"

            # 4. Revalidate worker_tasks immutable references (staging outputs/snapshots & active/retained sources)
            imm_task = conn.execute(
                """
                SELECT 1 FROM worker_tasks
                 WHERE (
                           source_file_path = ?
                           AND (status IN ('staging', 'pending', 'leased', 'processing') OR delete_original_on_complete = 0)
                       )
                    OR (
                           status = 'staging'
                           AND (segment_rel_path IN (?, ?) OR staging_snapshot_rel_path IN (?, ?))
                       )
                 LIMIT 1
                """,
                (str(resolved), rel_posix, rel_win, rel_posix, rel_win),
            ).fetchone()
            if imm_task is not None:
                conn.rollback()
                return False, "immutable_worker_task"

            # 5. Revalidate queued disposable worker_tasks (protected in Pass 1; atomically failed in Pass 2)
            queued_rows = conn.execute(
                """
                SELECT * FROM worker_tasks
                 WHERE status IN ('pending', 'leased', 'processing')
                   AND segment_rel_path IN (?, ?)
                """,
                (rel_posix, rel_win),
            ).fetchall()
            if queued_rows and not allow_queued_eviction:
                conn.rollback()
                return False, "queued_protected"

            affected_sessions: set[str] = set()
            for r in queued_rows:
                conn.execute(
                    """
                    UPDATE worker_tasks
                       SET status = 'failed',
                           assigned_worker_id = NULL,
                           lease_token = '',
                           lease_expires_at = NULL,
                           error_message = 'evicted by emergency buffer cap',
                           updated_at = ?
                     WHERE task_id = ?
                    """,
                    (now, r["task_id"]),
                )
                if r["assigned_worker_id"]:
                    conn.execute(
                        """
                        UPDATE workers
                           SET current_load = MAX(0, current_load - 1),
                               status = CASE WHEN current_load <= 1 THEN 'online' ELSE 'busy' END
                         WHERE worker_id = ?
                        """,
                        (r["assigned_worker_id"],),
                    )
                self._release_claim_for_task_in_txn(conn, r)
                affected_sessions.add(str(r["session_id"]))
            for sid in affected_sessions:
                self._reconcile_session_in_txn(conn, sid, now)

            # 6. Coordinated filesystem removal while STILL holding SQLite BEGIN IMMEDIATE!
            try:
                resolved.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                conn.rollback()
                return False, "unlink_failed"

            conn.commit()
            return True, "evicted"

    def delete_file_if_unprotected_serialized(
        self,
        target_path: Path,
        *,
        allowed_roots: list[Path],
        buffer_dir: Optional[Path] = None,
        expected_generation: Optional[tuple[int, int, str]] = None,
        stale_claim_seconds: int = 900,
        now_iso: Optional[str] = None,
        authorized_recording_lease_id: Optional[str] = None,
    ) -> tuple[int, str]:
        """Serialize post-transcription source deletion against active leases, claims, tasks, and recording leases (R9-P0-01 & R9-P1-02)."""
        resolved = ensure_within_root(target_path, allowed_roots)
        if not resolved.is_file():
            return 0, "missing"
        if resolved.name.startswith(QUARANTINE_PREFIX):
            return 0, "quarantine"

        buf_root = Path(buffer_dir).resolve() if buffer_dir is not None else self._buffer_dir
        rel_posix = ""
        rel_win = ""
        if buf_root is not None:
            try:
                rel = str(resolved.relative_to(buf_root))
                rel_posix = rel.replace("\\", "/")
                rel_win = rel.replace("/", "\\")
            except ValueError:
                pass

        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now_dt = _parse_utc_iso(now_iso)
            now = now_dt.isoformat().replace("+00:00", "Z")
            stale_cutoff = datetime.fromtimestamp(
                now_dt.timestamp() - max(30, int(stale_claim_seconds)),
                tz=timezone.utc,
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")

            # 1. Respect durable retained_paths and watched_files retention or active claims
            rp_hit = conn.execute(
                "SELECT 1 FROM retained_paths WHERE file_path = ? LIMIT 1",
                (str(resolved),),
            ).fetchone()
            if rp_hit is not None:
                conn.rollback()
                return 0, "immutable_retained_path"
            wf_hit = conn.execute(
                """
                SELECT 1 FROM watched_files
                 WHERE file_path = ?
                   AND (retain_original = 1 OR (status = 'claiming' AND claimed_at > ?))
                 LIMIT 1
                """,
                (str(resolved), stale_cutoff),
            ).fetchone()
            if wf_hit is not None:
                conn.rollback()
                return 0, "immutable_watch_claim"

            # 2. Respect any other active per-operation lease in active_temp_paths
            if rel_posix:
                tmp_hit = conn.execute(
                    "SELECT 1 FROM active_temp_paths WHERE rel_path IN (?, ?) AND expires_at > ? LIMIT 1",
                    (rel_posix, rel_win, now),
                ).fetchone()
                if tmp_hit is not None:
                    conn.rollback()
                    return 0, "immutable_temp_lease"

            # 3. Fail closed: respect ALL active or unresolved recording leases across expiry (R14-P0-01!)
            rl_rows = conn.execute(
                """
                SELECT lease_id, output_dir_rel, output_dir_abs, segment_list_rel, segment_list_abs
                  FROM recording_leases
                 WHERE status IN ('active', 'unresolved')
                """
            ).fetchall()
            leases = [
                {
                    "lease_id": str(r["lease_id"] or "").strip(),
                    "output_dir_rel": str(r["output_dir_rel"] or "").strip(),
                    "output_dir_abs": str(r["output_dir_abs"] or "").strip(),
                    "segment_list_rel": str(r["segment_list_rel"] or "").strip(),
                    "segment_list_abs": str(r["segment_list_abs"] or "").strip(),
                }
                for r in rl_rows
            ]
            if leases and self._is_protected_by_recording_leases(
                resolved,
                buf_root,
                leases,
                ignore_lease_id=authorized_recording_lease_id,
            ):
                conn.rollback()
                return 0, "immutable_recording_lease"

            # 4. Respect active or retained worker_tasks
            if rel_posix:
                wt_hit = conn.execute(
                    """
                    SELECT 1 FROM worker_tasks
                     WHERE (
                               source_file_path = ?
                               AND (status IN ('staging', 'pending', 'leased', 'processing') OR delete_original_on_complete = 0)
                           )
                        OR (
                               status IN ('staging', 'pending', 'leased', 'processing')
                               AND (segment_rel_path IN (?, ?) OR staging_snapshot_rel_path IN (?, ?))
                           )
                     LIMIT 1
                    """,
                    (str(resolved), rel_posix, rel_win, rel_posix, rel_win),
                ).fetchone()
            else:
                wt_hit = conn.execute(
                    """
                    SELECT 1 FROM worker_tasks
                     WHERE source_file_path = ?
                       AND (status IN ('staging', 'pending', 'leased', 'processing') OR delete_original_on_complete = 0)
                     LIMIT 1
                    """,
                    (str(resolved),),
                ).fetchone()
            if wt_hit is not None:
                conn.rollback()
                return 0, "immutable_worker_task"

            # 5. Coordinated deletion under BEGIN IMMEDIATE
            freed = 0
            if expected_generation is not None:
                freed = safe_delete_matching_file(
                    resolved,
                    allowed_roots=allowed_roots,
                    expected_size=expected_generation[0],
                    expected_mtime_ns=expected_generation[1],
                    expected_sha256=expected_generation[2],
                )
            else:
                try:
                    st_size = resolved.stat().st_size
                    resolved.unlink()
                    freed = st_size
                except FileNotFoundError:
                    freed = 0
                except OSError:
                    conn.rollback()
                    return 0, "unlink_failed"

            conn.commit()
            return freed, ("deleted" if freed > 0 else "unchanged")

    def active_worker_task_paths(self) -> list[str]:
        """Return queued disposable segment paths (pending/leased/processing) eligible only in emergency cap eviction."""
        return self.buffer_protection_snapshot()["queued_rel"]

    def immutable_protected_paths(self) -> tuple[list[str], list[str]]:
        """Return ``(relative_buffer_paths, absolute_paths)`` that MUST NEVER be evicted in Pass 1 or Pass 2."""
        snap = self.buffer_protection_snapshot()
        return snap["immutable_rel"], snap["immutable_abs"]

    def _release_claim_for_task_in_txn(self, conn: sqlite3.Connection, row: sqlite3.Row) -> None:
        src = str(row["source_file_path"] or "")
        cid = str(row["source_claim_id"] or "")
        if not src:
            return
        if cid:
            conn.execute(
                "UPDATE watched_files SET status = 'failed', claim_id = '' WHERE file_path = ? AND claim_id = ? AND status = 'claiming'",
                (src, cid),
            )
        else:
            conn.execute(
                "UPDATE watched_files SET status = 'failed', claim_id = '' WHERE file_path = ? AND status = 'claiming'",
                (src,),
            )

    def fail_tasks_for_evicted_segment(self, segment_rel_path: str) -> int:
        normalized = str(segment_rel_path).replace("\\", "/")
        alt = str(segment_rel_path).replace("/", "\\")
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = utc_now_iso()
            rows = conn.execute(
                """
                SELECT * FROM worker_tasks
                 WHERE status IN ('pending', 'leased', 'processing')
                   AND (segment_rel_path = ? OR segment_rel_path = ?)
                """,
                (normalized, alt),
            ).fetchall()
            affected_sessions: set[str] = set()
            for r in rows:
                conn.execute(
                    """
                    UPDATE worker_tasks
                       SET status = 'failed',
                           assigned_worker_id = NULL,
                           lease_token = '',
                           lease_expires_at = NULL,
                           error_message = 'evicted by emergency buffer cap',
                           updated_at = ?
                     WHERE task_id = ?
                    """,
                    (now, r["task_id"]),
                )
                if r["assigned_worker_id"]:
                    conn.execute(
                        """
                        UPDATE workers
                           SET current_load = MAX(0, current_load - 1),
                               status = CASE WHEN current_load <= 1 THEN 'online' ELSE 'busy' END
                         WHERE worker_id = ?
                        """,
                        (r["assigned_worker_id"],),
                    )
                self._release_claim_for_task_in_txn(conn, r)
                affected_sessions.add(str(r["session_id"]))
            for sid in affected_sessions:
                self._reconcile_session_in_txn(conn, sid, now)
            conn.commit()
            return len(rows)

    def task_status_counts(self) -> dict[str, int]:
        counts = {"pending": 0, "active": 0, "completed": 0, "failed": 0}
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS cnt FROM worker_tasks GROUP BY status").fetchall()
        for r in rows:
            st = str(r["status"])
            cnt = int(r["cnt"])
            if st == "pending":
                counts["pending"] += cnt
            elif st in {"leased", "processing"}:
                counts["active"] += cnt
            elif st == "completed":
                counts["completed"] += cnt
            elif st == "failed":
                counts["failed"] += cnt
        return counts

    def lease_next_task(self, worker_id: str, *, lease_seconds: int = 300) -> Optional[dict[str, Any]]:
        lease_token = f"lt_{secrets.token_hex(12)}"
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now_dt = datetime.now(timezone.utc).replace(microsecond=0)
            now = now_dt.isoformat().replace("+00:00", "Z")
            expires = datetime.fromtimestamp(now_dt.timestamp() + lease_seconds, tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

            row = conn.execute(
                """
                SELECT * FROM worker_tasks
                 WHERE status = 'pending'
                 ORDER BY priority DESC, created_at ASC
                 LIMIT 1
                """
            ).fetchone()
            if row is None:
                conn.commit()
                return None

            conn.execute(
                """
                UPDATE worker_tasks
                   SET status = 'leased',
                       assigned_worker_id = ?,
                       lease_token = ?,
                       lease_expires_at = ?,
                       offset_shift_sec = 0.0,
                       attempts = attempts + 1,
                       updated_at = ?
                 WHERE task_id = ?
                """,
                (worker_id, lease_token, expires, now, row["task_id"]),
            )
            conn.execute(
                """
                UPDATE workers
                   SET current_load = current_load + 1,
                       status = 'busy',
                       last_heartbeat_at = ?
                 WHERE worker_id = ?
                """,
                (now, worker_id),
            )
            conn.commit()
            leased = conn.execute("SELECT * FROM worker_tasks WHERE task_id = ?", (row["task_id"],)).fetchone()
        return self._row_to_task(leased) if leased else None

    @staticmethod
    def _validate_active_lease(
        row: sqlite3.Row,
        *,
        worker_id: str,
        lease_token: Optional[str],
        now_iso: str,
    ) -> None:
        if row["status"] not in {"leased", "processing"}:
            raise PermissionError(f"Task {row['task_id']} is not actively leased (status={row['status']})")
        if not row["assigned_worker_id"] or row["assigned_worker_id"] != worker_id:
            raise PermissionError("Task is leased to a different worker")
        if not row["lease_expires_at"] or str(row["lease_expires_at"]) <= now_iso:
            raise PermissionError("Task lease has expired")
        expected_lt = str(row["lease_token"] or "")
        if expected_lt and (not lease_token or lease_token != expected_lt):
            raise PermissionError("Missing, stale, or mismatched lease_token")

    def verify_task_download_lease(
        self,
        task_id: str,
        *,
        worker_id: Optional[str],
        lease_token: Optional[str],
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = utc_now_iso()
            row = conn.execute("SELECT * FROM worker_tasks WHERE task_id = ?", (task_id,)).fetchone()
            if row is None:
                conn.rollback()
                raise KeyError(f"Task not found: {task_id}")
            effective_wid = worker_id or str(row["assigned_worker_id"] or "")
            try:
                self._validate_active_lease(row, worker_id=effective_wid, lease_token=lease_token, now_iso=now)
            except Exception:
                conn.rollback()
                raise
            conn.commit()
            return self._row_to_task(row)

    def renew_worker_leases(
        self,
        worker_id: str,
        active_tasks: list[Any],
        *,
        lease_seconds: int = 300,
    ) -> int:
        if not active_tasks:
            return 0
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now_dt = datetime.now(timezone.utc).replace(microsecond=0)
            now = now_dt.isoformat().replace("+00:00", "Z")
            expires = datetime.fromtimestamp(now_dt.timestamp() + lease_seconds, tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            updated = 0
            for item in active_tasks:
                if isinstance(item, dict):
                    tid = str(item.get("task_id") or "").strip()
                    lt = str(item.get("lease_token") or "").strip() or None
                else:
                    tid = str(item or "").strip()
                    lt = None
                if not tid:
                    continue
                row = conn.execute("SELECT * FROM worker_tasks WHERE task_id = ?", (tid,)).fetchone()
                if row is None:
                    continue
                try:
                    self._validate_active_lease(row, worker_id=worker_id, lease_token=lt, now_iso=now)
                except PermissionError:
                    continue
                cur = conn.execute(
                    "UPDATE worker_tasks SET lease_expires_at = ?, updated_at = ? WHERE task_id = ?",
                    (expires, now, tid),
                )
                updated += cur.rowcount
            conn.commit()
        return updated

    def release_expired_leases(self, *, now_iso: Optional[str] = None, staging_ttl_seconds: int = 180) -> list[str]:
        requeued: list[str] = []
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now_dt = _parse_utc_iso(now_iso)
            cutoff = now_dt.isoformat().replace("+00:00", "Z")
            staging_cutoff = datetime.fromtimestamp(
                now_dt.timestamp() - max(30, int(staging_ttl_seconds)),
                tz=timezone.utc,
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            # Consolidated transactional recovery of abandoned staging reservations & temp files (fixes R6-P1-01)
            self._reap_abandoned_staging_in_txn(conn, cutoff, staging_cutoff)

            rows = conn.execute(
                """
                SELECT * FROM worker_tasks
                 WHERE status IN ('leased', 'processing')
                   AND lease_expires_at IS NOT NULL
                   AND lease_expires_at <= ?
                """,
                (cutoff,),
            ).fetchall()
            affected_sessions: set[str] = set()
            for row in rows:
                next_status = "failed" if int(row["attempts"]) >= int(row["max_attempts"]) else "pending"
                err = "lease expired (max attempts reached)" if next_status == "failed" else "lease expired, requeued"
                conn.execute(
                    """
                    UPDATE worker_tasks
                       SET status = ?,
                           assigned_worker_id = NULL,
                           lease_token = '',
                           lease_expires_at = NULL,
                           offset_shift_sec = 0.0,
                           error_message = ?,
                           updated_at = ?
                     WHERE task_id = ?
                    """,
                    (next_status, err, cutoff, row["task_id"]),
                )
                if row["assigned_worker_id"]:
                    conn.execute(
                        """
                        UPDATE workers
                           SET current_load = MAX(0, current_load - 1),
                               status = CASE WHEN current_load <= 1 THEN 'online' ELSE 'busy' END
                         WHERE worker_id = ?
                        """,
                        (row["assigned_worker_id"],),
                    )
                if next_status == "failed":
                    self._release_claim_for_task_in_txn(conn, row)
                    affected_sessions.add(str(row["session_id"]))
                requeued.append(str(row["task_id"]))
            for sid in affected_sessions:
                self._reconcile_session_in_txn(conn, sid, cutoff)
            conn.commit()
        try:
            self.cleanup_abandoned_staging_files()
        except Exception:
            pass
        return requeued

    @staticmethod
    def _reconcile_suppressed_duplicate_gap_in_txn(
        conn: sqlite3.Connection,
        session_id: str,
        dup_offset: float,
        dup_dur: float,
        *,
        exclude_task_id: str = "",
        exclude_file_path: str = "",
        now: str,
    ) -> float:
        """Transactionally collapse an unoccupied duplicate slot from pending, in-flight, and completed successors (fixes R22-P1-01).

        If another non-duplicate record in the same session already occupies ``[dup_offset, dup_offset + dup_dur)``,
        only the unoccupied tail (if any) is collapsed so valid timestamps never collide.
        """
        if dup_dur <= 1e-6:
            return 0.0
        gap_start = max(0.0, float(dup_offset))
        gap_end = gap_start + float(dup_dur)
        eps = 1e-6

        sess_row = conn.execute(
            "SELECT total_duration_sec, media_cursor_sec FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if sess_row is None:
            return 0.0
        old_cursor = float(sess_row["media_cursor_sec"] or 0.0)

        succ_completed_wt = conn.execute(
            """
            SELECT 1 FROM worker_tasks
             WHERE session_id = ?
               AND task_id != ?
               AND status = 'completed'
               AND COALESCE(duplicate_suppressed, 0) = 0
               AND time_offset_sec >= ?
             LIMIT 1
            """,
            (session_id, exclude_task_id, gap_end - eps),
        ).fetchone()
        succ_completed_wf = conn.execute(
            """
            SELECT 1 FROM watched_files
             WHERE session_id = ?
               AND file_path != ?
               AND status = 'completed'
               AND COALESCE(duplicate_suppressed, 0) = 0
               AND chunk_offset_sec IS NOT NULL
               AND chunk_offset_sec >= ?
             LIMIT 1
            """,
            (session_id, exclude_file_path, gap_end - eps),
        ).fetchone()
        succ_seg = conn.execute(
            "SELECT 1 FROM segments WHERE session_id = ? AND start_sec >= ? LIMIT 1",
            (session_id, gap_end - eps),
        ).fetchone()
        succ_iv = conn.execute(
            "SELECT 1 FROM session_media_intervals WHERE session_id = ? AND start_sec >= ? LIMIT 1",
            (session_id, gap_end - eps),
        ).fetchone()
        has_completed_successor = bool(succ_completed_wt or succ_completed_wf or succ_seg or succ_iv)

        pre_seg_row = conn.execute(
            "SELECT MAX(end_sec) AS v FROM segments WHERE session_id = ? AND start_sec < ?",
            (session_id, gap_end - eps),
        ).fetchone()
        pre_iv_row = conn.execute(
            "SELECT MAX(end_sec) AS v FROM session_media_intervals WHERE session_id = ? AND start_sec < ?",
            (session_id, gap_end - eps),
        ).fetchone()
        pre_wt_row = conn.execute(
            """
            SELECT MAX(time_offset_sec + duration_sec) AS v
              FROM worker_tasks
             WHERE session_id = ?
               AND task_id != ?
               AND status IN ('staging', 'pending', 'leased', 'processing', 'completed')
               AND COALESCE(duplicate_suppressed, 0) = 0
               AND time_offset_sec < ?
            """,
            (session_id, exclude_task_id, gap_end - eps),
        ).fetchone()
        pre_wf_row = conn.execute(
            """
            SELECT MAX(chunk_offset_sec + chunk_duration_sec) AS v
              FROM watched_files
             WHERE session_id = ?
               AND file_path != ?
               AND status IN ('claiming', 'completed')
               AND COALESCE(duplicate_suppressed, 0) = 0
               AND chunk_offset_sec IS NOT NULL
               AND chunk_offset_sec < ?
            """,
            (session_id, exclude_file_path, gap_end - eps),
        ).fetchone()

        occ_candidates = [
            float(pre_seg_row["v"] or 0.0) if (pre_seg_row and pre_seg_row["v"] is not None) else 0.0,
            float(pre_iv_row["v"] or 0.0) if (pre_iv_row and pre_iv_row["v"] is not None) else 0.0,
            float(pre_wt_row["v"] or 0.0) if (pre_wt_row and pre_wt_row["v"] is not None) else 0.0,
            float(pre_wf_row["v"] or 0.0) if (pre_wf_row and pre_wf_row["v"] is not None) else 0.0,
        ]
        if not has_completed_successor:
            occ_candidates.append(old_cursor)

        occupied_end = max(occ_candidates)
        effective_floor = max(gap_start, min(gap_end, occupied_end))
        actual_shift = max(0.0, gap_end - effective_floor)
        if actual_shift <= 1e-6:
            return 0.0

        # 1. Shift successor worker_tasks (staging/pending get shifted time_offset_sec; leased/processing ALSO accumulate
        #    negative offset_shift_sec so direct absolute callers shift once; completed tasks shift too).
        conn.execute(
            """
            UPDATE worker_tasks
               SET time_offset_sec = MAX(0.0, time_offset_sec - ?),
                   offset_shift_sec = CASE
                       WHEN status IN ('leased', 'processing') THEN offset_shift_sec - ?
                       ELSE offset_shift_sec
                   END,
                   updated_at = ?
             WHERE session_id = ?
               AND task_id != ?
               AND status IN ('staging', 'pending', 'leased', 'processing', 'completed')
               AND COALESCE(duplicate_suppressed, 0) = 0
               AND time_offset_sec >= ?
            """,
            (actual_shift, actual_shift, now, session_id, exclude_task_id, gap_end - eps),
        )

        # 2. Shift successor watched_files offsets (including retryable 'failed' successors, while occupancy above excludes 'failed', R24-P1-02!)
        conn.execute(
            """
            UPDATE watched_files
               SET chunk_offset_sec = MAX(0.0, chunk_offset_sec - ?)
             WHERE session_id = ?
               AND file_path != ?
               AND chunk_offset_sec IS NOT NULL
               AND status IN ('claiming', 'completed', 'failed')
               AND COALESCE(duplicate_suppressed, 0) = 0
               AND chunk_offset_sec >= ?
            """,
            (actual_shift, session_id, exclude_file_path, gap_end - eps),
        )

        # 3. Shift already-committed successor segments & Direct media intervals, then recompute session high-water marks
        if has_completed_successor:
            conn.execute(
                """
                UPDATE segments
                   SET start_sec = MAX(0.0, start_sec - ?),
                       end_sec = MAX(0.0, end_sec - ?)
                 WHERE session_id = ?
                   AND start_sec >= ?
                """,
                (actual_shift, actual_shift, session_id, gap_end - eps),
            )
            conn.execute(
                """
                UPDATE session_media_intervals
                   SET start_sec = MAX(0.0, start_sec - ?),
                       end_sec = MAX(0.0, end_sec - ?)
                 WHERE session_id = ?
                   AND start_sec >= ?
                """,
                (actual_shift, actual_shift, session_id, gap_end - eps),
            )
            seg_max_r = conn.execute(
                "SELECT MAX(end_sec) AS v FROM segments WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            iv_max_r = conn.execute(
                "SELECT MAX(end_sec) AS v FROM session_media_intervals WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            wt_max_r = conn.execute(
                """
                SELECT MAX(time_offset_sec + duration_sec) AS v
                  FROM worker_tasks
                 WHERE session_id = ?
                   AND status = 'completed'
                   AND COALESCE(duplicate_suppressed, 0) = 0
                """,
                (session_id,),
            ).fetchone()
            wf_max_r = conn.execute(
                """
                SELECT MAX(chunk_offset_sec + chunk_duration_sec) AS v
                  FROM watched_files
                 WHERE session_id = ?
                   AND status = 'completed'
                   AND COALESCE(duplicate_suppressed, 0) = 0
                   AND chunk_offset_sec IS NOT NULL
                """,
                (session_id,),
            ).fetchone()
            new_seg_max = float(seg_max_r["v"] or 0.0) if (seg_max_r and seg_max_r["v"] is not None) else 0.0
            new_iv_max = float(iv_max_r["v"] or 0.0) if (iv_max_r and iv_max_r["v"] is not None) else 0.0
            new_wt_max = float(wt_max_r["v"] or 0.0) if (wt_max_r and wt_max_r["v"] is not None) else 0.0
            new_wf_max = float(wf_max_r["v"] or 0.0) if (wf_max_r and wf_max_r["v"] is not None) else 0.0
            shifted_prev = max(effective_floor, old_cursor - actual_shift)
            new_cursor = max(new_seg_max, new_iv_max, new_wt_max, new_wf_max, shifted_prev)
            conn.execute(
                """
                UPDATE sessions
                   SET total_duration_sec = ?,
                       media_cursor_sec = ?,
                       updated_at = ?
                 WHERE session_id = ?
                """,
                (new_seg_max, new_cursor, now, session_id),
            )
        return actual_shift

    def complete_worker_task_atomic(
        self,
        task_id: str,
        *,
        worker_id: str,
        segments: list[dict[str, Any]],
        lease_token: Optional[str] = None,
        segments_are_relative: bool = False,
    ) -> tuple[dict[str, Any], int, bool]:
        """Atomically & idempotently commit segments, complete matching watch claim, and mark task completed."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = utc_now_iso()
            row = conn.execute("SELECT * FROM worker_tasks WHERE task_id = ?", (task_id,)).fetchone()
            if row is None:
                conn.rollback()
                raise KeyError(f"Task not found: {task_id}")
            if row["status"] == "completed":
                if row["assigned_worker_id"] != worker_id:
                    conn.rollback()
                    raise PermissionError("Task was completed by a different worker")
                expected_lt = str(row["lease_token"] or "")
                if expected_lt and (not lease_token or lease_token != expected_lt):
                    conn.rollback()
                    raise PermissionError("Stale or missing lease_token for completed task")
                conn.commit()
                return self._row_to_task(row), 0, True

            self._validate_active_lease(row, worker_id=worker_id, lease_token=lease_token, now_iso=now)

            sess = conn.execute(
                "SELECT channel_name, total_duration_sec, media_cursor_sec FROM sessions WHERE session_id = ?",
                (row["session_id"],),
            ).fetchone()
            if sess is None:
                conn.rollback()
                raise KeyError(f"Session not found: {row['session_id']}")

            duplicate_gen = False
            if row["source_file_path"] and (int(row["source_size_bytes"] or 0) > 0 or str(row["source_sha256"] or "")):
                inserted_gen = self._try_record_completed_generation_once_in_txn(
                    conn,
                    str(row["source_file_path"]),
                    int(row["source_size_bytes"]),
                    int(row["source_mtime_ns"]),
                    str(row["source_sha256"] or ""),
                    str(row["session_id"]),
                    now,
                )
                duplicate_gen = not inserted_gen

            max_end = float(sess["total_duration_sec"] or 0.0)
            prev_cursor = float(sess["media_cursor_sec"] or 0.0)
            base_offset = float(row["time_offset_sec"] or 0.0)
            eff_task_dur = float(row["duration_sec"] or 0.0)
            offset_shift = float(row["offset_shift_sec"] or 0.0)
            if not duplicate_gen:
                # Commit-time collision guard for worker tasks: ALWAYS take max(declared duration, actual segment span)
                # so positive but underestimated worker durations cannot overlap committed successors (fixes R26-P1-02 & R27-P1-01!).
                if segments:
                    if segments_are_relative:
                        seg_span = max(
                            (max(float(it.get("start_sec") or 0.0), float(it.get("end_sec") or it.get("start_sec") or 0.0)) for it in segments if str(it.get("text") or "").strip()),
                            default=0.0,
                        )
                    else:
                        seg_span = max(
                            (max(0.0, float(it.get("end_sec") or it.get("start_sec") or 0.0) + offset_shift - base_offset) for it in segments if str(it.get("text") or "").strip()),
                            default=0.0,
                        )
                    eff_task_dur = max(eff_task_dur, seg_span)
                if eff_task_dur > 1e-6 and self._has_timeline_overlap_in_txn(
                    conn,
                    str(row["session_id"]),
                    base_offset,
                    eff_task_dur,
                    exclude_file_path=str(row["source_file_path"] or ""),
                    exclude_task_id=task_id,
                ):
                    new_base = self._get_session_timeline_cursor_in_txn(
                        conn,
                        str(row["session_id"]),
                        exclude_file_path=str(row["source_file_path"] or ""),
                        exclude_task_id=task_id,
                    )
                    offset_shift += new_base - base_offset
                    base_offset = new_base
            task_chunk_end = base_offset + eff_task_dur
            batch_max_end = 0.0
            total_corr = 0
            ingested = 0
            if not duplicate_gen:
                for item in segments:
                    cleaned = str(item.get("text") or "").strip()
                    if not cleaned:
                        continue
                    raw = str(item.get("raw_text") or cleaned).strip()
                    if segments_are_relative:
                        # Convert segment-relative timestamps against authoritative in-txn task offset ONCE (fixes R23-P1-01!)
                        start_sec = max(0.0, base_offset + float(item.get("start_sec") or 0.0))
                        end_sec = max(start_sec, base_offset + float(item.get("end_sec") or item.get("start_sec") or 0.0))
                    else:
                        start_sec = max(0.0, float(item.get("start_sec") or 0.0) + offset_shift)
                        end_sec = max(start_sec, float(item.get("end_sec") or start_sec) + offset_shift)
                    corr_list = list(item.get("corrections") or [])
                    confidence = float(item.get("confidence") or 0.95)
                    cur = conn.execute(
                        """
                        INSERT INTO segments (
                            session_id, chunk_index, start_sec, end_sec,
                            raw_text, text, corrections_json, speaker, confidence, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row["session_id"],
                            int(row["chunk_index"]),
                            start_sec,
                            end_sec,
                            raw,
                            cleaned,
                            json.dumps(corr_list, ensure_ascii=False),
                            str(item.get("speaker") or ""),
                            confidence,
                            now,
                        ),
                    )
                    seg_id = int(cur.lastrowid)
                    if self._fts_enabled:
                        conn.execute(
                            "INSERT INTO segments_fts (segment_id, session_id, channel_name, text) VALUES (?, ?, ?, ?)",
                            (seg_id, row["session_id"], sess["channel_name"], cleaned),
                        )
                    max_end = max(max_end, end_sec)
                    batch_max_end = max(batch_max_end, end_sec)
                    total_corr += len(corr_list)
                    ingested += 1

                w_iv_end = max(task_chunk_end, batch_max_end)
                if w_iv_end > 0.0:
                    conn.execute(
                        """
                        INSERT INTO session_media_intervals (
                            session_id, start_sec, end_sec, source_kind, source_ref, created_at
                        ) VALUES (?, ?, ?, 'worker', ?, ?)
                        """,
                        (row["session_id"], base_offset, w_iv_end, str(row["source_file_path"] or task_id), now),
                    )

                next_cursor = max(prev_cursor, max_end, task_chunk_end)
                if ingested > 0 or next_cursor > prev_cursor:
                    conn.execute(
                        """
                        UPDATE sessions
                           SET total_segments = total_segments + ?,
                               total_duration_sec = ?,
                               media_cursor_sec = ?,
                               correction_count = correction_count + ?,
                               updated_at = ?
                         WHERE session_id = ?
                        """,
                        (ingested, max_end, next_cursor, total_corr, now, row["session_id"]),
                    )

            conn.execute(
                """
                UPDATE worker_tasks
                   SET status = 'completed',
                       time_offset_sec = ?,
                       duration_sec = CASE WHEN ? > duration_sec THEN ? ELSE duration_sec END,
                       duplicate_suppressed = ?,
                       offset_shift_sec = 0.0,
                       progress = 100,
                       error_message = '',
                       lease_expires_at = NULL,
                       updated_at = ?
                 WHERE task_id = ?
                """,
                (base_offset, eff_task_dur, eff_task_dur, 1 if duplicate_gen else 0, now, task_id),
            )
            conn.execute(
                """
                UPDATE workers
                   SET completed_tasks = completed_tasks + 1,
                       current_load = MAX(0, current_load - 1),
                       status = CASE WHEN current_load <= 1 THEN 'online' ELSE 'busy' END,
                       last_heartbeat_at = ?
                 WHERE worker_id = ?
                """,
                (now, worker_id),
            )
            if row["source_file_path"] and row["source_claim_id"]:
                conn.execute(
                    """
                    UPDATE watched_files
                       SET status = 'completed',
                           chunk_offset_sec = ?,
                           chunk_duration_sec = CASE WHEN ? > chunk_duration_sec THEN ? ELSE chunk_duration_sec END,
                           duplicate_suppressed = ?,
                           processed_at = ?
                     WHERE file_path = ?
                       AND size_bytes = ?
                       AND mtime_ns = ?
                       AND claim_id = ?
                    """,
                    (
                        base_offset,
                        eff_task_dur,
                        eff_task_dur,
                        1 if duplicate_gen else 0,
                        now,
                        row["source_file_path"],
                        int(row["source_size_bytes"]),
                        int(row["source_mtime_ns"]),
                        row["source_claim_id"],
                    ),
                )
            if duplicate_gen and float(row["duration_sec"] or 0.0) > 0:
                self._reconcile_suppressed_duplicate_gap_in_txn(
                    conn,
                    str(row["session_id"]),
                    float(row["time_offset_sec"] or 0.0),
                    float(row["duration_sec"] or 0.0),
                    exclude_task_id=task_id,
                    exclude_file_path=str(row["source_file_path"] or ""),
                    now=now,
                )
            self._reconcile_session_in_txn(conn, str(row["session_id"]), now)
            conn.commit()
            updated = conn.execute("SELECT * FROM worker_tasks WHERE task_id = ?", (task_id,)).fetchone()
        return self._row_to_task(updated), ingested, duplicate_gen

    def update_worker_task(
        self,
        task_id: str,
        *,
        worker_id: str,
        status: str,
        progress: Optional[int] = None,
        error_message: str = "",
        lease_token: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Update an actively leased worker task; terminal states (completed/failed) are strictly immutable."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = utc_now_iso()
            row = conn.execute("SELECT * FROM worker_tasks WHERE task_id = ?", (task_id,)).fetchone()
            if row is None:
                conn.rollback()
                return None

            if row["status"] == "completed":
                if row["assigned_worker_id"] != worker_id:
                    conn.rollback()
                    raise PermissionError("Completed task belongs to a different worker")
                expected_lt = str(row["lease_token"] or "")
                if expected_lt and (not lease_token or lease_token != expected_lt):
                    conn.rollback()
                    raise PermissionError("Stale or missing lease_token for completed task")
                conn.commit()
                return self._row_to_task(row)
            if row["status"] == "failed":
                conn.rollback()
                raise PermissionError(f"Task {task_id} is already in terminal state 'failed'")

            self._validate_active_lease(row, worker_id=worker_id, lease_token=lease_token, now_iso=now)

            if status not in {"processing", "failed"}:
                conn.rollback()
                raise ValueError(f"Unsupported direct transition to '{status}'")

            next_progress = int(progress) if progress is not None else int(row["progress"])
            conn.execute(
                """
                UPDATE worker_tasks
                   SET status = ?,
                       progress = ?,
                       error_message = ?,
                       lease_expires_at = CASE WHEN ? = 'failed' THEN NULL ELSE lease_expires_at END,
                       updated_at = ?
                 WHERE task_id = ?
                """,
                (status, max(0, min(100, next_progress)), redact_secrets(error_message), status, now, task_id),
            )
            if status == "failed":
                conn.execute(
                    """
                    UPDATE workers
                       SET failed_tasks = failed_tasks + 1,
                           current_load = MAX(0, current_load - 1),
                           status = CASE WHEN current_load <= 1 THEN 'online' ELSE 'busy' END,
                           last_heartbeat_at = ?
                     WHERE worker_id = ?
                    """,
                    (now, worker_id),
                )
                self._release_claim_for_task_in_txn(conn, row)
                self._reconcile_session_in_txn(conn, str(row["session_id"]), now)
            conn.commit()
            updated = conn.execute("SELECT * FROM worker_tasks WHERE task_id = ?", (task_id,)).fetchone()
        return self._row_to_task(updated) if updated else None

    def record_cleanup_event(self, report: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO cleanup_events (reason, deleted_count, freed_bytes, remaining_bytes, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(report.get("reason") or "policy"),
                    int(report.get("deleted_count") or 0),
                    int(report.get("freed_bytes") or 0),
                    int(report.get("remaining_bytes") or 0),
                    json.dumps(report, ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()

    def cleanup_totals(self) -> tuple[int, int]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(deleted_count), 0) AS c, COALESCE(SUM(freed_bytes), 0) AS b FROM cleanup_events"
            ).fetchone()
        return int(row["c"]), int(row["b"])

    def list_cleanup_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM cleanup_events ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "reason": r["reason"],
                "deleted_count": r["deleted_count"],
                "freed_bytes": r["freed_bytes"],
                "freed_mb": round(r["freed_bytes"] / (1024 * 1024), 2),
                "remaining_mb": round(r["remaining_bytes"] / (1024 * 1024), 2),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Row mappers
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "session_id": row["session_id"],
            "title": row["title"],
            "channel_name": row["channel_name"],
            "source_type": row["source_type"],
            "source_ref": row["source_ref"],
            "domain_pack": row["domain_pack"],
            "status": row["status"],
            "asr_backend": row["asr_backend"],
            "asr_model": row["asr_model"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "completed_at": row["completed_at"],
            "total_segments": int(row["total_segments"] or 0),
            "total_duration_sec": round(float(row["total_duration_sec"] or 0.0), 2),
            "media_cursor_sec": round(float(row["media_cursor_sec"] or 0.0), 2),
            "duration_label": format_timestamp(float(row["total_duration_sec"] or 0.0)),
            "correction_count": int(row["correction_count"] or 0),
            "cleaned_bytes": int(row["cleaned_bytes"] or 0),
            "has_insight": bool(row["has_insight"]) if "has_insight" in row.keys() else False,
            "metadata": json.loads(row["metadata_json"] or "{}"),
        }

    @staticmethod
    def _row_to_segment(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "chunk_index": int(row["chunk_index"] or 0),
            "start_sec": round(float(row["start_sec"] or 0.0), 2),
            "end_sec": round(float(row["end_sec"] or 0.0), 2),
            "timestamp_label": format_timestamp(float(row["start_sec"] or 0.0)),
            "raw_text": row["raw_text"],
            "text": row["text"],
            "corrections": json.loads(row["corrections_json"] or "[]"),
            "speaker": row["speaker"] or "",
            "confidence": round(float(row["confidence"] or 0.95), 3),
            "created_at": row["created_at"],
        }

    @staticmethod
    def _row_to_worker(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "worker_id": row["worker_id"],
            "display_name": row["display_name"],
            "gpu_class": row["gpu_class"],
            "gpu_score": int(row["gpu_score"] or 0),
            "max_concurrency": int(row["max_concurrency"] or 1),
            "current_load": int(row["current_load"] or 0),
            "asr_backend": row["asr_backend"],
            "platform": row["platform"],
            "ip_address": row["ip_address"],
            "status": row["status"],
            "metrics": json.loads(row["metrics_json"] or "{}"),
            "completed_tasks": int(row["completed_tasks"] or 0),
            "failed_tasks": int(row["failed_tasks"] or 0),
            "registered_at": row["registered_at"],
            "last_heartbeat_at": row["last_heartbeat_at"],
        }

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "task_id": row["task_id"],
            "session_id": row["session_id"],
            "chunk_index": int(row["chunk_index"] or 0),
            "segment_rel_path": row["segment_rel_path"],
            "staging_snapshot_rel_path": row["staging_snapshot_rel_path"] or "",
            "duration_sec": round(float(row["duration_sec"] or 0.0), 2),
            "time_offset_sec": round(float(row["time_offset_sec"] or 0.0), 2),
            "overlap_sec": round(float(row["overlap_sec"] or 0.0), 2),
            "domain_pack": row["domain_pack"],
            "priority": int(row["priority"] or 0),
            "status": row["status"],
            "assigned_worker_id": row["assigned_worker_id"],
            "lease_token": row["lease_token"] or "",
            "lease_expires_at": row["lease_expires_at"],
            "source_file_path": row["source_file_path"] or "",
            "source_size_bytes": int(row["source_size_bytes"] or 0),
            "source_mtime_ns": int(row["source_mtime_ns"] or 0),
            "source_sha256": row["source_sha256"] or "",
            "source_claim_id": row["source_claim_id"] or "",
            "delete_original_on_complete": bool(row["delete_original_on_complete"]),
            "progress": int(row["progress"] or 0),
            "attempts": int(row["attempts"] or 0),
            "max_attempts": int(row["max_attempts"] or 3),
            "error_message": row["error_message"] or "",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

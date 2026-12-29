"""Cross-platform inter-process GPU serialization lock for Whisper inference."""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterator, Optional

logger = logging.getLogger(__name__)

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.Lock] = {}


def _default_lock_path() -> Path:
    env_path = os.environ.get("LIVESCRIBE_GPU_LOCK", "").strip()
    if env_path:
        return Path(env_path)
    return Path(tempfile.gettempdir()) / "livescribe_whisper_gpu.lock"


def _get_thread_lock(key: str) -> threading.Lock:
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def gpu_execution_lock(
    label: str = "whisper",
    *,
    lock_path: Optional[Path] = None,
    timeout_seconds: Optional[float] = None,
) -> Iterator[float]:
    """Serialize heavy GPU ASR execution across threads and processes.

    Uses ``fcntl.flock`` on POSIX and ``msvcrt.locking`` on Windows, combined with
    an in-process thread lock so concurrent threads inside one worker serialize cleanly.
    """
    target = (lock_path or _default_lock_path()).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    thread_lock = _get_thread_lock(str(target))
    started = time.monotonic()

    with thread_lock:
        if os.name == "nt":
            import msvcrt

            with target.open("a+b") as handle:
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                while True:
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        winerr = getattr(exc, "winerror", None)
                        if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK} and winerr not in {32, 33}:
                            raise
                        if timeout_seconds is not None and (time.monotonic() - started) >= timeout_seconds:
                            raise TimeoutError(f"Timed out waiting for GPU lock ({label})") from exc
                        time.sleep(0.05)
                waited = time.monotonic() - started
                logger.debug("GPU lock acquired (%s) in %.2fs", label, waited)
                try:
                    yield waited
                finally:
                    handle.seek(0)
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
        else:
            import fcntl

            with target.open("a+", encoding="utf-8") as handle:
                if timeout_seconds is None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                else:
                    while True:
                        try:
                            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError as exc:
                            if (time.monotonic() - started) >= timeout_seconds:
                                raise TimeoutError(f"Timed out waiting for GPU lock ({label})") from exc
                            time.sleep(0.05)
                waited = time.monotonic() - started
                logger.debug("GPU lock acquired (%s) in %.2fs", label, waited)
                try:
                    yield waited
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

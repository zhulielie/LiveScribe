"""Runtime configuration, optional .env loading, and fail-closed security validation."""

from __future__ import annotations

import ipaddress
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def load_dotenv_file(env_path: Optional[Path] = None) -> None:
    """Populate unset environment variables from a local `.env` file (stdlib only)."""
    target = Path(env_path) if env_path else Path(".env")
    if not target.is_file():
        return
    try:
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, value = line.split("=", 1)
            key = key.strip()
            if not key or key in os.environ:
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            os.environ[key] = value
    except OSError:
        return


def is_loopback_host(host: str) -> bool:
    """Return True only when *host* resolves strictly to a loopback interface."""
    normalized = (host or "").strip().lower()
    if normalized in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class AppConfig:
    """Central typed configuration for LiveScribe server, pipeline, and CLI."""

    host: str = "127.0.0.1"
    port: int = 8765
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    buffer_dir: Optional[Path] = None
    watch_dir: Optional[Path] = None
    packs_dir: Optional[Path] = None
    default_domain: str = "tech"

    # Zero-Disk-Bloat RAM/Temp buffer policy
    max_disk_mb: int = 512
    auto_cleanup_audio: bool = True
    prefer_ram_disk: bool = True
    segment_seconds: int = 180
    overlap_seconds: float = 8.0

    # ASR backend settings
    asr_backend: str = "whisper_cpp"  # whisper_cpp | faster_whisper | openai_api | mock
    whisper_cpp_bin: str = "whisper-cli"
    whisper_cpp_model: str = ""
    whisper_model: str = "large-v3-turbo"
    whisper_language: str = "auto"
    whisper_threads: int = 4
    whisper_no_gpu: bool = False
    asr_api_base: str = "https://api.openai.com/v1"
    asr_api_key: str = ""
    asr_api_model: str = "whisper-1"

    # OpenAI-compatible LLM settings for structured insights
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 60.0
    llm_cross_session_context: bool = False

    # Media tools
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    # Auth & Distributed worker settings
    api_token: str = ""
    worker_lease_seconds: int = 300
    worker_heartbeat_timeout_seconds: int = 90
    gpu_lock_path: Optional[Path] = None

    # Runtime flags
    demo_mode: bool = False

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir).resolve()
        if self.buffer_dir is not None:
            self.buffer_dir = Path(self.buffer_dir).resolve()
        if self.watch_dir is not None:
            self.watch_dir = Path(self.watch_dir).resolve()
        if self.packs_dir is not None:
            self.packs_dir = Path(self.packs_dir).resolve()
        if self.gpu_lock_path is not None:
            self.gpu_lock_path = Path(self.gpu_lock_path).resolve()
        self.max_disk_mb = max(16, int(self.max_disk_mb))
        self.segment_seconds = max(10, int(self.segment_seconds))
        self.overlap_seconds = max(0.0, min(float(self.overlap_seconds), self.segment_seconds / 2.0))
        self.worker_lease_seconds = max(30, int(self.worker_lease_seconds))
        self.worker_heartbeat_timeout_seconds = max(15, int(self.worker_heartbeat_timeout_seconds))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "livescribe.sqlite3"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    def effective_worker_token(self) -> str:
        """Return configured API token or mint an ephemeral per-process token."""
        if not self.api_token:
            self.api_token = f"ls_{secrets.token_urlsafe(24)}"
        return self.api_token

    def validate_network_security(self) -> None:
        """Fail closed if exposing LiveScribe beyond loopback without an API token."""
        if not is_loopback_host(self.host) and not self.api_token.strip():
            raise ValueError(
                f"Refusing to bind non-loopback host '{self.host}' without --token "
                "or LIVESCRIBE_API_TOKEN. Set a strong shared secret first."
            )

    @classmethod
    def from_env(cls, *, load_dotenv: bool = True, **overrides: object) -> "AppConfig":
        """Build configuration from optional .env + environment variables + CLI overrides."""
        if load_dotenv:
            load_dotenv_file()

        env_buffer = os.environ.get("LIVESCRIBE_BUFFER_DIR", "").strip()
        env_watch = os.environ.get("LIVESCRIBE_WATCH_DIR", "").strip()
        env_packs = os.environ.get("LIVESCRIBE_PACKS_DIR", "").strip()
        env_lock = os.environ.get("LIVESCRIBE_GPU_LOCK", "").strip()

        cfg = cls(
            host=os.environ.get("LIVESCRIBE_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=_env_int("LIVESCRIBE_PORT", 8765, minimum=1),
            data_dir=Path(os.environ.get("LIVESCRIBE_DATA_DIR", "./data").strip() or "./data"),
            buffer_dir=Path(env_buffer) if env_buffer else None,
            watch_dir=Path(env_watch) if env_watch else None,
            packs_dir=Path(env_packs) if env_packs else None,
            default_domain=os.environ.get("LIVESCRIBE_DEFAULT_DOMAIN", "tech").strip() or "tech",
            max_disk_mb=_env_int("LIVESCRIBE_MAX_DISK_MB", 512, minimum=16),
            auto_cleanup_audio=_env_bool("LIVESCRIBE_AUTO_CLEANUP", True),
            prefer_ram_disk=_env_bool("LIVESCRIBE_PREFER_RAM_DISK", True),
            segment_seconds=_env_int("LIVESCRIBE_SEGMENT_SECONDS", 180, minimum=10),
            overlap_seconds=_env_float("LIVESCRIBE_OVERLAP_SECONDS", 8.0, minimum=0.0),
            asr_backend=os.environ.get("LIVESCRIBE_ASR_BACKEND", "whisper_cpp").strip() or "whisper_cpp",
            whisper_cpp_bin=os.environ.get("LIVESCRIBE_WHISPER_CPP_BIN", "whisper-cli").strip() or "whisper-cli",
            whisper_cpp_model=os.environ.get("LIVESCRIBE_WHISPER_CPP_MODEL", "").strip(),
            whisper_model=os.environ.get("LIVESCRIBE_WHISPER_MODEL", "large-v3-turbo").strip() or "large-v3-turbo",
            whisper_language=os.environ.get("LIVESCRIBE_WHISPER_LANGUAGE", "auto").strip() or "auto",
            whisper_threads=_env_int("LIVESCRIBE_WHISPER_THREADS", 4, minimum=1),
            whisper_no_gpu=_env_bool("LIVESCRIBE_WHISPER_NO_GPU", False),
            asr_api_base=os.environ.get(
                "LIVESCRIBE_ASR_API_BASE",
                os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            ).strip() or "https://api.openai.com/v1",
            asr_api_key=os.environ.get(
                "LIVESCRIBE_ASR_API_KEY",
                os.environ.get("OPENAI_API_KEY", ""),
            ).strip(),
            asr_api_model=os.environ.get("LIVESCRIBE_ASR_API_MODEL", "whisper-1").strip() or "whisper-1",
            llm_base_url=os.environ.get(
                "LIVESCRIBE_LLM_BASE_URL",
                os.environ.get("OPENAI_BASE_URL", ""),
            ).strip(),
            llm_api_key=os.environ.get(
                "LIVESCRIBE_LLM_API_KEY",
                os.environ.get("OPENAI_API_KEY", ""),
            ).strip(),
            llm_model=os.environ.get("LIVESCRIBE_LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
            llm_timeout_seconds=_env_float("LIVESCRIBE_LLM_TIMEOUT", 60.0, minimum=5.0),
            llm_cross_session_context=_env_bool("LIVESCRIBE_LLM_CROSS_SESSION_CONTEXT", False),
            ffmpeg_bin=os.environ.get("LIVESCRIBE_FFMPEG_BIN", "ffmpeg").strip() or "ffmpeg",
            ffprobe_bin=os.environ.get("LIVESCRIBE_FFPROBE_BIN", "ffprobe").strip() or "ffprobe",
            api_token=os.environ.get("LIVESCRIBE_API_TOKEN", "").strip(),
            worker_lease_seconds=_env_int("LIVESCRIBE_WORKER_LEASE_SECONDS", 300, minimum=30),
            worker_heartbeat_timeout_seconds=_env_int("LIVESCRIBE_WORKER_HEARTBEAT_TIMEOUT", 90, minimum=15),
            gpu_lock_path=Path(env_lock) if env_lock else None,
        )
        for key, value in overrides.items():
            if value is not None and hasattr(cfg, key):
                setattr(cfg, key, value)
        cfg.__post_init__()
        return cfg

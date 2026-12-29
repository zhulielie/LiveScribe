"""Pluggable ASR backend adapters: whisper.cpp CLI, faster-whisper, OpenAI-compatible API, and mock."""

from __future__ import annotations

import json
import logging
import mimetypes
import subprocess
import tempfile
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

from .config import AppConfig
from .gpu_lock import gpu_execution_lock
from .security import redact_secrets

logger = logging.getLogger(__name__)


@dataclass
class ASRSegment:
    start: float
    end: float
    text: str
    confidence: float = 0.95
    has_timestamps: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(max(0.0, float(self.start)), 3),
            "end": round(max(float(self.start), float(self.end)), 3),
            "text": self.text.strip(),
            "confidence": round(float(self.confidence), 3),
            "has_timestamps": bool(self.has_timestamps),
        }


@dataclass
class ASRResult:
    backend: str
    model: str
    language: str = "auto"
    segments: list[ASRSegment] = field(default_factory=list)


class ASRAdapter(Protocol):
    name: str
    model_name: str

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "auto",
        initial_prompt: str = "",
    ) -> ASRResult: ...


def parse_time_value(value: Any, *, numeric_is_ms: bool = False) -> float:
    """Parse whisper.cpp numeric ms/sec offsets or ``HH:MM:SS,mmm`` strings into seconds."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        num = float(value)
        return max(0.0, num / 1000.0 if numeric_is_ms else num)

    text = str(value).strip()
    if not text:
        return 0.0
    try:
        num = float(text)
        return max(0.0, num / 1000.0 if numeric_is_ms else num)
    except ValueError:
        pass

    parts = text.replace(",", ".").split(":")
    try:
        if len(parts) == 3:
            return max(0.0, float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2]))
        if len(parts) == 2:
            return max(0.0, float(parts[0]) * 60.0 + float(parts[1]))
    except ValueError:
        return 0.0
    return 0.0


def normalize_whisper_cpp_json(raw: dict[str, Any]) -> list[ASRSegment]:
    """Normalize both classic ``segments`` and ``transcription`` whisper.cpp JSON schemas."""
    out: list[ASRSegment] = []
    if isinstance(raw.get("segments"), list):
        for seg in raw["segments"]:
            if not isinstance(seg, dict):
                continue
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            start = parse_time_value(seg.get("start", 0.0))
            end = max(start, parse_time_value(seg.get("end", start)))
            out.append(ASRSegment(start=start, end=end, text=text, has_timestamps=True))

    if not out:
        for item in raw.get("transcription") or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            offsets = item.get("offsets") if isinstance(item.get("offsets"), dict) else {}
            timestamps = item.get("timestamps") if isinstance(item.get("timestamps"), dict) else {}
            if offsets:
                start = parse_time_value(offsets.get("from"), numeric_is_ms=True)
                end = parse_time_value(offsets.get("to"), numeric_is_ms=True)
            else:
                start = parse_time_value(timestamps.get("from"))
                end = parse_time_value(timestamps.get("to"))
            out.append(ASRSegment(start=start, end=max(start, end), text=text, has_timestamps=True))

    if not out and str(raw.get("text", "")).strip():
        duration = parse_time_value(raw.get("duration", 0.0))
        out.append(ASRSegment(start=0.0, end=duration, text=str(raw["text"]).strip(), has_timestamps=False))
    return out


class WhisperCppAdapter:
    """Local whisper.cpp CLI adapter supporting CUDA, ROCm/HIP, Metal, and CPU builds."""

    name = "whisper_cpp"

    def __init__(
        self,
        *,
        binary_path: str = "whisper-cli",
        model_path: str = "",
        threads: int = 4,
        no_gpu: bool = False,
        gpu_lock_path: Optional[Path] = None,
    ) -> None:
        self.binary_path = binary_path
        self.model_path = model_path
        self.model_name = Path(model_path).name if model_path else "ggml-model"
        self.threads = max(1, int(threads))
        self.no_gpu = bool(no_gpu)
        self.gpu_lock_path = gpu_lock_path

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "auto",
        initial_prompt: str = "",
    ) -> ASRResult:
        if not self.model_path:
            raise RuntimeError(
                "LIVESCRIBE_WHISPER_CPP_MODEL is not configured. Set it to a ggml model path "
                "or switch --asr-backend to faster_whisper / openai_api."
            )
        model_file = Path(self.model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"whisper.cpp model not found: {model_file}")

        with tempfile.TemporaryDirectory(prefix="livescribe_wcpp_") as tmp_dir:
            prefix = Path(tmp_dir) / "out"
            cmd = [
                self.binary_path,
                "-m",
                str(model_file),
                "-f",
                str(audio_path),
                "-l",
                language or "auto",
                "-t",
                str(self.threads),
                "-oj",
                "-of",
                str(prefix),
            ]
            if initial_prompt.strip():
                cmd.extend(["--prompt", initial_prompt.strip()])
            if self.no_gpu:
                cmd.append("-ng")

            with gpu_execution_lock("whisper.cpp", lock_path=self.gpu_lock_path):
                proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"whisper.cpp exited with {proc.returncode}: {redact_secrets(proc.stderr[-400:])}"
                )

            json_file = prefix.with_suffix(".json")
            if not json_file.exists():
                raise RuntimeError("whisper.cpp did not produce expected JSON output")
            payload = json.loads(json_file.read_text(encoding="utf-8"))
            segments = normalize_whisper_cpp_json(payload)
            return ASRResult(
                backend=self.name,
                model=self.model_name,
                language=language,
                segments=segments,
            )


class FasterWhisperAdapter:
    """Optional Python faster-whisper adapter (imported lazily when selected)."""

    name = "faster_whisper"

    def __init__(
        self,
        *,
        model_name: str = "large-v3-turbo",
        device: str = "auto",
        compute_type: str = "int8_float16",
        gpu_lock_path: Optional[Path] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.gpu_lock_path = gpu_lock_path
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel  # type: ignore
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "faster-whisper is not installed. Run `pip install faster-whisper` "
                    "or switch LIVESCRIBE_ASR_BACKEND to whisper_cpp / openai_api."
                ) from exc
            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "auto",
        initial_prompt: str = "",
    ) -> ASRResult:
        model = self._get_model()
        lang_arg = None if not language or language == "auto" else language
        with gpu_execution_lock("faster-whisper", lock_path=self.gpu_lock_path):
            raw_segments, info = model.transcribe(
                str(audio_path),
                language=lang_arg,
                initial_prompt=initial_prompt.strip() or None,
                vad_filter=True,
            )
            segments = [
                ASRSegment(
                    start=float(s.start),
                    end=float(s.end),
                    text=str(s.text).strip(),
                    has_timestamps=True,
                )
                for s in raw_segments
                if str(s.text).strip()
            ]
        return ASRResult(
            backend=self.name,
            model=self.model_name,
            language=getattr(info, "language", language) or language,
            segments=segments,
        )


def _encode_multipart(
    fields: dict[str, str],
    file_field: str,
    file_path: Path,
) -> tuple[bytes, str]:
    boundary = f"----LiveScribeBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for key, val in fields.items():
        if not val:
            continue
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8"))
        chunks.append(val.encode("utf-8"))
        chunks.append(b"\r\n")

    mime = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    chunks.append(f"--{boundary}\r\n".encode("utf-8"))
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{file_path.name}"\r\n'.encode("utf-8")
    )
    chunks.append(f"Content-Type: {mime}\r\n\r\n".encode("utf-8"))
    chunks.append(file_path.read_bytes())
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class OpenAIWhisperAdapter:
    """OpenAI-compatible ``/v1/audio/transcriptions`` adapter using pure stdlib urllib."""

    name = "openai_api"

    def __init__(
        self,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        model_name: str = "whisper-1",
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = float(timeout)

    def _endpoint(self) -> str:
        if self.base_url.endswith("/audio/transcriptions"):
            return self.base_url
        return f"{self.base_url}/audio/transcriptions"

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "auto",
        initial_prompt: str = "",
    ) -> ASRResult:
        fields = {
            "model": self.model_name,
            "response_format": "verbose_json",
        }
        if language and language != "auto":
            fields["language"] = language
        if initial_prompt.strip():
            fields["prompt"] = initial_prompt.strip()

        body, content_type = _encode_multipart(fields, "file", audio_path)
        headers = {"Content-Type": content_type}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(self._endpoint(), data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = redact_secrets(exc.read().decode("utf-8", errors="replace")[:300])
            raise RuntimeError(f"ASR API HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"ASR API unreachable: {redact_secrets(str(exc.reason))}") from exc

        segments: list[ASRSegment] = []
        if isinstance(payload.get("segments"), list):
            for seg in payload["segments"]:
                text = str(seg.get("text", "")).strip()
                if not text:
                    continue
                start = parse_time_value(seg.get("start", 0.0))
                end = max(start, parse_time_value(seg.get("end", start)))
                segments.append(ASRSegment(start=start, end=end, text=text, has_timestamps=True))
        if not segments and str(payload.get("text", "")).strip():
            duration = parse_time_value(payload.get("duration", 0.0))
            segments.append(
                ASRSegment(
                    start=0.0,
                    end=duration,
                    text=str(payload["text"]).strip(),
                    has_timestamps=False,
                )
            )

        return ASRResult(
            backend=self.name,
            model=self.model_name,
            language=str(payload.get("language") or language),
            segments=segments,
        )


class MockASRAdapter:
    """Deterministic local adapter for unit tests and zero-FFmpeg pipeline checks."""

    name = "mock"

    def __init__(self, canned_segments: Optional[list[ASRSegment]] = None) -> None:
        self.model_name = "mock-asr-v1"
        self.canned_segments = canned_segments or [
            ASRSegment(0.0, 4.5, "今天我们聊聊 VLLM 和 KV开雪 在本地推理中的内存优化。"),
            ASRSegment(4.5, 9.8, "配合 tempfs 内存缓冲盘和 SQLite FTS 5，彻底告别 24 小时直播爆盘。"),
        ]

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "auto",
        initial_prompt: str = "",
    ) -> ASRResult:
        return ASRResult(
            backend=self.name,
            model=self.model_name,
            language=language,
            segments=list(self.canned_segments),
        )


def create_asr_adapter(config: AppConfig) -> ASRAdapter:
    """Factory that builds the configured ASR adapter."""
    backend = (config.asr_backend or "whisper_cpp").strip().lower()
    if backend in {"whisper_cpp", "whisper.cpp", "cpp", "hip", "rocm", "cuda", "metal"}:
        return WhisperCppAdapter(
            binary_path=config.whisper_cpp_bin,
            model_path=config.whisper_cpp_model,
            threads=config.whisper_threads,
            no_gpu=config.whisper_no_gpu,
            gpu_lock_path=config.gpu_lock_path,
        )
    if backend in {"faster_whisper", "faster-whisper"}:
        return FasterWhisperAdapter(
            model_name=config.whisper_model,
            gpu_lock_path=config.gpu_lock_path,
        )
    if backend in {"openai", "openai_api", "api"}:
        return OpenAIWhisperAdapter(
            base_url=config.asr_api_base,
            api_key=config.asr_api_key,
            model_name=config.asr_api_model,
        )
    if backend == "mock":
        return MockASRAdapter()
    raise ValueError(f"Unsupported ASR backend: {config.asr_backend}")

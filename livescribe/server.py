"""Zero-dependency HTTP server and REST API for the LiveScribe Workbench."""

from __future__ import annotations

import json
import logging
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

from . import __version__
from .config import AppConfig, is_loopback_host
from .demo import DemoSandbox
from .glossary import GlossaryRegistry
from .insights import InsightEngine
from .ram_buffer import RamBufferGuard
from .security import (
    constant_time_equals,
    extract_bearer_token,
    format_content_disposition,
    is_same_origin_request,
    redact_secrets,
    safe_filename,
)
from .storage import LiveScribeStore
from .workers import WorkerCoordinator

logger = logging.getLogger(__name__)

WEB_ROOT = Path(__file__).resolve().parent / "web"
MAX_JSON_BODY_BYTES = 2 * 1024 * 1024  # 2 MB cap on JSON API payloads

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class LiveScribeApp:
    """Application container holding shared LiveScribe services."""

    def __init__(
        self,
        *,
        config: AppConfig,
        store: LiveScribeStore,
        ram_buffer: RamBufferGuard,
        glossary: GlossaryRegistry,
        insights: Optional[InsightEngine] = None,
        coordinator: Optional[WorkerCoordinator] = None,
        demo_sandbox: Optional[DemoSandbox] = None,
    ) -> None:
        config.validate_network_security()
        self.config = config
        self.store = store
        self.ram_buffer = ram_buffer
        self.glossary = glossary
        self.insights = insights or InsightEngine(store, glossary, config)
        self.cluster_token = config.effective_worker_token()
        self.require_ui_auth = not is_loopback_host(config.host)
        self.coordinator = coordinator or WorkerCoordinator(
            store,
            ram_buffer,
            glossary,
            cluster_token=self.cluster_token,
            lease_seconds=config.worker_lease_seconds,
            heartbeat_timeout_seconds=config.worker_heartbeat_timeout_seconds,
            extra_media_roots=[config.watch_dir] if config.watch_dir else None,
        )
        self.demo_sandbox = demo_sandbox


class _LiveScribeHandler(BaseHTTPRequestHandler):
    server_version = f"LiveScribe/{__version__}"
    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> LiveScribeApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug("%s - %s", self.address_string(), redact_secrets(format % args))

    # ------------------------------------------------------------------
    # Response & request helpers
    # ------------------------------------------------------------------
    def _send_bytes(
        self,
        payload: bytes,
        *,
        status: int = 200,
        content_type: str = "application/octet-stream",
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:;",
        )
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _send_json(self, data: Any, *, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            raw,
            status=status,
            content_type="application/json; charset=utf-8",
            extra_headers={"Cache-Control": "no-store"},
        )

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json({"error": redact_secrets(message), "status": status}, status=status)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length", "0").strip()
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length") from exc
        if length < 0 or length > MAX_JSON_BODY_BYTES:
            raise ValueError("Request body exceeds size limit")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def _bearer_token(self) -> Optional[str]:
        return extract_bearer_token(self.headers.get("Authorization"))

    def _check_ui_mutation_security(self) -> bool:
        """Enforce CSRF origin checks and, on non-loopback hosts, Bearer token auth."""
        if not is_same_origin_request(
            self.headers.get("Origin"),
            self.headers.get("Host"),
            self.headers.get("Sec-Fetch-Site"),
        ):
            self._send_error_json(HTTPStatus.FORBIDDEN, "Cross-origin mutating request blocked")
            return False

        if self.app.require_ui_auth:
            token = self._bearer_token()
            if not constant_time_equals(token, self.app.cluster_token):
                self._send_error_json(HTTPStatus.UNAUTHORIZED, "Bearer token required on non-loopback host")
                return False
        return True

    def _check_ui_read_auth(self) -> bool:
        if self.app.require_ui_auth:
            token = self._bearer_token()
            if not constant_time_equals(token, self.app.cluster_token):
                self._send_error_json(HTTPStatus.UNAUTHORIZED, "Bearer token required")
                return False
        return True

    # ------------------------------------------------------------------
    # HTTP method dispatch
    # ------------------------------------------------------------------
    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)

        try:
            if path in {"/", "/index.html"}:
                html_path = WEB_ROOT / "index.html"
                self._send_bytes(
                    html_path.read_bytes(),
                    content_type="text/html; charset=utf-8",
                    extra_headers={"Cache-Control": "no-cache"},
                )
                return

            if path == "/favicon.ico":
                self._send_bytes(b"", status=HTTPStatus.NO_CONTENT, content_type="image/x-icon")
                return

            if path == "/api/health":
                self._send_json(
                    {
                        "status": "ok",
                        "version": __version__,
                        "demo_mode": self.app.config.demo_mode,
                        "auth_required": self.app.require_ui_auth,
                    }
                )
                return

            # Worker audio download uses strict worker Bearer token auth regardless of host
            task_audio_match = re.fullmatch(r"/api/workers/tasks/([^/]+)/audio", path)
            if task_audio_match:
                self._handle_worker_audio_download(task_audio_match.group(1))
                return

            if not self._check_ui_read_auth():
                return

            if path == "/api/overview":
                self._handle_overview()
                return

            if path == "/api/packs":
                self._send_json({"packs": [p.to_summary() for p in self.app.glossary.list_packs()]})
                return

            if path == "/api/sessions":
                domain = query.get("domain", [None])[0]
                self._send_json({"sessions": self.app.store.list_sessions(domain_pack=domain)})
                return

            sess_match = re.fullmatch(r"/api/sessions/([^/]+)", path)
            if sess_match:
                sid = sess_match.group(1)
                session = self.app.store.get_session(sid)
                if session is None:
                    self._send_error_json(HTTPStatus.NOT_FOUND, "Session not found")
                    return
                self._send_json(
                    {
                        "session": session,
                        "segments": self.app.store.get_segments(sid),
                        "insight": self.app.store.get_insight(sid),
                    }
                )
                return

            seg_match = re.fullmatch(r"/api/sessions/([^/]+)/segments", path)
            if seg_match:
                sid = seg_match.group(1)
                after_id = int(query.get("after_id", ["0"])[0] or "0")
                raw_limit = query.get("limit", [None])[0]
                limit = int(raw_limit) if raw_limit is not None and str(raw_limit).strip() else None
                self._send_json({"segments": self.app.store.get_segments(sid, after_id=after_id, limit=limit)})
                return

            export_match = re.fullmatch(r"/api/sessions/([^/]+)/export", path)
            if export_match:
                sid = export_match.group(1)
                fmt = (query.get("format", ["markdown"])[0] or "markdown").lower()
                ext = "md" if fmt == "markdown" else ("srt" if fmt == "srt" else "txt")
                body, ctype = self.app.store.export_session(sid, fmt=fmt)
                fname = safe_filename(f"{sid}.{ext}")
                self._send_bytes(
                    body.encode("utf-8"),
                    content_type=ctype,
                    extra_headers={"Content-Disposition": format_content_disposition(fname)},
                )
                return

            if path == "/api/search":
                q = query.get("q", [""])[0]
                limit = min(100, max(1, int(query.get("limit", ["30"])[0] or "30")))
                self._send_json(self.app.store.search(q, limit=limit))
                return

            if path == "/api/buffer/status":
                self._send_json(self._buffer_status_payload())
                return

            if path == "/api/workers":
                self._send_json(self.app.coordinator.cluster_overview(mark_stale=not self.app.config.demo_mode))
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Not found: {path}")
        except KeyError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except PermissionError as exc:
            self._send_error_json(HTTPStatus.FORBIDDEN, str(exc))
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # pragma: no cover
            logger.exception("Unhandled GET error")
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        try:
            # Worker endpoints enforce dedicated Bearer token authentication directly
            if path == "/api/workers/register":
                payload = self._read_json_body()
                res = self.app.coordinator.register_worker(
                    payload,
                    cluster_token=self._bearer_token(),
                    ip_address=self.client_address[0] if self.client_address else "",
                )
                self._send_json(res, status=HTTPStatus.CREATED)
                return

            if path == "/api/workers/heartbeat":
                payload = self._read_json_body()
                res = self.app.coordinator.heartbeat(payload, provided_token=self._bearer_token())
                self._send_json(res)
                return

            if path == "/api/workers/pull":
                payload = self._read_json_body()
                res = self.app.coordinator.pull_task(payload, provided_token=self._bearer_token())
                self._send_json(res)
                return

            cb_match = re.fullmatch(r"/api/workers/tasks/([^/]+)/callback", path)
            if cb_match:
                payload = self._read_json_body()
                res = self.app.coordinator.submit_callback(
                    cb_match.group(1),
                    payload,
                    provided_token=self._bearer_token(),
                )
                self._send_json(res)
                return

            # Browser / API mutating endpoints
            if not self._check_ui_mutation_security():
                return

            payload = self._read_json_body()

            if path == "/api/sessions":
                title = str(payload.get("title") or "").strip()
                channel = str(payload.get("channel_name") or title or "Live Channel").strip()
                domain_pack = str(payload.get("domain_pack") or self.app.config.default_domain).strip().lower()
                source_type = str(payload.get("source_type") or "stream").strip()
                source_ref = str(payload.get("source_ref") or "").strip()
                sess = self.app.store.create_session(
                    title=title or channel,
                    channel_name=channel,
                    source_type=source_type,
                    source_ref=source_ref,
                    domain_pack=domain_pack,
                    status="live",
                    asr_backend=self.app.config.asr_backend,
                    asr_model=self.app.config.whisper_model,
                )
                self._send_json({"session": sess}, status=HTTPStatus.CREATED)
                return

            seg_match = re.fullmatch(r"/api/sessions/([^/]+)/segments", path)
            if seg_match:
                sid = seg_match.group(1)
                sess = self.app.store.get_session(sid)
                if sess is None:
                    self._send_error_json(HTTPStatus.NOT_FOUND, "Session not found")
                    return
                raw_text = str(payload.get("text") or "").strip()
                if not raw_text:
                    raise ValueError("text is required")
                corrected, spans = self.app.glossary.correct_text(raw_text, sess["domain_pack"])
                start_sec = float(payload.get("start_sec") if payload.get("start_sec") is not None else sess["total_duration_sec"])
                end_sec = float(payload.get("end_sec") if payload.get("end_sec") is not None else start_sec + 8.0)
                seg = self.app.store.add_segment(
                    sid,
                    text=corrected,
                    raw_text=raw_text,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    speaker=str(payload.get("speaker") or ""),
                    corrections=[s.to_dict() for s in spans],
                )
                self._send_json({"segment": seg}, status=HTTPStatus.CREATED)
                return

            analyze_match = re.fullmatch(r"/api/sessions/([^/]+)/analyze", path)
            if analyze_match:
                sid = analyze_match.group(1)
                insight = self.app.insights.analyze_session(sid, allow_fallback=True)
                self._send_json({"insight": insight})
                return

            if path == "/api/buffer/cleanup":
                dry_run = bool(payload.get("dry_run", False))
                req_cap = int(payload["max_disk_mb"]) if payload.get("max_disk_mb") is not None else None
                if not dry_run and req_cap is not None:
                    self.app.ram_buffer.set_max_disk_mb(req_cap)
                max_age = payload.get("max_age_seconds")
                report = self.app.ram_buffer.enforce_budget(
                    dry_run=dry_run,
                    max_age_seconds=float(max_age) if max_age is not None else None,
                    override_max_disk_mb=req_cap if dry_run else None,
                )
                self._send_json(
                    {
                        "report": report.to_dict(),
                        "buffer": self._buffer_status_payload(),
                    }
                )
                return

            if path == "/api/demo/tick":
                if not self.app.config.demo_mode or self.app.demo_sandbox is None:
                    self._send_error_json(HTTPStatus.FORBIDDEN, "Endpoint available only in --demo mode")
                    return
                tick = self.app.demo_sandbox.next_live_utterance(
                    self.app.store,
                    self.app.glossary,
                    self.app.ram_buffer,
                )
                self._send_json(
                    {
                        **tick,
                        "buffer": self._buffer_status_payload(),
                        "session": self.app.store.get_session(self.app.demo_sandbox.live_session_id),
                    }
                )
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Not found: {path}")
        except KeyError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except PermissionError as exc:
            self._send_error_json(HTTPStatus.UNAUTHORIZED, str(exc))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # pragma: no cover
            logger.exception("Unhandled POST error")
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_PATCH(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if not self._check_ui_mutation_security():
                return
            sess_match = re.fullmatch(r"/api/sessions/([^/]+)", path)
            if not sess_match:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Not found: {path}")
                return
            payload = self._read_json_body()
            updated = self.app.store.update_session(
                sess_match.group(1),
                status=payload.get("status"),
                domain_pack=payload.get("domain_pack"),
                title=payload.get("title"),
                completed=payload.get("status") == "completed",
            )
            if updated is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "Session not found")
                return
            self._send_json({"session": updated})
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))

    # ------------------------------------------------------------------
    # Route helpers
    # ------------------------------------------------------------------
    def _buffer_status_payload(self) -> dict[str, Any]:
        seeded_files, seeded_bytes = self.app.store.cleanup_totals()
        status = self.app.ram_buffer.status()
        status["total_cleaned_files"] = max(status["total_cleaned_files"], seeded_files)
        status["total_freed_bytes"] = max(status["total_freed_bytes"], seeded_bytes)
        status["total_freed_mb"] = round(status["total_freed_bytes"] / (1024 * 1024), 1)
        status["total_freed_gb"] = round(status["total_freed_bytes"] / (1024**3), 2)
        status["recent_events"] = self.app.store.list_cleanup_events(limit=10)
        return status

    def _handle_overview(self) -> None:
        sessions = self.app.store.list_sessions()
        cluster = self.app.coordinator.cluster_overview(mark_stale=not self.app.config.demo_mode)
        self._send_json(
            {
                "version": __version__,
                "demo_mode": self.app.config.demo_mode,
                "auth_required": self.app.require_ui_auth,
                "asr_backend": self.app.config.asr_backend,
                "llm_configured": bool(self.app.config.llm_base_url),
                "sessions": sessions,
                "packs": [p.to_summary() for p in self.app.glossary.list_packs()],
                "cluster": cluster,
                "buffer": self._buffer_status_payload(),
            }
        )

    def _handle_worker_audio_download(self, task_id: str) -> None:
        token = self._bearer_token()
        worker_id = self.headers.get("X-Worker-Id")
        lease_token = self.headers.get("X-Lease-Token")
        try:
            file_path = self.app.coordinator.resolve_task_audio_path(
                task_id,
                worker_id=worker_id,
                provided_token=token,
                lease_token=lease_token,
            )
        except PermissionError as exc:
            self._send_error_json(HTTPStatus.UNAUTHORIZED, str(exc))
            return
        except KeyError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
            return
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
            return

        total_size = file_path.stat().st_size
        start = 0
        end = total_size - 1
        status = HTTPStatus.OK
        range_header = (self.headers.get("Range") or "").strip()
        if range_header:
            m = _RANGE_RE.match(range_header)
            if m:
                start = int(m.group(1)) if m.group(1) else 0
                end = int(m.group(2)) if m.group(2) else total_size - 1
                if start >= total_size or end < start:
                    self._send_error_json(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, "Invalid Range")
                    return
                end = min(end, total_size - 1)
                status = HTTPStatus.PARTIAL_CONTENT

        length = max(0, end - start + 1)
        ctype = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
        self.send_header("Content-Disposition", format_content_disposition(file_path.name))
        self.end_headers()

        if self.command == "HEAD":
            return
        with file_path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(65536, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


class LiveScribeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], app: LiveScribeApp) -> None:
        self.app = app
        super().__init__(server_address, _LiveScribeHandler)


def create_server(app: LiveScribeApp) -> LiveScribeHTTPServer:
    return LiveScribeHTTPServer((app.config.host, app.config.port), app)

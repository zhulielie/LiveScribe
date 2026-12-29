from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from livescribe.config import AppConfig
from livescribe.demo import build_demo_environment
from livescribe.glossary import GlossaryRegistry
from livescribe.ram_buffer import RamBufferGuard
from livescribe.security import redact_secrets
from livescribe.server import LiveScribeApp, create_server
from livescribe.storage import LiveScribeStore


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {"raw": body}
        return exc.code, parsed


class ServerAndDemoTests(unittest.TestCase):
    def test_non_loopback_requires_token_fail_closed(self) -> None:
        cfg_bad = AppConfig(host="0.0.0.0", api_token="")
        with self.assertRaises(ValueError):
            cfg_bad.validate_network_security()

        cfg_ok = AppConfig(host="0.0.0.0", api_token="strong-secret-token")
        cfg_ok.validate_network_security()

    def test_secret_redaction(self) -> None:
        fake_key = "sk-" + "test1234567890abcdef"
        fake_bearer = "ls_" + "abcdefghijklmnop12345"
        sample = f"Authorization: Bearer {fake_bearer} key={fake_key} https://user:pass@host/x"
        redacted = redact_secrets(sample)
        self.assertNotIn(fake_bearer, redacted)
        self.assertNotIn(fake_key, redacted)
        self.assertNotIn(":pass@", redacted)

    def test_demo_sandbox_isolated_and_api_round_trip(self) -> None:
        config, store, ram_buffer, glossary, sandbox = build_demo_environment(host="127.0.0.1", port=0)
        app = LiveScribeApp(
            config=config,
            store=store,
            ram_buffer=ram_buffer,
            glossary=glossary,
            demo_sandbox=sandbox,
        )
        httpd = create_server(app)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{httpd.server_port}"
        try:
            # 1. Health & HTML workbench
            code, health = _http_json(f"{base}/api/health")
            self.assertEqual(code, 200)
            self.assertTrue(health["demo_mode"])

            with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
                html = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("LiveScribe", html)

            # 2. Overview contains 3 synthetic sessions & 3 workers
            code, ov = _http_json(f"{base}/api/overview")
            self.assertEqual(code, 200)
            self.assertEqual(len(ov["sessions"]), 3)
            self.assertEqual(len(ov["cluster"]["workers"]), 3)
            self.assertGreater(ov["buffer"]["total_freed_gb"], 10.0)

            # 3. Demo live tick appends segment with glossary diff and cleans temp audio
            code, tick = _http_json(f"{base}/api/demo/tick", method="POST", payload={})
            self.assertEqual(code, 200)
            self.assertIn("tmpfs", tick["segment"]["text"])
            self.assertEqual(tick["cleanup"]["deleted_count"], 1)

            # 4. Cross-origin CSRF attempt blocked
            code, err = _http_json(
                f"{base}/api/sessions",
                method="POST",
                payload={"title": "CSRF Attempt"},
                headers={"Origin": "https://evil.example"},
            )
            self.assertEqual(code, 403)
            self.assertIn("Cross-origin", err["error"])

            # 5. Create session + manual segment + search + export
            code, created = _http_json(
                f"{base}/api/sessions",
                method="POST",
                payload={"title": "API Roundtrip", "channel_name": "DevStage", "domain_pack": "tech"},
            )
            self.assertEqual(code, 201)
            sid = created["session"]["session_id"]

            code, seg = _http_json(
                f"{base}/api/sessions/{sid}/segments",
                method="POST",
                payload={"text": "使用 VLLM 加速推演"},
            )
            self.assertEqual(code, 201)
            self.assertIn("vLLM", seg["segment"]["text"])

            code, search_res = _http_json(f"{base}/api/search?q=PagedAttention")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(search_res["total"], 1)

            # 6. Buffer cleanup dry-run must not mutate live max_disk_mb
            code, cleanup = _http_json(
                f"{base}/api/buffer/cleanup",
                method="POST",
                payload={"dry_run": True, "max_disk_mb": 256},
            )
            self.assertEqual(code, 200)
            self.assertEqual(cleanup["report"]["cap_mb"], 256.0)
            self.assertEqual(cleanup["buffer"]["max_disk_mb"], 512)

            # Real cleanup updates max_disk_mb
            code, cleanup_real = _http_json(
                f"{base}/api/buffer/cleanup",
                method="POST",
                payload={"dry_run": False, "max_disk_mb": 256},
            )
            self.assertEqual(code, 200)
            self.assertEqual(cleanup_real["buffer"]["max_disk_mb"], 256)
        finally:
            httpd.shutdown()
            httpd.server_close()
            sandbox.cleanup()
            self.assertFalse(sandbox.root_dir.exists())

    def test_non_loopback_enforces_bearer_token_on_api(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ls_auth_") as tmp:
            root = Path(tmp)
            cfg = AppConfig(
                host="0.0.0.0",
                port=0,
                data_dir=root / "data",
                buffer_dir=root / "buf",
                api_token="top-secret-lan-token",
                prefer_ram_disk=False,
            )
            store = LiveScribeStore(cfg.db_path)
            glossary = GlossaryRegistry()
            ram = RamBufferGuard(buffer_dir=cfg.buffer_dir, prefer_ram_disk=False)
            app = LiveScribeApp(config=cfg, store=store, ram_buffer=ram, glossary=glossary)
            # Bind actually to loopback socket while keeping app.require_ui_auth=True
            cfg.host = "127.0.0.1"
            httpd = create_server(app)
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{httpd.server_port}"
            try:
                code, _ = _http_json(f"{base}/api/overview")
                self.assertEqual(code, 401)

                code, ov = _http_json(
                    f"{base}/api/overview",
                    headers={"Authorization": "Bearer top-secret-lan-token"},
                )
                self.assertEqual(code, 200)
                self.assertTrue(ov["auth_required"])
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()

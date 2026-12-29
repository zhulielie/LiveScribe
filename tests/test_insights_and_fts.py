from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from livescribe.config import AppConfig
from livescribe.glossary import GlossaryRegistry
from livescribe.insights import InsightEngine, extract_json_object
from livescribe.storage import LiveScribeStore


class _MockLLMHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        content = json.dumps(
            {
                "summary": "Mocked structured summary covering PagedAttention and tmpfs.",
                "key_takeaways": ["Use tmpfs to avoid NAS disk bloat", "Apply domain glossary diffs"],
                "chapters": [{"start_sec": 0.0, "timestamp": "00:00", "title": "Intro", "summary": "Setup"}],
                "timestamped_quotes": [{"start_sec": 5.0, "timestamp": "00:05", "quote": "Zero disk bloat.", "context": "Core"}],
                "action_items": ["Enable --max-disk-mb 512"],
                "topics": ["vLLM", "tmpfs"],
            },
            ensure_ascii=False,
        )
        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class InsightsAndSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="ls_test_fts_")
        self.root = Path(self.tmp.name)
        self.store = LiveScribeStore(self.root / "livescribe.sqlite3")
        self.glossary = GlossaryRegistry()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_extract_json_object_handles_fences_and_preamble(self) -> None:
        fenced = 'Sure, here is JSON:\n```json\n{"summary": "ok", "topics": ["Raft"]}\n```'
        parsed = extract_json_object(fenced)
        self.assertEqual(parsed["summary"], "ok")
        self.assertEqual(parsed["topics"], ["Raft"])

    def test_fts5_search_matches_english_and_chinese(self) -> None:
        sess = self.store.create_session(title="Distributed Storage", channel_name="CS Lab", domain_pack="lecture")
        self.store.add_segment(
            sess["session_id"],
            text="Write-Ahead Log 配合 LSM-Tree 避免随机写入膨胀，实现零爆盘持久化。",
            start_sec=12.0,
            end_sec=24.0,
        )
        en = self.store.search("LSM-Tree")
        self.assertGreaterEqual(en["total"], 1)
        self.assertEqual(en["hits"][0]["session_id"], sess["session_id"])

        zh = self.store.search("零爆盘")
        self.assertGreaterEqual(zh["total"], 1)
        self.assertIn("零爆盘", zh["hits"][0]["snippet"])

    def test_insight_engine_with_mock_llm_and_offline_fallback(self) -> None:
        sess = self.store.create_session(title="Inference Talk", channel_name="Stage A", domain_pack="tech")
        self.store.add_segment(sess["session_id"], text="vLLM 使用 PagedAttention 优化显存。", start_sec=0.0, end_sec=8.0)
        self.store.add_segment(sess["session_id"], text="tmpfs 滚动切片保证硬盘零膨胀。", start_sec=8.0, end_sec=16.0)

        # 1. Offline heuristic fallback (no LLM configured)
        cfg_offline = AppConfig(data_dir=self.root / "data")
        engine_offline = InsightEngine(self.store, self.glossary, cfg_offline)
        heur = engine_offline.analyze_session(sess["session_id"])
        self.assertEqual(heur["provider"], "local-heuristic")
        self.assertTrue(heur["markdown"])

        # 2. OpenAI-compatible mocked LLM endpoint
        srv = HTTPServer(("127.0.0.1", 0), _MockLLMHandler)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            cfg_llm = AppConfig(
                data_dir=self.root / "data",
                llm_base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                llm_api_key="test-token",
                llm_model="mock-llm",
            )
            engine_llm = InsightEngine(self.store, self.glossary, cfg_llm)
            insight = engine_llm.analyze_session(sess["session_id"], allow_fallback=False)
            self.assertEqual(insight["provider"], "openai-compatible")
            self.assertIn("PagedAttention", insight["summary"])
            self.assertEqual(len(insight["action_items"]), 1)

            md, ctype = self.store.export_session(sess["session_id"], fmt="markdown")
            self.assertIn("text/markdown", ctype)
            self.assertIn("Timestamped Transcript", md)

            srt, _ = self.store.export_session(sess["session_id"], fmt="srt")
            self.assertIn("00:00:00,000 --> 00:00:08,000", srt)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()

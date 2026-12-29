from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from livescribe.asr import ASRResult, ASRSegment, MockASRAdapter, OpenAIWhisperAdapter
from livescribe.cli import _build_runtime
from livescribe.config import AppConfig, load_dotenv_file
from livescribe.demo import build_demo_environment
from livescribe.glossary import GlossaryRegistry
from livescribe.insights import InsightEngine
from livescribe.pipeline import TranscriptionPipeline, WatchFolderIngester, trim_overlap_segments
from livescribe.ram_buffer import RamBufferGuard
from livescribe.security import (
    _restore_without_overwrite,
    compute_file_sha256,
    ensure_existing_within_roots,
    format_content_disposition,
    redact_secrets,
    safe_delete_matching_file,
    sanitize_url,
)
from livescribe.server import LiveScribeApp, create_server
from livescribe.storage import LiveScribeStore
from livescribe.workers import WorkerAgent, WorkerCoordinator


class _FailingASR:
    name = "failing_mock"
    model_name = "broken"

    def transcribe(self, audio_path: Path, *, language: str = "auto", initial_prompt: str = "") -> ASRResult:
        raise RuntimeError("Simulated GPU OOM failure")


class _CapturingLLMHandler(BaseHTTPRequestHandler):
    captured_prompts: list[str] = []

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        self.__class__.captured_prompts.append(user_msg)
        content = json.dumps(
            {
                "summary": "Captured summary",
                "key_takeaways": ["One"],
                "chapters": [],
                "timestamped_quotes": [],
                "action_items": [],
                "topics": ["vLLM"],
            }
        )
        resp = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)


class _TruncatedDownloadHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", "1024")
        self.end_headers()
        # Deliberately send only 100 bytes instead of promised 1024
        self.wfile.write(b"RIFF" + b"\x00" * 96)


class _Invalid206DownloadHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(206)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", "3")
        # Deliberately omit Content-Range on a 206 Partial Content reply!
        self.end_headers()
        self.wfile.write(b"abc")


class _EmptySegmentsFallbackASRHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        payload = json.dumps({"segments": [], "text": "Fallback top-level text preserved"}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class AuditRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="ls_reg_")
        self.root = Path(self.tmp.name)
        self.config = AppConfig(
            host="127.0.0.1",
            port=0,
            data_dir=self.root / "data",
            buffer_dir=self.root / "buf",
            api_token="regression-secret-token",
            asr_backend="mock",
            prefer_ram_disk=False,
            overlap_seconds=0.0,
        )
        self.store = LiveScribeStore(self.config.db_path)
        self.glossary = GlossaryRegistry()
        self.ram = RamBufferGuard(
            buffer_dir=self.config.buffer_dir,
            max_disk_mb=64,
            auto_cleanup=True,
            prefer_ram_disk=False,
            active_write_grace_seconds=0.0,
        )
        self.coordinator = WorkerCoordinator(
            self.store,
            self.ram,
            self.glossary,
            cluster_token=self.config.api_token,
            lease_seconds=120,
        )

    def tearDown(self) -> None:
        self.ram.stop_watchdog()
        self.tmp.cleanup()

    def test_p0_01_and_p1_04_immutable_terminal_state_and_lease_token_validation(self) -> None:
        sess = self.store.create_session(title="Atomic", channel_name="Lab", domain_pack="tech")
        seg_file = self.ram.buffer_dir / "chunk_000.wav"
        seg_file.write_bytes(b"RIFF" + b"\x00" * 2048)

        task = self.store.enqueue_worker_task(
            session_id=sess["session_id"],
            chunk_index=0,
            segment_rel_path="chunk_000.wav",
            duration_sec=10.0,
            time_offset_sec=0.0,
            domain_pack="tech",
        )
        reg = self.coordinator.register_worker({"worker_id": "w-atomic"}, cluster_token=self.config.api_token)
        tok = reg["worker_token"]

        # P1-04: Completing an unleased pending task MUST be rejected!
        with self.assertRaises(PermissionError):
            self.coordinator.submit_callback(
                task["task_id"],
                {"worker_id": "w-atomic", "status": "completed", "segments": [{"start": 0.0, "end": 1.0, "text": "Illegal"}]},
                provided_token=tok,
            )

        pulled = self.coordinator.pull_task({"worker_id": "w-atomic"}, provided_token=tok)["task"]
        lease_tok = pulled["lease_token"]
        self.assertTrue(lease_tok)

        # P1-04: Wrong lease_token rejected!
        with self.assertRaises(PermissionError):
            self.coordinator.submit_callback(
                task["task_id"],
                {"worker_id": "w-atomic", "lease_token": "lt_stale_wrong", "status": "completed", "segments": []},
                provided_token=tok,
            )

        cb_payload = {
            "worker_id": "w-atomic",
            "lease_token": lease_tok,
            "status": "completed",
            "segments": [{"start": 0.0, "end": 5.0, "text": "Testing VLLM atomic commit."}],
        }
        r1 = self.coordinator.submit_callback(task["task_id"], cb_payload, provided_token=tok)
        self.assertEqual(r1["ingested_segments"], 1)
        self.assertFalse(r1["idempotent_replay"])
        self.assertFalse(seg_file.exists())

        # Replaying completion is idempotent
        r2 = self.coordinator.submit_callback(task["task_id"], cb_payload, provided_token=tok)
        self.assertEqual(r2["ingested_segments"], 0)
        self.assertTrue(r2["idempotent_replay"])

        # P0-01 REGRESSION CHECK: Subsequent failed/processing callback MUST NOT regress completed state!
        r_fail = self.coordinator.submit_callback(
            task["task_id"],
            {"worker_id": "w-atomic", "lease_token": lease_tok, "status": "failed", "error_message": "late timeout"},
            provided_token=tok,
        )
        self.assertEqual(r_fail["task"]["status"], "completed")
        self.assertEqual(self.store.get_worker_task(task["task_id"])["status"], "completed")

        # Re-submitting completed after late failure still yields 0 duplicates
        r3 = self.coordinator.submit_callback(task["task_id"], cb_payload, provided_token=tok)
        self.assertTrue(r3["idempotent_replay"])
        self.assertEqual(len(self.store.get_segments(sess["session_id"])), 1)

    def test_p0_02_standalone_cli_runtime_has_cross_process_protection_and_fail_closed(self) -> None:
        cfg = AppConfig(
            data_dir=self.root / "cli_data",
            buffer_dir=self.root / "cli_buf",
            prefer_ram_disk=False,
            max_disk_mb=16,
        )
        store, ram, _ = _build_runtime(cfg)
        ram._active_write_grace_seconds = 0.0

        sess = store.create_session(title="CLI Guard", channel_name="Lab", domain_pack="tech")
        queued = ram.buffer_dir / "queued.wav"
        queued.write_bytes(b"1" * (10 * 1024 * 1024))
        store.enqueue_worker_task(session_id=sess["session_id"], chunk_index=0, segment_rel_path="queued.wav")

        # Standalone CLI _build_runtime MUST protect queued.wav cross-process!
        protected = ram._external_protected_paths(fail_closed=True)
        self.assertIn(queued.resolve(), protected)

        # Provider failure must fail conservatively without deleting any files
        ram.set_protected_paths_provider(lambda: (_ for _ in ()).throw(RuntimeError("db locked")))
        rep = ram.enforce_budget(dry_run=False, max_age_seconds=0.0)
        self.assertEqual(rep.reason, "budget_guard_deferred")
        self.assertTrue(queued.exists())

    def test_p0_03_distributed_watch_retains_external_original_until_worker_commits(self) -> None:
        watch_dir = self.root / "ext_watch"
        watch_dir.mkdir(parents=True)
        orig = watch_dir / "stage_000.wav"
        orig.write_bytes(b"RIFF" + b"\x00" * 1024)

        coord = WorkerCoordinator(
            self.store,
            self.ram,
            self.glossary,
            cluster_token=self.config.api_token,
            extra_media_roots=[watch_dir],
        )
        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        ing = WatchFolderIngester(
            watch_dir,
            pipe,
            domain_pack="tech",
            stability_seconds=0.1,
            dispatch_to_workers=True,
            delete_after_transcribe=True,
        )
        res = ing.scan_once(wait_for_stability=True)
        self.assertEqual(len(res), 1)
        # External original MUST STILL EXIST before worker finishes!
        self.assertTrue(orig.exists())

        task_id = res[0]["task"]["task_id"]
        reg = coord.register_worker({"worker_id": "w-ext"}, cluster_token=self.config.api_token)
        tok = reg["worker_token"]
        pulled = coord.pull_task({"worker_id": "w-ext"}, provided_token=tok)["task"]
        self.assertEqual(pulled["task_id"], task_id)

        coord.submit_callback(
            task_id,
            {
                "worker_id": "w-ext",
                "lease_token": pulled["lease_token"],
                "status": "completed",
                "segments": [{"start": 0.0, "end": 4.0, "text": "Done remotely"}],
            },
            provided_token=tok,
        )
        # Deleted ONLY AFTER worker commit succeeded!
        self.assertFalse(orig.exists())

    def test_p1_02_atomic_watch_claim_blocks_concurrent_duplicate(self) -> None:
        f = self.root / "shared_001.wav"
        f.write_bytes(b"RIFF" + b"\x00" * 256)
        st = f.stat()
        c1 = self.store.claim_watched_file(f, st.st_size, st.st_mtime_ns, "s1")
        self.assertIsNotNone(c1)
        # Second watcher sees active claim and skips!
        self.assertIsNone(self.store.claim_watched_file(f, st.st_size, st.st_mtime_ns, "s2"))
        # Releasing claim on error allows clean recovery
        self.store.release_watched_file_claim(f, claim_id=c1["claim_id"])
        self.assertIsNotNone(self.store.claim_watched_file(f, st.st_size, st.st_mtime_ns, "s2"))

    def test_p1_03_chinese_filename_audio_download_and_rfc5987_header(self) -> None:
        hdr = format_content_disposition("中文测试直播_001.wav")
        hdr.encode("latin-1")  # Must never raise UnicodeEncodeError!
        self.assertIn("filename*=UTF-8''", hdr)

        app = LiveScribeApp(
            config=self.config,
            store=self.store,
            ram_buffer=self.ram,
            glossary=self.glossary,
            coordinator=self.coordinator,
        )
        httpd = create_server(app)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            sess = self.store.create_session(title="中文会话", channel_name="频道", domain_pack="tech")
            cn_file = self.ram.buffer_dir / "中文直播切片_001.wav"
            cn_file.write_bytes(b"RIFF" + b"\x00" * 1024)
            self.store.enqueue_worker_task(
                session_id=sess["session_id"],
                chunk_index=0,
                segment_rel_path="中文直播切片_001.wav",
            )
            agent = WorkerAgent(
                server_url=f"http://127.0.0.1:{httpd.server_port}",
                cluster_token=self.config.api_token,
                worker_id="w-cn",
                asr_adapter=MockASRAdapter(),
                config=self.config,
                temp_dir=self.root / "wcn_tmp",
            )
            agent.register()
            self.assertEqual(agent.run_once(), "completed")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_p1_05_segment_list_prevents_premature_ingestion_of_active_recording(self) -> None:
        rec_dir = self.root / "rec"
        rec_dir.mkdir()
        seg_list = rec_dir / ".sealed_segments.list"
        active_wav = rec_dir / "stream_000.wav"
        active_wav.write_bytes(b"RIFF" + b"\x00" * 512)

        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        sess = self.store.create_session(title="LiveRec", channel_name="Stage", domain_pack="tech")
        ing = WatchFolderIngester(
            rec_dir,
            pipe,
            stability_seconds=0.1,
            fixed_session_id=sess["session_id"],
            segment_list_path=seg_list,
        )
        # Not listed in FFmpeg segment_list yet -> MUST NOT be ingested prematurely!
        self.assertEqual(ing.scan_once(wait_for_stability=True), [])

        # Once FFmpeg publishes filename to segment_list -> ingested cleanly!
        seg_list.write_text("stream_000.wav\n", encoding="utf-8")
        res = ing.scan_once()
        self.assertEqual(len(res), 1)

    def test_p1_07_truncated_download_rejected_before_asr(self) -> None:
        srv = HTTPServer(("127.0.0.1", 0), _TruncatedDownloadHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            agent = WorkerAgent(
                server_url=f"http://127.0.0.1:{srv.server_port}",
                cluster_token="tok",
                worker_id="w-trunc",
                asr_adapter=MockASRAdapter(),
                config=self.config,
                temp_dir=self.root / "trunc_tmp",
            )
            with self.assertRaises(IOError):
                agent.download_task_audio(
                    {"task_id": "t1", "segment_rel_path": "a.wav", "download_url": "/a.wav"},
                    self.root / "trunc_tmp",
                    max_retries=1,
                )
        finally:
            srv.shutdown()
            srv.server_close()

    def test_p1_08_demo_non_loopback_fails_closed_without_explicit_token(self) -> None:
        with self.assertRaises(ValueError):
            build_demo_environment(host="0.0.0.0", port=0, api_token="")

    def test_p1_09_protocol_aware_url_and_query_redaction(self) -> None:
        rtmp = "rtmp://streamuser:supersecret@live.example.org/app/key?txSecret=abc123&auth_key=999&quality=hd"
        cleaned = sanitize_url(rtmp)
        self.assertNotIn("supersecret", cleaned)
        self.assertNotIn("abc123", cleaned)
        self.assertNotIn("999", cleaned)
        self.assertIn("quality=hd", cleaned)

        log_line = f"ffmpeg error opening {rtmp}"
        redacted = redact_secrets(log_line)
        self.assertNotIn("supersecret", redacted)
        self.assertNotIn("abc123", redacted)

    def test_p1_05_no_2000_segment_truncation_in_export(self) -> None:
        sess = self.store.create_session(title="LongStream", channel_name="Stage", domain_pack="general")
        with self.store._connect() as conn:
            rows = [
                (sess["session_id"], 0, float(i), float(i + 1), f"Line {i}", f"Line {i}", "[]", "", 0.95, "2026-01-01T00:00:00Z")
                for i in range(2005)
            ]
            conn.executemany(
                "INSERT INTO segments (session_id, chunk_index, start_sec, end_sec, raw_text, text, corrections_json, speaker, confidence, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
        txt, _ = self.store.export_session(sess["session_id"], fmt="txt")
        self.assertEqual(len(txt.strip().splitlines()), 2005)

    def test_p1_07_cross_session_llm_context_is_opt_in_only(self) -> None:
        s1 = self.store.create_session(title="Private Alpha Session", channel_name="C1", domain_pack="tech")
        self.store.add_segment(s1["session_id"], text="Confidential detail about PagedAttention internal rollout.", start_sec=0.0, end_sec=5.0)
        s2 = self.store.create_session(title="Public Beta Session", channel_name="C2", domain_pack="tech")
        self.store.add_segment(s2["session_id"], text="Public benchmark of PagedAttention throughput.", start_sec=0.0, end_sec=5.0)

        _CapturingLLMHandler.captured_prompts.clear()
        srv = HTTPServer(("127.0.0.1", 0), _CapturingLLMHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            cfg_default = AppConfig(
                data_dir=self.config.data_dir,
                llm_base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                llm_api_key="test",
                llm_cross_session_context=False,
            )
            InsightEngine(self.store, self.glossary, cfg_default).analyze_session(s2["session_id"], allow_fallback=False)
            self.assertNotIn("Private Alpha Session", _CapturingLLMHandler.captured_prompts[-1])

            cfg_optin = AppConfig(
                data_dir=self.config.data_dir,
                llm_base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                llm_api_key="test",
                llm_cross_session_context=True,
            )
            InsightEngine(self.store, self.glossary, cfg_optin).analyze_session(s2["session_id"], allow_fallback=False)
            self.assertIn("Private Alpha Session", _CapturingLLMHandler.captured_prompts[-1])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_p1_11_dry_run_cleanup_does_not_mutate_live_budget(self) -> None:
        app = LiveScribeApp(
            config=self.config,
            store=self.store,
            ram_buffer=self.ram,
            glossary=self.glossary,
            coordinator=self.coordinator,
        )
        httpd = create_server(app)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{httpd.server_port}/api/buffer/cleanup",
                data=json.dumps({"dry_run": True, "max_disk_mb": 32}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["report"]["cap_mb"], 32.0)
            self.assertEqual(self.ram.max_disk_mb, 64)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_p1_13_and_p2_03_text_only_and_empty_segments_fallback(self) -> None:
        raw = [ASRSegment(start=0.0, end=0.0, text="Plain text response without timestamps", has_timestamps=False)]
        trimmed = trim_overlap_segments(raw, overlap_used=8.0, prior_duration=180.0, segment_duration=60.0)
        self.assertEqual(len(trimmed), 1)
        self.assertAlmostEqual(trimmed[0].start, 180.0)
        self.assertAlmostEqual(trimmed[0].end, 240.0)

        srv = HTTPServer(("127.0.0.1", 0), _EmptySegmentsFallbackASRHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            audio = self.root / "empty_seg.wav"
            audio.write_bytes(b"RIFF" + b"\x00" * 64)
            adapter = OpenAIWhisperAdapter(base_url=f"http://127.0.0.1:{srv.server_port}/v1")
            res = adapter.transcribe(audio)
            self.assertEqual(len(res.segments), 1)
            self.assertEqual(res.segments[0].text, "Fallback top-level text preserved")
            self.assertFalse(res.segments[0].has_timestamps)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_p1_14_worker_run_once_reports_failed_outcome(self) -> None:
        app = LiveScribeApp(
            config=self.config,
            store=self.store,
            ram_buffer=self.ram,
            glossary=self.glossary,
            coordinator=self.coordinator,
        )
        httpd = create_server(app)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            sess = self.store.create_session(title="FailTest", channel_name="Lab", domain_pack="tech")
            seg = self.ram.buffer_dir / "fail_000.wav"
            seg.write_bytes(b"RIFF" + b"\x00" * 512)
            self.store.enqueue_worker_task(
                session_id=sess["session_id"],
                chunk_index=0,
                segment_rel_path="fail_000.wav",
                domain_pack="tech",
            )
            agent = WorkerAgent(
                server_url=f"http://127.0.0.1:{httpd.server_port}",
                cluster_token=self.config.api_token,
                worker_id="w-fail",
                asr_adapter=_FailingASR(),
                config=self.config,
                temp_dir=self.root / "wtmp",
            )
            agent.register()
            self.assertEqual(agent.run_once(), "failed")
            self.assertEqual(agent.run_once(), "idle")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_p2_06_glossary_diff_highlights_corrected_occurrence_not_earlier_valid_word(self) -> None:
        corrected, spans = self.glossary.correct_text("vLLM v llm", "tech", enable_fuzzy=False)
        self.assertEqual(corrected, "vLLM vLLM")
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].start, 5)
        self.assertEqual(spans[0].end, 9)
        self.assertEqual(spans[0].original, "v llm")

    def test_p2_02_dotenv_loader_populates_unset_vars(self) -> None:
        env_file = self.root / ".env"
        env_file.write_text("LIVESCRIBE_TEST_DOTENV_KEY='loaded-val'\n", encoding="utf-8")
        os.environ.pop("LIVESCRIBE_TEST_DOTENV_KEY", None)
        try:
            load_dotenv_file(env_file)
            self.assertEqual(os.environ.get("LIVESCRIBE_TEST_DOTENV_KEY"), "loaded-val")
        finally:
            os.environ.pop("LIVESCRIBE_TEST_DOTENV_KEY", None)

    def test_r3_p0_01_replaced_watched_original_never_deleted_or_marked_done_by_old_task(self) -> None:
        watch_dir = self.root / "r3_replace"
        watch_dir.mkdir()
        orig = watch_dir / "slot_001.wav"
        orig.write_bytes(b"RIFF" + b"A" * 512)

        coord = WorkerCoordinator(
            self.store,
            self.ram,
            self.glossary,
            cluster_token=self.config.api_token,
            extra_media_roots=[watch_dir],
        )
        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        ing = WatchFolderIngester(
            watch_dir,
            pipe,
            stability_seconds=0.1,
            dispatch_to_workers=True,
            delete_after_transcribe=True,
        )
        res = ing.scan_once(wait_for_stability=True)
        task_id = res[0]["task"]["task_id"]

        # Recorder overwrites the same pathname with a NEWER recording before worker completes!
        orig.write_bytes(b"RIFF" + b"B" * 2048)
        new_st = orig.stat()

        reg = coord.register_worker({"worker_id": "w-r3-rep"}, cluster_token=self.config.api_token)
        tok = reg["worker_token"]
        pulled = coord.pull_task({"worker_id": "w-r3-rep"}, provided_token=tok)["task"]
        coord.submit_callback(
            task_id,
            {
                "worker_id": "w-r3-rep",
                "lease_token": pulled["lease_token"],
                "status": "completed",
                "segments": [{"start": 0.0, "end": 3.0, "text": "Old generation text"}],
            },
            provided_token=tok,
        )
        # Newer replacement file MUST still exist on disk AND NOT be marked completed!
        self.assertTrue(orig.exists())
        self.assertEqual(orig.stat().st_size, new_st.st_size)
        self.assertFalse(self.store.is_watched_file_processed(orig, new_st.st_size, new_st.st_mtime_ns))

    def test_r3_p0_02_distinct_data_dirs_have_isolated_default_buffers_and_db_before_unlink(self) -> None:
        cfg_a = AppConfig(data_dir=self.root / "inst_a", prefer_ram_disk=False)
        cfg_b = AppConfig(data_dir=self.root / "inst_b", prefer_ram_disk=False)
        _, ram_a, _ = _build_runtime(cfg_a)
        _, ram_b, _ = _build_runtime(cfg_b)
        self.assertNotEqual(ram_a.buffer_dir, ram_b.buffer_dir)

        # Emergency eviction must abort unlinking if DB state sync fails!
        ram_fail = RamBufferGuard(
            buffer_dir=self.root / "buf_evict",
            max_disk_mb=16,
            prefer_ram_disk=False,
            active_write_grace_seconds=0.0,
        )
        q_file = ram_fail.buffer_dir / "q.wav"
        q_file.write_bytes(b"X" * (18 * 1024 * 1024))
        ram_fail.set_protected_paths_provider(
            lambda: {q_file.resolve()},
            on_emergency_evict=lambda _rel: (_ for _ in ()).throw(RuntimeError("sqlite busy")),
        )
        rep = ram_fail.enforce_budget(dry_run=False)
        self.assertEqual(len(rep.deleted_files), 0)
        self.assertTrue(q_file.exists())

    def test_r3_p1_01_and_p1_02_active_task_claim_never_expires_and_failed_retained_original_retries(self) -> None:
        watch_dir = self.root / "r3_retain"
        watch_dir.mkdir()
        orig = watch_dir / "keep_001.wav"
        orig.write_bytes(b"RIFF" + b"K" * 512)
        st = orig.stat()

        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        ing = WatchFolderIngester(
            watch_dir,
            pipe,
            stability_seconds=0.1,
            dispatch_to_workers=True,
            delete_after_transcribe=False,  # Retaining original!
        )
        res = ing.scan_once(wait_for_stability=True)
        task_id = res[0]["task"]["task_id"]

        # Age claim far past 900s while worker task is STILL active -> claim MUST NOT be stolen!
        with self.store._connect() as conn:
            conn.execute("UPDATE watched_files SET claimed_at = '2020-01-01T00:00:00Z'")
            conn.commit()
        self.assertIsNone(self.store.claim_watched_file(orig, st.st_size, st.st_mtime_ns))

        # Now fail the distributed task -> claim MUST be released so retained original can be retried!
        reg = self.coordinator.register_worker({"worker_id": "w-ret"}, cluster_token=self.config.api_token)
        tok = reg["worker_token"]
        pulled = self.coordinator.pull_task({"worker_id": "w-ret"}, provided_token=tok)["task"]
        self.coordinator.submit_callback(
            task_id,
            {"worker_id": "w-ret", "lease_token": pulled["lease_token"], "status": "failed", "error_message": "boom"},
            provided_token=tok,
        )
        self.assertTrue(orig.exists())
        self.assertFalse(self.store.is_watched_file_processed(orig, st.st_size, st.st_mtime_ns))
        retry_claim = self.store.claim_watched_file(orig, st.st_size, st.st_mtime_ns)
        self.assertIsNotNone(retry_claim)

    def test_r3_p1_05_p1_06_p1_08_strict_lease_renewal_206_validation_and_session_reconciliation(self) -> None:
        # P1-06: HTTP 206 without Content-Range MUST be rejected
        srv = HTTPServer(("127.0.0.1", 0), _Invalid206DownloadHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            agent = WorkerAgent(
                server_url=f"http://127.0.0.1:{srv.server_port}",
                cluster_token="tok",
                worker_id="w-206",
                asr_adapter=MockASRAdapter(),
                config=self.config,
                temp_dir=self.root / "tmp206",
            )
            with self.assertRaises(IOError):
                agent.download_task_audio(
                    {"task_id": "t206", "segment_rel_path": "a.wav", "download_url": "/a.wav"},
                    self.root / "tmp206",
                    max_retries=1,
                )
        finally:
            srv.shutdown()
            srv.server_close()

        # P1-05 & P1-08: Capture ends while distributed task is active -> session stays 'processing'
        # until worker completes with valid lease_token, then automatically reconciles to 'completed'!
        sess = self.store.create_session(title="DistRec", channel_name="Stage", domain_pack="tech")
        seg = self.ram.buffer_dir / "dist_001.wav"
        seg.write_bytes(b"RIFF" + b"\x00" * 512)
        task = self.store.enqueue_worker_task(session_id=sess["session_id"], chunk_index=0, segment_rel_path="dist_001.wav")
        reg = self.coordinator.register_worker({"worker_id": "w-rec"}, cluster_token=self.config.api_token)
        tok = reg["worker_token"]
        pulled = self.coordinator.pull_task({"worker_id": "w-rec"}, provided_token=tok)["task"]

        # Stale lease_token renewal rejected (returns 0 renewed)
        self.assertEqual(
            self.store.renew_worker_leases("w-rec", [{"task_id": task["task_id"], "lease_token": "lt_wrong"}]),
            0,
        )
        # Valid lease_token renewal succeeds
        self.assertEqual(
            self.store.renew_worker_leases("w-rec", [{"task_id": task["task_id"], "lease_token": pulled["lease_token"]}]),
            1,
        )
        # Download with wrong lease_token rejected
        with self.assertRaises(PermissionError):
            self.coordinator.resolve_task_audio_path(
                task["task_id"], worker_id="w-rec", provided_token=tok, lease_token="lt_wrong"
            )

        # Capture ends while task is still leased -> status must be 'processing', NOT 'completed'!
        after_cap = self.store.mark_capture_ended(sess["session_id"])
        self.assertEqual(after_cap["status"], "processing")

        # Worker finishes task -> session automatically reconciles to 'completed'!
        self.coordinator.submit_callback(
            task["task_id"],
            {
                "worker_id": "w-rec",
                "lease_token": pulled["lease_token"],
                "status": "completed",
                "segments": [{"start": 0.0, "end": 4.0, "text": "Finished remotely"}],
            },
            provided_token=tok,
        )
        final_sess = self.store.get_session(sess["session_id"])
        self.assertEqual(final_sess["status"], "completed")
        self.assertIsNotNone(final_sess["completed_at"])

    def test_r4_p0_01_and_p0_02_immutable_staging_and_retained_buffer_backed_original(self) -> None:
        # P0-01: Queue generation A, replace with generation B, queue B BEFORE A finishes -> disjoint staged files!
        watch_dir = self.root / "r4_gen"
        watch_dir.mkdir()
        slot = watch_dir / "slot_001.wav"
        slot.write_bytes(b"RIFF" + b"A" * 512)

        coord = WorkerCoordinator(
            self.store,
            self.ram,
            self.glossary,
            cluster_token=self.config.api_token,
            extra_media_roots=[watch_dir],
        )
        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        ing = WatchFolderIngester(
            watch_dir,
            pipe,
            stability_seconds=0.1,
            dispatch_to_workers=True,
            delete_after_transcribe=True,
        )
        res_a = ing.scan_once(wait_for_stability=True)
        task_a = res_a[0]["task"]

        # Overwrite with generation B and enqueue B BEFORE A completes
        slot.write_bytes(b"RIFF" + b"B" * 1024)
        res_b = ing.scan_once(wait_for_stability=True)
        task_b = res_b[0]["task"]

        self.assertNotEqual(task_a["segment_rel_path"], task_b["segment_rel_path"])
        staged_a = self.ram.buffer_dir / task_a["segment_rel_path"]
        staged_b = self.ram.buffer_dir / task_b["segment_rel_path"]
        self.assertTrue(staged_a.is_file())
        self.assertTrue(staged_b.is_file())

        reg = coord.register_worker({"worker_id": "w-r4-gen"}, cluster_token=self.config.api_token)
        tok = reg["worker_token"]
        pulled_a = coord.pull_task({"worker_id": "w-r4-gen"}, provided_token=tok)["task"]
        self.assertEqual(pulled_a["task_id"], task_a["task_id"])
        coord.submit_callback(
            task_a["task_id"],
            {
                "worker_id": "w-r4-gen",
                "lease_token": pulled_a["lease_token"],
                "status": "completed",
                "segments": [{"start": 0.0, "end": 2.0, "text": "Gen A"}],
            },
            provided_token=tok,
        )
        # Staged A cleaned, while staged B AND replacement original B MUST remain untouched!
        self.assertFalse(staged_a.exists())
        self.assertTrue(staged_b.is_file())
        self.assertTrue(slot.is_file())

        # P0-02: Buffer-backed original with delete_after_transcribe=False MUST NOT be deleted after worker commit!
        buf_watch = self.ram.buffer_dir / "watched_inside_buf"
        buf_watch.mkdir(parents=True)
        buf_orig = buf_watch / "keep_me_001.wav"
        buf_orig.write_bytes(b"RIFF" + b"Z" * 512)
        ing_buf = WatchFolderIngester(
            buf_watch,
            pipe,
            stability_seconds=0.1,
            dispatch_to_workers=True,
            delete_after_transcribe=False,
        )
        res_keep = ing_buf.scan_once(wait_for_stability=True)
        task_keep = res_keep[0]["task"]
        # Complete queued task_b first, then pull task_keep
        pulled_b = coord.pull_task({"worker_id": "w-r4-gen"}, provided_token=tok)["task"]
        coord.submit_callback(
            pulled_b["task_id"],
            {"worker_id": "w-r4-gen", "lease_token": pulled_b["lease_token"], "status": "completed", "segments": []},
            provided_token=tok,
        )
        pulled_keep = coord.pull_task({"worker_id": "w-r4-gen"}, provided_token=tok)["task"]
        self.assertEqual(pulled_keep["task_id"], task_keep["task_id"])
        coord.submit_callback(
            task_keep["task_id"],
            {"worker_id": "w-r4-gen", "lease_token": pulled_keep["lease_token"], "status": "completed", "segments": []},
            provided_token=tok,
        )
        self.assertTrue(buf_orig.is_file())

    def test_r4_p1_01_p1_02_p1_04_p1_06_p2_01_combined_invariants(self) -> None:
        # P1-01: Lost local claim ownership rolls back transaction without committing duplicate segments
        sess = self.store.create_session(title="ClaimCheck", channel_name="Lab", domain_pack="tech")
        f = self.root / "local_001.wav"
        f.write_bytes(b"RIFF" + b"1" * 512)
        st = f.stat()
        c1 = self.store.claim_watched_file(f, st.st_size, st.st_mtime_ns, sess["session_id"])
        assert c1 is not None
        # Simulate expiry and second claimant taking ownership
        with self.store._connect() as conn:
            conn.execute("UPDATE watched_files SET claimed_at = '2020-01-01T00:00:00Z'")
            conn.commit()
        c2 = self.store.claim_watched_file(f, st.st_size, st.st_mtime_ns, sess["session_id"])
        assert c2 is not None and c2["claim_id"] != c1["claim_id"]

        # Original stale claimant MUST fail atomically with 0 segments inserted
        with self.assertRaises(PermissionError):
            self.store.add_segments_batch(
                sess["session_id"],
                [{"text": "Stale duplicate", "start_sec": 0.0, "end_sec": 2.0}],
                watch_completion=(f, st.st_size, st.st_mtime_ns, c1["claim_id"]),
            )
        self.assertEqual(len(self.store.get_segments(sess["session_id"])), 0)

        # P1-02: Retried distributed chunk preserves original offset 0.0 (never drifts to 10.0)
        wdir = self.root / "retry_offset"
        wdir.mkdir()
        chunk0 = wdir / "talk_000.wav"
        chunk0.write_bytes(b"RIFF" + b"R" * 512)
        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe.probe_duration = lambda _p: 10.0  # type: ignore[method-assign]
        ing = WatchFolderIngester(wdir, pipe, stability_seconds=0.1, dispatch_to_workers=True, delete_after_transcribe=False)
        first = ing.scan_once(wait_for_stability=True)
        self.assertAlmostEqual(first[0]["task"]["time_offset_sec"], 0.0)
        self.store.fail_tasks_for_evicted_segment(first[0]["task"]["segment_rel_path"])
        retry = ing.scan_once(wait_for_stability=True)
        self.assertAlmostEqual(retry[0]["task"]["time_offset_sec"], 0.0)

        # P1-04: Equal-size same-mtime replacement with different SHA-256 is preserved by atomic quarantine delete
        eq = self.root / "equal_size.wav"
        eq.write_bytes(b"AAAA1234")
        st_old = eq.stat()
        sha_old = compute_file_sha256(eq)
        eq.write_bytes(b"BBBB1234")  # Same size!
        os.utime(eq, ns=(st_old.st_atime_ns, st_old.st_mtime_ns))  # Same mtime_ns!
        freed = safe_delete_matching_file(
            eq,
            allowed_roots=[self.root],
            expected_size=st_old.st_size,
            expected_mtime_ns=st_old.st_mtime_ns,
            expected_sha256=sha_old,
        )
        self.assertEqual(freed, 0)
        self.assertTrue(eq.is_file())
        self.assertEqual(eq.read_bytes(), b"BBBB1234")

        # P1-06: Persisted buffer_dir in store_meta survives restarts even when prefer_ram_disk changes
        pinned_cfg = AppConfig(data_dir=self.root / "pinned_db", prefer_ram_disk=False)
        st_a, ram_a, _ = _build_runtime(pinned_cfg)
        self.assertEqual(st_a.get_meta("buffer_dir"), str(ram_a.buffer_dir))
        pinned_cfg_2 = AppConfig(data_dir=self.root / "pinned_db", prefer_ram_disk=True)
        _, ram_b, _ = _build_runtime(pinned_cfg_2)
        self.assertEqual(ram_a.buffer_dir, ram_b.buffer_dir)

        # P2-01: Exception during _save_overlap_tail invalidates pre-existing stale tail cleanly
        stale_tail = pipe._tail_cache_path(sess["session_id"])
        stale_tail.write_bytes(b"stale")
        self.config.overlap_seconds = 8.0
        self.config.ffmpeg_bin = "definitely-missing-ffmpeg-binary"
        pipe._save_overlap_tail(f, sess["session_id"], 20.0)
        self.assertFalse(stale_tail.exists())

    def test_r5_p0_01_p0_02_retained_original_immune_to_eviction_and_atomic_no_overwrite_restore(self) -> None:
        # R5-P0-01: Buffer-backed retained original MUST NEVER be evicted even under 16 MiB cap pressure!
        self.ram.set_max_disk_mb(16)
        buf_watch = self.ram.buffer_dir / "retained_watch"
        buf_watch.mkdir(parents=True)
        retained = buf_watch / "keep_orig.wav"
        retained.write_bytes(b"R" * (12 * 1024 * 1024))
        disposable = self.ram.buffer_dir / "old_disposable.wav"
        disposable.write_bytes(b"D" * (10 * 1024 * 1024))
        now = time.time()
        os.utime(retained, (now - 500, now - 500))  # Older than disposable!
        os.utime(disposable, (now - 100, now - 100))

        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        ing = WatchFolderIngester(
            buf_watch,
            pipe,
            stability_seconds=0.1,
            dispatch_to_workers=True,
            delete_after_transcribe=False,  # Retain original!
        )
        ing.scan_once(wait_for_stability=True)
        rep = self.ram.enforce_budget(dry_run=False)
        self.assertTrue(retained.is_file())
        self.assertNotIn("retained_watch", " ".join(rep.deleted_files))
        self.assertFalse(disposable.exists())

        # R5-P0-02: Atomic no-overwrite restore NEVER overwrites an already-occupied destination!
        quar = self.root / ".quar_old.wav"
        dest = self.root / "dest.wav"
        quar.write_bytes(b"OLD_GENERATION")
        dest.write_bytes(b"NEWEST_RECORDING")
        restored = _restore_without_overwrite(quar, dest)
        self.assertFalse(restored)
        self.assertEqual(dest.read_bytes(), b"NEWEST_RECORDING")
        self.assertTrue(quar.is_file())

    def test_r5_p1_01_to_p1_05_abandoned_staging_same_size_replace_snapshot_legacy_roots_and_restart_cursor(self) -> None:
        # R5-P1-01: Crashed/abandoned 'staging' reservation expires cleanly and allows reclaim
        sess = self.store.create_session(title="R5Test", channel_name="Lab", domain_pack="tech")
        f = self.root / "abandoned_001.wav"
        f.write_bytes(b"RIFF" + b"S" * 512)
        st = f.stat()
        sha = compute_file_sha256(f)
        c1 = self.store.claim_watched_file(f, st.st_size, st.st_mtime_ns, sess["session_id"], sha256=sha)
        assert c1 is not None
        self.store.enqueue_worker_task(
            session_id=sess["session_id"],
            chunk_index=0,
            segment_rel_path="queued/abandoned.wav",
            source_file_path=str(f),
            source_size_bytes=st.st_size,
            source_mtime_ns=st.st_mtime_ns,
            source_sha256=sha,
            source_claim_id=c1["claim_id"],
            initial_status="staging",
        )
        with self.store._connect() as conn:
            conn.execute("UPDATE watched_files SET claimed_at = '2020-01-01T00:00:00Z'")
            conn.execute(
                "UPDATE worker_tasks SET created_at = '2020-01-01T00:00:00Z', lease_expires_at = '2020-01-01T00:03:00Z' WHERE status = 'staging'"
            )
            conn.commit()
        c2 = self.store.claim_watched_file(f, st.st_size, st.st_mtime_ns, sess["session_id"], sha256=sha)
        self.assertIsNotNone(c2)
        self.assertNotEqual(c2["claim_id"], c1["claim_id"])

        # R5-P1-02: Equal-size + equal-mtime replacement with different SHA-256 is NOT skipped!
        w_eq = self.root / "eq_watch"
        w_eq.mkdir()
        eq_file = w_eq / "eq_000.wav"
        eq_file.write_bytes(b"RIFF" + b"1" * 256)
        st_eq = eq_file.stat()
        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        ing = WatchFolderIngester(w_eq, pipe, stability_seconds=0.1, delete_after_transcribe=False)
        self.assertEqual(len(ing.scan_once(wait_for_stability=True)), 1)
        # Replace with same length + same mtime_ns but different bytes!
        eq_file.write_bytes(b"RIFF" + b"2" * 256)
        os.utime(eq_file, ns=(st_eq.st_atime_ns, st_eq.st_mtime_ns))
        self.assertEqual(len(ing.scan_once(wait_for_stability=True)), 1)

        # R5-P1-03: Source modified between claim hash and staging copy is detected and aborted cleanly
        mut_file = self.root / "mut_001.wav"
        mut_file.write_bytes(b"RIFF" + b"M" * 256)
        mst = mut_file.stat()
        stale_sha = "0" * 64
        with self.assertRaises(RuntimeError):
            pipe.process_segment(
                sess["session_id"],
                mut_file,
                dispatch_to_workers=True,
                source_identity=(mut_file, mst.st_size, mst.st_mtime_ns, stale_sha, "clm_x"),
            )

        # R5-P1-04: Secondary legacy read root resolves existing relative file while remaining excluded from delete_roots
        r1 = self.root / "primary_root"
        r2 = self.root / "legacy_root"
        r1.mkdir()
        r2.mkdir()
        legacy_file = r2 / "queued_legacy.wav"
        legacy_file.write_bytes(b"RIFF" + b"L" * 128)
        found = ensure_existing_within_roots("queued_legacy.wav", [r1, r2])
        self.assertEqual(found, legacy_file.resolve())
        self.assertNotIn(r2.resolve(), self.coordinator.delete_roots)

        # R5-P1-05: Restarting WatchFolderIngester reconstructs cursor across pending distributed chunks!
        w_restart = self.root / "restart_watch"
        w_restart.mkdir()
        fixed_s = self.store.create_session(title="RestartCursor", channel_name="Stage", domain_pack="tech")
        pipe_d = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe_d.probe_duration = lambda _p: 10.0  # type: ignore[method-assign]
        (w_restart / "s_000.wav").write_bytes(b"RIFF" + b"A" * 256)
        (w_restart / "s_001.wav").write_bytes(b"RIFF" + b"B" * 256)
        ing_a = WatchFolderIngester(w_restart, pipe_d, stability_seconds=0.1, dispatch_to_workers=True, fixed_session_id=fixed_s["session_id"])
        r_a = ing_a.scan_once(wait_for_stability=True)
        self.assertEqual([x["task"]["time_offset_sec"] for x in r_a], [0.0, 10.0])

        # Simulate process restart with new WatchFolderIngester instance while s_000 & s_001 are STILL pending!
        (w_restart / "s_002.wav").write_bytes(b"RIFF" + b"C" * 256)
        ing_b = WatchFolderIngester(w_restart, pipe_d, stability_seconds=0.1, dispatch_to_workers=True, fixed_session_id=fixed_s["session_id"])
        r_b = ing_b.scan_once(wait_for_stability=True)
        self.assertEqual(len(r_b), 1)
        self.assertAlmostEqual(r_b[0]["task"]["time_offset_sec"], 20.0)

    def test_r6_p0_01_fallback_restore_write_error_never_unlinks_newer_recording(self) -> None:
        """Force os.link failure, replace destination during fallback copy, inject write error -> newer file survives."""
        quar = self.root / ".quar_r6.wav"
        dest = self.root / "dest_r6.wav"
        quar.write_bytes(b"OLD_GENERATION_BYTES" * 16)

        real_fdopen = os.fdopen

        class _RacingFailWriter:
            def __init__(self, fd: int) -> None:
                self._real = real_fdopen(fd, "wb")

            def __enter__(self) -> "_RacingFailWriter":
                return self

            def __exit__(self, *args: object) -> None:
                if not self._real.closed:
                    self._real.close()

            def write(self, _data: bytes) -> int:
                # Close handle first (required on Windows before pathname replacement), then replace dest with newer recording
                self._real.close()
                dest.write_bytes(b"NEWER_RECORDING_MUST_SURVIVE")
                raise OSError("Simulated disk write failure mid-restore")

        with (
            mock.patch("livescribe.security.os.link", side_effect=OSError("EXDEV")),
            mock.patch("livescribe.security.os.fdopen", side_effect=lambda fd, mode="wb": _RacingFailWriter(fd)),
        ):
            restored = _restore_without_overwrite(quar, dest)

        self.assertFalse(restored)
        self.assertTrue(dest.is_file())
        self.assertEqual(dest.read_bytes(), b"NEWER_RECORDING_MUST_SURVIVE")
        self.assertTrue(quar.is_file())
        self.assertEqual(quar.read_bytes(), b"OLD_GENERATION_BYTES" * 16)

    def test_r6_p1_01_and_p1_04_abandoned_staging_179_181_899_renewal_cleanup_and_snapshot_immunity(self) -> None:
        """Verify 179s/181s/899s timing, staging renewal, explicit file cleanup, session reconciliation, and snapshot immunity."""
        sess = self.store.create_session(title="R6Staging", channel_name="Lab", domain_pack="tech")
        self.store.attach_buffer_dir(self.ram.buffer_dir)

        # Create source file + staged final + staged snapshot on disk
        src = self.root / "r6_src.wav"
        src.write_bytes(b"RIFF" + b"S" * 512)
        st = src.stat()
        sha = compute_file_sha256(src)

        t0 = "2026-06-01T12:00:00Z"
        t_179 = "2026-06-01T12:02:59Z"
        t_181 = "2026-06-01T12:03:01Z"
        t_200 = "2026-06-01T12:03:20Z"
        t_899 = "2026-06-01T12:14:59Z"
        t_901 = "2026-06-01T12:15:01Z"

        staged_dir = self.ram.buffer_dir / "queued" / sess["session_id"]
        staged_dir.mkdir(parents=True, exist_ok=True)
        final_p = staged_dir / "tsk_r6_0000.16k.wav"
        snap_p = staged_dir / ".snap_tsk_r6.wav"
        final_p.write_bytes(b"F" * (8 * 1024 * 1024))
        snap_p.write_bytes(b"P" * (8 * 1024 * 1024))
        disposable = self.ram.buffer_dir / "old_disp.wav"
        disposable.write_bytes(b"D" * (8 * 1024 * 1024))
        old_ts = time.time() - 300
        os.utime(final_p, (old_ts, old_ts))
        os.utime(snap_p, (old_ts, old_ts))
        os.utime(disposable, (old_ts + 50, old_ts + 50))

        c1 = self.store.claim_watched_file(src, st.st_size, st.st_mtime_ns, sess["session_id"], sha256=sha, now_iso=t0)
        assert c1 is not None
        self.store.attach_claim_timeline(src, c1["claim_id"], session_id=sess["session_id"], chunk_offset_sec=12.5)
        self.store.enqueue_worker_task(
            task_id="tsk_r6",
            session_id=sess["session_id"],
            chunk_index=0,
            segment_rel_path=str(final_p.relative_to(self.ram.buffer_dir)),
            staging_snapshot_rel_path=str(snap_p.relative_to(self.ram.buffer_dir)),
            source_file_path=str(src),
            source_size_bytes=st.st_size,
            source_mtime_ns=st.st_mtime_ns,
            source_sha256=sha,
            source_claim_id=c1["claim_id"],
            initial_status="staging",
            staging_ttl_seconds=180,
            now_iso=t0,
        )

        # R6-P1-04: Both snapshot and final staged files MUST survive Pass 1 & Pass 2 budget eviction even when >5s old!
        self.ram.set_max_disk_mb(16)
        rep = self.ram.enforce_budget(dry_run=False)
        self.assertTrue(snap_p.is_file(), "Active staging snapshot must be immune to eviction")
        self.assertTrue(final_p.is_file(), "Active staging output must be immune to eviction")
        self.assertFalse(disposable.exists())
        self.assertGreater(rep.freed_bytes, 0)

        # R6-P1-01 @ 179s: Still within 180s staging lease -> reclaim blocked!
        self.assertIsNone(
            self.store.claim_watched_file(src, st.st_size, st.st_mtime_ns, sess["session_id"], sha256=sha, now_iso=t_179)
        )
        self.assertIsNotNone(self.store.get_worker_task("tsk_r6"))

        # Renewable staging lease: renewing at 179s keeps staging alive past 181s (e.g. at 200s)!
        self.assertTrue(self.store.renew_staged_worker_task("tsk_r6", staging_ttl_seconds=180, now_iso=t_179))
        self.assertIsNone(
            self.store.claim_watched_file(src, st.st_size, st.st_mtime_ns, sess["session_id"], sha256=sha, now_iso=t_200)
        )

        # Now test an UNRENEWED staging task expiring at exactly 181s -> reclaimed immediately (NOT 900s!)
        # AND both abandoned staging files are explicitly unlinked!
        src2 = self.root / "r6_src2.wav"
        src2.write_bytes(b"RIFF" + b"T" * 512)
        st2 = src2.stat()
        sha2 = compute_file_sha256(src2)
        sess2 = self.store.create_session(title="R6Reconcile", channel_name="Lab", domain_pack="tech")
        ab_final = staged_dir / "tsk_r6_ab_0000.wav"
        ab_snap = staged_dir / ".snap_tsk_r6_ab.wav"
        ab_final.write_bytes(b"X" * 1024)
        ab_snap.write_bytes(b"Y" * 1024)
        c_ab1 = self.store.claim_watched_file(src2, st2.st_size, st2.st_mtime_ns, sess2["session_id"], sha256=sha2, now_iso=t0)
        assert c_ab1 is not None
        self.store.attach_claim_timeline(src2, c_ab1["claim_id"], session_id=sess2["session_id"], chunk_offset_sec=30.0)
        self.store.enqueue_worker_task(
            task_id="tsk_r6_ab",
            session_id=sess2["session_id"],
            chunk_index=0,
            segment_rel_path=str(ab_final.relative_to(self.ram.buffer_dir)),
            staging_snapshot_rel_path=str(ab_snap.relative_to(self.ram.buffer_dir)),
            source_file_path=str(src2),
            source_size_bytes=st2.st_size,
            source_mtime_ns=st2.st_mtime_ns,
            source_sha256=sha2,
            source_claim_id=c_ab1["claim_id"],
            initial_status="staging",
            staging_ttl_seconds=180,
            now_iso=t0,
        )
        self.store.mark_capture_ended(sess2["session_id"])
        self.assertEqual(self.store.get_session(sess2["session_id"])["status"], "processing")

        # At 181s: claim_watched_file reaps abandoned staging, releases claim, reconciles session, unlinks files, and reclaims!
        c_ab2 = self.store.claim_watched_file(src2, st2.st_size, st2.st_mtime_ns, sess2["session_id"], sha256=sha2, now_iso=t_181)
        self.assertIsNotNone(c_ab2)
        self.assertNotEqual(c_ab2["claim_id"], c_ab1["claim_id"])
        self.assertAlmostEqual(c_ab2["preserved_offset_sec"], 30.0)
        self.assertIsNone(self.store.get_worker_task("tsk_r6_ab"))
        self.assertFalse(ab_final.exists(), "Abandoned staging output must be explicitly deleted")
        self.assertFalse(ab_snap.exists(), "Abandoned staging snapshot must be explicitly deleted")
        self.assertEqual(self.store.get_session(sess2["session_id"])["status"], "completed")

        # Local non-staging claim still honors 900s stale TTL at 899s and reclaims at 901s
        src3 = self.root / "r6_local_only.wav"
        src3.write_bytes(b"RIFF" + b"L" * 256)
        st3 = src3.stat()
        sha3 = compute_file_sha256(src3)
        self.assertIsNotNone(self.store.claim_watched_file(src3, st3.st_size, st3.st_mtime_ns, sess["session_id"], sha256=sha3, now_iso=t0))
        self.assertIsNone(self.store.claim_watched_file(src3, st3.st_size, st3.st_mtime_ns, sess["session_id"], sha256=sha3, now_iso=t_899))
        self.assertIsNotNone(self.store.claim_watched_file(src3, st3.st_size, st3.st_mtime_ns, sess["session_id"], sha256=sha3, now_iso=t_901))

    def test_r6_p1_02_and_p2_01_local_verified_snapshot_and_distributed_overlap_source(self) -> None:
        """Local transcription uses verified private snapshot for both ASR & overlap tail; distributed tail uses snapshot."""
        sess = self.store.create_session(title="R6Snap", channel_name="Stage", domain_pack="tech")
        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())

        # Case A (R6-P1-02): Replacement between claim hash and local snapshot is rejected before ASR/commit!
        f_local = self.root / "local_gen.wav"
        f_local.write_bytes(b"RIFF" + b"A" * 256)
        st_a = f_local.stat()
        sha_a = compute_file_sha256(f_local)
        claim = self.store.claim_watched_file(f_local, st_a.st_size, st_a.st_mtime_ns, sess["session_id"], sha256=sha_a)
        assert claim is not None
        # Mutate in-place before process_segment runs
        f_local.write_bytes(b"RIFF" + b"B" * 256)
        os.utime(f_local, ns=(st_a.st_atime_ns, st_a.st_mtime_ns))
        with self.assertRaises(RuntimeError):
            pipe.process_segment(
                sess["session_id"],
                f_local,
                dispatch_to_workers=False,
                source_identity=(f_local, st_a.st_size, st_a.st_mtime_ns, sha_a, claim["claim_id"]),
            )
        self.assertEqual(len(self.store.get_segments(sess["session_id"])), 0)

        # Case B (R6-P1-02): Replacement AFTER snapshot is copied -> ASR & overlap tail read snapshot, newer original survives!
        f_local2 = self.root / "local_gen2.wav"
        f_local2.write_bytes(b"RIFF" + b"C" * 256)
        st_c = f_local2.stat()
        sha_c = compute_file_sha256(f_local2)
        claim2 = self.store.claim_watched_file(f_local2, st_c.st_size, st_c.st_mtime_ns, sess["session_id"], sha256=sha_c)
        assert claim2 is not None
        seen_decode_paths: list[Path] = []
        seen_tail_sources: list[tuple[Path, float]] = []

        def _fake_prepare(seg: Path, prev: Path | None, work: Path, **kw: object) -> tuple[Path, float, float]:
            seen_decode_paths.append(seg)
            # Mutate the original while ASR is running!
            f_local2.write_bytes(b"RIFF" + b"D" * 300)
            return seg, 0.0, 10.0

        def _capture_tail(src_media: Path, sid: str, dur: float) -> Path | None:
            seen_tail_sources.append((src_media, dur))
            return None

        pipe.prepare_wav_with_overlap = _fake_prepare  # type: ignore[method-assign]
        pipe._save_overlap_tail = _capture_tail  # type: ignore[method-assign]
        pipe.process_segment(
            sess["session_id"],
            f_local2,
            cleanup_source=True,
            allowed_external_roots=[self.root],
            dispatch_to_workers=False,
            source_identity=(f_local2, st_c.st_size, st_c.st_mtime_ns, sha_c, claim2["claim_id"]),
        )
        self.assertEqual(len(seen_decode_paths), 1)
        self.assertNotEqual(seen_decode_paths[0].resolve(), f_local2.resolve())
        self.assertEqual(len(seen_tail_sources), 1)
        self.assertNotEqual(seen_tail_sources[0][0].resolve(), f_local2.resolve())
        self.assertEqual(f_local2.read_bytes(), b"RIFF" + b"D" * 300, "Newer original must not be deleted")

        # Case C (R6-P2-01): Distributed overlap conversion extracts tail from un-concatenated snapshot (not concat target)
        sess_d = self.store.create_session(title="R6DistTail", channel_name="Stage", domain_pack="tech")
        cfg_overlap = AppConfig.from_env(data_dir=self.root / "data_ov", overlap_seconds=8.0)
        pipe_d = TranscriptionPipeline(self.store, self.ram, self.glossary, cfg_overlap, asr_adapter=MockASRAdapter())
        tail_cache = pipe_d._tail_cache_path(sess_d["session_id"])
        tail_cache.write_bytes(b"RIFF" + b"O" * 128)
        f_dist = self.root / "dist_chunk.wav"
        f_dist.write_bytes(b"RIFF" + b"Z" * 256)
        dist_tail_calls: list[tuple[str, float]] = []

        def _fake_dist_prepare(seg: Path, prev: Path | None, work: Path, **kw: object) -> tuple[Path, float, float]:
            out = work / str(kw.get("output_name") or "out.16k.wav")
            out.write_bytes(b"CONCAT_WITH_OVERLAP")
            return out, 8.0, 180.0

        pipe_d.prepare_wav_with_overlap = _fake_dist_prepare  # type: ignore[method-assign]
        pipe_d._save_overlap_tail = lambda src_m, sid, dur: dist_tail_calls.append((src_m.name, dur)) or None  # type: ignore[method-assign]
        with mock.patch("livescribe.pipeline.shutil.which", return_value="ffmpeg"):
            pipe_d.process_segment(sess_d["session_id"], f_dist, dispatch_to_workers=True)
        self.assertEqual(len(dist_tail_calls), 1)
        self.assertTrue(dist_tail_calls[0][0].startswith(".snap_"), f"Expected snapshot tail source, got {dist_tail_calls[0]}")
        self.assertAlmostEqual(dist_tail_calls[0][1], 180.0)

    def test_r6_p1_03_monotonic_session_media_cursor_across_silent_chunks_and_replacements(self) -> None:
        """Silent chunk commits advance monotonic session media_cursor_sec atomically and NEVER regress on replacement."""
        sess = self.store.create_session(title="SilentCursor", channel_name="Stage", domain_pack="tech")
        sid = sess["session_id"]
        f = self.root / "silent_000.wav"
        f.write_bytes(b"RIFF" + b"0" * 256)
        st1 = f.stat()
        sha1 = compute_file_sha256(f)

        c1 = self.store.claim_watched_file(f, st1.st_size, st1.st_mtime_ns, sid, sha256=sha1)
        assert c1 is not None
        # Commit an EMPTY (silent) ASR batch WITHOUT calling attach_claim_timeline afterward
        self.store.add_segments_batch(
            sid,
            [],
            chunk_index=0,
            watch_completion=(f, st1.st_size, st1.st_mtime_ns, c1["claim_id"]),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        self.assertAlmostEqual(self.store.get_session_timeline_cursor(sid), 10.0)

        # Now claim a replacement generation at the EXACT SAME file_path (overwriting the single watched_files row!)
        f.write_bytes(b"RIFF" + b"9" * 300)
        st2 = f.stat()
        sha2 = compute_file_sha256(f)
        c2 = self.store.claim_watched_file(f, st2.st_size, st2.st_mtime_ns, sid, sha256=sha2)
        assert c2 is not None
        # Cursor MUST NEVER regress from 10.0s to 0.0s!
        self.assertAlmostEqual(self.store.get_session_timeline_cursor(sid), 10.0)

        # Distributed silent chunk completion also advances monotonic media_cursor_sec atomically!
        task = self.store.enqueue_worker_task(
            session_id=sid,
            chunk_index=1,
            segment_rel_path="queued/silent_dist.wav",
            duration_sec=15.0,
            time_offset_sec=10.0,
            initial_status="pending",
        )
        self.store.upsert_worker(
            worker_id="w_silent",
            display_name="W",
            gpu_class="CPU",
            gpu_score=50,
            max_concurrency=1,
            asr_backend="mock",
            platform="test",
            token_hash="h",
        )
        leased = self.store.lease_next_task("w_silent")
        assert leased is not None and leased["task_id"] == task["task_id"]
        self.store.complete_worker_task_atomic(
            task["task_id"],
            worker_id="w_silent",
            segments=[],
            lease_token=leased["lease_token"],
        )
        self.assertAlmostEqual(self.store.get_session_timeline_cursor(sid), 25.0)
        self.assertAlmostEqual(self.store.get_session(sid)["media_cursor_sec"], 25.0)

    def test_r7_p0_01_cross_process_local_claim_and_quarantine_protection(self) -> None:
        """A second RamBufferGuard cannot evict a live local claiming source or recovery quarantine file."""
        import sqlite3
        from livescribe.workers import bind_cross_process_buffer_protection

        sess = self.store.create_session(title="R7CrossProc", channel_name="Stage", domain_pack="tech")
        # Independent guard simulating a second OS process sharing buffer_dir & SQLite
        ram2 = RamBufferGuard(buffer_dir=self.ram.buffer_dir, max_disk_mb=16, auto_cleanup=True)
        bind_cross_process_buffer_protection(self.store, ram2)

        live_src = self.ram.buffer_dir / "live_local_000.wav"
        live_src.write_bytes(b"RIFF" + b"L" * (18 * 1024 * 1024))
        quar_file = self.ram.buffer_dir / ".livescribe_del_0123456789abcdef_clip.wav"
        quar_file.write_bytes(b"RIFF" + b"Q" * (18 * 1024 * 1024))
        old_ts = time.time() - 300
        os.utime(live_src, (old_ts, old_ts))
        os.utime(quar_file, (old_ts, old_ts))

        st = live_src.stat()
        sha = compute_file_sha256(live_src)
        claim = self.store.claim_watched_file(
            live_src,
            st.st_size,
            st.st_mtime_ns,
            sess["session_id"],
            sha256=sha,
            retain_original=False,  # Simulates `record` delete_after_transcribe=True
        )
        assert claim is not None

        # Run a failing local ASR while second-process ram2 enforces budget concurrently mid-ASR!
        eviction_reports: list[list[str]] = []

        class _EvictingFailingASR:
            name = "failing_evict"
            model_name = "m"

            def transcribe(self, audio_path: Path, *, language: str = "auto", initial_prompt: str = "") -> ASRResult:
                rep = ram2.enforce_budget(dry_run=False)
                eviction_reports.append(list(rep.deleted_files))
                raise RuntimeError("Simulated local ASR crash")

        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=_EvictingFailingASR())
        pipe.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            pipe.process_segment(
                sess["session_id"],
                live_src,
                cleanup_source=True,
                dispatch_to_workers=False,
                source_identity=(live_src, st.st_size, st.st_mtime_ns, sha, claim["claim_id"]),
            )
        self.assertEqual(eviction_reports, [[]])
        self.assertTrue(live_src.is_file(), "Live local claiming source MUST survive cross-process eviction")
        self.assertTrue(quar_file.is_file(), "Recovery quarantine file MUST survive ordinary budget eviction")
        # Dry-run also never selects quarantine file
        dry_rep = ram2.enforce_budget(dry_run=True)
        self.assertNotIn(quar_file.name, dry_rep.deleted_files)

        # Verify claim expiry IS respected when a non-retained claim goes stale (>900s)
        with self.store._connect() as conn:
            conn.execute("UPDATE watched_files SET claimed_at = '2020-01-01T00:00:00Z' WHERE file_path = ?", (str(live_src.resolve()),))
            conn.commit()
        rep_stale = ram2.enforce_budget(dry_run=False)
        self.assertIn(live_src.name, rep_stale.deleted_files)
        self.assertTrue(quar_file.is_file(), "Quarantine file remains preserved even after stale source eviction")

    def test_r7_p1_01_single_snapshot_prevents_staging_promotion_eviction_race(self) -> None:
        """Protection lookup uses a single SQLite WAL snapshot so staging->pending promotion cannot cause untracked Pass-1 deletion."""
        from livescribe.workers import bind_cross_process_buffer_protection

        sess = self.store.create_session(title="R7SnapRace", channel_name="Stage", domain_pack="tech")
        ram2 = RamBufferGuard(buffer_dir=self.ram.buffer_dir, max_disk_mb=16, auto_cleanup=True)
        bind_cross_process_buffer_protection(self.store, ram2)

        staged_dir = self.ram.buffer_dir / "queued" / sess["session_id"]
        staged_dir.mkdir(parents=True, exist_ok=True)
        staged_file = staged_dir / "tsk_race_0000.wav"
        staged_file.write_bytes(b"R" * (18 * 1024 * 1024))
        old_ts = time.time() - 300
        os.utime(staged_file, (old_ts, old_ts))
        rel = str(staged_file.relative_to(self.ram.buffer_dir))

        self.store.enqueue_worker_task(
            task_id="tsk_race",
            session_id=sess["session_id"],
            chunk_index=0,
            segment_rel_path=rel,
            initial_status="staging",
        )

        # Wrap buffer_protection_snapshot to count calls and promote staging->pending immediately after the single snapshot!
        real_snapshot = self.store.buffer_protection_snapshot
        call_count = 0

        def _counting_promoting_snapshot(**kw: object) -> dict[str, list[str]]:
            nonlocal call_count
            call_count += 1
            snap = real_snapshot(**kw)  # type: ignore[arg-type]
            # Promote right after snapshot read: task was immutable in this snapshot so Pass 1 MUST NOT delete it!
            if call_count == 1:
                self.store.publish_staged_worker_task("tsk_race", duration_sec=10.0, overlap_sec=0.0)
            return snap

        with mock.patch.object(self.store, "buffer_protection_snapshot", side_effect=_counting_promoting_snapshot):
            rep1 = ram2.enforce_budget(dry_run=False)
        self.assertEqual(call_count, 1, "enforce_budget must query protection state in ONE atomic snapshot call")
        self.assertTrue(staged_file.is_file(), "Staged file seen in snapshot MUST NOT be deleted in Pass 1")
        self.assertEqual(self.store.get_worker_task("tsk_race")["status"], "pending")
        self.assertEqual(rep1.deleted_files, [])

        # On the next budget pass (task is now pending in the snapshot), Pass 2 emergency eviction MUST mark task failed!
        rep2 = ram2.enforce_budget(dry_run=False)
        self.assertEqual(len(rep2.deleted_files), 1)
        self.assertEqual(self.store.get_worker_task("tsk_race")["status"], "failed")

    def test_r7_p1_02_previous_schema_migration_backfills_silent_media_cursor(self) -> None:
        """Upgrading a pre-media_cursor_sec database preserves silent-chunk cursor even after same-path replacement."""
        import contextlib
        import sqlite3

        legacy_db = self.root / "legacy_upgrade.sqlite3"
        f_path = str((self.root / "legacy_silent.wav").resolve())
        with contextlib.closing(sqlite3.connect(str(legacy_db))) as conn:
            conn.executescript(
                """
                CREATE TABLE sessions (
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
                    correction_count INTEGER NOT NULL DEFAULT 0,
                    cleaned_bytes INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE watched_files (
                    file_path TEXT PRIMARY KEY,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    sha256 TEXT NOT NULL DEFAULT '',
                    session_id TEXT NOT NULL DEFAULT '',
                    claim_id TEXT NOT NULL DEFAULT '',
                    chunk_offset_sec REAL,
                    chunk_duration_sec REAL NOT NULL DEFAULT 0.0,
                    retain_original INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'completed',
                    claimed_at TEXT NOT NULL DEFAULT '',
                    processed_at TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE worker_tasks (
                    task_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    segment_rel_path TEXT NOT NULL,
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    time_offset_sec REAL NOT NULL DEFAULT 0.0,
                    overlap_sec REAL NOT NULL DEFAULT 0.0,
                    domain_pack TEXT NOT NULL DEFAULT 'tech',
                    priority INTEGER NOT NULL DEFAULT 100,
                    status TEXT NOT NULL DEFAULT 'completed',
                    assigned_worker_id TEXT,
                    lease_token TEXT NOT NULL DEFAULT '',
                    lease_expires_at TEXT,
                    source_file_path TEXT NOT NULL DEFAULT '',
                    source_size_bytes INTEGER NOT NULL DEFAULT 0,
                    source_mtime_ns INTEGER NOT NULL DEFAULT 0,
                    source_sha256 TEXT NOT NULL DEFAULT '',
                    source_claim_id TEXT NOT NULL DEFAULT '',
                    delete_original_on_complete INTEGER NOT NULL DEFAULT 0,
                    progress INTEGER NOT NULL DEFAULT 100,
                    attempts INTEGER NOT NULL DEFAULT 1,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    error_message TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT INTO sessions (session_id, title, channel_name, created_at, updated_at, total_duration_sec) VALUES ('ses_old_wf', 'OldWF', 'Ch', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 0.0)"
            )
            conn.execute(
                "INSERT INTO watched_files (file_path, size_bytes, mtime_ns, sha256, session_id, chunk_offset_sec, chunk_duration_sec, status) VALUES (?, 100, 1000, 'sha1', 'ses_old_wf', 0.0, 10.0, 'completed')",
                (f_path,),
            )
            conn.execute(
                "INSERT INTO sessions (session_id, title, channel_name, created_at, updated_at, total_duration_sec) VALUES ('ses_old_wt', 'OldWT', 'Ch', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 0.0)"
            )
            conn.execute(
                "INSERT INTO worker_tasks (task_id, session_id, segment_rel_path, duration_sec, time_offset_sec, status, created_at, updated_at) VALUES ('tsk_old', 'ses_old_wt', 'q.wav', 15.0, 0.0, 'completed', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
            conn.commit()

        migrated = LiveScribeStore(legacy_db)
        self.assertAlmostEqual(migrated.get_session_timeline_cursor("ses_old_wf"), 10.0)
        self.assertAlmostEqual(migrated.get_session_timeline_cursor("ses_old_wt"), 15.0)
        self.assertAlmostEqual(migrated.get_session("ses_old_wf")["media_cursor_sec"], 10.0)

        # Claim a replacement generation at the exact same path -> cursor MUST NOT regress to 0.0!
        c_rep = migrated.claim_watched_file(Path(f_path), 200, 2000, "ses_old_wf", sha256="sha2")
        self.assertIsNotNone(c_rep)
        self.assertAlmostEqual(migrated.get_session_timeline_cursor("ses_old_wf"), 10.0)

    def test_r7_p1_03_and_p2_01_internal_work_dir_excluded_from_watchers_and_early_return_cleanup(self) -> None:
        """Concurrent watchers never ingest .work snapshots/WAVs, and rejected claims still clean abandoned staging files."""
        # R7-P1-03: Two concurrent watchers pointed directly at buffer_dir while local ASR is paused mid-work
        src = self.ram.buffer_dir / "rec_000.wav"
        src.write_bytes(b"RIFF" + b"M" * 512)

        asr_entered = threading.Event()
        asr_release = threading.Event()

        class _PausedASR:
            name = "paused_mock"
            model_name = "m"

            def transcribe(self, audio_path: Path, *, language: str = "auto", initial_prompt: str = "") -> ASRResult:
                asr_entered.set()
                asr_release.wait(timeout=5.0)
                return ASRResult(
                    segments=[ASRSegment(start=0.0, end=2.0, text="clean paused result")],
                    backend="paused_mock",
                    model="m",
                )

        pipe1 = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=_PausedASR())
        pipe1.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        pipe2 = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe2.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]

        ing1 = WatchFolderIngester(self.ram.buffer_dir, pipe1, stability_seconds=0.1, delete_after_transcribe=False)
        ing2 = WatchFolderIngester(self.ram.buffer_dir, pipe2, stability_seconds=0.1, delete_after_transcribe=False)

        ing1_results: list[list[dict[str, object]]] = []
        t1 = threading.Thread(target=lambda: ing1_results.append(ing1.scan_once(wait_for_stability=True)), daemon=True)
        t1.start()
        self.assertTrue(asr_entered.wait(timeout=5.0), "First watcher must reach paused ASR with .work snapshot on disk")

        # Confirm .work snapshot actually exists inside buffer_dir right now
        work_wavs = list((self.ram.buffer_dir / ".work").rglob("*.wav"))
        self.assertGreaterEqual(len(work_wavs), 1)

        # Second concurrent watcher scans the exact same directory twice -> MUST NOT discover or claim .work/*
        ing2_res_a = ing2.scan_once(wait_for_stability=True)
        ing2_res_b = ing2.scan_once(wait_for_stability=True)
        self.assertEqual(ing2_res_a, [])
        self.assertEqual(ing2_res_b, [])

        asr_release.set()
        t1.join(timeout=5.0)
        self.assertEqual(len(ing1_results), 1)
        self.assertEqual(len(ing1_results[0]), 1)

        # R7-P2-01: Rejected early-return claim_watched_file() still deterministically cleans reaped abandoned staging files!
        self.store.attach_buffer_dir(self.ram.buffer_dir)
        sess_e = self.store.create_session(title="R7EarlyClean", channel_name="Lab", domain_pack="tech")
        staged_dir = self.ram.buffer_dir / "queued" / sess_e["session_id"]
        staged_dir.mkdir(parents=True, exist_ok=True)
        ab_f = staged_dir / "tsk_early_0000.wav"
        ab_s = staged_dir / ".snap_tsk_early.wav"
        ab_f.write_bytes(b"E" * 256)
        ab_s.write_bytes(b"S" * 256)
        self.store.enqueue_worker_task(
            task_id="tsk_early",
            session_id=sess_e["session_id"],
            chunk_index=0,
            segment_rel_path=str(ab_f.relative_to(self.ram.buffer_dir)),
            staging_snapshot_rel_path=str(ab_s.relative_to(self.ram.buffer_dir)),
            initial_status="staging",
            staging_ttl_seconds=180,
            now_iso="2026-06-01T12:00:00Z",
        )
        # Call claim_watched_file on ALREADY-COMPLETED `src` at t0+181s -> returns None, MUST STILL unlink ab_f & ab_s!
        st_done = src.stat()
        sha_done = compute_file_sha256(src)
        rejected = self.store.claim_watched_file(
            src,
            st_done.st_size,
            st_done.st_mtime_ns,
            sess_e["session_id"],
            sha256=sha_done,
            now_iso="2026-06-01T12:03:01Z",
        )
        self.assertIsNone(rejected)
        self.assertFalse(ab_f.exists(), "Abandoned staging output must be deleted even on rejected claim")
        self.assertFalse(ab_s.exists(), "Abandoned staging snapshot must be deleted even on rejected claim")

    def test_r8_p0_01_unsealed_recording_survives_extended_stall_across_independent_guard(self) -> None:
        """An unsealed FFmpeg recording survives an extended stall under cap pressure across an independent guard, and expires on abandonment."""
        from livescribe.pipeline import StreamCaptureWorker
        from livescribe.workers import bind_cross_process_buffer_protection

        sess = self.store.create_session(title="R8RecLease", channel_name="Stage", domain_pack="tech")
        ram2 = RamBufferGuard(buffer_dir=self.ram.buffer_dir, max_disk_mb=16, auto_cleanup=True)
        bind_cross_process_buffer_protection(self.store, ram2)

        recorder = StreamCaptureWorker(
            stream_url="https://stream.example.org/live/r8.m3u8",
            channel_name="Stage",
            session_id=sess["session_id"],
            ram_buffer=self.ram,
            config=self.config,
            store=self.store,
        )
        lid = recorder.acquire_recording_lease()
        self.assertIsNotNone(lid)
        try:
            # Simulate segment 000 already sealed, while segment 001 is unsealed and stalled for 60s (> 5s grace!)
            sealed_seg = recorder.output_dir / "stage_000.wav"
            unsealed_seg = recorder.output_dir / "stage_001.wav"
            sealed_seg.write_bytes(b"RIFF" + b"0" * (10 * 1024 * 1024))
            unsealed_seg.write_bytes(b"RIFF" + b"1" * (18 * 1024 * 1024))
            recorder.segment_list_path.write_text("stage_000.wav\n", encoding="utf-8")
            old_ts = time.time() - 60
            os.utime(sealed_seg, (old_ts - 30, old_ts - 30))
            os.utime(unsealed_seg, (old_ts, old_ts))

            dry_rep = ram2.enforce_budget(dry_run=True)
            self.assertNotIn(str(unsealed_seg.relative_to(self.ram.buffer_dir)), dry_rep.deleted_files)

            rep = ram2.enforce_budget(dry_run=False)
            self.assertTrue(unsealed_seg.is_file(), "Unsealed stalled recording MUST survive independent guard eviction")
            self.assertNotIn(str(unsealed_seg.relative_to(self.ram.buffer_dir)), rep.deleted_files)
            self.assertFalse(sealed_seg.exists(), "Old unclaimed sealed file may be evicted under budget pressure")
        finally:
            recorder.release_recording_lease()

        # Verify expired recording lease fails CLOSED until explicit administrative recovery confirms writer exited (R14-P0-01)
        lid2 = self.store.register_recording_lease(
            session_id=sess["session_id"],
            output_dir_rel=str(recorder.output_dir.relative_to(self.ram.buffer_dir)),
            segment_list_rel=str(recorder.segment_list_path.relative_to(self.ram.buffer_dir)),
            ttl_seconds=60,
            now_iso="2020-01-01T00:00:00Z",
        )
        self.assertTrue(lid2)
        rep_still_protected = ram2.enforce_budget(dry_run=False)
        self.assertTrue(unsealed_seg.is_file(), "Expired recording lease must fail closed until explicit recovery")
        self.assertNotIn(str(unsealed_seg.relative_to(self.ram.buffer_dir)), rep_still_protected.deleted_files)

        # After explicit administrative recovery confirming writer exited, reclamation succeeds cleanly
        cleared = self.store.release_expired_recording_leases(confirm_writer_exited=True)
        self.assertGreaterEqual(cleared, 1)
        rep_after_exp = ram2.enforce_budget(dry_run=False)
        self.assertFalse(unsealed_seg.exists(), "Explicitly recovered abandoned recording lease must allow reclamation")
        self.assertIn(str(unsealed_seg.relative_to(self.ram.buffer_dir)), rep_after_exp.deleted_files)

    def test_r8_p0_02_retained_claim_committed_after_snapshot_prevents_eviction(self) -> None:
        """A retained claim committed between initial protection lookup and eviction MUST abort deletion via serialized BEGIN IMMEDIATE."""
        from livescribe.workers import bind_cross_process_buffer_protection

        sess = self.store.create_session(title="R8SerialEvict", channel_name="Stage", domain_pack="tech")
        ram2 = RamBufferGuard(buffer_dir=self.ram.buffer_dir, max_disk_mb=16, auto_cleanup=True)
        bind_cross_process_buffer_protection(self.store, ram2)

        race_orig = self.ram.buffer_dir / "race_retained.wav"
        race_orig.write_bytes(b"RIFF" + b"R" * (18 * 1024 * 1024))
        old_ts = time.time() - 300
        os.utime(race_orig, (old_ts, old_ts))
        st = race_orig.stat()
        sha = compute_file_sha256(race_orig)

        real_snapshot = self.store.buffer_protection_snapshot
        raced_committed = False

        def _racy_snapshot(**kw: object) -> dict[str, object]:
            nonlocal raced_committed
            # Return the empty protection snapshot BEFORE Process A commits its retained claim!
            snap = real_snapshot(**kw)  # type: ignore[arg-type]
            if not raced_committed:
                raced_committed = True
                # Process A now commits retain_original=True AFTER Guard B already read its snapshot!
                c = self.store.claim_watched_file(
                    race_orig,
                    st.st_size,
                    st.st_mtime_ns,
                    sess["session_id"],
                    sha256=sha,
                    retain_original=True,
                )
                assert c is not None
            return snap

        with mock.patch.object(self.store, "buffer_protection_snapshot", side_effect=_racy_snapshot):
            rep = ram2.enforce_budget(dry_run=False)

        self.assertTrue(raced_committed)
        self.assertTrue(race_orig.is_file(), "Newly committed retained original MUST NOT be deleted using stale snapshot")
        self.assertEqual(rep.deleted_files, [])
        self.assertGreaterEqual(rep.preserved_files, 1)

    def test_r8_p1_01_concurrent_direct_transcriptions_have_independent_leases(self) -> None:
        """Two direct transcriptions sharing one buffered source hold independent leases; exiting #1 keeps #2 protected."""
        from livescribe.workers import bind_cross_process_buffer_protection

        sess = self.store.create_session(title="R8DirectLeases", channel_name="Stage", domain_pack="tech")
        ram2 = RamBufferGuard(buffer_dir=self.ram.buffer_dir, max_disk_mb=16, auto_cleanup=True)
        bind_cross_process_buffer_protection(self.store, ram2)

        shared = self.ram.buffer_dir / "shared_direct.wav"
        shared.write_bytes(b"RIFF" + b"S" * (18 * 1024 * 1024))
        old_ts = time.time() - 300
        os.utime(shared, (old_ts, old_ts))

        second_entered = threading.Event()
        second_release = threading.Event()

        class _PausedDirectASR:
            name = "paused_direct"
            model_name = "m"

            def transcribe(self, audio_path: Path, *, language: str = "auto", initial_prompt: str = "") -> ASRResult:
                second_entered.set()
                second_release.wait(timeout=5.0)
                return ASRResult(
                    segments=[ASRSegment(start=0.0, end=2.0, text="second ok")],
                    backend="paused_direct",
                    model="m",
                )

        # Direct pipeline #2 (long-running, paused mid-ASR) and pipeline #1 (quick finish/exit)
        pipe2 = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=_PausedDirectASR())
        pipe2.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 5.0)  # type: ignore[method-assign]
        pipe1 = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe1.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 5.0)  # type: ignore[method-assign]

        t2_errors: list[Exception] = []

        def _run_second() -> None:
            try:
                pipe2.process_segment(sess["session_id"], shared, cleanup_source=False, source_identity=None)
            except Exception as exc:
                t2_errors.append(exc)

        t2 = threading.Thread(target=_run_second, daemon=True)
        t2.start()
        self.assertTrue(second_entered.wait(timeout=5.0))

        # Now direct transcription #1 runs on the SAME buffered source and exits (unregistering its own lease only!)
        pipe1.process_segment(sess["session_id"], shared, cleanup_source=False, source_identity=None)

        # Independent guard runs right after #1 exits while #2 is STILL running -> shared MUST stay protected!
        rep_mid = ram2.enforce_budget(dry_run=False)
        self.assertTrue(shared.is_file(), "Second direct transcription MUST remain protected after first exits")
        self.assertNotIn(shared.name, rep_mid.deleted_files)

        # Release #2; once both leases exit, normal budget cap can reclaim shared
        second_release.set()
        t2.join(timeout=5.0)
        self.assertEqual(t2_errors, [])
        rep_after = ram2.enforce_budget(dry_run=False)
        self.assertFalse(shared.exists(), "Source should be reclaimable after all direct leases exit")
        self.assertIn(shared.name, rep_after.deleted_files)

    def test_r9_p0_01_independent_watcher_blocked_from_unsealed_recording_while_authorized_final_handoff_succeeds(self) -> None:
        """Independent watchers cannot claim, transcribe, dispatch, or delete an actively leased unsealed recording."""
        from livescribe.pipeline import StreamCaptureWorker

        sess = self.store.create_session(title="R9RecGuard", channel_name="Stage", domain_pack="tech")
        recorder = StreamCaptureWorker(
            stream_url="https://stream.example.org/live/r9.m3u8",
            channel_name="Stage",
            session_id=sess["session_id"],
            ram_buffer=self.ram,
            config=self.config,
            store=self.store,
        )
        lid = recorder.acquire_recording_lease()
        self.assertIsNotNone(lid)
        try:
            unsealed = recorder.output_dir / "stage_001.wav"
            unsealed.write_bytes(b"RIFF" + b"U" * 1024)
            # Independent ordinary watchers (local + distributed, delete_after_transcribe=True!) scan shared buffer_dir
            pipe_local = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
            pipe_local.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
            ing_local = WatchFolderIngester(self.ram.buffer_dir, pipe_local, stability_seconds=0.1, delete_after_transcribe=True)
            ing_dist = WatchFolderIngester(
                self.ram.buffer_dir,
                pipe_local,
                stability_seconds=0.1,
                dispatch_to_workers=True,
                delete_after_transcribe=True,
            )

            self.assertEqual(ing_local.scan_once(wait_for_stability=True), [])
            self.assertEqual(ing_dist.scan_once(wait_for_stability=True), [])
            self.assertTrue(unsealed.is_file(), "Unsealed active recording must NOT be deleted by independent watcher")
            self.assertEqual(len(self.store.get_segments(sess["session_id"])), 0)
            self.assertEqual(len(self.store.list_worker_tasks()), 0)

            # Even direct generation-matched deletion without lease authorization is rejected!
            st_u = unsealed.stat()
            freed, reason = self.store.delete_file_if_unprotected_serialized(
                unsealed,
                allowed_roots=[self.ram.buffer_dir],
                buffer_dir=self.ram.buffer_dir,
                expected_generation=(st_u.st_size, st_u.st_mtime_ns, compute_file_sha256(unsealed)),
            )
            self.assertEqual(freed, 0)
            self.assertEqual(reason, "immutable_recording_lease")
            self.assertTrue(unsealed.is_file())

            # Authorized final unlisted ingestion by the recorder's own ingester succeeds cleanly!
            ing_owner = WatchFolderIngester(
                recorder.output_dir,
                pipe_local,
                stability_seconds=0.1,
                delete_after_transcribe=True,
                fixed_session_id=sess["session_id"],
                segment_list_path=recorder.segment_list_path,
                recording_lease_provider=lambda: recorder.recording_lease_id,
                can_ingest_unlisted=lambda: recorder.process_exited,
            )
            final_res = ing_owner.scan_once(wait_for_stability=True, include_unlisted=True)
            self.assertEqual(len(final_res), 1)
            self.assertGreater(len(self.store.get_segments(sess["session_id"])), 0)
            self.assertFalse(unsealed.exists(), "Authorized final handoff should clean up after commit")
        finally:
            recorder.release_recording_lease()

    def test_r9_p1_01_recording_heartbeat_retries_transient_errors_and_stops_safely_on_persistent_loss(self) -> None:
        """Transient renewal exceptions retry with backoff past original TTL; persistent failure stops capture safely."""
        from livescribe.pipeline import StreamCaptureWorker

        # Part A: Transient failure recovers via retry even as controlled clock advances past initial TTL
        sess_a = self.store.create_session(title="R9HbRetry", channel_name="Stage", domain_pack="tech")
        clock_now = [1000.0]
        recorder_a = StreamCaptureWorker(
            stream_url="https://stream.example.org/live/r9a.m3u8",
            channel_name="Stage",
            session_id=sess_a["session_id"],
            ram_buffer=self.ram,
            config=self.config,
            store=self.store,
            lease_ttl_seconds=30,
            lease_renew_interval=0.02,
            lease_retry_backoff=0.01,
            terminate_timeout=0.05,
            kill_wait_timeout=0.05,
            clock=lambda: clock_now[0],
        )

        attempts = {"n": 0}
        recovered = threading.Event()
        real_renew = self.store.renew_recording_lease

        def _transient_renew(
            lid: str,
            *,
            ttl_seconds: int = 120,
            now_iso: str | None = None,
            timeout_seconds: float | None = None,
            deadline_monotonic: float | None = None,
            clock: object = None,
        ) -> bool:
            attempts["n"] += 1
            if attempts["n"] <= 2:
                clock_now[0] += 4.0
                raise RuntimeError("transient sqlite busy")
            # Advance controlled time within each renewal budget across original 30s TTL!
            clock_now[0] += 4.0
            ok = real_renew(
                lid,
                ttl_seconds=ttl_seconds,
                now_iso=now_iso,
                timeout_seconds=timeout_seconds,
                deadline_monotonic=deadline_monotonic,
                clock=clock,
            )
            if clock_now[0] > 1032.0:
                recovered.set()
            return ok

        try:
            with mock.patch.object(self.store, "renew_recording_lease", side_effect=_transient_renew):
                recorder_a.acquire_recording_lease()
                self.assertTrue(recovered.wait(timeout=3.0), "Heartbeat should retry and keep renewing past original TTL")
            self.assertFalse(recorder_a.lease_lost)
            self.assertGreater(clock_now[0], 1030.0)
            self.assertGreater(recorder_a.last_lease_renewed_at, 1030.0)
        finally:
            recorder_a.release_recording_lease()

        # Part B: Persistent renewal failure stops capture safely before unprotected exposure
        sess_b = self.store.create_session(title="R9HbFail", channel_name="Stage", domain_pack="tech")
        clock_b = [2000.0]

        class _FakeProc:
            def __init__(self) -> None:
                self.terminated = False

            def poll(self) -> int | None:
                return -15 if self.terminated else None

            def terminate(self) -> None:
                self.terminated = True

            def wait(self, timeout: float | None = None) -> int:
                return -15

        fake_proc = _FakeProc()
        recorder_b = StreamCaptureWorker(
            stream_url="https://stream.example.org/live/r9b.m3u8",
            channel_name="Stage",
            session_id=sess_b["session_id"],
            ram_buffer=self.ram,
            config=self.config,
            store=self.store,
            lease_ttl_seconds=30,
            lease_renew_interval=0.01,
            lease_retry_backoff=0.01,
            terminate_timeout=0.05,
            kill_wait_timeout=0.05,
            clock=lambda: clock_b[0],
        )
        recorder_b._proc = fake_proc  # type: ignore[assignment]

        def _always_fail(
            _lid: str,
            *,
            ttl_seconds: int = 120,
            now_iso: str | None = None,
            timeout_seconds: float | None = None,
            deadline_monotonic: float | None = None,
            clock: object = None,
        ) -> bool:
            clock_b[0] += 15.0
            raise RuntimeError("persistent db error token=secret_xyz")

        try:
            with mock.patch.object(self.store, "renew_recording_lease", side_effect=_always_fail):
                recorder_b.acquire_recording_lease()
                self.assertTrue(recorder_b._lease_lost.wait(timeout=3.0), "Persistent renewal failure must set lease_lost")
            self.assertTrue(fake_proc.terminated, "FFmpeg capture must be terminated when lease protection cannot be maintained")
            self.assertFalse(recorder_b.is_running())
            self.assertNotIn("secret_xyz", recorder_b.lease_error)
        finally:
            recorder_b.release_recording_lease()

    def test_r9_p1_02_post_transcription_cleanup_respects_other_active_direct_lease(self) -> None:
        """Operation #1 with cleanup_source=True MUST NOT delete shared buffered source while Operation #2 holds a lease before snapshot copy."""
        sess = self.store.create_session(title="R9CleanupLease", channel_name="Stage", domain_pack="tech")
        shared = self.ram.buffer_dir / "shared_cleanup.wav"
        shared.write_bytes(b"RIFF" + b"C" * 1024)

        op2_leased_before_copy = threading.Event()
        op2_allow_copy = threading.Event()
        op2_errors: list[Exception] = []
        op2_results: list[dict[str, object]] = []

        pipe1 = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe1.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 5.0)  # type: ignore[method-assign]
        pipe2 = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe2.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 5.0)  # type: ignore[method-assign]

        import shutil as _shutil

        real_copyfile = _shutil.copyfile
        op2_tid = {"id": None}

        def _gated_copyfile(src: object, dst: object, *args: object, **kwargs: object) -> object:
            if threading.get_ident() == op2_tid["id"] and Path(str(src)).resolve() == shared.resolve():
                op2_leased_before_copy.set()
                op2_allow_copy.wait(timeout=5.0)
            return real_copyfile(src, dst, *args, **kwargs)  # type: ignore[arg-type]

        def _run_op2() -> None:
            op2_tid["id"] = threading.get_ident()
            try:
                op2_results.append(
                    pipe2.process_segment(sess["session_id"], shared, cleanup_source=False, source_identity=None)
                )
            except Exception as exc:
                op2_errors.append(exc)

        with mock.patch("livescribe.pipeline.shutil.copyfile", side_effect=_gated_copyfile):
            t2 = threading.Thread(target=_run_op2, daemon=True)
            t2.start()
            self.assertTrue(op2_leased_before_copy.wait(timeout=5.0), "Op #2 must pause AFTER lease registration and BEFORE copy")

            # Now Op #1 runs to completion with DEFAULT cleanup_source=True!
            res1 = pipe1.process_segment(sess["session_id"], shared, cleanup_source=True, source_identity=None)
            self.assertEqual(res1["cleaned_bytes"], 0, "Op #1 cleanup MUST be deferred while Op #2 holds an active lease")
            self.assertTrue(shared.is_file(), "Shared buffered source MUST survive Op #1 cleanup")

            # Allow Op #2 to copy its snapshot and finish transcription!
            op2_allow_copy.set()
            t2.join(timeout=5.0)

        self.assertEqual(op2_errors, [])
        self.assertEqual(len(op2_results), 1)
        self.assertTrue(op2_results[0]["duplicate"])
        self.assertEqual(op2_results[0]["ingested_count"], 0)
        self.assertGreater(res1["ingested_count"], 0)
        self.assertEqual(len(self.store.get_segments(sess["session_id"])), res1["ingested_count"])

    def test_r10_p0_01_authorized_unlisted_handoff_waits_for_confirmed_ffmpeg_exit(self) -> None:
        """Unlisted handoff MUST NOT claim, transcribe, dispatch, or delete while FFmpeg is still alive (even after lease_lost)."""
        import subprocess
        from livescribe.pipeline import StreamCaptureWorker

        sess = self.store.create_session(title="R10ExitGate", channel_name="Stage", domain_pack="tech")

        class _StubbornProc:
            def __init__(self, *, exit_on_kill: bool) -> None:
                self.exit_on_kill = exit_on_kill
                self.killed = False
                self.kill_waited = False
                self.exited = False

            def poll(self) -> int | None:
                return -9 if self.exited else None

            def terminate(self) -> None:
                return  # Ignores SIGTERM!

            def wait(self, timeout: float | None = None) -> int:
                if not self.killed:
                    raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=timeout or 0.1)
                self.kill_waited = True
                if self.exit_on_kill:
                    self.exited = True
                    return -9
                raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=timeout or 0.1)

            def kill(self) -> None:
                self.killed = True

        # Case A: Unkillable FFmpeg -> termination_failed=True, process_exited=False, ZERO unlisted ingestion!
        recorder_stuck = StreamCaptureWorker(
            stream_url="https://stream.example.org/live/r10a.m3u8",
            channel_name="Stage",
            session_id=sess["session_id"],
            ram_buffer=self.ram,
            config=self.config,
            store=self.store,
            terminate_timeout=0.05,
            kill_wait_timeout=0.05,
        )
        stuck_proc = _StubbornProc(exit_on_kill=False)
        recorder_stuck._proc = stuck_proc  # type: ignore[assignment]
        recorder_stuck.acquire_recording_lease()
        try:
            unsealed = recorder_stuck.output_dir / "stage_001.wav"
            unsealed.write_bytes(b"RIFF" + b"S" * 512)
            # Even if lease_lost is set while FFmpeg is still alive, is_running() MUST stay True!
            recorder_stuck._lease_lost.set()
            self.assertTrue(recorder_stuck.is_running())
            self.assertFalse(recorder_stuck.process_exited)

            pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
            pipe.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
            ing = WatchFolderIngester(
                recorder_stuck.output_dir,
                pipe,
                stability_seconds=0.1,
                delete_after_transcribe=True,
                fixed_session_id=sess["session_id"],
                segment_list_path=recorder_stuck.segment_list_path,
                recording_lease_provider=lambda: recorder_stuck.recording_lease_id,
                can_ingest_unlisted=lambda: recorder_stuck.process_exited,
            )
            # Explicitly calling include_unlisted=True while FFmpeg is alive MUST do nothing!
            self.assertEqual(ing.scan_once(wait_for_stability=True, include_unlisted=True), [])
            self.assertTrue(unsealed.is_file())
            self.assertEqual(len(self.store.get_segments(sess["session_id"])), 0)

            # Attempting termination fails confirmation -> run_forever exits without unlisted ingestion!
            self.assertFalse(recorder_stuck.stop(release_lease=False))
            self.assertTrue(stuck_proc.killed and stuck_proc.kill_waited)
            self.assertTrue(recorder_stuck.termination_failed)
            ing.run_forever(stop_when=lambda: recorder_stuck.process_exited or recorder_stuck.termination_failed)
            self.assertTrue(unsealed.is_file())
            self.assertEqual(len(self.store.get_segments(sess["session_id"])), 0)

            # Case B: Once FFmpeg exit IS confirmed (kill + wait succeeds), authorized handoff succeeds!
            killable_proc = _StubbornProc(exit_on_kill=True)
            recorder_stuck._proc = killable_proc  # type: ignore[assignment]
            self.assertTrue(recorder_stuck.stop(release_lease=False))
            self.assertTrue(killable_proc.kill_waited and recorder_stuck.process_exited)
            done = ing.scan_once(wait_for_stability=True, include_unlisted=True)
            self.assertEqual(len(done), 1)
            self.assertGreater(len(self.store.get_segments(sess["session_id"])), 0)
        finally:
            recorder_stuck.release_recording_lease()

    def test_r10_p1_01_blocked_renewal_spanning_expiry_cannot_resurrect_expired_lease(self) -> None:
        """Expired leases cannot be renewed in SQLite, and blocked renewals spanning expiry terminate capture cleanly."""
        from datetime import datetime, timezone
        from livescribe.pipeline import StreamCaptureWorker

        sess = self.store.create_session(title="R10Expiry", channel_name="Stage", domain_pack="tech")
        t0_ts = 1_780_000_000.0
        t0_iso = datetime.fromtimestamp(t0_ts, tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        t_exp_iso = datetime.fromtimestamp(t0_ts + 31.0, tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

        # Part A: SQLite renewal queries MUST reject already-expired rows even before reaping!
        lid = self.store.register_recording_lease(
            session_id=sess["session_id"],
            output_dir_rel=sess["session_id"],
            ttl_seconds=30,
            now_iso=t0_iso,
        )
        self.assertFalse(self.store.renew_recording_lease(lid, ttl_seconds=30, now_iso=t_exp_iso))

        tlid = self.store.register_temp_paths(["a.wav"], ttl_seconds=30, now_iso=t0_iso)
        self.assertEqual(self.store.renew_temp_paths(["a.wav"], lease_id=tlid, ttl_seconds=30, now_iso=t_exp_iso), 0)

        self.store.enqueue_worker_task(
            task_id="tsk_exp_stage",
            session_id=sess["session_id"],
            chunk_index=0,
            segment_rel_path="queued/exp.wav",
            initial_status="staging",
            staging_ttl_seconds=30,
            now_iso=t0_iso,
        )
        self.assertFalse(self.store.renew_staged_worker_task("tsk_exp_stage", staging_ttl_seconds=30, now_iso=t_exp_iso))

        # Part B: Blocked renewal spanning expiry with synchronized heartbeat clock & SQLite UTC clock halts capture!
        clock_val = [t0_ts]

        def _sync_utc_iso() -> str:
            return datetime.fromtimestamp(clock_val[0], tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

        class _FakeRunProc:
            def __init__(self) -> None:
                self.terminated = False

            def poll(self) -> int | None:
                return -15 if self.terminated else None

            def terminate(self) -> None:
                self.terminated = True

            def wait(self, timeout: float | None = None) -> int:
                return -15

        proc = _FakeRunProc()
        recorder = StreamCaptureWorker(
            stream_url="https://stream.example.org/live/r10b.m3u8",
            channel_name="Stage",
            session_id=sess["session_id"],
            ram_buffer=self.ram,
            config=self.config,
            store=self.store,
            lease_ttl_seconds=30,
            lease_renew_interval=0.02,
            lease_retry_backoff=0.01,
            terminate_timeout=0.05,
            kill_wait_timeout=0.05,
            clock=lambda: clock_val[0],
            utc_now_provider=_sync_utc_iso,
        )
        recorder._proc = proc  # type: ignore[assignment]

        seen_deadlines: list[float | None] = []
        real_renew = self.store.renew_recording_lease

        def _slow_blocked_renew(
            lease_id: str,
            *,
            ttl_seconds: int = 120,
            now_iso: str | None = None,
            timeout_seconds: float | None = None,
            deadline_monotonic: float | None = None,
            clock: object = None,
        ) -> bool:
            seen_deadlines.append(deadline_monotonic)
            # Simulate a blocked renewal spanning across the 30s expiry boundary!
            clock_val[0] = t0_ts + 35.0
            return real_renew(
                lease_id,
                ttl_seconds=ttl_seconds,
                now_iso=_sync_utc_iso(),
                timeout_seconds=timeout_seconds,
                deadline_monotonic=deadline_monotonic,
                clock=clock,
            )

        try:
            with mock.patch.object(self.store, "renew_recording_lease", side_effect=_slow_blocked_renew):
                recorder.acquire_recording_lease()
                self.assertTrue(recorder._lease_lost.wait(timeout=3.0), "Blocked renewal spanning expiry must lose lease")
            self.assertTrue(proc.terminated, "Capture must stop safely after ownership gap")
            self.assertGreaterEqual(len(seen_deadlines), 1)
            self.assertIsNotNone(seen_deadlines[0])
            self.assertLessEqual(float(seen_deadlines[0] or 0.0) - t0_ts, 5.0)
        finally:
            recorder.release_recording_lease()

    def test_r10_p1_02_preserved_channels_and_auto_cleanup_false_honored_in_local_and_distributed(self) -> None:
        """Both preserved_channels and auto_cleanup=False preserve buffered originals across local and distributed modes."""
        from livescribe.workers import bind_cross_process_buffer_protection

        # 1. Preserved channel (local + distributed)
        ram_pres = RamBufferGuard(
            buffer_dir=self.root / "buf_preserved",
            max_disk_mb=32,
            auto_cleanup=True,
            prefer_ram_disk=False,
            preserved_channels=["ArchiveStage"],
        )
        coord_pres = WorkerCoordinator(self.store, ram_pres, self.glossary, cluster_token=self.config.api_token)
        sess_p = self.store.create_session(title="PreservedTest", channel_name="ArchiveStage", domain_pack="tech")
        pipe_p = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe_p.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        pipe_p.probe_duration = lambda _p: 10.0  # type: ignore[method-assign]

        local_p = ram_pres.buffer_dir / "ArchiveStage_000.wav"
        local_p.write_bytes(b"RIFF" + b"P" * 512)
        ing_p = WatchFolderIngester(
            ram_pres.buffer_dir,
            pipe_p,
            stability_seconds=0.1,
            delete_after_transcribe=True,
            fixed_session_id=sess_p["session_id"],
        )
        res_loc = ing_p.scan_once(wait_for_stability=True)
        self.assertEqual(len(res_loc), 1)
        self.assertTrue(local_p.is_file(), "Preserved channel local buffered recording MUST NOT be deleted")

        dist_p = ram_pres.buffer_dir / "ArchiveStage_001.wav"
        dist_p.write_bytes(b"RIFF" + b"Q" * 512)
        ing_pd = WatchFolderIngester(
            ram_pres.buffer_dir,
            pipe_p,
            stability_seconds=0.1,
            dispatch_to_workers=True,
            delete_after_transcribe=True,
            fixed_session_id=sess_p["session_id"],
        )
        res_dist = ing_pd.scan_once(wait_for_stability=True)
        self.assertEqual(len(res_dist), 1)
        self.assertFalse(res_dist[0]["task"]["delete_original_on_complete"])
        reg = coord_pres.register_worker({"worker_id": "w-pres"}, cluster_token=self.config.api_token)
        pulled = coord_pres.pull_task({"worker_id": "w-pres"}, provided_token=reg["worker_token"])["task"]
        coord_pres.submit_callback(
            pulled["task_id"],
            {
                "worker_id": "w-pres",
                "lease_token": pulled["lease_token"],
                "status": "completed",
                "segments": [{"start": 0.0, "end": 4.0, "text": "preserved text"}],
            },
            provided_token=reg["worker_token"],
        )
        self.assertTrue(dist_p.is_file(), "Preserved channel distributed buffered recording MUST NOT be deleted")

        # 2. auto_cleanup=False (local + distributed)
        ram_noauto = RamBufferGuard(
            buffer_dir=self.root / "buf_noauto",
            max_disk_mb=32,
            auto_cleanup=False,
            prefer_ram_disk=False,
        )
        bind_cross_process_buffer_protection(self.store, ram_noauto)
        coord_na = WorkerCoordinator(self.store, ram_noauto, self.glossary, cluster_token=self.config.api_token)
        sess_na = self.store.create_session(title="NoAutoTest", channel_name="RegularStage", domain_pack="tech")
        pipe_na = TranscriptionPipeline(self.store, ram_noauto, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe_na.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        pipe_na.probe_duration = lambda _p: 10.0  # type: ignore[method-assign]

        f_na_loc = ram_noauto.buffer_dir / "regular_000.wav"
        f_na_loc.write_bytes(b"RIFF" + b"N" * 512)
        pipe_na.process_segment(sess_na["session_id"], f_na_loc, cleanup_source=True)
        self.assertTrue(f_na_loc.is_file(), "auto_cleanup=False local buffered recording MUST NOT be deleted")

        f_na_dist = ram_noauto.buffer_dir / "regular_001.wav"
        f_na_dist.write_bytes(b"RIFF" + b"M" * 512)
        r_nad = pipe_na.process_segment(sess_na["session_id"], f_na_dist, cleanup_source=True, dispatch_to_workers=True)
        self.assertFalse(r_nad["task"]["delete_original_on_complete"])
        reg2 = coord_na.register_worker({"worker_id": "w-na"}, cluster_token=self.config.api_token)
        pulled2 = coord_na.pull_task({"worker_id": "w-na"}, provided_token=reg2["worker_token"])["task"]
        coord_na.submit_callback(
            pulled2["task_id"],
            {
                "worker_id": "w-na",
                "lease_token": pulled2["lease_token"],
                "status": "completed",
                "segments": [{"start": 0.0, "end": 4.0, "text": "no auto cleanup text"}],
            },
            provided_token=reg2["worker_token"],
        )
        self.assertTrue(f_na_dist.is_file(), "auto_cleanup=False distributed buffered recording MUST NOT be deleted")

    def test_r10_p1_03_and_cross_process_direct_cleanup_generation_and_lease_safety(self) -> None:
        """Direct local transcription preserves equal-size/equal-mtime replacements AND cross-process active leases."""
        import shutil as _shutil
        from livescribe.workers import bind_cross_process_buffer_protection

        # Part A (R10-P1-03): Equal-size + equal-mtime replacement after snapshot survives direct cleanup_source=True!
        sess = self.store.create_session(title="R10DirectGen", channel_name="Stage", domain_pack="tech")
        f_direct = self.ram.buffer_dir / "direct_slot.wav"
        f_direct.write_bytes(b"RIFF" + b"A" * 512)
        st_a = f_direct.stat()

        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())

        def _replace_equal_size_mtime(seg: Path, prev: Path | None, work: Path, **kw: object) -> tuple[Path, float, float]:
            # Replace with SAME byte length and SAME mtime_ns but DIFFERENT bytes!
            f_direct.write_bytes(b"RIFF" + b"B" * 512)
            os.utime(f_direct, ns=(st_a.st_atime_ns, st_a.st_mtime_ns))
            return seg, 0.0, 10.0

        pipe.prepare_wav_with_overlap = _replace_equal_size_mtime  # type: ignore[method-assign]
        res = pipe.process_segment(sess["session_id"], f_direct, cleanup_source=True, source_identity=None)
        self.assertGreater(res["ingested_count"], 0)
        self.assertEqual(res["cleaned_bytes"], 0)
        self.assertTrue(f_direct.is_file())
        self.assertEqual(f_direct.read_bytes(), b"RIFF" + b"B" * 512, "Equal-size/equal-mtime replacement MUST survive")

        # Part B (Cross-process R9-P1-02): Two separate LiveScribeStore + two separate RamBufferGuard instances!
        store1 = LiveScribeStore(self.store.db_path)
        store2 = LiveScribeStore(self.store.db_path)
        ram1 = RamBufferGuard(buffer_dir=self.ram.buffer_dir, max_disk_mb=32, auto_cleanup=True, prefer_ram_disk=False)
        ram2 = RamBufferGuard(buffer_dir=self.ram.buffer_dir, max_disk_mb=32, auto_cleanup=True, prefer_ram_disk=False)
        bind_cross_process_buffer_protection(store1, ram1)
        bind_cross_process_buffer_protection(store2, ram2)

        shared_xp = self.ram.buffer_dir / "shared_cross_proc.wav"
        shared_xp.write_bytes(b"RIFF" + b"X" * 512)

        op2_paused = threading.Event()
        op2_go = threading.Event()
        op2_errs: list[Exception] = []
        op2_tid = {"id": None}
        real_copy = _shutil.copyfile

        def _gate_copy(src: object, dst: object, *a: object, **kw: object) -> object:
            if threading.get_ident() == op2_tid["id"] and Path(str(src)).resolve() == shared_xp.resolve():
                op2_paused.set()
                op2_go.wait(timeout=5.0)
            return real_copy(src, dst, *a, **kw)  # type: ignore[arg-type]

        p1 = TranscriptionPipeline(store1, ram1, self.glossary, self.config, asr_adapter=MockASRAdapter())
        p1.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 5.0)  # type: ignore[method-assign]
        p2 = TranscriptionPipeline(store2, ram2, self.glossary, self.config, asr_adapter=MockASRAdapter())
        p2.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 5.0)  # type: ignore[method-assign]

        def _worker2() -> None:
            op2_tid["id"] = threading.get_ident()
            try:
                p2.process_segment(sess["session_id"], shared_xp, cleanup_source=False, source_identity=None)
            except Exception as exc:
                op2_errs.append(exc)

        with mock.patch("livescribe.pipeline.shutil.copyfile", side_effect=_gate_copy):
            t2 = threading.Thread(target=_worker2, daemon=True)
            t2.start()
            self.assertTrue(op2_paused.wait(timeout=5.0))
            # Process 1 has ZERO shared in-memory refcount with Process 2 — ONLY SQLite serialized revalidation protects shared_xp!
            r1 = p1.process_segment(sess["session_id"], shared_xp, cleanup_source=True, source_identity=None)
            self.assertEqual(r1["cleaned_bytes"], 0)
            self.assertTrue(shared_xp.is_file(), "Cross-process SQLite lease must block Op #1 post-ASR cleanup")
            op2_go.set()
            t2.join(timeout=5.0)
        self.assertEqual(op2_errs, [])

    def test_r11_p0_01_and_p1_01_failed_stop_preserves_lease_and_missing_exit_callback_fails_closed(self) -> None:
        """Failed FFmpeg teardown preserves unresolved recording lease; WatchFolderIngester rejects omitted exit callback."""
        import subprocess
        from livescribe.pipeline import StreamCaptureWorker
        from livescribe.workers import bind_cross_process_buffer_protection

        # R11-P1-01: Omitting can_ingest_unlisted when recording_lease_provider is set raises ValueError
        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        with self.assertRaises(ValueError):
            WatchFolderIngester(
                self.ram.buffer_dir,
                pipe,
                recording_lease_provider=lambda: "rec_fake",
            )

        # R11-P0-01: Failed FFmpeg stop(release_lease=True) MUST preserve recording lease against watchers & eviction!
        class _UnkillableProc:
            def poll(self) -> int | None:
                return None

            def terminate(self) -> None:
                return

            def kill(self) -> None:
                return

            def wait(self, timeout: float | None = None) -> int:
                raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=timeout or 0.05)

        sess = self.store.create_session(title="R11FailedStop", channel_name="Stage", domain_pack="tech")
        recorder = StreamCaptureWorker(
            stream_url="https://stream.example.org/live/r11.m3u8",
            channel_name="Stage",
            session_id=sess["session_id"],
            ram_buffer=self.ram,
            config=self.config,
            store=self.store,
            terminate_timeout=0.05,
            kill_wait_timeout=0.05,
        )
        recorder._proc = _UnkillableProc()  # type: ignore[assignment]
        lid = recorder.acquire_recording_lease()
        self.assertIsNotNone(lid)
        try:
            unsealed = recorder.output_dir / "stage_001.wav"
            unsealed.write_bytes(b"RIFF" + b"U" * (18 * 1024 * 1024))
            old_ts = time.time() - 300
            os.utime(unsealed, (old_ts, old_ts))

            # Actual teardown path: stop(release_lease=True) returns False and MUST NOT release lease!
            stopped = recorder.stop(release_lease=True)
            self.assertFalse(stopped)
            self.assertTrue(recorder.is_running())
            self.assertEqual(recorder.recording_lease_id, lid)

            # Independent watcher with deletion enabled MUST be blocked
            store_ext = LiveScribeStore(self.store.db_path)
            ram_ext = RamBufferGuard(buffer_dir=self.ram.buffer_dir, max_disk_mb=16, auto_cleanup=True, prefer_ram_disk=False)
            bind_cross_process_buffer_protection(store_ext, ram_ext)
            pipe_ext = TranscriptionPipeline(store_ext, ram_ext, self.glossary, self.config, asr_adapter=MockASRAdapter())
            ing_ext = WatchFolderIngester(self.ram.buffer_dir, pipe_ext, stability_seconds=0.1, delete_after_transcribe=True)
            self.assertEqual(ing_ext.scan_once(wait_for_stability=True), [])
            self.assertTrue(unsealed.is_file())

            # Independent budget guard enforcing 16 MB cap MUST NOT evict the live writer's file!
            rep = ram_ext.enforce_budget(dry_run=False)
            self.assertEqual(rep.deleted_files, [])
            self.assertTrue(unsealed.is_file())
        finally:
            recorder.release_recording_lease(force=True)

    def test_r11_p1_02_cumulative_python_lock_and_sqlite_contention_honors_single_deadline(self) -> None:
        """Cumulative Python lock wait + SQLite writer contention MUST NOT exceed one absolute monotonic deadline."""
        import contextlib
        import sqlite3

        sess = self.store.create_session(title="R11Deadline", channel_name="Stage", domain_pack="tech")
        lid = self.store.register_recording_lease(
            session_id=sess["session_id"],
            output_dir_rel=sess["session_id"],
            ttl_seconds=120,
        )

        # Case A: Controlled clock proves Python lock consuming full deadline aborts BEFORE opening SQLite!
        t_cur = [500.0]
        connect_called = {"n": 0}
        real_connect = self.store._connect

        def _spy_connect(*a: object, **kw: object) -> object:
            connect_called["n"] += 1
            return real_connect(*a, **kw)  # type: ignore[arg-type]

        real_acquire = self.store._acquire_lock

        @contextlib.contextmanager
        def _slow_lock(timeout: float | None = None):
            with real_acquire(timeout):
                t_cur[0] += 3.0  # Lock wait consumed entire 2.0s deadline!
                yield

        with (
            mock.patch.object(self.store, "_acquire_lock", side_effect=_slow_lock),
            mock.patch.object(self.store, "_connect", side_effect=_spy_connect),
        ):
            with self.assertRaises(TimeoutError):
                self.store.renew_recording_lease(
                    lid,
                    ttl_seconds=120,
                    deadline_monotonic=502.0,
                    clock=lambda: t_cur[0],
                )
        self.assertEqual(connect_called["n"], 0, "Must abort before SQLite connect when Python lock exhausted deadline")

        # Case B: Real Python lock contention (0.15s) + real external SQLite BEGIN IMMEDIATE writer contention (0.8s)
        # under a single 0.25s cumulative deadline -> fails quickly instead of doubling timeout to 0.50s+!
        py_locked = threading.Event()
        sql_locked = threading.Event()
        release_sql = threading.Event()

        def _hold_py_lock() -> None:
            with self.store._lock:
                py_locked.set()
                time.sleep(0.15)

        def _hold_sql_writer() -> None:
            with contextlib.closing(sqlite3.connect(str(self.store.db_path), timeout=5.0)) as conn:
                conn.execute("BEGIN IMMEDIATE")
                sql_locked.set()
                release_sql.wait(timeout=2.0)
                conn.rollback()

        t_py = threading.Thread(target=_hold_py_lock, daemon=True)
        t_sql = threading.Thread(target=_hold_sql_writer, daemon=True)
        t_py.start()
        t_sql.start()
        self.assertTrue(py_locked.wait(timeout=2.0))
        self.assertTrue(sql_locked.wait(timeout=2.0))

        t0 = time.monotonic()
        try:
            with self.assertRaises((TimeoutError, sqlite3.OperationalError)):
                self.store.renew_recording_lease(lid, ttl_seconds=120, deadline_monotonic=t0 + 0.25)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.42, f"Cumulative Python+SQLite contention should fail near 0.25s, took {elapsed:.2f}s")
        finally:
            release_sql.set()
            t_py.join(timeout=2.0)
            t_sql.join(timeout=2.0)

    def test_r11_p1_03_preserved_channel_with_spaces_and_non_ascii_survives_independent_budget_eviction(self) -> None:
        """Fixed-session preserved channels with spaces or non-ASCII names persist retain_original=1 and survive forced independent eviction."""
        from livescribe.workers import bind_cross_process_buffer_protection

        buf_dir = self.root / "buf_r11_pres"
        ram_rec = RamBufferGuard(
            buffer_dir=buf_dir,
            max_disk_mb=64,
            auto_cleanup=True,
            prefer_ram_disk=False,
            preserved_channels=["Archive Stage", "架构研讨会"],
        )
        bind_cross_process_buffer_protection(self.store, ram_rec)
        pipe = TranscriptionPipeline(self.store, ram_rec, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]

        # Session 1: spaces in channel name -> sanitized filename 'Archive-Stage_000.wav' (mismatch with 'Archive Stage'!)
        s_space = self.store.create_session(title="SpacePres", channel_name="Archive Stage", domain_pack="tech")
        d1 = buf_dir / s_space["session_id"]
        d1.mkdir(parents=True, exist_ok=True)
        f_space = d1 / "Archive-Stage_000.wav"
        f_space.write_bytes(b"RIFF" + b"A" * (12 * 1024 * 1024))

        # Session 2: non-ASCII Chinese channel name -> sanitized fallback filename 'stream_000.wav'!
        s_cjk = self.store.create_session(title="CjkPres", channel_name="架构研讨会", domain_pack="tech")
        d2 = buf_dir / s_cjk["session_id"]
        d2.mkdir(parents=True, exist_ok=True)
        f_cjk = d2 / "stream_000.wav"
        f_cjk.write_bytes(b"RIFF" + b"B" * (12 * 1024 * 1024))

        ing1 = WatchFolderIngester(d1, pipe, stability_seconds=0.1, delete_after_transcribe=True, fixed_session_id=s_space["session_id"])
        ing2 = WatchFolderIngester(d2, pipe, stability_seconds=0.1, delete_after_transcribe=True, fixed_session_id=s_cjk["session_id"])
        self.assertEqual(len(ing1.scan_once(wait_for_stability=True)), 1)
        self.assertEqual(len(ing2.scan_once(wait_for_stability=True)), 1)
        self.assertTrue(f_space.is_file())
        self.assertTrue(f_cjk.is_file())

        # Independent store + independent guard with NO preserved_channels configured in-memory and tight 16 MB cap!
        old_ts = time.time() - 300
        os.utime(f_space, (old_ts, old_ts))
        os.utime(f_cjk, (old_ts, old_ts))
        store_ind = LiveScribeStore(self.store.db_path)
        ram_ind = RamBufferGuard(buffer_dir=buf_dir, max_disk_mb=16, auto_cleanup=True, prefer_ram_disk=False)
        bind_cross_process_buffer_protection(store_ind, ram_ind)
        rep = ram_ind.enforce_budget(dry_run=False)
        self.assertEqual(rep.deleted_files, [])
        self.assertTrue(f_space.is_file(), "Preserved channel with spaces must survive independent budget eviction")
        self.assertTrue(f_cjk.is_file(), "Non-ASCII preserved channel must survive independent budget eviction")

    def test_r12_p0_01_unresolved_recording_lease_never_expires_until_explicit_recovery(self) -> None:
        """Unresolved live-writer recording state is exempt from automatic expiration/reaping even years later until confirmed exit."""
        import subprocess
        from livescribe.pipeline import StreamCaptureWorker

        class _EventuallyExitProc:
            def __init__(self) -> None:
                self.exited = False

            def poll(self) -> int | None:
                return -9 if self.exited else None

            def terminate(self) -> None:
                return

            def kill(self) -> None:
                return

            def wait(self, timeout: float | None = None) -> int:
                if self.exited:
                    return -9
                raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=timeout or 0.05)

        sess = self.store.create_session(title="R12Unresolved", channel_name="Stage", domain_pack="tech")
        proc = _EventuallyExitProc()
        recorder = StreamCaptureWorker(
            stream_url="https://stream.example.org/live/r12.m3u8",
            channel_name="Stage",
            session_id=sess["session_id"],
            ram_buffer=self.ram,
            config=self.config,
            store=self.store,
            terminate_timeout=0.05,
            kill_wait_timeout=0.05,
        )
        recorder._proc = proc  # type: ignore[assignment]
        lid = recorder.acquire_recording_lease(now_iso="2026-06-01T12:00:00Z")
        self.assertIsNotNone(lid)
        unsealed = recorder.output_dir / "stage_001.wav"
        unsealed.write_bytes(b"RIFF" + b"U" * 1024)
        st_u = unsealed.stat()
        sha_u = compute_file_sha256(unsealed)

        # Failed stop marks recording lease non-expiring 'unresolved'
        self.assertFalse(recorder.stop(release_lease=True))

        # Advance time +10 YEARS past both normal TTL (120s) and any temporary hold period!
        far_future = "2036-06-01T12:00:00Z"
        self.store.reconcile_abandoned_staging_tasks(now_iso=far_future, buffer_dir=self.ram.buffer_dir)

        snap = self.store.buffer_protection_snapshot(now_iso=far_future)
        self.assertTrue(any(r["lease_id"] == lid for r in snap["recording_leases"]))

        # Independent claim, serialized eviction, and serialized deletion MUST ALL remain blocked!
        self.assertIsNone(
            self.store.claim_watched_file(unsealed, st_u.st_size, st_u.st_mtime_ns, sess["session_id"], sha256=sha_u, now_iso=far_future)
        )
        evicted, ev_reason = self.store.evict_buffer_file_serialized(
            unsealed,
            buffer_dir=self.ram.buffer_dir,
            allow_queued_eviction=True,
            now_iso=far_future,
        )
        self.assertFalse(evicted)
        self.assertEqual(ev_reason, "immutable_recording_lease")
        freed, del_reason = self.store.delete_file_if_unprotected_serialized(
            unsealed,
            allowed_roots=[self.ram.buffer_dir],
            buffer_dir=self.ram.buffer_dir,
            expected_generation=(st_u.st_size, st_u.st_mtime_ns, sha_u),
            now_iso=far_future,
        )
        self.assertEqual(freed, 0)
        self.assertEqual(del_reason, "immutable_recording_lease")
        self.assertTrue(unsealed.is_file())

        # Once FFmpeg exit IS confirmed, stop(release_lease=True) clears the unresolved lease cleanly!
        proc.exited = True
        self.assertTrue(recorder.stop(release_lease=True))
        snap_after = self.store.buffer_protection_snapshot(now_iso=far_future)
        self.assertFalse(any(r["lease_id"] == lid for r in snap_after["recording_leases"]))

        # Verify failed mark_recording_lease_unresolved surfaces error cleanly
        recorder_bad = StreamCaptureWorker(
            stream_url="https://stream.example.org/live/r12bad.m3u8",
            channel_name="Stage",
            session_id=sess["session_id"],
            ram_buffer=self.ram,
            config=self.config,
            store=self.store,
            terminate_timeout=0.05,
            kill_wait_timeout=0.05,
        )
        recorder_bad._proc = _EventuallyExitProc()  # type: ignore[assignment]
        recorder_bad._recording_lease_id = "rec_missing_id"
        self.assertFalse(recorder_bad.stop(release_lease=True))
        self.assertIn("could not be marked unresolved", recorder_bad.lease_error)

    def test_r12_p1_01_direct_local_retention_atomic_handoff_zero_gap_and_failure_preservation(self) -> None:
        """Direct local processing atomically promotes temp lease -> retain_original=1 with zero eviction gap and preserves protection on failure."""
        from livescribe.workers import bind_cross_process_buffer_protection

        for label, auto_cleanup, preserved in [
            ("preserved_channel", True, ["Archive Stage"]),
            ("auto_cleanup_false", False, []),
        ]:
            buf_dir = self.root / f"buf_r12_{label}"
            ram_local = RamBufferGuard(
                buffer_dir=buf_dir,
                max_disk_mb=64,
                auto_cleanup=auto_cleanup,
                prefer_ram_disk=False,
                preserved_channels=preserved,
            )
            bind_cross_process_buffer_protection(self.store, ram_local)

            # Independent store + tight 16 MB guard with NO in-memory preserved_channels!
            store_ind = LiveScribeStore(self.store.db_path)
            ram_ind = RamBufferGuard(buffer_dir=buf_dir, max_disk_mb=16, auto_cleanup=True, prefer_ram_disk=False)
            bind_cross_process_buffer_protection(store_ind, ram_ind)

            sess = self.store.create_session(title=f"R12_{label}", channel_name="Archive Stage", domain_pack="tech")
            orig = buf_dir / f"direct_{label}.wav"
            orig.write_bytes(b"RIFF" + b"D" * (18 * 1024 * 1024))
            old_ts = time.time() - 300
            os.utime(orig, (old_ts, old_ts))

            pipe = TranscriptionPipeline(self.store, ram_local, self.glossary, self.config, asr_adapter=MockASRAdapter())
            pipe.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]

            real_promote = self.store.promote_temp_lease_to_retained_original
            handoff_evictions: list[list[str]] = []

            def _probing_promote(*args: object, **kwargs: object) -> None:
                # Independent budget guard immediately BEFORE atomic promotion (temp lease active)
                handoff_evictions.append(list(ram_ind.enforce_budget(dry_run=False).deleted_files))
                real_promote(*args, **kwargs)  # type: ignore[arg-type]
                # Independent budget guard immediately AFTER atomic promotion (retain_original=1 active)
                handoff_evictions.append(list(ram_ind.enforce_budget(dry_run=False).deleted_files))

            with mock.patch.object(self.store, "promote_temp_lease_to_retained_original", side_effect=_probing_promote):
                res = pipe.process_segment(sess["session_id"], orig, cleanup_source=True, source_identity=None)

            self.assertEqual(res["cleaned_bytes"], 0)
            self.assertEqual(handoff_evictions, [[], []], f"Zero eviction gap required during handoff ({label})")
            self.assertTrue(orig.is_file(), f"Original must survive handoff and independent guard ({label})")
            self.assertEqual(ram_ind.enforce_budget(dry_run=False).deleted_files, [])

        # Failure case: if retention persistence fails, error MUST surface AND temporary protection MUST remain intact!
        buf_fail = self.root / "buf_r12_fail"
        ram_f = RamBufferGuard(
            buffer_dir=buf_fail,
            max_disk_mb=64,
            auto_cleanup=False,
            prefer_ram_disk=False,
        )
        bind_cross_process_buffer_protection(self.store, ram_f)
        store_ind_f = LiveScribeStore(self.store.db_path)
        ram_ind_f = RamBufferGuard(buffer_dir=buf_fail, max_disk_mb=16, auto_cleanup=True, prefer_ram_disk=False)
        bind_cross_process_buffer_protection(store_ind_f, ram_ind_f)

        sess_f = self.store.create_session(title="R12FailRet", channel_name="Stage", domain_pack="tech")
        orig_f = buf_fail / "must_stay_protected.wav"
        orig_f.write_bytes(b"RIFF" + b"F" * (18 * 1024 * 1024))
        old_ts = time.time() - 300
        os.utime(orig_f, (old_ts, old_ts))

        pipe_f = TranscriptionPipeline(self.store, ram_f, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe_f.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]

        with mock.patch.object(
            self.store,
            "promote_temp_lease_to_retained_original",
            side_effect=RuntimeError("simulated sqlite disk full"),
        ):
            with self.assertRaises(RuntimeError):
                pipe_f.process_segment(sess_f["session_id"], orig_f, cleanup_source=True, source_identity=None)

        # Even after exception surfaced, the non-disposable temporary lease MUST remain in SQLite blocking eviction!
        rep_fail = ram_ind_f.enforce_budget(dry_run=False)
        self.assertEqual(rep_fail.deleted_files, [])
        self.assertTrue(orig_f.is_file(), "Original must remain protected when retention persistence fails")

    def test_r13_p0_01_heartbeat_failed_termination_marks_unresolved_immediately_before_stop(self) -> None:
        """Heartbeat exhaustion with an unkillable FFmpeg marks lease unresolved immediately even while main thread never calls stop()."""
        import subprocess
        from datetime import datetime, timezone
        from livescribe.pipeline import StreamCaptureWorker

        class _UnkillableProc:
            def poll(self) -> int | None:
                return None

            def terminate(self) -> None:
                return

            def kill(self) -> None:
                return

            def wait(self, timeout: float | None = None) -> int:
                raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=timeout or 0.02)

        sess = self.store.create_session(title="R13HbUnresolved", channel_name="Stage", domain_pack="tech")
        t0_ts = 1_780_000_000.0
        clock_val = [t0_ts]

        def _sync_utc() -> str:
            return datetime.fromtimestamp(clock_val[0], tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

        recorder = StreamCaptureWorker(
            stream_url="https://stream.example.org/live/r13.m3u8",
            channel_name="Stage",
            session_id=sess["session_id"],
            ram_buffer=self.ram,
            config=self.config,
            store=self.store,
            lease_ttl_seconds=30,
            lease_renew_interval=0.01,
            lease_retry_backoff=0.01,
            terminate_timeout=0.02,
            kill_wait_timeout=0.02,
            clock=lambda: clock_val[0],
            utc_now_provider=_sync_utc,
        )
        recorder._proc = _UnkillableProc()  # type: ignore[assignment]
        unsealed = recorder.output_dir / "stage_001.wav"
        unsealed.write_bytes(b"RIFF" + b"H" * 1024)
        st_u = unsealed.stat()
        sha_u = compute_file_sha256(unsealed)

        real_mark_unresolved = self.store.mark_recording_lease_unresolved
        unresolved_attempts = {"n": 0}

        def _flaky_mark_unresolved(lease_id: str, *, now_iso: str | None = None) -> bool:
            unresolved_attempts["n"] += 1
            if unresolved_attempts["n"] == 1:
                raise RuntimeError("transient sqlite busy during unresolved mark")
            return real_mark_unresolved(lease_id, now_iso=now_iso)

        def _exhaust_renew(*_a: object, **_kw: object) -> bool:
            clock_val[0] += 20.0
            raise RuntimeError("persistent renewal outage")

        try:
            with (
                mock.patch.object(self.store, "renew_recording_lease", side_effect=_exhaust_renew),
                mock.patch.object(self.store, "mark_recording_lease_unresolved", side_effect=_flaky_mark_unresolved),
            ):
                lid = recorder.acquire_recording_lease()
                self.assertIsNotNone(lid)
                # Main thread NEVER calls stop()! Wait for heartbeat thread itself to finish termination + unresolved persist.
                self.assertTrue(recorder._termination_failed.wait(timeout=3.0))
                if recorder._lease_thread is not None:
                    recorder._lease_thread.join(timeout=3.0)

            self.assertGreaterEqual(unresolved_attempts["n"], 2, "Unresolved persistence should retry transient errors")

            # Advance far beyond original 30s TTL BEFORE stop() is ever called -> ALL protection paths MUST remain effective!
            far_future = "2036-06-01T12:00:00Z"
            self.store.reconcile_abandoned_staging_tasks(now_iso=far_future, buffer_dir=self.ram.buffer_dir)
            snap = self.store.buffer_protection_snapshot(now_iso=far_future)
            self.assertTrue(any(r["lease_id"] == lid for r in snap["recording_leases"]))
            self.assertIsNone(
                self.store.claim_watched_file(unsealed, st_u.st_size, st_u.st_mtime_ns, sess["session_id"], sha256=sha_u, now_iso=far_future)
            )
            evicted, ev_reason = self.store.evict_buffer_file_serialized(
                unsealed,
                buffer_dir=self.ram.buffer_dir,
                allow_queued_eviction=True,
                now_iso=far_future,
            )
            self.assertFalse(evicted)
            self.assertEqual(ev_reason, "immutable_recording_lease")
            freed, del_reason = self.store.delete_file_if_unprotected_serialized(
                unsealed,
                allowed_roots=[self.ram.buffer_dir],
                buffer_dir=self.ram.buffer_dir,
                expected_generation=(st_u.st_size, st_u.st_mtime_ns, sha_u),
                now_iso=far_future,
            )
            self.assertEqual(freed, 0)
            self.assertEqual(del_reason, "immutable_recording_lease")
            self.assertTrue(unsealed.is_file())
        finally:
            recorder.release_recording_lease(force=True)

    def test_r13_p1_01_failed_direct_retention_promotion_survives_past_temp_ttl_and_reconcile(self) -> None:
        """Even if post-commit promotion fails and time advances past the 180s temp-lease TTL + reconcile, protected originals survive."""
        from livescribe.workers import bind_cross_process_buffer_protection

        for label, auto_cleanup, preserved in [
            ("preserved_channel", True, ["Archive Stage"]),
            ("auto_cleanup_false", False, []),
        ]:
            buf_dir = self.root / f"buf_r13_{label}"
            ram_local = RamBufferGuard(
                buffer_dir=buf_dir,
                max_disk_mb=64,
                auto_cleanup=auto_cleanup,
                prefer_ram_disk=False,
                preserved_channels=preserved,
            )
            bind_cross_process_buffer_protection(self.store, ram_local)

            sess = self.store.create_session(title=f"R13_{label}", channel_name="Archive Stage", domain_pack="tech")
            orig = buf_dir / f"r13_{label}.wav"
            orig.write_bytes(b"RIFF" + b"K" * (18 * 1024 * 1024))
            old_ts = time.time() - 300
            os.utime(orig, (old_ts, old_ts))
            st_o = orig.stat()
            sha_o = compute_file_sha256(orig)

            pipe = TranscriptionPipeline(self.store, ram_local, self.glossary, self.config, asr_adapter=MockASRAdapter())
            pipe.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]

            with mock.patch.object(
                self.store,
                "promote_temp_lease_to_retained_original",
                side_effect=RuntimeError("simulated promotion txn failure"),
            ):
                with self.assertRaises(RuntimeError):
                    pipe.process_segment(sess["session_id"], orig, cleanup_source=True, source_identity=None)

            # Advance far past the 180s temp-lease TTL and run full expired-lease reconciliation!
            past_ttl = "2036-06-01T12:00:00Z"
            store_ind = LiveScribeStore(self.store.db_path)
            store_ind.reconcile_abandoned_staging_tasks(now_iso=past_ttl, buffer_dir=buf_dir)

            snap = store_ind.buffer_protection_snapshot(now_iso=past_ttl)
            self.assertIn(str(orig.resolve()), snap["immutable_abs"])

            evicted, ev_reason = store_ind.evict_buffer_file_serialized(
                orig,
                buffer_dir=buf_dir,
                allow_queued_eviction=True,
                now_iso=past_ttl,
            )
            self.assertFalse(evicted)
            self.assertEqual(ev_reason, "immutable_retained_path")

            freed, del_reason = store_ind.delete_file_if_unprotected_serialized(
                orig,
                allowed_roots=[buf_dir],
                buffer_dir=buf_dir,
                expected_generation=(st_o.st_size, st_o.st_mtime_ns, sha_o),
                now_iso=past_ttl,
            )
            self.assertEqual(freed, 0)
            self.assertEqual(del_reason, "immutable_retained_path")
            self.assertTrue(orig.is_file(), f"Protected original must survive past temp TTL + reconcile ({label})")

    def test_r14_p0_01_recording_lease_fails_closed_between_expiry_and_unresolved_retry(self) -> None:
        """Between lease expiry + failed unresolved mark and its retry, claim/reconcile/eviction/deletion MUST ALL stay blocked."""
        import subprocess
        from datetime import datetime, timezone
        from livescribe.pipeline import StreamCaptureWorker

        class _UnkillableProc:
            def poll(self) -> int | None:
                return None

            def terminate(self) -> None:
                return

            def kill(self) -> None:
                return

            def wait(self, timeout: float | None = None) -> int:
                raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=timeout or 0.02)

        sess = self.store.create_session(title="R14FailClosed", channel_name="Stage", domain_pack="tech")
        t0_ts = 1_780_000_000.0
        clock_val = [t0_ts]

        def _sync_utc() -> str:
            return datetime.fromtimestamp(clock_val[0], tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

        recorder = StreamCaptureWorker(
            stream_url="https://stream.example.org/live/r14.m3u8",
            channel_name="Stage",
            session_id=sess["session_id"],
            ram_buffer=self.ram,
            config=self.config,
            store=self.store,
            lease_ttl_seconds=30,
            lease_renew_interval=0.01,
            lease_retry_backoff=0.01,
            terminate_timeout=0.02,
            kill_wait_timeout=0.02,
            clock=lambda: clock_val[0],
            utc_now_provider=_sync_utc,
        )
        recorder._proc = _UnkillableProc()  # type: ignore[assignment]
        unsealed = recorder.output_dir / "stage_001.wav"
        unsealed.write_bytes(b"RIFF" + b"Z" * 1024)
        st_u = unsealed.stat()
        sha_u = compute_file_sha256(unsealed)

        interleaved_checks: dict[str, object] = {}
        real_mark = self.store.mark_recording_lease_unresolved
        attempts = {"n": 0}
        t_expired = datetime.fromtimestamp(t0_ts + 40.0, tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

        def _interleaved_mark_unresolved(lease_id: str, *, now_iso: str | None = None) -> bool:
            attempts["n"] += 1
            if attempts["n"] == 1:
                # Immediately BEFORE retry (and AFTER lease expired at T+40s!), run independent reconcile,
                # watcher claim, serialized eviction, and serialized deletion against an independent store!
                ind_store = LiveScribeStore(self.store.db_path)
                ind_store.reconcile_abandoned_staging_tasks(now_iso=t_expired, buffer_dir=self.ram.buffer_dir)
                interleaved_checks["claim"] = ind_store.claim_watched_file(
                    unsealed,
                    st_u.st_size,
                    st_u.st_mtime_ns,
                    sess["session_id"],
                    sha256=sha_u,
                    now_iso=t_expired,
                )
                interleaved_checks["evict"] = ind_store.evict_buffer_file_serialized(
                    unsealed,
                    buffer_dir=self.ram.buffer_dir,
                    allow_queued_eviction=True,
                    now_iso=t_expired,
                )
                interleaved_checks["delete"] = ind_store.delete_file_if_unprotected_serialized(
                    unsealed,
                    allowed_roots=[self.ram.buffer_dir],
                    buffer_dir=self.ram.buffer_dir,
                    expected_generation=(st_u.st_size, st_u.st_mtime_ns, sha_u),
                    now_iso=t_expired,
                )
                raise RuntimeError("transient error before retry")
            ok = real_mark(lease_id, now_iso=now_iso)
            interleaved_checks["retry_mark_ok"] = ok
            return ok

        def _exhaust_past_ttl(*_a: object, **_kw: object) -> bool:
            clock_val[0] += 20.0
            raise RuntimeError("renewal outage")

        try:
            with (
                mock.patch.object(self.store, "renew_recording_lease", side_effect=_exhaust_past_ttl),
                mock.patch.object(self.store, "mark_recording_lease_unresolved", side_effect=_interleaved_mark_unresolved),
            ):
                lid = recorder.acquire_recording_lease()
                self.assertIsNotNone(lid)
                self.assertTrue(recorder._termination_failed.wait(timeout=3.0))
                if recorder._lease_thread is not None:
                    recorder._lease_thread.join(timeout=3.0)

            self.assertIsNone(interleaved_checks["claim"], "Independent watcher claim MUST be blocked at T+40s before retry")
            self.assertEqual(interleaved_checks["evict"], (False, "immutable_recording_lease"))
            self.assertEqual(interleaved_checks["delete"], (0, "immutable_recording_lease"))
            self.assertTrue(interleaved_checks["retry_mark_ok"], "Retry mark_recording_lease_unresolved MUST succeed")
            self.assertTrue(unsealed.is_file())

            # Explicit recovery guard rejects unconfirmed call and succeeds with confirm_writer_exited=True
            with self.assertRaises(PermissionError):
                self.store.release_expired_recording_leases(confirm_writer_exited=False, now_iso=t_expired)
            self.assertGreaterEqual(
                self.store.release_expired_recording_leases(confirm_writer_exited=True, now_iso=t_expired),
                1,
            )
        finally:
            recorder.release_recording_lease(force=True)

    def test_r14_p1_01_direct_retained_generation_completion_retry_replacement_and_concurrent_claim_safety(self) -> None:
        """Direct retained originals: failed ASR stays retryable, succeeded ASR blocks duplicate claim, replacement & active claims work."""
        from livescribe.workers import bind_cross_process_buffer_protection

        buf_dir = self.root / "buf_r14_ret"
        ram_pres = RamBufferGuard(
            buffer_dir=buf_dir,
            max_disk_mb=64,
            auto_cleanup=True,
            prefer_ram_disk=False,
            preserved_channels=["Archive Stage"],
        )
        bind_cross_process_buffer_protection(self.store, ram_pres)
        sess = self.store.create_session(title="R14Retain", channel_name="Archive Stage", domain_pack="tech")

        # 1. Failed direct ASR leaves status='retained' (NOT completed) -> eligible for retry while retaining eviction immunity
        f_fail = buf_dir / "fail_direct.wav"
        f_fail.write_bytes(b"RIFF" + b"1" * 512)
        st_f = f_fail.stat()
        sha_f = compute_file_sha256(f_fail)
        pipe_fail = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=_FailingASR())
        pipe_fail.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            pipe_fail.process_segment(sess["session_id"], f_fail, cleanup_source=True, source_identity=None)
        self.assertFalse(self.store.is_watched_file_processed(f_fail, st_f.st_size, st_f.st_mtime_ns, sha256=sha_f))
        retry_claim = self.store.claim_watched_file(f_fail, st_f.st_size, st_f.st_mtime_ns, sess["session_id"], sha256=sha_f)
        self.assertIsNotNone(retry_claim, "Failed direct retained ASR MUST remain eligible for watcher retry")
        self.store.release_watched_file_claim(f_fail, claim_id=retry_claim["claim_id"])

        # 2. Successful direct ASR atomically completes matching retained generation -> blocks identical-generation claim!
        f_ok = buf_dir / "ok_direct.wav"
        f_ok.write_bytes(b"RIFF" + b"2" * 512)
        st_ok = f_ok.stat()
        sha_ok = compute_file_sha256(f_ok)
        pipe_ok = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe_ok.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        res_ok = pipe_ok.process_segment(sess["session_id"], f_ok, cleanup_source=True, source_identity=None)
        self.assertGreater(res_ok["ingested_count"], 0)
        self.assertTrue(f_ok.is_file())
        self.assertTrue(self.store.is_watched_file_processed(f_ok, st_ok.st_size, st_ok.st_mtime_ns, sha256=sha_ok))
        self.assertIsNone(
            self.store.claim_watched_file(f_ok, st_ok.st_size, st_ok.st_mtime_ns, sess["session_id"], sha256=sha_ok),
            "Identical generation after successful direct ASR MUST be rejected by watcher claims",
        )

        # 3. Replacement generation at the same path remains eligible for ingestion!
        f_ok.write_bytes(b"RIFF" + b"3" * 512)
        os.utime(f_ok, ns=(st_ok.st_atime_ns, st_ok.st_mtime_ns))
        st_rep = f_ok.stat()
        sha_rep = compute_file_sha256(f_ok)
        rep_claim = self.store.claim_watched_file(f_ok, st_rep.st_size, st_rep.st_mtime_ns, sess["session_id"], sha256=sha_rep)
        self.assertIsNotNone(rep_claim, "Replacement generation at same path MUST remain eligible for ingestion")
        self.store.release_watched_file_claim(f_ok, claim_id=rep_claim["claim_id"])

        # 4. Concurrent active watcher claim ('claiming' + claim_id) is NEVER overwritten by a direct local commit!
        f_conc = buf_dir / "concurrent_watcher.wav"
        f_conc.write_bytes(b"RIFF" + b"4" * 512)
        st_c = f_conc.stat()
        sha_c = compute_file_sha256(f_conc)
        active_claim = self.store.claim_watched_file(
            f_conc,
            st_c.st_size,
            st_c.st_mtime_ns,
            sess["session_id"],
            sha256=sha_c,
            retain_original=True,
        )
        assert active_claim is not None
        pipe_ok.process_segment(sess["session_id"], f_conc, cleanup_source=True, source_identity=None)
        with self.store._connect() as conn:
            row = conn.execute("SELECT status, claim_id, retain_original FROM watched_files WHERE file_path = ?", (str(f_conc.resolve()),)).fetchone()
        self.assertEqual(row["status"], "claiming")
        self.assertEqual(row["claim_id"], active_claim["claim_id"])
        self.assertEqual(row["retain_original"], 1)

    def test_r15_p1_01_direct_retained_replacement_and_failed_claim_retry_complete_without_duplicates(self) -> None:
        """Direct success on equal-size/mtime replacement B or after failed watcher claim completes generation cleanly."""
        from livescribe.workers import bind_cross_process_buffer_protection

        buf_dir = self.root / "buf_r15_ret"
        ram_pres = RamBufferGuard(
            buffer_dir=buf_dir,
            max_disk_mb=64,
            auto_cleanup=True,
            prefer_ram_disk=False,
            preserved_channels=["Archive Stage"],
        )
        bind_cross_process_buffer_protection(self.store, ram_pres)
        sess = self.store.create_session(title="R15DirectRet", channel_name="Archive Stage", domain_pack="tech")

        pipe_ok = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe_ok.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        pipe_fail = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=_FailingASR())
        pipe_fail.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]

        # 1. Direct success A -> replace with B (IDENTICAL size & mtime, different SHA-256) -> failed direct B stays
        #    retained & retryable -> direct success B completes B and rejects duplicate watcher claim B!
        f_slot = buf_dir / "slot_replace.wav"
        f_slot.write_bytes(b"RIFF" + b"A" * 512)
        st_a = f_slot.stat()
        pipe_ok.process_segment(sess["session_id"], f_slot, cleanup_source=True, source_identity=None)

        # Replace with B: IDENTICAL size + IDENTICAL mtime_ns + DIFFERENT SHA-256!
        f_slot.write_bytes(b"RIFF" + b"B" * 512)
        os.utime(f_slot, ns=(st_a.st_atime_ns, st_a.st_mtime_ns))
        st_b = f_slot.stat()
        sha_b = compute_file_sha256(f_slot)
        self.assertEqual(st_b.st_size, st_a.st_size)
        self.assertEqual(st_b.st_mtime_ns, st_a.st_mtime_ns)

        # 3 (from required regressions): Failed direct processing of replacement B leaves B retained & retryable
        #    while preserving eviction immunity in retained_paths without clobbering prior completion state
        with self.assertRaises(RuntimeError):
            pipe_fail.process_segment(sess["session_id"], f_slot, cleanup_source=True, source_identity=None)
        self.assertFalse(self.store.is_watched_file_processed(f_slot, st_b.st_size, st_b.st_mtime_ns, sha256=sha_b))
        self.assertTrue(self.store.is_path_retained(f_slot))
        snap_prot = self.store.buffer_protection_snapshot()
        self.assertIn(str(f_slot.resolve()), snap_prot["immutable_abs"])

        # Now direct success B -> completes B atomically and rejects duplicate watcher claim B!
        res_b = pipe_ok.process_segment(sess["session_id"], f_slot, cleanup_source=True, source_identity=None)
        self.assertGreater(res_b["ingested_count"], 0)
        self.assertTrue(self.store.is_watched_file_processed(f_slot, st_b.st_size, st_b.st_mtime_ns, sha256=sha_b))
        self.assertIsNone(
            self.store.claim_watched_file(f_slot, st_b.st_size, st_b.st_mtime_ns, sess["session_id"], sha256=sha_b),
            "Duplicate watcher claim for completed replacement B MUST be rejected",
        )

        # 2. Watcher claim -> release as failed -> direct success for SAME generation -> reject duplicate watcher claim!
        f_retry = buf_dir / "failed_claim_direct_retry.wav"
        f_retry.write_bytes(b"RIFF" + b"R" * 512)
        st_r = f_retry.stat()
        sha_r = compute_file_sha256(f_retry)
        c_r = self.store.claim_watched_file(
            f_retry,
            st_r.st_size,
            st_r.st_mtime_ns,
            sess["session_id"],
            sha256=sha_r,
            retain_original=True,
        )
        assert c_r is not None
        self.store.release_watched_file_claim(f_retry, claim_id=c_r["claim_id"])

        res_r = pipe_ok.process_segment(sess["session_id"], f_retry, cleanup_source=True, source_identity=None)
        self.assertGreater(res_r["ingested_count"], 0)
        self.assertTrue(self.store.is_watched_file_processed(f_retry, st_r.st_size, st_r.st_mtime_ns, sha256=sha_r))
        self.assertIsNone(
            self.store.claim_watched_file(f_retry, st_r.st_size, st_r.st_mtime_ns, sess["session_id"], sha256=sha_r),
            "Duplicate watcher claim after direct success on previously failed claim MUST be rejected",
        )

    def test_r16_p1_01_concurrent_watcher_a_and_direct_replacement_b_prevents_untracked_commit_and_duplicates(self) -> None:
        """Five-step concurrency regression: direct B cannot commit while watcher A owns active claim; after A completes, B ingests once."""
        from livescribe.workers import bind_cross_process_buffer_protection

        buf_dir = self.root / "buf_r16_conc"
        ram_pres = RamBufferGuard(
            buffer_dir=buf_dir,
            max_disk_mb=64,
            auto_cleanup=True,
            prefer_ram_disk=False,
            preserved_channels=["Archive Stage"],
        )
        bind_cross_process_buffer_protection(self.store, ram_pres)
        sess_a = self.store.create_session(title="R16WatchA", channel_name="Archive Stage", domain_pack="tech")
        sess_b = self.store.create_session(title="R16DirectB", channel_name="Archive Stage", domain_pack="tech")

        slot = buf_dir / "shared_slot.wav"
        slot.write_bytes(b"RIFF" + b"A" * 512)
        st_a = slot.stat()
        sha_a = compute_file_sha256(slot)

        # Step 1: Watcher claims A and pauses AFTER private snapshot copy (mid-ASR)
        watcher_snapshotted = threading.Event()
        watcher_resume = threading.Event()
        watcher_errors: list[Exception] = []

        class _PausedWatcherASR:
            name = "paused_a"
            model_name = "m"

            def transcribe(self, audio_path: Path, *, language: str = "auto", initial_prompt: str = "") -> ASRResult:
                watcher_snapshotted.set()
                watcher_resume.wait(timeout=5.0)
                return ASRResult(
                    segments=[ASRSegment(start=0.0, end=3.0, text="generation A text")],
                    backend="paused_a",
                    model="m",
                )

        pipe_w = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=_PausedWatcherASR())
        pipe_w.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        claim_a = self.store.claim_watched_file(
            slot,
            st_a.st_size,
            st_a.st_mtime_ns,
            sess_a["session_id"],
            sha256=sha_a,
            retain_original=True,
        )
        assert claim_a is not None

        def _run_watcher_a() -> None:
            try:
                pipe_w.process_segment(
                    sess_a["session_id"],
                    slot,
                    cleanup_source=True,
                    source_identity=(slot, st_a.st_size, st_a.st_mtime_ns, sha_a, claim_a["claim_id"]),
                )
            except Exception as exc:
                watcher_errors.append(exc)

        t_a = threading.Thread(target=_run_watcher_a, daemon=True)
        t_a.start()
        self.assertTrue(watcher_snapshotted.wait(timeout=5.0))

        # Step 2: Replace A with B using IDENTICAL size and IDENTICAL mtime_ns but different SHA-256!
        slot.write_bytes(b"RIFF" + b"B" * 512)
        os.utime(slot, ns=(st_a.st_atime_ns, st_a.st_mtime_ns))
        st_b = slot.stat()
        sha_b = compute_file_sha256(slot)
        self.assertNotEqual(sha_b, sha_a)

        # Step 3: Direct transcription of B MUST roll back with retryable PermissionError (0 segments committed!)
        pipe_direct_b = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe_direct_b.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        with self.assertRaises(PermissionError):
            pipe_direct_b.process_segment(sess_b["session_id"], slot, cleanup_source=True, source_identity=None)
        self.assertEqual(len(self.store.get_segments(sess_b["session_id"])), 0, "Conflicting direct B MUST commit 0 segments")

        # Step 4: Watcher finishes A cleanly from its verified private snapshot
        watcher_resume.set()
        t_a.join(timeout=5.0)
        self.assertEqual(watcher_errors, [])
        self.assertEqual(len(self.store.get_segments(sess_a["session_id"])), 1)
        self.assertTrue(self.store.is_watched_file_processed(slot, st_a.st_size, st_a.st_mtime_ns, sha256=sha_a))

        # Step 5: Now retry direct B -> commits B ONCE and marks B completed so subsequent watcher scan rejects duplicates!
        res_b = pipe_direct_b.process_segment(sess_b["session_id"], slot, cleanup_source=True, source_identity=None)
        self.assertGreater(res_b["ingested_count"], 0)
        self.assertTrue(self.store.is_watched_file_processed(slot, st_b.st_size, st_b.st_mtime_ns, sha256=sha_b))
        self.assertIsNone(
            self.store.claim_watched_file(slot, st_b.st_size, st_b.st_mtime_ns, sess_b["session_id"], sha256=sha_b),
            "Watcher MUST reject duplicate ingestion of B after B committed cleanly",
        )

    def test_r17_p1_01_stale_direct_retention_cannot_invalidate_newer_completed_generation(self) -> None:
        """Stale pre-ASR retention intent from Direct A cannot overwrite/invalidate Watcher B's newer completion, and preserves eviction immunity."""
        from livescribe.workers import bind_cross_process_buffer_protection

        buf_dir = self.root / "buf_r17_stale_ret"
        ram_pres = RamBufferGuard(
            buffer_dir=buf_dir,
            max_disk_mb=64,
            auto_cleanup=True,
            prefer_ram_disk=False,
            preserved_channels=["Archive Stage"],
        )
        bind_cross_process_buffer_protection(self.store, ram_pres)
        sess_b = self.store.create_session(title="R17WatchB", channel_name="Archive Stage", domain_pack="tech")
        sess_a = self.store.create_session(title="R17DirectA", channel_name="Archive Stage", domain_pack="tech")

        slot = buf_dir / "slot.wav"
        slot.write_bytes(b"RIFF" + b"A" * 512)
        st_a = slot.stat()
        sha_a = compute_file_sha256(slot)

        class _StaticTextASR:
            def __init__(self, label: str) -> None:
                self.label = label
                self.name = f"static_{label}"
                self.model_name = "m"

            def transcribe(self, audio_path: Path, *, language: str = "auto", initial_prompt: str = "") -> ASRResult:
                return ASRResult(
                    segments=[ASRSegment(start=0.0, end=3.0, text=self.label)],
                    backend=self.name,
                    model="m",
                )

        # Scenario 1 (exact 6-step R17-P1-01 sequence):
        # 1. Direct A hashes A and pauses BEFORE mark_retained_original().
        # 2. Disk slot.wav is replaced with B (identical size & mtime, different SHA-256).
        # 3. Watcher processes B cleanly and commits B.
        # 4. Direct A resumes mark_retained_original() -> MUST NOT invalidate B's completion.
        # 5. Direct A snapshot SHA verification detects replacement and aborts Direct A, while slot.wav stays eviction-protected.
        # 6. Next watcher scan rejects duplicate B -> B has EXACTLY one transcript ['B'].
        pipe_watch_b = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=_StaticTextASR("B"))
        pipe_watch_b.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        pipe_direct_a = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=_StaticTextASR("A"))
        pipe_direct_a.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]

        real_mark_ret = self.store.mark_retained_original
        injected = {"done": False}
        b_meta: dict[str, Any] = {}

        def _delayed_mark_retained(*args: Any, **kwargs: Any) -> Any:
            if not injected["done"]:
                injected["done"] = True
                # Step 2: Replace A -> B with IDENTICAL size & mtime_ns, different SHA-256
                slot.write_bytes(b"RIFF" + b"B" * 512)
                os.utime(slot, ns=(st_a.st_atime_ns, st_a.st_mtime_ns))
                st_b = slot.stat()
                sha_b = compute_file_sha256(slot)
                self.assertEqual(st_b.st_size, st_a.st_size)
                self.assertEqual(st_b.st_mtime_ns, st_a.st_mtime_ns)
                self.assertNotEqual(sha_b, sha_a)
                b_meta["size"] = st_b.st_size
                b_meta["mtime_ns"] = st_b.st_mtime_ns
                b_meta["sha256"] = sha_b

                # Step 3: Watcher claims and commits B before Direct A persists retention
                claim_b = self.store.claim_watched_file(
                    slot,
                    st_b.st_size,
                    st_b.st_mtime_ns,
                    sess_b["session_id"],
                    sha256=sha_b,
                    retain_original=True,
                )
                assert claim_b is not None
                pipe_watch_b.process_segment(
                    sess_b["session_id"],
                    slot,
                    cleanup_source=True,
                    source_identity=(slot, st_b.st_size, st_b.st_mtime_ns, sha_b, claim_b["claim_id"]),
                )
            # Step 4: Delayed Direct A now executes mark_retained_original()
            return real_mark_ret(*args, **kwargs)

        with mock.patch.object(self.store, "mark_retained_original", side_effect=_delayed_mark_retained):
            with self.assertRaises(RuntimeError) as ctx:
                pipe_direct_a.process_segment(sess_a["session_id"], slot, cleanup_source=True, source_identity=None)
        self.assertIn("Source file changed before local transcription", str(ctx.exception))

        # Step 5 & 6: B remains completed, eviction-protected, and watcher rejects duplicate B -> ['B'] only!
        self.assertTrue(self.store.is_path_retained(slot))
        evicted, reason = self.store.evict_buffer_file_serialized(slot, buffer_dir=buf_dir, allow_queued_eviction=True)
        self.assertFalse(evicted)
        self.assertEqual(reason, "immutable_retained_path")
        self.assertTrue(
            self.store.is_watched_file_processed(slot, b_meta["size"], b_meta["mtime_ns"], sha256=b_meta["sha256"]),
            "B completion MUST remain intact after delayed Direct A retention intent",
        )
        self.assertIsNone(
            self.store.claim_watched_file(
                slot,
                b_meta["size"],
                b_meta["mtime_ns"],
                sess_b["session_id"],
                sha256=b_meta["sha256"],
            ),
            "Next watcher scan MUST reject duplicate B",
        )
        self.assertEqual([s["text"] for s in self.store.get_segments(sess_b["session_id"])], ["B"])

        # Scenario 2 (post-ASR out-of-order completion): Direct C snapshots C -> replaced by D -> Watcher commits D ->
        # Direct C commits C -> BOTH C and D remain durably completed so next watcher scan STILL rejects D!
        slot2 = buf_dir / "slot_post_asr.wav"
        slot2.write_bytes(b"RIFF" + b"C" * 512)
        st_c = slot2.stat()
        sha_c = compute_file_sha256(slot2)
        d_meta: dict[str, Any] = {}
        sess_c = self.store.create_session(title="R17DirectC", channel_name="Archive Stage", domain_pack="tech")
        sess_d = self.store.create_session(title="R17WatchD", channel_name="Archive Stage", domain_pack="tech")

        class _InterleavingCASR:
            name = "interleave_c"
            model_name = "m"

            def transcribe(self, audio_path: Path, *, language: str = "auto", initial_prompt: str = "") -> ASRResult:
                slot2.write_bytes(b"RIFF" + b"D" * 512)
                os.utime(slot2, ns=(st_c.st_atime_ns, st_c.st_mtime_ns))
                st_d = slot2.stat()
                sha_d = compute_file_sha256(slot2)
                d_meta["size"] = st_d.st_size
                d_meta["mtime_ns"] = st_d.st_mtime_ns
                d_meta["sha256"] = sha_d
                claim_d = self_outer.store.claim_watched_file(
                    slot2,
                    st_d.st_size,
                    st_d.st_mtime_ns,
                    sess_d["session_id"],
                    sha256=sha_d,
                    retain_original=True,
                )
                assert claim_d is not None
                pipe_d = TranscriptionPipeline(self_outer.store, ram_pres, self_outer.glossary, self_outer.config, asr_adapter=_StaticTextASR("D"))
                pipe_d.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
                pipe_d.process_segment(
                    sess_d["session_id"],
                    slot2,
                    cleanup_source=True,
                    source_identity=(slot2, st_d.st_size, st_d.st_mtime_ns, sha_d, claim_d["claim_id"]),
                )
                return ASRResult(segments=[ASRSegment(start=0.0, end=3.0, text="C")], backend="interleave_c", model="m")

        self_outer = self
        pipe_c = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=_InterleavingCASR())
        pipe_c.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        pipe_c.process_segment(sess_c["session_id"], slot2, cleanup_source=True, source_identity=None)

        self.assertTrue(self.store.is_watched_file_processed(slot2, st_c.st_size, st_c.st_mtime_ns, sha256=sha_c))
        self.assertTrue(self.store.is_watched_file_processed(slot2, d_meta["size"], d_meta["mtime_ns"], sha256=d_meta["sha256"]))
        self.assertIsNone(
            self.store.claim_watched_file(
                slot2,
                d_meta["size"],
                d_meta["mtime_ns"],
                sess_d["session_id"],
                sha256=d_meta["sha256"],
            ),
            "Out-of-order Direct C commit MUST NOT invalidate Watcher D completion",
        )
        self.assertEqual([s["text"] for s in self.store.get_segments(sess_d["session_id"])], ["D"])

    def test_r18_p1_01_same_generation_concurrent_direct_watcher_and_worker_never_duplicate_segments_or_cursor(self) -> None:
        """All 4 same-generation concurrent orderings enforce atomic exactly-once segment commit and cursor advancement."""
        from livescribe.workers import bind_cross_process_buffer_protection

        buf_dir = self.root / "buf_r18_idem"
        ram_pres = RamBufferGuard(
            buffer_dir=buf_dir,
            max_disk_mb=64,
            auto_cleanup=True,
            prefer_ram_disk=False,
            preserved_channels=["Archive Stage"],
        )
        bind_cross_process_buffer_protection(self.store, ram_pres)

        class _LabelASR:
            def __init__(self, label: str) -> None:
                self.label = label
                self.name = f"lbl_{label}"
                self.model_name = "m"

            def transcribe(self, audio_path: Path, *, language: str = "auto", initial_prompt: str = "") -> ASRResult:
                return ASRResult(
                    segments=[ASRSegment(start=0.0, end=4.0, text=self.label)],
                    backend=self.name,
                    model="m",
                )

        # 1. Watcher claims E -> Direct commits E -> Watcher fails -> Watcher retries E -> MUST reject duplicate!
        sess_e = self.store.create_session(title="R18OrderE", channel_name="Archive Stage", domain_pack="tech")
        f_e = buf_dir / "gen_e.wav"
        f_e.write_bytes(b"RIFF" + b"E" * 512)
        st_e = f_e.stat()
        sha_e = compute_file_sha256(f_e)
        claim_e = self.store.claim_watched_file(
            f_e, st_e.st_size, st_e.st_mtime_ns, sess_e["session_id"], sha256=sha_e, retain_original=True
        )
        assert claim_e is not None
        pipe_e = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=_LabelASR("e"))
        pipe_e.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        res_e = pipe_e.process_segment(sess_e["session_id"], f_e, cleanup_source=True, source_identity=None)
        self.assertEqual(res_e["ingested_count"], 1)
        self.assertTrue(self.store.is_watched_file_processed(f_e, st_e.st_size, st_e.st_mtime_ns, sha256=sha_e))
        # Watcher fails and releases claim -> next scan MUST NOT reclaim E!
        self.store.release_watched_file_claim(f_e, claim_id=claim_e["claim_id"])
        self.assertTrue(self.store.is_watched_file_processed(f_e, st_e.st_size, st_e.st_mtime_ns, sha256=sha_e))
        self.assertIsNone(
            self.store.claim_watched_file(f_e, st_e.st_size, st_e.st_mtime_ns, sess_e["session_id"], sha256=sha_e),
            "Failed watcher retry MUST be rejected after Direct already committed E",
        )
        self.assertEqual([s["text"] for s in self.store.get_segments(sess_e["session_id"])], ["e"])

        # 2. Watcher commits F -> delayed Direct commits F -> MUST NOT duplicate segments or advance cursor twice!
        sess_f = self.store.create_session(title="R18OrderF", channel_name="Archive Stage", domain_pack="tech")
        f_f = buf_dir / "gen_f.wav"
        f_f.write_bytes(b"RIFF" + b"F" * 512)
        st_f = f_f.stat()
        sha_f = compute_file_sha256(f_f)
        claim_f = self.store.claim_watched_file(
            f_f, st_f.st_size, st_f.st_mtime_ns, sess_f["session_id"], sha256=sha_f, retain_original=True
        )
        assert claim_f is not None
        pipe_f = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=_LabelASR("f"))
        pipe_f.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        pipe_f.process_segment(
            sess_f["session_id"],
            f_f,
            cleanup_source=True,
            source_identity=(f_f, st_f.st_size, st_f.st_mtime_ns, sha_f, claim_f["claim_id"]),
        )
        cursor_f_before = self.store.get_session_timeline_cursor(sess_f["session_id"])
        res_f_dup = pipe_f.process_segment(sess_f["session_id"], f_f, cleanup_source=True, source_identity=None)
        self.assertEqual(res_f_dup["ingested_count"], 0)
        self.assertEqual([s["text"] for s in self.store.get_segments(sess_f["session_id"])], ["f"])
        self.assertEqual(self.store.get_session_timeline_cursor(sess_f["session_id"]), cursor_f_before)

        # 3. Watcher claims G -> Direct commits G -> Watcher commits G -> MUST NOT duplicate segments or advance cursor twice!
        sess_g = self.store.create_session(title="R18OrderG", channel_name="Archive Stage", domain_pack="tech")
        f_g = buf_dir / "gen_g.wav"
        f_g.write_bytes(b"RIFF" + b"G" * 512)
        st_g = f_g.stat()
        sha_g = compute_file_sha256(f_g)
        claim_g = self.store.claim_watched_file(
            f_g, st_g.st_size, st_g.st_mtime_ns, sess_g["session_id"], sha256=sha_g, retain_original=True
        )
        assert claim_g is not None
        pipe_g = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=_LabelASR("g"))
        pipe_g.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        res_g_direct = pipe_g.process_segment(sess_g["session_id"], f_g, cleanup_source=True, source_identity=None)
        self.assertEqual(res_g_direct["ingested_count"], 1)
        cursor_g_after_direct = self.store.get_session_timeline_cursor(sess_g["session_id"])
        res_g_watch = pipe_g.process_segment(
            sess_g["session_id"],
            f_g,
            cleanup_source=True,
            source_identity=(f_g, st_g.st_size, st_g.st_mtime_ns, sha_g, claim_g["claim_id"]),
        )
        self.assertEqual(res_g_watch["ingested_count"], 0)
        self.assertEqual([s["text"] for s in self.store.get_segments(sess_g["session_id"])], ["g"])
        self.assertEqual(self.store.get_session_timeline_cursor(sess_g["session_id"]), cursor_g_after_direct)

        # 4. Distributed Worker path: Watcher claims H & dispatches worker task -> Direct commits H -> Worker completes H -> 0 duplicate segments!
        sess_h = self.store.create_session(title="R18OrderH", channel_name="Archive Stage", domain_pack="tech")
        f_h = buf_dir / "gen_h.wav"
        f_h.write_bytes(b"RIFF" + b"H" * 512)
        st_h = f_h.stat()
        sha_h = compute_file_sha256(f_h)
        claim_h = self.store.claim_watched_file(
            f_h, st_h.st_size, st_h.st_mtime_ns, sess_h["session_id"], sha256=sha_h, retain_original=True
        )
        assert claim_h is not None
        self.store.upsert_worker(
            worker_id="wk_r18",
            display_name="GPU-R18",
            gpu_class="rtx",
            gpu_score=90,
            max_concurrency=1,
            asr_backend="mock",
            platform="linux",
            token_hash="hash_r18",
        )
        staged = self.store.enqueue_worker_task(
            session_id=sess_h["session_id"],
            chunk_index=0,
            segment_rel_path="queued/h.wav",
            domain_pack="tech",
            time_offset_sec=0.0,
            duration_sec=10.0,
            overlap_sec=0.0,
            source_file_path=str(f_h.resolve()),
            source_size_bytes=st_h.st_size,
            source_mtime_ns=st_h.st_mtime_ns,
            source_sha256=sha_h,
            source_claim_id=claim_h["claim_id"],
            delete_original_on_complete=False,
            initial_status="staging",
        )
        self.store.publish_staged_worker_task(staged["task_id"], duration_sec=10.0, overlap_sec=0.0)
        leased = self.store.lease_next_task("wk_r18")
        assert leased is not None and leased["task_id"] == staged["task_id"]

        # Direct commits H first
        pipe_h = TranscriptionPipeline(self.store, ram_pres, self.glossary, self.config, asr_adapter=_LabelASR("h"))
        pipe_h.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        res_h_direct = pipe_h.process_segment(sess_h["session_id"], f_h, cleanup_source=True, source_identity=None)
        self.assertEqual(res_h_direct["ingested_count"], 1)
        cursor_h_after_direct = self.store.get_session_timeline_cursor(sess_h["session_id"])

        # Worker finishes H after Direct committed -> idempotent completion with 0 duplicate segments & unchanged cursor!
        done_task, ingested_w, dup_w = self.store.complete_worker_task_atomic(
            leased["task_id"],
            worker_id="wk_r18",
            lease_token=leased["lease_token"],
            segments=[{"start_sec": 10.0, "end_sec": 20.0, "text": "h", "raw_text": "h"}],
        )
        self.assertEqual(done_task["status"], "completed")
        self.assertEqual(ingested_w, 0)
        self.assertTrue(dup_w)
        self.assertEqual([s["text"] for s in self.store.get_segments(sess_h["session_id"])], ["h"])
        self.assertEqual(self.store.get_session_timeline_cursor(sess_h["session_id"]), cursor_h_after_direct)

    def test_r19_p1_01_and_p1_02_non_retained_dedup_and_cli_repeat_export_never_empty(self) -> None:
        """Non-retained direct/distributed paths enforce generation dedup, and repeated CLI transcribe never writes an empty export."""
        import argparse
        import io
        from contextlib import redirect_stdout
        from livescribe.cli import _run_transcribe
        from livescribe.workers import bind_cross_process_buffer_protection

        class _LabelASR:
            def __init__(self, label: str) -> None:
                self.label = label
                self.name = f"lbl_{label}"
                self.model_name = "m"

            def transcribe(self, audio_path: Path, *, language: str = "auto", initial_prompt: str = "") -> ASRResult:
                return ASRResult(
                    segments=[ASRSegment(start=0.0, end=4.0, text=self.label)],
                    backend=self.name,
                    model="m",
                )

        # R19-P1-01 (a): Non-retained (auto_cleanup=True, non-preserved) Watcher commit -> Direct identical generation -> 0 duplicates & unchanged cursor!
        buf_dir = self.root / "buf_r19_nonret"
        ram_auto = RamBufferGuard(
            buffer_dir=buf_dir,
            max_disk_mb=64,
            auto_cleanup=True,
            prefer_ram_disk=False,
            preserved_channels=[],
        )
        bind_cross_process_buffer_protection(self.store, ram_auto)
        sess_nr = self.store.create_session(title="R19NonRet", channel_name="Regular Stage", domain_pack="tech")
        f_nr = buf_dir / "nonret.wav"
        f_nr.write_bytes(b"RIFF" + b"N" * 512)
        st_nr = f_nr.stat()
        sha_nr = compute_file_sha256(f_nr)

        claim_nr = self.store.claim_watched_file(
            f_nr, st_nr.st_size, st_nr.st_mtime_ns, sess_nr["session_id"], sha256=sha_nr, retain_original=False
        )
        assert claim_nr is not None
        pipe_nr = TranscriptionPipeline(self.store, ram_auto, self.glossary, self.config, asr_adapter=_LabelASR("nonret-once"))
        pipe_nr.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        pipe_nr.process_segment(
            sess_nr["session_id"],
            f_nr,
            cleanup_source=False,
            source_identity=(f_nr, st_nr.st_size, st_nr.st_mtime_ns, sha_nr, claim_nr["claim_id"]),
        )
        cursor_nr_1 = self.store.get_session_timeline_cursor(sess_nr["session_id"])
        res_nr_dup = pipe_nr.process_segment(sess_nr["session_id"], f_nr, cleanup_source=False, source_identity=None)
        self.assertTrue(res_nr_dup["duplicate"])
        self.assertEqual(res_nr_dup["ingested_count"], 0)
        self.assertEqual([s["text"] for s in self.store.get_segments(sess_nr["session_id"])], ["nonret-once"])
        self.assertEqual(self.store.get_session_timeline_cursor(sess_nr["session_id"]), cursor_nr_1)
        self.assertFalse(self.store.is_path_retained(f_nr), "Non-retained dedup MUST NOT falsely mark path retained")

        # R19-P1-01 (b): Direct non-retained external file -> Watcher scans identical generation -> rejected!
        ext_dir = self.root / "ext_r19"
        ext_dir.mkdir(parents=True, exist_ok=True)
        f_ext = ext_dir / "ext_talk.wav"
        f_ext.write_bytes(b"RIFF" + b"X" * 512)
        st_ext = f_ext.stat()
        sha_ext = compute_file_sha256(f_ext)
        sess_ext = self.store.create_session(title="R19Ext", channel_name="Regular Stage", domain_pack="tech")
        res_ext = pipe_nr.process_segment(sess_ext["session_id"], f_ext, cleanup_source=False, source_identity=None)
        self.assertFalse(res_ext["duplicate"])
        self.assertEqual(res_ext["ingested_count"], 1)
        self.assertTrue(self.store.is_watched_file_processed(f_ext, st_ext.st_size, st_ext.st_mtime_ns, sha256=sha_ext))
        self.assertIsNone(
            self.store.claim_watched_file(f_ext, st_ext.st_size, st_ext.st_mtime_ns, sess_ext["session_id"], sha256=sha_ext)
        )

        # R19-P1-01 (c): Direct distributed worker task (no source_claim_id) commits -> duplicate Direct commits 0 segments!
        f_dist = buf_dir / "direct_dist.wav"
        f_dist.write_bytes(b"RIFF" + b"D" * 512)
        st_d = f_dist.stat()
        sha_d = compute_file_sha256(f_dist)
        sess_d = self.store.create_session(title="R19DistDirect", channel_name="Regular Stage", domain_pack="tech")
        self.store.upsert_worker(
            worker_id="wk_r19",
            display_name="GPU-R19",
            gpu_class="rtx",
            gpu_score=90,
            max_concurrency=1,
            asr_backend="mock",
            platform="linux",
            token_hash="hash_r19",
        )
        t_dist = self.store.enqueue_worker_task(
            session_id=sess_d["session_id"],
            chunk_index=0,
            segment_rel_path="queued/direct_dist.wav",
            domain_pack="tech",
            time_offset_sec=0.0,
            duration_sec=10.0,
            overlap_sec=0.0,
            source_file_path=str(f_dist.resolve()),
            source_size_bytes=st_d.st_size,
            source_mtime_ns=st_d.st_mtime_ns,
            source_sha256=sha_d,
            source_claim_id="",
            delete_original_on_complete=False,
            initial_status="pending",
        )
        leased_d = self.store.lease_next_task("wk_r19")
        assert leased_d is not None and leased_d["task_id"] == t_dist["task_id"]
        _, ing_d, dup_d = self.store.complete_worker_task_atomic(
            leased_d["task_id"],
            worker_id="wk_r19",
            lease_token=leased_d["lease_token"],
            segments=[{"start_sec": 0.0, "end_sec": 4.0, "text": "dist-direct"}],
        )
        self.assertEqual(ing_d, 1)
        self.assertFalse(dup_d)
        res_d_dup = pipe_nr.process_segment(sess_d["session_id"], f_dist, cleanup_source=False, source_identity=None)
        self.assertTrue(res_d_dup["duplicate"])
        self.assertEqual(res_d_dup["ingested_count"], 0)
        self.assertEqual([s["text"] for s in self.store.get_segments(sess_d["session_id"])], ["dist-direct"])

        # R19-P1-02: Repeated CLI transcribe (pre-check path AND concurrent-race path) MUST export existing transcript, NEVER empty ''!
        import wave

        cli_data = self.root / "cli_r19_data"
        cli_audio = self.root / "cli_talk.wav"
        with wave.open(str(cli_audio), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 16000)
        out_txt = self.root / "cli_out.txt"

        cli_args = argparse.Namespace(
            file=str(cli_audio),
            data_dir=str(cli_data),
            max_disk_mb=64,
            asr_backend="mock",
            title="CLI Repeat Talk",
            channel="Archive Stage",
            domain="tech",
            analyze=False,
            output=str(out_txt),
        )

        # First CLI run -> creates session, inserts segments, writes non-empty out_txt
        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            rc1 = _run_transcribe(cli_args)
        self.assertEqual(rc1, 0)
        payload1 = json.loads(buf1.getvalue())
        self.assertFalse(payload1.get("duplicate", False))
        txt1 = out_txt.read_text(encoding="utf-8")
        self.assertTrue(txt1.strip(), "First CLI export must be non-empty")

        # Second CLI run (same file & same -o out_txt) -> resolves to existing session, NEVER overwrites out_txt with ''!
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = _run_transcribe(cli_args)
        self.assertEqual(rc2, 0)
        payload2 = json.loads(buf2.getvalue())
        self.assertTrue(payload2["duplicate"])
        self.assertEqual(payload2["session_id"], payload1["session_id"])
        txt2 = out_txt.read_text(encoding="utf-8")
        self.assertEqual(txt2, txt1, "Repeated CLI transcribe MUST preserve full transcript, never overwrite with empty")

        # Concurrent-race CLI path: pre-check misses, process_segment returns duplicate -> cleans up throwaway session & exports real transcript!
        cli_store = LiveScribeStore(cli_data / "livescribe.sqlite3")
        sessions_before = len(cli_store.list_sessions())
        buf3 = io.StringIO()
        with mock.patch.object(LiveScribeStore, "get_completed_generation", return_value=None):
            with redirect_stdout(buf3):
                rc3 = _run_transcribe(cli_args)
        self.assertEqual(rc3, 0)
        payload3 = json.loads(buf3.getvalue())
        self.assertTrue(payload3["duplicate"])
        self.assertEqual(payload3["session_id"], payload1["session_id"])
        self.assertEqual(out_txt.read_text(encoding="utf-8"), txt1)
        self.assertEqual(len(cli_store.list_sessions()), sessions_before, "Concurrent duplicate CLI run must not leave ghost empty session")

    def test_r20_p1_01_and_p1_02_duplicate_worker_cursor_and_cli_empty_transcript_guard(self) -> None:
        """Duplicate worker/watch completions never inflate reconstructed/backfilled cursors, and CLI duplicate export never overwrites output with empty content."""
        import argparse
        import io
        import wave
        from contextlib import redirect_stdout
        from livescribe.cli import _run_transcribe

        # R20-P1-01: Direct commits gen A (0..10s) -> Duplicate worker task at offset 10..20s completes ->
        # immediate cursor, get_session_timeline_cursor(), AND schema-reinitialized media_cursor_sec ALL stay 10.0s!
        sess = self.store.create_session(title="R20Cursor", channel_name="Stage", domain_pack="tech")
        f_dup = self.ram.buffer_dir / "dup_cursor.wav"
        f_dup.write_bytes(b"RIFF" + b"Q" * 512)
        st = f_dup.stat()
        sha = compute_file_sha256(f_dup)

        self.store.add_segments_batch(
            sess["session_id"],
            [{"text": "first chunk", "raw_text": "first chunk", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f_dup, st.st_size, st.st_mtime_ns, sha),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        self.assertEqual(self.store.get_session_timeline_cursor(sess["session_id"]), 10.0)

        self.store.upsert_worker(
            worker_id="wk_r20",
            display_name="GPU-R20",
            gpu_class="rtx",
            gpu_score=90,
            max_concurrency=1,
            asr_backend="mock",
            platform="linux",
            token_hash="hash_r20",
        )
        t_dup = self.store.enqueue_worker_task(
            session_id=sess["session_id"],
            chunk_index=1,
            segment_rel_path="queued/dup_cursor.wav",
            domain_pack="tech",
            time_offset_sec=10.0,
            duration_sec=10.0,
            overlap_sec=0.0,
            source_file_path=str(f_dup.resolve()),
            source_size_bytes=st.st_size,
            source_mtime_ns=st.st_mtime_ns,
            source_sha256=sha,
            source_claim_id="",
            delete_original_on_complete=False,
            initial_status="pending",
        )
        leased = self.store.lease_next_task("wk_r20")
        assert leased is not None and leased["task_id"] == t_dup["task_id"]
        done_t, ing, is_dup = self.store.complete_worker_task_atomic(
            leased["task_id"],
            worker_id="wk_r20",
            lease_token=leased["lease_token"],
            segments=[{"start_sec": 10.0, "end_sec": 14.0, "text": "dup chunk"}],
        )
        self.assertEqual(done_t["status"], "completed")
        self.assertEqual(ing, 0)
        self.assertTrue(is_dup)
        self.assertEqual(self.store.get_session_timeline_cursor(sess["session_id"]), 10.0)

        # Schema re-initialization backfill MUST ALSO stay at 10.0s!
        reinit_store = LiveScribeStore(self.store.db_path)
        with reinit_store._connect() as conn:
            row_s = conn.execute("SELECT media_cursor_sec FROM sessions WHERE session_id = ?", (sess["session_id"],)).fetchone()
        self.assertEqual(float(row_s["media_cursor_sec"]), 10.0)
        self.assertEqual(reinit_store.get_session_timeline_cursor(sess["session_id"]), 10.0)

        # Legitimate non-duplicate silent worker chunk (offset 10..20s) MUST still advance cursor to 20.0s!
        f_sil = self.ram.buffer_dir / "legit_silent.wav"
        f_sil.write_bytes(b"RIFF" + b"S" * 512)
        st_s = f_sil.stat()
        sha_s = compute_file_sha256(f_sil)
        t_sil = self.store.enqueue_worker_task(
            session_id=sess["session_id"],
            chunk_index=2,
            segment_rel_path="queued/legit_silent.wav",
            domain_pack="tech",
            time_offset_sec=10.0,
            duration_sec=10.0,
            overlap_sec=0.0,
            source_file_path=str(f_sil.resolve()),
            source_size_bytes=st_s.st_size,
            source_mtime_ns=st_s.st_mtime_ns,
            source_sha256=sha_s,
            source_claim_id="",
            delete_original_on_complete=False,
            initial_status="pending",
        )
        leased_s = self.store.lease_next_task("wk_r20")
        assert leased_s is not None and leased_s["task_id"] == t_sil["task_id"]
        _, ing_s, is_dup_s = self.store.complete_worker_task_atomic(
            leased_s["task_id"],
            worker_id="wk_r20",
            lease_token=leased_s["lease_token"],
            segments=[],
        )
        self.assertEqual(ing_s, 0)
        self.assertFalse(is_dup_s)
        self.assertEqual(self.store.get_session_timeline_cursor(sess["session_id"]), 20.0)

        # R20-P1-02: Repeated CLI transcribe on a silent (0-segment) committed generation MUST NEVER overwrite existing output!
        cli_data = self.root / "cli_r20_silent_data"
        cli_audio = self.root / "cli_silent.wav"
        with wave.open(str(cli_audio), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 16000)

        st_c = cli_audio.stat()
        sha_c = compute_file_sha256(cli_audio)
        cli_store = LiveScribeStore(cli_data / "livescribe.sqlite3")
        sil_sess = cli_store.create_session(title="SilentSession", channel_name="Stage", domain_pack="tech", status="completed")
        cli_store.add_segments_batch(
            sil_sess["session_id"],
            [],
            direct_generation=(cli_audio, st_c.st_size, st_c.st_mtime_ns, sha_c),
            chunk_end_sec=1.0,
            chunk_duration_sec=1.0,
        )

        sentinel = "EXISTING VALID TRANSCRIPT DO NOT OVERWRITE"
        for ext in (".txt", ".srt", ".md"):
            out_path = self.root / f"preserve_existing{ext}"
            out_path.write_text(sentinel, encoding="utf-8")
            cli_args = argparse.Namespace(
                file=str(cli_audio),
                data_dir=str(cli_data),
                max_disk_mb=64,
                asr_backend="mock",
                title="Repeat Silent",
                channel="Stage",
                domain="tech",
                analyze=False,
                output=str(out_path),
            )
            # Pre-check duplicate branch
            buf_pre = io.StringIO()
            with redirect_stdout(buf_pre):
                rc_pre = _run_transcribe(cli_args)
            self.assertEqual(rc_pre, 2)
            p_pre = json.loads(buf_pre.getvalue())
            self.assertTrue(p_pre["duplicate"])
            self.assertTrue(p_pre["output_skipped"])
            self.assertEqual(out_path.read_text(encoding="utf-8"), sentinel)

            # Concurrent-race duplicate branch
            buf_race = io.StringIO()
            with mock.patch.object(LiveScribeStore, "get_completed_generation", return_value=None):
                with redirect_stdout(buf_race):
                    rc_race = _run_transcribe(cli_args)
            self.assertEqual(rc_race, 2)
            p_race = json.loads(buf_race.getvalue())
            self.assertTrue(p_race["duplicate"])
            self.assertTrue(p_race["output_skipped"])
            self.assertEqual(out_path.read_text(encoding="utf-8"), sentinel)

    def test_r21_p1_01_and_p1_02_watcher_cursor_reconcile_and_legacy_duplicate_migration(self) -> None:
        """Running watcher reconciles cursor after local/distributed duplicates, and legacy DB migration preserves cursor without inflating historical duplicates."""
        import sqlite3

        # R21-P1-01 (local & distributed): Running WatchFolderIngester must NOT inflate cached cursor or next chunk offset!
        watch_dir = self.root / "watch_r21"
        watch_dir.mkdir(parents=True, exist_ok=True)
        sess = self.store.create_session(title="R21Watch", channel_name="Stage", domain_pack="tech")

        class _FixedDurASR:
            name = "fixed_r21"
            model_name = "m"

            def transcribe(self, audio_path: Path, *, language: str = "auto", initial_prompt: str = "") -> ASRResult:
                return ASRResult(
                    segments=[ASRSegment(start=0.0, end=4.0, text=audio_path.stem)],
                    backend="fixed_r21",
                    model="m",
                )

        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=_FixedDurASR())
        pipe.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        watcher = WatchFolderIngester(
            watch_dir,
            pipe,
            domain_pack="tech",
            fixed_session_id=sess["session_id"],
            stability_seconds=0.0,
            delete_after_transcribe=False,
        )

        # Chunk 1 (legitimate, 0..10s)
        f1 = watch_dir / "seg_0001.wav"
        f1.write_bytes(b"RIFF" + b"1" * 512)
        watcher.scan_once(wait_for_stability=True)
        self.assertEqual(self.store.get_session_timeline_cursor(sess["session_id"]), 10.0)
        self.assertEqual(watcher._sessions_by_base[sess["session_id"]][1], 10.0)

        # Chunk 2: Watcher claims f2, Direct commits f2 mid-ASR -> Watcher finishes as duplicate!
        # Both DB cursor AND watcher cache MUST stay at 10.0s (NOT 20.0s)!
        f2 = watch_dir / "seg_0002.wav"
        f2.write_bytes(b"RIFF" + b"2" * 512)
        st2 = f2.stat()
        sha2 = compute_file_sha256(f2)

        real_proc = pipe.process_segment
        injected = {"done": False}

        def _interleave_direct_before_watcher_commit(*args: Any, **kwargs: Any) -> dict[str, Any]:
            if not injected["done"] and Path(args[1]).resolve() == f2.resolve():
                injected["done"] = True
                self.store.add_segments_batch(
                    sess["session_id"],
                    [{"text": "f2-direct", "raw_text": "f2-direct", "start_sec": 0.0, "end_sec": 4.0}],
                    direct_generation=(f2, st2.st_size, st2.st_mtime_ns, sha2),
                    chunk_end_sec=10.0,
                    chunk_duration_sec=10.0,
                )
            return real_proc(*args, **kwargs)

        with mock.patch.object(pipe, "process_segment", side_effect=_interleave_direct_before_watcher_commit):
            res2 = watcher.scan_once(wait_for_stability=True)
        self.assertEqual(len(res2), 1)
        self.assertTrue(res2[0]["duplicate"])
        self.assertEqual(self.store.get_session_timeline_cursor(sess["session_id"]), 10.0)
        self.assertEqual(watcher._sessions_by_base[sess["session_id"]][1], 10.0)

        # Chunk 3 (next legitimate 10s chunk): MUST land at offset 10..20s (NOT 20..30s)!
        f3 = watch_dir / "seg_0003.wav"
        f3.write_bytes(b"RIFF" + b"3" * 512)
        watcher.scan_once(wait_for_stability=True)
        self.assertEqual(self.store.get_session_timeline_cursor(sess["session_id"]), 20.0)
        self.assertEqual(watcher._sessions_by_base[sess["session_id"]][1], 20.0)

        # Distributed duplicate reconciliation: Watcher dispatches f4 at offset 20..30s -> Direct commits f4 at cursor 20s ->
        # Worker completes f4 as duplicate -> next legitimate chunk f5 MUST land at 20..30s (NOT 30..40s)!
        watcher_dist = WatchFolderIngester(
            watch_dir,
            pipe,
            domain_pack="tech",
            fixed_session_id=sess["session_id"],
            stability_seconds=0.0,
            dispatch_to_workers=True,
            delete_after_transcribe=False,
        )
        f4 = watch_dir / "seg_0004.wav"
        f4.write_bytes(b"RIFF" + b"4" * 512)
        st4 = f4.stat()
        sha4 = compute_file_sha256(f4)
        pipe.probe_duration = lambda p: 10.0  # type: ignore[method-assign]
        res4 = watcher_dist.scan_once(wait_for_stability=True)
        self.assertEqual(len(res4), 1)
        self.assertEqual(watcher_dist._sessions_by_base[sess["session_id"]][1], 30.0)
        # Direct commits f4 first (at 20s), then Worker completes f4 as duplicate!
        self.store.add_segments_batch(
            sess["session_id"],
            [{"text": "f4-direct", "raw_text": "f4-direct", "start_sec": 10.0, "end_sec": 14.0}],
            direct_generation=(f4, st4.st_size, st4.st_mtime_ns, sha4),
            chunk_end_sec=20.0,
            chunk_duration_sec=10.0,
        )
        self.store.upsert_worker(
            worker_id="wk_r21",
            display_name="GPU-R21",
            gpu_class="rtx",
            gpu_score=90,
            max_concurrency=1,
            asr_backend="mock",
            platform="linux",
            token_hash="hash_r21",
        )
        leased4 = self.store.lease_next_task("wk_r21")
        assert leased4 is not None
        _, ing4, dup4 = self.store.complete_worker_task_atomic(
            leased4["task_id"],
            worker_id="wk_r21",
            lease_token=leased4["lease_token"],
            segments=[{"start_sec": 20.0, "end_sec": 24.0, "text": "f4-dup"}],
        )
        self.assertEqual(ing4, 0)
        self.assertTrue(dup4)
        self.assertEqual(self.store.get_session_timeline_cursor(sess["session_id"]), 20.0)
        # Next legitimate chunk f5 scanned by the SAME running distributed watcher -> reconciled back to 20..30s!
        f5 = watch_dir / "seg_0005.wav"
        f5.write_bytes(b"RIFF" + b"5" * 512)
        res5 = watcher_dist.scan_once(wait_for_stability=True)
        self.assertEqual(len(res5), 1)
        self.assertEqual(float(res5[0]["task"]["time_offset_sec"]), 20.0)
        self.assertEqual(watcher_dist._sessions_by_base[sess["session_id"]][1], 30.0)

        # R21-P1-02: Simulate upgrading a prerelease database (has media_cursor_sec + completed_file_generations,
        # lacks duplicate_suppressed on worker_tasks and watched_files) with a historical duplicate at 10..20s
        # AND a legitimate silent chunk at 0..10s -> migration MUST keep cursor at 10.0s (NOT inflate to 20.0s)!
        mig_db = self.root / "legacy_dup_migration.sqlite3"
        mig_store = LiveScribeStore(mig_db)
        s_mig = mig_store.create_session(title="LegacyMig", channel_name="Stage", domain_pack="tech")
        f_mig = self.ram.buffer_dir / "mig_dup.wav"
        f_mig.write_bytes(b"RIFF" + b"M" * 512)
        st_m = f_mig.stat()
        sha_m = compute_file_sha256(f_mig)
        # First commit legitimate silent chunk (0..10s -> media_cursor_sec = 10.0)
        mig_store.add_segments_batch(
            s_mig["session_id"],
            [],
            direct_generation=(f_mig, st_m.st_size, st_m.st_mtime_ns, sha_m),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        mig_store.upsert_worker(
            worker_id="wk_mig",
            display_name="GPU-Mig",
            gpu_class="rtx",
            gpu_score=90,
            max_concurrency=1,
            asr_backend="mock",
            platform="linux",
            token_hash="hash_mig",
        )
        t_mig = mig_store.enqueue_worker_task(
            session_id=s_mig["session_id"],
            chunk_index=1,
            segment_rel_path="queued/mig_dup.wav",
            domain_pack="tech",
            time_offset_sec=10.0,
            duration_sec=10.0,
            overlap_sec=0.0,
            source_file_path=str(f_mig.resolve()),
            source_size_bytes=st_m.st_size,
            source_mtime_ns=st_m.st_mtime_ns,
            source_sha256=sha_m,
            source_claim_id="",
            delete_original_on_complete=False,
            initial_status="pending",
        )
        l_mig = mig_store.lease_next_task("wk_mig")
        assert l_mig is not None and l_mig["task_id"] == t_mig["task_id"]
        mig_store.complete_worker_task_atomic(
            l_mig["task_id"],
            worker_id="wk_mig",
            lease_token=l_mig["lease_token"],
            segments=[{"start_sec": 10.0, "end_sec": 14.0, "text": "dup"}],
        )
        # Strip duplicate_suppressed columns directly in SQLite to simulate prerelease schema!
        import contextlib

        with contextlib.closing(sqlite3.connect(str(mig_db))) as raw_conn:
            raw_conn.execute("ALTER TABLE worker_tasks DROP COLUMN duplicate_suppressed")
            raw_conn.execute("ALTER TABLE watched_files DROP COLUMN duplicate_suppressed")
            raw_conn.commit()
        # Reopen store -> migration classifies historical duplicate and keeps cursor at 10.0s!
        upgraded = LiveScribeStore(mig_db)
        with upgraded._connect() as conn:
            s_row = conn.execute("SELECT media_cursor_sec FROM sessions WHERE session_id = ?", (s_mig["session_id"],)).fetchone()
            wt_row = conn.execute("SELECT duplicate_suppressed FROM worker_tasks WHERE task_id = ?", (t_mig["task_id"],)).fetchone()
        self.assertEqual(float(s_row["media_cursor_sec"]), 10.0)
        self.assertEqual(int(wt_row["duplicate_suppressed"]), 1)
        self.assertEqual(upgraded.get_session_timeline_cursor(s_mig["session_id"]), 10.0)

    def test_r22_p1_01_queued_inflight_and_completed_successors_reconcile_after_duplicate_suppression(self) -> None:
        """Successors dispatched BEFORE duplicate suppression collapse unoccupied duplicate slots across pending, leased, and completed states."""
        watch_dir = self.root / "watch_r22"
        watch_dir.mkdir(parents=True, exist_ok=True)
        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=MockASRAdapter())
        pipe.probe_duration = lambda _p: 10.0  # type: ignore[method-assign]

        self.store.upsert_worker(
            worker_id="wk_r22_a",
            display_name="GPU-A",
            gpu_class="rtx",
            gpu_score=90,
            max_concurrency=2,
            asr_backend="mock",
            platform="linux",
            token_hash="hash_r22a",
        )
        self.store.upsert_worker(
            worker_id="wk_r22_b",
            display_name="GPU-B",
            gpu_class="rtx",
            gpu_score=90,
            max_concurrency=2,
            asr_backend="mock",
            platform="linux",
            token_hash="hash_r22b",
        )

        # Case 1 (exact R22-P1-01 sequence): pending successor queued at 20..30s before duplicate at 10..20s resolves
        s1 = self.store.create_session(title="R22PendingSucc", channel_name="Stage", domain_pack="tech")
        s_other = self.store.create_session(title="R22Other", channel_name="Stage", domain_pack="tech")
        f1 = watch_dir / "c1_0001.wav"
        f1.write_bytes(b"RIFF" + b"1" * 512)
        st1, sha1 = f1.stat(), compute_file_sha256(f1)
        self.store.add_segments_batch(
            s1["session_id"],
            [{"text": "chunk1", "raw_text": "chunk1", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f1, st1.st_size, st1.st_mtime_ns, sha1),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        w1 = WatchFolderIngester(
            watch_dir, pipe, domain_pack="tech", fixed_session_id=s1["session_id"],
            stability_seconds=0.0, dispatch_to_workers=True, delete_after_transcribe=False,
        )
        f_dup = watch_dir / "c1_0002.wav"
        f_dup.write_bytes(b"RIFF" + b"2" * 512)
        st_d, sha_d = f_dup.stat(), compute_file_sha256(f_dup)
        f_succ = watch_dir / "c1_0003.wav"
        f_succ.write_bytes(b"RIFF" + b"3" * 512)
        res_q = w1.scan_once(wait_for_stability=True)
        self.assertEqual([float(x["task"]["time_offset_sec"]) for x in res_q], [10.0, 20.0])

        # Direct commits f_dup into another session so f_dup's slot [10..20) in s1 is unoccupied when suppressed
        self.store.add_segments_batch(
            s_other["session_id"],
            [{"text": "dup-elsewhere", "raw_text": "dup-elsewhere", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f_dup, st_d.st_size, st_d.st_mtime_ns, sha_d),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        l_dup = self.store.lease_next_task("wk_r22_a")
        assert l_dup is not None and l_dup["task_id"] == res_q[0]["task"]["task_id"]
        _, ing_d, is_dup_d = self.store.complete_worker_task_atomic(
            l_dup["task_id"], worker_id="wk_r22_a", lease_token=l_dup["lease_token"],
            segments=[{"start_sec": 10.0, "end_sec": 14.0, "text": "dup"}],
        )
        self.assertEqual(ing_d, 0)
        self.assertTrue(is_dup_d)

        # Successor task was atomically shifted from 20.0 -> 10.0 BEFORE being leased!
        l_succ = self.store.lease_next_task("wk_r22_b")
        assert l_succ is not None and l_succ["task_id"] == res_q[1]["task"]["task_id"]
        self.assertEqual(float(l_succ["time_offset_sec"]), 10.0)
        self.store.complete_worker_task_atomic(
            l_succ["task_id"], worker_id="wk_r22_b", lease_token=l_succ["lease_token"],
            segments=[{"start_sec": 10.0, "end_sec": 14.0, "text": "succ1"}],
        )
        self.assertEqual(self.store.get_session_timeline_cursor(s1["session_id"]), 20.0)
        reopen1 = LiveScribeStore(self.store.db_path)
        self.assertEqual(reopen1.get_session_timeline_cursor(s1["session_id"]), 20.0)
        with reopen1._connect() as conn:
            mc1 = float(conn.execute("SELECT media_cursor_sec FROM sessions WHERE session_id = ?", (s1["session_id"],)).fetchone()["media_cursor_sec"])
        self.assertEqual(mc1, 20.0)

        # Case 2 (in-flight leased successor): BOTH duplicate and successor are leased simultaneously (successor holds old offset 20.0),
        # duplicate completes first -> successor's submitted [20..24s] segments shift to [10..14s] & final cursor = 20.0!
        s2 = self.store.create_session(title="R22LeasedSucc", channel_name="Stage", domain_pack="tech")
        f2_1 = self.ram.buffer_dir / "c2_1.wav"
        f2_1.write_bytes(b"RIFF" + b"A" * 512)
        st21, sha21 = f2_1.stat(), compute_file_sha256(f2_1)
        self.store.add_segments_batch(
            s2["session_id"],
            [{"text": "c2_1", "raw_text": "c2_1", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f2_1, st21.st_size, st21.st_mtime_ns, sha21),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        f2_dup = self.ram.buffer_dir / "c2_dup.wav"
        f2_dup.write_bytes(b"RIFF" + b"B" * 512)
        st2d, sha2d = f2_dup.stat(), compute_file_sha256(f2_dup)
        f2_succ = self.ram.buffer_dir / "c2_succ.wav"
        f2_succ.write_bytes(b"RIFF" + b"C" * 512)
        st2s, sha2s = f2_succ.stat(), compute_file_sha256(f2_succ)
        t2_dup = self.store.enqueue_worker_task(
            session_id=s2["session_id"], chunk_index=1, segment_rel_path="queued/c2_dup.wav",
            time_offset_sec=10.0, duration_sec=10.0, source_file_path=str(f2_dup.resolve()),
            source_size_bytes=st2d.st_size, source_mtime_ns=st2d.st_mtime_ns, source_sha256=sha2d,
        )
        t2_succ = self.store.enqueue_worker_task(
            session_id=s2["session_id"], chunk_index=2, segment_rel_path="queued/c2_succ.wav",
            time_offset_sec=20.0, duration_sec=10.0, source_file_path=str(f2_succ.resolve()),
            source_size_bytes=st2s.st_size, source_mtime_ns=st2s.st_mtime_ns, source_sha256=sha2s,
        )
        l2_dup = self.store.lease_next_task("wk_r22_a")
        l2_succ = self.store.lease_next_task("wk_r22_b")
        assert l2_dup and l2_succ and l2_dup["task_id"] == t2_dup["task_id"] and l2_succ["task_id"] == t2_succ["task_id"]
        # Mark f2_dup already completed elsewhere
        self.store.add_segments_batch(
            s_other["session_id"],
            [{"text": "c2-dup-other", "raw_text": "c2-dup-other", "start_sec": 10.0, "end_sec": 14.0}],
            direct_generation=(f2_dup, st2d.st_size, st2d.st_mtime_ns, sha2d),
            chunk_end_sec=20.0,
            chunk_duration_sec=10.0,
        )
        # Duplicate completes while successor is in-flight!
        self.store.complete_worker_task_atomic(
            l2_dup["task_id"], worker_id="wk_r22_a", lease_token=l2_dup["lease_token"],
            segments=[{"start_sec": 10.0, "end_sec": 14.0, "text": "dup"}],
        )
        # In-flight successor submits using its stale leased offset 20..24s -> shifted to 10..14s!
        self.store.complete_worker_task_atomic(
            l2_succ["task_id"], worker_id="wk_r22_b", lease_token=l2_succ["lease_token"],
            segments=[{"start_sec": 20.0, "end_sec": 24.0, "text": "c2_succ"}],
        )
        segs2 = self.store.get_segments(s2["session_id"])
        self.assertEqual([(s["text"], float(s["start_sec"]), float(s["end_sec"])) for s in segs2], [("c2_1", 0.0, 4.0), ("c2_succ", 10.0, 14.0)])
        self.assertEqual(self.store.get_session_timeline_cursor(s2["session_id"]), 20.0)

        # Case 3 (out-of-order already-completed successor): successor finishes FIRST at 20..30s, THEN duplicate resolves ->
        # successor segments and stored cursor collapse back from 30.0 -> 20.0!
        s3 = self.store.create_session(title="R22CompletedSucc", channel_name="Stage", domain_pack="tech")
        f3_1 = self.ram.buffer_dir / "c3_1.wav"
        f3_1.write_bytes(b"RIFF" + b"D" * 512)
        st31, sha31 = f3_1.stat(), compute_file_sha256(f3_1)
        self.store.add_segments_batch(
            s3["session_id"],
            [{"text": "c3_1", "raw_text": "c3_1", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f3_1, st31.st_size, st31.st_mtime_ns, sha31),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        f3_dup = self.ram.buffer_dir / "c3_dup.wav"
        f3_dup.write_bytes(b"RIFF" + b"E" * 512)
        st3d, sha3d = f3_dup.stat(), compute_file_sha256(f3_dup)
        f3_succ = self.ram.buffer_dir / "c3_succ.wav"
        f3_succ.write_bytes(b"RIFF" + b"F" * 512)
        st3s, sha3s = f3_succ.stat(), compute_file_sha256(f3_succ)
        t3_dup = self.store.enqueue_worker_task(
            session_id=s3["session_id"], chunk_index=1, segment_rel_path="queued/c3_dup.wav",
            time_offset_sec=10.0, duration_sec=10.0, source_file_path=str(f3_dup.resolve()),
            source_size_bytes=st3d.st_size, source_mtime_ns=st3d.st_mtime_ns, source_sha256=sha3d,
        )
        t3_succ = self.store.enqueue_worker_task(
            session_id=s3["session_id"], chunk_index=2, segment_rel_path="queued/c3_succ.wav",
            time_offset_sec=20.0, duration_sec=10.0, source_file_path=str(f3_succ.resolve()),
            source_size_bytes=st3s.st_size, source_mtime_ns=st3s.st_mtime_ns, source_sha256=sha3s,
        )
        l3_dup = self.store.lease_next_task("wk_r22_a")
        l3_succ = self.store.lease_next_task("wk_r22_b")
        assert l3_dup and l3_succ
        self.store.add_segments_batch(
            s_other["session_id"],
            [{"text": "c3-dup-other", "raw_text": "c3-dup-other", "start_sec": 20.0, "end_sec": 24.0}],
            direct_generation=(f3_dup, st3d.st_size, st3d.st_mtime_ns, sha3d),
            chunk_end_sec=30.0,
            chunk_duration_sec=10.0,
        )
        # Successor completes FIRST (at 20..30s)
        self.store.complete_worker_task_atomic(
            l3_succ["task_id"], worker_id="wk_r22_b", lease_token=l3_succ["lease_token"],
            segments=[{"start_sec": 20.0, "end_sec": 24.0, "text": "c3_succ"}],
        )
        # Duplicate completes SECOND -> collapses gap so c3_succ shifts to [10..14s] & cursor = 20.0!
        self.store.complete_worker_task_atomic(
            l3_dup["task_id"], worker_id="wk_r22_a", lease_token=l3_dup["lease_token"],
            segments=[{"start_sec": 10.0, "end_sec": 14.0, "text": "dup"}],
        )
        segs3 = self.store.get_segments(s3["session_id"])
        self.assertEqual([(s["text"], float(s["start_sec"]), float(s["end_sec"])) for s in segs3], [("c3_1", 0.0, 4.0), ("c3_succ", 10.0, 14.0)])
        self.assertEqual(self.store.get_session_timeline_cursor(s3["session_id"]), 20.0)
        reopen3 = LiveScribeStore(self.store.db_path)
        self.assertEqual(reopen3.get_session_timeline_cursor(s3["session_id"]), 20.0)

        # Case 4 (same-session Direct already occupied [10..20)): successor stays at [20..30) without colliding!
        s4 = self.store.create_session(title="R22SameSessionOcc", channel_name="Stage", domain_pack="tech")
        f4_1 = self.ram.buffer_dir / "c4_1.wav"
        f4_1.write_bytes(b"RIFF" + b"G" * 512)
        st41, sha41 = f4_1.stat(), compute_file_sha256(f4_1)
        self.store.add_segments_batch(
            s4["session_id"],
            [{"text": "c4_1", "raw_text": "c4_1", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f4_1, st41.st_size, st41.st_mtime_ns, sha41),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        f4_dup = self.ram.buffer_dir / "c4_dup.wav"
        f4_dup.write_bytes(b"RIFF" + b"H" * 512)
        st4d, sha4d = f4_dup.stat(), compute_file_sha256(f4_dup)
        f4_succ = self.ram.buffer_dir / "c4_succ.wav"
        f4_succ.write_bytes(b"RIFF" + b"I" * 512)
        st4s, sha4s = f4_succ.stat(), compute_file_sha256(f4_succ)
        t4_dup = self.store.enqueue_worker_task(
            session_id=s4["session_id"], chunk_index=1, segment_rel_path="queued/c4_dup.wav",
            time_offset_sec=10.0, duration_sec=10.0, source_file_path=str(f4_dup.resolve()),
            source_size_bytes=st4d.st_size, source_mtime_ns=st4d.st_mtime_ns, source_sha256=sha4d,
        )
        t4_succ = self.store.enqueue_worker_task(
            session_id=s4["session_id"], chunk_index=2, segment_rel_path="queued/c4_succ.wav",
            time_offset_sec=20.0, duration_sec=10.0, source_file_path=str(f4_succ.resolve()),
            source_size_bytes=st4s.st_size, source_mtime_ns=st4s.st_mtime_ns, source_sha256=sha4s,
        )
        # Direct fills [10..20) inside the SAME session s4!
        self.store.add_segments_batch(
            s4["session_id"],
            [{"text": "c4_direct_10_20", "raw_text": "c4_direct_10_20", "start_sec": 10.0, "end_sec": 14.0}],
            direct_generation=(f4_dup, st4d.st_size, st4d.st_mtime_ns, sha4d),
            chunk_end_sec=20.0,
            chunk_duration_sec=10.0,
        )
        l4_dup = self.store.lease_next_task("wk_r22_a")
        assert l4_dup and l4_dup["task_id"] == t4_dup["task_id"]
        self.store.complete_worker_task_atomic(
            l4_dup["task_id"], worker_id="wk_r22_a", lease_token=l4_dup["lease_token"],
            segments=[{"start_sec": 10.0, "end_sec": 14.0, "text": "dup"}],
        )
        l4_succ = self.store.lease_next_task("wk_r22_b")
        assert l4_succ and l4_succ["task_id"] == t4_succ["task_id"]
        self.assertEqual(float(l4_succ["time_offset_sec"]), 20.0, "Occupied same-session slot [10..20) must NOT collapse successor")

    def test_r23_p1_01_02_03_callback_single_shift_direct_intervals_and_transactional_claim_offset(self) -> None:
        """Production submit_callback shifts once, Direct intervals protect completed successors, and claim offsets resolve transactionally."""
        # R23-P1-01: Production WorkerCoordinator.submit_callback() with in-flight leased successor MUST land at 10..14s (NOT 0..4s)!
        s_cb = self.store.create_session(title="R23Callback", channel_name="Stage", domain_pack="tech")
        s_other = self.store.create_session(title="R23Other", channel_name="Stage", domain_pack="tech")
        f1 = self.ram.buffer_dir / "r23_1.wav"
        f1.write_bytes(b"RIFF" + b"1" * 512)
        st1, sha1 = f1.stat(), compute_file_sha256(f1)
        self.store.add_segments_batch(
            s_cb["session_id"],
            [{"text": "first", "raw_text": "first", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f1, st1.st_size, st1.st_mtime_ns, sha1),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        f_dup = self.ram.buffer_dir / "r23_dup.wav"
        f_dup.write_bytes(b"RIFF" + b"2" * 512)
        std, shad = f_dup.stat(), compute_file_sha256(f_dup)
        f_succ = self.ram.buffer_dir / "r23_succ.wav"
        f_succ.write_bytes(b"RIFF" + b"3" * 512)
        sts, shas = f_succ.stat(), compute_file_sha256(f_succ)

        reg_a = self.coordinator.register_worker(
            {"worker_id": "wk_r23_a", "display_name": "R23-A", "gpu_class": "rtx"},
            cluster_token=self.coordinator.cluster_token,
        )
        reg_b = self.coordinator.register_worker(
            {"worker_id": "wk_r23_b", "display_name": "R23-B", "gpu_class": "rtx"},
            cluster_token=self.coordinator.cluster_token,
        )
        w_a, tok_a = reg_a["worker"]["worker_id"], reg_a["worker_token"]
        w_b, tok_b = reg_b["worker"]["worker_id"], reg_b["worker_token"]

        t_dup = self.store.enqueue_worker_task(
            session_id=s_cb["session_id"], chunk_index=1, segment_rel_path="queued/r23_dup.wav",
            time_offset_sec=10.0, duration_sec=10.0, source_file_path=str(f_dup.resolve()),
            source_size_bytes=std.st_size, source_mtime_ns=std.st_mtime_ns, source_sha256=shad,
        )
        t_succ = self.store.enqueue_worker_task(
            session_id=s_cb["session_id"], chunk_index=2, segment_rel_path="queued/r23_succ.wav",
            time_offset_sec=20.0, duration_sec=10.0, source_file_path=str(f_succ.resolve()),
            source_size_bytes=sts.st_size, source_mtime_ns=sts.st_mtime_ns, source_sha256=shas,
        )
        l_dup = self.store.lease_next_task(w_a)
        l_succ = self.store.lease_next_task(w_b)
        assert l_dup and l_succ and l_dup["task_id"] == t_dup["task_id"] and l_succ["task_id"] == t_succ["task_id"]

        # Commit f_dup elsewhere so l_dup is suppressed while l_succ is actively leased
        self.store.add_segments_batch(
            s_other["session_id"],
            [{"text": "other", "raw_text": "other", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f_dup, std.st_size, std.st_mtime_ns, shad),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        self.coordinator.submit_callback(
            l_dup["task_id"],
            {"worker_id": w_a, "lease_token": l_dup["lease_token"], "status": "completed", "segments": [{"start": 0.0, "end": 4.0, "text": "dup"}]},
            provided_token=tok_a,
        )
        # Now production submit_callback() submits relative 0..4s for l_succ -> MUST land at 10..14s (NOT 0..4s)!
        self.coordinator.submit_callback(
            l_succ["task_id"],
            {"worker_id": w_b, "lease_token": l_succ["lease_token"], "status": "completed", "segments": [{"start": 0.0, "end": 4.0, "text": "succ-cb"}]},
            provided_token=tok_b,
        )
        segs_cb = self.store.get_segments(s_cb["session_id"])
        self.assertEqual([(s["text"], float(s["start_sec"]), float(s["end_sec"])) for s in segs_cb], [("first", 0.0, 4.0), ("succ-cb", 10.0, 14.0)])
        self.assertEqual(self.store.get_session_timeline_cursor(s_cb["session_id"]), 20.0)

        # R23-P1-02: Same-session Direct (a) speech 10..14s with trailing silence to 20s, and (b) entirely silent 10..20s,
        # WITH an already-completed successor at 20..30s -> cursor MUST remain 30.0s before & after DB reopen!
        for label, direct_items in [
            ("speech_trailing_silence", [{"text": "dir-10-14", "raw_text": "dir-10-14", "start_sec": 10.0, "end_sec": 14.0}]),
            ("entirely_silent", []),
        ]:
            s_dir = self.store.create_session(title=f"R23Dir_{label}", channel_name="Stage", domain_pack="tech")
            fd1 = self.ram.buffer_dir / f"r23_{label}_1.wav"
            fd1.write_bytes(b"RIFF" + label.encode() * 32)
            s1, h1 = fd1.stat(), compute_file_sha256(fd1)
            self.store.add_segments_batch(
                s_dir["session_id"],
                [{"text": "c1", "raw_text": "c1", "start_sec": 0.0, "end_sec": 4.0}],
                direct_generation=(fd1, s1.st_size, s1.st_mtime_ns, h1),
                chunk_end_sec=10.0,
                chunk_duration_sec=10.0,
            )
            fd2 = self.ram.buffer_dir / f"r23_{label}_2.wav"
            fd2.write_bytes(b"RIFF" + (label + "2").encode() * 32)
            s2, h2 = fd2.stat(), compute_file_sha256(fd2)
            fd3 = self.ram.buffer_dir / f"r23_{label}_3.wav"
            fd3.write_bytes(b"RIFF" + (label + "3").encode() * 32)
            s3, h3 = fd3.stat(), compute_file_sha256(fd3)

            td2 = self.store.enqueue_worker_task(
                session_id=s_dir["session_id"], chunk_index=1, segment_rel_path=f"queued/r23_{label}_2.wav",
                time_offset_sec=10.0, duration_sec=10.0, source_file_path=str(fd2.resolve()),
                source_size_bytes=s2.st_size, source_mtime_ns=s2.st_mtime_ns, source_sha256=h2,
            )
            td3 = self.store.enqueue_worker_task(
                session_id=s_dir["session_id"], chunk_index=2, segment_rel_path=f"queued/r23_{label}_3.wav",
                time_offset_sec=20.0, duration_sec=10.0, source_file_path=str(fd3.resolve()),
                source_size_bytes=s3.st_size, source_mtime_ns=s3.st_mtime_ns, source_sha256=h3,
            )
            ld2 = self.store.lease_next_task(w_a)
            ld3 = self.store.lease_next_task(w_b)
            assert ld2 and ld3 and ld2["task_id"] == td2["task_id"] and ld3["task_id"] == td3["task_id"]
            # Same-session Direct occupies [10..20)
            self.store.add_segments_batch(
                s_dir["session_id"],
                direct_items,
                direct_generation=(fd2, s2.st_size, s2.st_mtime_ns, h2),
                chunk_end_sec=20.0,
                chunk_duration_sec=10.0,
            )
            # Successor completes FIRST at 20..30s
            self.coordinator.submit_callback(
                ld3["task_id"],
                {"worker_id": w_b, "lease_token": ld3["lease_token"], "status": "completed", "segments": [{"start": 0.0, "end": 4.0, "text": "succ"}]},
                provided_token=tok_b,
            )
            # Duplicate resolves SECOND -> Direct interval [10..20) MUST prevent collapsing 30s!
            self.coordinator.submit_callback(
                ld2["task_id"],
                {"worker_id": w_a, "lease_token": ld2["lease_token"], "status": "completed", "segments": [{"start": 0.0, "end": 4.0, "text": "dup"}]},
                provided_token=tok_a,
            )
            self.assertEqual(self.store.get_session_timeline_cursor(s_dir["session_id"]), 30.0, label)
            reopen_d = LiveScribeStore(self.store.db_path)
            self.assertEqual(reopen_d.get_session_timeline_cursor(s_dir["session_id"]), 30.0, label)

        # R23-P1-03: Suppression between successor claim creation and (a) distributed enqueue / (b) local completion
        # MUST resolve authoritative reconciled claim offset 10.0 (NOT stale 20.0)!
        for mode in ("distributed", "local"):
            s_m = self.store.create_session(title=f"R23Claim_{mode}", channel_name="Stage", domain_pack="tech")
            fm1 = self.ram.buffer_dir / f"r23m_{mode}_1.wav"
            fm1.write_bytes(b"RIFF" + (mode + "1").encode() * 32)
            sm1, hm1 = fm1.stat(), compute_file_sha256(fm1)
            self.store.add_segments_batch(
                s_m["session_id"],
                [{"text": "m1", "raw_text": "m1", "start_sec": 0.0, "end_sec": 4.0}],
                direct_generation=(fm1, sm1.st_size, sm1.st_mtime_ns, hm1),
                chunk_end_sec=10.0,
                chunk_duration_sec=10.0,
            )
            fm_dup = self.ram.buffer_dir / f"r23m_{mode}_dup.wav"
            fm_dup.write_bytes(b"RIFF" + (mode + "d").encode() * 32)
            smd, hmd = fm_dup.stat(), compute_file_sha256(fm_dup)
            fm_succ = self.ram.buffer_dir / f"r23m_{mode}_succ.wav"
            fm_succ.write_bytes(b"RIFF" + (mode + "s").encode() * 32)
            sms, hms = fm_succ.stat(), compute_file_sha256(fm_succ)

            tm_dup = self.store.enqueue_worker_task(
                session_id=s_m["session_id"], chunk_index=1, segment_rel_path=f"queued/r23m_{mode}_dup.wav",
                time_offset_sec=10.0, duration_sec=10.0, source_file_path=str(fm_dup.resolve()),
                source_size_bytes=smd.st_size, source_mtime_ns=smd.st_mtime_ns, source_sha256=hmd,
            )
            lm_dup = self.store.lease_next_task(w_a)
            assert lm_dup and lm_dup["task_id"] == tm_dup["task_id"]

            # Step 1: Successor claims offset 20.0 BEFORE duplicate resolves
            c_succ = self.store.claim_watched_file(fm_succ, sms.st_size, sms.st_mtime_ns, s_m["session_id"], sha256=hms)
            assert c_succ is not None
            self.store.attach_claim_timeline(fm_succ, c_succ["claim_id"], session_id=s_m["session_id"], chunk_offset_sec=20.0)

            # Step 2: Duplicate completes elsewhere & suppresses lm_dup -> reconciles c_succ's watched_files.chunk_offset_sec to 10.0!
            self.store.add_segments_batch(
                s_other["session_id"],
                [{"text": "other-m", "raw_text": "other-m", "start_sec": 30.0, "end_sec": 34.0}],
                direct_generation=(fm_dup, smd.st_size, smd.st_mtime_ns, hmd),
                chunk_end_sec=40.0,
                chunk_duration_sec=10.0,
            )
            self.coordinator.submit_callback(
                lm_dup["task_id"],
                {"worker_id": w_a, "lease_token": lm_dup["lease_token"], "status": "completed", "segments": [{"start": 0.0, "end": 4.0, "text": "dup"}]},
                provided_token=tok_a,
            )

            # Step 3: Pipeline proceeds with stale prior_duration=20.0!
            class _R23ASR:
                name = "r23"
                model_name = "m"

                def transcribe(self, audio_path: Path, *, language: str = "auto", initial_prompt: str = "") -> ASRResult:
                    return ASRResult(segments=[ASRSegment(start=0.0, end=4.0, text=f"succ-{mode}")], backend="r23", model="m")

            pipe_m = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=_R23ASR())
            pipe_m.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
            pipe_m.probe_duration = lambda _p: 10.0  # type: ignore[method-assign]
            res_m = pipe_m.process_segment(
                s_m["session_id"],
                fm_succ,
                chunk_index=2,
                prior_duration=20.0,  # stale captured offset!
                cleanup_source=False,
                dispatch_to_workers=(mode == "distributed"),
                source_identity=(fm_succ, sms.st_size, sms.st_mtime_ns, hms, c_succ["claim_id"]),
            )
            if mode == "distributed":
                self.assertEqual(float(res_m["task"]["time_offset_sec"]), 10.0)
                lm_succ = self.store.lease_next_task(w_b)
                assert lm_succ and lm_succ["task_id"] == res_m["task"]["task_id"]
                self.coordinator.submit_callback(
                    lm_succ["task_id"],
                    {"worker_id": w_b, "lease_token": lm_succ["lease_token"], "status": "completed", "segments": [{"start": 0.0, "end": 4.0, "text": f"succ-{mode}"}]},
                    provided_token=tok_b,
                )
            segs_m = self.store.get_segments(s_m["session_id"])
            self.assertEqual([(s["text"], float(s["start_sec"]), float(s["end_sec"])) for s in segs_m], [("m1", 0.0, 4.0), (f"succ-{mode}", 10.0, 14.0)])
            self.assertEqual(self.store.get_session_timeline_cursor(s_m["session_id"]), 20.0)

    def test_r24_p1_01_and_p1_02_atomic_claim_attach_and_failed_successor_retry_reconciliation(self) -> None:
        """Fresh claim offset resolves atomically inside attach_claim_timeline, and failed retryable successors reconcile on predecessor suppression."""
        watch_dir = self.root / "watch_r24"
        watch_dir.mkdir(parents=True, exist_ok=True)
        s_other = self.store.create_session(title="R24Other", channel_name="Stage", domain_pack="tech")
        reg_a = self.coordinator.register_worker(
            {"worker_id": "wk_r24_a", "display_name": "R24-A", "gpu_class": "rtx"},
            cluster_token=self.coordinator.cluster_token,
        )
        w_a, tok_a = reg_a["worker"]["worker_id"], reg_a["worker_token"]

        # R24-P1-01: Duplicate suppression occurs right BEFORE watcher calls attach_claim_timeline() (while claim offset is NULL).
        # Atomic resolution inside attach_claim_timeline() MUST attach 10.0s (NOT stale 20.0s)!
        s1 = self.store.create_session(title="R24AtomicAttach", channel_name="Stage", domain_pack="tech")
        f1 = watch_dir / "a_0001.wav"
        f1.write_bytes(b"RIFF" + b"1" * 512)
        st1, sha1 = f1.stat(), compute_file_sha256(f1)
        self.store.add_segments_batch(
            s1["session_id"],
            [{"text": "a1", "raw_text": "a1", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f1, st1.st_size, st1.st_mtime_ns, sha1),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        f_dup = watch_dir / "a_0002.wav"
        f_dup.write_bytes(b"RIFF" + b"2" * 512)
        std, shad = f_dup.stat(), compute_file_sha256(f_dup)
        t_dup = self.store.enqueue_worker_task(
            session_id=s1["session_id"], chunk_index=1, segment_rel_path="queued/r24_dup.wav",
            time_offset_sec=10.0, duration_sec=10.0, source_file_path=str(f_dup.resolve()),
            source_size_bytes=std.st_size, source_mtime_ns=std.st_mtime_ns, source_sha256=shad,
        )
        l_dup = self.store.lease_next_task(w_a)
        assert l_dup and l_dup["task_id"] == t_dup["task_id"]

        # Commit f_dup elsewhere so completing l_dup suppresses it (dropping cursor from 20 -> 10)
        self.store.add_segments_batch(
            s_other["session_id"],
            [{"text": "dup-other", "raw_text": "dup-other", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f_dup, std.st_size, std.st_mtime_ns, shad),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )

        f_succ = watch_dir / "a_0003.wav"
        f_succ.write_bytes(b"RIFF" + b"3" * 512)

        class _R24ASR:
            name = "r24"
            model_name = "m"

            def transcribe(self, audio_path: Path, *, language: str = "auto", initial_prompt: str = "") -> ASRResult:
                return ASRResult(segments=[ASRSegment(start=0.0, end=4.0, text="r24-succ")], backend="r24", model="m")

        pipe = TranscriptionPipeline(self.store, self.ram, self.glossary, self.config, asr_adapter=_R24ASR())
        pipe.prepare_wav_with_overlap = lambda s, p, w, **kw: (s, 0.0, 10.0)  # type: ignore[method-assign]
        pipe.probe_duration = lambda _p: 10.0  # type: ignore[method-assign]
        watcher = WatchFolderIngester(
            watch_dir, pipe, domain_pack="tech", fixed_session_id=s1["session_id"],
            stability_seconds=0.0, delete_after_transcribe=False,
        )
        # Pre-seed watcher cache at 20.0s to prove it NEVER trusts a stale cached cursor!
        watcher._sessions_by_base[s1["session_id"]] = (s1["session_id"], 20.0)

        real_attach = self.store.attach_claim_timeline
        suppressed_before_attach = {"done": False}

        def _suppress_right_before_attach(*args: Any, **kwargs: Any) -> float:
            if not suppressed_before_attach["done"]:
                suppressed_before_attach["done"] = True
                self.coordinator.submit_callback(
                    l_dup["task_id"],
                    {"worker_id": w_a, "lease_token": l_dup["lease_token"], "status": "completed", "segments": [{"start": 0.0, "end": 4.0, "text": "dup"}]},
                    provided_token=tok_a,
                )
            return real_attach(*args, **kwargs)

        with mock.patch.object(self.store, "attach_claim_timeline", side_effect=_suppress_right_before_attach):
            watcher.scan_once(wait_for_stability=True)

        segs1 = self.store.get_segments(s1["session_id"])
        self.assertEqual([(s["text"], float(s["start_sec"]), float(s["end_sec"])) for s in segs1], [("a1", 0.0, 4.0), ("r24-succ", 10.0, 14.0)])
        self.assertEqual(self.store.get_session_timeline_cursor(s1["session_id"]), 20.0)

        # R24-P1-02: Failed successor preserves offset 20.0 -> predecessor duplicate [10..20) suppressed ->
        # failed successor's preserved offset reconciles to 10.0 (and failed claims are NOT counted as occupied media)!
        s2 = self.store.create_session(title="R24FailedSucc", channel_name="Stage", domain_pack="tech")
        g1 = self.ram.buffer_dir / "r24f_1.wav"
        g1.write_bytes(b"RIFF" + b"X" * 512)
        sg1, hg1 = g1.stat(), compute_file_sha256(g1)
        self.store.add_segments_batch(
            s2["session_id"],
            [{"text": "g1", "raw_text": "g1", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(g1, sg1.st_size, sg1.st_mtime_ns, hg1),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        g_dup = self.ram.buffer_dir / "r24f_dup.wav"
        g_dup.write_bytes(b"RIFF" + b"Y" * 512)
        sgd, hgd = g_dup.stat(), compute_file_sha256(g_dup)
        g_fail = self.ram.buffer_dir / "r24f_fail.wav"
        g_fail.write_bytes(b"RIFF" + b"Z" * 512)
        sgf, hgf = g_fail.stat(), compute_file_sha256(g_fail)

        t_gdup = self.store.enqueue_worker_task(
            session_id=s2["session_id"], chunk_index=1, segment_rel_path="queued/r24f_dup.wav",
            time_offset_sec=10.0, duration_sec=10.0, source_file_path=str(g_dup.resolve()),
            source_size_bytes=sgd.st_size, source_mtime_ns=sgd.st_mtime_ns, source_sha256=hgd,
        )
        l_gdup = self.store.lease_next_task(w_a)
        assert l_gdup and l_gdup["task_id"] == t_gdup["task_id"]

        # Successor claims offset 20.0 and FAILS before predecessor duplicate resolves
        cf = self.store.claim_watched_file(g_fail, sgf.st_size, sgf.st_mtime_ns, s2["session_id"], sha256=hgf)
        assert cf is not None
        attached_off = self.store.attach_claim_timeline(g_fail, cf["claim_id"], session_id=s2["session_id"], chunk_offset_sec=None)
        self.assertEqual(attached_off, 20.0)
        self.store.release_watched_file_claim(g_fail, claim_id=cf["claim_id"])

        # Predecessor duplicate resolves & is suppressed
        self.store.add_segments_batch(
            s_other["session_id"],
            [{"text": "gdup-other", "raw_text": "gdup-other", "start_sec": 10.0, "end_sec": 14.0}],
            direct_generation=(g_dup, sgd.st_size, sgd.st_mtime_ns, hgd),
            chunk_end_sec=20.0,
            chunk_duration_sec=10.0,
        )
        self.coordinator.submit_callback(
            l_gdup["task_id"],
            {"worker_id": w_a, "lease_token": l_gdup["lease_token"], "status": "completed", "segments": [{"start": 0.0, "end": 4.0, "text": "dup"}]},
            provided_token=tok_a,
        )
        self.assertEqual(self.store.get_session_timeline_cursor(s2["session_id"]), 10.0)

        # Retry g_fail -> preserved_offset_sec MUST be 10.0 (NOT stale 20.0), timestamps 10..14s, cursor 20.0s!
        cf_retry = self.store.claim_watched_file(g_fail, sgf.st_size, sgf.st_mtime_ns, s2["session_id"], sha256=hgf)
        assert cf_retry is not None
        self.assertEqual(float(cf_retry["preserved_offset_sec"]), 10.0)
        pipe.process_segment(
            s2["session_id"],
            g_fail,
            chunk_index=2,
            prior_duration=float(cf_retry["preserved_offset_sec"]),
            cleanup_source=False,
            source_identity=(g_fail, sgf.st_size, sgf.st_mtime_ns, hgf, cf_retry["claim_id"]),
            is_retry=True,
        )
        segs2 = self.store.get_segments(s2["session_id"])
        self.assertEqual([(s["text"], float(s["start_sec"]), float(s["end_sec"])) for s in segs2], [("g1", 0.0, 4.0), ("r24-succ", 10.0, 14.0)])
        self.assertEqual(self.store.get_session_timeline_cursor(s2["session_id"]), 20.0)

    def test_r25_p1_01_and_p1_02_retry_collision_reallocation_and_concurrent_fresh_claim_disjoint_offsets(self) -> None:
        """Colliding failed retry reallocates cleanly past intervening media, and concurrent fresh claims reserve disjoint offsets or serialize zero-duration reservations."""
        s_other = self.store.create_session(title="R25Other", channel_name="Stage", domain_pack="tech")
        reg_a = self.coordinator.register_worker(
            {"worker_id": "wk_r25_a", "display_name": "R25-A", "gpu_class": "rtx"},
            cluster_token=self.coordinator.cluster_token,
        )
        w_a, tok_a = reg_a["worker"]["worker_id"], reg_a["worker_token"]

        # R25-P1-01: X fails at 20s -> predecessor duplicate [10..20) suppressed (reconciles X to 10s) ->
        # intervening Y commits [10..20) -> X retries and MUST reallocate to 20s (NOT collide with Y at 10s)!
        s1 = self.store.create_session(title="R25RetryCollide", channel_name="Stage", domain_pack="tech")
        f0 = self.ram.buffer_dir / "r25_0.wav"
        f0.write_bytes(b"RIFF" + b"0" * 512)
        st0, h0 = f0.stat(), compute_file_sha256(f0)
        self.store.add_segments_batch(
            s1["session_id"],
            [{"text": "chunk0", "raw_text": "chunk0", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f0, st0.st_size, st0.st_mtime_ns, h0),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        f_dup = self.ram.buffer_dir / "r25_dup.wav"
        f_dup.write_bytes(b"RIFF" + b"D" * 512)
        std, hd = f_dup.stat(), compute_file_sha256(f_dup)
        f_x = self.ram.buffer_dir / "r25_x.wav"
        f_x.write_bytes(b"RIFF" + b"X" * 512)
        stx, hx = f_x.stat(), compute_file_sha256(f_x)
        f_y = self.ram.buffer_dir / "r25_y.wav"
        f_y.write_bytes(b"RIFF" + b"Y" * 512)
        sty, hy = f_y.stat(), compute_file_sha256(f_y)

        t_dup = self.store.enqueue_worker_task(
            session_id=s1["session_id"], chunk_index=1, segment_rel_path="queued/r25_dup.wav",
            time_offset_sec=10.0, duration_sec=10.0, source_file_path=str(f_dup.resolve()),
            source_size_bytes=std.st_size, source_mtime_ns=std.st_mtime_ns, source_sha256=hd,
        )
        l_dup = self.store.lease_next_task(w_a)
        assert l_dup and l_dup["task_id"] == t_dup["task_id"]

        # 1. X claims offset 20s and fails
        cx1 = self.store.claim_watched_file(f_x, stx.st_size, stx.st_mtime_ns, s1["session_id"], sha256=hx)
        assert cx1 is not None
        self.assertEqual(
            self.store.attach_claim_timeline(f_x, cx1["claim_id"], session_id=s1["session_id"], chunk_offset_sec=None, chunk_duration_sec=10.0),
            20.0,
        )
        self.store.release_watched_file_claim(f_x, claim_id=cx1["claim_id"])

        # 2. Predecessor duplicate [10..20) suppressed -> reconciles failed X to 10s
        self.store.add_segments_batch(
            s_other["session_id"],
            [{"text": "dup-other", "raw_text": "dup-other", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f_dup, std.st_size, std.st_mtime_ns, hd),
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        self.coordinator.submit_callback(
            l_dup["task_id"],
            {"worker_id": w_a, "lease_token": l_dup["lease_token"], "status": "completed", "segments": [{"start": 0.0, "end": 4.0, "text": "dup"}]},
            provided_token=tok_a,
        )

        # 3. Intervening Y claims and commits at [10..20)
        cy = self.store.claim_watched_file(f_y, sty.st_size, sty.st_mtime_ns, s1["session_id"], sha256=hy)
        assert cy is not None
        off_y = self.store.attach_claim_timeline(f_y, cy["claim_id"], session_id=s1["session_id"], chunk_offset_sec=None, chunk_duration_sec=10.0)
        self.assertEqual(off_y, 10.0)
        self.store.add_segments_batch(
            s1["session_id"],
            [{"text": "y-text", "raw_text": "y-text", "start_sec": 10.0, "end_sec": 14.0}],
            watch_completion=(f_y, sty.st_size, sty.st_mtime_ns, cy["claim_id"]),
            expected_chunk_offset_sec=10.0,
            chunk_end_sec=20.0,
            chunk_duration_sec=10.0,
        )

        # 4. X retries -> MUST reallocate past Y to 20s (Y: 10..14s, X: 20..24s, cursor: 30s)!
        cx2 = self.store.claim_watched_file(f_x, stx.st_size, stx.st_mtime_ns, s1["session_id"], sha256=hx)
        assert cx2 is not None
        self.assertIsNone(cx2["preserved_offset_sec"], "Colliding failed offset must not be blindly restored")
        off_x2 = self.store.attach_claim_timeline(f_x, cx2["claim_id"], session_id=s1["session_id"], chunk_offset_sec=None, chunk_duration_sec=10.0)
        self.assertEqual(off_x2, 20.0)
        self.store.add_segments_batch(
            s1["session_id"],
            [{"text": "x-text", "raw_text": "x-text", "start_sec": 20.0, "end_sec": 24.0}],
            watch_completion=(f_x, stx.st_size, stx.st_mtime_ns, cx2["claim_id"]),
            expected_chunk_offset_sec=20.0,
            chunk_end_sec=30.0,
            chunk_duration_sec=10.0,
        )
        segs1 = self.store.get_segments(s1["session_id"])
        self.assertEqual(
            [(s["text"], float(s["start_sec"]), float(s["end_sec"])) for s in segs1],
            [("chunk0", 0.0, 4.0), ("y-text", 10.0, 14.0), ("x-text", 20.0, 24.0)],
        )
        self.assertEqual(self.store.get_session_timeline_cursor(s1["session_id"]), 30.0)

        # R25-P1-02 (a): Concurrent fresh claims with probed positive duration reserve disjoint offsets [20..30) and [30..40) -> cursor 40s!
        s2 = self.store.create_session(title="R25ConcurrentFresh", channel_name="Stage", domain_pack="tech")
        f_base = self.ram.buffer_dir / "r25_base.wav"
        f_base.write_bytes(b"RIFF" + b"B" * 512)
        stb, hb = f_base.stat(), compute_file_sha256(f_base)
        self.store.add_segments_batch(
            s2["session_id"],
            [{"text": "base", "raw_text": "base", "start_sec": 0.0, "end_sec": 4.0}],
            direct_generation=(f_base, stb.st_size, stb.st_mtime_ns, hb),
            chunk_end_sec=20.0,
            chunk_duration_sec=20.0,
        )
        f_u = self.ram.buffer_dir / "r25_u.wav"
        f_u.write_bytes(b"RIFF" + b"U" * 512)
        stu, hu = f_u.stat(), compute_file_sha256(f_u)
        f_v = self.ram.buffer_dir / "r25_v.wav"
        f_v.write_bytes(b"RIFF" + b"V" * 512)
        stv, hv = f_v.stat(), compute_file_sha256(f_v)

        cu = self.store.claim_watched_file(f_u, stu.st_size, stu.st_mtime_ns, s2["session_id"], sha256=hu)
        cv = self.store.claim_watched_file(f_v, stv.st_size, stv.st_mtime_ns, s2["session_id"], sha256=hv)
        assert cu and cv
        off_u = self.store.attach_claim_timeline(f_u, cu["claim_id"], session_id=s2["session_id"], chunk_offset_sec=None, chunk_duration_sec=10.0)
        off_v = self.store.attach_claim_timeline(f_v, cv["claim_id"], session_id=s2["session_id"], chunk_offset_sec=None, chunk_duration_sec=10.0)
        self.assertEqual((off_u, off_v), (20.0, 30.0))
        self.store.add_segments_batch(
            s2["session_id"],
            [{"text": "u", "raw_text": "u", "start_sec": 20.0, "end_sec": 24.0}],
            watch_completion=(f_u, stu.st_size, stu.st_mtime_ns, cu["claim_id"]),
            expected_chunk_offset_sec=20.0,
            chunk_end_sec=30.0,
            chunk_duration_sec=10.0,
        )
        self.store.add_segments_batch(
            s2["session_id"],
            [{"text": "v", "raw_text": "v", "start_sec": 30.0, "end_sec": 34.0}],
            watch_completion=(f_v, stv.st_size, stv.st_mtime_ns, cv["claim_id"]),
            expected_chunk_offset_sec=30.0,
            chunk_end_sec=40.0,
            chunk_duration_sec=10.0,
        )
        self.assertEqual(self.store.get_session_timeline_cursor(s2["session_id"]), 40.0)

        # R25-P1-02 (b): If an active claim attaches with unknown zero duration (0.0), a concurrent second fresh claim MUST serialize (raise retryable PermissionError)!
        f_z1 = self.ram.buffer_dir / "r25_z1.wav"
        f_z1.write_bytes(b"RIFF" + b"Z" * 512)
        stz1, hz1 = f_z1.stat(), compute_file_sha256(f_z1)
        f_z2 = self.ram.buffer_dir / "r25_z2.wav"
        f_z2.write_bytes(b"RIFF" + b"W" * 512)
        stz2, hz2 = f_z2.stat(), compute_file_sha256(f_z2)
        cz1 = self.store.claim_watched_file(f_z1, stz1.st_size, stz1.st_mtime_ns, s2["session_id"], sha256=hz1)
        cz2 = self.store.claim_watched_file(f_z2, stz2.st_size, stz2.st_mtime_ns, s2["session_id"], sha256=hz2)
        assert cz1 and cz2
        self.assertEqual(
            self.store.attach_claim_timeline(f_z1, cz1["claim_id"], session_id=s2["session_id"], chunk_offset_sec=None, chunk_duration_sec=0.0),
            40.0,
        )
        with self.assertRaises(PermissionError):
            self.store.attach_claim_timeline(f_z2, cz2["claim_id"], session_id=s2["session_id"], chunk_offset_sec=None, chunk_duration_sec=0.0)
        # Once z1 establishes its positive duration (10s), z2 attaches cleanly at 50.0s!
        self.store.attach_claim_timeline(f_z1, cz1["claim_id"], session_id=s2["session_id"], chunk_offset_sec=40.0, chunk_duration_sec=10.0)
        self.assertEqual(
            self.store.attach_claim_timeline(f_z2, cz2["claim_id"], session_id=s2["session_id"], chunk_offset_sec=None, chunk_duration_sec=10.0),
            50.0,
        )

    def test_r26_p1_01_02_03_watched_silent_intervals_unknown_dur_retry_and_abandoned_claim_recovery(self) -> None:
        """Watched silent intervals survive path replacement, unknown-duration retries cannot overlap successors, and abandoned zero-duration claims recover automatically."""
        # R26-P1-01: X fails at [0,10) -> Y commits silent watched chunk [0,10) -> replacement at Y's path reserves [10,20) ->
        # X retries and MUST reserve 20.0s (NOT 0.0s)!
        s1 = self.store.create_session(title="R26SilentWatched", channel_name="Stage", domain_pack="tech")
        f_x = self.ram.buffer_dir / "r26_x.wav"
        f_x.write_bytes(b"RIFF" + b"X" * 512)
        stx, hx = f_x.stat(), compute_file_sha256(f_x)
        f_y = self.ram.buffer_dir / "r26_y.wav"
        f_y.write_bytes(b"RIFF" + b"Y" * 512)
        sty1, hy1 = f_y.stat(), compute_file_sha256(f_y)

        cx1 = self.store.claim_watched_file(f_x, stx.st_size, stx.st_mtime_ns, s1["session_id"], sha256=hx)
        assert cx1 is not None
        self.assertEqual(
            self.store.attach_claim_timeline(f_x, cx1["claim_id"], session_id=s1["session_id"], chunk_offset_sec=None, chunk_duration_sec=10.0),
            0.0,
        )
        self.store.release_watched_file_claim(f_x, claim_id=cx1["claim_id"])

        cy1 = self.store.claim_watched_file(f_y, sty1.st_size, sty1.st_mtime_ns, s1["session_id"], sha256=hy1)
        assert cy1 is not None
        self.assertEqual(
            self.store.attach_claim_timeline(f_y, cy1["claim_id"], session_id=s1["session_id"], chunk_offset_sec=None, chunk_duration_sec=10.0),
            0.0,
        )
        # Y commits legitimate SILENT chunk [0,10)
        self.store.add_segments_batch(
            s1["session_id"],
            [],
            watch_completion=(f_y, sty1.st_size, sty1.st_mtime_ns, cy1["claim_id"]),
            expected_chunk_offset_sec=0.0,
            chunk_end_sec=10.0,
            chunk_duration_sec=10.0,
        )
        # Replacement generation at Y's path reserves [10,20), overwriting Y's watched_files row
        f_y.write_bytes(b"RIFF" + b"R" * 512)
        sty2, hy2 = f_y.stat(), compute_file_sha256(f_y)
        cy2 = self.store.claim_watched_file(f_y, sty2.st_size, sty2.st_mtime_ns, s1["session_id"], sha256=hy2)
        assert cy2 is not None
        self.assertEqual(
            self.store.attach_claim_timeline(f_y, cy2["claim_id"], session_id=s1["session_id"], chunk_offset_sec=None, chunk_duration_sec=10.0),
            10.0,
        )
        # X retries -> Y's silent [0,10) in session_media_intervals + replacement [10,20) MUST push X to 20.0s!
        cx2 = self.store.claim_watched_file(f_x, stx.st_size, stx.st_mtime_ns, s1["session_id"], sha256=hx)
        assert cx2 is not None
        self.assertIsNone(cx2["preserved_offset_sec"])
        self.assertEqual(
            self.store.attach_claim_timeline(f_x, cx2["claim_id"], session_id=s1["session_id"], chunk_offset_sec=None, chunk_duration_sec=10.0),
            20.0,
        )

        # R26-P1-02: Unknown-duration retry Z at offset 9.0 ahead of existing S at [10..14) MUST NOT overlap S (0s overlap)!
        s2 = self.store.create_session(title="R26UnknownDurRetry", channel_name="Stage", domain_pack="tech")
        f_s = self.ram.buffer_dir / "r26_s.wav"
        f_s.write_bytes(b"RIFF" + b"S" * 512)
        sts, hs = f_s.stat(), compute_file_sha256(f_s)
        f_z = self.ram.buffer_dir / "r26_z.wav"
        f_z.write_bytes(b"RIFF" + b"Z" * 512)
        stz, hz = f_z.stat(), compute_file_sha256(f_z)

        # Seed existing S at [10..14)
        self.store.add_segments_batch(
            s2["session_id"],
            [{"text": "existing-S", "raw_text": "existing-S", "start_sec": 10.0, "end_sec": 14.0}],
            direct_generation=(f_s, sts.st_size, sts.st_mtime_ns, hs),
            chunk_end_sec=14.0,
            chunk_duration_sec=4.0,
        )
        # Case A: Z retries with unknown duration (0.0) into bounded hole 9.0 -> reallocated at attach time to 14.0!
        cz1 = self.store.claim_watched_file(f_z, stz.st_size, stz.st_mtime_ns, s2["session_id"], sha256=hz)
        assert cz1 is not None
        off_z1 = self.store.attach_claim_timeline(f_z, cz1["claim_id"], session_id=s2["session_id"], chunk_offset_sec=9.0, chunk_duration_sec=0.0)
        self.assertEqual(off_z1, 14.0)
        self.store.release_watched_file_claim(f_z, claim_id=cz1["claim_id"])

        # Case B: Even if Z somehow held 9.0 (e.g. claimed with 0.5s before S, then expanded to 4.0s at commit time),
        # commit-time collision validation inside add_segments_batch shifts Z cleanly to [14..18) with ZERO overlap!
        f_z2 = self.ram.buffer_dir / "r26_z2.wav"
        f_z2.write_bytes(b"RIFF" + b"Q" * 512)
        stz2, hz2 = f_z2.stat(), compute_file_sha256(f_z2)
        cz2 = self.store.claim_watched_file(f_z2, stz2.st_size, stz2.st_mtime_ns, s2["session_id"], sha256=hz2)
        assert cz2 is not None
        # Attach 0.5s inside [9.0, 9.5) (fits before 10.0 at attach time)
        self.assertEqual(
            self.store.attach_claim_timeline(f_z2, cz2["claim_id"], session_id=s2["session_id"], chunk_offset_sec=9.0, chunk_duration_sec=0.5),
            9.0,
        )
        # At commit time, actual audio expands to 4.0s ([9..13) overlaps [10..14)!) -> shifted to [14..18)!
        self.store.add_segments_batch(
            s2["session_id"],
            [{"text": "retried-Z", "raw_text": "retried-Z", "start_sec": 9.0, "end_sec": 13.0}],
            watch_completion=(f_z2, stz2.st_size, stz2.st_mtime_ns, cz2["claim_id"]),
            expected_chunk_offset_sec=9.0,
            chunk_end_sec=13.0,
            chunk_duration_sec=4.0,
        )
        segs2 = self.store.get_segments(s2["session_id"])
        self.assertEqual(
            [(s["text"], float(s["start_sec"]), float(s["end_sec"])) for s in segs2],
            [("existing-S", 10.0, 14.0), ("retried-Z", 14.0, 18.0)],
        )

        # R26-P1-03: Abandoned zero-duration claim dated 2020-01-01 (even if source deleted) is reaped automatically and NEVER blocks fresh reservations,
        # while a claim backed by an active worker task IS preserved!
        s3 = self.store.create_session(title="R26AbandonedClaim", channel_name="Stage", domain_pack="tech")
        f_old = self.ram.buffer_dir / "r26_abandoned.wav"
        f_old.write_bytes(b"RIFF" + b"O" * 512)
        sto, ho = f_old.stat(), compute_file_sha256(f_old)
        co = self.store.claim_watched_file(f_old, sto.st_size, sto.st_mtime_ns, s3["session_id"], sha256=ho, now_iso="2020-01-01T00:00:00Z")
        assert co is not None
        self.store.attach_claim_timeline(f_old, co["claim_id"], session_id=s3["session_id"], chunk_offset_sec=None, chunk_duration_sec=0.0)
        f_old.unlink()  # Abandoned source disappears from disk!

        f_new = self.ram.buffer_dir / "r26_fresh.wav"
        f_new.write_bytes(b"RIFF" + b"N" * 512)
        stn, hn = f_new.stat(), compute_file_sha256(f_new)
        cn = self.store.claim_watched_file(f_new, stn.st_size, stn.st_mtime_ns, s3["session_id"], sha256=hn)
        assert cn is not None
        # Fresh reservation MUST succeed (abandoned 2020-01-01 claim reaped to 'failed')!
        off_new = self.store.attach_claim_timeline(f_new, cn["claim_id"], session_id=s3["session_id"], chunk_offset_sec=None, chunk_duration_sec=10.0)
        self.assertEqual(off_new, 0.0)
        with self.store._connect() as conn:
            old_status = conn.execute("SELECT status FROM watched_files WHERE file_path = ?", (str(f_old.resolve()),)).fetchone()["status"]
        self.assertEqual(old_status, "failed")

        # Contrast: Old-timestamp claim backed by an active worker task MUST remain protected (NOT reaped)!
        f_wk = self.ram.buffer_dir / "r26_active_wk.wav"
        f_wk.write_bytes(b"RIFF" + b"K" * 512)
        stwk, hwk = f_wk.stat(), compute_file_sha256(f_wk)
        cwk = self.store.claim_watched_file(f_wk, stwk.st_size, stwk.st_mtime_ns, s3["session_id"], sha256=hwk, now_iso="2020-01-01T00:00:00Z")
        assert cwk is not None
        self.store.attach_claim_timeline(f_wk, cwk["claim_id"], session_id=s3["session_id"], chunk_offset_sec=None, chunk_duration_sec=0.0)
        self.store.enqueue_worker_task(
            session_id=s3["session_id"], chunk_index=1, segment_rel_path="queued/r26_wk.wav",
            time_offset_sec=10.0, duration_sec=0.0, source_file_path=str(f_wk.resolve()),
            source_size_bytes=stwk.st_size, source_mtime_ns=stwk.st_mtime_ns, source_sha256=hwk,
            source_claim_id=cwk["claim_id"], initial_status="pending",
        )
        f_after = self.ram.buffer_dir / "r26_after_wk.wav"
        f_after.write_bytes(b"RIFF" + b"A" * 512)
        sta, ha = f_after.stat(), compute_file_sha256(f_after)
        ca = self.store.claim_watched_file(f_after, sta.st_size, sta.st_mtime_ns, s3["session_id"], sha256=ha)
        assert ca is not None
        with self.assertRaises(PermissionError):
            self.store.attach_claim_timeline(f_after, ca["claim_id"], session_id=s3["session_id"], chunk_offset_sec=None, chunk_duration_sec=10.0)
        with self.store._connect() as conn:
            wk_status = conn.execute("SELECT status FROM watched_files WHERE file_path = ?", (str(f_wk.resolve()),)).fetchone()["status"]
        self.assertEqual(wk_status, "claiming")

    def test_r27_p1_01_worker_underestimated_positive_duration_expansion_reallocates_cleanly(self) -> None:
        """Positive underestimated worker task [0,1) expanding to 4s after successor [1,5) commits reallocates cleanly to [5,9) with cursor 9s."""
        reg_a = self.coordinator.register_worker(
            {"worker_id": "wk_r27_a", "display_name": "R27-A", "gpu_class": "rtx"},
            cluster_token=self.coordinator.cluster_token,
        )
        reg_b = self.coordinator.register_worker(
            {"worker_id": "wk_r27_b", "display_name": "R27-B", "gpu_class": "rtx"},
            cluster_token=self.coordinator.cluster_token,
        )
        w_a, tok_a = reg_a["worker"]["worker_id"], reg_a["worker_token"]
        w_b, tok_b = reg_b["worker"]["worker_id"], reg_b["worker_token"]

        for label, b_segments in [
            ("transcribed_successor", [{"start": 0.0, "end": 4.0, "text": "B-speech"}]),
            ("silent_successor", []),
        ]:
            sess = self.store.create_session(title=f"R27_{label}", channel_name="Stage", domain_pack="tech")
            fa = self.ram.buffer_dir / f"r27_{label}_a.wav"
            fa.write_bytes(b"RIFF" + (label + "a").encode() * 32)
            sta, ha = fa.stat(), compute_file_sha256(fa)
            fb = self.ram.buffer_dir / f"r27_{label}_b.wav"
            fb.write_bytes(b"RIFF" + (label + "b").encode() * 32)
            stb, hb = fb.stat(), compute_file_sha256(fb)

            # Task A reserves [0,1) (positive underestimated duration), Task B reserves [1,5)
            ta = self.store.enqueue_worker_task(
                session_id=sess["session_id"], chunk_index=0, segment_rel_path=f"queued/r27_{label}_a.wav",
                time_offset_sec=0.0, duration_sec=1.0, source_file_path=str(fa.resolve()),
                source_size_bytes=sta.st_size, source_mtime_ns=sta.st_mtime_ns, source_sha256=ha,
            )
            tb = self.store.enqueue_worker_task(
                session_id=sess["session_id"], chunk_index=1, segment_rel_path=f"queued/r27_{label}_b.wav",
                time_offset_sec=1.0, duration_sec=4.0, source_file_path=str(fb.resolve()),
                source_size_bytes=stb.st_size, source_mtime_ns=stb.st_mtime_ns, source_sha256=hb,
            )
            la = self.store.lease_next_task(w_a)
            lb = self.store.lease_next_task(w_b)
            assert la and lb and la["task_id"] == ta["task_id"] and lb["task_id"] == tb["task_id"]

            # B completes FIRST at [1,5)
            self.coordinator.submit_callback(
                lb["task_id"],
                {"worker_id": w_b, "lease_token": lb["lease_token"], "status": "completed", "segments": b_segments},
                provided_token=tok_b,
            )
            # A completes SECOND with 4s of transcript against its 1s reservation -> MUST reallocate to [5,9) and cursor 9.0s!
            self.coordinator.submit_callback(
                la["task_id"],
                {"worker_id": w_a, "lease_token": la["lease_token"], "status": "completed", "segments": [{"start": 0.0, "end": 4.0, "text": "A-expanded"}]},
                provided_token=tok_a,
            )
            segs = self.store.get_segments(sess["session_id"])
            a_seg = [s for s in segs if s["text"] == "A-expanded"]
            self.assertEqual(len(a_seg), 1, label)
            self.assertEqual((float(a_seg[0]["start_sec"]), float(a_seg[0]["end_sec"])), (5.0, 9.0), label)
            self.assertEqual(self.store.get_session_timeline_cursor(sess["session_id"]), 9.0, label)
            with self.store._connect() as conn:
                ivs = conn.execute(
                    "SELECT start_sec, end_sec FROM session_media_intervals WHERE session_id = ? ORDER BY start_sec",
                    (sess["session_id"],),
                ).fetchall()
            self.assertEqual([(float(r["start_sec"]), float(r["end_sec"])) for r in ivs], [(1.0, 5.0), (5.0, 9.0)], label)


if __name__ == "__main__":
    unittest.main()

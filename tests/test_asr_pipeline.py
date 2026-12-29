from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from livescribe.asr import (
    ASRSegment,
    MockASRAdapter,
    OpenAIWhisperAdapter,
    normalize_whisper_cpp_json,
)
from livescribe.config import AppConfig
from livescribe.glossary import GlossaryRegistry
from livescribe.gpu_lock import gpu_execution_lock
from livescribe.pipeline import (
    StreamCaptureWorker,
    TranscriptionPipeline,
    WatchFolderIngester,
    parse_segment_identity,
    trim_overlap_segments,
)
from livescribe.ram_buffer import RamBufferGuard
from livescribe.storage import LiveScribeStore


class _MockASRServerHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        assert b"multipart/form-data" in self.headers.get("Content-Type", "").encode("utf-8")
        assert b"audio.wav" in body
        resp = {
            "language": "zh",
            "segments": [
                {"start": 0.0, "end": 3.2, "text": "使用 VLLM 优化推理延迟。"},
            ],
        }
        payload = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class ASRandPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="ls_test_pipe_")
        self.root = Path(self.tmp.name)
        self.config = AppConfig(
            data_dir=self.root / "data",
            buffer_dir=self.root / "buf",
            asr_backend="mock",
            prefer_ram_disk=False,
            overlap_seconds=0.0,
        )
        self.store = LiveScribeStore(self.config.db_path)
        self.glossary = GlossaryRegistry()
        self.ram_buffer = RamBufferGuard(
            buffer_dir=self.config.buffer_dir,
            max_disk_mb=64,
            auto_cleanup=True,
            prefer_ram_disk=False,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_whisper_cpp_json_normalization(self) -> None:
        raw = {
            "transcription": [
                {"offsets": {"from": 0, "to": 2500}, "text": "  Hello world  "},
                {"timestamps": {"from": "00:00:02,500", "to": "00:00:06,100"}, "text": "Second line"},
            ]
        }
        segs = normalize_whisper_cpp_json(raw)
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0].start, 0.0)
        self.assertAlmostEqual(segs[0].end, 2.5)
        self.assertAlmostEqual(segs[1].start, 2.5)
        self.assertAlmostEqual(segs[1].end, 6.1)

    def test_overlap_trimming_drops_duplicates_and_shifts_timeline(self) -> None:
        raw = [
            ASRSegment(0.5, 4.0, "duplicate tail utterance"),
            ASRSegment(7.5, 11.2, "boundary utterance kept"),
            ASRSegment(11.4, 15.0, "fresh segment content"),
        ]
        trimmed = trim_overlap_segments(raw, overlap_used=8.0, prior_duration=180.0)
        self.assertEqual(len(trimmed), 2)
        self.assertEqual(trimmed[0].text, "boundary utterance kept")
        self.assertAlmostEqual(trimmed[0].start, 180.0)
        self.assertAlmostEqual(trimmed[0].end, 183.2)
        self.assertAlmostEqual(trimmed[1].start, 183.4)

    def test_openai_whisper_adapter_multipart_upload(self) -> None:
        srv = HTTPServer(("127.0.0.1", 0), _MockASRServerHandler)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            audio = self.root / "audio.wav"
            audio.write_bytes(b"RIFF" + b"\x00" * 64)
            adapter = OpenAIWhisperAdapter(
                base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                api_key="test-key",
                model_name="whisper-1",
            )
            res = adapter.transcribe(audio, language="zh", initial_prompt="vLLM")
            self.assertEqual(len(res.segments), 1)
            self.assertIn("VLLM", res.segments[0].text)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_local_pipeline_transcribes_corrects_and_cleans_buffer(self) -> None:
        sess = self.store.create_session(title="Live Test", channel_name="Stage A", domain_pack="tech")
        seg_file = self.ram_buffer.buffer_dir / "stage_a_000.wav"
        seg_file.write_bytes(b"RIFF" + b"\x00" * 1024)

        pipeline = TranscriptionPipeline(
            self.store,
            self.ram_buffer,
            self.glossary,
            self.config,
            asr_adapter=MockASRAdapter(),
        )
        # Bypass ffmpeg dependency in unit test by stubbing prepare_wav_with_overlap
        pipeline.prepare_wav_with_overlap = lambda seg, prev, work, **kw: (seg, 0.0, 10.0)  # type: ignore[method-assign]

        result = pipeline.process_segment(sess["session_id"], seg_file, cleanup_source=True)
        self.assertEqual(result["mode"], "local")
        self.assertEqual(result["ingested_count"], 2)
        self.assertGreater(result["cleaned_bytes"], 0)
        self.assertFalse(seg_file.exists())

        stored = self.store.get_segments(sess["session_id"])
        self.assertEqual(len(stored), 2)
        self.assertIn("vLLM", stored[0]["text"])
        self.assertIn("KV Cache", stored[0]["text"])
        self.assertIn("tmpfs", stored[1]["text"])

    def test_watch_folder_ingester_detects_sealed_files(self) -> None:
        watch_dir = self.root / "watch" / "ConferenceStage"
        watch_dir.mkdir(parents=True)
        f = watch_dir / "keynote_001.wav"
        f.write_bytes(b"RIFF" + b"\x00" * 512)

        pipeline = TranscriptionPipeline(
            self.store,
            self.ram_buffer,
            self.glossary,
            self.config,
            asr_adapter=MockASRAdapter(),
        )
        pipeline.prepare_wav_with_overlap = lambda seg, prev, work, **kw: (seg, 0.0, 12.0)  # type: ignore[method-assign]

        ingester = WatchFolderIngester(
            self.root / "watch",
            pipeline,
            domain_pack="tech",
            stability_seconds=0.2,
        )
        # First pass records size; second pass after stability window ingests
        self.assertEqual(ingester.scan_once(), [])
        time.sleep(0.25)
        res = ingester.scan_once()
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["ingested_count"], 2)
        # Third pass skips already processed file
        self.assertEqual(ingester.scan_once(), [])

    def test_stream_capture_url_validation_and_segment_identity(self) -> None:
        self.assertEqual(parse_segment_identity(Path("talk_007.wav")), ("talk", 7, "wav"))
        with self.assertRaises(ValueError):
            StreamCaptureWorker(
                stream_url="file:///etc/passwd",
                channel_name="Bad",
                session_id="s1",
                ram_buffer=self.ram_buffer,
                config=self.config,
            )
        with self.assertRaises(ValueError):
            StreamCaptureWorker(
                stream_url="-f lavfi",
                channel_name="Bad",
                session_id="s1",
                ram_buffer=self.ram_buffer,
                config=self.config,
            )
        worker = StreamCaptureWorker(
            stream_url="https://stream.example.org/live.m3u8",
            channel_name="Stage A",
            session_id="ses_01",
            ram_buffer=self.ram_buffer,
            config=self.config,
        )
        cmd = worker.build_ffmpeg_command()
        self.assertIsInstance(cmd, list)
        self.assertIn("-vn", cmd)
        self.assertIn("https://stream.example.org/live.m3u8", cmd)

    def test_gpu_lock_cross_platform(self) -> None:
        lock_file = self.root / "gpu.lock"
        with gpu_execution_lock("unit-test", lock_path=lock_file) as waited:
            self.assertGreaterEqual(waited, 0.0)


if __name__ == "__main__":
    unittest.main()

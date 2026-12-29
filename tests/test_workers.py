from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from livescribe.asr import MockASRAdapter
from livescribe.config import AppConfig
from livescribe.glossary import GlossaryRegistry
from livescribe.ram_buffer import RamBufferGuard
from livescribe.server import LiveScribeApp, create_server
from livescribe.storage import LiveScribeStore
from livescribe.workers import WorkerAgent, WorkerCoordinator


class DistributedWorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="ls_test_worker_")
        self.root = Path(self.tmp.name)
        self.config = AppConfig(
            host="127.0.0.1",
            port=0,
            data_dir=self.root / "data",
            buffer_dir=self.root / "buf",
            api_token="cluster-secret-token-123",
            asr_backend="mock",
            prefer_ram_disk=False,
        )
        self.store = LiveScribeStore(self.config.db_path)
        self.glossary = GlossaryRegistry()
        self.ram_buffer = RamBufferGuard(
            buffer_dir=self.config.buffer_dir,
            max_disk_mb=64,
            auto_cleanup=True,
            prefer_ram_disk=False,
        )
        self.coordinator = WorkerCoordinator(
            self.store,
            self.ram_buffer,
            self.glossary,
            cluster_token=self.config.api_token,
            lease_seconds=120,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_strict_token_auth_never_bypasses_when_missing(self) -> None:
        with self.assertRaises(PermissionError):
            self.coordinator.register_worker({"worker_id": "gpu-1"}, cluster_token=None)
        with self.assertRaises(PermissionError):
            self.coordinator.register_worker({"worker_id": "gpu-1"}, cluster_token="wrong-token")

        reg = self.coordinator.register_worker(
            {"worker_id": "gpu-1", "gpu_class": "RTX 4090", "gpu_score": 200},
            cluster_token=self.config.api_token,
        )
        worker_token = reg["worker_token"]

        # Missing token MUST fail (regression test against legacy auth bypass!)
        with self.assertRaises(PermissionError):
            self.coordinator.heartbeat({"worker_id": "gpu-1"}, provided_token=None)
        with self.assertRaises(PermissionError):
            self.coordinator.pull_task({"worker_id": "gpu-1"}, provided_token="invalid")

        hb = self.coordinator.heartbeat({"worker_id": "gpu-1"}, provided_token=worker_token)
        self.assertEqual(hb["status"], "ok")

    def test_lease_expiry_automatically_requeues_task(self) -> None:
        sess = self.store.create_session(title="Lease Test", channel_name="Lab", domain_pack="tech")
        seg = self.ram_buffer.buffer_dir / "lease_001.wav"
        seg.write_bytes(b"RIFF" + b"\x00" * 512)
        task = self.store.enqueue_worker_task(
            session_id=sess["session_id"],
            chunk_index=0,
            segment_rel_path="lease_001.wav",
            domain_pack="tech",
        )
        reg = self.coordinator.register_worker({"worker_id": "gpu-a"}, cluster_token=self.config.api_token)
        pulled = self.coordinator.pull_task({"worker_id": "gpu-a"}, provided_token=reg["worker_token"])
        self.assertEqual(pulled["task"]["task_id"], task["task_id"])

        # Force-expire lease in the future
        requeued = self.store.release_expired_leases(now_iso="2099-01-01T00:00:00Z")
        self.assertEqual(requeued, [task["task_id"]])
        refreshed = self.store.get_worker_task(task["task_id"])
        self.assertEqual(refreshed["status"], "pending")
        self.assertIsNone(refreshed["assigned_worker_id"])

    def test_audio_download_blocks_path_traversal(self) -> None:
        sess = self.store.create_session(title="Traversal Test", channel_name="Lab", domain_pack="tech")
        secret_file = self.root / "outside_secret.txt"
        secret_file.write_text("top-secret", encoding="utf-8")

        task = self.store.enqueue_worker_task(
            session_id=sess["session_id"],
            chunk_index=0,
            segment_rel_path="../outside_secret.txt",
            domain_pack="tech",
        )
        reg = self.coordinator.register_worker({"worker_id": "gpu-x"}, cluster_token=self.config.api_token)
        pulled = self.coordinator.pull_task({"worker_id": "gpu-x"}, provided_token=reg["worker_token"])["task"]

        with self.assertRaises(PermissionError):
            self.coordinator.resolve_task_audio_path(
                task["task_id"],
                worker_id="gpu-x",
                provided_token=reg["worker_token"],
                lease_token=pulled["lease_token"],
            )

    def test_end_to_end_worker_agent_round_trip_and_auto_cleanup(self) -> None:
        app = LiveScribeApp(
            config=self.config,
            store=self.store,
            ram_buffer=self.ram_buffer,
            glossary=self.glossary,
            coordinator=self.coordinator,
        )
        httpd = create_server(app)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            sess = self.store.create_session(title="Remote GPU Test", channel_name="Stage B", domain_pack="tech")
            seg_file = self.ram_buffer.buffer_dir / "stage_b_001.wav"
            seg_file.write_bytes(b"RIFF" + b"\x00" * 4096)
            task = self.store.enqueue_worker_task(
                session_id=sess["session_id"],
                chunk_index=1,
                segment_rel_path="stage_b_001.wav",
                domain_pack="tech",
            )

            agent = WorkerAgent(
                server_url=f"http://127.0.0.1:{httpd.server_port}",
                cluster_token=self.config.api_token,
                worker_id="rtx-node-01",
                gpu_class="RTX 4090",
                gpu_score=240,
                asr_adapter=MockASRAdapter(),
                config=self.config,
                temp_dir=self.root / "worker_tmp",
            )
            agent.register()
            outcome = agent.run_once()
            self.assertEqual(outcome, "completed")

            done_task = self.store.get_worker_task(task["task_id"])
            self.assertEqual(done_task["status"], "completed")
            self.assertEqual(done_task["progress"], 100)

            # Verify glossary correction applied and buffered audio auto-deleted!
            segs = self.store.get_segments(sess["session_id"])
            self.assertEqual(len(segs), 2)
            self.assertIn("vLLM", segs[0]["text"])
            self.assertFalse(seg_file.exists())
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()

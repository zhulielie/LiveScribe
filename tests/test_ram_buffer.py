from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

from livescribe.ram_buffer import RamBufferGuard


class RamBufferGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="ls_test_ram_")
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_auto_cleanup_deletes_segment_and_tracks_freed_bytes(self) -> None:
        events: list[dict] = []
        guard = RamBufferGuard(
            buffer_dir=self.root / "buf",
            max_disk_mb=32,
            auto_cleanup=True,
            prefer_ram_disk=False,
            on_cleanup_event=events.append,
        )
        seg = guard.buffer_dir / "chan_001.wav"
        seg.write_bytes(b"\x00" * 64_000)

        report = guard.cleanup_after_transcription(seg, channel_name="Stage A")
        self.assertEqual(len(report.deleted_files), 1)
        self.assertEqual(report.freed_bytes, 64_000)
        self.assertFalse(seg.exists())
        self.assertEqual(len(events), 1)
        self.assertEqual(guard.status()["total_cleaned_files"], 1)

    def test_preserved_channel_is_not_deleted_on_auto_cleanup(self) -> None:
        guard = RamBufferGuard(
            buffer_dir=self.root / "buf",
            max_disk_mb=32,
            auto_cleanup=True,
            prefer_ram_disk=False,
            preserved_channels=["ArchiveStage"],
        )
        seg = guard.buffer_dir / "ArchiveStage_001.wav"
        seg.write_bytes(b"\x01" * 4096)

        report = guard.cleanup_after_transcription(seg, channel_name="ArchiveStage")
        self.assertEqual(len(report.deleted_files), 0)
        self.assertEqual(report.preserved_files, 1)
        self.assertTrue(seg.exists())

    def test_budget_cap_evicts_oldest_inactive_files_and_protects_active(self) -> None:
        guard = RamBufferGuard(
            buffer_dir=self.root / "buf",
            max_disk_mb=16,  # 16 MB minimum enforced cap
            auto_cleanup=True,
            prefer_ram_disk=False,
        )
        # Create three 7 MB chunks => 21 MB > 16 MB cap
        f1 = guard.buffer_dir / "old_001.wav"
        f2 = guard.buffer_dir / "mid_002.wav"
        f3 = guard.buffer_dir / "active_003.wav"
        chunk = b"0" * (7 * 1024 * 1024)
        f1.write_bytes(chunk)
        f2.write_bytes(chunk)
        f3.write_bytes(chunk)
        now = time.time()
        os.utime(f1, (now - 300, now - 300))
        os.utime(f2, (now - 200, now - 200))
        os.utime(f3, (now - 100, now - 100))

        guard.mark_active(f3)

        dry = guard.enforce_budget(dry_run=True)
        self.assertGreaterEqual(len(dry.deleted_files), 1)
        self.assertTrue(f1.exists())
        self.assertTrue(f3.exists())

        real = guard.enforce_budget(dry_run=False)
        self.assertFalse(f1.exists())
        self.assertTrue(f3.exists())
        self.assertLessEqual(real.remaining_bytes, guard.max_bytes)

    def test_path_escape_raises_permission_error(self) -> None:
        guard = RamBufferGuard(buffer_dir=self.root / "buf", prefer_ram_disk=False)
        outside = self.root / "outside.wav"
        outside.write_bytes(b"secret")
        with self.assertRaises(PermissionError):
            guard.cleanup_after_transcription(outside)


if __name__ == "__main__":
    unittest.main()

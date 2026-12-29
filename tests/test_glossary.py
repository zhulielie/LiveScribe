from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from livescribe.glossary import GlossaryRegistry, _parse_simple_yaml


class GlossaryTests(unittest.TestCase):
    def test_builtin_packs_load_and_build_whisper_prompt(self) -> None:
        reg = GlossaryRegistry()
        pack_ids = {p.pack_id for p in reg.list_packs()}
        self.assertTrue({"tech", "lecture", "finance", "general"}.issubset(pack_ids))

        prompt = reg.get("tech").build_whisper_prompt()
        self.assertIn("Kubernetes", prompt)
        self.assertIn("vLLM", prompt)

    def test_exact_and_fuzzy_correction_with_accurate_diff_spans(self) -> None:
        reg = GlossaryRegistry()
        raw = "今天我们部署 VLLM 和 KV开雪，配合 tempfs 与 OpenTelmetry 监控。"
        corrected, spans = reg.correct_text(raw, "tech", enable_fuzzy=True)

        self.assertIn("vLLM", corrected)
        self.assertIn("KV Cache", corrected)
        self.assertIn("tmpfs", corrected)
        self.assertIn("OpenTelemetry", corrected)
        self.assertGreaterEqual(len(spans), 4)

        for sp in spans:
            self.assertEqual(corrected[sp.start : sp.end], sp.corrected)

    def test_custom_yaml_domain_pack_loading(self) -> None:
        yaml_text = """
id: robotics
name: Robotics Lab
description: Custom robotics pack
prompt_prefix: "Robotics seminar terms:"
hotwords:
  - ROS2
  - LiDAR
rules:
  - canonical: LiDAR
    aliases: [激光雷达Lidar, Lidaar]
    category: sensor
"""
        with tempfile.TemporaryDirectory(prefix="ls_yaml_") as tmp:
            pack_path = Path(tmp) / "robotics.yaml"
            pack_path.write_text(yaml_text, encoding="utf-8")
            reg = GlossaryRegistry(extra_dirs=[Path(tmp)])
            pack = reg.get("robotics")
            self.assertEqual(pack.name, "Robotics Lab")
            corrected, spans = reg.correct_text("测试 激光雷达Lidar 标定流程", "robotics")
            self.assertIn("LiDAR", corrected)
            self.assertEqual(len(spans), 1)
            self.assertEqual(spans[0].corrected, "LiDAR")

        # Also validate minimal fallback parser directly
        parsed = _parse_simple_yaml(yaml_text)
        self.assertEqual(parsed["id"], "robotics")


if __name__ == "__main__":
    unittest.main()

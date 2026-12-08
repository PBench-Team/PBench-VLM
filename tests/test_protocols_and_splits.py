"""Validate bundled protocols, frozen splits, leak isolation, and config templates."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from pbench_vlm.io import read_json

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS_DIR = REPO_ROOT / "protocols"
CONFIGS_DIR = REPO_ROOT / "configs"


class ProtocolsAndSplitsTests(unittest.TestCase):
    def test_fixed_evidence_split_counts_and_zero_leakage(self) -> None:
        test_split = read_json(PROTOCOLS_DIR / "splits/fixed_evidence_test.json")
        oneshot = read_json(PROTOCOLS_DIR / "splits/fixed_evidence_oneshot.json")
        full_split = read_json(PROTOCOLS_DIR / "splits/full_video_215.json")

        self.assertEqual(test_split["episode_count"], 137)
        self.assertEqual(test_split["question_count"], 595)
        self.assertEqual(len(test_split["test_episode_ids"]), 137)
        self.assertEqual(len(test_split["questions"]), 595)
        self.assertEqual(len(test_split["excluded_exemplar_episode_ids"]), 75)
        self.assertEqual(len(test_split["excluded_dev_episode_ids"]), 3)

        test_eps = set(test_split["test_episode_ids"])
        exemplar_eps = {ex["episode_id"] for ex in oneshot["exemplars"].values()}
        self.assertEqual(test_eps & exemplar_eps, set())
        self.assertEqual(test_eps & set(test_split["excluded_exemplar_episode_ids"]), set())
        self.assertEqual(test_eps & set(test_split["excluded_dev_episode_ids"]), set())
        self.assertTrue(exemplar_eps.issubset(set(test_split["excluded_exemplar_episode_ids"])))

        self.assertEqual(full_split["episode_count"], 215)
        self.assertEqual(len(full_split["episode_ids"]), 215)
        self.assertTrue(test_eps.issubset(set(full_split["episode_ids"])))

    def test_config_templates_valid_json_and_clean(self) -> None:
        configs = list(CONFIGS_DIR.rglob("*.json"))
        self.assertGreaterEqual(len(configs), 6)
        for cfg_path in configs:
            text = cfg_path.read_text(encoding="utf-8")
            obj = json.loads(text)
            self.assertIn("system_id", obj)
            self.assertIn("track", obj)
            self.assertIn("adapter", obj)
            for forbidden in ("/Users/", "/lpai/", "/mnt/"):
                self.assertNotIn(forbidden, text, f"Hardcoded path in {cfg_path}")


if __name__ == "__main__":
    unittest.main()

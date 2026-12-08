"""Tests for exact rational optimal one-to-one temporal event matching."""

from __future__ import annotations

import unittest

from pbench_vlm.matching import detection_metrics, match_events, temporal_iou


class MatchingTests(unittest.TestCase):
    def test_temporal_iou(self) -> None:
        self.assertAlmostEqual(temporal_iou(0.0, 4.0, 2.0, 6.0), 1.0 / 3.0)
        self.assertEqual(temporal_iou(0.0, 2.0, 2.0, 4.0), 0.0)
        with self.assertRaises(ValueError):
            temporal_iou(3.0, 2.0, 0.0, 1.0)

    def test_maximum_cardinality_over_greedy_iou(self) -> None:
        refs = [
            {"event_id": "r1", "event_type": "action", "rubric_id": "door_open", "start_s": 0.0, "end_s": 10.0},
            {"event_id": "r2", "event_type": "action", "rubric_id": "door_open", "start_s": 10.0, "end_s": 20.0},
        ]
        preds = [
            {"event_id": "p1", "event_type": "action", "rubric_id": "door_open", "start_s": 1.0, "end_s": 10.0},
            {"event_id": "p2", "event_type": "action", "rubric_id": "door_open", "start_s": 6.0, "end_s": 16.0},
        ]
        # p1 overlaps r1 (0.9); p2 overlaps r1 (0.25) and r2 (0.43). At threshold 0.3, optimal cardinality is 2.
        res = match_events(refs, preds, threshold=0.3)
        pairs = {(m["reference_id"], m["prediction_id"]) for m in res["matches"]}
        self.assertEqual(pairs, {("r1", "p1"), ("r2", "p2")})

    def test_rubric_mismatch_never_matches(self) -> None:
        refs = [{"event_id": "r1", "event_type": "action", "rubric_id": "door_open", "start_s": 0.0, "end_s": 5.0}]
        preds = [{"event_id": "p1", "event_type": "action", "rubric_id": "drawer_open", "start_s": 0.0, "end_s": 5.0}]
        res = match_events(refs, preds, threshold=0.5)
        self.assertEqual(res["matches"], [])
        self.assertEqual(res["unmatched_reference_ids"], ["r1"])

    def test_detection_metrics_zero_denominators(self) -> None:
        m = detection_metrics(0, 0, 0)
        self.assertIsNone(m["precision"])
        self.assertIsNone(m["recall"])
        self.assertIsNone(m["f1"])


if __name__ == "__main__":
    unittest.main()

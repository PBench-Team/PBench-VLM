"""Tests for deterministic JSON envelope extraction and contract validation."""

from __future__ import annotations

import json
import unittest

from pbench_vlm.parsing import parse_prediction


def _clip_contract() -> dict:
    return {
        "kind": "clip",
        "active_views": ["wrist", "left_rear", "right_rear"],
        "rubric_ids": ["pick_target_cube", "place_target_cell"],
        "rule_ids": [],
        "dependency_id": None,
        "duration_s": 5.0,
        "issue_policy": "penalty_known_reasons",
    }


def _valid_clip() -> dict:
    return {
        "rubric_id": "pick_target_cube",
        "rule_id": None,
        "action_result": "completed",
        "evidence_role": "positive",
        "compliance_issues": [],
        "compliance_assessment": "compliant",
        "actual_object": "black cube",
        "actual_source": "table",
        "actual_target": None,
        "evidence_views": ["left_rear"],
        "evidence_description": "The gripper lifts the black cube cleanly.",
        "start_s": 0.5,
        "end_s": 4.5,
    }


class ParsingTests(unittest.TestCase):
    def test_valid_direct_json(self) -> None:
        res = parse_prediction(json.dumps(_valid_clip()), _clip_contract(), extraction_policy="strict")
        self.assertTrue(res["schema_valid"])
        self.assertFalse(res["fatal"])
        self.assertEqual(res["extraction"]["strategy"], "direct_json")

    def test_markdown_fence_and_wrapper_in_compatible_mode(self) -> None:
        wrapped = "Here is the evaluation:\n```json\n" + json.dumps({"answer": _valid_clip()}) + "\n```"
        res = parse_prediction(wrapped, _clip_contract(), extraction_policy="compatible")
        self.assertTrue(res["schema_valid"])
        self.assertEqual(res["extraction"]["strategy"], "markdown_json")
        self.assertEqual(res["extraction"]["wrapper_path"], ["answer"])

        strict = parse_prediction(wrapped, _clip_contract(), extraction_policy="strict")
        self.assertTrue(strict["fatal"])

    def test_duplicate_keys_and_nonfinite_rejected(self) -> None:
        raw = '{"rubric_id": "pick_target_cube", "rubric_id": "place_target_cell"}'
        res = parse_prediction(raw, _clip_contract())
        self.assertTrue(res["fatal"])
        self.assertEqual(res["errors"][0]["code"], "duplicate_key")

        nan_raw = json.dumps(_valid_clip()).replace("4.5", "NaN")
        res_nan = parse_prediction(nan_raw, _clip_contract())
        self.assertTrue(res_nan["fatal"])
        self.assertEqual(res_nan["errors"][0]["code"], "nonfinite_number")

    def test_time_epsilon_clamping_and_out_of_bounds(self) -> None:
        clip = _valid_clip()
        clip["end_s"] = 5.0000005
        res = parse_prediction(json.dumps(clip), _clip_contract())
        self.assertTrue(res["schema_valid"])
        self.assertEqual(res["normalizations"][0]["code"], "clamp_time")

        clip["end_s"] = 5.5
        res_bad = parse_prediction(json.dumps(clip), _clip_contract())
        self.assertFalse(res_bad["schema_valid"])
        self.assertIn("end_s", res_bad["invalid_fields"])

    def test_single_event_clip_unwrap_and_optional_issues(self) -> None:
        clip = _valid_clip()
        del clip["compliance_issues"]
        payload = {"events": [clip]}
        res = parse_prediction(json.dumps(payload), _clip_contract(), extraction_policy="compatible")
        self.assertTrue(res["schema_valid"])
        self.assertEqual(res["extraction"]["structure_template"], "single_event_clip")


if __name__ == "__main__":
    unittest.main()

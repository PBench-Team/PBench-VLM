"""Tests for fixed-evidence and full-video metric calculation."""

from __future__ import annotations

import json
import unittest

from pbench_vlm.metrics import aggregate_events, aggregate_fields, compare_fields, evaluate_events
from pbench_vlm.parsing import parse_prediction


class MetricsTests(unittest.TestCase):
    def test_clip_joint_and_penalty_subset_scoring(self) -> None:
        ref = {
            "question_id": "q001-abc-none",
            "base_question_id": "q001",
            "grid_id": "2-3",
            "kind": "clip",
            "view_combo": "abc",
            "joint_fields": ["rubric_id", "action_result", "evidence_role"],
            "fields": [
                {"field": "rubric_id", "expected": "pick_back_bread", "allowed": ["pick_back_bread"], "kind": "enum", "status": "eligible", "reason_codes": []},
                {"field": "action_result", "expected": "completed", "allowed": ["completed", "attempted_not_completed", "unobservable"], "kind": "enum", "status": "eligible", "reason_codes": []},
                {"field": "evidence_role", "expected": "penalty", "allowed": ["positive", "negative", "penalty"], "kind": "enum", "status": "eligible", "reason_codes": []},
                {"field": "compliance_issues", "expected": ["wrong_source"], "allowed": ["wrong_source", "wrong_order"], "kind": "set", "comparison": "annotated_subset", "status": "eligible", "reason_codes": []},
            ],
        }
        contract = {
            "kind": "clip",
            "active_views": ["wrist", "left_rear", "right_rear"],
            "rubric_ids": ["pick_back_bread"],
            "rule_ids": [],
            "dependency_id": None,
            "duration_s": 4.0,
            "issue_policy": "penalty_known_reasons",
        }
        pred_obj = {
            "rubric_id": "pick_back_bread",
            "rule_id": None,
            "action_result": "completed",
            "evidence_role": "penalty",
            "compliance_issues": ["wrong_source", "wrong_order"],
            "compliance_assessment": "violation",
            "actual_object": "bread",
            "actual_source": "front box",
            "actual_target": None,
            "evidence_views": ["left_rear"],
            "evidence_description": "Picked from front box instead of back box.",
            "start_s": 0.0,
            "end_s": 3.5,
        }
        parsed = parse_prediction(json.dumps(pred_obj), contract)
        rows = compare_fields(ref, parsed)
        by_field = {r["field"]: r for r in rows}
        self.assertTrue(by_field["joint"]["correct"])
        self.assertTrue(by_field["compliance_issues"]["correct"])
        self.assertEqual(by_field["compliance_issues"]["extra_reasons"], ["wrong_order"])

        agg = aggregate_fields(rows)
        joint_all = next(a for a in agg if a["field"] == "joint" and a["grid_id"] == "all")
        self.assertEqual((joint_all["correct"], joint_all["denominator"]), (1, 1))

    def test_full_video_event_recall(self) -> None:
        ref = {
            "question_id": "ep001-abc-full",
            "base_question_id": "ep001",
            "grid_id": "3-1",
            "view_combo": "abc",
            "event_policies": {
                "action": {"evaluation_mode": "annotated_recall", "reference_ready": True, "reason_codes": []},
                "danger": {"evaluation_mode": "annotated_recall", "reference_ready": True, "reason_codes": []},
                "stagnation": {"evaluation_mode": "annotated_recall", "reference_ready": True, "reason_codes": []},
            },
            "event_references": [
                {
                    "event_id": "seg_1",
                    "event_type": "action",
                    "rubric_id": "door_open",
                    "rule_id": None,
                    "start_s": 1.0,
                    "end_s": 5.0,
                    "action_result": "completed",
                    "evidence_role": "positive",
                    "compliance_issues": [],
                    "identity_usable": True,
                    "fields": [
                        {"field": "action_result", "status": "eligible"},
                        {"field": "evidence_role", "status": "eligible"},
                        {"field": "compliance_issues", "status": "needs_review"},
                    ],
                },
                {
                    "event_id": "seg_2",
                    "event_type": "stagnation",
                    "rubric_id": None,
                    "rule_id": None,
                    "start_s": 6.0,
                    "end_s": 12.0,
                    "identity_usable": True,
                    "fields": [],
                },
            ],
        }
        contract = {
            "kind": "full",
            "active_views": ["wrist", "left_rear", "right_rear"],
            "rubric_ids": ["door_open", "drawer_open"],
            "rule_ids": [],
            "dependency_id": None,
            "duration_s": 15.0,
            "issue_policy": "penalty_known_reasons",
        }
        pred_obj = {
            "events": [
                {
                    "event_id": "p1",
                    "event_type": "action",
                    "start_s": 1.2,
                    "end_s": 4.8,
                    "rubric_id": "door_open",
                    "rule_id": None,
                    "action_result": "completed",
                    "evidence_role": "positive",
                    "compliance_issues": [],
                    "compliance_assessment": "compliant",
                    "actual_object": "door",
                    "actual_source": None,
                    "actual_target": None,
                    "evidence_views": ["left_rear"],
                    "evidence_description": "Opened door.",
                },
                {
                    "event_id": "p2",
                    "event_type": "stagnation",
                    "start_s": 7.0,
                    "end_s": 11.5,
                    "rubric_id": "drawer_open",
                    "rule_id": None,
                    "action_result": None,
                    "evidence_role": None,
                    "compliance_issues": [],
                    "compliance_assessment": None,
                    "actual_object": None,
                    "actual_source": None,
                    "actual_target": None,
                    "evidence_views": ["left_rear"],
                    "evidence_description": "Stalled trying to pull drawer.",
                },
            ],
            "rubric_summary": [
                {"rubric_id": "door_open", "conclusion": "satisfied", "event_ids": ["p1"]},
                {"rubric_id": "drawer_open", "conclusion": "not_satisfied", "event_ids": []},
            ],
            "coverage_notes": [],
        }
        parsed = parse_prediction(json.dumps(pred_obj), contract)
        self.assertTrue(parsed["schema_valid"], parsed["errors"])
        ev_rows = evaluate_events(ref, parsed, [0.3, 0.5, 0.7])
        agg = aggregate_events(ev_rows)
        loc_05 = next(a for a in agg if a["event_type"] == "action" and a["metric"] == "localization" and a["threshold"] == 0.5 and a["grid_id"] == "all")
        joint_05 = next(a for a in agg if a["event_type"] == "action" and a["metric"] == "action_joint" and a["threshold"] == 0.5 and a["grid_id"] == "all")
        stag_05 = next(a for a in agg if a["event_type"] == "stagnation" and a["metric"] == "localization" and a["threshold"] == 0.5 and a["grid_id"] == "all")
        self.assertEqual((loc_05["found"], loc_05["total"]), (1, 1))
        self.assertEqual((joint_05["found"], joint_05["total"]), (1, 1))
        self.assertEqual((stag_05["found"], stag_05["total"]), (1, 1))


if __name__ == "__main__":
    unittest.main()

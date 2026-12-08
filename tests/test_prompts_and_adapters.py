"""Tests for prompt building, environment config expansion, and mock agent end-to-end execution."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from pbench_vlm.evaluator import score_predictions
from pbench_vlm.io import content_id, digest, finish_output, packet_id, resolve_env_config, start_output, write_json, write_jsonl
from pbench_vlm.prompts import make_prompt, render_task_prompt
from pbench_vlm.runner import run_evaluation

PROTOCOLS_DIR = Path(__file__).resolve().parents[1] / "protocols"


class PromptsAndAdapterTests(unittest.TestCase):
    def test_env_resolution_and_defaults(self) -> None:
        os.environ["PBENCH_TEST_VAR"] = "hello"
        try:
            cfg = {"a": "${PBENCH_TEST_VAR}", "b": "${PBENCH_UNSET_VAR:-fallback}"}
            self.assertEqual(resolve_env_config(cfg), {"a": "hello", "b": "fallback"})
        finally:
            os.environ.pop("PBENCH_TEST_VAR", None)

    def test_prompt_generation_and_mock_worker_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "bundle"
            stage = start_output(bundle, [])

            media_path = stage / "public/media/ep001-abc-full.mp4"
            media_path.parent.mkdir(parents=True, exist_ok=True)
            media_path.write_bytes(b"fake-video-bytes")

            task = {"id": "open_door_and_drawer", "rubric_ids": ["door_open", "drawer_open"], "rule_ids": []}
            prompt = make_prompt(task, "Open the door of the microwave, then pull out the drawer.", "full", "abc")
            contracts = json.loads((PROTOCOLS_DIR / "output_contracts.json").read_text(encoding="utf-8"))
            protocol = json.loads((PROTOCOLS_DIR / "protocol.json").read_text(encoding="utf-8"))

            proto_id = "test-full:" + content_id({"test": True})[:8]
            packet = {
                "schema_version": "pbench-vlm-question-v1",
                "protocol_id": proto_id,
                "question_id": "ep001-abc-full",
                "kind": "full",
                "view_combo": "abc",
                "roi_mode": "none",
                "evaluation_target": "video_agent",
                "fewshot_enabled": False,
                "prompt": prompt,
                "assets": [{"path": "media/ep001-abc-full.mp4", "kind": "video", "duration_seconds": 10.0, "sha256": digest(media_path)}],
                "output_contract": {
                    "kind": "full",
                    "active_views": ["wrist", "left_rear", "right_rear"],
                    "rubric_ids": ["door_open", "drawer_open"],
                    "rule_ids": [],
                    "dependency_id": None,
                    "duration_s": 10.0,
                    "limits": protocol["limits"],
                    "issue_policy": "penalty_known_reasons",
                },
            }
            packet["input_sha256"] = packet_id(packet)
            rendered = render_task_prompt(packet, contracts)
            self.assertIn("OUTPUT CONTRACT REFERENCE", rendered)

            write_json(stage / "public/protocol.json", {
                "protocol_id": proto_id, "track": "agent", "view_combo": "abc",
                "shots": 0, "settings": protocol, "output_contracts": contracts,
            })
            write_json(stage / "public/questions/ep001-abc-full.json", packet)
            write_jsonl(stage / "private/answers.jsonl", [{
                "question_id": "ep001-abc-full",
                "base_question_id": "ep001",
                "episode_id": "ep001",
                "grid_id": "3-1",
                "kind": "full",
                "view_combo": "abc",
                "input_sha256": packet["input_sha256"],
                "fields": [],
                "joint_fields": [],
                "event_policies": {
                    "action": {"evaluation_mode": "annotated_recall", "reference_ready": True, "reason_codes": []},
                    "danger": {"evaluation_mode": "annotated_recall", "reference_ready": True, "reason_codes": []},
                    "stagnation": {"evaluation_mode": "annotated_recall", "reference_ready": True, "reason_codes": []},
                },
                "event_references": [{
                    "event_id": "s1", "event_type": "action", "rubric_id": "door_open", "rule_id": None,
                    "start_s": 1.0, "end_s": 4.0, "action_result": "completed", "evidence_role": "positive",
                    "compliance_issues": [], "identity_usable": True,
                    "fields": [{"field": "action_result", "status": "eligible"}, {"field": "evidence_role", "status": "eligible"}],
                }],
            }])
            finish_output(stage, bundle, {"schema_version": "pbench-vlm-bundle-v1", "protocol_id": proto_id})

            # Write a tiny mock worker implementing pbench-worker-v1
            worker = root / "mock_worker.py"
            worker.write_text(
                "import argparse, json\n"
                "from pathlib import Path\n"
                "p = argparse.ArgumentParser(); p.add_argument('--request', required=True); a = p.parse_args()\n"
                "req = json.loads(Path(a.request).read_text())\n"
                "out = Path(req['output_root'])\n"
                "ans = {'events': [{'event_id': 'e1', 'event_type': 'action', 'start_s': 1.0, 'end_s': 4.0, "
                "'rubric_id': 'door_open', 'rule_id': None, 'action_result': 'completed', 'evidence_role': 'positive', "
                "'compliance_issues': [], 'compliance_assessment': 'compliant', 'actual_object': 'door', "
                "'actual_source': None, 'actual_target': None, 'evidence_views': ['left_rear'], 'evidence_description': 'ok'}], "
                "'rubric_summary': [{'rubric_id': 'door_open', 'conclusion': 'satisfied', 'event_ids': ['e1']}, "
                "{'rubric_id': 'drawer_open', 'conclusion': 'not_satisfied', 'event_ids': []}], 'coverage_notes': []}\n"
                "(out / 'final.txt').write_text(json.dumps(ans))\n"
                "(out / 'result.json').write_text(json.dumps({'interface_version': 'pbench-worker-v1', "
                "'task_id': req['task_id'], 'execution_status': 'ok', 'final_file': 'final.txt'}))\n",
                encoding="utf-8",
            )

            run_cfg = {
                "system_id": "mock-agent",
                "track": "agent",
                "adapter": "command",
                "model": "mock",
                "timeout_s": 30,
                "command": [sys.executable, str(worker)],
            }
            run_out = root / "run"
            run_summary = run_evaluation(run_cfg, bundle / "public", run_out)
            self.assertEqual(run_summary["status_counts"], {"ok": 1})
            self.assertEqual(run_summary["schema_valid_count"], 1)

            score_out = root / "score"
            metrics = score_predictions(bundle, run_out / "predictions.jsonl", score_out)
            self.assertEqual(metrics["headline"]["action.localization@0.5"]["recall"], 1.0)
            self.assertEqual(metrics["headline"]["action.action_joint@0.5"]["recall"], 1.0)
            self.assertTrue((score_out / "report.md").is_file())


if __name__ == "__main__":
    unittest.main()

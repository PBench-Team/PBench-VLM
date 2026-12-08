"""Offline scoring engine and Markdown/JSON report generator for PBench-VLM."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from .io import (
    digest,
    finish_output,
    inside,
    packet_id,
    read_json,
    read_jsonl,
    safe_id,
    start_output,
    verify_manifest,
    write_json,
    write_jsonl,
)
from .metrics import aggregate_events, aggregate_fields, compare_fields, evaluate_events, issue_metrics
from .parsing import EXTRACTION_POLICIES, EXTRACTION_VERSION, parse_prediction


def load_compiled_bundle(bundle_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load and integrity-check a compiled benchmark bundle."""
    bundle_dir = Path(bundle_dir).resolve()
    manifest = verify_manifest(bundle_dir)
    if manifest.get("schema_version") != "pbench-vlm-bundle-v1":
        raise ValueError("Not a valid PBench-VLM compiled bundle")
    settings = read_json(bundle_dir / "public/protocol.json")
    if settings["protocol_id"] != manifest["protocol_id"]:
        raise ValueError("Protocol identity mismatch")

    references = read_jsonl(bundle_dir / "private/answers.jsonl")
    packets: dict[str, dict[str, Any]] = {}
    for ref in references:
        qid = safe_id(ref["question_id"])
        packet = read_json(inside(bundle_dir / "public/questions", f"{qid}.json"))
        if (
            packet["protocol_id"] != manifest["protocol_id"]
            or packet["input_sha256"] != packet_id(packet)
            or packet["input_sha256"] != ref["input_sha256"]
        ):
            raise ValueError(f"Reference/packet binding mismatch: {qid}")
        packets[qid] = packet
    return settings, references, packets


def _load_submissions(path: Path, protocol_id: str, packets: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        qid = rec.get("question_id")
        if not isinstance(qid, str) or qid not in packets or qid in records:
            raise ValueError(f"Unknown or duplicate question_id in predictions: {qid!r}")
        if rec.get("protocol_id") != protocol_id or rec.get("input_sha256") != packets[qid]["input_sha256"]:
            raise ValueError(f"Submission identity mismatch for {qid}")
        if rec.get("execution_status") not in ("ok", "failed"):
            raise ValueError(f"Invalid execution_status for {qid}")
        if not isinstance(rec.get("raw_response"), str):
            raise ValueError(f"raw_response must be a string for {qid}")
        records[qid] = rec
    return records


def _pct(val: float | None) -> str:
    return "N/A" if val is None else f"{100.0 * val:.2f}%"


def render_report(metrics: dict[str, Any]) -> str:
    """Render an English Markdown summary aligned with Tables 4 and 5 of the PrototypeBench paper."""
    s = metrics["summary"]
    lines = [
        "# PBench-VLM Offline Evaluation Report",
        "",
        f"- **Protocol ID**: `{metrics['protocol_id']}`",
        f"- **Track**: `{metrics['track']}` | **View combo**: `{metrics['view_combo']}` | **Shots**: `{metrics['shots']}`",
        f"- **Planned questions**: {s['planned_questions']} | **Submitted**: {s['submitted_questions']}",
        f"- **Execution status**: `{s['execution_status_counts']}`",
        f"- **Schema valid**: {s['schema_valid_count']}/{s['planned_questions']}",
        f"- **Extraction**: `{s['extraction_version']}` (`{s['extraction_policy']}`)",
        "",
    ]

    if metrics["field_metrics"]:
        lines += [
            "## Fixed-Evidence Metrics (Valid-Reference Denominators)",
            "",
            "| Kind | Field | Correct / Valid | Rate |",
            "| :--- | :--- | ---: | ---: |",
        ]
        for row in metrics["field_metrics"]:
            if row["grid_id"] != "all":
                continue
            lines.append(
                f"| `{row['kind']}` | `{row['field']}` | {row['correct']}/{row['denominator']} | {_pct(row['value'])} |"
            )
        lines.append("")

    if metrics["event_metrics"]:
        lines += [
            "## Full-Video Event Retrieval Recall",
            "",
            "| tIoU | Event Type | Metric | Recovered / Eligible | Recall |",
            "| ---: | :--- | :--- | ---: | ---: |",
        ]
        for row in metrics["event_metrics"]:
            if row["grid_id"] != "all":
                continue
            lines.append(
                f"| {row['threshold']:.1f} | `{row['event_type']}` | `{row['metric']}` | "
                f"{row['found']}/{row['total']} | {_pct(row['recall'])} |"
            )
        lines.append("")

    if metrics["issue_metrics"]:
        lines += [
            "## Violation-Reason Breakdown (Fixed-Evidence Penalty Clips)",
            "",
            "| Violation Reason | Found / Total | Recall |",
            "| :--- | ---: | ---: |",
        ]
        for row in metrics["issue_metrics"]:
            lines.append(f"| `{row['issue']}` | {row['found']}/{row['total']} | {_pct(row['recall'])} |")
        lines.append("")

    return "\n".join(lines)


def score_predictions(
    bundle_dir: Path,
    predictions_file: Path,
    output_dir: Path,
    *,
    extraction_policy: str = "compatible",
) -> dict[str, Any]:
    """Score a ``predictions.jsonl`` file offline against a compiled benchmark bundle."""
    if extraction_policy not in EXTRACTION_POLICIES:
        raise ValueError(f"Unsupported extraction_policy: {extraction_policy!r}")

    bundle_dir = Path(bundle_dir).resolve()
    predictions_file = Path(predictions_file).resolve()
    settings, references, packets = load_compiled_bundle(bundle_dir)
    proto_id = settings["protocol_id"]
    records = _load_submissions(predictions_file, proto_id, packets)

    parsed_rows: list[dict[str, Any]] = []
    field_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    exec_counts: Counter[str] = Counter()
    thresholds = settings["settings"]["iou_thresholds"]

    for ref in references:
        qid = ref["question_id"]
        rec = records.get(qid)
        status = rec["execution_status"] if rec else "missing"
        exec_counts[status] += 1
        raw = rec["raw_response"] if rec and status == "ok" else ""
        parsed = parse_prediction(raw, packets[qid]["output_contract"], extraction_policy=extraction_policy)
        parsed_rows.append({"question_id": qid, "execution_status": status, **parsed})
        field_rows.extend(compare_fields(ref, parsed))
        if ref["kind"] == "full":
            event_rows.extend(evaluate_events(ref, parsed, thresholds))

    field_agg = aggregate_fields(field_rows)
    event_agg = aggregate_events(event_rows)
    issue_agg = issue_metrics(field_rows)

    # Compact headline dict matching Paper Table 4 & Table 5
    headline: dict[str, Any] = {}
    for row in field_agg:
        if row["grid_id"] == "all":
            headline[f"{row['kind']}.{row['field']}"] = {
                "correct": row["correct"],
                "denominator": row["denominator"],
                "rate": row["value"],
            }
    for row in event_agg:
        if row["grid_id"] == "all":
            headline[f"{row['event_type']}.{row['metric']}@{row['threshold']:.1f}"] = {
                "found": row["found"],
                "total": row["total"],
                "recall": row["recall"],
            }

    metrics = {
        "protocol_id": proto_id,
        "track": settings["track"],
        "view_combo": settings["view_combo"],
        "shots": settings.get("shots", 0),
        "main_iou_threshold": settings["settings"]["main_iou_threshold"],
        "summary": {
            "extraction_version": EXTRACTION_VERSION,
            "extraction_policy": extraction_policy,
            "planned_questions": len(references),
            "submitted_questions": len(records),
            "execution_status_counts": dict(exec_counts),
            "schema_valid_count": sum(p["schema_valid"] for p in parsed_rows),
        },
        "headline": headline,
        "field_metrics": field_agg,
        "event_metrics": event_agg,
        "issue_metrics": issue_agg,
    }

    stage = start_output(output_dir, [bundle_dir, predictions_file])
    shutil.copyfile(predictions_file, stage / "submitted_predictions.jsonl")
    write_jsonl(stage / "parsed_predictions.jsonl", parsed_rows)
    write_jsonl(stage / "field_results.jsonl", field_rows)
    write_jsonl(stage / "event_matches.jsonl", event_rows)
    write_json(stage / "metrics.json", metrics)
    (stage / "report.md").write_text(render_report(metrics), encoding="utf-8")
    finish_output(
        stage,
        output_dir,
        {
            "schema_version": "pbench-vlm-score-run-v1",
            "protocol_id": proto_id,
            "submission_sha256": digest(predictions_file),
            "extraction_policy": extraction_policy,
        },
    )
    return metrics

"""Fixed-denominator field metrics and annotated-recall full-video retrieval metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .matching import detection_metrics, match_events


def compare_fields(reference: dict[str, Any], parsed: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare one parsed prediction against a reference's field-level ground truth."""
    answer = parsed.get("answer") or {}
    invalid = set(parsed.get("invalid_fields", []))
    results: list[dict[str, Any]] = []

    for field in reference["fields"]:
        name = field["field"]
        row = {
            k: reference[k]
            for k in ("question_id", "base_question_id", "grid_id", "kind", "view_combo")
        }
        row.update(
            field=name,
            expected=field["expected"],
            prediction=answer.get(name),
            comparison=field.get("comparison", "exact"),
            eligible=field["status"] == "eligible",
            reason_codes=field["reason_codes"],
            correct=None,
            status="excluded",
        )
        if row["eligible"]:
            value = answer.get(name)
            usable = not parsed["fatal"] and name not in invalid
            if reference["kind"] == "handoff" and "prerequisite_id" in invalid:
                usable = False
            if field["kind"] == "set":
                valid = (
                    usable
                    and isinstance(value, list)
                    and all(isinstance(v, str) for v in value)
                    and len(value) == len(set(value))
                    and set(value) <= set(field["allowed"])
                )
                correct = valid and (
                    set(field["expected"]) <= set(value)
                    if field.get("comparison") == "annotated_subset"
                    else set(value) == set(field["expected"])
                )
                if field.get("comparison") == "annotated_subset":
                    predicted = set(value) if valid else set()
                    expected = set(field["expected"])
                    row.update(
                        known_reason_counts={"found": len(expected & predicted), "total": len(expected)},
                        extra_reasons=sorted(predicted - expected),
                    )
            else:
                valid = usable and isinstance(value, str) and value in field["allowed"]
                correct = valid and value == field["expected"]

            row.update(
                correct=bool(correct),
                status=(
                    "correct"
                    if correct
                    else "missing"
                    if name not in answer
                    else "unknown"
                    if value is None or value == "unknown"
                    else "invalid"
                    if not valid
                    else "wrong"
                ),
            )
        results.append(row)

    joint = reference.get("joint_fields", [])
    if joint:
        members = [r for r in results if r["field"] in joint]
        eligible = len(members) == len(joint) and all(r["eligible"] for r in members)
        row = {
            k: reference[k]
            for k in ("question_id", "base_question_id", "grid_id", "kind", "view_combo")
        }
        row.update(
            field="joint",
            expected=None,
            prediction=None,
            eligible=eligible,
            reason_codes=[] if eligible else ["joint_reference_fields_not_all_eligible"],
            correct=all(r["correct"] for r in members) if eligible else None,
            status=(
                "correct"
                if eligible and all(r["correct"] for r in members)
                else "wrong"
                if eligible
                else "excluded"
            ),
        )
        results.append(row)
    return results


def _attr_eligible(ref: dict[str, Any], field: str) -> bool:
    return any(f["field"] == field and f["status"] == "eligible" for f in ref.get("fields", []))


def evaluate_events(
    reference: dict[str, Any],
    parsed: dict[str, Any],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """Evaluate full-video event retrieval across tIoU thresholds."""
    rows: list[dict[str, Any]] = []
    usable_output = not parsed["fatal"] and parsed["events_valid"]
    predictions = parsed["events"] if usable_output else []

    for etype in ("action", "danger", "stagnation"):
        all_refs = [r for r in reference["event_references"] if r["event_type"] == etype]
        refs = [r for r in all_refs if r["identity_usable"]]
        preds = [p for p in predictions if p["event_type"] == etype]
        policy = reference["event_policies"][etype]
        scope = "blocked" if not policy["reference_ready"] else "known_positive_only"

        for threshold in thresholds:
            allocation = match_events(refs, preds, threshold)
            tp, ng, np = len(allocation["matches"]), len(refs), len(preds)
            row = {
                k: reference[k]
                for k in ("question_id", "base_question_id", "grid_id", "view_combo")
            }
            row.update(
                event_type=etype,
                threshold=threshold,
                scope=scope,
                output_events_usable=usable_output,
                reference_count=len(all_refs),
                predictions_count=np,
                metric="localization",
                known_positive_recall=tp / ng if scope == "known_positive_only" and ng else None,
                known_positive_counts={"found": tp, "total": ng} if scope == "known_positive_only" else None,
                allocation=allocation,
            )
            matched_pred_ids = {m["prediction_id"] for m in allocation["matches"]}
            row["extra_predictions"] = [p for p in preds if p["event_id"] not in matched_pred_ids]
            row["extra_prediction_count"] = len(row["extra_predictions"])

            by_ref = {r["event_id"]: r for r in refs}
            by_pred = {p["event_id"]: p for p in preds}
            attr_checks = []
            for match in allocation["matches"]:
                ref = by_ref[match["reference_id"]]
                pred = by_pred[match["prediction_id"]]
                if etype != "action":
                    continue
                for field in ("action_result", "evidence_role", "compliance_issues"):
                    eligible = _attr_eligible(ref, field)
                    valid = field not in pred.get("invalid_fields", [])
                    if field == "compliance_issues":
                        correct = (
                            valid
                            and isinstance(pred.get(field), list)
                            and all(isinstance(x, str) for x in pred[field])
                            and len(pred[field]) == len(set(pred[field]))
                            and set(ref[field] or []) <= set(pred[field])
                        )
                    else:
                        correct = valid and pred.get(field) == ref.get(field)
                    attr_checks.append(
                        {
                            "reference_id": ref["event_id"],
                            "prediction_id": pred["event_id"],
                            "field": field,
                            "expected": ref.get(field),
                            "prediction": pred.get(field),
                            "eligible": eligible,
                            "correct": bool(correct) if eligible else None,
                        }
                    )
            row["attribute_checks"] = attr_checks
            rows.append(row)

            if etype == "action":
                joint_refs = {
                    r["event_id"]
                    for r in refs
                    if all(_attr_eligible(r, f) for f in ("action_result", "evidence_role"))
                }
                joint_tp = sum(
                    m["reference_id"] in joint_refs
                    and all(
                        by_pred[m["prediction_id"]].get(f) == by_ref[m["reference_id"]].get(f)
                        and f not in by_pred[m["prediction_id"]].get("invalid_fields", [])
                        for f in ("action_result", "evidence_role")
                    )
                    for m in allocation["matches"]
                )
                jg = len(joint_refs)
                rows.append(
                    {
                        **row,
                        "metric": "action_joint",
                        "known_positive_recall": joint_tp / jg if scope == "known_positive_only" and jg else None,
                        "known_positive_counts": {"found": joint_tp, "total": jg}
                        if scope == "known_positive_only"
                        else None,
                    }
                )

                reason_checks = []
                matched_map = {m["reference_id"]: by_pred[m["prediction_id"]] for m in allocation["matches"]}
                for ref in refs:
                    if not _attr_eligible(ref, "compliance_issues"):
                        continue
                    pred = matched_map.get(ref["event_id"], {})
                    values = pred.get("compliance_issues")
                    valid = (
                        "compliance_issues" not in pred.get("invalid_fields", [])
                        and isinstance(values, list)
                        and all(isinstance(v, str) for v in values)
                        and len(values) == len(set(values))
                    )
                    expected = set(ref["compliance_issues"])
                    predicted = set(values) if valid else set()
                    reason_checks.append(
                        {
                            "reference_id": ref["event_id"],
                            "prediction_id": pred.get("event_id"),
                            "expected": sorted(expected),
                            "found": sorted(expected & predicted),
                            "extra_reasons": sorted(predicted - expected),
                        }
                    )
                found = sum(len(c["found"]) for c in reason_checks)
                total = sum(len(c["expected"]) for c in reason_checks)
                rows.append(
                    {
                        **row,
                        "metric": "penalty_reason_recall",
                        "known_positive_counts": {"found": found, "total": total}
                        if scope == "known_positive_only"
                        else None,
                        "known_positive_recall": found / total if scope == "known_positive_only" and total else None,
                        "reason_checks": reason_checks,
                    }
                )
    return rows


def aggregate_fields(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate fixed-evidence field accuracies/recalls overall and per grid."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["eligible"]:
            groups[(row["kind"], row["view_combo"], row["field"])].append(row)

    output: list[dict[str, Any]] = []
    for (kind, combo, field), members in sorted(groups.items()):
        parts: dict[str, list[dict[str, Any]]] = {"all": members}
        for grid in sorted({r["grid_id"] for r in members}):
            parts[grid] = [r for r in members if r["grid_id"] == grid]
        grid_vals: list[float] = []
        for grid, items in parts.items():
            correct = sum(bool(r["correct"]) for r in items)
            total = len(items)
            val = correct / total if total else None
            if grid != "all" and val is not None:
                grid_vals.append(val)
            output.append(
                {
                    "kind": kind,
                    "view_combo": combo,
                    "field": field,
                    "grid_id": grid,
                    "correct": correct,
                    "denominator": total,
                    "value": val,
                    "metric_name": (
                        "all_annotated_reasons_found_rate"
                        if members[0].get("comparison") == "annotated_subset"
                        else "known_positive_recall"
                        if kind == "event"
                        else "accuracy"
                    ),
                    "statuses": dict(Counter(r["status"] for r in items)),
                }
            )
        if grid_vals:
            output.append(
                {
                    "kind": kind,
                    "view_combo": combo,
                    "field": field,
                    "grid_id": "macro_grid",
                    "correct": None,
                    "denominator": None,
                    "value": sum(grid_vals) / len(grid_vals),
                    "supported_grids": len(grid_vals),
                }
            )
    return output


def aggregate_events(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate full-video event retrieval recalls across thresholds and grids."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (row["event_type"], row["metric"], row["threshold"], row["view_combo"], row["scope"])
        groups[key].append(row)

    output: list[dict[str, Any]] = []
    for (etype, metric, threshold, combo, scope), members in sorted(groups.items()):
        if scope != "known_positive_only":
            continue
        for grid in ["all"] + sorted({r["grid_id"] for r in members}):
            items = members if grid == "all" else [r for r in members if r["grid_id"] == grid]
            found = sum(r["known_positive_counts"]["found"] for r in items)
            total = sum(r["known_positive_counts"]["total"] for r in items)
            output.append(
                {
                    "event_type": etype,
                    "metric": metric,
                    "threshold": threshold,
                    "view_combo": combo,
                    "scope": scope,
                    "grid_id": grid,
                    "episode_count": len(items),
                    "found": found,
                    "total": total,
                    "recall": found / total if total else None,
                    "extra_prediction_count": sum(r.get("extra_prediction_count", 0) for r in items),
                }
            )
    return output


def issue_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-issue-category recall over eligible penalty compliance_issues rows."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["field"] == "compliance_issues" and row["eligible"]:
            groups[row["view_combo"]].append(row)

    output: list[dict[str, Any]] = []
    for combo, items in sorted(groups.items()):
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for row in items:
            values = set(row["prediction"]) if row["status"] in ("correct", "wrong") else set()
            for issue in row["expected"]:
                counts[issue]["total"] += 1
                counts[issue]["found"] += int(issue in values)
        for issue, c in sorted(counts.items()):
            output.append(
                {
                    "view_combo": combo,
                    "issue": issue,
                    "found": c["found"],
                    "total": c["total"],
                    "recall": c["found"] / c["total"] if c["total"] else None,
                }
            )
    return output


__all__ = [
    "aggregate_events",
    "aggregate_fields",
    "compare_fields",
    "detection_metrics",
    "evaluate_events",
    "issue_metrics",
]

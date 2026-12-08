"""Deterministic optimal one-to-one temporal event matching using exact Fractions.

Maximizes match cardinality first, total temporal IoU second, and breaks ties
deterministically by lexicographically smallest sorted (reference_id, prediction_id) pairs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any


def _as_fraction(value: object) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a finite int or float, not a boolean")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return Fraction(str(value))


def _as_interval(start: object, end: object) -> tuple[Fraction, Fraction]:
    s, e = _as_fraction(start), _as_fraction(end)
    if not 0 <= s < e:
        raise ValueError("Interval must satisfy 0 <= start_s < end_s")
    return s, e


def _iou(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> Fraction:
    inter = max(Fraction(0), min(a[1], b[1]) - max(a[0], b[0]))
    return inter / (a[1] - a[0] + b[1] - b[0] - inter)


def temporal_iou(start1: float, end1: float, start2: float, end2: float) -> float:
    """Return temporal IoU for two valid half-open intervals ``[start, end)``."""
    return float(_iou(_as_interval(start1, end1), _as_interval(start2, end2)))


def detection_metrics(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    """Return precision, recall, and F1 (``None`` when a denominator is zero)."""
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in (tp, fp, fn)):
        raise ValueError("Counts must be nonnegative integers")
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def _match_key(event: dict[str, Any]) -> tuple[str, ...] | None:
    kind = event.get("event_type")
    if kind not in ("action", "danger", "stagnation"):
        raise ValueError("Invalid event_type")
    if kind != "action":
        return (kind,)
    for field in ("rubric_id", "rule_id"):
        val = event.get(field)
        if val is not None and (not isinstance(val, str) or not val.strip()):
            raise ValueError(f"{field} must be a nonempty string or null")
    if event.get("rubric_id") is not None:
        return (kind, "rubric", event["rubric_id"])
    if event.get("rule_id") is not None:
        return (kind, "rule", event["rule_id"])
    return None


def _normalize_events(events: list[dict[str, Any]], *, prediction: bool) -> list[tuple]:
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    seen: set[str] = set()
    normalized = []
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Each event must be a dict")
        eid = event.get("event_id")
        if not isinstance(eid, str) or not eid.strip():
            raise ValueError("event_id must be a nonempty string")
        if eid in seen:
            raise ValueError(f"Duplicate event_id: {eid}")
        seen.add(eid)
        try:
            if prediction and event.get("valid_for_matching", True) is not True:
                raise ValueError("Prediction is marked invalid for matching")
            key = _match_key(event)
            interval = _as_interval(event.get("start_s"), event.get("end_s"))
        except ValueError as exc:
            if not prediction:
                raise ValueError(f"Invalid reference event {eid}: {exc}") from exc
            key, interval = None, None
        normalized.append((eid, key, interval))
    return sorted(normalized, key=lambda item: item[0])


@dataclass
class _Edge:
    target: int
    reverse: int
    capacity: int
    cost: tuple[Fraction, int]


def _add_edge(graph: list[list[_Edge]], src: int, dst: int, cost: tuple[Fraction, int]) -> _Edge:
    fwd = _Edge(dst, len(graph[dst]), 1, cost)
    rev = _Edge(src, len(graph[src]), 0, (-cost[0], -cost[1]))
    graph[src].append(fwd)
    graph[dst].append(rev)
    return fwd


def _augment(graph: list[list[_Edge]], source: int, sink: int) -> bool:
    distances: list[tuple[Fraction, int] | None] = [None] * len(graph)
    parents: list[tuple[int, int] | None] = [None] * len(graph)
    distances[source] = (Fraction(0), 0)
    for _ in range(len(graph) - 1):
        changed = False
        for node, edges in enumerate(graph):
            if distances[node] is None:
                continue
            for idx, edge in enumerate(edges):
                if not edge.capacity:
                    continue
                cand = (distances[node][0] + edge.cost[0], distances[node][1] + edge.cost[1])
                if distances[edge.target] is None or cand < distances[edge.target]:
                    distances[edge.target] = cand
                    parents[edge.target] = (node, idx)
                    changed = True
        if not changed:
            break
    if distances[sink] is None:
        return False
    node = sink
    while node != source:
        prev, idx = parents[node]  # type: ignore[misc]
        edge = graph[prev][idx]
        edge.capacity -= 1
        graph[node][edge.reverse].capacity += 1
        node = prev
    return True


def match_events(
    references: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    """Solve deterministic optimal one-to-one matching above ``threshold`` tIoU."""
    cutoff = _as_fraction(threshold)
    if not 0 <= cutoff <= 1:
        raise ValueError("threshold must be in [0, 1]")

    refs = _normalize_events(references, prediction=False)
    preds = _normalize_events(predictions, prediction=True)

    candidates = []
    for i, (_, r_key, r_int) in enumerate(refs):
        for j, (_, p_key, p_int) in enumerate(preds):
            if r_key is not None and r_key == p_key:
                overlap = _iou(r_int, p_int)
                if overlap >= cutoff:
                    candidates.append((i, j, overlap))

    source = len(refs) + len(preds)
    sink = source + 1
    graph: list[list[_Edge]] = [[] for _ in range(sink + 1)]
    zero = (Fraction(0), 0)
    for i in range(len(refs)):
        _add_edge(graph, source, i, zero)
    for j in range(len(preds)):
        _add_edge(graph, len(refs) + j, sink, zero)

    edges = []
    for rank, (i, j, overlap) in enumerate(candidates):
        preference = 1 << (len(candidates) - rank - 1)
        edges.append(_add_edge(graph, i, len(refs) + j, (-overlap, -preference)))

    while _augment(graph, source, sink):
        pass

    matches = []
    used_refs: set[str] = set()
    used_preds: set[str] = set()
    for (i, j, overlap), edge in zip(candidates, edges):
        if edge.capacity:
            continue
        ref_id, _, ref_int = refs[i]
        pred_id, _, pred_int = preds[j]
        used_refs.add(ref_id)
        used_preds.add(pred_id)
        matches.append(
            {
                "reference_id": ref_id,
                "prediction_id": pred_id,
                "iou": float(overlap),
                "start_error_s": float(pred_int[0] - ref_int[0]),
                "end_error_s": float(pred_int[1] - ref_int[1]),
            }
        )

    return {
        "matches": matches,
        "unmatched_reference_ids": [eid for eid, _, _ in refs if eid not in used_refs],
        "unmatched_prediction_ids": [eid for eid, _, _ in preds if eid not in used_preds],
    }

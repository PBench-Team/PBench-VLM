"""Compile public/private benchmark bundles directly from the PBench-VLM dataset."""

from __future__ import annotations

import copy
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .dataset import PBenchVLMDataset, exclusion_closure
from .io import (
    content_id,
    digest,
    finish_output,
    inside,
    packet_id,
    read_json,
    safe_id,
    start_output,
    write_json,
    write_jsonl,
)
from .media import CAMERAS, check_combo, composite, probe, require_ffmpeg
from .prompts import (
    ACTION_RESULTS,
    COMPLIANCE_ISSUES,
    CRITERIA,
    EVIDENCE_ROLES,
    FEWSHOT_VERSION,
    demo_content_id,
    make_prompt,
    render_task_prompt,
)

_BANNED_PUBLIC_KEYS = {
    "episode_id",
    "best_view",
    "target_status",
    "actual_score",
    "fraction_cap",
    "source_frame",
    "source_rule_version",
    "expected_answer",
    "review_status",
}


def public_audit(bundle_root: Path, episode_ids: set[str]) -> None:
    """Ensure no ground-truth fields or source episode IDs leak into ``public/``."""
    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if _BANNED_PUBLIC_KEYS & obj.keys():
                raise ValueError(f"Private key leaked into public packet: {_BANNED_PUBLIC_KEYS & obj.keys()}")
            for val in obj.values():
                _walk(val)
        elif isinstance(obj, list):
            for val in obj:
                _walk(val)

    for path in (bundle_root / "public").rglob("*.json"):
        text = path.read_text(encoding="utf-8")
        _walk(json.loads(text))
        if "file://" in text or any(eid in text for eid in episode_ids):
            raise ValueError(f"Source identity leaked into public packet: {path}")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if digest(src) != digest(dst):
            raise ValueError(f"Media hash collision at {dst}")
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _reference_field(
    name: str,
    expected: Any,
    allowed: Any,
    reasons: list[str] | tuple[str, ...] = (),
    kind: str = "enum",
) -> dict[str, Any]:
    errs = list(reasons)
    if kind == "set":
        valid = (
            isinstance(expected, list)
            and all(isinstance(x, str) for x in expected)
            and len(expected) == len(set(expected))
            and set(expected) <= set(allowed)
        )
    else:
        valid = isinstance(expected, str) and expected in allowed
    if not valid:
        errs.append("missing_or_invalid_reference_field")
    return {
        "field": name,
        "expected": expected,
        "allowed": list(allowed),
        "kind": kind,
        "status": "needs_review" if errs else "eligible",
        "reason_codes": sorted(set(errs)),
    }


def _action_fields(
    dataset: PBenchVLMDataset,
    segment_id: str,
    rubric_ids: list[str],
    *,
    enforce_rule_version: bool = False,
) -> list[dict[str, Any]]:
    label = dataset.segment_labels[segment_id]
    ep = dataset.episodes[label["episode_id"]]
    reasons: list[str] = []
    if label.get("rubric_id") in dataset.task_rules.get("observation_only_rubrics", []):
        reasons.append("continuous_constraint_not_an_action_attempt")
    if enforce_rule_version and ep["source_rule_version"] not in dataset.task_rules["full_video_action_rule_versions"]:
        reasons.append("historical_rule_mapping_unconfirmed")
    if not ep.get("instruction"):
        reasons.append("instruction_unresolved")
    if label.get("review_status") != "confirmed":
        reasons.append("reference_not_confirmed")

    fields = [
        _reference_field(k, label.get(k), allowed, reasons)
        for k, allowed in (
            ("rubric_id", rubric_ids),
            ("action_result", ACTION_RESULTS),
            ("evidence_role", EVIDENCE_ROLES),
        )
    ]
    issue_reasons = list(reasons)
    if label.get("evidence_role") != "penalty":
        issue_reasons.append("not_a_penalty_reason_task")
    elif not label.get("compliance_issues"):
        issue_reasons.append("no_annotated_penalty_reason")
    issue_field = _reference_field(
        "compliance_issues", label.get("compliance_issues"), COMPLIANCE_ISSUES, issue_reasons, "set"
    )
    issue_field["comparison"] = "annotated_subset"
    fields.append(issue_field)
    return fields


def _materialize_media(
    inputs: dict[str, Path],
    combo: str,
    dest: Path,
    *,
    frame_count: int | None,
    cache_dir: Path | None,
    cache_key: str,
    ffmpeg: str,
    ffprobe: str,
) -> dict[str, Any]:
    if cache_dir is not None:
        cached = cache_dir / cache_key
        if cached.is_file():
            spec = probe(cached, ffprobe)
            expected_w = 640 * len(combo)
            if (spec["width"], spec["height"]) == (expected_w, 480) and not spec["audio"]:
                if frame_count is None or (spec["frame_count"] == frame_count and spec["fps"] == "30/1"):
                    _link_or_copy(cached, dest)
                    return {
                        **spec,
                        "layout": "horizontal-native-v1",
                        "camera_order": [CAMERAS[c] for c in combo],
                    }
    spec = composite(inputs, combo, dest, ffmpeg=ffmpeg, ffprobe=ffprobe, frame_count=frame_count)
    if cache_dir is not None:
        cached = cache_dir / cache_key
        if not cached.exists():
            _link_or_copy(dest, cached)
    return spec


def _task_key(kind: str, grid_id: str, subtask_id: str, entity_id: str) -> str:
    if kind == "clip":
        return f"clip:{grid_id}:{subtask_id}"
    if kind == "handoff":
        return f"handoff:{entity_id}"
    return "event"


def _filter_demo_views(value: Any, active: list[str]) -> Any:
    if isinstance(value, list):
        return [_filter_demo_views(x, active) for x in value]
    if isinstance(value, dict):
        return {
            k: ([v for v in x if v in active] if k == "evidence_views" else _filter_demo_views(x, active))
            for k, x in value.items()
        }
    return value


def compile_fixed_evidence(
    dataset_root: Path,
    output: Path,
    *,
    combo: str = "abc",
    shots: int = 0,
    protocols_dir: Path | None = None,
    media_cache: Path | None = None,
    workers: int = 4,
    limit: int | None = None,
    skip_media: bool = False,
) -> dict[str, Any]:
    """Compile the leak-isolated fixed-evidence benchmark bundle (137 episodes, 595 questions).

    Parameters
    ----------
    dataset_root:
        Path to the local ``PBench/PBench-VLM`` dataset directory.
    output:
        New output directory (must not exist).
    combo:
        Camera combination (default ``"abc"`` = wrist + left_rear + right_rear, 1920x480).
    shots:
        ``0`` for zero-shot or ``1`` for one-shot prompting.
    skip_media:
        If True, skip ffmpeg compositing and emit placeholder asset digests (for fast dry-run/tests).
    """
    check_combo(combo)
    if shots not in (0, 1):
        raise ValueError("shots must be 0 or 1")
    ffmpeg, ffprobe = ("ffmpeg", "ffprobe") if skip_media else require_ffmpeg()

    dataset = PBenchVLMDataset(dataset_root, protocols_dir=protocols_dir)
    split = read_json(dataset.protocols_dir / "splits/fixed_evidence_test.json")
    oneshot_cfg = read_json(dataset.protocols_dir / "splits/fixed_evidence_oneshot.json") if shots == 1 else None

    questions = split["questions"][:limit] if limit is not None else split["questions"]
    active = [CAMERAS[c] for c in combo]
    cache_dir = Path(media_cache).resolve() if media_cache else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    stage = start_output(output, [dataset.root, dataset.protocols_dir])
    proto_id = (
        f"pbench-vlm-fixed-{combo}-{shots}shot:"
        + content_id({"split": split["name"], "combo": combo, "shots": shots, "count": len(questions)})[:16]
    )

    def _build_single_packet(item: dict[str, Any], is_demo: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
        kind = item["kind"]
        eid = item["episode_id"]
        entity = item["entity_id"]
        ep = dataset.episodes[eid]
        task = dataset.task_definition(eid)
        rubric_ids = list(task["rubric_ids"])
        rule_ids = list(task.get("rule_ids", []))
        roi_mode = "H0" if kind == "handoff" else "none"
        prefix = "demo-" if is_demo else ""
        qid = safe_id(f"{prefix}{item['base_id']}-{combo}-{roi_mode}")

        dep = dataset.dependency(eid, entity) if kind == "handoff" else None
        assets: list[dict[str, Any]] = []

        if kind in ("clip", "event"):
            seg = dataset.segments[entity]
            count = seg["frame_count"]
            fps = seg["fps"]
            dur = count / fps
            rel = f"media/{qid}/0.mp4"
            dest = stage / "public" / rel
            if skip_media:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"placeholder")
                spec = {
                    "width": 640 * len(combo),
                    "height": 480,
                    "frame_count": count,
                    "fps": "30/1",
                    "audio": False,
                    "layout": "horizontal-native-v1",
                    "camera_order": active,
                }
            else:
                inputs = {CAMERAS[c]: dataset.segment_video(entity, CAMERAS[c]) for c in combo}
                spec = _materialize_media(
                    inputs, combo, dest, frame_count=count, cache_dir=cache_dir,
                    cache_key=f"seg_{entity}_{combo}.mp4", ffmpeg=ffmpeg, ffprobe=ffprobe,
                )
            assets.append({"path": rel, "kind": "video", "duration_seconds": dur, "sha256": digest(dest), **spec})
            duration_s = dur
        else:
            assert dep is not None
            ends = ["first", "last"] if dep["evidence_policy"] == "first_and_final" else ["last"]
            for idx, end in enumerate(ends):
                rel = f"media/{qid}/{idx}.png"
                dest = stage / "public" / rel
                frame_idx = ep["endpoint_frames"]["left_rear"][end]["frame"]
                if skip_media:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(b"placeholder")
                    spec = {
                        "width": 640 * len(combo),
                        "height": 480,
                        "frame_count": 1,
                        "fps": None,
                        "audio": False,
                        "layout": "horizontal-native-v1",
                        "camera_order": active,
                    }
                else:
                    inputs = {CAMERAS[c]: dataset.endpoint_frame(eid, CAMERAS[c], end) for c in combo}
                    spec = _materialize_media(
                        inputs, combo, dest, frame_count=None, cache_dir=cache_dir,
                        cache_key=f"frame_{eid}_{end}_{combo}.png", ffmpeg=ffmpeg, ffprobe=ffprobe,
                    )
                assets.append(
                    {
                        "path": rel,
                        "kind": "image",
                        "endpoint": end,
                        "seconds": frame_idx / 30.0,
                        "sha256": digest(dest),
                        **spec,
                    }
                )
            duration_s = ep["media"]["left_rear"]["frame_count"] / ep["media"]["left_rear"]["fps"]

        contract = {
            "kind": kind,
            "active_views": active,
            "rubric_ids": rubric_ids,
            "rule_ids": rule_ids,
            "dependency_id": entity if kind == "handoff" else None,
            "duration_s": duration_s,
            "limits": dataset.protocol["limits"],
            "issue_policy": dataset.protocol["scoring_policy"]["issues"],
        }
        prompt = make_prompt(task, ep["instruction"], kind, combo, dependency=dep)
        packet: dict[str, Any] = {
            "schema_version": "pbench-vlm-question-v1",
            "protocol_id": proto_id,
            "question_id": qid,
            "kind": kind,
            "view_combo": combo,
            "roi_mode": roi_mode,
            "evaluation_target": "vlm",
            "fewshot_enabled": False,
            "prompt": prompt,
            "assets": assets,
            "output_contract": contract,
        }
        meta = {"episode_id": eid, "entity_id": entity, "grid_id": ep["grid_id"], "subtask_id": ep["subtask_id"]}
        return packet, meta

    # Pre-build one-shot demonstrations if requested
    demo_by_key: dict[str, dict[str, Any]] = {}
    if shots == 1 and oneshot_cfg is not None:
        needed_keys = {_task_key(q["kind"], q["grid_id"], q["subtask_id"], q["entity_id"]) for q in questions}
        for tkey in sorted(needed_keys):
            ex = oneshot_cfg["exemplars"][tkey]
            d_packet, _ = _build_single_packet(ex, is_demo=True)
            group = content_id(sorted(exclusion_closure(dataset.episodes, dataset.episode_labels, {ex["episode_id"]})))
            rendered_demo_prompt = render_task_prompt(d_packet, dataset.output_contracts)
            demo_answer = _filter_demo_views(copy.deepcopy(ex["answer"]), active)
            if not demo_answer.get("evidence_views", True) and "evidence_views" in demo_answer:
                demo_answer["evidence_views"] = active[:1]
            demo_obj: dict[str, Any] = {
                "demo_id": d_packet["question_id"],
                "source_group": group,
                "kind": d_packet["kind"],
                "view_combo": combo,
                "roi_mode": d_packet["roi_mode"],
                "prompt": rendered_demo_prompt,
                "output_contract": d_packet["output_contract"],
                "answer": demo_answer,
                "assets": d_packet["assets"],
            }
            demo_obj["content_sha256"] = demo_content_id(demo_obj)
            demo_by_key[tkey] = demo_obj

    def _compile_question(item: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        packet, meta = _build_single_packet(item, is_demo=False)
        eid, entity, kind = meta["episode_id"], meta["entity_id"], packet["kind"]
        tkey = _task_key(kind, meta["grid_id"], meta["subtask_id"], entity)
        if shots == 1:
            target_group = content_id(sorted(exclusion_closure(dataset.episodes, dataset.episode_labels, {eid})))
            demo = copy.deepcopy(demo_by_key[tkey])
            if demo["source_group"] == target_group:
                raise ValueError(f"Leakage detected: exemplar shares lineage with test question {eid}")
            packet["fewshot_enabled"] = True
            packet["fewshot"] = {
                "version": FEWSHOT_VERSION,
                "shot_count": 1,
                "target_group": target_group,
                "demonstrations": [demo],
            }
        else:
            packet["fewshot_enabled"] = False
        packet["input_sha256"] = packet_id(packet)

        rubric_ids = packet["output_contract"]["rubric_ids"]
        if kind == "clip":
            fields = _action_fields(dataset, entity, rubric_ids, enforce_rule_version=False)
        elif kind == "handoff":
            dep = dataset.dependency(eid, entity)
            fields = [_reference_field("status", dep.get("target_status"), ("satisfied", "unsatisfied"))]
        else:
            lab = dataset.segment_labels[entity]
            fields = [_reference_field(lab["type"], "present", ("present", "absent", "unknown"))]

        answer = {
            "question_id": packet["question_id"],
            "base_question_id": item["base_id"],
            "episode_id": eid,
            "grid_id": meta["grid_id"],
            "subtask_id": meta["subtask_id"],
            "kind": kind,
            "view_combo": combo,
            "input_sha256": packet["input_sha256"],
            "fields": fields,
            "joint_fields": dataset.protocol["clip_joint_fields"] if kind == "clip" else [],
            "event_references": [],
            "event_policies": {},
        }
        return packet, answer

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        compiled = list(pool.map(_compile_question, questions))

    answers = []
    for packet, answer in compiled:
        write_json(stage / "public/questions" / f"{packet['question_id']}.json", packet)
        answers.append(answer)

    write_json(
        stage / "public/protocol.json",
        {
            "protocol_id": proto_id,
            "track": "vlm",
            "split": split["name"],
            "view_combo": combo,
            "shots": shots,
            "settings": dataset.protocol,
            "output_contracts": dataset.output_contracts,
        },
    )
    write_jsonl(stage / "private/answers.jsonl", answers)

    public_audit(stage, set(dataset.episodes))

    summary = {
        "protocol_id": proto_id,
        "track": "vlm",
        "view_combo": combo,
        "shots": shots,
        "episodes": len({a["episode_id"] for a in answers}),
        "questions": len(answers),
        "by_kind": dict(Counter(a["kind"] for a in answers)),
    }
    write_json(stage / "summary.json", summary)
    finish_output(stage, output, {"schema_version": "pbench-vlm-bundle-v1", **summary})
    return summary


def compile_full_video(
    dataset_root: Path,
    output: Path,
    *,
    combo: str = "abc",
    protocols_dir: Path | None = None,
    media_cache: Path | None = None,
    workers: int = 4,
    limit: int | None = None,
    all_rule_versions: bool = False,
    skip_media: bool = False,
) -> dict[str, Any]:
    """Compile the 215-episode full-video retrieval benchmark bundle for video agents."""
    check_combo(combo)
    ffmpeg, ffprobe = ("ffmpeg", "ffprobe") if skip_media else require_ffmpeg()

    dataset = PBenchVLMDataset(dataset_root, protocols_dir=protocols_dir)
    split = read_json(dataset.protocols_dir / "splits/full_video_215.json")
    episode_ids = split["episode_ids"][:limit] if limit is not None else split["episode_ids"]
    active = [CAMERAS[c] for c in combo]
    cache_dir = Path(media_cache).resolve() if media_cache else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    stage = start_output(output, [dataset.root, dataset.protocols_dir])
    proto_id = (
        f"pbench-vlm-full-{combo}:"
        + content_id({"split": split["name"], "combo": combo, "count": len(episode_ids), "all_ver": all_rule_versions})[:16]
    )

    # Index segments by episode_id once
    segs_by_ep: dict[str, list[str]] = {}
    for sid, lab in sorted(dataset.segment_labels.items()):
        segs_by_ep.setdefault(lab["episode_id"], []).append(sid)

    def _compile_episode(pair: tuple[int, str]) -> tuple[dict[str, Any], dict[str, Any]]:
        idx, eid = pair
        ep = dataset.episodes[eid]
        task = dataset.task_definition(eid)
        rubric_ids = list(task["rubric_ids"])
        rule_ids = list(task.get("rule_ids", []))
        base_id = f"ep{idx:03d}"
        qid = safe_id(f"{base_id}-{combo}-full")
        count = ep["media"]["left_rear"]["frame_count"]
        fps = ep["media"]["left_rear"]["fps"]
        dur = count / fps

        rel = f"media/{qid}.mp4"
        dest = stage / "public" / rel
        if skip_media:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"placeholder")
            spec = {
                "width": 640 * len(combo),
                "height": 480,
                "frame_count": count,
                "fps": "30/1",
                "audio": False,
                "layout": "horizontal-native-v1",
                "camera_order": active,
            }
        else:
            inputs = {CAMERAS[c]: dataset.episode_video(eid, CAMERAS[c]) for c in combo}
            spec = _materialize_media(
                inputs, combo, dest, frame_count=count, cache_dir=cache_dir,
                cache_key=f"ep_{eid}_{combo}.mp4", ffmpeg=ffmpeg, ffprobe=ffprobe,
            )

        asset = {"path": rel, "kind": "video", "duration_seconds": dur, "sha256": digest(dest), **spec}
        contract = {
            "kind": "full",
            "active_views": active,
            "rubric_ids": rubric_ids,
            "rule_ids": rule_ids,
            "dependency_id": None,
            "duration_s": dur,
            "limits": dataset.protocol["limits"],
            "issue_policy": dataset.protocol["scoring_policy"]["issues"],
        }
        prompt = make_prompt(task, ep["instruction"], "full", combo)
        packet: dict[str, Any] = {
            "schema_version": "pbench-vlm-question-v1",
            "protocol_id": proto_id,
            "question_id": qid,
            "kind": "full",
            "view_combo": combo,
            "roi_mode": "none",
            "evaluation_target": "video_agent",
            "fewshot_enabled": False,
            "prompt": prompt,
            "assets": [asset],
            "output_contract": contract,
            "agent_task": {
                "instruction": ep["instruction"],
                "criteria": {r: CRITERIA.get(r, r) for r in rubric_ids},
            },
            "agent_demonstrations": [],
        }
        packet["input_sha256"] = packet_id(packet)

        # Build event references and policies
        references = []
        unmapped_action = False
        obs_only = set(dataset.task_rules.get("observation_only_rubrics", []))
        for sid in segs_by_ep.get(eid, []):
            lab = dataset.segment_labels[sid]
            seg = dataset.segments[sid]
            start_f, end_f = seg["core_frame_range"]
            etype = "action" if lab["type"] == "score" else lab["type"]
            rubric = lab.get("rubric_id") if lab.get("rubric_id") in rubric_ids else None
            rule = lab.get("future_score_rule_id") if lab.get("future_score_rule_id") in rule_ids else None
            if etype == "action" and not rubric and not rule:
                unmapped_action = True
            fields = (
                _action_fields(dataset, sid, rubric_ids, enforce_rule_version=not all_rule_versions)
                if etype == "action"
                else []
            )
            references.append(
                {
                    "event_id": sid,
                    "event_type": etype,
                    "rubric_id": rubric,
                    "rule_id": rule,
                    "start_s": start_f / seg["fps"],
                    "end_s": end_f / seg["fps"],
                    "action_result": lab.get("action_result"),
                    "evidence_role": lab.get("evidence_role"),
                    "compliance_issues": lab.get("compliance_issues"),
                    "fields": fields,
                    "identity_usable": (etype != "action" or bool(rubric or rule)) and rubric not in obs_only,
                    "source_frame_range": [start_f, end_f],
                }
            )

        policies = {}
        allowed_vers = set(dataset.task_rules["full_video_action_rule_versions"])
        for etype in ("action", "danger", "stagnation"):
            reasons: list[str] = []
            if etype == "action":
                if unmapped_action:
                    reasons.append("reference_goal_mapping_unconfirmed")
                if not all_rule_versions and ep["source_rule_version"] not in allowed_vers:
                    reasons.append("historical_rule_mapping_unconfirmed")
            policies[etype] = {
                "evaluation_mode": "annotated_recall",
                "interval_semantics": "attempt_span" if etype == "action" else "state_span",
                "reference_ready": not reasons,
                "reason_codes": reasons,
            }

        answer = {
            "question_id": qid,
            "base_question_id": base_id,
            "episode_id": eid,
            "grid_id": ep["grid_id"],
            "subtask_id": ep["subtask_id"],
            "kind": "full",
            "view_combo": combo,
            "input_sha256": packet["input_sha256"],
            "fields": [],
            "joint_fields": [],
            "event_references": references,
            "event_policies": policies,
        }
        return packet, answer

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        compiled = list(pool.map(_compile_episode, enumerate(episode_ids, 1)))

    answers = []
    for packet, answer in compiled:
        write_json(stage / "public/questions" / f"{packet['question_id']}.json", packet)
        answers.append(answer)

    write_json(
        stage / "public/protocol.json",
        {
            "protocol_id": proto_id,
            "track": "agent",
            "split": split["name"],
            "view_combo": combo,
            "shots": 0,
            "settings": dataset.protocol,
            "output_contracts": dataset.output_contracts,
        },
    )
    write_jsonl(stage / "private/answers.jsonl", answers)
    public_audit(stage, set(dataset.episodes))

    # Count eligible denominators for transparent verification
    action_refs = sum(
        sum(1 for r in a["event_references"] if r["event_type"] == "action" and r["identity_usable"])
        for a in answers
        if a["event_policies"]["action"]["reference_ready"]
    )
    danger_refs = sum(
        sum(1 for r in a["event_references"] if r["event_type"] == "danger")
        for a in answers
        if a["event_policies"]["danger"]["reference_ready"]
    )
    stagnation_refs = sum(
        sum(1 for r in a["event_references"] if r["event_type"] == "stagnation")
        for a in answers
        if a["event_policies"]["stagnation"]["reference_ready"]
    )
    reason_refs = sum(
        sum(
            len(r["compliance_issues"])
            for r in a["event_references"]
            if r["event_type"] == "action"
            and r["identity_usable"]
            and any(f["field"] == "compliance_issues" and f["status"] == "eligible" for f in r["fields"])
        )
        for a in answers
        if a["event_policies"]["action"]["reference_ready"]
    )

    summary = {
        "protocol_id": proto_id,
        "track": "agent",
        "view_combo": combo,
        "episodes": len(answers),
        "eligible_denominators": {
            "action": action_refs,
            "danger": danger_refs,
            "stagnation": stagnation_refs,
            "individual_violation_reasons": reason_refs,
        },
    }
    write_json(stage / "summary.json", summary)
    finish_output(stage, output, {"schema_version": "pbench-vlm-bundle-v1", **summary})
    return summary

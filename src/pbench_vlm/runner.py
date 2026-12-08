"""Public-only, single-pass, resumable evaluation runner for VLMs and Video Agents."""

from __future__ import annotations

import copy
import fcntl
import json
import math
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .adapters import command_agent, http_vlm
from .io import (
    INTERFACE_VERSION,
    clean_endpoint,
    content_id,
    digest,
    inside,
    load_record,
    packet_id,
    redact,
    resolve_env_config,
    safe_id,
    save_atomic,
)
from .parsing import EXTRACTION_POLICIES, EXTRACTION_VERSION, parse_prediction
from .prompts import all_packet_assets, render_task_prompt, validate_demonstrations


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate an evaluation deployment config (HTTP VLM or command Video Agent)."""
    workers = config.get("workers", 1)
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("workers must be an integer between 1 and 32")
    if config.get("extraction_policy", "compatible") not in EXTRACTION_POLICIES:
        raise ValueError("Unsupported extraction_policy")
    if config.get("track") not in ("vlm", "agent"):
        raise ValueError("track must be 'vlm' or 'agent'")
    if config.get("adapter") not in ("http", "command"):
        raise ValueError("adapter must be 'http' or 'command'")
    if redact(config) != config:
        raise ValueError("Pass credentials via api_key_env / pass_env rather than inline secrets")
    if not config.get("system_id") or not isinstance(config.get("model"), str):
        raise ValueError("system_id and model are required")
    timeout = config.get("timeout_s", 300)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_s must be a positive finite number")

    if config["adapter"] == "http":
        clean_endpoint(config["base_url"])
        if config["track"] != "vlm":
            raise ValueError("HTTP VLM adapter requires track='vlm'")
    else:
        argv = config.get("command")
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and x for x in argv):
            raise ValueError("command adapter requires a nonempty command argv list")
    return config


def load_public_inventory(
    public_dir: Path,
    track: str,
    question_ids: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load and verify public question packets and asset digests without reading private labels."""
    public_dir = Path(public_dir).resolve()
    settings = load_record(public_dir / "protocol.json")
    requested = set(question_ids or [])
    packets: list[dict[str, Any]] = []

    for path in sorted((public_dir / "questions").glob("*.json")):
        packet = load_record(path)
        qid = safe_id(packet["question_id"])
        expected_track = "agent" if packet["kind"] == "full" else "vlm"
        if expected_track != track:
            continue
        if requested and qid not in requested:
            continue
        if path.stem != qid or packet["protocol_id"] != settings["protocol_id"] or packet["input_sha256"] != packet_id(packet):
            raise ValueError(f"Public question identity mismatch: {qid}")
        for asset in all_packet_assets(packet):
            media = inside(public_dir, asset["path"])
            if digest(media) != asset["sha256"]:
                raise ValueError(f"Media SHA-256 mismatch for {asset['path']}")
        packets.append(packet)

    if not packets or (requested and {p["question_id"] for p in packets} != requested):
        raise ValueError("Empty, unknown, or wrong-track question selection")
    return settings, packets


def _stage_question(
    public_dir: Path,
    packet: dict[str, Any],
    settings: dict[str, Any],
    dest: Path,
) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=False)
    save_atomic(dest / "question.json", packet)
    save_atomic(dest / "output-contracts.json", settings["output_contracts"])
    prompt_path = dest / "task-prompt.txt"
    prompt_path.write_text(render_task_prompt(packet, settings["output_contracts"]), encoding="utf-8")

    delivered = []
    for asset in all_packet_assets(packet):
        src = inside(public_dir, asset["path"])
        target = inside(dest, asset["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        if digest(target) != asset["sha256"]:
            raise ValueError(f"Staged asset hash mismatch: {asset['path']}")
        delivered.append({**asset, "size_bytes": target.stat().st_size})

    return {
        "assets": delivered,
        "task_prompt_sha256": digest(prompt_path),
        "demonstrations": [{"demo_id": d["demo_id"], "content_sha256": d["content_sha256"]} for d in validate_demonstrations(packet)],
    }


def run_evaluation(
    config: dict[str, Any],
    public_dir: Path,
    output_dir: Path,
    *,
    resume: bool = False,
    dry_run: bool = False,
    question_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Execute a VLM or Video Agent across all questions in ``public_dir``."""
    resolved_cfg = resolve_env_config(copy.deepcopy(config))
    resolved_cfg.setdefault("extraction_policy", "compatible")
    validate_config(resolved_cfg)

    public_dir = Path(public_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.is_relative_to(public_dir) or public_dir.is_relative_to(output_dir):
        raise ValueError("output_dir must be separate from public_dir")

    selected_ids = question_ids or resolved_cfg.get("question_ids")
    settings, packets = load_public_inventory(public_dir, resolved_cfg["track"], selected_ids)

    frozen = {
        "interface_version": INTERFACE_VERSION,
        "config": redact(resolved_cfg),
        "protocol_id": settings["protocol_id"],
        "questions": [{"question_id": p["question_id"], "input_sha256": p["input_sha256"]} for p in packets],
    }
    frozen["run_identity"] = content_id(frozen)

    if dry_run:
        return {"dry_run": True, "planned": len(packets), "run_identity": frozen["run_identity"]}

    if output_dir.exists():
        if not resume or load_record(output_dir / "run.json") != frozen:
            raise ValueError("Output exists and resume=False or run configuration changed")
    else:
        if resume:
            raise ValueError(f"Cannot resume nonexistent run directory: {output_dir}")
        output_dir.mkdir(parents=True)
        save_atomic(output_dir / "run.json", frozen)

    with (output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output_dir / "summary.json").exists():
            return load_record(output_dir / "summary.json")

        def _execute_one(packet: dict[str, Any]) -> None:
            qid = packet["question_id"]
            attempt = output_dir / "attempts" / qid / "attempt-001"
            status_path = attempt / "status.json"
            if status_path.exists():
                status = load_record(status_path)
                if status.get("state") == "started":
                    save_atomic(
                        status_path,
                        {
                            "state": "uncertain",
                            "execution_status": "failed",
                            "raw_response": "",
                            "error_type": "interrupted_execution_not_retried",
                        },
                    )
                return
            if attempt.exists():
                shutil.rmtree(attempt)
            attempt.mkdir(parents=True)
            delivery = _stage_question(public_dir, packet, settings, attempt / "input")
            save_atomic(attempt / "delivery.json", delivery)
            (attempt / "work").mkdir()
            req = {
                "interface_version": INTERFACE_VERSION,
                "task_id": qid,
                "input_root": str(attempt / "input"),
                "task_prompt_sha256": delivery["task_prompt_sha256"],
                "output_root": str(attempt / "work"),
                "protocol_id": packet["protocol_id"],
                "input_sha256": packet["input_sha256"],
                "timeout_s": resolved_cfg.get("timeout_s", 300),
                "worker_config": resolved_cfg.get("worker_config", {}),
            }
            save_atomic(attempt / "request.json", req)
            t0 = time.monotonic()
            save_atomic(status_path, {"state": "started", "started_unix": time.time()})
            try:
                adapter = http_vlm if resolved_cfg["adapter"] == "http" else command_agent
                result = adapter.execute(req, resolved_cfg, attempt)
                result["state"] = "completed" if result["execution_status"] == "ok" else "failed"
            except Exception as exc:
                result = {
                    "state": "uncertain" if isinstance(exc, TimeoutError) else "failed",
                    "execution_status": "failed",
                    "raw_response": "",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:500],
                }
            result["elapsed_s"] = round(time.monotonic() - t0, 3)
            save_atomic(status_path, result)
            print(json.dumps({"question_id": qid, "state": result["state"], "elapsed_s": result["elapsed_s"]}), flush=True)

        workers = resolved_cfg.get("workers", 1)
        if workers == 1:
            for pkt in packets:
                _execute_one(pkt)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_execute_one, packets))

        records, diagnostics = [], []
        for pkt in packets:
            qid = pkt["question_id"]
            res = load_record(output_dir / "attempts" / qid / "attempt-001/status.json")
            records.append(
                {
                    "question_id": qid,
                    "protocol_id": pkt["protocol_id"],
                    "input_sha256": pkt["input_sha256"],
                    "origin": "model_response",
                    "execution_status": res["execution_status"],
                    "raw_response": res["raw_response"],
                }
            )
            diagnostics.append(
                {
                    "question_id": qid,
                    "execution_status": res["execution_status"],
                    "parsed": parse_prediction(
                        res["raw_response"],
                        pkt["output_contract"],
                        extraction_policy=resolved_cfg["extraction_policy"],
                    ),
                }
            )

        for name, items in (("predictions", records), ("diagnostics", diagnostics)):
            out_path = output_dir / f"{name}.jsonl"
            text = "".join(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n" for item in items)
            out_path.write_text(text, encoding="utf-8")

        summary = {
            "planned": len(packets),
            "status_counts": dict(Counter(r["execution_status"] for r in records)),
            "schema_valid_count": sum(d["parsed"]["schema_valid"] for d in diagnostics),
            "extraction_version": EXTRACTION_VERSION,
            "extraction_policy": resolved_cfg["extraction_policy"],
            "run_identity": frozen["run_identity"],
        }
        save_atomic(output_dir / "summary.json", summary)
        return summary

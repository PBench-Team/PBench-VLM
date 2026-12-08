"""Unified CLI for PBench-VLM dataset inspection, bundle preparation, execution, and scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .compiler import compile_fixed_evidence, compile_full_video
from .dataset import PBenchVLMDataset
from .evaluator import score_predictions
from .io import read_json
from .media import VIEW_COMBINATIONS
from .parsing import EXTRACTION_POLICIES
from .runner import run_evaluation


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pbench-vlm",
        description="PBench-VLM: Rule-grounded process evaluation benchmark for robot manipulation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect-dataset", help="Validate and summarize a local PBench-VLM dataset.")
    p_inspect.add_argument("--dataset", type=Path, required=True)
    p_inspect.add_argument("--protocols-dir", type=Path, default=None)

    p_prep = sub.add_parser("prepare", help="Compile a public/private evaluation bundle from PBench-VLM.")
    p_prep.add_argument("--mode", choices=("fixed-evidence", "full-video"), required=True)
    p_prep.add_argument("--dataset", type=Path, required=True)
    p_prep.add_argument("--output", type=Path, required=True)
    p_prep.add_argument("--views", choices=VIEW_COMBINATIONS, default="abc")
    p_prep.add_argument("--shots", type=int, choices=(0, 1), default=0, help="Fixed-evidence prompting shots.")
    p_prep.add_argument("--media-cache", type=Path, default=None, help="Optional shared cache for composite media.")
    p_prep.add_argument("--workers", type=int, default=4)
    p_prep.add_argument("--limit", type=int, default=None, help="Optional question/episode limit for smoke tests.")
    p_prep.add_argument("--all-rule-versions", action="store_true", help="Full-video only: include all rule versions.")
    p_prep.add_argument("--protocols-dir", type=Path, default=None)

    p_run = sub.add_parser("run", help="Run a VLM or Video Agent on a compiled public bundle.")
    p_run.add_argument("--config", type=Path, required=True)
    p_run.add_argument("--public", type=Path, required=True, help="Path to <bundle>/public directory.")
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--question-ids", nargs="+", default=None)

    p_score = sub.add_parser("score", help="Score a predictions.jsonl file offline against a compiled bundle.")
    p_score.add_argument("--bundle", type=Path, required=True)
    p_score.add_argument("--predictions", type=Path, required=True)
    p_score.add_argument("--output", type=Path, required=True)
    p_score.add_argument("--extraction-policy", choices=EXTRACTION_POLICIES, default="compatible")

    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "inspect-dataset":
        ds = PBenchVLMDataset(args.dataset, protocols_dir=args.protocols_dir)
        print(json.dumps(ds.summary(), indent=2))
    elif args.command == "prepare":
        if args.mode == "fixed-evidence":
            res = compile_fixed_evidence(
                args.dataset,
                args.output,
                combo=args.views,
                shots=args.shots,
                protocols_dir=args.protocols_dir,
                media_cache=args.media_cache,
                workers=args.workers,
                limit=args.limit,
            )
        else:
            res = compile_full_video(
                args.dataset,
                args.output,
                combo=args.views,
                protocols_dir=args.protocols_dir,
                media_cache=args.media_cache,
                workers=args.workers,
                limit=args.limit,
                all_rule_versions=args.all_rule_versions,
            )
        print(json.dumps(res, indent=2))
    elif args.command == "run":
        cfg = read_json(args.config)
        res = run_evaluation(
            cfg,
            args.public,
            args.output,
            resume=args.resume,
            dry_run=args.dry_run,
            question_ids=args.question_ids,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "score":
        res = score_predictions(
            args.bundle,
            args.predictions,
            args.output,
            extraction_policy=args.extraction_policy,
        )
        print(json.dumps(res["headline"], indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download the official PBench/PBench-VLM dataset from HuggingFace Hub."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="PBench/PBench-VLM", help="HuggingFace dataset repository ID.")
    parser.add_argument("--output", type=Path, default=Path("datasets/PBench-VLM"), help="Local target directory.")
    parser.add_argument("--revision", default="main", help="Dataset branch/tag/commit.")
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface-hub is required to download the dataset. Install with:\n"
            "  pip install 'pbench-vlm[hf]'"
        ) from exc

    args.output.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        local_dir=str(args.output),
    )
    print(f"Downloaded {args.repo_id} to {path}")


if __name__ == "__main__":
    main()

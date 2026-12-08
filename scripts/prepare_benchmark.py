#!/usr/bin/env python3
"""Compile fixed-evidence (0-shot/1-shot) or full-video benchmark bundles."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pbench_vlm.cli import main

if __name__ == "__main__":
    main(["prepare", *sys.argv[1:]])

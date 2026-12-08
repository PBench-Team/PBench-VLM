#!/usr/bin/env python3
"""Run a Video Agent (e.g., WorldMM) against a compiled full-video public bundle."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pbench_vlm.cli import main

if __name__ == "__main__":
    main(["run", *sys.argv[1:]])

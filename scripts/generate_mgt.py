#!/usr/bin/env python
"""Generate MGT dataset files from cleaned human source records."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from procdetect.generation.mgt_generation import run_cli


if __name__ == "__main__":
    raise SystemExit(run_cli())

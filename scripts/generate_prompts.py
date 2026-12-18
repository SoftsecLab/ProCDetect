#!/usr/bin/env python
"""Generate reconstructed prompt files from a YAML experiment config."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from procdetect.generation.prompt_reconstruction import run_cli


if __name__ == "__main__":
    raise SystemExit(run_cli())

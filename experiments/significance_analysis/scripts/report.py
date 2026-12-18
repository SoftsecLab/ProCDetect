#!/usr/bin/env python
"""Public significance_analysis report entry point."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from procdetect.utils.experiment_cli import main
if __name__ == "__main__":
    raise SystemExit(main("significance_analysis", report=True))

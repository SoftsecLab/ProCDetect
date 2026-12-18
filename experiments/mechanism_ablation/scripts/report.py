#!/usr/bin/env python
"""Public mechanism_ablation report entry point."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from procdetect.utils.experiment_cli import main
if __name__ == "__main__":
    raise SystemExit(main("mechanism_ablation", report=True))

from __future__ import annotations

import sys
from pathlib import Path

# tests_alignment_ablation/ -> alignment_ablation/ -> experiments/ -> release root
MODULE_ROOT = Path(__file__).resolve().parents[1]
RELEASE_ROOT = Path(__file__).resolve().parents[3]

for entry in (
    MODULE_ROOT / "src",
    RELEASE_ROOT / "experiments" / "prompt_ablation" / "src",
    RELEASE_ROOT / "src",
):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

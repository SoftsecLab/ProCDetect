from __future__ import annotations

import sys
from pathlib import Path

# ROOT is the release root (ProCDetect/), one level above experiments/.
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "experiments"

# Note: shared_utils/ is intentionally NOT added to sys.path here. Its
# `statistics.py` module would shadow the stdlib `statistics` package for
# modules that do `import statistics`. Import it explicitly as
# `shared_utils.stats` instead.
for entry in (
    EXPERIMENTS / "efficiency_benchmark" / "src",
    ROOT / "src",
):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

#!/usr/bin/env python
"""Evaluate saved detection scores into AUROC / PR-AUC / F1 metrics.

Reads ``<dataset>_<llm>_result.json`` files written by the detection runners
(``scripts/run_revise.py`` and ``scripts/run_baseline.py``) and recomputes the
classification metrics from the stored ``predictions.HWT`` / ``predictions.MGT``
values. Results are written next to the inputs under ``outputs/reports``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from procdetect.evaluation.metrics import get_metrics
from procdetect.evaluation.results import read_result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        required=True,
        type=Path,
        help="Directory containing <dataset>_<llm>_result.json files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for metrics.json (default: <results>/../reports)",
    )
    parser.add_argument(
        "--positive-class",
        default=None,
        choices=["HWT", "MGT"],
        help="Override the positive class stored in each result file",
    )
    parser.add_argument("--condition", help="Condition key for a multi-condition experiment result")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_files = sorted(args.results.glob("*_result.json"))
    if not result_files:
        raise SystemExit(f"no *_result.json files found in {args.results}")

    output_dir = args.output or (args.results.parent / "reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in result_files:
        payload = read_result(path, condition=args.condition)
        predictions = payload.get("predictions") or {}
        hwt = predictions.get("HWT")
        mgt = predictions.get("MGT")
        if not hwt or not mgt:
            raise SystemExit(f"{path}: missing predictions.HWT/predictions.MGT")
        positive_class = args.positive_class or payload.get("positive_class", "HWT")
        _, _, auroc, _, _, pr_auc, threshold, f1 = get_metrics(hwt, mgt, positive_class=positive_class)
        metrics = {"auroc": auroc, "pr_auc": pr_auc, "threshold": threshold, "f1": f1}
        rows.append(
            {
                "file": path.name,
                "method": payload.get("name", path.stem),
                "dataset": payload.get("dataset", path.stem),
                "positive_class": positive_class,
                **metrics,
            }
        )

    out_path = output_dir / "metrics.json"
    from procdetect.data import dump_json
    dump_json(out_path, rows)

    header = ["file", "method", "dataset", "positive_class"]
    metric_keys = sorted({key for row in rows for key in row if key not in header})
    print("\t".join(header + metric_keys))
    for row in rows:
        print("\t".join(str(row.get(key, "")) for key in header + metric_keys))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

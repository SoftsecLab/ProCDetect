from __future__ import annotations

import json

import numpy as np
import pytest

from significance_analysis.config import MethodSpec
from significance_analysis.data import evaluation_scores, load_score_cell


def _write_result(path, rows):
    path.write_text(json.dumps({
        "raw_results": rows,
        "predictions": {
            "HWT": [row["HWT_crit"] for row in rows],
            "MGT": [row["MGT_crit"] for row in rows],
        },
    }), encoding="utf-8")


def test_loader_aligns_by_id_and_applies_positive_class_at_evaluation(tmp_path):
    path = tmp_path / "result.json"
    rows = [
        {"id": 2, "HWT": "h2", "MGT": "m2", "HWT_crit": 1.0, "MGT_crit": 3.0},
        {"id": 1, "HWT": "h1", "MGT": "m1", "HWT_crit": 2.0, "MGT_crit": 4.0},
    ]
    _write_result(path, rows)
    cell = load_score_cell(path, MethodSpec("method", tmp_path, "MGT"), None)
    assert cell.ids == ("1", "2")
    assert np.array_equal(cell.hwt, [2.0, 1.0])
    assert np.array_equal(cell.mgt, [4.0, 3.0])
    positive, negative = evaluation_scores(cell, "MGT")
    assert np.array_equal(positive, [4.0, 3.0])
    assert np.array_equal(negative, [2.0, 1.0])


def test_loader_rejects_duplicate_ids_and_prediction_drift(tmp_path):
    duplicate = tmp_path / "duplicate.json"
    rows = [
        {"id": 1, "HWT": "h", "MGT": "m", "HWT_crit": 1, "MGT_crit": 0},
        {"id": 1, "HWT": "h", "MGT": "m", "HWT_crit": 1, "MGT_crit": 0},
    ]
    _write_result(duplicate, rows)
    with pytest.raises(ValueError, match="duplicate id"):
        load_score_cell(duplicate, MethodSpec("method", tmp_path, "HWT"), None)

    drift = tmp_path / "drift.json"
    _write_result(drift, rows[:1])
    payload = json.loads(drift.read_text())
    payload["predictions"]["HWT"][0] = 99
    drift.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="prediction mismatch"):
        load_score_cell(drift, MethodSpec("method", tmp_path, "HWT"), None)

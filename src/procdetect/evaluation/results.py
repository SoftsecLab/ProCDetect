"""ID-aligned result reading, with explicit positive-class semantics."""
import json
import math
from pathlib import Path

def read_result(path, condition=None):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    selected = value if condition is None else value["conditions"][condition]
    info = {**value.get("info", {}), **selected.get("info", {})}
    predictions = selected.get("predictions", {})
    raw = value.get("raw_results", selected.get("raw_results", []))
    ids = [r.get("id") for r in raw]
    if not ids or any(i is None for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: missing/duplicate result IDs")
    for side in ("HWT", "MGT"):
        scores = predictions.get(side, [])
        if len(scores) != len(raw) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in scores):
            raise ValueError(f"{path}: invalid {side} predictions")
        if condition is None and any(r.get(f"{side}_crit") != v for r, v in zip(raw, scores)):
            raise ValueError(f"{path}: raw scores and predictions differ")
    positive = selected.get("positive_class", info.get("positive_class", "HWT"))
    direction = selected.get("score_direction", info.get("score_direction", "higher_is_human" if positive == "HWT" else "higher_is_machine"))
    if positive not in ("HWT", "MGT") or direction != ("higher_is_human" if positive == "HWT" else "higher_is_machine"):
        raise ValueError(f"{path}: incompatible positive_class/score_direction")
    return {"name": value.get("name"), "dataset": info.get("dataset"), "info": info, "predictions": predictions, "raw_results": raw, "positive_class": positive, "score_direction": direction}

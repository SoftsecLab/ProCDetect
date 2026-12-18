from pathlib import Path
from alignment_ablation.config import load_experiment_config
from alignment_ablation.conditions import A4, ALL_CONDITIONS
from procdetect.utils.paths import REPO_ROOT

def test_main_and_smoke_use_all_public_conditions():
    lab = Path(__file__).resolve().parents[1]
    main, smoke = [load_experiment_config(lab / "configs" / f"{name}.yaml") for name in ("main", "smoke")]
    assert main.conditions == (*ALL_CONDITIONS, A4)
    assert smoke.conditions == main.conditions
    assert main.expected_records == 1000 and smoke.expected_records == 2
    assert main.release_dir == smoke.release_dir == REPO_ROOT / "datasets"
    assert main.result_dir != smoke.result_dir

import numpy as np

from mechanism_ablation.statistics import paired_bootstrap_delta, repeated_paired_cv_f1


def test_paired_statistics_are_deterministic():
    h = np.linspace(1, 2, 30); m = np.linspace(0, 1, 30)
    first = paired_bootstrap_delta(h, m, h-.2, m+.2, repetitions=100, confidence=.95, seed=9)
    second = paired_bootstrap_delta(h, m, h-.2, m+.2, repetitions=100, confidence=.95, seed=9)
    assert first == second
    cv = repeated_paired_cv_f1(h, m, splits=5, repeats=2, seed=9)
    assert cv["folds"] == 10 and 0 <= cv["mean"] <= 1


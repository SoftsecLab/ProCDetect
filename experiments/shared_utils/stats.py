"""
Statistical testing utilities.
Includes paired hypothesis tests, bootstrap confidence intervals, and correlation CIs.
"""
import numpy as np
from scipy import stats
from typing import Tuple, Dict, Callable


def paired_comparison_test(
    group1: np.ndarray,
    group2: np.ndarray,
    test_type: str = "auto",
) -> Dict:
    """
    Paired comparison test.

    Args:
        group1: First group of measurements (condition 1)
        group2: Second group of measurements (condition 2)
        test_type: Test type ("auto", "ttest", or "wilcoxon")

    Returns:
        Dict containing test, statistic, p_value, effect_size, and ci_95
    """
    if len(group1) != len(group2):
        raise ValueError("Groups must have the same length for paired test")

    # Normality test
    if len(group1) >= 3:  # Shapiro-Wilk requires at least 3 samples
        try:
            _, p_norm1 = stats.shapiro(group1)
            _, p_norm2 = stats.shapiro(group2)
            is_normal = (p_norm1 > 0.05 and p_norm2 > 0.05)
        except:
            is_normal = False
    else:
        is_normal = False

    # Select test automatically
    if test_type == "auto":
        test_type = "ttest" if is_normal else "wilcoxon"

    # Run test
    if test_type == "ttest":
        stat, p_value = stats.ttest_rel(group1, group2)

        # Cohen's d effect size
        diff = group2 - group1
        effect_size = np.mean(diff) / (np.std(diff, ddof=1) + 1e-10)

    elif test_type == "wilcoxon":
        stat, p_value = stats.wilcoxon(group1, group2, zero_method='zsplit')

        # Effect size r = Z / sqrt(N)
        n = len(group1)
        if p_value > 0:
            z = stats.norm.ppf(1 - p_value / 2)
            effect_size = z / np.sqrt(n)
        else:
            effect_size = 0.0
    else:
        raise ValueError(f"Unknown test_type: {test_type}")

    # Bootstrap 95% CI
    ci_95 = bootstrap_ci(group2 - group1, alpha=0.05, n_bootstrap=10000)

    return {
        "test": test_type,
        "statistic": float(stat),
        "p_value": float(p_value),
        "effect_size": float(effect_size),
        "ci_95": ci_95,
        "n_samples": len(group1),
    }


def bootstrap_ci(
    data: np.ndarray,
    alpha: float = 0.05,
    n_bootstrap: int = 10000,
    statistic_func: Callable = np.mean,
    seed: int = 511,
) -> Tuple[float, float]:
    """
    Bootstrap confidence interval.

    Args:
        data: Input data array
        alpha: Significance level (default 0.05 for a 95% confidence interval)
        n_bootstrap: Number of bootstrap resamples
        statistic_func: Statistic function (default mean)
        seed: Random seed

    Returns:
        Tuple of (lower, upper) bounds
    """
    np.random.seed(seed)
    bootstrap_stats = []

    n = len(data)
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=n, replace=True)
        bootstrap_stats.append(statistic_func(sample))

    bootstrap_stats = np.array(bootstrap_stats)
    lower = np.percentile(bootstrap_stats, 100 * alpha / 2)
    upper = np.percentile(bootstrap_stats, 100 * (1 - alpha / 2))

    return (float(lower), float(upper))


def correlation_with_ci(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "pearson",
    n_bootstrap: int = 10000,
    seed: int = 511,
) -> Dict:
    """
    Compute correlation coefficient and its bootstrap confidence interval.

    Args:
        x: First variable
        y: Second variable
        method: "pearson" or "spearman"
        n_bootstrap: Number of bootstrap resamples
        seed: Random seed

    Returns:
        Dict containing correlation coefficient, p-value, and confidence interval
    """
    if method == "pearson":
        rho, p_value = stats.pearsonr(x, y)
    elif method == "spearman":
        rho, p_value = stats.spearmanr(x, y)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Bootstrap CI for correlation
    np.random.seed(seed)
    bootstrap_rhos = []
    n = len(x)

    for _ in range(n_bootstrap):
        indices = np.random.choice(n, size=n, replace=True)
        x_boot = x[indices]
        y_boot = y[indices]

        if method == "pearson":
            rho_boot, _ = stats.pearsonr(x_boot, y_boot)
        else:
            rho_boot, _ = stats.spearmanr(x_boot, y_boot)

        bootstrap_rhos.append(rho_boot)

    bootstrap_rhos = np.array(bootstrap_rhos)
    ci_95 = (
        float(np.percentile(bootstrap_rhos, 2.5)),
        float(np.percentile(bootstrap_rhos, 97.5))
    )

    return {
        "method": method,
        "rho": float(rho),
        "p_value": float(p_value),
        "ci_95": ci_95,
        "n_samples": n,
    }

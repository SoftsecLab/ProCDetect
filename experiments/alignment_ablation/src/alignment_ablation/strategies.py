"""Pure A1--A3 distribution-term calculations."""

from __future__ import annotations


def raw_distribution_term(log1, log2):
    import torch

    return torch.sum(torch.exp(log1) * log2, dtype=torch.float64)


def normalized_distribution_term(log1, log2):
    import torch

    normalized1 = log1 - torch.logsumexp(log1, dim=0)
    normalized2 = log2 - torch.logsumexp(log2, dim=0)
    value = torch.sum(torch.exp(normalized1) * normalized2, dtype=torch.float64)
    return value, normalized1, normalized2


def independent_distribution_terms(
    log1_first, log2_first, log1_sequence, log2_sequence
):
    import torch

    values = [log1_first, log2_first, log1_sequence, log2_sequence]
    if any(value.ndim != 1 for value in values) or len({len(value) for value in values}) != 1:
        raise ValueError("candidate log-score vectors must be aligned one-dimensional arrays")
    a3, normalized1, normalized2 = normalized_distribution_term(
        log1_sequence, log2_sequence
    )
    return {
        "a1": raw_distribution_term(log1_first, log2_first),
        "a2": raw_distribution_term(log1_sequence, log2_sequence),
        "a3": a3,
        "normalized1": normalized1,
        "normalized2": normalized2,
    }

import pytest
import torch

from alignment_ablation.strategies import independent_distribution_terms


def test_single_subtoken_a1_and_a2_are_identical():
    log1 = torch.log(torch.tensor([0.2, 0.3], dtype=torch.float64))
    log2 = torch.log(torch.tensor([0.4, 0.1], dtype=torch.float64))
    result = independent_distribution_terms(log1, log2, log1, log2)
    assert float(result["a1"]) == pytest.approx(float(result["a2"]), abs=1e-12)


def test_a3_is_normalized_and_model2_vector_is_source_independent():
    source_a = torch.tensor([-1.0, -2.0], dtype=torch.float64)
    source_b = torch.tensor([-8.0, -0.2], dtype=torch.float64)
    target = torch.tensor([-3.0, -1.5], dtype=torch.float64)
    first = independent_distribution_terms(source_a, target, source_a, target)
    second = independent_distribution_terms(source_b, target, source_b, target)
    assert torch.exp(first["normalized1"]).sum().item() == pytest.approx(1.0, abs=1e-12)
    assert torch.exp(first["normalized2"]).sum().item() == pytest.approx(1.0, abs=1e-12)
    assert first["normalized2"].tolist() == pytest.approx(second["normalized2"].tolist())


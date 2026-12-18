from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers.cache_utils import DynamicCache

from alignment_ablation.sequence_probability import (
    kv_branch_scores,
    reference_full_prefix_scores,
)


class MarkovModel:
    config = SimpleNamespace(model_type="llama")

    def __call__(self, input_ids, **kwargs):
        batch, length = input_ids.shape
        logits = torch.empty(batch, length, 5)
        for row in range(batch):
            for position in range(length):
                token = int(input_ids[row, position])
                logits[row, position] = torch.arange(5, dtype=torch.float32) * (token + 1)
        return SimpleNamespace(logits=logits)


def full_cache(length: int):
    key = torch.zeros(1, 1, length, 2)
    value = torch.zeros(1, 1, length, 2)
    return DynamicCache.from_legacy_cache(((key, value),))


def test_kv_branch_matches_full_prefix_for_markov_model():
    model = MarkovModel()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    main_logits = model(input_ids).logits
    candidates = [(0,), (1, 2), (2, 3, 1)]
    reference = reference_full_prefix_scores(model, input_ids, candidates, prefix_length=3)
    actual = kv_branch_scores(
        model, input_ids, main_logits, full_cache(4), candidates,
        prefix_length=3, batch_size=2,
    )
    assert actual.tolist() == pytest.approx(reference.tolist(), abs=1e-5)


def test_kv_branch_rejects_unknown_model_type():
    model = MarkovModel(); model.config = SimpleNamespace(model_type="unknown")
    with pytest.raises(TypeError, match="Falcon/Llama"):
        kv_branch_scores(
            model, torch.tensor([[1, 2]]), torch.zeros(1, 2, 5), full_cache(2),
            [(1,)], prefix_length=2, batch_size=1,
        )

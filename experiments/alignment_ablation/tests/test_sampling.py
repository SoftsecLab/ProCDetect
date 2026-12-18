from __future__ import annotations

import torch

from alignment_ablation.sampling import build_sampling_plan, build_support


class Tokenizer:
    vocab = {"a": 0, "b": 1, "ab": 2, "": 3}
    inverse = {value: key for key, value in vocab.items()}

    def batch_decode(self, ids, **kwargs):
        return [self.inverse[int(item)] for item in ids]

    def decode(self, ids, **kwargs):
        return "".join(self.inverse[int(item)] for item in ids)

    def __call__(self, text, **kwargs):
        if text == "ab": return {"input_ids": [0, 1]}
        return {"input_ids": [self.vocab[text]] if text else []}


def test_support_keeps_first_order_and_records_multi_subtoken():
    support, dropped = build_support(Tokenizer(), Tokenizer(), [2, 3], [0])
    assert [item.surface for item in support] == ["ab", "a"]
    assert support[0].ids1 == (0, 1)
    assert dropped == 1


def test_sampling_plan_is_reproducible():
    tokenizer = Tokenizer()
    probabilities = torch.tensor([[0.4, 0.3, 0.3, 0.0], [0.2, 0.5, 0.3, 0.0]])
    kwargs = dict(
        probs1=probabilities, probs2=probabilities,
        merged1=[[0], [1]], merged2=[[0], [1]], prompt_length=0,
        tokenizer1=tokenizer, tokenizer2=tokenizer,
        num_samples=2, time_samples=2, seed=511,
    )
    first = build_sampling_plan(**kwargs)
    second = build_sampling_plan(**kwargs)
    assert first.digest == second.digest
    assert first.positions == second.positions


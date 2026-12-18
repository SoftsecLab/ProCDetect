from __future__ import annotations

from pathlib import Path

import pytest

from prompt_ablation.conditions import ALL_CONDITIONS, C0, C2, C5_H
from prompt_ablation.config import ExperimentConfig, ScoringConfig
from prompt_ablation.data import CellData
from prompt_ablation.scorer import PromptAblationScorer
from prompt_ablation.core.revise import ReviseConfig, ReviseScorer


class FakeCore:
    def __init__(self):
        self.prepared = []
        self.prompt_calls = []

    def prepare_text(self, text):
        self.prepared.append(text)
        return text

    def score_same_m1_nll(self, prepared):
        return float(len(prepared))

    def score_prepared_with_prompt(self, prepared, prompt, sampling_seed):
        self.prompt_calls.append((prepared, prompt, sampling_seed))
        return float(len(prepared) + len(prompt))


def config(tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig(
        name="test",
        release_dir=tmp_path,
        prompt_source="api",
        expected_records=2,
        result_dir=tmp_path / "results",
        log_dir=tmp_path / "logs",
        resume=True,
        datasets=("arxiv",),
        llms=("gpt-4o",),
        conditions=ALL_CONDITIONS,
        scoring=ScoringConfig("m1", "m2", "cpu", 2, 1, "cross_entropy_log_abs_difference", "sampled_cross_vocab", "optimized", "per_record_common", {}),
        seed=511,
    )


def test_prepared_and_prompt_scores_are_reused(tmp_path: Path) -> None:
    values = []
    for index in range(2):
        values.append({
            "id": index,
            "sample_key": f"arxiv:{index}",
            "origin": "pool",
            "orig_id": index,
            "source_id": index,
            "HWT": f"human text {index}",
            "MGT": f"machine text {index}",
            "prompt": f"title {index}",
            "HWT_prompt": f"human prompt {index}",
            "MGT_prompt": f"machine prompt {index}",
            "target_word_count": 100,
            "target_word_count_source": "stored",
        })
    cell = CellData("arxiv", "gpt-4o", tuple(values), {})
    core = FakeCore()
    output = PromptAblationScorer(config(tmp_path), core).score_cell(cell, {"seed": 511})
    assert len(core.prepared) == 4
    assert len(core.prompt_calls) == 20  # five unique M2 prompts per text and record
    assert output[C2]["raw_results"][0]["HWT_crit"] == output[C5_H]["raw_results"][0]["HWT_crit"]
    assert output[C0]["raw_results"][0]["HWT_prompt_used"] is None
    hwt_calls = [call for call in core.prompt_calls if call[0] == "human text 0"]
    assert len({call[2] for call in hwt_calls}) == 1


def test_c0_is_standard_next_token_mean_nll() -> None:
    import torch

    class Encoding(dict):
        @property
        def input_ids(self):
            return self["input_ids"]

        def to(self, _device):
            return self

    class Tokenizer:
        vocabulary = {"a": 1, "b": 2, "c": 3}

        def __call__(self, text, **_kwargs):
            ids = [self.vocabulary[token] for token in text.split()]
            return Encoding(input_ids=torch.tensor([ids]))

        def tokenize(self, text):
            return text.split()

        def convert_tokens_to_ids(self, tokens):
            return [self.vocabulary[token] for token in tokens]

    class Model:
        def __call__(self, input_ids):
            logits = torch.arange(5, dtype=torch.float32).repeat(1, input_ids.shape[1], 1)
            return type("Output", (), {"logits": logits})()

    scorer = ReviseScorer.__new__(ReviseScorer)
    scorer.config = ReviseConfig("m1", "m2", device="cpu")
    scorer.tokenizer1 = Tokenizer()
    scorer.tokenizer2 = Tokenizer()
    scorer.model1 = Model()
    prepared = scorer.prepare_text("a b c")
    logits = torch.arange(5, dtype=torch.float32).repeat(1, 2, 1)
    labels = torch.tensor([[2, 3]])
    expected = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 5), labels.reshape(-1), reduction="mean"
    )
    assert prepared.mean_nll == pytest.approx(float(expected))

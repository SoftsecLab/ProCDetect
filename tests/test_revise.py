from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import procdetect.methods.revise as revise_module
from procdetect.methods.revise import (
    DENOMINATOR_SQRT,
    DENOMINATOR_WITHOUT_CROSS_ENTROPY,
    DENOMINATOR_WITHOUT_LOGPROB_DIFFERENCE,
    LEGACY_CROSS_VOCAB_BACKEND,
    MAIN_DENOMINATOR,
    OPTIMIZED_CROSS_VOCAB_BACKEND,
    SAME_VOCAB,
    ReviseConfig,
    ReviseScorer,
)


class FakeEncoding(dict):
    def __init__(self, input_ids):
        tensor = torch.tensor([input_ids], dtype=torch.long)
        super().__init__(input_ids=tensor)
        self.input_ids = tensor

    def to(self, device):
        self.input_ids = self.input_ids.to(device)
        self["input_ids"] = self.input_ids
        return self


class FakeTokenizer:
    def __init__(self, tokens, encoded=None):
        self.tokens = tokens
        self.token_ids = {token: index for index, token in enumerate(tokens)}
        self.encoded = encoded or {
            token: [index] for index, token in enumerate(tokens)
        }
        self.batch_decode_calls = 0
        self.encode_calls = 0

    def tokenize(self, text):
        return text.split()

    def convert_tokens_to_ids(self, tokens):
        return [self.token_ids[token] for token in tokens]

    def batch_decode(self, token_ids, skip_special_tokens=True):
        self.batch_decode_calls += 1
        ids = token_ids.tolist() if hasattr(token_ids, "tolist") else token_ids
        return [self.tokens[index] for index in ids]

    def decode(self, token_id, skip_special_tokens=False):
        return self.tokens[token_id]

    def __call__(
        self,
        text,
        *,
        add_special_tokens=False,
        return_tensors=None,
    ):
        self.encode_calls += 1
        if return_tensors == "pt":
            return FakeEncoding(self.encoded[text])
        if isinstance(text, list):
            return {"input_ids": [self.encoded[item] for item in text]}
        return {"input_ids": self.encoded[text]}


def make_config(**overrides):
    values = {
        "data_dir": Path("datasets"),
        "output_dir": Path("outputs"),
        "prompt_source": "api",
        "datasets": ["xsum"],
        "llms": ["gpt-4o"],
        "model1_name": "model1",
        "model2_name": "model2",
        "device": "cpu",
    }
    values.update(overrides)
    return ReviseConfig(**values)


def test_cross_vocab_backend_defaults_and_validates():
    assert make_config().cross_vocab_backend == LEGACY_CROSS_VOCAB_BACKEND
    assert (
        make_config(cross_vocab_backend=OPTIMIZED_CROSS_VOCAB_BACKEND).cross_vocab_backend
        == OPTIMIZED_CROSS_VOCAB_BACKEND
    )
    with pytest.raises(ValueError, match="cross_vocab_backend"):
        make_config(cross_vocab_backend="unknown")


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        (LEGACY_CROSS_VOCAB_BACKEND, "legacy"),
        (OPTIMIZED_CROSS_VOCAB_BACKEND, "optimized"),
    ],
)
def test_align_sampled_logits_dispatches_selected_backend(monkeypatch, backend, expected):
    scorer = object.__new__(ReviseScorer)
    scorer.config = make_config(cross_vocab_backend=backend)
    calls = []
    monkeypatch.setattr(
        scorer,
        "_align_sampled_logits_legacy",
        lambda *args: calls.append("legacy") or ("legacy1", "legacy2"),
    )
    monkeypatch.setattr(
        scorer,
        "_align_sampled_logits_optimized",
        lambda *args: calls.append("optimized") or ("optimized1", "optimized2"),
    )

    actual = scorer.align_sampled_logits(None, None, None, None)

    assert calls == [expected]
    assert actual == (f"{expected}1", f"{expected}2")


def legacy_align_sampled_logits(scorer, token_index1, token_index2, prob1, prob2):
    original_ids_list1 = token_index1.tolist()
    original_ids_list2 = token_index2.tolist()
    original_str_list1 = scorer.tokenizer1.batch_decode(
        token_index1, skip_special_tokens=True
    )
    original_str_list2 = scorer.tokenizer2.batch_decode(
        token_index2, skip_special_tokens=True
    )
    prob_dict1 = dict.fromkeys(original_str_list1 + original_str_list2)
    prob_dict2 = dict.fromkeys(original_str_list1 + original_str_list2)
    prob_dict1.pop("", None)
    prob_dict2.pop("", None)
    token_source1 = defaultdict(dict)
    token_source2 = defaultdict(dict)

    for index, token_str in zip(original_ids_list1, original_str_list1):
        if not token_str:
            continue
        source_ids = scorer.tokenizer2(token_str, add_special_tokens=False)["input_ids"]
        if not source_ids:
            prob_dict1.pop(token_str)
            prob_dict2.pop(token_str)
            continue
        source_id = source_ids[0]
        prob_dict1[token_str] = prob1[index]
        prob_dict2[token_str] = prob2[source_id]
        source_token = scorer.tokenizer2.decode(source_id)
        if source_token != token_str:
            token_source2[source_token][token_str] = prob1[index]
            roundtrip_id = scorer.tokenizer1(
                source_token, add_special_tokens=False
            )["input_ids"][0]
            token_source2[source_token][source_token] = prob1[roundtrip_id]

    for index, token_str in zip(original_ids_list2, original_str_list2):
        if not token_str:
            continue
        source_ids = scorer.tokenizer1(token_str, add_special_tokens=False)["input_ids"]
        if not source_ids:
            prob_dict1.pop(token_str)
            prob_dict2.pop(token_str)
            continue
        source_id = source_ids[0]
        prob_dict2[token_str] = prob2[index]
        prob_dict1[token_str] = prob1[source_id]
        source_token = scorer.tokenizer1.decode(source_id)
        if source_token != token_str:
            token_source1[source_token][token_str] = prob2[index]
            roundtrip_id = scorer.tokenizer2(
                source_token, add_special_tokens=False
            )["input_ids"][0]
            token_source1[source_token][source_token] = prob2[roundtrip_id]

    for values in token_source1.values():
        total = sum(values.values())
        for token, probability in values.items():
            if token in prob_dict1:
                prob_dict1[token] = prob_dict1[token] * (probability / total)
    for values in token_source2.values():
        total = sum(values.values())
        for token, probability in values.items():
            if token in prob_dict2:
                prob_dict2[token] = prob_dict2[token] * (probability / total)

    return torch.stack(list(prob_dict1.values())), torch.stack(
        list(prob_dict2.values())
    )


def test_token_merge_restores_legacy_mismatch_pointer_recovery():
    scorer = object.__new__(ReviseScorer)
    scorer.tokenizer1 = FakeTokenizer(["a", "x", "b", "c"])
    scorer.tokenizer2 = FakeTokenizer(["a", "y", "b", "c"])
    scorer.tokenizer2.tokenize = lambda text: ["a", "y", "b", "c"]

    merged1, merged2 = scorer.token_merge("a x b c")

    assert merged1 == [[0], [1], [3]]
    assert merged2 == [[0], [1], [3]]


def test_token_merge_restores_legacy_model1_pointer_recovery():
    scorer = object.__new__(ReviseScorer)
    scorer.tokenizer1 = FakeTokenizer(["x", "q", "b", "c"])
    scorer.tokenizer2 = FakeTokenizer(["y", "b", "c"])
    scorer.tokenizer1.tokenize = lambda text: ["x", "q", "b", "c"]
    scorer.tokenizer2.tokenize = lambda text: ["y", "b", "c"]

    merged1, merged2 = scorer.token_merge("ignored")

    assert merged1 == [[0, 1], [2], [3]]
    assert merged2 == [[0], [1], [2]]


def test_token_merge_restores_legacy_model2_pointer_recovery():
    scorer = object.__new__(ReviseScorer)
    scorer.tokenizer1 = FakeTokenizer(["x", "b", "c"])
    scorer.tokenizer2 = FakeTokenizer(["y", "q", "b", "c"])
    scorer.tokenizer1.tokenize = lambda text: ["x", "b", "c"]
    scorer.tokenizer2.tokenize = lambda text: ["y", "q", "b", "c"]

    merged1, merged2 = scorer.token_merge("ignored")

    assert merged1 == [[0], [1], [2]]
    assert merged2 == [[0, 1], [2], [3]]


def test_align_sampled_logits_restores_bidirectional_mapping_and_redistribution():
    scorer = object.__new__(ReviseScorer)
    scorer.config = make_config(cross_vocab_backend=LEGACY_CROSS_VOCAB_BACKEND)
    scorer.tokenizer1 = FakeTokenizer(
        ["a", "b", "ab"],
        encoded={"a": [0], "b": [1], "ab": [2]},
    )
    scorer.tokenizer2 = FakeTokenizer(
        ["a", "b", "ab"],
        encoded={"a": [0], "b": [1], "ab": [0, 1]},
    )
    prob1 = torch.tensor([0.1, 0.2, 0.3])
    prob2 = torch.tensor([0.4, 0.35, 0.25])

    aligned1, aligned2 = scorer.align_sampled_logits(
        torch.tensor([2]), torch.tensor([1]), prob1, prob2
    )

    assert aligned1.tolist() == pytest.approx([0.3, 0.2])
    assert aligned2.tolist() == pytest.approx([0.3, 0.35])


def test_align_sampled_logits_matches_legacy_and_reuses_projection_cache():
    scorer = object.__new__(ReviseScorer)
    scorer.config = make_config(cross_vocab_backend=OPTIMIZED_CROSS_VOCAB_BACKEND)
    scorer.tokenizer1 = FakeTokenizer(
        ["", "a", "b", "ab"],
        encoded={"": [], "a": [1], "b": [2], "ab": [3]},
    )
    scorer.tokenizer2 = FakeTokenizer(
        ["", "a", "b", "ab"],
        encoded={"": [], "a": [1], "b": [2], "ab": [1, 2]},
    )
    prob1 = torch.tensor([0.05, 0.1, 0.25, 0.6], dtype=torch.float64)
    prob2 = torch.tensor([0.05, 0.4, 0.35, 0.2], dtype=torch.float64)
    token_index1 = torch.tensor([0, 3, 3])
    token_index2 = torch.tensor([2, 1, 2])

    expected1, expected2 = legacy_align_sampled_logits(
        scorer, token_index1, token_index2, prob1, prob2
    )
    scorer.tokenizer1.batch_decode_calls = scorer.tokenizer1.encode_calls = 0
    scorer.tokenizer2.batch_decode_calls = scorer.tokenizer2.encode_calls = 0

    actual1, actual2 = scorer.align_sampled_logits(
        token_index1, token_index2, prob1, prob2
    )
    calls_after_warmup = (
        scorer.tokenizer1.batch_decode_calls,
        scorer.tokenizer1.encode_calls,
        scorer.tokenizer2.batch_decode_calls,
        scorer.tokenizer2.encode_calls,
    )
    cached1, cached2 = scorer.align_sampled_logits(
        token_index1, token_index2, prob1, prob2
    )

    assert torch.allclose(actual1, expected1, rtol=1e-6, atol=1e-7)
    assert torch.allclose(actual2, expected2, rtol=1e-6, atol=1e-7)
    assert actual1.device == prob1.device
    assert actual1.dtype == prob1.dtype
    assert actual2.device == prob2.device
    assert actual2.dtype == prob2.dtype
    assert torch.equal(cached1, actual1)
    assert torch.equal(cached2, actual2)
    assert calls_after_warmup == (
        scorer.tokenizer1.batch_decode_calls,
        scorer.tokenizer1.encode_calls,
        scorer.tokenizer2.batch_decode_calls,
        scorer.tokenizer2.encode_calls,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_align_sampled_logits_preserves_cuda_device_and_dtype():
    scorer = object.__new__(ReviseScorer)
    scorer.config = make_config(
        device="cuda", cross_vocab_backend=OPTIMIZED_CROSS_VOCAB_BACKEND
    )
    scorer.tokenizer1 = FakeTokenizer(
        ["a", "b", "ab"], encoded={"a": [0], "b": [1], "ab": [2]}
    )
    scorer.tokenizer2 = FakeTokenizer(
        ["a", "b", "ab"], encoded={"a": [0], "b": [1], "ab": [0, 1]}
    )
    prob1 = torch.tensor([0.1, 0.2, 0.7], device="cuda", dtype=torch.float32)
    prob2 = torch.tensor([0.4, 0.35, 0.25], device="cuda", dtype=torch.float32)

    aligned1, aligned2 = scorer.align_sampled_logits(
        torch.tensor([2, 1], device="cuda"),
        torch.tensor([1, 0], device="cuda"),
        prob1,
        prob2,
    )

    assert aligned1.device == prob1.device
    assert aligned2.device == prob2.device
    assert aligned1.dtype == prob1.dtype
    assert aligned2.dtype == prob2.dtype


def test_batched_alignment_plan_matches_legacy_cross_entropy():
    scorer = object.__new__(ReviseScorer)
    scorer.config = make_config(time_samples=2, num_samples=1)
    scorer.tokenizer1 = FakeTokenizer(
        ["a", "b", "ab"], encoded={"a": [0], "b": [1], "ab": [2]}
    )
    scorer.tokenizer2 = FakeTokenizer(
        ["a", "b", "ab"], encoded={"a": [0], "b": [1], "ab": [0, 1]}
    )
    probs1 = torch.tensor(
        [[0.1, 0.2, 0.7], [0.3, 0.5, 0.2]], dtype=torch.float32
    )
    probs2 = torch.tensor(
        [[0.4, 0.35, 0.25], [0.25, 0.6, 0.15]], dtype=torch.float32
    )
    sampled1 = [[[2, 1], [0, 2]], [[1, 2], [2, 0]]]
    sampled2 = [[[1, 0], [2, 1]], [[0, 1], [1, 2]]]

    scorer._ensure_projection_cache(1, [token for row in sampled1 for ids in row for token in ids])
    scorer._ensure_projection_cache(2, [token for row in sampled2 for ids in row for token in ids])
    plan = scorer._build_alignment_plan(sampled1, sampled2, [0, 1], [0, 1])
    aligned1, aligned2, sample_indices = scorer._execute_alignment_plan(
        plan, probs1, probs2
    )
    actual = probs1.new_zeros(4)
    actual.scatter_add_(0, sample_indices, aligned1 * torch.log(aligned2))
    actual = actual.reshape(2, 2).mean(dim=1)

    expected = []
    for position in range(2):
        terms = []
        for sample_number in range(2):
            legacy1, legacy2 = legacy_align_sampled_logits(
                scorer,
                torch.tensor(sampled1[position][sample_number]),
                torch.tensor(sampled2[position][sample_number]),
                probs1[position],
                probs2[position],
            )
            terms.append(torch.sum(legacy1 * torch.log(legacy2)))
        expected.append(torch.stack(terms).mean())

    assert torch.allclose(actual, torch.stack(expected), rtol=1e-6, atol=1e-7)


def test_sampled_cross_vocab_terms_preserves_legacy_sampling_order(monkeypatch):
    scorer = object.__new__(ReviseScorer)
    scorer.config = make_config(time_samples=2, num_samples=2)
    scorer.tokenizer1 = FakeTokenizer(["a", "b", "c"])
    scorer.tokenizer2 = FakeTokenizer(["a", "b", "c"])
    probs1 = torch.tensor([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2]])
    probs2 = torch.tensor([[0.4, 0.5, 0.1], [0.1, 0.3, 0.6]])
    merged1 = [[0], [1], [2]]
    merged2 = [[0], [1], [2]]

    torch.manual_seed(23)
    expected1 = []
    expected2 = []
    for position in range(2):
        expected1.append(scorer.token_sampling(probs1[position]))
        expected2.append(scorer.token_sampling(probs2[position]))
    expected1 = torch.stack(expected1).tolist()
    expected2 = torch.stack(expected2).tolist()
    for position, actual in enumerate((1, 2)):
        for sample_number in range(2):
            if actual not in expected1[position][sample_number]:
                expected1[position][sample_number].append(actual)
            if actual not in expected2[position][sample_number]:
                expected2[position][sample_number].append(actual)

    captured = {}
    original_build = scorer._build_alignment_plan

    def capture_plan(sampled1, sampled2, rows1, rows2):
        captured["sampled1"] = sampled1
        captured["sampled2"] = sampled2
        return original_build(sampled1, sampled2, rows1, rows2)

    monkeypatch.setattr(scorer, "_build_alignment_plan", capture_plan)
    torch.manual_seed(23)
    scorer._sampled_cross_vocab_terms(probs1, probs2, merged1, merged2, 0)

    assert captured == {"sampled1": expected1, "sampled2": expected2}


class FixedLogitModel:
    def __init__(self, probabilities):
        self.logits = torch.log(
            torch.as_tensor(probabilities, dtype=torch.float32).clone()
        )

    def __call__(self, input_ids):
        return SimpleNamespace(logits=self.logits)


@pytest.mark.parametrize(
    "backend", [LEGACY_CROSS_VOCAB_BACKEND, OPTIMIZED_CROSS_VOCAB_BACKEND]
)
def test_score_text_sampled_mode_matches_legacy_formula(monkeypatch, backend):
    scorer = object.__new__(ReviseScorer)
    scorer.config = make_config(
        token_alignment_mode="sampled_cross_vocab",
        time_samples=2,
        num_samples=2,
        cross_vocab_backend=backend,
    )
    scorer.tokenizer1 = FakeTokenizer(
        ["a", "b", "c"],
        encoded={"a": [0], "b": [1], "c": [2], "a b c": [0, 1, 2]},
    )
    scorer.tokenizer2 = FakeTokenizer(
        ["a", "b", "c"],
        encoded={"a": [0], "b": [1], "c": [2], "a b c": [0, 1, 2]},
    )
    model1_probs = torch.tensor(
        [
            [
                [0.1, 0.7, 0.2],
                [0.2, 0.3, 0.5],
                [0.3, 0.4, 0.3],
            ]
        ]
    )
    model2_probs = torch.tensor(
        [
            [
                [0.2, 0.5, 0.3],
                [0.15, 0.75, 0.1],
                [0.25, 0.25, 0.5],
                [0.4, 0.4, 0.2],
            ]
        ]
    )
    scorer.model1 = FixedLogitModel(model1_probs)
    scorer.model2 = FixedLogitModel(model2_probs)
    monkeypatch.setattr(
        scorer,
        "_format_prompt_and_text",
        lambda prompt, text: (FakeEncoding([9]), FakeEncoding([9, 0, 1, 2])),
    )
    monkeypatch.setattr(
        scorer,
        "token_merge",
        lambda text: ([[0], [1], [2]], [[0], [1], [2]]),
    )

    torch.manual_seed(31)
    actual = scorer.score_text("a b c", "prompt")

    probs1 = torch.softmax(scorer.model1.logits, dim=2)
    probs2 = torch.softmax(scorer.model2.logits, dim=2)
    contributions = []
    torch.manual_seed(31)
    for row1, row2, actual_token in ((0, 1, 1), (1, 2, 2)):
        sampled1 = scorer.token_sampling(probs1[0, row1])
        sampled2 = scorer.token_sampling(probs2[0, row2])
        terms = []
        for sample_number in range(scorer.config.time_samples):
            ids1 = sampled1[sample_number]
            ids2 = sampled2[sample_number]
            if actual_token not in ids1:
                ids1 = torch.cat((ids1, torch.tensor([actual_token])))
            if actual_token not in ids2:
                ids2 = torch.cat((ids2, torch.tensor([actual_token])))
            aligned1, aligned2 = legacy_align_sampled_logits(
                scorer,
                ids1,
                ids2,
                probs1[0, row1],
                probs2[0, row2],
            )
            terms.append(torch.sum(aligned1 * torch.log(aligned2)))
        cross_entropy = torch.stack(terms).mean()
        logprob1 = torch.log(probs1[0, row1, actual_token])
        logprob2 = torch.log(probs2[0, row2, actual_token])
        denominator = (
            torch.log(-cross_entropy * torch.abs(logprob1 - logprob2) + 1) + 1
        )
        contributions.append(logprob1 / -denominator)
    expected = torch.stack(contributions).sum() / 2

    assert actual == pytest.approx(expected.item(), rel=1e-6, abs=1e-7)


def test_score_text_matches_legacy_positive_length_normalized_formula(monkeypatch):
    scorer = object.__new__(ReviseScorer)
    scorer.config = make_config(token_alignment_mode=SAME_VOCAB)
    scorer.tokenizer1 = FakeTokenizer(
        ["a", "b", "c"], encoded={"a b c": [0, 1, 2]}
    )
    probs1 = torch.tensor(
        [
            [
                [0.1, 0.7, 0.2],
                [0.2, 0.3, 0.5],
                [0.3, 0.4, 0.3],
            ]
        ]
    )
    probs2 = torch.tensor(
        [
            [
                [0.2, 0.5, 0.3],
                [0.15, 0.75, 0.1],
                [0.25, 0.25, 0.5],
                [0.4, 0.4, 0.2],
            ]
        ]
    )
    scorer.model1 = FixedLogitModel(probs1)
    scorer.model2 = FixedLogitModel(probs2)
    monkeypatch.setattr(
        scorer,
        "_format_prompt_and_text",
        lambda prompt, text: (FakeEncoding([9]), FakeEncoding([9, 0, 1, 2])),
    )
    monkeypatch.setattr(
        scorer,
        "token_merge",
        lambda text: ([[0], [1], [2]], [[0], [1], [2]]),
    )

    actual = scorer.score_text("a b c", "prompt")

    contributions = []
    for model1_position, model2_position, token in ((0, 1, 1), (1, 2, 2)):
        cross_entropy = torch.sum(
            probs1[0, model1_position] * torch.log(probs2[0, model2_position])
        )
        logprob1 = torch.log(probs1[0, model1_position, token])
        logprob2 = torch.log(probs2[0, model2_position, token])
        denominator = (
            torch.log(-cross_entropy * torch.abs(logprob1 - logprob2) + 1) + 1
        )
        contributions.append(logprob1 / -denominator)
    expected = torch.stack(contributions).sum() / 2

    assert actual == pytest.approx(expected.item())
    assert actual > 0


def test_same_vocab_does_not_dispatch_cross_vocab_backend(monkeypatch):
    scorer = object.__new__(ReviseScorer)
    scorer.config = make_config(
        token_alignment_mode=SAME_VOCAB,
        cross_vocab_backend=OPTIMIZED_CROSS_VOCAB_BACKEND,
    )
    scorer.tokenizer1 = FakeTokenizer(
        ["a", "b", "c"], encoded={"a b c": [0, 1, 2]}
    )
    scorer.model1 = FixedLogitModel([[[0.2, 0.5, 0.3]] * 3])
    scorer.model2 = FixedLogitModel([[[0.2, 0.5, 0.3]] * 4])
    monkeypatch.setattr(
        scorer,
        "_format_prompt_and_text",
        lambda prompt, text: (FakeEncoding([9]), FakeEncoding([9, 0, 1, 2])),
    )
    monkeypatch.setattr(
        scorer,
        "token_merge",
        lambda text: ([[0], [1], [2]], [[0], [1], [2]]),
    )
    monkeypatch.setattr(
        scorer,
        "_sampled_cross_vocab_terms",
        lambda *args: pytest.fail("optimized cross-vocabulary path was called"),
    )
    monkeypatch.setattr(
        scorer,
        "_legacy_sampled_cross_vocab_term",
        lambda *args: pytest.fail("legacy cross-vocabulary path was called"),
    )

    scorer.score_text("a b c", "prompt")


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (
            MAIN_DENOMINATOR,
            lambda ce, lp1, lp2: torch.log(-ce * torch.abs(lp1 - lp2) + 1) + 1,
        ),
        (
            DENOMINATOR_WITHOUT_LOGPROB_DIFFERENCE,
            lambda ce, lp1, lp2: torch.log(-ce + 1) + 1,
        ),
        (
            DENOMINATOR_WITHOUT_CROSS_ENTROPY,
            lambda ce, lp1, lp2: torch.log(torch.abs(lp1 - lp2) + 1) + 1,
        ),
        (
            DENOMINATOR_SQRT,
            lambda ce, lp1, lp2: torch.sqrt(
                -ce * torch.abs(lp1 - lp2) + 1
            ),
        ),
    ],
)
def test_denominator_modes_reuse_legacy_inputs(mode, expected):
    scorer = object.__new__(ReviseScorer)
    scorer.config = make_config(denominator_mode=mode)
    cross_entropy = torch.tensor([-0.75])
    logprob1 = torch.tensor([-1.5])
    logprob2 = torch.tensor([-0.5])

    actual = scorer._denominator(cross_entropy, logprob1, logprob2)

    assert actual.tolist() == pytest.approx(
        expected(cross_entropy, logprob1, logprob2).tolist()
    )


@pytest.mark.parametrize(
    ("backend", "alignment_mode", "result_subdir"),
    [
        (LEGACY_CROSS_VOCAB_BACKEND, "sampled_cross_vocab", Path()),
        (
            OPTIMIZED_CROSS_VOCAB_BACKEND,
            "sampled_cross_vocab",
            Path(),
        ),
        (OPTIMIZED_CROSS_VOCAB_BACKEND, SAME_VOCAB, Path()),
    ],
)
def test_run_resets_random_generators_pairs_prompts_and_selects_output_path(
    monkeypatch, tmp_path, backend, alignment_mode, result_subdir
):
    scorer = object.__new__(ReviseScorer)
    scorer.config = make_config(
        data_dir=tmp_path,
        output_dir=tmp_path,
        datasets=["arxiv", "xsum"],
        seed=511,
        text_num=1,
        cross_vocab_backend=backend,
        token_alignment_mode=alignment_mode,
    )
    monkeypatch.setattr(
        revise_module, "load_dataset_with_prompts",
        lambda data_dir, source, dataset, llm, expected_records: [
            {"id": 0, "prompt": "original", "HWT":"human", "MGT":"machine",
             "HWT_prompt":f"human-{dataset}","MGT_prompt":f"machine-{dataset}"}
        ],
    )
    written = []
    monkeypatch.setattr(
        revise_module, "dump_json", lambda path, result: written.append(path)
    )
    observed = []

    def process_records(records, dataset_name):
        observed.append(
            (
                records[0]["HWT_prompt"],
                revise_module.random.random(),
                np.random.random(),
                torch.rand(1).item(),
            )
        )
        return {}

    monkeypatch.setattr(scorer, "process_records", process_records)

    outputs = scorer.run()

    assert [item[0] for item in observed] == ["human-arxiv", "human-xsum"]
    assert observed[0][1:] == pytest.approx(observed[1][1:])
    expected = [
        tmp_path / result_subdir / "arxiv_gpt-4o_result.json",
        tmp_path / result_subdir / "xsum_gpt-4o_result.json",
    ]
    assert outputs == expected
    assert written == expected


@pytest.mark.parametrize(
    "backend", [LEGACY_CROSS_VOCAB_BACKEND, OPTIMIZED_CROSS_VOCAB_BACKEND]
)
def test_process_records_reports_backend_and_hwt_mgt_progress(monkeypatch, backend):
    progress_calls = []

    class FakeProgress:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.updates = 0
            progress_calls.append(self)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def update(self, amount=1):
            self.updates += amount

    monkeypatch.setattr(revise_module, "tqdm", FakeProgress)

    scorer = object.__new__(ReviseScorer)
    scorer.config = ReviseConfig(
        data_dir=Path("datasets"),
        output_dir=Path("outputs"),
        prompt_source="api",
        datasets=["xsum"],
        llms=["gpt-4o"],
        model1_name="model1",
        model2_name="model2",
        text_num=2,
        cross_vocab_backend=backend,
    )
    scores = {
        "human-1": 4.0,
        "machine-1": 1.0,
        "human-2": 3.0,
        "machine-2": 2.0,
    }
    monkeypatch.setattr(scorer, "score_text", lambda text, prompt: scores[text])
    records = [
        {
            "id": 1,
            "HWT": "human-1",
            "HWT_prompt": "prompt",
            "MGT": "machine-1",
            "MGT_prompt": "prompt",
        },
        {
            "id": 2,
            "HWT": "human-2",
            "HWT_prompt": "prompt",
            "MGT": "machine-2",
            "MGT_prompt": "prompt",
        },
    ]

    result = scorer.process_records(records, "xsum_gpt-4o")

    assert result["predictions"] == {"HWT": [4.0, 3.0], "MGT": [1.0, 2.0]}
    assert result["info"]["cross_vocab_backend"] == backend
    assert [item["id"] for item in result["raw_results"]] == [1, 2]
    assert len(progress_calls) == 1
    assert progress_calls[0].kwargs == {
        "total": 4,
        "desc": "ProCDetect xsum_gpt-4o",
        "unit": "text",
        "dynamic_ncols": True,
    }
    assert progress_calls[0].updates == 4

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from alignment_ablation.conditions import A1, A2, A3, A4
from alignment_ablation.sampling import Candidate, PositionPlan, SamplingPlan
from alignment_ablation.scorer import AlignmentAblationScorer, PreparedSide
from alignment_ablation.strategies import normalized_distribution_term, raw_distribution_term


def test_grouped_independent_phases_preserve_a1_a2_a3_values(monkeypatch):
    scorer = AlignmentAblationScorer.__new__(AlignmentAblationScorer)
    scorer.experiment = SimpleNamespace(
        timing_cuda_synchronize=False,
        detail_percent=0,
        backend="kv_branch",
        continuation_batch_size=4,
        conditions=(A1, A2, A3),
    )
    scorer.config = SimpleNamespace(device="cpu")
    model1, model2 = object(), object()
    scorer.model1, scorer.model2 = model1, model2
    logits1 = torch.tensor([[[0.1, 0.4, 0.2, -0.1]]])
    logits2 = torch.tensor([[[0.3, -0.2, 0.5, 0.0]]])
    prepared = PreparedSide(
        "text", SimpleNamespace(input_ids=torch.tensor([[1]])),
        SimpleNamespace(input_ids=torch.tensor([[1]])),
        logits1, logits2, torch.softmax(logits1, -1), torch.softmax(logits2, -1),
        None, None, [[1], [2]], [[1], [2]], 0,
    )
    supports = (
        (
            Candidate("a", (1,), (2,), True, True),
            Candidate("b", (2, 3), (0, 1), True, True),
        ),
        (
            Candidate("c", (0,), (3,), True, True),
            Candidate("d", (3, 1), (1,), True, True),
        ),
    )
    position = PositionPlan(0, 0, 1, 2, ((1,), (0,)), ((2,), (3,)), supports, 0)
    plan = SamplingPlan((position,), 511, "stable-plan")

    def fake_sequence_scores(*, model, candidate_ids, **_kwargs):
        offset = 0.2 if model is model1 else 0.4
        return torch.tensor(
            [-offset * len(ids) - 0.1 * ids[0] for ids in candidate_ids],
            dtype=torch.float64,
        )

    monkeypatch.setattr("alignment_ablation.scorer.sequence_scores", fake_sequence_scores)
    actual, _, _, timings = scorer._independent_terms(prepared, plan)

    expected = {A1: [], A2: [], A3: []}
    for support in supports:
        ids1 = [item.ids1 for item in support]
        ids2 = [item.ids2 for item in support]
        first1 = torch.log_softmax(logits1[0, 0].float(), -1)[[ids[0] for ids in ids1]].double()
        first2 = torch.log_softmax(logits2[0, 0].float(), -1)[[ids[0] for ids in ids2]].double()
        seq1 = fake_sequence_scores(model=model1, candidate_ids=ids1)
        seq2 = fake_sequence_scores(model=model2, candidate_ids=ids2)
        expected[A1].append(raw_distribution_term(first1, first2))
        expected[A2].append(raw_distribution_term(seq1, seq2))
        expected[A3].append(normalized_distribution_term(seq1, seq2)[0])

    for condition in (A1, A2, A3):
        assert actual[condition].tolist() == pytest.approx([
            float(torch.stack(expected[condition]).mean())
        ], abs=1e-12)
    assert set(("a1_first_token", "sequence_probability_shared", "a2_raw_reduction", "a3_normalization")) <= set(timings)


def test_a4_reuses_cached_probabilities_without_other_condition_work(monkeypatch):
    scorer = AlignmentAblationScorer.__new__(AlignmentAblationScorer)
    scorer.experiment = SimpleNamespace(
        timing_cuda_synchronize=False,
        detail_percent=0,
        backend="kv_branch",
        continuation_batch_size=4,
        conditions=(A4,),
    )
    scorer.config = SimpleNamespace(device="cpu")
    scorer.model1, scorer.model2 = object(), object()
    logits1 = torch.tensor([[[0.1, 0.4, 0.2, -0.1]]])
    logits2 = torch.tensor([[[0.3, -0.2, 0.5, 0.0]]])
    probs1, probs2 = torch.softmax(logits1, -1), torch.softmax(logits2, -1)
    prepared = PreparedSide(
        "text", SimpleNamespace(input_ids=torch.tensor([[1]])),
        SimpleNamespace(input_ids=torch.tensor([[1]])),
        logits1, logits2, probs1, probs2, None, None,
        [[1], [2]], [[1], [2]], 0,
    )
    support = (
        Candidate("a", (1,), (2,), True, True),
        Candidate("b", (2, 3), (0, 1), True, True),
    )
    position = PositionPlan(0, 0, 1, 2, ((1,),), ((2,),), (support,), 0)
    plan = SamplingPlan((position,), 511, "cached-plan")

    monkeypatch.setattr(
        "alignment_ablation.scorer.sequence_scores",
        lambda **_kwargs: pytest.fail("A4 must not compute sequence probabilities"),
    )
    monkeypatch.setattr(
        torch,
        "log_softmax",
        lambda *_args, **_kwargs: pytest.fail("A4 must not recompute full-vocabulary probabilities"),
    )

    actual, diagnostics, _, timings = scorer._independent_terms(prepared, plan)

    ids1 = torch.tensor([1, 2])
    ids2 = torch.tensor([2, 0])
    expected = raw_distribution_term(
        torch.log(probs1[0, 0, ids1]).double(),
        torch.log(probs2[0, 0, ids2]).double(),
    )
    a1_equivalent = raw_distribution_term(
        logits1[0, 0].log_softmax(-1)[ids1].double(),
        logits2[0, 0].log_softmax(-1)[ids2].double(),
    )
    assert set(actual) == {A4}
    assert actual[A4].tolist() == pytest.approx([float(expected)])
    assert float(actual[A4][0]) == pytest.approx(float(a1_equivalent), abs=1e-7)
    assert diagnostics["a4_mass_sum_m1"] == pytest.approx([float(probs1[0, 0, ids1].sum())])
    assert set(timings) == {"candidate_diagnostics", "a4_cached_first_token"}


def test_a4_vectorized_terms_match_loop_reference_with_fixed_tensor_creation(monkeypatch):
    logits1 = torch.tensor([
        [[0.1, 0.4, 0.2, -0.1]],
        [[0.3, 0.0, -0.2, 0.5]],
    ]).transpose(0, 1)
    logits2 = torch.tensor([
        [[0.3, -0.2, 0.5, 0.0]],
        [[-0.1, 0.6, 0.2, 0.4]],
    ]).transpose(0, 1)
    probs1, probs2 = torch.softmax(logits1, -1), torch.softmax(logits2, -1)
    prepared = PreparedSide(
        "text", SimpleNamespace(input_ids=torch.tensor([[1, 2]])),
        SimpleNamespace(input_ids=torch.tensor([[1, 2]])),
        logits1, logits2, probs1, probs2, None, None,
        [[1], [2], [3]], [[1], [2], [3]], 0,
    )
    supports1 = (
        (
            Candidate("a", (1,), (2,), True, True),
            Candidate("b", (2, 3), (0,), True, True),
        ),
        (Candidate("c", (3,), (1, 2), True, True),),
    )
    supports2 = (
        (
            Candidate("d", (0,), (3,), True, True),
            Candidate("e", (2,), (1,), True, True),
            Candidate("f", (3, 0), (2,), True, True),
        ),
        (
            Candidate("g", (1,), (0,), True, True),
            Candidate("h", (2,), (3, 1), True, True),
        ),
    )
    plan = SamplingPlan((
        PositionPlan(0, 0, 1, 2, ((1,), (2,)), ((2,), (1,)), supports1, 0),
        PositionPlan(1, 1, 2, 3, ((0,), (1,)), ((3,), (0,)), supports2, 0),
    ), 511, "vectorized-plan")
    work = []
    expected_by_position = [[], []]
    expected_mass1, expected_mass2 = [], []
    for position_index, position in enumerate(plan.positions):
        for repeat_index, support in enumerate(position.supports):
            ids1 = [item.ids1 for item in support]
            ids2 = [item.ids2 for item in support]
            work.append({
                "position": position_index, "repeat": repeat_index,
                "ids1": ids1, "ids2": ids2,
            })
            index1 = torch.tensor([ids[0] for ids in ids1])
            index2 = torch.tensor([ids[0] for ids in ids2])
            selected1 = probs1[0, position.row1, index1]
            selected2 = probs2[0, position.row2, index2]
            expected_by_position[position_index].append(
                raw_distribution_term(
                    torch.log(selected1).double(),
                    torch.log(selected2).double(),
                )
            )
            expected_mass1.append(float(selected1.sum()))
            expected_mass2.append(float(selected2.sum()))
    expected = torch.stack([
        torch.stack(values).mean() for values in expected_by_position
    ])

    original_tensor = torch.tensor
    tensor_calls = []

    def counted_tensor(*args, **kwargs):
        tensor_calls.append(1)
        return original_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", counted_tensor)
    actual, mass1, mass2 = AlignmentAblationScorer._a4_cached_terms(
        prepared, plan, work
    )

    assert len(tensor_calls) == 3
    assert actual.dtype == torch.float64
    assert actual.tolist() == pytest.approx(expected.tolist(), abs=1e-6)
    assert mass1 == pytest.approx(expected_mass1, abs=1e-7)
    assert mass2 == pytest.approx(expected_mass2, abs=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_a4_vectorized_terms_preserve_cuda_device():
    device = torch.device("cuda:0")
    probs1 = torch.tensor([[[0.1, 0.2, 0.3, 0.4]]], device=device)
    probs2 = torch.tensor([[[0.4, 0.3, 0.2, 0.1]]], device=device)
    prepared = PreparedSide(
        "text", SimpleNamespace(input_ids=torch.tensor([[1]], device=device)),
        SimpleNamespace(input_ids=torch.tensor([[1]], device=device)),
        torch.log(probs1), torch.log(probs2), probs1, probs2,
        None, None, [[1], [2]], [[1], [2]], 0,
    )
    support = (
        Candidate("a", (1,), (2,), True, True),
        Candidate("b", (3,), (0,), True, True),
    )
    plan = SamplingPlan(
        (PositionPlan(0, 0, 1, 2, ((1,),), ((2,),), (support,), 0),),
        511,
        "cuda-vectorized-plan",
    )
    work = [{
        "position": 0, "repeat": 0,
        "ids1": [item.ids1 for item in support],
        "ids2": [item.ids2 for item in support],
    }]

    actual, _, _ = AlignmentAblationScorer._a4_cached_terms(
        prepared, plan, work
    )

    assert actual.device == device
    assert actual.dtype == torch.float64


def test_score_side_with_only_a4_skips_a0_through_a3(monkeypatch):
    scorer = AlignmentAblationScorer.__new__(AlignmentAblationScorer)
    scorer.experiment = SimpleNamespace(
        timing_cuda_synchronize=False,
        detail_percent=0,
        backend="kv_branch",
        continuation_batch_size=4,
        conditions=(A4,),
        num_samples=1,
        time_samples=1,
    )
    scorer.config = SimpleNamespace(device="cpu")
    scorer.model1, scorer.model2 = object(), object()
    scorer.tokenizer1, scorer.tokenizer2 = object(), object()
    logits1 = torch.tensor([[[0.1, 0.4, 0.2, -0.1]]])
    logits2 = torch.tensor([[[0.3, -0.2, 0.5, 0.0]]])
    prepared = PreparedSide(
        "text", SimpleNamespace(input_ids=torch.tensor([[1]])),
        SimpleNamespace(input_ids=torch.tensor([[1]])),
        logits1, logits2, torch.softmax(logits1, -1), torch.softmax(logits2, -1),
        None, None, [[1], [2]], [[1], [2]], 0,
    )
    support = (
        Candidate("a", (1,), (2,), True, True),
        Candidate("b", (2, 3), (0, 1), True, True),
    )
    plan = SamplingPlan(
        (PositionPlan(0, 0, 1, 2, ((1,),), ((2,),), (support,), 0),),
        511,
        "a4-only-plan",
    )
    monkeypatch.setattr(scorer, "prepare", lambda *_args: prepared)
    monkeypatch.setattr(
        "alignment_ablation.scorer.build_sampling_plan",
        lambda **_kwargs: plan,
    )
    monkeypatch.setattr(
        scorer,
        "_a0_terms",
        lambda *_args: pytest.fail("A4-only scoring must not execute A0"),
    )
    monkeypatch.setattr(
        "alignment_ablation.scorer.sequence_scores",
        lambda **_kwargs: pytest.fail("A4-only scoring must not execute A2/A3"),
    )
    monkeypatch.setattr(
        torch,
        "log_softmax",
        lambda *_args, **_kwargs: pytest.fail("A4-only scoring must not execute A1"),
    )

    result = scorer.score_side("text", "prompt", 511)

    assert set(result["scores"]) == {A4}
    timings = result["diagnostics"]["timing_seconds"]
    assert "a4_cached_first_token" in timings
    assert not {"a0_alignment", "a1_first_token", "sequence_probability_shared"}.intersection(timings)
    assert set(result["diagnostics"]["condition_equivalent_seconds"]) == {A4}

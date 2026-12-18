"""Pure-function tests for the detection method scorings (no model loading)."""

from __future__ import annotations

import pytest

from procdetect.methods.binoculars import resolve_torch_dtype as binoculars_dtype
from procdetect.methods.detect_gpt import (
    apply_fills,
    detect_gpt_score,
    mask_text,
    npr_score,
)
from procdetect.methods.preference_divergence import (
    preference_divergence_scores,
    resolve_torch_dtype as pd_dtype,
)


def test_detect_gpt_score_is_zero_for_identical_perturbations():
    assert detect_gpt_score(-5.0, [-5.0, -5.0]) == pytest.approx(0.0)


def test_detect_gpt_score_positive_when_original_is_likelier():
    assert detect_gpt_score(-1.0, [-5.0, -6.0]) > 0.0


def test_npr_score_ratio_of_perturbed_to_original():
    # NPR is mean(perturbed log-rank) / original log-rank.
    assert npr_score(2.0, [4.0, 6.0]) == pytest.approx(2.5)


def test_npr_score_rejects_nonpositive_original():
    with pytest.raises(ValueError):
        npr_score(0.0, [1.0])


def test_mask_text_masks_requested_fraction():
    np = pytest.importorskip("numpy")
    text = " ".join("word" for _ in range(100))
    masked, n_masks = mask_text(text, pct=0.3, span_length=2, rng=np.random.default_rng(0))
    assert n_masks > 0
    assert "<extra_id_" in masked


def test_apply_fills_reinserts_tokens():
    masked = "a <extra_id_0> c"
    generated = "<extra_id_0> b <extra_id_1>"
    assert apply_fills(masked, generated, 1) == "a b c"


def test_apply_fills_rejects_missing_fill():
    assert apply_fills("a <extra_id_0> c", "", 1) == ""


def test_resolve_torch_dtype_aliases():
    torch = pytest.importorskip("torch")
    assert binoculars_dtype("float16") == torch.float16
    assert pd_dtype("bfloat16") == torch.bfloat16


def test_preference_divergence_scores_shape():
    torch = pytest.importorskip("torch")
    base_logits = torch.zeros(1, 4, 5)
    chat_logits = torch.zeros(1, 4, 5)
    input_ids = torch.zeros(1, 4, dtype=torch.long)
    attention_mask = torch.ones(1, 4, dtype=torch.long)
    scores, base_ll, chat_ll, deltas, mask = preference_divergence_scores(
        base_logits, chat_logits, input_ids, attention_mask
    )
    assert scores.shape == (1,)
    assert deltas.shape == (1, 3)
    assert mask.shape == (1, 3)


def test_preference_divergence_rejects_shape_mismatch():
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError):
        preference_divergence_scores(
            torch.zeros(1, 4, 5),
            torch.zeros(1, 4, 6),
            torch.zeros(1, 4, dtype=torch.long),
            torch.ones(1, 4, dtype=torch.long),
        )

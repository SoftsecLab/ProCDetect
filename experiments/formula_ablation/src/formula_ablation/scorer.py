"""New-only scorer for the isolated Formula formula extension."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from mechanism_ablation.core.revise import ReviseConfig, ReviseScorer

from .formulas import NEW_VARIANTS, correction_alpha


class FormulaExtensionScorer(ReviseScorer):
    """Reuse frozen alignment primitives while scoring only new variants."""

    def score_new_variants(self, prepared: Any, prompt: str, sampling_seed: int) -> tuple[dict[str, float], dict[str, Any]]:
        import torch

        prompt_input, input2 = self._format_prompt_and_text(prompt, prepared.text)
        with torch.inference_mode():
            probs2 = torch.nn.functional.softmax(self.model2(input2.input_ids).logits, dim=2)
        merged1 = prepared.merged_token_list1
        merged2 = prepared.merged_token_list2
        prompt_length = len(prompt_input["input_ids"][0])
        generator = torch.Generator(device=prepared.probs1.device)
        generator.manual_seed(sampling_seed % (2**63 - 1))
        cross_terms = self._sampled_cross_vocab_terms(prepared.probs1[0], probs2[0], merged1, merged2, prompt_length, generator)

        j = len(merged1[0])
        k = len(merged2[0]) + prompt_length
        amend = len(merged1) / len(prepared.input1["input_ids"][0])
        totals = {name: prepared.probs1.new_tensor(0.0) for name in NEW_VARIANTS}
        delta_ns: list[float] = []
        delta_ds: list[float] = []
        alphas = {name: [] for name in NEW_VARIANTS}
        logprob1_values: list[float] = []
        logprob2_values: list[float] = []

        for index, (tokens1, tokens2) in enumerate(zip(merged1[1:], merged2[1:])):
            logprob1 = prepared.probs1.new_tensor(0.0)
            logprob2 = prepared.probs1.new_tensor(0.0)
            for token in tokens1:
                logprob1 += torch.log(prepared.probs1[0][j - 1][token])
                j += 1
            for token in tokens2:
                logprob2 += torch.log(probs2[0][k - 1][token])
                k += 1
            delta_n = torch.abs(logprob1 - logprob2)
            delta_d = -cross_terms[index]
            if bool(torch.any(delta_d < 0).item()):
                raise ValueError("observed negative delta_d in sampled alignment")
            for name in NEW_VARIANTS:
                alpha = correction_alpha(delta_n, delta_d, name)
                totals[name] += (logprob1 * amend) / (-alpha)
                alphas[name].append(float(alpha.item()))
            delta_ns.append(float(delta_n.item()))
            delta_ds.append(float(delta_d.item()))
            logprob1_values.append(float(logprob1.item()))
            logprob2_values.append(float(logprob2.item()))

        count = len(merged1) - 1
        scores = {name: float((value / count).item()) for name, value in totals.items()}
        stats = {
            "delta_n": self._summary(delta_ns),
            "delta_d": self._summary(delta_ds),
            "alpha": {name: self._summary(values) for name, values in alphas.items()},
            "m2_prompt_conditioned_mean_logprob": float(sum(logprob2_values) / len(logprob2_values)),
            "prompt_conditioned_logprob_gap_to_m1": float(sum(logprob2_values) / len(logprob2_values) - sum(logprob1_values) / len(logprob1_values)),
            "nonfinite_count": int(sum(not torch.isfinite(torch.tensor(value)) for value in scores.values())),
            "normalization_mode": "none",
            "aligned_probability_renormalized": False,
        }
        return scores, stats


def build_scorer(config: dict[str, Any]) -> FormulaExtensionScorer:
    return FormulaExtensionScorer(
        ReviseConfig(
            model1_name=config["models"]["model1_name"],
            model2_name=config["models"]["model2_name"],
            device=config["models"].get("device", "cuda:0"),
            num_samples=int(config["sampling"]["num_samples"]),
            time_samples=int(config["sampling"]["time_samples"]),
            alignment_mode=config["scoring"].get("alignment", "cross_vocab"),
            model_paths=config["models"].get("model_paths", {}),
        )
    )

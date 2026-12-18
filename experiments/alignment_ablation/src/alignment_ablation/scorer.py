"""Condition-selective alignment scorer with shared probability reuse."""

from __future__ import annotations

import hashlib
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

from procdetect.methods.revise import (
    OPTIMIZED_CROSS_VOCAB_BACKEND,
    SAMPLED_CROSS_VOCAB,
    ReviseConfig,
    ReviseScorer,
)

from .conditions import A0, A1, A2, A3, A4, A5
from .config import ExperimentConfig
from .sampling import SamplingPlan, build_sampling_plan
from .sequence_probability import sequence_scores
from .strategies import normalized_distribution_term, raw_distribution_term
from .timing import TIMING_ATTRIBUTION, condition_equivalent_seconds


@dataclass
class PreparedSide:
    text: str
    input1: Any
    input2: Any
    logits1: Any
    logits2: Any
    probs1: Any
    probs2: Any
    cache1: Any
    cache2: Any
    merged1: list[list[int]]
    merged2: list[list[int]]
    prompt_length: int


def _finite(value: float, label: str) -> float:
    if not math.isfinite(value):
        raise FloatingPointError(f"non-finite {label}: {value}")
    return value


class AlignmentAblationScorer(ReviseScorer):
    def __init__(self, config: ExperimentConfig):
        self.experiment = config
        super().__init__(ReviseConfig(
            data_dir=config.release_dir,
            output_dir=config.result_dir,
            prompt_source=config.prompt_source,
            datasets=list(config.datasets), llms=list(config.llms),
            model1_name=config.model1_name, model2_name=config.model2_name,
            device=config.device, text_num=config.expected_records,
            num_samples=config.num_samples, time_samples=config.time_samples,
            denominator_mode=config.denominator_mode,
            token_alignment_mode=SAMPLED_CROSS_VOCAB,
            cross_vocab_backend=OPTIMIZED_CROSS_VOCAB_BACKEND,
            model_paths=config.model_paths,
        ))

    def _synchronize_for_timing(self) -> None:
        if not self.experiment.timing_cuda_synchronize:
            return
        import torch

        if torch.cuda.is_available() and str(self.config.device).startswith("cuda"):
            torch.cuda.synchronize(self.config.device)

    @contextmanager
    def _timed_phase(self, timings: dict[str, float], name: str):
        self._synchronize_for_timing()
        started = time.perf_counter()
        try:
            yield
        finally:
            self._synchronize_for_timing()
            timings[name] = time.perf_counter() - started

    def prepare(self, text: str, prompt: str) -> PreparedSide:
        import torch

        input1 = self.tokenizer1(
            text, return_tensors="pt", add_special_tokens=False
        ).to(self.config.device)
        prompt_input, input2 = self._format_prompt_and_text(prompt, text)
        with torch.inference_mode():
            output1 = self.model1(input1.input_ids, use_cache=True)
            output2 = self.model2(input2.input_ids, use_cache=True)
            logits1, logits2 = output1.logits, output2.logits
            # Keep the legacy main-path dtype/operation exactly for A0 equivalence.
            probs1 = torch.softmax(logits1, dim=-1)
            probs2 = torch.softmax(logits2, dim=-1)
        merged1, merged2 = self.token_merge(text)
        return PreparedSide(
            text, input1, input2, logits1, logits2, probs1, probs2,
            output1.past_key_values, output2.past_key_values,
            merged1, merged2, len(prompt_input.input_ids[0]),
        )

    def prepare_text_only_both(self, text: str) -> PreparedSide:
        """Prepare condition a5: both models use text-only input (no prompt)."""
        import torch

        input1 = self.tokenizer1(
            text, return_tensors="pt", add_special_tokens=False
        ).to(self.config.device)
        input2 = self.tokenizer2(
            text, return_tensors="pt", add_special_tokens=False
        ).to(self.config.device)
        with torch.inference_mode():
            output1 = self.model1(input1.input_ids, use_cache=True)
            output2 = self.model2(input2.input_ids, use_cache=True)
            logits1, logits2 = output1.logits, output2.logits
            probs1 = torch.softmax(logits1, dim=-1)
            probs2 = torch.softmax(logits2, dim=-1)
        merged1, merged2 = self.token_merge(text)
        return PreparedSide(
            text, input1, input2, logits1, logits2, probs1, probs2,
            output1.past_key_values, output2.past_key_values,
            merged1, merged2, 0,
        )

    def prepare_with_prompt(self, text: str, prompt: str) -> PreparedSide:
        """Prepare Model 1 text-only and Model 2 prompt-conditioned inputs."""
        return self.prepare(text, prompt)

    @staticmethod
    def _plan_for_prepared(plan, prepared: PreparedSide):
        """Move the shared text-token plan to a prompt-conditioned Model 2 prefix.

        Candidate surfaces and token IDs are intentionally inherited from the
        text-only plan. Only Model 2's row indices move because the prompt adds
        a prefix; this keeps candidate support and sampling randomness paired.
        """
        if len(plan.positions) != len(prepared.merged1) - 1:
            raise ValueError("shared sampling plan and prepared text have different lengths")
        prompt_rows = []
        j = len(prepared.merged2[0]) + prepared.prompt_length
        for tokens in prepared.merged2[1:]:
            prompt_rows.append(j - 1)
            j += len(tokens)
        positions = tuple(
            replace(position, row2=prompt_rows[index])
            for index, position in enumerate(plan.positions)
        )
        # Keep the digest of the sampled support/seed.  The prompt-conditioned
        # plan only changes model-2 row offsets; it must remain paired with the
        # exact same candidate draws as the text-only condition.
        return SamplingPlan(positions, plan.seed, plan.digest)

    def _shared_plan(self, prepared: PreparedSide, sampling_seed: int):
        return build_sampling_plan(
            probs1=prepared.probs1[0], probs2=prepared.probs2[0],
            merged1=prepared.merged1, merged2=prepared.merged2,
            prompt_length=prepared.prompt_length,
            tokenizer1=self.tokenizer1, tokenizer2=self.tokenizer2,
            num_samples=self.experiment.num_samples,
            time_samples=self.experiment.time_samples, seed=sampling_seed,
        )

    @staticmethod
    def _target_logprobs(prepared: PreparedSide):
        import torch
        log_probs1 = torch.log(prepared.probs1[0])
        log_probs2 = torch.log(prepared.probs2[0])
        values1, values2 = [], []
        j = len(prepared.merged1[0])
        k = len(prepared.merged2[0]) + prepared.prompt_length
        for tokens1, tokens2 in zip(prepared.merged1[1:], prepared.merged2[1:]):
            value1 = sum(
                (log_probs1[j + offset - 1, token] for offset, token in enumerate(tokens1)),
                start=torch.zeros((), dtype=log_probs1.dtype, device=log_probs1.device),
            )
            value2 = sum(
                (log_probs2[k + offset - 1, token] for offset, token in enumerate(tokens2)),
                start=torch.zeros((), dtype=log_probs2.dtype, device=log_probs2.device),
            )
            values1.append(value1); values2.append(value2)
            j += len(tokens1); k += len(tokens2)
        return float(torch.stack(values1).mean()), float(torch.stack(values2).mean())

    def _divergence_terms(self, prepared: PreparedSide, plan: SamplingPlan):
        """Return explicit per-position Δ_D values for the shared support."""
        terms, diagnostics, details, _ = self._independent_terms(
            prepared, plan, selected_conditions=(A1,)
        )
        values = terms[A1]
        return [float(-value) for value in values], diagnostics, details

    def score_divergence_conditions(
        self, text: str, reference_prompt: str, reconstructed_prompt: str,
        sampling_seed: int,
    ) -> dict[str, Any]:
        """Score C1/C2/C3 with one shared text-only sampling plan."""
        if not text or not text.strip():
            raise ValueError("divergence text must be non-empty")
        if not reference_prompt or not reference_prompt.strip():
            raise ValueError("reference prompt must be non-empty")
        if not reconstructed_prompt or not reconstructed_prompt.strip():
            raise ValueError("reconstructed prompt must be non-empty")
        text_only = self.prepare_text_only_both(text)
        reference = self.prepare_with_prompt(text, reference_prompt)
        reconstructed = self.prepare_with_prompt(text, reconstructed_prompt)
        base_plan = self._shared_plan(text_only, sampling_seed)
        plans = {
            "text_only": base_plan,
            "reference_prompt": self._plan_for_prepared(base_plan, reference),
            "reconstructed_prompt": self._plan_for_prepared(base_plan, reconstructed),
        }
        outputs = {}
        for name, prepared in (
            ("text_only", text_only),
            ("reference_prompt", reference),
            ("reconstructed_prompt", reconstructed),
        ):
            values, diagnostics, details = self._divergence_terms(prepared, plans[name])
            logprob1, logprob2 = self._target_logprobs(prepared)
            outputs[name] = {
                "delta_d_values": values,
                "delta_d_mean": sum(values) / len(values),
                "delta_d_std": (
                    float(__import__("statistics").stdev(values)) if len(values) > 1 else 0.0
                ),
                "num_scored_positions": len(values),
                "target_logprob_model1": logprob1,
                "target_logprob_model2": logprob2,
                "diagnostics": diagnostics,
                "position_details": details,
                "sampling_plan_hash": base_plan.digest,
            }
        return {
            "conditions": outputs,
            "sampling_plan_hash": base_plan.digest,
            "sampling_seed": sampling_seed,
            "aligned_group_count": len(base_plan.positions),
        }

    def _a0_terms(self, prepared: PreparedSide, plan: SamplingPlan):
        import torch

        sampled1 = [[list(ids) for ids in position.sampled1] for position in plan.positions]
        sampled2 = [[list(ids) for ids in position.sampled2] for position in plan.positions]
        all1 = [token for position in sampled1 for repeat in position for token in repeat]
        all2 = [token for position in sampled2 for repeat in position for token in repeat]
        self._ensure_projection_cache(1, all1)
        self._ensure_projection_cache(2, all2)
        alignment = self._build_alignment_plan(
            sampled1, sampled2,
            [position.row1 for position in plan.positions],
            [position.row2 for position in plan.positions],
        )
        aligned1, aligned2, indices = self._execute_alignment_plan(
            alignment, prepared.probs1[0], prepared.probs2[0]
        )
        terms = torch.zeros(
            len(plan.positions) * self.experiment.time_samples,
            dtype=prepared.probs1.dtype, device=prepared.probs1.device,
        )
        if indices.numel():
            terms.scatter_add_(0, indices, aligned1 * torch.log(aligned2))
        affected = len(set(alignment.correction1.output_indices)) + len(
            set(alignment.correction2.output_indices)
        )
        projected = len(alignment.model1_ids) + len(alignment.model2_ids)
        diagnostics = {
            "redistributed_candidate_count": affected,
            "projected_candidate_count": projected,
            "redistributed_candidate_ratio": affected / max(1, projected),
        }
        return (
            terms.reshape(len(plan.positions), self.experiment.time_samples).mean(dim=1),
            diagnostics,
        )

    @staticmethod
    def _a4_cached_terms(prepared: PreparedSide, plan: SamplingPlan, work):
        """Evaluate every cached first-token support in one batched reduction."""
        import torch

        rows1: list[int] = []
        rows2: list[int] = []
        first_ids1: list[int] = []
        first_ids2: list[int] = []
        support_groups: list[int] = []
        for group, item in enumerate(work):
            position = plan.positions[item["position"]]
            count = len(item["ids1"])
            if count != len(item["ids2"]):
                raise ValueError("A4 support token vectors must have equal lengths")
            rows1.extend([position.row1] * count)
            rows2.extend([position.row2] * count)
            first_ids1.extend(ids[0] for ids in item["ids1"])
            first_ids2.extend(ids[0] for ids in item["ids2"])
            support_groups.extend([group] * count)
        if not work or not first_ids1:
            raise ValueError("A4 requires at least one non-empty sampled support")

        device = prepared.probs1.device
        index1 = torch.tensor(
            [rows1, first_ids1], dtype=torch.long, device=device
        )
        index2 = torch.tensor(
            [rows2, first_ids2], dtype=torch.long, device=device
        )
        groups = torch.tensor(support_groups, dtype=torch.long, device=device)
        probs1_first = prepared.probs1[0, index1[0], index1[1]]
        probs2_first = prepared.probs2[0, index2[0], index2[1]]

        support_terms = torch.zeros(
            len(work), dtype=torch.float64, device=device
        )
        support_terms.scatter_add_(
            0,
            groups,
            probs1_first.double() * torch.log(probs2_first).double(),
        )
        mass1 = torch.zeros(
            len(work), dtype=probs1_first.dtype, device=device
        )
        mass2 = torch.zeros(
            len(work), dtype=probs2_first.dtype, device=device
        )
        mass1.scatter_add_(0, groups, probs1_first)
        mass2.scatter_add_(0, groups, probs2_first)

        repeat_counts = {len(position.supports) for position in plan.positions}
        if len(repeat_counts) != 1:
            raise ValueError("A4 requires a uniform repeat count across positions")
        repeats = repeat_counts.pop()
        if len(work) != len(plan.positions) * repeats:
            raise ValueError("A4 flattened support count does not match SamplingPlan")
        position_terms = support_terms.reshape(len(plan.positions), repeats).mean(dim=1)
        mass_values = torch.stack((mass1, mass2)).detach().cpu().tolist()
        return position_terms, mass_values[0], mass_values[1]

    def _independent_terms(self, prepared: PreparedSide, plan: SamplingPlan, selected_conditions=None):
        import torch

        selected = tuple(
            condition
            for condition in (selected_conditions or self.experiment.conditions)
            if condition in {A1, A2, A3, A4, A5}
        )
        terms = {condition: [] for condition in selected}
        diagnostics = {
            "candidate_count": 0, "multi_subtoken_m1": 0, "multi_subtoken_m2": 0,
            "roundtrip_mismatch_m1": 0, "roundtrip_mismatch_m2": 0,
            "first_token_collisions_m1": 0, "first_token_collisions_m2": 0,
            "empty_candidates": 0, "a1_mass_sum_m1": [], "a1_mass_sum_m2": [],
            "a4_mass_sum_m1": [], "a4_mass_sum_m2": [],
            "a2_mass_sum_m1": [], "a2_mass_sum_m2": [],
            "a3_normalization_residual_m1": [], "a3_normalization_residual_m2": [],
            "a5_mass_sum_m1": [], "a5_mass_sum_m2": [],
            "extra_continuation_tokens_m1": 0, "extra_continuation_tokens_m2": 0,
        }
        details, work = [], []
        phase_timing: dict[str, float] = {}
        by_position = [
            {
                condition: [None] * len(position.supports)
                for condition in selected
            }
            for position in plan.positions
        ]
        materialize_started = time.perf_counter()
        for position_index, position in enumerate(plan.positions):
            diagnostics["empty_candidates"] += position.empty_candidates
            for repeat_index, support in enumerate(position.supports):
                ids1 = [item.ids1 for item in support]
                ids2 = [item.ids2 for item in support]
                diagnostics["candidate_count"] += len(support)
                diagnostics["multi_subtoken_m1"] += sum(len(ids) > 1 for ids in ids1)
                diagnostics["multi_subtoken_m2"] += sum(len(ids) > 1 for ids in ids2)
                diagnostics["roundtrip_mismatch_m1"] += sum(not item.roundtrip1 for item in support)
                diagnostics["roundtrip_mismatch_m2"] += sum(not item.roundtrip2 for item in support)
                diagnostics["first_token_collisions_m1"] += len(ids1) - len({ids[0] for ids in ids1})
                diagnostics["first_token_collisions_m2"] += len(ids2) - len({ids[0] for ids in ids2})
                diagnostics["extra_continuation_tokens_m1"] += sum(len(ids) - 1 for ids in ids1)
                diagnostics["extra_continuation_tokens_m2"] += sum(len(ids) - 1 for ids in ids2)
                work.append({
                    "position": position_index,
                    "repeat": repeat_index,
                    "ids1": ids1,
                    "ids2": ids2,
                })
                detail_key = f"{plan.digest}:{position_index}:{repeat_index}"
                if int(hashlib.sha256(detail_key.encode()).hexdigest()[:8], 16) % 100 < self.experiment.detail_percent:
                    details.append({
                        "position": position_index, "repeat": repeat_index,
                        "surfaces": [item.surface for item in support],
                        "ids1": [list(x) for x in ids1], "ids2": [list(x) for x in ids2],
                    })
        phase_timing["candidate_diagnostics"] = time.perf_counter() - materialize_started

        if A1 in selected:
            with self._timed_phase(phase_timing, "a1_first_token"):
                for item in work:
                    position = plan.positions[item["position"]]
                    ids1, ids2 = item["ids1"], item["ids2"]
                    log1_first = torch.log_softmax(
                        prepared.logits1[0, position.row1].float(), dim=-1
                    )[torch.tensor([ids[0] for ids in ids1], device=prepared.logits1.device)].double()
                    log2_first = torch.log_softmax(
                        prepared.logits2[0, position.row2].float(), dim=-1
                    )[torch.tensor([ids[0] for ids in ids2], device=prepared.logits2.device)].double()
                    a1_mass1, a1_mass2 = torch.exp(log1_first).sum(), torch.exp(log2_first).sum()
                    by_position[item["position"]][A1][item["repeat"]] = raw_distribution_term(
                        log1_first, log2_first
                    )
                    diagnostics["a1_mass_sum_m1"].append(float(a1_mass1))
                    diagnostics["a1_mass_sum_m2"].append(float(a1_mass2))

        # Condition a5 uses the same logic as a1 (first token, raw distribution term)
        if A5 in selected:
            with self._timed_phase(phase_timing, "a5_first_token"):
                for item in work:
                    position = plan.positions[item["position"]]
                    ids1, ids2 = item["ids1"], item["ids2"]
                    log1_first = torch.log_softmax(
                        prepared.logits1[0, position.row1].float(), dim=-1
                    )[torch.tensor([ids[0] for ids in ids1], device=prepared.logits1.device)].double()
                    log2_first = torch.log_softmax(
                        prepared.logits2[0, position.row2].float(), dim=-1
                    )[torch.tensor([ids[0] for ids in ids2], device=prepared.logits2.device)].double()
                    a5_mass1, a5_mass2 = torch.exp(log1_first).sum(), torch.exp(log2_first).sum()
                    by_position[item["position"]][A5][item["repeat"]] = raw_distribution_term(
                        log1_first, log2_first
                    )
                    diagnostics["a5_mass_sum_m1"].append(float(a5_mass1))
                    diagnostics["a5_mass_sum_m2"].append(float(a5_mass2))

        a4_terms = None
        if A4 in selected:
            with self._timed_phase(phase_timing, "a4_cached_first_token"):
                a4_terms, mass1, mass2 = self._a4_cached_terms(
                    prepared, plan, work
                )
                diagnostics["a4_mass_sum_m1"].extend(mass1)
                diagnostics["a4_mass_sum_m2"].extend(mass2)

        if A2 in selected or A3 in selected:
            with self._timed_phase(phase_timing, "sequence_probability_shared"):
                for item in work:
                    position = plan.positions[item["position"]]
                    item["log1_sequence"] = sequence_scores(
                        backend=self.experiment.backend, model=self.model1,
                        input_ids=prepared.input1.input_ids, main_logits=prepared.logits1,
                        cache=prepared.cache1, candidate_ids=item["ids1"], row=position.row1,
                        batch_size=self.experiment.continuation_batch_size,
                    )
                    item["log2_sequence"] = sequence_scores(
                        backend=self.experiment.backend, model=self.model2,
                        input_ids=prepared.input2.input_ids, main_logits=prepared.logits2,
                        cache=prepared.cache2, candidate_ids=item["ids2"], row=position.row2,
                        batch_size=self.experiment.continuation_batch_size,
                    )

        if A2 in selected:
            with self._timed_phase(phase_timing, "a2_raw_reduction"):
                for item in work:
                    log1_sequence = item["log1_sequence"]
                    log2_sequence = item["log2_sequence"]
                    a2_mass1, a2_mass2 = torch.exp(log1_sequence).sum(), torch.exp(log2_sequence).sum()
                    by_position[item["position"]][A2][item["repeat"]] = raw_distribution_term(
                        log1_sequence, log2_sequence
                    )
                    diagnostics["a2_mass_sum_m1"].append(float(a2_mass1))
                    diagnostics["a2_mass_sum_m2"].append(float(a2_mass2))

        if A3 in selected:
            with self._timed_phase(phase_timing, "a3_normalization"):
                for item in work:
                    a3_value, normalized1, normalized2 = normalized_distribution_term(
                        item["log1_sequence"], item["log2_sequence"]
                    )
                    by_position[item["position"]][A3][item["repeat"]] = a3_value
                    diagnostics["a3_normalization_residual_m1"].append(abs(float(torch.exp(normalized1).sum()) - 1.0))
                    diagnostics["a3_normalization_residual_m2"].append(abs(float(torch.exp(normalized2).sum()) - 1.0))

        for position_values in by_position:
            for condition in selected:
                if condition == A4:
                    continue
                terms[condition].append(torch.stack(position_values[condition]).mean())
        output = {
            key: torch.stack(value)
            for key, value in terms.items()
            if key != A4
        }
        if a4_terms is not None:
            output[A4] = a4_terms
        return (
            output,
            diagnostics,
            details,
            phase_timing,
        )

    @staticmethod
    def _summarize_diagnostics(raw: dict[str, Any]) -> dict[str, Any]:
        count = max(1, int(raw["candidate_count"]))
        output = {
            "candidate_count": raw["candidate_count"],
            "empty_candidate_count": raw["empty_candidates"],
            "multi_subtoken_ratio_m1": raw["multi_subtoken_m1"] / count,
            "multi_subtoken_ratio_m2": raw["multi_subtoken_m2"] / count,
            "roundtrip_mismatch_ratio_m1": raw["roundtrip_mismatch_m1"] / count,
            "roundtrip_mismatch_ratio_m2": raw["roundtrip_mismatch_m2"] / count,
            "first_token_collision_ratio_m1": raw["first_token_collisions_m1"] / count,
            "first_token_collision_ratio_m2": raw["first_token_collisions_m2"] / count,
            "extra_continuation_tokens_m1": raw["extra_continuation_tokens_m1"],
            "extra_continuation_tokens_m2": raw["extra_continuation_tokens_m2"],
        }
        for key in (
            "a1_mass_sum_m1", "a1_mass_sum_m2", "a4_mass_sum_m1", "a4_mass_sum_m2",
            "a2_mass_sum_m1", "a2_mass_sum_m2",
            "a3_normalization_residual_m1", "a3_normalization_residual_m2",
            "a5_mass_sum_m1", "a5_mass_sum_m2",
        ):
            values = raw[key]
            if not values:
                continue
            output[f"mean_{key}"] = sum(values) / len(values)
            output[f"max_{key}"] = max(values)
        return output

    def score_side(self, text: str, prompt: str, sampling_seed: int) -> dict[str, Any]:
        import torch

        if torch.cuda.is_available() and str(self.config.device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(self.config.device)
        phase_timing: dict[str, float] = {}
        self._synchronize_for_timing()
        joint_started = time.perf_counter()
        with self._timed_phase(phase_timing, "prepare"):
            # Use text-only preparation for condition a5
            if A5 in self.experiment.conditions:
                prepared = self.prepare_text_only_both(text)
            else:
                prepared = self.prepare(text, prompt)
        with self._timed_phase(phase_timing, "sampling_plan"):
            plan = build_sampling_plan(
                probs1=prepared.probs1[0], probs2=prepared.probs2[0],
                merged1=prepared.merged1, merged2=prepared.merged2,
                prompt_length=prepared.prompt_length,
                tokenizer1=self.tokenizer1, tokenizer2=self.tokenizer2,
                num_samples=self.experiment.num_samples,
                time_samples=self.experiment.time_samples, seed=sampling_seed,
            )
        cross_terms = {}
        a0_diagnostics = {}
        if A0 in self.experiment.conditions:
            with self._timed_phase(phase_timing, "a0_alignment"):
                a0, a0_diagnostics = self._a0_terms(prepared, plan)
            cross_terms[A0] = a0
        independent_conditions = {A1, A2, A3, A4, A5}.intersection(
            self.experiment.conditions
        )
        diagnostic_raw = None
        details = []
        if independent_conditions:
            independent, diagnostic_raw, details, independent_timing = self._independent_terms(
                prepared, plan
            )
            phase_timing.update(independent_timing)
            cross_terms.update(independent)
        cross_terms = {
            condition: cross_terms[condition]
            for condition in self.experiment.conditions
        }
        score_device = prepared.probs1.device
        actual_logprobs = []
        with self._timed_phase(phase_timing, "actual_token_logprob"):
            # The actual-text log-probabilities deliberately retain the legacy path.
            log_probs1 = torch.log(prepared.probs1[0])
            log_probs2 = torch.log(prepared.probs2[0])
            amend = len(prepared.merged1) / len(prepared.input1.input_ids[0])
            j = len(prepared.merged1[0])
            k = len(prepared.merged2[0]) + prepared.prompt_length
            for tokens1, tokens2 in zip(prepared.merged1[1:], prepared.merged2[1:]):
                logprob1 = sum((log_probs1[j + offset - 1, token] for offset, token in enumerate(tokens1)), start=torch.zeros((), dtype=log_probs1.dtype, device=score_device))
                logprob2 = sum((log_probs2[k + offset - 1, token] for offset, token in enumerate(tokens2)), start=torch.zeros((), dtype=log_probs2.dtype, device=score_device))
                actual_logprobs.append((logprob1, logprob2))
                j += len(tokens1)
                k += len(tokens2)

        scores = {}
        divisor = len(prepared.merged1) - 1
        for condition, values in cross_terms.items():
            aggregate_key = f"aggregate_{condition}"
            with self._timed_phase(phase_timing, aggregate_key):
                revised = torch.zeros(
                    (), dtype=values.dtype if condition == A0 else torch.float64,
                    device=score_device,
                )
                for index, (logprob1, logprob2) in enumerate(actual_logprobs):
                    denominator = torch.log(-values[index] * torch.abs(logprob1 - logprob2) + 1) + 1
                    revised += (logprob1 * amend) / (-denominator)
                scores[condition] = _finite(float(revised / divisor), condition)
        diagnostics = (
            self._summarize_diagnostics(diagnostic_raw)
            if diagnostic_raw is not None else {}
        )
        diagnostics.update(a0_diagnostics)
        diagnostics["distribution_term_ranges"] = {
            condition: {
                "min": _finite(float((-values).min()), f"{condition} distribution min"),
                "max": _finite(float((-values).max()), f"{condition} distribution max"),
            }
            for condition, values in cross_terms.items()
        }
        self._synchronize_for_timing()
        joint_score_total = time.perf_counter() - joint_started
        condition_equivalent = condition_equivalent_seconds(phase_timing)
        compatibility_aliases = {
            A0: ("a0_alignment",),
            A1: ("a1_first_token",),
            A2: ("sequence_probability_shared", "a2_raw_reduction"),
            A3: ("sequence_probability_shared", "a3_normalization"),
            A4: ("a4_cached_first_token",),
        }
        phase_timing.update({
            "joint_score_total": joint_score_total,
            # Compatibility aliases used by reports from the existing profiles.
            "sampling": phase_timing["sampling_plan"],
            "independent_shared_total": sum(
                value for name, value in phase_timing.items()
                if name in {
                    "candidate_diagnostics", "a1_first_token", "a4_cached_first_token",
                    "sequence_probability_shared", "a2_raw_reduction", "a3_normalization",
                }
            ),
            "total": joint_score_total,
        })
        phase_timing.update({
            condition: sum(phase_timing[name] for name in compatibility_aliases[condition])
            for condition in self.experiment.conditions
        })
        diagnostics.update({
            "aligned_group_count": len(plan.positions), "sampling_plan_hash": plan.digest,
            "timing_seconds": phase_timing,
            "condition_equivalent_seconds": condition_equivalent,
            "timing_attribution": TIMING_ATTRIBUTION,
            "timing_cuda_synchronized": self.experiment.timing_cuda_synchronize,
            "peak_gpu_memory_bytes": (
                int(torch.cuda.max_memory_allocated(self.config.device))
                if torch.cuda.is_available() and str(self.config.device).startswith("cuda") else 0
            ),
        })
        return {"scores": scores, "diagnostics": diagnostics, "position_details": details}

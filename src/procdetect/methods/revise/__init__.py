"""ProCDetect / Revise scoring method.

The default settings implement the main cross-vocabulary Revise calculation, and
ablation variants are exposed through descriptive mode names.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from procdetect.data import dump_json, load_dataset_with_prompts
from procdetect.evaluation.metrics import get_metrics
from procdetect.utils.models import ModelRegistry, load_causal_lm, load_tokenizer

LOGGER = logging.getLogger(__name__)

MAIN_DENOMINATOR = "cross_entropy_log_abs_difference"
DENOMINATOR_WITHOUT_LOGPROB_DIFFERENCE = "cross_entropy_log_only"
DENOMINATOR_WITHOUT_CROSS_ENTROPY = "log_abs_difference_only"
DENOMINATOR_SQRT = "cross_entropy_sqrt_abs_difference"
SAMPLED_CROSS_VOCAB = "sampled_cross_vocab"
SAME_VOCAB = "same_vocab"
LEGACY_CROSS_VOCAB_BACKEND = "legacy"
OPTIMIZED_CROSS_VOCAB_BACKEND = "optimized"
SUPPORTED_CROSS_VOCAB_BACKENDS = {
    LEGACY_CROSS_VOCAB_BACKEND,
    OPTIMIZED_CROSS_VOCAB_BACKEND,
}


@dataclass
class ReviseConfig:
    data_dir: Path
    output_dir: Path
    prompt_source: str
    datasets: list[str]
    llms: list[str]
    model1_name: str
    model2_name: str
    device: str = "cuda:0"
    text_num: int = 200
    num_samples: int = 10
    time_samples: int = 3
    seed: int = 511
    denominator_mode: str = MAIN_DENOMINATOR
    token_alignment_mode: str = SAMPLED_CROSS_VOCAB
    model_paths: dict[str, str] | None = None
    cross_vocab_backend: str = LEGACY_CROSS_VOCAB_BACKEND

    def __post_init__(self) -> None:
        if self.cross_vocab_backend not in SUPPORTED_CROSS_VOCAB_BACKENDS:
            supported = ", ".join(sorted(SUPPORTED_CROSS_VOCAB_BACKENDS))
            raise ValueError(
                "cross_vocab_backend must be one of "
                f"{supported}, got {self.cross_vocab_backend!r}"
            )


@dataclass(frozen=True)
class _TokenProjection:
    token: str
    target_id: int | None
    source_token: str | None
    roundtrip_id: int | None


@dataclass
class _CorrectionPlan:
    output_indices: list[int]
    numerator_ids: list[int]
    denominator_ids: list[int]
    denominator_rows: list[int]
    denominator_groups: list[int]
    correction_groups: list[int]
    rows: list[int]


@dataclass
class _AlignmentPlan:
    model1_ids: list[int]
    model2_ids: list[int]
    model1_rows: list[int]
    model2_rows: list[int]
    sample_indices: list[int]
    correction1: _CorrectionPlan
    correction2: _CorrectionPlan
    num_positions: int
    time_samples: int


class ReviseScorer:
    def __init__(self, config: ReviseConfig):
        self.config = config
        self.registry = ModelRegistry.from_mapping(config.model_paths)
        self.model1 = load_causal_lm(config.model1_name, device=config.device, registry=self.registry)
        self.model2 = load_causal_lm(config.model2_name, device=config.device, registry=self.registry)
        self.tokenizer1 = load_tokenizer(config.model1_name, registry=self.registry)
        self.tokenizer2 = load_tokenizer(config.model2_name, registry=self.registry)
        self._projection_cache1: dict[int, _TokenProjection] = {}
        self._projection_cache2: dict[int, _TokenProjection] = {}

    def token_merge(self, text: str):
        token_str_list1 = self.tokenizer1.tokenize(text)
        token_str_list2 = self.tokenizer2.tokenize(text)
        str_list1 = [[token] for token in token_str_list1]
        str_list2 = [[token] for token in token_str_list2]
        token_list1 = [[token] for token in self.tokenizer1.convert_tokens_to_ids(token_str_list1)]
        token_list2 = [[token] for token in self.tokenizer2.convert_tokens_to_ids(token_str_list2)]
        merged_token_list1 = []
        merged_token_list2 = []
        i = 0
        j = 0
        while i < len(str_list1) and j < len(str_list2):
            str1 = str_list1[i][0]
            str2 = str_list2[j][0]
            tmp1 = token_list1[i]
            tmp2 = token_list2[j]
            while str1 != str2:
                if str2 in str1:
                    tmp2 += token_list2[j + 1]
                    j += 1
                    str2 += str_list2[j][0]
                elif str1 in str2:
                    tmp1 += token_list1[i + 1]
                    i += 1
                    str1 += str_list1[i][0]
                else:
                    i += 1
                    j += 1
                    if (
                        str_list1[i][0] in str_list2[j][0]
                        or str_list2[j][0] in str_list1[i][0]
                    ):
                        break
                    if (
                        str_list1[i + 1][0] in str_list2[j][0]
                        or str_list2[j][0] in str_list1[i + 1][0]
                    ):
                        tmp1 += token_list1[i]
                        j -= 1
                        break
                    if (
                        str_list1[i][0] in str_list2[j + 1][0]
                        or str_list2[j + 1][0] in str_list1[i][0]
                    ):
                        tmp2 += token_list2[j]
                        i -= 1
                        break
            i += 1
            j += 1
            merged_token_list1.append(tmp1)
            merged_token_list2.append(tmp2)
        return merged_token_list1, merged_token_list2

    def token_sampling(self, prob):
        import torch

        expanded_tensor = prob.expand(self.config.time_samples, -1)
        return torch.multinomial(expanded_tensor, self.config.num_samples)

    def _projection_state(self, direction: int):
        if not hasattr(self, "_projection_cache1"):
            self._projection_cache1 = {}
            self._projection_cache2 = {}
        if direction == 1:
            return self._projection_cache1, self.tokenizer1, self.tokenizer2
        if direction == 2:
            return self._projection_cache2, self.tokenizer2, self.tokenizer1
        raise ValueError(f"unsupported projection direction: {direction}")

    @staticmethod
    def _input_id_lists(encoding) -> list[list[int]]:
        input_ids = encoding["input_ids"]
        if input_ids and isinstance(input_ids[0], int):
            return [input_ids]
        return input_ids

    def _ensure_projection_cache(self, direction: int, token_ids: list[int]) -> None:
        cache, source_tokenizer, target_tokenizer = self._projection_state(direction)
        missing_ids = list(dict.fromkeys(token_id for token_id in token_ids if token_id not in cache))
        if not missing_ids:
            return

        tokens = source_tokenizer.batch_decode(missing_ids, skip_special_tokens=True)
        nonempty = [(token_id, token) for token_id, token in zip(missing_ids, tokens) if token]
        for token_id, token in zip(missing_ids, tokens):
            if not token:
                cache[token_id] = _TokenProjection("", None, None, None)
        if not nonempty:
            return

        target_encodings = self._input_id_lists(
            target_tokenizer(
                [token for _, token in nonempty],
                add_special_tokens=False,
            )
        )
        target_ids = [ids[0] if ids else None for ids in target_encodings]
        mapped = [
            (token_id, token, target_id)
            for (token_id, token), target_id in zip(nonempty, target_ids)
            if target_id is not None
        ]
        for (token_id, token), target_id in zip(nonempty, target_ids):
            if target_id is None:
                cache[token_id] = _TokenProjection(token, None, None, None)
        if not mapped:
            return

        source_tokens = target_tokenizer.batch_decode(
            [target_id for _, _, target_id in mapped],
            skip_special_tokens=False,
        )
        mismatches = [
            (token_id, token, target_id, source_token)
            for (token_id, token, target_id), source_token in zip(mapped, source_tokens)
            if source_token != token
        ]
        roundtrip_ids: dict[int, int] = {}
        if mismatches:
            roundtrip_encodings = self._input_id_lists(
                source_tokenizer(
                    [source_token for _, _, _, source_token in mismatches],
                    add_special_tokens=False,
                )
            )
            for (token_id, _, _, _), ids in zip(mismatches, roundtrip_encodings):
                if not ids:
                    raise IndexError("round-trip tokenization returned no token IDs")
                roundtrip_ids[token_id] = ids[0]

        for (token_id, token, target_id), source_token in zip(mapped, source_tokens):
            if source_token == token:
                cache[token_id] = _TokenProjection(token, target_id, source_token, None)
            else:
                cache[token_id] = _TokenProjection(
                    token,
                    target_id,
                    source_token,
                    roundtrip_ids[token_id],
                )

    @staticmethod
    def _empty_correction_plan() -> _CorrectionPlan:
        return _CorrectionPlan([], [], [], [], [], [], [])

    @staticmethod
    def _append_correction_group(
        plan: _CorrectionPlan,
        *,
        output_lookup: dict[str, int],
        values: dict[str, int],
        row: int,
    ) -> None:
        matched_values = [
            (token, token_id)
            for token, token_id in values.items()
            if token in output_lookup
        ]
        if not matched_values:
            return
        group = max(plan.denominator_groups, default=-1) + 1
        for token_id in values.values():
            plan.denominator_ids.append(token_id)
            plan.denominator_rows.append(row)
            plan.denominator_groups.append(group)
        for token, token_id in matched_values:
            plan.output_indices.append(output_lookup[token])
            plan.numerator_ids.append(token_id)
            plan.correction_groups.append(group)
            plan.rows.append(row)

    def _build_alignment_plan(
        self,
        sampled_ids1: list[list[list[int]]],
        sampled_ids2: list[list[list[int]]],
        rows1: list[int],
        rows2: list[int],
    ) -> _AlignmentPlan:
        model1_ids: list[int] = []
        model2_ids: list[int] = []
        model1_rows: list[int] = []
        model2_rows: list[int] = []
        sample_indices: list[int] = []
        correction1 = self._empty_correction_plan()
        correction2 = self._empty_correction_plan()
        time_samples = len(sampled_ids1[0]) if sampled_ids1 else self.config.time_samples

        for position, (position_samples1, position_samples2) in enumerate(
            zip(sampled_ids1, sampled_ids2)
        ):
            row1 = rows1[position]
            row2 = rows2[position]
            for sample_number, (ids1, ids2) in enumerate(
                zip(position_samples1, position_samples2)
            ):
                projections1 = [self._projection_cache1[token_id] for token_id in ids1]
                projections2 = [self._projection_cache2[token_id] for token_id in ids2]
                prob_dict1 = dict.fromkeys(
                    [projection.token for projection in projections1 + projections2]
                )
                prob_dict2 = dict.fromkeys(prob_dict1)
                prob_dict1.pop("", None)
                prob_dict2.pop("", None)
                token_source1: defaultdict[str, dict[str, int]] = defaultdict(dict)
                token_source2: defaultdict[str, dict[str, int]] = defaultdict(dict)

                for token_id, projection in zip(ids1, projections1):
                    token = projection.token
                    if not token:
                        continue
                    if projection.target_id is None:
                        prob_dict1.pop(token)
                        prob_dict2.pop(token)
                        continue
                    prob_dict1[token] = token_id
                    prob_dict2[token] = projection.target_id
                    if projection.source_token != token:
                        token_source2[projection.source_token][token] = token_id
                        if projection.roundtrip_id is not None:
                            token_source2[projection.source_token][projection.source_token] = (
                                projection.roundtrip_id
                            )

                for token_id, projection in zip(ids2, projections2):
                    token = projection.token
                    if not token:
                        continue
                    if projection.target_id is None:
                        prob_dict1.pop(token)
                        prob_dict2.pop(token)
                        continue
                    prob_dict2[token] = token_id
                    prob_dict1[token] = projection.target_id
                    if projection.source_token != token:
                        token_source1[projection.source_token][token] = token_id
                        if projection.roundtrip_id is not None:
                            token_source1[projection.source_token][projection.source_token] = (
                                projection.roundtrip_id
                            )

                sample_index = position * time_samples + sample_number
                output_lookup: dict[str, int] = {}
                for token in prob_dict1:
                    output_lookup[token] = len(model1_ids)
                    model1_ids.append(prob_dict1[token])
                    model2_ids.append(prob_dict2[token])
                    model1_rows.append(row1)
                    model2_rows.append(row2)
                    sample_indices.append(sample_index)

                for values in token_source1.values():
                    self._append_correction_group(
                        correction1,
                        output_lookup=output_lookup,
                        values=values,
                        row=row2,
                    )
                for values in token_source2.values():
                    self._append_correction_group(
                        correction2,
                        output_lookup=output_lookup,
                        values=values,
                        row=row1,
                    )

        return _AlignmentPlan(
            model1_ids=model1_ids,
            model2_ids=model2_ids,
            model1_rows=model1_rows,
            model2_rows=model2_rows,
            sample_indices=sample_indices,
            correction1=correction1,
            correction2=correction2,
            num_positions=len(sampled_ids1),
            time_samples=time_samples,
        )

    @staticmethod
    def _apply_corrections(aligned, probabilities, plan: _CorrectionPlan):
        import torch

        if not plan.output_indices:
            return aligned
        device = probabilities.device
        rows = torch.tensor(plan.rows, dtype=torch.long, device=device)
        numerator_ids = torch.tensor(plan.numerator_ids, dtype=torch.long, device=device)
        denominator_ids = torch.tensor(plan.denominator_ids, dtype=torch.long, device=device)
        denominator_rows = torch.tensor(
            plan.denominator_rows, dtype=torch.long, device=device
        )
        denominator_groups = torch.tensor(
            plan.denominator_groups, dtype=torch.long, device=device
        )
        correction_groups = torch.tensor(
            plan.correction_groups, dtype=torch.long, device=device
        )
        output_indices = torch.tensor(plan.output_indices, dtype=torch.long, device=device)
        numerators = probabilities[rows, numerator_ids]
        denominator_values = probabilities[denominator_rows, denominator_ids]
        denominators = probabilities.new_zeros(max(plan.denominator_groups) + 1)
        denominators.scatter_add_(0, denominator_groups, denominator_values)
        factors = numerators / denominators[correction_groups]
        combined = probabilities.new_ones(aligned.shape)
        combined.scatter_reduce_(
            0,
            output_indices,
            factors,
            reduce="prod",
            include_self=True,
        )
        return aligned * combined

    def _execute_alignment_plan(self, plan: _AlignmentPlan, probs1, probs2):
        import torch

        device = probs1.device
        if not plan.model1_ids:
            empty = probs1.new_empty(0)
            return empty, empty, torch.empty(0, dtype=torch.long, device=device)
        model1_rows = torch.tensor(plan.model1_rows, dtype=torch.long, device=device)
        model2_rows = torch.tensor(plan.model2_rows, dtype=torch.long, device=device)
        model1_ids = torch.tensor(plan.model1_ids, dtype=torch.long, device=device)
        model2_ids = torch.tensor(plan.model2_ids, dtype=torch.long, device=device)
        sample_indices = torch.tensor(plan.sample_indices, dtype=torch.long, device=device)
        aligned1 = probs1[model1_rows, model1_ids]
        aligned2 = probs2[model2_rows, model2_ids]
        aligned1 = self._apply_corrections(aligned1, probs2, plan.correction1)
        aligned2 = self._apply_corrections(aligned2, probs1, plan.correction2)
        return aligned1, aligned2, sample_indices

    def _align_sampled_logits_legacy(self, token_index1, token_index2, prob1, prob2):
        original_ids_list1 = token_index1.tolist()
        original_ids_list2 = token_index2.tolist()
        original_str_list1 = self.tokenizer1.batch_decode(
            token_index1, skip_special_tokens=True
        )
        original_str_list2 = self.tokenizer2.batch_decode(
            token_index2, skip_special_tokens=True
        )
        prob_dict1 = dict.fromkeys(original_str_list1 + original_str_list2)
        prob_dict2 = dict.fromkeys(original_str_list1 + original_str_list2)
        prob_dict1.pop("", None)
        prob_dict2.pop("", None)
        token_source1 = defaultdict(dict)
        token_source2 = defaultdict(dict)

        for index, token_str in zip(original_ids_list1, original_str_list1):
            if token_str == "":
                continue
            try:
                source_token_ids = self.tokenizer2(
                    token_str, add_special_tokens=False
                )["input_ids"][0]
            except IndexError:
                prob_dict1.pop(token_str)
                prob_dict2.pop(token_str)
                continue
            prob_dict1[token_str] = prob1[index]
            prob_dict2[token_str] = prob2[source_token_ids]
            source_token = self.tokenizer2.decode(source_token_ids)
            if source_token != token_str:
                token_source2[source_token][token_str] = prob1[index]
                token_source2[source_token][source_token] = prob1[
                    self.tokenizer1(source_token, add_special_tokens=False)["input_ids"][0]
                ]

        for index, token_str in zip(original_ids_list2, original_str_list2):
            if token_str == "":
                continue
            try:
                source_token_ids = self.tokenizer1(
                    token_str, add_special_tokens=False
                )["input_ids"][0]
            except IndexError:
                prob_dict1.pop(token_str)
                prob_dict2.pop(token_str)
                continue
            prob_dict2[token_str] = prob2[index]
            prob_dict1[token_str] = prob1[source_token_ids]
            source_token = self.tokenizer1.decode(source_token_ids)
            if source_token != token_str:
                token_source1[source_token][token_str] = prob2[index]
                token_source1[source_token][source_token] = prob2[
                    self.tokenizer2(source_token, add_special_tokens=False)["input_ids"][0]
                ]

        for value in token_source1.values():
            sum_prob = sum(value.values())
            for token, prob in value.items():
                if token in prob_dict1:
                    prob_dict1[token] = prob_dict1[token] * (prob / sum_prob)

        for value in token_source2.values():
            sum_prob = sum(value.values())
            for token, prob in value.items():
                if token in prob_dict2:
                    prob_dict2[token] = prob_dict2[token] * (prob / sum_prob)

        import torch

        return torch.tensor(list(prob_dict1.values())), torch.tensor(
            list(prob_dict2.values())
        )

    def _align_sampled_logits_optimized(
        self, token_index1, token_index2, prob1, prob2
    ):
        ids1 = token_index1.detach().cpu().tolist()
        ids2 = token_index2.detach().cpu().tolist()
        self._ensure_projection_cache(1, ids1)
        self._ensure_projection_cache(2, ids2)
        plan = self._build_alignment_plan(
            [[ids1]],
            [[ids2]],
            [0],
            [0],
        )
        aligned1, aligned2, _ = self._execute_alignment_plan(
            plan,
            prob1.unsqueeze(0),
            prob2.unsqueeze(0),
        )
        return aligned1, aligned2

    def align_sampled_logits(self, token_index1, token_index2, prob1, prob2):
        if self.config.cross_vocab_backend == OPTIMIZED_CROSS_VOCAB_BACKEND:
            return self._align_sampled_logits_optimized(
                token_index1, token_index2, prob1, prob2
            )
        return self._align_sampled_logits_legacy(
            token_index1, token_index2, prob1, prob2
        )

    def _legacy_sampled_cross_vocab_term(
        self,
        prob1,
        prob2,
        actual_token1,
        actual_token2,
    ):
        import torch

        sampled1 = self.token_sampling(prob1)
        sampled2 = self.token_sampling(prob2)
        cross_entropy_term = torch.tensor([0.0], device=self.config.device)
        for sample_number in range(self.config.time_samples):
            sample1 = sampled1[sample_number]
            sample2 = sampled2[sample_number]
            if actual_token1 not in sample1:
                sample1 = torch.cat((sample1, actual_token1.unsqueeze(0)))
            if actual_token2 not in sample2:
                sample2 = torch.cat((sample2, actual_token2.unsqueeze(0)))
            aligned1, aligned2 = self._align_sampled_logits_legacy(
                sample1, sample2, prob1, prob2
            )
            cross_entropy_term += torch.sum(aligned1 * torch.log(aligned2))
        return cross_entropy_term / self.config.time_samples

    def _sampled_cross_vocab_terms(
        self,
        probs1,
        probs2,
        merged_token_list1: list[list[int]],
        merged_token_list2: list[list[int]],
        prompt_length: int,
    ):
        import torch

        sampled1 = []
        sampled2 = []
        rows1 = []
        rows2 = []
        actual_ids1 = []
        actual_ids2 = []
        j = len(merged_token_list1[0])
        k = len(merged_token_list2[0]) + prompt_length
        for tokens1, tokens2 in zip(merged_token_list1[1:], merged_token_list2[1:]):
            rows1.append(j - 1)
            rows2.append(k - 1)
            actual_ids1.append(tokens1[0])
            actual_ids2.append(tokens2[0])
            sampled1.append(self.token_sampling(probs1[j - 1]))
            sampled2.append(self.token_sampling(probs2[k - 1]))
            j += len(tokens1)
            k += len(tokens2)

        if not sampled1:
            return probs1.new_empty(0)
        sampled_ids1 = torch.stack(sampled1).detach().cpu().tolist()
        sampled_ids2 = torch.stack(sampled2).detach().cpu().tolist()
        all_ids1 = []
        all_ids2 = []
        for position in range(len(sampled_ids1)):
            for sample_number in range(self.config.time_samples):
                ids1 = sampled_ids1[position][sample_number]
                ids2 = sampled_ids2[position][sample_number]
                actual1 = actual_ids1[position]
                actual2 = actual_ids2[position]
                if actual1 not in ids1:
                    ids1.append(actual1)
                if actual2 not in ids2:
                    ids2.append(actual2)
                all_ids1.extend(ids1)
                all_ids2.extend(ids2)

        self._ensure_projection_cache(1, all_ids1)
        self._ensure_projection_cache(2, all_ids2)
        plan = self._build_alignment_plan(sampled_ids1, sampled_ids2, rows1, rows2)
        aligned1, aligned2, sample_indices = self._execute_alignment_plan(
            plan, probs1, probs2
        )
        sample_terms = probs1.new_zeros(plan.num_positions * plan.time_samples)
        if sample_indices.numel():
            sample_terms.scatter_add_(
                0,
                sample_indices,
                aligned1 * torch.log(aligned2),
            )
        return sample_terms.reshape(plan.num_positions, plan.time_samples).mean(dim=1)

    def _format_prompt_and_text(self, prompt: str, text: str):
        prompt_input = self.tokenizer2(
            self.tokenizer2.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            ),
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.config.device)
        input2 = self.tokenizer2(
            self.tokenizer2.apply_chat_template(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": text},
                ],
                tokenize=False,
                add_generation_prompt=False,
            ),
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.config.device)
        return prompt_input, input2

    def _denominator(self, cross_entropy_term, logprob1, logprob2):
        import torch

        mode = self.config.denominator_mode
        if mode == MAIN_DENOMINATOR:
            return torch.log(-cross_entropy_term * torch.abs(logprob1 - logprob2) + 1) + 1
        if mode == DENOMINATOR_WITHOUT_LOGPROB_DIFFERENCE:
            return torch.log(-cross_entropy_term + 1) + 1
        if mode == DENOMINATOR_WITHOUT_CROSS_ENTROPY:
            return torch.log(torch.abs(logprob1 - logprob2) + 1) + 1
        if mode == DENOMINATOR_SQRT:
            return torch.sqrt(-cross_entropy_term * torch.abs(logprob1 - logprob2) + 1)
        raise ValueError(f"unsupported denominator mode: {mode}")

    def score_text(self, text: str, prompt: str) -> float:
        import torch

        input1 = self.tokenizer1(text, return_tensors="pt", add_special_tokens=False).to(
            self.config.device
        )
        prompt_input, input2 = self._format_prompt_and_text(prompt, text)
        with torch.inference_mode():
            probs1 = torch.nn.functional.softmax(self.model1(input1.input_ids).logits, dim=2)
            probs2 = torch.nn.functional.softmax(self.model2(input2.input_ids).logits, dim=2)

        merged_token_list1, merged_token_list2 = self.token_merge(text)
        j = len(merged_token_list1[0])
        k = len(merged_token_list2[0]) + len(prompt_input["input_ids"][0])
        prob_amend_factor1 = len(merged_token_list1) / len(input1["input_ids"][0])
        revised_log_ppl = torch.tensor([0.0], device=self.config.device)

        cross_vocab_terms = None
        if (
            self.config.token_alignment_mode == SAMPLED_CROSS_VOCAB
            and self.config.cross_vocab_backend == OPTIMIZED_CROSS_VOCAB_BACKEND
        ):
            cross_vocab_terms = self._sampled_cross_vocab_terms(
                probs1[0],
                probs2[0],
                merged_token_list1,
                merged_token_list2,
                len(prompt_input["input_ids"][0]),
            )

        for index in range(1, len(merged_token_list1)):
            tokens1 = merged_token_list1[index]
            tokens2 = merged_token_list2[index]
            if self.config.token_alignment_mode == SAMPLED_CROSS_VOCAB:
                if self.config.cross_vocab_backend == OPTIMIZED_CROSS_VOCAB_BACKEND:
                    cross_entropy_term = cross_vocab_terms[index - 1]
                else:
                    cross_entropy_term = self._legacy_sampled_cross_vocab_term(
                        probs1[0][j - 1],
                        probs2[0][k - 1],
                        input1["input_ids"][0][j],
                        input2["input_ids"][0][k],
                    )
            elif self.config.token_alignment_mode == SAME_VOCAB:
                cross_entropy_term = torch.sum(
                    probs1[0][j - 1] * torch.log(probs2[0][k - 1])
                )
            else:
                raise ValueError(
                    f"unsupported token alignment mode: {self.config.token_alignment_mode}"
                )

            logprob1 = torch.tensor([0.0], device=self.config.device)
            logprob2 = torch.tensor([0.0], device=self.config.device)
            for token in tokens1:
                logprob1 += torch.log(probs1[0][j - 1][token])
                j += 1
            for token in tokens2:
                logprob2 += torch.log(probs2[0][k - 1][token])
                k += 1
            denominator = self._denominator(cross_entropy_term, logprob1, logprob2)
            revised_log_ppl += (logprob1 * prob_amend_factor1) / (-denominator)

        revised_result = revised_log_ppl / (len(merged_token_list1) - 1)
        return float(revised_result.item())

    def process_records(self, records: list[dict[str, Any]], dataset_name: str) -> dict[str, Any]:
        results = []
        text_num = self.config.text_num
        with tqdm(
            total=text_num * 2,
            desc=f"ProCDetect {dataset_name}",
            unit="text",
            dynamic_ncols=True,
        ) as progress:
            for idx in range(text_num):
                item = records[idx]
                hwt_score = self.score_text(item["HWT"], item["HWT_prompt"])
                progress.update()
                mgt_score = self.score_text(item["MGT"], item["MGT_prompt"])
                progress.update()
                results.append(
                    {
                        "id": item["id"],
                        "HWT": item["HWT"],
                        "HWT_prompt": item["HWT_prompt"],
                        "HWT_crit": hwt_score,
                        "MGT": item["MGT"],
                        "MGT_prompt": item["MGT_prompt"],
                        "MGT_crit": mgt_score,
                    }
                )
        predictions = {
            "HWT": [item["HWT_crit"] for item in results],
            "MGT": [item["MGT_crit"] for item in results],
        }
        fpr, tpr, roc_auc, precision, recall, pr_auc, threshold, f1 = get_metrics(
            predictions["HWT"], predictions["MGT"]
        )
        return {
            "name": "procdetect_revise",
            "positive_class": "HWT", "score_direction": "higher_is_human",
            "info": {
                "dataset": dataset_name,
                "positive_class": "HWT", "score_direction": "higher_is_human", "seed": self.config.seed,
                "text_num": text_num,
                "model1": self.config.model1_name,
                "model2": self.config.model2_name,
                "prompt_source": self.config.prompt_source,
                "num_samples": self.config.num_samples,
                "time_samples": self.config.time_samples,
                "denominator_mode": self.config.denominator_mode,
                "token_alignment_mode": self.config.token_alignment_mode,
                "cross_vocab_backend": self.config.cross_vocab_backend,
            },
            "predictions": predictions,
            "raw_results": results,
            "metrics": {"roc_auc": roc_auc, "fpr": fpr, "tpr": tpr},
            "pr_metrics": {"pr_auc": pr_auc, "precision": precision, "recall": recall},
            "threshold": {"threshold": threshold, "f1": f1},
            "loss": 1 - pr_auc,
        }

    def run(self) -> list[Path]:
        import torch

        output_paths = []
        for llm in self.config.llms:
            for dataset in self.config.datasets:
                random.seed(self.config.seed)
                np.random.seed(self.config.seed)
                torch.manual_seed(self.config.seed)
                records = load_dataset_with_prompts(
                    self.config.data_dir, self.config.prompt_source, dataset, llm,
                    expected_records=self.config.text_num,
                )
                dataset_name = f"{dataset}_{llm}"
                result = self.process_records(records, dataset_name)
                result_dir = self.config.output_dir
                output_path = result_dir / f"{dataset_name}_result.json"
                dump_json(output_path, result)  # type: ignore[arg-type]
                output_paths.append(output_path)
        return output_paths


def run_revise(config: ReviseConfig) -> list[Path]:
    return ReviseScorer(config).run()

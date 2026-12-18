"""Isolated ProCDetect component scorer with shared four-condition computation.

This module is derived from ``src/procdetect/methods/revise.py``.  It deliberately
contains only the sampled-cross-vocabulary optimized backend needed by the prompt
ablation, and exposes the M1/M2 split needed to reuse one M1 forward pass.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .models import ModelRegistry, load_causal_lm, load_tokenizer
from ..conditions import denominators as correction_denominators

MAIN_DENOMINATOR = "cross_entropy_log_abs_difference"


@dataclass(frozen=True)
class ReviseConfig:
    model1_name: str
    model2_name: str
    device: str = "cuda:0"
    num_samples: int = 10
    time_samples: int = 3
    denominator_mode: str = MAIN_DENOMINATOR
    model_paths: dict[str, str] | None = None
    alignment_mode: str = "cross_vocab"


@dataclass
class PreparedText:
    text: str
    input1: Any
    probs1: Any
    merged_token_list1: list[list[int]]
    merged_token_list2: list[list[int]]
    mean_nll: float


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
    """Scorer whose prepared text owns the only M1 forward for that text."""

    def __init__(self, config: ReviseConfig):
        self.config = config
        self.registry = ModelRegistry.from_mapping(config.model_paths)
        self.model1 = load_causal_lm(
            config.model1_name, device=config.device, registry=self.registry
        )
        same_model = self.registry.resolve(config.model1_name) == self.registry.resolve(
            config.model2_name
        )
        self.model2 = self.model1 if same_model else load_causal_lm(
            config.model2_name, device=config.device, registry=self.registry
        )
        self.tokenizer1 = load_tokenizer(config.model1_name, registry=self.registry)
        self.tokenizer2 = load_tokenizer(config.model2_name, registry=self.registry)
        self._projection_cache1: dict[int, _TokenProjection] = {}
        self._projection_cache2: dict[int, _TokenProjection] = {}

    def token_merge(self, text: str) -> tuple[list[list[int]], list[list[int]]]:
        """Preserve the alignment procedure used by the frozen main scorer."""
        strings1 = [[token] for token in self.tokenizer1.tokenize(text)]
        strings2 = [[token] for token in self.tokenizer2.tokenize(text)]
        ids1 = [[token] for token in self.tokenizer1.convert_tokens_to_ids(
            [item[0] for item in strings1]
        )]
        ids2 = [[token] for token in self.tokenizer2.convert_tokens_to_ids(
            [item[0] for item in strings2]
        )]
        merged1: list[list[int]] = []
        merged2: list[list[int]] = []
        i = j = 0
        while i < len(strings1) and j < len(strings2):
            string1, string2 = strings1[i][0], strings2[j][0]
            current1, current2 = list(ids1[i]), list(ids2[j])
            while string1 != string2:
                if string2 in string1:
                    j += 1
                    if j >= len(strings2):
                        raise ValueError("tokenizer alignment exhausted model-2 tokens")
                    current2 += ids2[j]
                    string2 += strings2[j][0]
                elif string1 in string2:
                    i += 1
                    if i >= len(strings1):
                        raise ValueError("tokenizer alignment exhausted model-1 tokens")
                    current1 += ids1[i]
                    string1 += strings1[i][0]
                else:
                    i += 1
                    j += 1
                    if i >= len(strings1) or j >= len(strings2):
                        raise ValueError("tokenizer alignment could not resynchronize")
                    if strings1[i][0] in strings2[j][0] or strings2[j][0] in strings1[i][0]:
                        break
                    if i + 1 < len(strings1) and (
                        strings1[i + 1][0] in strings2[j][0]
                        or strings2[j][0] in strings1[i + 1][0]
                    ):
                        current1 += ids1[i]
                        j -= 1
                        break
                    if j + 1 < len(strings2) and (
                        strings1[i][0] in strings2[j + 1][0]
                        or strings2[j + 1][0] in strings1[i][0]
                    ):
                        current2 += ids2[j]
                        i -= 1
                        break
                    raise ValueError("tokenizer alignment could not resynchronize")
            i += 1
            j += 1
            merged1.append(current1)
            merged2.append(current2)
        if len(merged1) < 2 or len(merged1) != len(merged2):
            raise ValueError("text produced fewer than two aligned token groups")
        return merged1, merged2

    @staticmethod
    def _input_id_lists(encoding) -> list[list[int]]:
        input_ids = encoding["input_ids"]
        if input_ids and isinstance(input_ids[0], int):
            return [input_ids]
        return input_ids

    def _projection_state(self, direction: int):
        if direction == 1:
            return self._projection_cache1, self.tokenizer1, self.tokenizer2
        if direction == 2:
            return self._projection_cache2, self.tokenizer2, self.tokenizer1
        raise ValueError(f"unsupported projection direction: {direction}")

    def _ensure_projection_cache(self, direction: int, token_ids: list[int]) -> None:
        cache, source_tokenizer, target_tokenizer = self._projection_state(direction)
        missing = list(dict.fromkeys(token_id for token_id in token_ids if token_id not in cache))
        if not missing:
            return
        tokens = source_tokenizer.batch_decode(missing, skip_special_tokens=True)
        nonempty = [(token_id, token) for token_id, token in zip(missing, tokens) if token]
        for token_id, token in zip(missing, tokens):
            if not token:
                cache[token_id] = _TokenProjection("", None, None, None)
        if not nonempty:
            return
        encodings = self._input_id_lists(
            target_tokenizer([token for _, token in nonempty], add_special_tokens=False)
        )
        mapped: list[tuple[int, str, int]] = []
        for (token_id, token), ids in zip(nonempty, encodings):
            if not ids:
                cache[token_id] = _TokenProjection(token, None, None, None)
            else:
                mapped.append((token_id, token, ids[0]))
        if not mapped:
            return
        source_tokens = target_tokenizer.batch_decode(
            [target_id for _, _, target_id in mapped], skip_special_tokens=False
        )
        mismatches = [
            item + (source_token,)
            for item, source_token in zip(mapped, source_tokens)
            if source_token != item[1]
        ]
        roundtrips: dict[int, int] = {}
        if mismatches:
            roundtrip_encodings = self._input_id_lists(
                source_tokenizer(
                    [source for _, _, _, source in mismatches], add_special_tokens=False
                )
            )
            for (token_id, _, _, _), ids in zip(mismatches, roundtrip_encodings):
                if not ids:
                    raise ValueError("round-trip tokenization returned no token IDs")
                roundtrips[token_id] = ids[0]
        for (token_id, token, target_id), source_token in zip(mapped, source_tokens):
            cache[token_id] = _TokenProjection(
                token,
                target_id,
                source_token,
                None if source_token == token else roundtrips[token_id],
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
        matched = [(token, token_id) for token, token_id in values.items() if token in output_lookup]
        if not matched:
            return
        group = max(plan.denominator_groups, default=-1) + 1
        for token_id in values.values():
            plan.denominator_ids.append(token_id)
            plan.denominator_rows.append(row)
            plan.denominator_groups.append(group)
        for token, token_id in matched:
            plan.output_indices.append(output_lookup[token])
            plan.numerator_ids.append(token_id)
            plan.correction_groups.append(group)
            plan.rows.append(row)

    def _build_alignment_plan(
        self,
        sampled1: list[list[list[int]]],
        sampled2: list[list[list[int]]],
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
        time_samples = len(sampled1[0]) if sampled1 else self.config.time_samples
        for position, (position1, position2) in enumerate(zip(sampled1, sampled2)):
            for sample_number, (ids1, ids2) in enumerate(zip(position1, position2)):
                projections1 = [self._projection_cache1[token_id] for token_id in ids1]
                projections2 = [self._projection_cache2[token_id] for token_id in ids2]
                keys = dict.fromkeys([p.token for p in projections1 + projections2])
                prob1, prob2 = dict(keys), dict(keys)
                prob1.pop("", None)
                prob2.pop("", None)
                token_source1: defaultdict[str, dict[str, int]] = defaultdict(dict)
                token_source2: defaultdict[str, dict[str, int]] = defaultdict(dict)
                for token_id, projection in zip(ids1, projections1):
                    token = projection.token
                    if not token:
                        continue
                    if projection.target_id is None:
                        prob1.pop(token, None)
                        prob2.pop(token, None)
                        continue
                    prob1[token], prob2[token] = token_id, projection.target_id
                    if projection.source_token != token:
                        token_source2[str(projection.source_token)][token] = token_id
                        if projection.roundtrip_id is not None:
                            token_source2[str(projection.source_token)][str(projection.source_token)] = projection.roundtrip_id
                for token_id, projection in zip(ids2, projections2):
                    token = projection.token
                    if not token:
                        continue
                    if projection.target_id is None:
                        prob1.pop(token, None)
                        prob2.pop(token, None)
                        continue
                    prob2[token], prob1[token] = token_id, projection.target_id
                    if projection.source_token != token:
                        token_source1[str(projection.source_token)][token] = token_id
                        if projection.roundtrip_id is not None:
                            token_source1[str(projection.source_token)][str(projection.source_token)] = projection.roundtrip_id
                sample_index = position * time_samples + sample_number
                lookup: dict[str, int] = {}
                for token in prob1:
                    lookup[token] = len(model1_ids)
                    model1_ids.append(prob1[token])
                    model2_ids.append(prob2[token])
                    model1_rows.append(rows1[position])
                    model2_rows.append(rows2[position])
                    sample_indices.append(sample_index)
                for values in token_source1.values():
                    self._append_correction_group(correction1, output_lookup=lookup, values=values, row=rows2[position])
                for values in token_source2.values():
                    self._append_correction_group(correction2, output_lookup=lookup, values=values, row=rows1[position])
        return _AlignmentPlan(
            model1_ids, model2_ids, model1_rows, model2_rows, sample_indices,
            correction1, correction2, len(sampled1), time_samples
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
        denominator_rows = torch.tensor(plan.denominator_rows, dtype=torch.long, device=device)
        denominator_groups = torch.tensor(plan.denominator_groups, dtype=torch.long, device=device)
        correction_groups = torch.tensor(plan.correction_groups, dtype=torch.long, device=device)
        output_indices = torch.tensor(plan.output_indices, dtype=torch.long, device=device)
        numerators = probabilities[rows, numerator_ids]
        denominator_values = probabilities[denominator_rows, denominator_ids]
        denominators = probabilities.new_zeros(max(plan.denominator_groups) + 1)
        denominators.scatter_add_(0, denominator_groups, denominator_values)
        factors = numerators / denominators[correction_groups]
        combined = probabilities.new_ones(aligned.shape)
        combined.scatter_reduce_(0, output_indices, factors, reduce="prod", include_self=True)
        return aligned * combined

    def _execute_alignment_plan(self, plan: _AlignmentPlan, probs1, probs2):
        import torch

        device = probs1.device
        if not plan.model1_ids:
            empty = probs1.new_empty(0)
            return empty, empty, torch.empty(0, dtype=torch.long, device=device)
        rows1 = torch.tensor(plan.model1_rows, dtype=torch.long, device=device)
        rows2 = torch.tensor(plan.model2_rows, dtype=torch.long, device=device)
        ids1 = torch.tensor(plan.model1_ids, dtype=torch.long, device=device)
        ids2 = torch.tensor(plan.model2_ids, dtype=torch.long, device=device)
        sample_indices = torch.tensor(plan.sample_indices, dtype=torch.long, device=device)
        aligned1 = self._apply_corrections(probs1[rows1, ids1], probs2, plan.correction1)
        aligned2 = self._apply_corrections(probs2[rows2, ids2], probs1, plan.correction2)
        return aligned1, aligned2, sample_indices

    def token_sampling(self, probability, generator):
        expanded = probability.expand(self.config.time_samples, -1)
        return __import__("torch").multinomial(
            expanded, self.config.num_samples, generator=generator
        )

    def _sampled_cross_vocab_terms(
        self,
        probs1,
        probs2,
        merged1: list[list[int]],
        merged2: list[list[int]],
        prompt_length: int,
        generator,
    ):
        import torch

        sampled1, sampled2, rows1, rows2, actual1, actual2 = [], [], [], [], [], []
        j = len(merged1[0])
        k = len(merged2[0]) + prompt_length
        for tokens1, tokens2 in zip(merged1[1:], merged2[1:]):
            rows1.append(j - 1)
            rows2.append(k - 1)
            actual1.append(tokens1[0])
            actual2.append(tokens2[0])
            sampled1.append(self.token_sampling(probs1[j - 1], generator))
            sampled2.append(self.token_sampling(probs2[k - 1], generator))
            j += len(tokens1)
            k += len(tokens2)
        sampled_ids1 = torch.stack(sampled1).detach().cpu().tolist()
        sampled_ids2 = torch.stack(sampled2).detach().cpu().tolist()
        all_ids1: list[int] = []
        all_ids2: list[int] = []
        for position in range(len(sampled_ids1)):
            for sample_number in range(self.config.time_samples):
                ids1 = sampled_ids1[position][sample_number]
                ids2 = sampled_ids2[position][sample_number]
                if actual1[position] not in ids1:
                    ids1.append(actual1[position])
                if actual2[position] not in ids2:
                    ids2.append(actual2[position])
                all_ids1.extend(ids1)
                all_ids2.extend(ids2)
        self._ensure_projection_cache(1, all_ids1)
        self._ensure_projection_cache(2, all_ids2)
        plan = self._build_alignment_plan(sampled_ids1, sampled_ids2, rows1, rows2)
        aligned1, aligned2, indices = self._execute_alignment_plan(plan, probs1, probs2)
        terms = probs1.new_zeros(plan.num_positions * plan.time_samples)
        if indices.numel():
            terms.scatter_add_(0, indices, aligned1 * torch.log(aligned2))
        return terms.reshape(plan.num_positions, plan.time_samples).mean(dim=1)

    def _format_prompt_and_text(self, prompt: str, text: str):
        prompt_text = self.tokenizer2.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = self.tokenizer2.apply_chat_template(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": text},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )
        prompt_input = self.tokenizer2(
            prompt_text, return_tensors="pt", add_special_tokens=False
        ).to(self.config.device)
        input2 = self.tokenizer2(
            full_text, return_tensors="pt", add_special_tokens=False
        ).to(self.config.device)
        return prompt_input, input2

    def prepare_text(self, text: str) -> PreparedText:
        import torch

        input1 = self.tokenizer1(
            text, return_tensors="pt", add_special_tokens=False
        ).to(self.config.device)
        if input1.input_ids.shape[1] < 2:
            raise ValueError("C0 mean NLL requires at least two model-1 tokens")
        with torch.inference_mode():
            logits1 = self.model1(input1.input_ids).logits
            probs1 = torch.nn.functional.softmax(logits1, dim=2)
            log_probs = torch.nn.functional.log_softmax(logits1[:, :-1], dim=-1)
            labels = input1.input_ids[:, 1:].unsqueeze(-1)
            mean_nll = -log_probs.gather(-1, labels).squeeze(-1).mean()
        merged1, merged2 = self.token_merge(text)
        return PreparedText(text, input1, probs1, merged1, merged2, float(mean_nll.item()))

    @staticmethod
    def score_same_m1_nll(prepared: PreparedText) -> float:
        return prepared.mean_nll

    def _denominator(self, cross_entropy_term, logprob1, logprob2):
        import torch

        if self.config.denominator_mode != MAIN_DENOMINATOR:
            raise ValueError(f"unsupported denominator mode: {self.config.denominator_mode}")
        return torch.log(-cross_entropy_term * torch.abs(logprob1 - logprob2) + 1) + 1

    @staticmethod
    def _summary(values):
        import numpy as np

        array = np.asarray(values, dtype=float)
        return {
            "mean": float(array.mean()),
            "std": float(array.std()),
            "median": float(np.median(array)),
            "q05": float(np.quantile(array, 0.05)),
            "q95": float(np.quantile(array, 0.95)),
        }

    def score_all_conditions(
        self, prepared: PreparedText, prompt: str, sampling_seed: int
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Compute all correction variants from one M1/M2 forward and alignment."""
        import torch

        prompt_input, input2 = self._format_prompt_and_text(prompt, prepared.text)
        with torch.inference_mode():
            probs2 = torch.nn.functional.softmax(self.model2(input2.input_ids).logits, dim=2)
        merged1, merged2 = prepared.merged_token_list1, prepared.merged_token_list2
        prompt_length = len(prompt_input["input_ids"][0])
        if self.config.alignment_mode == "cross_vocab":
            generator = torch.Generator(device=prepared.probs1.device)
            generator.manual_seed(sampling_seed % (2**63 - 1))
            cross_terms = self._sampled_cross_vocab_terms(
                prepared.probs1[0], probs2[0], merged1, merged2, prompt_length, generator
            )
        elif self.config.alignment_mode == "same_vocab":
            if prepared.probs1.shape[-1] != probs2.shape[-1]:
                raise ValueError("same_vocab requires equal vocabulary dimensions")
            cross_terms = []
            j0, k0 = len(merged1[0]), len(merged2[0]) + prompt_length
            for tokens1, tokens2 in zip(merged1[1:], merged2[1:]):
                cross_terms.append(torch.sum(prepared.probs1[0][j0 - 1] * torch.log(probs2[0][k0 - 1])))
                j0 += len(tokens1)
                k0 += len(tokens2)
            cross_terms = torch.stack(cross_terms)
        else:
            raise ValueError(f"unsupported alignment mode: {self.config.alignment_mode}")

        j, k = len(merged1[0]), len(merged2[0]) + prompt_length
        amend = len(merged1) / len(prepared.input1["input_ids"][0])
        totals = {name: prepared.probs1.new_tensor(0.0) for name in (
            "no_correction", "delta_n_only", "delta_d_only", "delta_n_delta_d"
        )}
        delta_ns, delta_ds, alphas, logprob1_values, logprob2_values = [], [], [], [], []
        spans = {"1:1": 0, "1:n": 0, "n:1": 0, "n:m": 0}
        for index, (tokens1, tokens2) in enumerate(zip(merged1[1:], merged2[1:])):
            logprob1 = prepared.probs1.new_tensor(0.0)
            logprob2 = prepared.probs1.new_tensor(0.0)
            for token in tokens1:
                logprob1 += torch.log(prepared.probs1[0][j - 1][token]); j += 1
            for token in tokens2:
                logprob2 += torch.log(probs2[0][k - 1][token]); k += 1
            delta_n = torch.abs(logprob1 - logprob2)
            delta_d = -cross_terms[index]
            denominators = correction_denominators(delta_n, delta_d)
            for name, denominator in denominators.items():
                totals[name] += (logprob1 * amend) / (-denominator)
            delta_ns.append(float(delta_n.item())); delta_ds.append(float(delta_d.item()))
            alphas.append(float(denominators["delta_n_delta_d"].item()))
            logprob1_values.append(float(logprob1.item()))
            logprob2_values.append(float(logprob2.item()))
            a, b = len(tokens1), len(tokens2)
            spans["1:1" if a == b == 1 else "1:n" if a == 1 else "n:1" if b == 1 else "n:m"] += 1
        count = len(merged1) - 1
        scores = {name: float((value / count).item()) for name, value in totals.items()}
        scores["no_correction"] = prepared.mean_nll
        words = max(1, len(prepared.text.split()))
        stats = {
            "m1_tokens": int(prepared.input1.input_ids.shape[1]),
            "m2_text_tokens": int(sum(map(len, merged2))),
            "token_count_ratio": float(sum(map(len, merged1)) / max(1, sum(map(len, merged2)))),
            "m1_subtokens_per_word": float(sum(map(len, merged1)) / words),
            "m2_subtokens_per_word": float(sum(map(len, merged2)) / words),
            "alignment_spans": spans,
            "roundtrip_failure_rate": float(
                sum(p.target_id is None for cache in (self._projection_cache1, self._projection_cache2) for p in cache.values())
                / max(1, sum(len(cache) for cache in (self._projection_cache1, self._projection_cache2)))
            ),
            "delta_n": self._summary(delta_ns),
            "delta_d": self._summary(delta_ds),
            "alpha": self._summary(alphas),
            "m2_prompt_conditioned_mean_logprob": float(sum(logprob2_values) / len(logprob2_values)),
            "prompt_conditioned_logprob_gap_to_m1": float(
                sum(logprob2_values) / len(logprob2_values) - sum(logprob1_values) / len(logprob1_values)
            ),
            "nonfinite_count": int(sum(not torch.isfinite(torch.tensor(v)) for v in scores.values())),
            "empty_alignment_count": 0,
        }
        return scores, stats

    def score_prepared_with_prompt(
        self, prepared: PreparedText, prompt: str, sampling_seed: int
    ) -> float:
        import torch

        prompt_input, input2 = self._format_prompt_and_text(prompt, prepared.text)
        with torch.inference_mode():
            probs2 = torch.nn.functional.softmax(self.model2(input2.input_ids).logits, dim=2)
        try:
            generator = torch.Generator(device=prepared.probs1.device)
        except TypeError:
            generator = torch.Generator(device=str(prepared.probs1.device))
        generator.manual_seed(sampling_seed % (2**63 - 1))
        merged1, merged2 = prepared.merged_token_list1, prepared.merged_token_list2
        prompt_length = len(prompt_input["input_ids"][0])
        cross_terms = self._sampled_cross_vocab_terms(
            prepared.probs1[0], probs2[0], merged1, merged2, prompt_length, generator
        )
        j = len(merged1[0])
        k = len(merged2[0]) + prompt_length
        amend = len(merged1) / len(prepared.input1["input_ids"][0])
        revised = prepared.probs1.new_tensor(0.0)
        for index in range(1, len(merged1)):
            logprob1 = prepared.probs1.new_tensor(0.0)
            logprob2 = prepared.probs1.new_tensor(0.0)
            for token in merged1[index]:
                logprob1 += torch.log(prepared.probs1[0][j - 1][token])
                j += 1
            for token in merged2[index]:
                logprob2 += torch.log(probs2[0][k - 1][token])
                k += 1
            revised += (logprob1 * amend) / (
                -self._denominator(cross_terms[index - 1], logprob1, logprob2)
            )
        return float((revised / (len(merged1) - 1)).item())

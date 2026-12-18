"""Shared sampled support construction for every alignment condition."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Candidate:
    surface: str
    ids1: tuple[int, ...]
    ids2: tuple[int, ...]
    roundtrip1: bool
    roundtrip2: bool


@dataclass(frozen=True)
class PositionPlan:
    row1: int
    row2: int
    actual1: int
    actual2: int
    sampled1: tuple[tuple[int, ...], ...]
    sampled2: tuple[tuple[int, ...], ...]
    supports: tuple[tuple[Candidate, ...], ...]
    empty_candidates: int


@dataclass(frozen=True)
class SamplingPlan:
    positions: tuple[PositionPlan, ...]
    seed: int
    digest: str


def _input_ids(tokenizer, text: str) -> tuple[int, ...]:
    encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return tuple(int(value) for value in encoded)


def _roundtrip(tokenizer, ids: tuple[int, ...], surface: str) -> bool:
    return tokenizer.decode(
        list(ids), skip_special_tokens=True, clean_up_tokenization_spaces=False
    ) == surface


def build_support(tokenizer1, tokenizer2, ids1: list[int], ids2: list[int]):
    strings1 = tokenizer1.batch_decode(
        ids1, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    strings2 = tokenizer2.batch_decode(
        ids2, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    candidates: list[Candidate] = []
    seen: set[str] = set()
    dropped = 0
    for surface in [*strings1, *strings2]:
        if not surface or surface in seen:
            if not surface:
                dropped += 1
            continue
        seen.add(surface)
        target1, target2 = _input_ids(tokenizer1, surface), _input_ids(tokenizer2, surface)
        if not target1 or not target2:
            dropped += 1
            continue
        candidates.append(Candidate(
            surface, target1, target2,
            _roundtrip(tokenizer1, target1, surface),
            _roundtrip(tokenizer2, target2, surface),
        ))
    if not candidates:
        raise ValueError("sampled support is empty after joint filtering")
    return tuple(candidates), dropped


def plan_digest(seed: int, positions: list[PositionPlan]) -> str:
    payload: list[Any] = [seed]
    for position in positions:
        payload.append({
            "rows": [position.row1, position.row2],
            "actual": [position.actual1, position.actual2],
            "sampled1": position.sampled1,
            "sampled2": position.sampled2,
            "supports": [[item.surface for item in support] for support in position.supports],
        })
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_sampling_plan(
    *, probs1, probs2, merged1, merged2, prompt_length: int,
    tokenizer1, tokenizer2, num_samples: int, time_samples: int, seed: int,
) -> SamplingPlan:
    import torch

    try:
        generator = torch.Generator(device=probs1.device)
    except TypeError:
        generator = torch.Generator(device=str(probs1.device))
    generator.manual_seed(seed % (2**63 - 1))
    positions: list[PositionPlan] = []
    j = len(merged1[0])
    k = len(merged2[0]) + prompt_length
    for tokens1, tokens2 in zip(merged1[1:], merged2[1:]):
        row1, row2 = j - 1, k - 1
        sampled1 = torch.multinomial(
            probs1[row1].expand(time_samples, -1), num_samples, generator=generator
        ).detach().cpu().tolist()
        sampled2 = torch.multinomial(
            probs2[row2].expand(time_samples, -1), num_samples, generator=generator
        ).detach().cpu().tolist()
        supports = []
        dropped = 0
        for repeat in range(time_samples):
            if tokens1[0] not in sampled1[repeat]:
                sampled1[repeat].append(tokens1[0])
            if tokens2[0] not in sampled2[repeat]:
                sampled2[repeat].append(tokens2[0])
            try:
                support, removed = build_support(
                    tokenizer1, tokenizer2, sampled1[repeat], sampled2[repeat]
                )
            except ValueError as exc:
                raise ValueError(
                    f"support construction failed at position={len(positions)} "
                    f"repeat={repeat} row1={row1} row2={row2}: {exc}"
                ) from exc
            supports.append(support); dropped += removed
        positions.append(PositionPlan(
            row1, row2, tokens1[0], tokens2[0],
            tuple(tuple(x) for x in sampled1), tuple(tuple(x) for x in sampled2),
            tuple(supports), dropped,
        ))
        j += len(tokens1); k += len(tokens2)
    if not positions:
        raise ValueError("text has no scoreable aligned positions")
    return SamplingPlan(tuple(positions), seed, plan_digest(seed, positions))

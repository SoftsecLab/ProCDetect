"""Deterministic definitions of the C0-C5 prompt conditions."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

C0 = "c0_same_m1_nll"
C1 = "c1_null_prompt"
C2 = "c2_reconstructed_prompt"
C3 = "c3_mismatched_prompt"
C4 = "c4_shared_generation_instruction"
C5_H = "c5_hwt_shared_prompt"
C5_M = "c5_mgt_shared_prompt"
ALL_CONDITIONS = (C0, C1, C2, C3, C4, C5_H, C5_M)


@dataclass(frozen=True)
class PromptUse:
    text: str | None
    source_id: Any | None


def stable_seed(seed: int, *parts: Any) -> int:
    payload = ":".join([str(seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def derangement(ids: list[Any], *, seed: int) -> dict[Any, Any]:
    if len(ids) < 2 or len(ids) != len(set(ids)):
        raise ValueError("derangement requires at least two unique ids")
    shuffled = list(ids)
    random.Random(seed).shuffle(shuffled)
    mapping = {
        shuffled[index]: shuffled[(index + 1) % len(shuffled)]
        for index in range(len(shuffled))
    }
    if any(target == donor for target, donor in mapping.items()):
        raise AssertionError("derangement unexpectedly contains a fixed point")
    return mapping


def build_generation_prompt(domain: str, prompt: str, target_words: int) -> str:
    if domain == "xsum":
        return (
            f"Given the news article summary, write a news article of about {target_words} words. "
            "Do not include any headers, comments, or explanations.\n"
            f"news article summary: {prompt}\nnews article: "
        )
    if domain == "arxiv":
        return (
            f"Given the academic title, write an academic article abstract of about {target_words} words. "
            "Do not include any headers, comments, or explanations.\n"
            f"title: {prompt}\nabstract: "
        )
    if domain == "writing_prompt":
        return (
            f"Given the writing prompt, write a story of about {target_words} words. "
            "Do not include any headers, comments, or explanations.\n"
            f"writing prompt: {prompt}\nstory: "
        )
    raise ValueError(f"unsupported domain: {domain}")


def mismatch_maps(
    records: list[dict[str, Any]], *, seed: int, dataset: str, llm: str
) -> dict[str, dict[Any, Any]]:
    ids = [item["id"] for item in records]
    return {
        "HWT": derangement(ids, seed=stable_seed(seed, dataset, llm, "HWT", "mismatch")),
        "MGT": derangement(ids, seed=stable_seed(seed, dataset, llm, "MGT", "mismatch")),
    }

def prompts_for_record(
    record: dict[str, Any],
    *,
    records_by_id: dict[Any, dict[str, Any]],
    mismatch: dict[str, dict[Any, Any]],
    domain: str,
) -> dict[str, dict[str, PromptUse]]:
    record_id = record["id"]
    h_donor = mismatch["HWT"][record_id]
    m_donor = mismatch["MGT"][record_id]
    shared = build_generation_prompt(domain, record["prompt"], record["target_word_count"])
    h_prompt = PromptUse(record["HWT_prompt"], record_id)
    m_prompt = PromptUse(record["MGT_prompt"], record_id)
    return {
        C0: {"HWT": PromptUse(None, None), "MGT": PromptUse(None, None)},
        C1: {"HWT": PromptUse("", None), "MGT": PromptUse("", None)},
        C2: {"HWT": h_prompt, "MGT": m_prompt},
        C3: {
            "HWT": PromptUse(records_by_id[h_donor]["HWT_prompt"], h_donor),
            "MGT": PromptUse(records_by_id[m_donor]["MGT_prompt"], m_donor),
        },
        C4: {
            "HWT": PromptUse(shared, record_id),
            "MGT": PromptUse(shared, record_id),
        },
        C5_H: {"HWT": h_prompt, "MGT": h_prompt},
        C5_M: {"HWT": m_prompt, "MGT": m_prompt},
    }

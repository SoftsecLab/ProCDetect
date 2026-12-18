"""Canonical candidate sequence log-probabilities."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence


SUPPORTED_MODEL_TYPES = {"falcon", "llama"}


def _legacy_cache(cache):
    if cache is None:
        raise TypeError("kv_branch requires a returned causal-LM cache")
    if hasattr(cache, "to_legacy_cache"):
        return cache.to_legacy_cache()
    if isinstance(cache, tuple):
        return cache
    raise TypeError(f"unsupported cache type: {type(cache).__module__}.{type(cache).__name__}")


def _crop_repeat_cache(cache, prefix_length: int, batch_size: int):
    from transformers.cache_utils import DynamicCache

    legacy = _legacy_cache(cache)
    cropped = []
    for layer in legacy:
        if not isinstance(layer, (tuple, list)) or len(layer) < 2:
            raise TypeError("unsupported causal-LM cache layer")
        key, value = layer[:2]
        if key.shape[-2] < prefix_length or value.shape[-2] < prefix_length:
            raise ValueError("cache is shorter than requested prefix")
        cropped.append((
            key[..., :prefix_length, :].repeat_interleave(batch_size, dim=0).contiguous(),
            value[..., :prefix_length, :].repeat_interleave(batch_size, dim=0).contiguous(),
        ))
    return DynamicCache.from_legacy_cache(tuple(cropped))


def reference_full_prefix_scores(model, input_ids, candidate_ids: Sequence[Sequence[int]], prefix_length: int):
    """Slow reference implementation used to validate KV branching."""
    import torch

    scores = []
    prefix = input_ids[:, :prefix_length]
    with torch.inference_mode():
        for ids in candidate_ids:
            ids = tuple(int(x) for x in ids)
            if not ids:
                raise ValueError("candidate token sequence is empty")
            continuation = torch.tensor([ids[:-1]], dtype=input_ids.dtype, device=input_ids.device)
            combined = torch.cat([prefix, continuation], dim=1)
            logits = model(combined, use_cache=False).logits[0].float()
            rows = torch.arange(prefix_length - 1, prefix_length - 1 + len(ids), device=logits.device)
            targets = torch.tensor(ids, dtype=torch.long, device=logits.device)
            scores.append(torch.log_softmax(logits[rows], dim=-1).gather(1, targets[:, None]).sum())
    return torch.stack(scores).to(dtype=torch.float64)


def kv_branch_scores(
    model, input_ids, main_logits, cache, candidate_ids: Sequence[Sequence[int]],
    prefix_length: int, batch_size: int,
):
    """Score alternative continuations using a cropped and repeated prefix cache."""
    import torch

    model_type = str(getattr(model.config, "model_type", ""))
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise TypeError(f"kv_branch supports Falcon/Llama caches, got model_type={model_type!r}")
    encoded = [tuple(int(x) for x in ids) for ids in candidate_ids]
    if any(not ids for ids in encoded):
        raise ValueError("candidate token sequence is empty")
    first_logits = torch.log_softmax(main_logits[0, prefix_length - 1].float(), dim=-1)
    output = torch.empty(len(encoded), dtype=torch.float64, device=main_logits.device)
    output[:] = torch.stack([first_logits[ids[0]] for ids in encoded]).double()
    by_length: dict[int, list[int]] = defaultdict(list)
    for index, ids in enumerate(encoded):
        if len(ids) > 1:
            by_length[len(ids)].append(index)
    for length, indices in by_length.items():
        for start in range(0, len(indices), batch_size):
            chosen = indices[start : start + batch_size]
            suffix = torch.tensor(
                [encoded[index][:-1] for index in chosen],
                dtype=input_ids.dtype, device=input_ids.device,
            )
            targets = torch.tensor(
                [encoded[index][1:] for index in chosen],
                dtype=torch.long, device=input_ids.device,
            )
            branch_cache = _crop_repeat_cache(cache, prefix_length, len(chosen))
            attention_mask = torch.ones(
                (len(chosen), prefix_length + length - 1),
                dtype=torch.long, device=input_ids.device,
            )
            with torch.inference_mode():
                logits = model(
                    input_ids=suffix,
                    attention_mask=attention_mask,
                    past_key_values=branch_cache,
                    use_cache=False,
                ).logits.float()
            continuation = torch.log_softmax(logits, dim=-1).gather(
                -1, targets.unsqueeze(-1)
            ).squeeze(-1).sum(dim=1).double()
            output[torch.tensor(chosen, device=output.device)] += continuation
    return output


def sequence_scores(
    *, backend: str, model, input_ids, main_logits, cache,
    candidate_ids: Sequence[Sequence[int]], row: int, batch_size: int,
):
    prefix_length = row + 1
    if backend == "reference_full_prefix":
        return reference_full_prefix_scores(model, input_ids, candidate_ids, prefix_length)
    if backend == "kv_branch":
        return kv_branch_scores(
            model, input_ids, main_logits, cache, candidate_ids, prefix_length, batch_size
        )
    raise ValueError(f"unsupported sequence backend: {backend}")


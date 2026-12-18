"""Single-model M2 NLL scorer for the Attribution A/B controls."""

from __future__ import annotations

from typing import Any


class PromptConditionedNLLScorer:
    """Score assistant text tokens after an M2 chat-template prompt prefix.

    Prompt tokens, template-added assistant terminators, and other special tokens
    are context only; the returned mean NLL covers target-text tokens only.
    """

    def __init__(self, tokenizer: Any, model: Any, device: str):
        self.tokenizer = tokenizer
        self.model = model
        self.device = device

    @classmethod
    def from_pretrained(
        cls, model_name: str, *, device: str, model_paths: dict[str, str] | None = None
    ) -> "PromptConditionedNLLScorer":
        from prompt_ablation.core.models import ModelRegistry, load_causal_lm, load_tokenizer

        registry = ModelRegistry.from_mapping(model_paths)
        tokenizer = load_tokenizer(model_name, registry=registry)
        model = load_causal_lm(model_name, device=device, registry=registry)
        return cls(tokenizer, model, device)

    def _input_ids(self, text: str):
        return self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(self.device)

    def format_target(self, prompt: str, target_text: str):
        import torch

        if not isinstance(prompt, str) or not isinstance(target_text, str):
            raise TypeError("prompt and target_text must be strings")
        prefix_text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prefix_ids = self._input_ids(prefix_text)
        sequence_ids = self._input_ids(prefix_text + target_text)
        prefix_length = int(prefix_ids.shape[-1])
        if prefix_length == 0 or sequence_ids.shape[-1] <= prefix_length:
            raise ValueError("target text produced no tokens after the chat prompt")
        if not torch.equal(sequence_ids[:, :prefix_length], prefix_ids):
            raise ValueError(
                "M2 tokenizer does not preserve the chat-prompt token prefix; "
                "cannot identify the target-only scoring span safely"
            )
        return sequence_ids, prefix_length

    def score(self, prompt: str, target_text: str) -> float:
        import torch
        import torch.nn.functional as F

        input_ids, prefix_length = self.format_target(prompt, target_text)
        if prefix_length < 1:
            raise ValueError("causal target scoring requires a preceding context token")
        with torch.inference_mode():
            logits = self.model(input_ids).logits
            target_ids = input_ids[:, prefix_length:]
            target_logits = logits[:, prefix_length - 1 : -1, :]
            if target_logits.shape[1] != target_ids.shape[1]:
                raise ValueError("target logits and target token spans do not align")
            token_nll = F.cross_entropy(
                target_logits.float().reshape(-1, target_logits.shape[-1]),
                target_ids.reshape(-1),
                reduction="none",
            )
        score = float(token_nll.mean().item())
        if not torch.isfinite(torch.tensor(score)).item():
            raise ValueError("non-finite M2 target-text NLL")
        return score

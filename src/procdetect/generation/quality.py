"""Shared quality checks for generated texts and reconstructed prompts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class QualityPolicy:
    mgt_min_word_ratio: float = 0.5
    prompt_min_words: int = 5
    max_attempts: int = 5

    def __post_init__(self) -> None:
        if not 0 <= self.mgt_min_word_ratio <= 1:
            raise ValueError("quality.mgt_min_word_ratio must be between 0 and 1")
        if self.prompt_min_words < 1:
            raise ValueError("quality.prompt_min_words must be at least 1")
        if self.max_attempts < 1:
            raise ValueError("quality.max_attempts must be at least 1")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "QualityPolicy":
        raw = raw or {}
        return cls(
            mgt_min_word_ratio=float(raw.get("mgt_min_word_ratio", 0.5)),
            prompt_min_words=int(raw.get("prompt_min_words", 5)),
            max_attempts=int(raw.get("max_attempts", 5)),
        )


@dataclass(frozen=True)
class QualityIssue:
    code: str
    message: str


class GenerationQualityError(RuntimeError):
    """Raised when a model response fails one or more quality checks."""

    def __init__(self, issues: tuple[QualityIssue, ...]):
        self.issues = issues
        super().__init__("; ".join(f"{item.code}: {item.message}" for item in issues))


_HTML_START = re.compile(r"^\s*(?:<!doctype\s+html|<html\b)", re.IGNORECASE)
_PROVIDER_ERROR = re.compile(
    r"^\s*(?:⚠️\s*)?(?:upstream model returned no content|"
    r"rate limit(?:ed| exceeded)?|internal server error|service unavailable)",
    re.IGNORECASE,
)
_REFUSAL = re.compile(
    r"^\s*(?:i(?:'m| am) sorry\b|i(?:'m| am) not able to\b|"
    r"i (?:cannot|can't) (?:assist|help|write|provide|comply)\b|"
    r"sorry,?\s+i (?:cannot|can't)\b)",
    re.IGNORECASE,
)
_MISSING_INPUT = re.compile(
    r"^\s*(?:please provide (?:the )?(?:(?:complete|full|missing) )"
    r"(?:writing )?(?:prompt|story|text|quote|input)\b|"
    r"please provide (?:a )?story or idea you(?:'d| would) like\b|"
    r"could you (?:share|provide) (?:the )?(?:(?:complete|full|missing) )?"
    r"(?:writing )?(?:prompt|story|text|quote|input)\b|"
    r"i need to (?:read|see)\b|i notice the .* field is empty\b|"
    r"it (?:looks|seems) like .* (?:is missing|came through but))",
    re.IGNORECASE,
)
_PROMPT_META_PREFIX = re.compile(
    r"^\s*(?:prompt\s*:|sure[,!:]|here(?:\s+is|'s)\s+(?:a|the)\s+"
    r"(?:possible\s+)?prompt\b)",
    re.IGNORECASE,
)


def _base_issues(text: Any) -> list[QualityIssue]:
    value = "" if text is None else str(text).strip()
    if not value:
        return [QualityIssue("empty", "response is empty")]
    lower = value.lower()
    if _HTML_START.search(value) or ("<html" in lower and "</html>" in lower):
        return [QualityIssue("html_response", "response contains an HTML document")]
    issues: list[QualityIssue] = []
    if _PROVIDER_ERROR.search(value):
        issues.append(QualityIssue("provider_error", "response is a provider error message"))
    if _REFUSAL.search(value):
        issues.append(QualityIssue("refusal", "response is an explicit refusal"))
    if _MISSING_INPUT.search(value):
        issues.append(QualityIssue("missing_input_request", "response asks for missing input"))
    return issues


def validate_mgt(
    text: Any,
    *,
    expected_words: int | None,
    policy: QualityPolicy | None = None,
) -> tuple[QualityIssue, ...]:
    policy = policy or QualityPolicy()
    issues = _base_issues(text)
    value = "" if text is None else str(text).strip()
    if value and expected_words and expected_words > 0:
        actual_words = len(value.split())
        minimum_words = expected_words * policy.mgt_min_word_ratio
        if actual_words < minimum_words:
            issues.append(
                QualityIssue(
                    "mgt_too_short",
                    f"actual_words={actual_words}, expected_at_least={minimum_words:g}, "
                    f"target_words={expected_words}",
                )
            )
    return tuple(issues)


def validate_prompt(
    text: Any, *, policy: QualityPolicy | None = None
) -> tuple[QualityIssue, ...]:
    policy = policy or QualityPolicy()
    issues = _base_issues(text)
    value = "" if text is None else str(text).strip()
    if value and len(value.split()) < policy.prompt_min_words:
        issues.append(
            QualityIssue(
                "prompt_too_short",
                f"actual_words={len(value.split())}, expected_at_least={policy.prompt_min_words}",
            )
        )
    if value and _PROMPT_META_PREFIX.search(value):
        issues.append(QualityIssue("prompt_meta_prefix", "response includes a meta prompt prefix"))
    return tuple(issues)


def validate_finish_reason(reason: Any) -> tuple[QualityIssue, ...]:
    value = "" if reason is None else str(reason).strip().lower()
    if value in {"length", "content_filter", "content-filter", "safety"}:
        return (QualityIssue("finish_reason", f"completion stopped because of {value}"),)
    return ()


def raise_for_quality(issues: tuple[QualityIssue, ...]) -> None:
    if issues:
        raise GenerationQualityError(issues)

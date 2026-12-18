from procdetect.generation.mgt_generation import run_with_retries
from procdetect.generation.quality import (
    GenerationQualityError,
    QualityPolicy,
    validate_mgt,
    validate_prompt,
)


def test_mgt_length_boundary_and_conservative_patterns():
    policy = QualityPolicy(mgt_min_word_ratio=0.5)
    assert any(
        item.code == "mgt_too_short"
        for item in validate_mgt("one two three four", expected_words=10, policy=policy)
    )
    assert not validate_mgt(
        "one two three four five", expected_words=10, policy=policy
    )
    assert not validate_mgt(
        "The character was unable to leave the room but kept trying.",
        expected_words=10,
        policy=policy,
    )
    assert any(
        item.code == "refusal"
        for item in validate_mgt(
            "I'm sorry, but I can't assist with that request.",
            expected_words=8,
            policy=policy,
        )
    )
    assert any(
        item.code == "provider_error"
        for item in validate_mgt(
            "Upstream model returned no content. Possible reason: rate limit exceeded.",
            expected_words=8,
            policy=policy,
        )
    )


def test_prompt_conservative_validation():
    policy = QualityPolicy(prompt_min_words=5)
    assert not validate_prompt("Write a concise scientific article summary.", policy=policy)
    assert any(
        item.code == "prompt_too_short"
        for item in validate_prompt("Write a summary.", policy=policy)
    )
    assert any(
        item.code == "prompt_meta_prefix"
        for item in validate_prompt(
            "Prompt: Write a concise scientific article summary.", policy=policy
        )
    )
    assert any(
        item.code == "missing_input_request"
        for item in validate_prompt(
            "Please provide the complete story before I continue.", policy=policy
        )
    )


def test_quality_failures_are_retried_until_valid():
    calls = []

    def operation():
        calls.append(1)
        return "too short" if len(calls) < 3 else "one two three four five"

    result = run_with_retries(
        operation,
        retries=5,
        validator=lambda text: validate_mgt(text, expected_words=10),
    )
    assert result == "one two three four five"
    assert len(calls) == 3


def test_quality_failure_raises_after_five_attempts():
    calls = []

    def operation():
        calls.append(1)
        return "too short"

    try:
        run_with_retries(
            operation,
            retries=5,
            validator=lambda text: validate_mgt(text, expected_words=10),
        )
    except GenerationQualityError as exc:
        assert "mgt_too_short" in str(exc)
    else:
        raise AssertionError("expected GenerationQualityError")
    assert len(calls) == 5

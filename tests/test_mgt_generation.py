import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from procdetect.generation.mgt_generation import (
    MGTGenerationConfig,
    build_generation_prompt,
    build_openai_mgt_generator,
    build_output_record,
    clean_generated_text,
    extract_completion_content,
    generate_local_text,
    generate_domain_file,
    generation_filename,
    is_valid_generated_text,
    load_mgt_config,
    resolve_api_base_url,
    run_with_retries,
)
from procdetect.generation.quality import QualityPolicy

TEST_QUALITY = QualityPolicy(mgt_min_word_ratio=0, prompt_min_words=1)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_record(index, *, subset="main"):
    return {"id": index, "prompt": f"Prompt {index}", "HWT": f"Human text {index}", "MGT": f"Original machine text {index}"}



def test_build_generation_prompt_uses_domain_specific_instruction_and_length():
    xsum_prompt = build_generation_prompt("xsum", "A short summary", 220)
    arxiv_prompt = build_generation_prompt("arxiv", "A paper title", 180)
    writing_prompt = build_generation_prompt("writing_prompt", "A story setup", 300)

    assert "write a news article of about 220 words" in xsum_prompt
    assert "news article summary: A short summary" in xsum_prompt
    assert "write an academic article abstract of about 180 words" in arxiv_prompt
    assert "title: A paper title" in arxiv_prompt
    assert "write a story of about 300 words" in writing_prompt
    assert "writing prompt: A story setup" in writing_prompt


def test_build_generation_prompt_rejects_unknown_domain():
    with pytest.raises(ValueError, match="unsupported domain"):
        build_generation_prompt("unknown", "prompt", 100)


def test_clean_generated_text_strips_user_suffix_only():
    assert clean_generated_text("  generated text\nUser  ") == "generated text"
    assert clean_generated_text("generated User text") == "generated User text"


def test_output_filename_uses_domain_and_generator_name():
    assert generation_filename("xsum", "gpt-4o") == "xsum_gpt-4o.json"
    assert generation_filename("arxiv", "local/phi-4") == "arxiv_phi-4.json"


def test_build_output_record_keeps_public_fields():
    out = build_output_record(source_record(7), mgt="machine text", generator_name="gpt-4o", generation_mode="api")
    assert out == {"id": 7, "prompt": "Prompt 7", "HWT": "Human text 7", "MGT": "machine text", "generator": "gpt-4o"}



def test_extract_completion_content_accepts_proxy_string_response():
    assert extract_completion_content("proxy generated text") == "proxy generated text"


def test_extract_completion_content_accepts_openai_object_response():
    class FakeMessage:
        content = "object generated text"

    class FakeChoice:
        message = FakeMessage()

    response = type("Response", (), {"choices": [FakeChoice()]})()

    assert extract_completion_content(response) == "object generated text"


def test_build_openai_generator_uses_chat_completions_parameters(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret-key")
    calls = []

    class FakeMessage:
        content = "api generated text"

    class FakeChoice:
        message = FakeMessage()

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return type("Response", (), {"choices": [FakeChoice()]})()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    created = []

    def client_factory(**kwargs):
        created.append(kwargs)
        return FakeClient()

    generator = build_openai_mgt_generator(
        api_model="gpt-4o",
        api_key_env="OPENAI_API_KEY",
        base_url="https://proxy.example/v1",
        temperature=0.2,
        max_tokens=777,
        timeout=30,
        client_factory=client_factory,
    )

    assert generator("Write something") == "api generated text"
    assert created == [{"api_key": "secret-key", "base_url": "https://proxy.example/v1", "timeout": 30}]
    assert calls == [
        {
            "model": "gpt-4o",
            "temperature": 0.2,
            "max_tokens": 777,
            "stream": False,
            "messages": [{"role": "user", "content": "Write something"}],
        }
    ]


def test_build_openai_generator_passes_optional_reasoning_effort(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret-key")
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return {"choices": [{"message": {"content": "generated text"}}]}

    class FakeClient:
        chat = type("FakeChat", (), {"completions": FakeCompletions()})()

    generator = build_openai_mgt_generator(
        api_model="gemini-2.5-flash",
        reasoning_effort="none",
        client_factory=lambda **kwargs: FakeClient(),
    )

    assert generator("Write something") == "generated text"
    assert calls[0]["reasoning_effort"] == "none"


def test_build_openai_generator_requires_api_key(monkeypatch):
    monkeypatch.delenv("MISSING_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="missing API key environment variable: MISSING_API_KEY"):
        build_openai_mgt_generator(api_model="gpt-4o", api_key_env="MISSING_API_KEY")


def test_generate_local_text_uses_chat_template_when_available():
    class FakeInputs(dict):
        input_ids = [[1, 2]]

        def to(self, device):
            self["device"] = device
            return self

    class FakeTokenizer:
        eos_token_id = 99

        def __init__(self):
            self.formatted = None

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            self.formatted = (messages, tokenize, add_generation_prompt)
            return "CHAT: Write something"

        def __call__(self, texts, return_tensors):
            assert texts == ["CHAT: Write something"]
            assert return_tensors == "pt"
            return FakeInputs(input_ids=[[1, 2]])

        def batch_decode(self, generated_ids, skip_special_tokens=True):
            assert generated_ids == [[3, 4]]
            return [" generated locally\nUser "]

    class FakeModel:
        device = "cuda:0"

        def generate(self, **kwargs):
            assert kwargs["max_new_tokens"] == 128
            assert kwargs["temperature"] == 0.3
            assert kwargs["do_sample"] is True
            assert kwargs["pad_token_id"] == 99
            return [[1, 2, 3, 4]]

    tokenizer = FakeTokenizer()

    result = generate_local_text(
        "Write something",
        tokenizer=tokenizer,
        model=FakeModel(),
        max_new_tokens=128,
        temperature=0.3,
    )

    assert result == "generated locally"
    assert tokenizer.formatted[0] == [{"role": "user", "content": "Write something"}]


def test_generate_local_text_falls_back_to_plain_prompt_without_chat_template():
    class FakeInputs(dict):
        input_ids = [[10]]

        def to(self, device):
            return self

    class FakeTokenizer:
        eos_token_id = 0

        def __call__(self, texts, return_tensors):
            assert texts == ["Plain prompt"]
            return FakeInputs(input_ids=[[10]])

        def batch_decode(self, generated_ids, skip_special_tokens=True):
            return ["plain output"]

    class FakeModel:
        device = "cpu"

        def generate(self, **kwargs):
            return [[10, 11]]

    assert generate_local_text(
        "Plain prompt",
        tokenizer=FakeTokenizer(),
        model=FakeModel(),
        max_new_tokens=64,
        temperature=0.7,
    ) == "plain output"


def test_generate_domain_file_filters_subset_and_text_num_and_resumes(tmp_path):
    source_dir = tmp_path / "human_sources"
    output_dir = tmp_path / "generated"
    write_json(
        source_dir / "xsum_gpt-4o.json",
        [source_record(0), source_record(1), source_record(2, subset="reserve")],
    )
    write_json(
        output_dir / "xsum_gpt-4o.json",
        [
            build_output_record(
                source_record(0),
                mgt="already generated",
                generator_name="gpt-4o",
                generation_mode="api",
            )
        ],
    )
    prompts = []

    def generator(prompt: str) -> str:
        prompts.append(prompt)
        return "new machine text"

    stats = generate_domain_file(
        domain="xsum",
        source_dir=source_dir,
        output_dir=output_dir,
        subsets=["main"],
        text_num=2,
        generator=generator,
        generator_name="gpt-4o",
        generation_mode="api",
        quality_policy=TEST_QUALITY,
    )

    output = read_json(output_dir / "xsum_gpt-4o.json")
    assert stats.total == 2
    assert stats.skipped == 1
    assert stats.generated == 1
    assert len(prompts) == 1
    assert [item["id"] for item in output] == [0, 1]
    assert output[0]["MGT"] == "already generated"
    assert output[1]["MGT"] == "new machine text"


def test_generate_domain_file_regenerates_invalid_existing_html_output(tmp_path):
    source_dir = tmp_path / "human_sources"
    output_dir = tmp_path / "generated"
    write_json(source_dir / "xsum_gpt-4o.json", [source_record(0)])
    write_json(
        output_dir / "xsum_gpt-4o.json",
        [
            build_output_record(
                source_record(0),
                mgt='<!doctype html><html><title>API Gateway</title></html>',
                generator_name="gpt-4o",
                generation_mode="api",
            )
        ],
    )

    stats = generate_domain_file(
        domain="xsum",
        source_dir=source_dir,
        output_dir=output_dir,
        subsets=["main"],
        text_num=1,
        generator=lambda prompt: "replacement machine text",
        generator_name="gpt-4o",
        generation_mode="api",
        quality_policy=TEST_QUALITY,
    )

    output = read_json(output_dir / "xsum_gpt-4o.json")
    assert stats.skipped == 0
    assert stats.generated == 1
    assert output[0]["MGT"] == "replacement machine text"


def test_generate_domain_file_rejects_source_mismatch(tmp_path):
    source_dir, output_dir = tmp_path / "data", tmp_path / "generated"
    write_json(source_dir / "xsum_gpt-4o.json", [source_record(0)])
    old = {**source_record(0), "HWT": "Different source text", "generator": "gpt-4o"}
    write_json(output_dir / "xsum_gpt-4o.json", [old])
    with pytest.raises(ValueError, match="inputs differ"):
        generate_domain_file(domain="xsum", source_dir=source_dir, output_dir=output_dir, subsets=[], text_num=1, generator=lambda _: "valid text", generator_name="gpt-4o", generation_mode="api", quality_policy=TEST_QUALITY)



def test_generate_domain_file_keeps_partial_output_when_generation_fails(tmp_path):
    source_dir = tmp_path / "human_sources"
    output_dir = tmp_path / "generated"
    write_json(source_dir / "xsum_gpt-4o.json", [source_record(0), source_record(1)])

    def generator(prompt: str) -> str:
        if "Prompt 1" in prompt:
            raise RuntimeError("api failed")
        return "first machine text"

    stats = generate_domain_file(
        domain="xsum",
        source_dir=source_dir,
        output_dir=output_dir,
        subsets=["main"],
        text_num=2,
        generator=generator,
        generator_name="gpt-4o",
        generation_mode="api",
        show_progress=False,
        quality_policy=TEST_QUALITY,
    )

    partial = read_json(output_dir / "xsum_gpt-4o.json")
    assert len(partial) == 2
    assert partial[0]["MGT"] == "first machine text"
    assert partial[1]["MGT"] is None
    assert partial[1]["generation_status"] == "failed"
    assert partial[1]["generation_attempts"] == 1
    assert "api failed" in partial[1]["generation_failure_reason"]
    assert stats.failed == 1
    assert stats.failed_ids == (1,)


def test_resolve_api_base_url_adds_v1_for_host_only_url(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.example.com")

    assert resolve_api_base_url(None, "OPENAI_BASE_URL") == "https://api.example.com/v1"
    assert resolve_api_base_url("https://api.example.com", "OPENAI_BASE_URL") == "https://api.example.com/v1"
    assert resolve_api_base_url("https://api.example.com/v1", "OPENAI_BASE_URL") == "https://api.example.com/v1"


def test_html_response_is_not_valid_generated_text():
    assert not is_valid_generated_text('<!doctype html><html><head><title>API Gateway</title></head></html>')
    assert not is_valid_generated_text('<html><body>login</body></html>')
    assert is_valid_generated_text('This is a normal generated abstract.')


def test_run_with_retries_retries_empty_response_and_errors():
    calls = []

    def operation():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("temporary")
        if len(calls) == 2:
            return "   "
        return "ok"

    assert run_with_retries(operation, retries=3) == "ok"
    assert len(calls) == 3


def test_run_with_retries_raises_after_exhaustion():
    with pytest.raises(RuntimeError, match="empty generation response"):
        run_with_retries(lambda: "", retries=1)


def test_resolve_api_base_url_prefers_explicit_then_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example/v1")

    assert resolve_api_base_url("https://explicit.example/v1", "OPENAI_BASE_URL") == (
        "https://explicit.example/v1"
    )
    assert resolve_api_base_url(None, "OPENAI_BASE_URL") == "https://env.example/v1"
    assert resolve_api_base_url(None, None) is None


def test_load_config_resolves_paths_and_api_defaults(tmp_path):
    config_path = tmp_path / "configs" / "experiments" / "mgt_api.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        "\n".join(
            [
                "name: mgt_api",
                "source_dir: datasets/human_sources",
                "output_dir: datasets/generated_texts/api/gpt-4o",
                "mode: api",
                "domains: [xsum]",
                "subsets: [main]",
                "text_num: 1000",
                "api:",
                "  model: gpt-4o",
                "  key_env: CUSTOM_API_KEY",
            ]
        ),
        encoding="utf-8",
    )

    config = load_mgt_config(config_path, repo_root=tmp_path)

    assert config == MGTGenerationConfig(
        name="mgt_api",
        source_dir=tmp_path / "datasets" / "human_sources",
        output_dir=tmp_path / "datasets" / "generated_texts" / "api" / "gpt-4o",
        mode="api",
        domains=["xsum"],
        subsets=["main"],
        text_num=1000,
        api_model="gpt-4o",
        api_key_env="CUSTOM_API_KEY",
    )


def test_load_config_reads_api_concurrency(tmp_path):
    config_path = tmp_path / "configs" / "experiments" / "mgt_api.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        "\n".join(
            [
                "name: mgt_api",
                "output_dir: datasets/generated_texts/api/claude",
                "mode: api",
                "text_num: 1000",
                "api:",
                "  model: claude-3-5-sonnet-20241022",
                "  concurrency: 10",
                "  reasoning_effort: none",
            ]
        ),
        encoding="utf-8",
    )

    config = load_mgt_config(config_path, repo_root=tmp_path)

    assert config.api_concurrency == 10
    assert config.api_reasoning_effort == "none"


def test_load_config_rejects_invalid_api_concurrency(tmp_path):
    config_path = tmp_path / "configs" / "experiments" / "mgt_api.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        "\n".join(
            [
                "name: mgt_api",
                "output_dir: datasets/generated_texts/api/claude",
                "mode: api",
                "api:",
                "  model: claude-3-5-sonnet-20241022",
                "  concurrency: 0",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="api.concurrency must be at least 1"):
        load_mgt_config(config_path, repo_root=tmp_path)


def test_api_generation_respects_concurrency_and_preserves_source_order(tmp_path):
    source_dir = tmp_path / "human_sources"
    output_dir = tmp_path / "generated"
    write_json(source_dir / "xsum_gpt-4o.json", [source_record(i) for i in range(20)])
    active = 0
    maximum_active = 0
    lock = threading.Lock()

    def generator(prompt: str) -> str:
        nonlocal active, maximum_active
        source_id = int(prompt.rsplit("Prompt ", 1)[1].split("\n", 1)[0])
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep((20 - source_id) * 0.001)
        with lock:
            active -= 1
        return f"machine text {source_id}"

    stats = generate_domain_file(
        domain="xsum",
        source_dir=source_dir,
        output_dir=output_dir,
        subsets=["main"],
        text_num=20,
        generator=generator,
        generator_name="claude-3-5-sonnet-20241022",
        generation_mode="api",
        retries=1,
        concurrency=10,
        show_progress=False,
        quality_policy=TEST_QUALITY,
    )

    output = read_json(output_dir / "xsum_claude-3-5-sonnet-20241022.json")
    assert 1 < maximum_active <= 10
    assert [item["id"] for item in output] == list(range(20))
    assert stats.generated == 20
    assert stats.failed == 0


def test_api_generation_continues_after_exhausted_failure(tmp_path):
    source_dir = tmp_path / "human_sources"
    output_dir = tmp_path / "generated"
    write_json(source_dir / "xsum_gpt-4o.json", [source_record(i) for i in range(3)])

    def generator(prompt: str) -> str:
        if "Prompt 1" in prompt:
            raise RuntimeError("api failed")
        return "machine text"

    stats = generate_domain_file(
        domain="xsum",
        source_dir=source_dir,
        output_dir=output_dir,
        subsets=["main"],
        text_num=3,
        generator=generator,
        generator_name="claude-3-5-sonnet-20241022",
        generation_mode="api",
        retries=1,
        concurrency=2,
        show_progress=False,
        quality_policy=TEST_QUALITY,
    )

    output = read_json(output_dir / "xsum_claude-3-5-sonnet-20241022.json")
    assert [item["id"] for item in output] == [0, 1, 2]
    assert output[1]["MGT"] is None
    assert stats.generated == 2
    assert stats.failed == 1
    assert stats.failed_ids == (1,)


def test_progress_counts_skipped_successful_and_failed_records(tmp_path, monkeypatch):
    source_dir = tmp_path / "human_sources"
    output_dir = tmp_path / "generated"
    records = [source_record(i) for i in range(3)]
    write_json(source_dir / "xsum_gpt-4o.json", records)
    write_json(
        output_dir / "xsum_claude-3-5-sonnet-20241022.json",
        [
            build_output_record(
                records[0],
                mgt="existing machine text",
                generator_name="claude-3-5-sonnet-20241022",
                generation_mode="api",
            )
        ],
    )
    progress = {"total": 0, "advanced": 0, "title": ""}

    @contextmanager
    def fake_alive_bar(total, *, title, enrich_print):
        progress.update(total=total, title=title)

        def advance(count=1):
            progress["advanced"] += count

        yield advance

    monkeypatch.setattr(
        "procdetect.generation.mgt_generation.alive_bar", fake_alive_bar
    )

    stats = generate_domain_file(
        domain="xsum",
        source_dir=source_dir,
        output_dir=output_dir,
        subsets=["main"],
        text_num=3,
        generator=lambda prompt: (_ for _ in ()).throw(RuntimeError("failed"))
        if "Prompt 2" in prompt
        else "new machine text",
        generator_name="claude-3-5-sonnet-20241022",
        generation_mode="api",
        retries=1,
        concurrency=2,
        show_progress=True,
        quality_policy=TEST_QUALITY,
    )

    assert progress == {
        "total": 3,
        "advanced": 3,
        "title": "xsum [claude-3-5-sonnet-20241022]",
    }
    assert (stats.skipped, stats.generated, stats.failed) == (1, 1, 1)









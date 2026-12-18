import json
from pathlib import Path

import pytest

from procdetect.generation.prompt_reconstruction import (
    build_openai_prompt_generator,
    generate_local_prompt,
    generate_prompt_file,
    load_prompt_config,
)
from procdetect.generation.quality import QualityPolicy

TEST_PROMPT_QUALITY = QualityPolicy(prompt_min_words=2)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    for item in data:
        if "HWT" in item:
            item.setdefault("prompt", "Original instruction")
    path.write_text(json.dumps(data), encoding="utf-8")



def read_records(path: Path):
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_openai_prompt_generator_uses_configured_request(monkeypatch):
    monkeypatch.setenv("PROMPT_API_KEY", "secret")
    created = []
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return {"choices": [{"message": {"content": "  Write a report.  "}}]}

    class FakeClient:
        chat = type("FakeChat", (), {"completions": FakeCompletions()})()

    def client_factory(**kwargs):
        created.append(kwargs)
        return FakeClient()

    generator = build_openai_prompt_generator(
        api_model="gpt-4o",
        api_key_env="PROMPT_API_KEY",
        base_url="https://proxy.example/v1",
        temperature=0.2,
        max_tokens=123,
        timeout=30,
        client_factory=client_factory,
    )

    assert generator("Source text") == "Write a report."
    assert created == [
        {
            "api_key": "secret",
            "base_url": "https://proxy.example/v1",
            "timeout": 30,
        }
    ]
    assert calls[0]["model"] == "gpt-4o"
    assert calls[0]["temperature"] == 0.2
    assert calls[0]["max_tokens"] == 123
    assert calls[0]["messages"][1]["content"] == "Text: Source text\nPrompt: "


def test_openai_prompt_generator_requires_key(monkeypatch):
    monkeypatch.delenv("MISSING_PROMPT_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MISSING_PROMPT_KEY"):
        build_openai_prompt_generator(
            api_model="gpt-4o", api_key_env="MISSING_PROMPT_KEY"
        )


def test_generate_local_prompt_uses_chat_template_and_generation_options():
    class FakeInputs(dict):
        input_ids = [[1, 2]]

        def to(self, device):
            self["device"] = device
            return self

    class FakeTokenizer:
        eos_token_id = 99

        def __init__(self):
            self.messages = None

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            self.messages = messages
            assert tokenize is False
            assert add_generation_prompt is True
            return "formatted chat"

        def __call__(self, texts, return_tensors):
            assert texts == ["formatted chat"]
            assert return_tensors == "pt"
            return FakeInputs(input_ids=[[1, 2]])

        def batch_decode(self, token_ids, skip_special_tokens):
            assert token_ids == [[3, 4]]
            assert skip_special_tokens is True
            return ["  reconstructed prompt  "]

    class FakeModel:
        device = "cuda:0"

        def generate(self, **kwargs):
            assert kwargs["device"] == "cuda:0"
            assert kwargs["max_new_tokens"] == 128
            assert kwargs["temperature"] == 0.3
            assert kwargs["do_sample"] is True
            assert kwargs["pad_token_id"] == 99
            return [[1, 2, 3, 4]]

    tokenizer = FakeTokenizer()
    result = generate_local_prompt(
        "source text",
        tokenizer=tokenizer,
        model=FakeModel(),
        temperature=0.3,
        max_new_tokens=128,
    )

    assert result == "reconstructed prompt"
    assert tokenizer.messages[1] == {"role": "user", "content": "source text"}


def test_generate_prompt_file_resumes_fields_by_id(tmp_path):
    data_dir = tmp_path / "datasets"
    write_json(
        data_dir / "xsum_gpt-4o.json",
        [
            {"id": 10, "HWT": "human ten", "MGT": "machine ten"},
            {"id": 20, "HWT": "human twenty", "MGT": "machine twenty"},
        ],
    )
    output_path = data_dir / "prompts" / "api" / "xsum_gpt-4o.json"
    write_json(
        output_path,
        [
            {"id": 20, "HWT_prompt": "existing HWT", "MGT_prompt": None},
            {"id": 10, "HWT_prompt": None, "MGT_prompt": "existing MGT"},
        ],
    )
    calls = []

    def generator(text):
        calls.append(text)
        return f"prompt for {text}"

    stats = generate_prompt_file(
        data_dir=data_dir,
        prompt_source="api",
        dataset="xsum",
        llm="gpt-4o",
        text_num=2,
        generator=generator,
        show_progress=False,
        quality_policy=TEST_PROMPT_QUALITY,
    )

    assert calls == ["human ten", "machine twenty"]
    assert stats.generated == 2
    assert stats.skipped == 2
    assert stats.failed == 0
    assert [{k: row[k] for k in ("id", "HWT_prompt", "MGT_prompt")} for row in read_records(output_path)] == [
        {
            "id": 10,
            "HWT_prompt": "prompt for human ten",
            "MGT_prompt": "existing MGT",
        },
        {
            "id": 20,
            "HWT_prompt": "existing HWT",
            "MGT_prompt": "prompt for machine twenty",
        },
    ]


def test_generate_prompt_file_rejects_unaligned_existing_id(tmp_path):
    data_dir = tmp_path / "datasets"
    write_json(
        data_dir / "arxiv_phi-4.json",
        [{"id": 1, "HWT": "human", "MGT": "machine"}],
    )
    write_json(
        data_dir / "prompts" / "api" / "arxiv_phi-4.json",
        [{"id": 999, "HWT_prompt": "h", "MGT_prompt": "m"}],
    )

    with pytest.raises(ValueError, match="unknown id"):
        generate_prompt_file(
            data_dir=data_dir,
            prompt_source="api",
            dataset="arxiv",
            llm="phi-4",
            text_num=1,
            generator=lambda text: text,
            show_progress=False,
        )


def test_failed_prompt_is_checkpointed_and_reported(tmp_path):
    data_dir = tmp_path / "datasets"
    write_json(
        data_dir / "writing_prompt_phi-4.json",
        [{"id": 0, "HWT": "human", "MGT": "machine"}],
    )

    def generator(text):
        if text == "machine":
            raise RuntimeError("provider failure")
        return "human prompt"

    stats = generate_prompt_file(
        data_dir=data_dir,
        prompt_source="api",
        dataset="writing_prompt",
        llm="phi-4",
        text_num=1,
        generator=generator,
        retries=2,
        show_progress=False,
        quality_policy=TEST_PROMPT_QUALITY,
    )

    output = read_records(stats.output_path)
    assert output[0]["HWT_prompt"] == "human prompt"
    assert output[0]["MGT_prompt"] is None
    assert stats.failed_items == ("0:MGT_prompt",)


def test_load_prompt_config_resolves_paths_and_options(tmp_path):
    config_path = tmp_path / "configs" / "experiments" / "prompt.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        """
name: prompt_test
data_dir: datasets
prompt_source: local/falcon
mode: local
datasets: [arxiv]
llms: [gpt-4o]
local:
  model_name: falcon
  model_path: /models/falcon
  temperature: 0.4
  max_new_tokens: 256
  torch_dtype: bfloat16
""".strip(),
        encoding="utf-8",
    )

    config = load_prompt_config(config_path, repo_root=tmp_path)

    assert config.data_dir == tmp_path / "datasets"
    assert config.local_model_name == "falcon"
    assert config.local_model_path == "/models/falcon"
    assert config.local_temperature == 0.4
    assert config.local_max_new_tokens == 256
    assert config.local_torch_dtype == "bfloat16"

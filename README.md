# ProCDetect

Official implementation of ProCDetect: prompt reconstruction and probability correction for zero-shot detection of machine-generated text.

## Installation and Setup

Python 3.10 or newer is required. Run all installation and experiment commands from the repository root.

### Option 1: Standard Installation (Recommended)

```bash
# 1. (Optional) Install PyTorch matching your hardware (see https://pytorch.org/)
# pip install torch

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install the package in editable mode
pip install -e .
```

### Option 2: Using uv (Fast)

```bash
uv pip install -r requirements.txt
uv pip install -e .
```

The supplied detector configurations use `cuda:0` by default. For CPU runs, copy a configuration and change `device` to `cpu`; large models may require substantial memory.

## Quickstart & Verification

Run lightweight smoke verification and test suites directly:

```bash
python scripts/run_revise.py --config configs/detection/revise_api_smoke.yaml
python scripts/evaluate.py --results outputs/results/revise/api/smoke
python scripts/run_baseline.py --method fast_detect_gpt --config configs/detection/fast_detect_analytic_smoke.yaml
pytest -p no:cacheprovider
```

Model downloads may require Hugging Face access approval. Map full model identifiers to existing checkpoints using `model_paths`, manually merged from [configs/local.example.yaml](configs/local.example.yaml). Configuration paths are located as supplied by the caller; project-relative paths inside configurations resolve from the repository root.

## Included content

The project includes 12 evaluation datasets of 1,000 HWT/MGT pairs each and 36 reconstructed-prompt files. Domains are ArXiv abstracts, WritingPrompts stories, and XSum news articles. Generators are GPT-4o, Gemini 2.5 Flash, Phi-4, and Claude 3.5 Sonnet. Every asset is a UTF-8 JSON array. Reconstructors are GPT-3.5 Turbo via API, Falcon3-3B-Instruct, and Falcon3-7B-Instruct.

Methods include ProCDetect/Revise, DetectGPT, NPR, Fast-DetectGPT, Binoculars, Preference Divergence, and token statistics. Nine experiment workspaces provide configuration/input verification, scoring, and table/text reports.

- [Installation and API setup](docs/installation.md)
- [Quickstart and command reference](docs/quickstart.md)
- [Data contract](docs/data_format.md) and [sources](datasets/DATA_SOURCES.md)
- [Methods and score directions](docs/methods.md)
- [Experiment dependencies and run order](experiments/README.md)

Generated data and scores go to separate output directories. Generation resumes by ID and retains existing valid records on provider failure. Use `--overwrite` to regenerate selected records or replace scoring outputs explicitly. Smoke and formal configurations write to separate directories.

## Citation and licenses

Citation metadata will be provided upon official publication of the paper. The project code uses the [MIT license](LICENSE); incorporated third-party components retain the licenses under [third_party](third_party). Dataset and model use remains subject to the respective source terms described in [DATA_SOURCES.md](datasets/DATA_SOURCES.md).

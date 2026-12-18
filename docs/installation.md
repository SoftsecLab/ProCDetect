# Installation

Run commands from the repository root. Python >= 3.10 is required. Installation and data verification do not require a GPU; large-model experiments usually do.

## Setting Up Environment

### Option 1: Using pip (Standard)

```bash
# 1. Install PyTorch matching your hardware (see https://pytorch.org/)
# pip install torch

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install procdetect package in editable mode
pip install -e .
```

### Option 2: Using uv

```bash
uv pip install -r requirements.txt
uv pip install -e .
```

## Models

Configurations use full Hugging Face model identifiers. Some model repositories require authentication or acceptance of their terms. Add `model_paths` entries to the selected config to use local checkpoints. [local.example.yaml](../configs/local.example.yaml) is a manual merge example, not an automatically loaded override. For experiments, put mappings inside the relevant `models` or `scoring` section, or each efficiency benchmark method.

Do not substitute arbitrary model pairs: Fast-DetectGPT sampling/scoring probabilities and Binoculars observer/performer probabilities require compatible tokenization and vocabulary. Revise and its alignment experiments explicitly handle cross-vocabulary pairs.

## APIs

All hosted generation adapters use the OpenAI-compatible chat-completions protocol. Export credentials before invoking generation:

```bash
export OPENAI_API_KEY='your-key'
export OPENAI_BASE_URL='https://your-compatible-endpoint/v1'
```

`OPENAI_BASE_URL` is optional for OpenAI models. The shipped Claude and Gemini configurations require a gateway exposing those model identifiers through this protocol; they do not call native Anthropic/Google APIs. Prompt API reconstruction uses `gpt-3.5-turbo`. `.env.example` lists variable names; the application does not automatically load `.env` files.

## Verify

```bash
pytest -p no:cacheprovider
python experiments/prompt_ablation/scripts/run.py --config experiments/prompt_ablation/configs/smoke.yaml --stage verify
```

The second command checks local data and configuration without loading models or contacting an API. Experiments consuming scores also require their producer results before `verify` can succeed.

# Reconstructed prompts

| Source key | Location | Reconstructor |
|---|---|---|
| `api` | `prompts/api/` | `gpt-3.5-turbo` through OpenAI-compatible API |
| `local/falcon3-3b-instruct` | `prompts/local/falcon3-3b-instruct/` | `tiiuae/Falcon3-3B-Instruct` |
| `local/falcon3-7b-instruct` | `prompts/local/falcon3-7b-instruct/` | `tiiuae/Falcon3-7B-Instruct` |

Each group contains the same 12 dataset filenames and 1,000 ordered IDs per file. Each object has `id`, `HWT_prompt`, `MGT_prompt`, and the source key in `reconstructor`. HWT and MGT prompts are reconstructed separately from their respective text. The original generation prompt remains in the paired dataset's `prompt` field.

New reconstruction outputs go to `outputs/generated_prompts/` and retain recovery metadata; the included benchmark prompt files contain only the four contract fields. Source labels identify the supplied reconstruction settings; hosted models may change, so rerunning an API need not reproduce the included strings.

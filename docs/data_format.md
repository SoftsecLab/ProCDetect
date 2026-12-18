# Data and result contracts

## Evaluation assets

Every `datasets/<domain>_<generator>.json` is a UTF-8 JSON array of 1,000 objects:

```json
[{"id": 0, "prompt": "Original generation instruction", "HWT": "Human text", "MGT": "Machine text", "generator": "gpt-4o"}]
```

The snippet illustrates fields only. Actual IDs, text, ordering and pairing are preserved from the supplied evaluation data; IDs must be unique integers and are not assumed to start at zero. `prompt` is the title (ArXiv), story prompt (WritingPrompts), or summary used to generate a news article (XSum). HWT is the abstract, story, or **article**, respectively.

Prompt files have the same filenames and ordered IDs:

```json
[{"id": 0, "HWT_prompt": "Reconstruction from HWT", "MGT_prompt": "Reconstruction from MGT", "reconstructor": "api"}]
```

Sources are `api`, `local/falcon3-3b-instruct`, `local/falcon3-7b-instruct`, under `datasets/prompts/`. Each field must be a nonempty string. There are 12 data arrays and 36 prompt arrays, containing 12,000 text pairs and 72,000 reconstructed prompts. The shipped files contain the contract fields only. Newly generated files may additionally record input/settings and generation status to support recovery.

`procdetect.data.load_dataset`, `load_prompt_records`, and `load_dataset_with_prompts` are the shared loaders. Only `.json` arrays are accepted. Checks cover fields, valid text, ID uniqueness and ordered prompt alignment. No external manifest is needed.

## Score results

Single-method results contain `info`, `predictions.HWT`, `predictions.MGT`, and `raw_results`. Raw records preserve the input `id`, text, and `HWT_crit`/`MGT_crit`; prediction order matches raw-record order. Settings identify models, sampling, data and prompt source. `positive_class` is `HWT` or `MGT`; `score_direction` is `higher_is_human` or `higher_is_machine` consistently. Values can be stored at top level or in `info`.

`procdetect.evaluation.results.read_result(path, condition=None)` validates paired IDs, finite scores and direction. Multi-condition experiments retain their `conditions` and raw-record structure; select a condition rather than flattening unrelated results. Statistical consumers align by IDs and verify matching texts/prompts and scoring settings where required.

## Paths and outputs

Paths inside project configs resolve from the repository root; the CLI resolves `--config` at the caller-provided location. Formal and smoke outputs are isolated. Generated and scored results are runtime artifacts, not distributed benchmark inputs. Fresh results can feed downstream analyses directly whenever their data, IDs and scoring settings match.

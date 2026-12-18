# Evaluation datasets

The release contains 12 paired JSON arrays: three domains × four generators, 1,000 records each. Generators use filename keys `gpt-4o`, `gemini-2.5-flash`, `phi-4`, `claude-3-5-sonnet-20241022`; domains use `arxiv`, `writing_prompt`, `xsum`.

| Domain | Original prompt | HWT | MGT |
|---|---|---|---|
| ArXiv | paper title | abstract | generated abstract |
| WritingPrompts | writing prompt | story response | generated story |
| XSum | article summary | BBC news article | generated news article |

Every record has `id`, `prompt`, `HWT`, `MGT`, `generator`. Text, IDs and ordering are preserved from the selected evaluation data. Human texts can be shared across generator subsets; this is an existing selected evaluation set, not a random sample of the source corpora.

Three prompt groups provide 36 more JSON arrays in `prompts/`, aligned to every data record. See [prompt sources](prompts.md), [data sources and terms](DATA_SOURCES.md), and [the complete contract](../docs/data_format.md). Generation/selection history tools and raw candidate pools are outside the release scope; all required evaluation inputs are included here.

# Data sources and use

| Domain | Source | Fields used |
|---|---|---|
| `arxiv` | ArXiv metadata (`arxiv-metadata-oai-snapshot.json`) | title → generation prompt; abstract → HWT |
| `writing_prompt` | WritingPrompts corpus of Reddit prompts/responses | prompt → generation prompt; response/story → HWT |
| `xsum` | XSum corpus of BBC news | summary → generation prompt; document/article → HWT |

Source references: [ArXiv dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv), [WritingPrompts corpus](https://github.com/facebookresearch/fairseq/tree/main/examples/stories), [XSum project](https://github.com/EdinburghNLP/XSum). Original texts retain their source rights and terms; the code's MIT license does not relicense these texts. ArXiv documents can have different author-selected licenses, WritingPrompts texts originate from Reddit contributors, and XSum articles originate from the BBC. Check the applicable source terms for your intended reuse.

MGT records are the supplied generations from GPT-4o, Gemini 2.5 Flash, Microsoft Phi-4, and Claude 3.5 Sonnet (`claude-3-5-sonnet-20241022`). Hosted services and local model checkpoints retain their own terms. The `generator` field records the generator identity; generation configurations provide the available reproduction settings rather than asserting that current hosted services return identical text.

Reconstructed-prompt sources are GPT-3.5 Turbo, Falcon3-3B-Instruct and Falcon3-7B-Instruct, as detailed in [prompts.md](prompts.md). Source selection and filtering have already been applied to this fixed evaluation set; included inputs enable scoring and downstream experiments without the original raw corpora or private construction files.

Third-party code licenses are preserved separately under [third_party](../third_party): DetectGPT and Fast-DetectGPT use MIT, and Binoculars uses BSD 3-Clause. Copyright notices are kept verbatim. The release does not distribute model weights, access tokens, or an invented upstream repository address.

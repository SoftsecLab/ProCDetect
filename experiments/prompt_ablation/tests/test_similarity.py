from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from prompt_ablation.similarity import (
    BGEEncoder,
    EmbeddingStore,
    TextEmbedding,
    lexical_features,
    semantic_similarity,
    text_hash,
)


def test_lexical_features_are_directional_and_number_aware() -> None:
    value = lexical_features("alpha beta 42", "alpha gamma 42")
    assert value["jaccard"] == pytest.approx(1 / 3)
    assert value["left_containment"] == pytest.approx(1 / 2)
    assert value["number_jaccard"] == 1.0


def test_embedding_store_roundtrip_and_chunk_cosine(tmp_path: Path) -> None:
    store = EmbeddingStore(tmp_path, "settings_key")
    digest = text_hash("example")
    chunks = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    store.values[digest] = TextEmbedding(np.asarray([1.0, 0.0], dtype=np.float32), chunks, 12)
    store.save()
    loaded = EmbeddingStore(tmp_path, "settings_key")
    assert loaded[digest].token_count == 12
    other = TextEmbedding(np.asarray([0.0, 1.0], dtype=np.float32), np.asarray([[0.0, 1.0]], dtype=np.float32), 3)
    similarity = semantic_similarity(loaded[digest], other)
    assert similarity["cosine"] == 0.0
    assert similarity["max_chunk_cosine"] == 1.0


def test_chunking_preserves_tail_and_overlap() -> None:
    class Tokenizer:
        unk_token_id = 0

        def __call__(self, _text, **_kwargs):
            return {"input_ids": list(range(11))}

    encoder = BGEEncoder.__new__(BGEEncoder)
    encoder.tokenizer = Tokenizer()
    encoder.chunk_tokens = 5
    encoder.chunk_overlap = 2
    chunks, weights, token_count = encoder._chunks("ignored")
    assert chunks == [list(range(5)), list(range(3, 8)), list(range(6, 11))]
    assert weights == [5, 3, 3]
    assert token_count == 11



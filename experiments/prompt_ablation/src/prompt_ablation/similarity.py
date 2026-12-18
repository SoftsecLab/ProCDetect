"""Deterministic BGE and lexical similarity utilities with resumable caching."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .result_io import atomic_write_json, atomic_write_npz

WORD_RE = re.compile(r"\b[\w]+(?:['-][\w]+)?\b", re.UNICODE)
NUMBER_RE = re.compile(r"(?<!\w)[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?!\w)")
STOPWORDS = frozenset(
    "a an and are as at be been being by can could did do does for from had has have "
    "he her hers him his how i if in into is it its may might more most of on or our "
    "shall should that the their them then there these they this those to was we were "
    "what when where which who will with would you your given write explain analyze "
    "discuss include describe summarize article abstract story news academic research "
    "detailed focusing focus using use about".split()
)


def normalize_text(text: str) -> str:
    return str(text).replace("\r\n", "\n").replace("\r", "\n").strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def content_tokens(text: str) -> list[str]:
    return [
        token.lower()
        for token in WORD_RE.findall(normalize_text(text))
        if len(token) > 2 and token.lower() not in STOPWORDS
    ]


def lexical_features(left: str, right: str) -> dict[str, float | int]:
    left_tokens = content_tokens(left)
    right_tokens = content_tokens(right)
    left_set, right_set = set(left_tokens), set(right_tokens)
    union = left_set | right_set
    left_numbers = set(NUMBER_RE.findall(left))
    right_numbers = set(NUMBER_RE.findall(right))
    return {
        "jaccard": len(left_set & right_set) / len(union) if union else 0.0,
        "left_containment": len(left_set & right_set) / len(left_set) if left_set else 0.0,
        "number_jaccard": (
            len(left_numbers & right_numbers) / len(left_numbers | right_numbers)
            if left_numbers | right_numbers
            else 0.0
        ),
        "left_words": len(WORD_RE.findall(left)),
        "right_words": len(WORD_RE.findall(right)),
        "word_length_difference": len(WORD_RE.findall(left)) - len(WORD_RE.findall(right)),
    }


@dataclass(frozen=True)
class TextEmbedding:
    centroid: np.ndarray
    chunks: np.ndarray
    token_count: int


class EmbeddingStore:
    """In-memory embedding map persisted as one indexed NPZ snapshot."""

    def __init__(self, cache_dir: Path, settings_key: str):
        self.cache_dir = cache_dir
        self.index_path = cache_dir / "embedding_index.json"
        self.data_path = cache_dir / "embeddings.npz"
        self.settings_key = settings_key
        self.values: dict[str, TextEmbedding] = {}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.index_path.exists() or self.data_path.exists():
            self._load()

    def _load(self) -> None:
        if not self.index_path.exists() or not self.data_path.exists():
            raise RuntimeError("embedding cache is partial; pass --overwrite")
        index = json.loads(self.index_path.read_text(encoding="utf-8"))
        if index.get("settings_key") != self.settings_key:
            raise RuntimeError("embedding cache settings_key conflict; pass --overwrite")
        with np.load(self.data_path, allow_pickle=False) as archive:
            hashes = archive["hashes"].astype(str)
            centroids = archive["centroids"]
            chunks = archive["chunks"]
            offsets = archive["offsets"]
            token_counts = archive["token_counts"]
        for idx, digest in enumerate(hashes):
            self.values[digest] = TextEmbedding(
                centroid=centroids[idx],
                chunks=chunks[offsets[idx] : offsets[idx + 1]],
                token_count=int(token_counts[idx]),
            )

    def save(self) -> None:
        hashes = sorted(self.values)
        if hashes:
            centroids = np.stack([self.values[key].centroid for key in hashes]).astype(np.float32)
            token_counts = np.asarray([self.values[key].token_count for key in hashes], dtype=np.int32)
            counts = np.asarray([len(self.values[key].chunks) for key in hashes], dtype=np.int32)
            offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
            chunks = np.concatenate([self.values[key].chunks for key in hashes], axis=0).astype(np.float32)
        else:
            centroids = np.empty((0, 0), dtype=np.float32)
            token_counts = np.empty(0, dtype=np.int32)
            offsets = np.asarray([0], dtype=np.int64)
            chunks = np.empty((0, 0), dtype=np.float32)
        atomic_write_npz(
            self.data_path,
            hashes=np.asarray(hashes),
            centroids=centroids,
            chunks=chunks,
            offsets=offsets,
            token_counts=token_counts,
        )
        atomic_write_json(
            self.index_path,
            {"settings_key": self.settings_key, "entries": len(hashes), "chunk_vectors": len(chunks)},
        )

    def __contains__(self, digest: str) -> bool:
        return digest in self.values

    def __getitem__(self, digest: str) -> TextEmbedding:
        return self.values[digest]


class BGEEncoder:
    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str,
        dtype: str,
        batch_size: int,
        chunk_tokens: int,
        chunk_overlap: int,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if chunk_tokens < 1 or not 0 <= chunk_overlap < chunk_tokens:
            raise ValueError("chunk_overlap must be in [0, chunk_tokens)")
        self.model_path = str(model_path)
        self.device = device
        self.batch_size = batch_size
        self.chunk_tokens = chunk_tokens
        self.chunk_overlap = chunk_overlap
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        torch_dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}.get(dtype)
        if torch_dtype is None:
            raise ValueError(f"unsupported embedding dtype: {dtype}")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"embedding device {device} requested but CUDA is unavailable")
        self.model = AutoModel.from_pretrained(self.model_path, dtype=torch_dtype).to(device)
        self.model.eval()

    def _chunks(self, text: str) -> tuple[list[list[int]], list[int], int]:
        ids = self.tokenizer(
            normalize_text(text), add_special_tokens=False, truncation=False, verbose=False
        )["input_ids"]
        if not ids:
            ids = [self.tokenizer.unk_token_id]
        step = self.chunk_tokens - self.chunk_overlap
        chunks = [ids[start : start + self.chunk_tokens] for start in range(0, len(ids), step)]
        if len(chunks) > 1 and len(chunks[-1]) <= self.chunk_overlap:
            chunks.pop()
        weights = [len(chunks[0])] + [max(1, len(chunk) - self.chunk_overlap) for chunk in chunks[1:]]
        return chunks, weights, len(ids)

    def encode_missing(
        self,
        texts_by_hash: dict[str, str],
        store: EmbeddingStore,
        *,
        checkpoint_every: int = 4096,
        progress: bool = True,
        progress_callback: Callable[[int], None] | None = None,
    ) -> None:
        import torch

        pending = [(digest, text) for digest, text in sorted(texts_by_hash.items()) if digest not in store]
        bar = None
        if progress_callback is None:
            from tqdm import tqdm

            bar = tqdm(total=len(pending), desc="Encode unique texts", disable=not progress, unit="text")
        completed_since_save = 0
        try:
            for group_start in range(0, len(pending), max(1, self.batch_size)):
                text_group = pending[group_start : group_start + self.batch_size]
                chunk_ids: list[list[int]] = []
                metadata: list[tuple[str, list[int], int, int]] = []
                for digest, text in text_group:
                    chunks, weights, token_count = self._chunks(text)
                    start = len(chunk_ids)
                    chunk_ids.extend(chunks)
                    metadata.append((digest, weights, token_count, start))
                vectors: list[np.ndarray] = []
                for start in range(0, len(chunk_ids), self.batch_size):
                    batch_ids = chunk_ids[start : start + self.batch_size]
                    encoded = self.tokenizer.pad(
                        {"input_ids": [self.tokenizer.build_inputs_with_special_tokens(ids) for ids in batch_ids]},
                        padding=True,
                        return_tensors="pt",
                    ).to(self.device)
                    with torch.inference_mode():
                        output = self.model(**encoded).last_hidden_state[:, 0]
                        output = torch.nn.functional.normalize(output.float(), p=2, dim=1)
                    vectors.extend(output.cpu().numpy())
                vector_array = np.asarray(vectors, dtype=np.float32)
                for index, (digest, weights, token_count, start) in enumerate(metadata):
                    stop = metadata[index + 1][3] if index + 1 < len(metadata) else len(vector_array)
                    chunks = vector_array[start:stop]
                    centroid = np.average(chunks, axis=0, weights=np.asarray(weights, dtype=np.float64))
                    centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
                    store.values[digest] = TextEmbedding(centroid.astype(np.float32), chunks, token_count)
                completed_since_save += len(text_group)
                if progress_callback is not None:
                    progress_callback(len(text_group))
                elif bar is not None:
                    bar.update(len(text_group))
                if completed_since_save >= checkpoint_every:
                    store.save()
                    completed_since_save = 0
        finally:
            if bar is not None:
                bar.close()
            if pending:
                store.save()


def semantic_similarity(left: TextEmbedding, right: TextEmbedding) -> dict[str, float]:
    return {
        "cosine": float(np.dot(left.centroid, right.centroid)),
        "max_chunk_cosine": float(np.max(left.chunks @ right.chunks.T)),
    }


def collect_unique_texts(records: Iterable[dict[str, str]], fields: Iterable[str]) -> dict[str, str]:
    output: dict[str, str] = {}
    for record in records:
        for field in fields:
            value = normalize_text(record[field])
            digest = text_hash(value)
            previous = output.setdefault(digest, value)
            if previous != value:
                raise AssertionError("SHA256 collision while collecting texts")
    return output

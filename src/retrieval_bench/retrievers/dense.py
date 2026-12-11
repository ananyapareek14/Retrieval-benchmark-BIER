"""Dense retrieval: sentence-transformers bi-encoder + exact (flat) inner-product search."""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from retrieval_bench.cache import EmbeddingCache, cache_key
from retrieval_bench.data import Doc
from retrieval_bench.retrievers.base import Retriever, SearchResults

# Bump whenever the way embeddings are computed changes (text format, pooling, dtype...),
# so stale cache files can never be reused.
CACHE_VERSION = 1


class DenseRetriever(Retriever):
    def __init__(
        self,
        model: str,
        dataset: str,
        cache_dir: Path,
        revision: str | None = None,
        max_seq_length: int = 512,
        batch_size: int = 64,
        query_prefix: str = "",
        normalize: bool = True,
        fp16: bool = False,
        device: str | None = None,
        use_cache: bool = True,
        **_unused: Any,
    ) -> None:
        self._model_name = model
        self._dataset = dataset
        self._revision = revision
        self._max_seq_length = max_seq_length
        self._batch_size = batch_size
        self._query_prefix = query_prefix
        self._normalize = normalize
        self._fp16 = fp16
        self._device = device
        self._use_cache = use_cache
        self._cache = EmbeddingCache(cache_dir)
        self._encoder: Any = None
        self._doc_ids: list[str] = []
        self._doc_emb: npt.NDArray[np.float32] | None = None
        self._info: dict[str, Any] = {}

    def cache_key(self) -> str:
        """Only fields that change the embedding values; batch_size and seed do not."""
        fields = {
            "revision": self._revision,
            "max_seq_length": self._max_seq_length,
            "normalize": self._normalize,
            "fp16": self._fp16,
            "doc_format": "title+space+text",
        }
        return cache_key(self._model_name, self._dataset, fields, CACHE_VERSION)

    def _load_encoder(self) -> Any:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(
                self._model_name, revision=self._revision, device=self._device
            )
            encoder.max_seq_length = self._max_seq_length
            if self._fp16:
                encoder.half()
            self._encoder = encoder
        return self._encoder

    def _encode(self, texts: list[str]) -> npt.NDArray[np.float32]:
        """Encode texts to float32 vectors. Tests override this to avoid model downloads."""
        out = self._load_encoder().encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(out, dtype=np.float32)

    def index(self, corpus: Mapping[str, Doc]) -> None:
        self._doc_ids = sorted(corpus)  # deterministic order
        key = self.cache_key()
        cached = self._cache.load(key, self._doc_ids) if self._use_cache else None
        if cached is not None:
            self._doc_emb = cached.embeddings
            self._info = {
                "cache_hit": True,
                "cache_key": key,
                "cache_version": CACHE_VERSION,
                "encode_time_s_cold": cached.meta.get("encode_time_s"),
            }
            return
        texts = [f"{corpus[d].title} {corpus[d].text}".strip() for d in self._doc_ids]
        start = time.perf_counter()
        embeddings = self._encode(texts)
        encode_s = time.perf_counter() - start
        self._doc_emb = embeddings
        if self._use_cache:
            self._cache.save(key, self._doc_ids, embeddings, {"encode_time_s": encode_s})
        self._info = {
            "cache_hit": False,
            "cache_key": key,
            "cache_version": CACHE_VERSION,
            "encode_time_s_cold": encode_s,
        }

    def index_info(self) -> dict[str, Any]:
        return dict(self._info)

    def search(self, queries: Mapping[str, str], k: int) -> SearchResults:
        if self._doc_emb is None:
            raise RuntimeError("call index() before search()")
        k = min(k, len(self._doc_ids))
        query_ids = list(queries)
        q_emb = self._encode([self._query_prefix + queries[q] for q in query_ids])
        scores = q_emb @ self._doc_emb.T  # (n_queries, n_docs); exact inner product
        results: SearchResults = {}
        for qid, row in zip(query_ids, scores, strict=True):
            top = np.argpartition(-row, k - 1)[:k]
            top = top[np.lexsort((top, -row[top]))]  # score desc, ties by doc order
            results[qid] = [(self._doc_ids[int(i)], float(row[i])) for i in top]
        return results

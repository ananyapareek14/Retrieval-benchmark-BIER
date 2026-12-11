"""BM25 via bm25s (Lucene-style scoring). Title and text are indexed as one field."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import bm25s
import Stemmer  # PyStemmer

from retrieval_bench.data import Doc
from retrieval_bench.retrievers.base import Retriever, SearchResults


class BM25Retriever(Retriever):
    def __init__(
        self,
        k1: float,
        b: float,
        stopwords: str | None,
        stemmer: str | None,
        **_unused: Any,
    ) -> None:
        self._k1 = k1
        self._b = b
        self._stopwords = stopwords
        self._stemmer = Stemmer.Stemmer(stemmer) if stemmer else None
        self._doc_ids: list[str] = []
        self._model: bm25s.BM25 | None = None

    def _tokenize(self, texts: list[str]) -> list[list[str]]:
        tokens = bm25s.tokenize(
            texts,
            stopwords=self._stopwords,
            stemmer=self._stemmer,
            return_ids=False,
            show_progress=False,
        )
        assert isinstance(tokens, list)
        return tokens

    def index(self, corpus: Mapping[str, Doc]) -> None:
        self._doc_ids = sorted(corpus)  # deterministic order
        texts = [f"{corpus[d].title} {corpus[d].text}".strip() for d in self._doc_ids]
        model = bm25s.BM25(k1=self._k1, b=self._b, method="lucene")
        model.index(self._tokenize(texts), show_progress=False)
        self._model = model

    def search(self, queries: Mapping[str, str], k: int) -> SearchResults:
        if self._model is None:
            raise RuntimeError("call index() before search()")
        k = min(k, len(self._doc_ids))
        query_ids = list(queries)
        query_tokens = self._tokenize([queries[q] for q in query_ids])
        indices, scores = self._model.retrieve(query_tokens, k=k, show_progress=False)
        return {
            qid: [(self._doc_ids[int(i)], float(s)) for i, s in zip(idx, sc, strict=True)]
            for qid, idx, sc in zip(query_ids, indices, scores, strict=True)
        }

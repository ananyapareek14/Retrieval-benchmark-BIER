"""Hybrid retrieval: weighted Reciprocal Rank Fusion over any number of child retrievers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from retrieval_bench.data import Doc
from retrieval_bench.retrievers.base import Retriever, SearchResults


def rrf_fuse(
    rankings: Sequence[Sequence[tuple[str, float]]],
    rrf_k: float,
    weights: Sequence[float],
    top_k: int,
) -> list[tuple[str, float]]:
    """Weighted RRF: score(d) = sum_i w_i / (rrf_k + rank_i(d)), rank 1-based.

    Original scores are ignored (only ranks matter). Ties break by doc id so runs are
    deterministic.
    """
    if len(rankings) != len(weights):
        raise ValueError(f"{len(rankings)} rankings but {len(weights)} weights")
    fused: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight / (rrf_k + rank)
    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:top_k]


class HybridRetriever(Retriever):
    def __init__(
        self,
        children: Sequence[Retriever],
        rrf_k: float = 60,
        weights: Sequence[float] | None = None,
        depth: int = 100,
        **_unused: Any,
    ) -> None:
        if not children:
            raise ValueError("hybrid needs at least one child retriever")
        self.children = list(children)
        self.depth = depth
        self.rrf_k = float(rrf_k)
        self.weights: list[float] = []
        self.set_fusion(rrf_k, weights if weights is not None else [1.0] * len(self.children))

    def set_fusion(self, rrf_k: float, weights: Sequence[float]) -> None:
        if len(weights) != len(self.children):
            raise ValueError(f"need {len(self.children)} weights, got {len(weights)}")
        self.rrf_k = float(rrf_k)
        self.weights = [float(w) for w in weights]

    def index(self, corpus: Mapping[str, Doc]) -> None:
        for child in self.children:
            child.index(corpus)

    def candidates(self, queries: Mapping[str, str]) -> list[SearchResults]:
        """Each child's top-`depth` results; fusion settings can then be varied cheaply."""
        return [child.search(queries, self.depth) for child in self.children]

    def fuse(self, candidates: Sequence[SearchResults], k: int) -> SearchResults:
        query_ids = list(candidates[0])
        return {
            qid: rrf_fuse([c[qid] for c in candidates], self.rrf_k, self.weights, k)
            for qid in query_ids
        }

    def search(self, queries: Mapping[str, str], k: int) -> SearchResults:
        return self.fuse(self.candidates(queries), k)

    def index_info(self) -> dict[str, Any]:
        return {
            "rrf_k": self.rrf_k,
            "weights": self.weights,
            "depth": self.depth,
            "children": [child.index_info() for child in self.children],
        }

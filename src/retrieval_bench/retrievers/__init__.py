"""Retriever registry: method config `type` -> class."""

from __future__ import annotations

from pathlib import Path

from retrieval_bench.config import MethodConfig
from retrieval_bench.retrievers.base import Retriever
from retrieval_bench.retrievers.bm25 import BM25Retriever
from retrieval_bench.retrievers.dense import DenseRetriever
from retrieval_bench.retrievers.hybrid import HybridRetriever


def build_retriever(
    method: MethodConfig, dataset: str = "", cache_dir: Path = Path(".cache")
) -> Retriever:
    if method.type == "bm25":
        return BM25Retriever(**method.params)
    if method.type == "dense":
        return DenseRetriever(dataset=dataset, cache_dir=cache_dir, **method.params)
    if method.type == "hybrid":
        params = dict(method.params)
        children = [
            build_retriever(
                MethodConfig(c["name"], c["type"], dict(c.get("params") or {}), [0]),
                dataset,
                cache_dir,
            )
            for c in params.pop("children")
        ]
        return HybridRetriever(children, **params)
    raise ValueError(f"unknown retriever type '{method.type}'")

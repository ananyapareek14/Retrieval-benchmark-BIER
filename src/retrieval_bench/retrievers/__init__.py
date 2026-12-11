"""Retriever registry: method config `type` -> class."""

from __future__ import annotations

from retrieval_bench.config import MethodConfig
from retrieval_bench.retrievers.base import Retriever
from retrieval_bench.retrievers.bm25 import BM25Retriever


def build_retriever(method: MethodConfig) -> Retriever:
    if method.type == "bm25":
        return BM25Retriever(**method.params)
    raise ValueError(f"unknown retriever type '{method.type}'")

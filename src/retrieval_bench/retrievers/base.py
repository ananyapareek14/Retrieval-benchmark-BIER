"""Shared retriever interface. Every method (including composites) implements this."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from retrieval_bench.data import Doc

SearchResults = dict[str, list[tuple[str, float]]]


class Retriever(ABC):
    """index(corpus) once, then search(queries, k) returns ranked (doc_id, score) per query."""

    @abstractmethod
    def index(self, corpus: Mapping[str, Doc]) -> None:
        """Build whatever the method needs from the corpus."""

    @abstractmethod
    def search(self, queries: Mapping[str, str], k: int) -> SearchResults:
        """Return up to k (doc_id, score) pairs per query id, best first."""

    def index_info(self) -> dict[str, Any]:
        """Optional facts about the last index() call (e.g. cache hit) for run.json."""
        return {}

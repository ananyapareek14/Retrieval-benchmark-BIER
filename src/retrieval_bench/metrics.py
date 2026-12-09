"""Retrieval metrics: nDCG@k, Recall@k, MRR@k.

Conventions (match BEIR / trec_eval):
- nDCG uses linear gain (the raw relevance label) and a log2(rank + 1) discount.
- Documents are ranked by score descending, ties broken by doc id ascending.
- Docs with relevance <= 0 count as non-relevant.
- Queries with no relevant doc are excluded from averages.
- A judged query that is missing from the run scores 0.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

Ranking = Sequence[tuple[str, float]]
Qrel = Mapping[str, int]
Run = Mapping[str, Ranking]


def _top_k(ranking: Ranking, k: int) -> list[str]:
    ordered = sorted(ranking, key=lambda item: (-item[1], item[0]))
    return [doc_id for doc_id, _ in ordered[:k]]


def _check_has_relevant(qrel: Qrel) -> None:
    if not any(rel > 0 for rel in qrel.values()):
        raise ValueError("query has no relevant documents; exclude it before scoring")


def ndcg_at_k(ranking: Ranking, qrel: Qrel, k: int) -> float:
    """nDCG@k with linear gain."""
    _check_has_relevant(qrel)
    dcg = sum(
        max(qrel.get(doc_id, 0), 0) / math.log2(rank + 2)
        for rank, doc_id in enumerate(_top_k(ranking, k))
    )
    ideal = sorted((rel for rel in qrel.values() if rel > 0), reverse=True)[:k]
    idcg = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(ideal))
    return dcg / idcg


def recall_at_k(ranking: Ranking, qrel: Qrel, k: int) -> float:
    """Fraction of relevant docs found in the top k."""
    _check_has_relevant(qrel)
    relevant = {doc_id for doc_id, rel in qrel.items() if rel > 0}
    found = relevant.intersection(_top_k(ranking, k))
    return len(found) / len(relevant)


def mrr_at_k(ranking: Ranking, qrel: Qrel, k: int) -> float:
    """Reciprocal rank of the first relevant doc within the top k, else 0."""
    _check_has_relevant(qrel)
    for rank, doc_id in enumerate(_top_k(ranking, k), start=1):
        if qrel.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


_METRICS: dict[str, Callable[[Ranking, Qrel, int], float]] = {
    "ndcg": ndcg_at_k,
    "recall": recall_at_k,
    "mrr": mrr_at_k,
}


@dataclass
class EvalResult:
    """Mean scores plus the per-query scores (needed for paired bootstrap later)."""

    scores: dict[str, float]
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)
    num_queries: int = 0


def evaluate(run: Run, qrels: Mapping[str, Qrel], metrics: Mapping[str, int]) -> EvalResult:
    """Score a run. `metrics` maps metric name -> cut-off k, e.g. {"ndcg": 10}.

    Result keys look like "ndcg@10". Cut-offs come from config, never from here.
    """
    unknown = set(metrics) - set(_METRICS)
    if unknown:
        raise ValueError(f"unknown metrics: {sorted(unknown)}; known: {sorted(_METRICS)}")

    per_query: dict[str, dict[str, float]] = {}
    for query_id, qrel in qrels.items():
        if not any(rel > 0 for rel in qrel.values()):
            continue
        ranking = run.get(query_id, [])
        per_query[query_id] = {
            f"{name}@{k}": _METRICS[name](ranking, qrel, k) for name, k in metrics.items()
        }

    n = len(per_query)
    keys = [f"{name}@{k}" for name, k in metrics.items()]
    scores = {key: (sum(q[key] for q in per_query.values()) / n if n else 0.0) for key in keys}
    return EvalResult(scores=scores, per_query=per_query, num_queries=n)

"""Fusion-parameter tuning. Only ever runs on the tune split, never on the eval split."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

from retrieval_bench.data import Dataset
from retrieval_bench.metrics import evaluate
from retrieval_bench.retrievers.hybrid import HybridRetriever

PRIMARY = "ndcg"


@dataclass
class TuneResult:
    split: str
    metric: str
    best: dict[str, Any]
    best_score: float
    grid: list[dict[str, Any]]


def tune_fusion(
    retriever: HybridRetriever,
    tune_data: Dataset,
    eval_split: str,
    metrics: dict[str, int],
    grid: dict[str, Any],
) -> TuneResult:
    """Grid-search rrf_k x weights on `tune_data`; sets the best values on the retriever.

    The first grid point wins ties, so list the default first. Child searches run once;
    each grid point only re-fuses.
    """
    if tune_data.split == eval_split:
        raise ValueError(f"refusing to tune on the eval split '{eval_split}'")
    if PRIMARY not in metrics:
        raise ValueError(f"'{PRIMARY}' must be in metrics to select the best setting")
    metric = f"{PRIMARY}@{metrics[PRIMARY]}"
    rrf_ks: list[float] = list(grid.get("rrf_k", [retriever.rrf_k]))
    weight_sets: list[list[float]] = list(grid.get("weights", [retriever.weights]))

    candidates = retriever.candidates(tune_data.queries)
    k_out = max(metrics.values())
    points: list[dict[str, Any]] = []
    for rrf_k, weights in itertools.product(rrf_ks, weight_sets):
        retriever.set_fusion(rrf_k, weights)
        scores = evaluate(retriever.fuse(candidates, k_out), tune_data.qrels, metrics).scores
        points.append({"rrf_k": rrf_k, "weights": weights, "scores": scores})

    best = points[0]
    for point in points[1:]:
        if point["scores"][metric] > best["scores"][metric]:
            best = point
    retriever.set_fusion(best["rrf_k"], best["weights"])
    return TuneResult(
        split=tune_data.split,
        metric=metric,
        best={"rrf_k": best["rrf_k"], "weights": best["weights"]},
        best_score=best["scores"][metric],
        grid=points,
    )

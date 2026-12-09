"""Cross-check metrics.py against pytrec_eval (the library BEIR uses) on random runs."""

from __future__ import annotations

import random

import pytest

from retrieval_bench.metrics import evaluate

pytrec_eval = pytest.importorskip("pytrec_eval")


def test_matches_pytrec_eval_on_random_runs() -> None:
    rng = random.Random(0)
    docs = [f"d{i}" for i in range(300)]
    qrels: dict[str, dict[str, int]] = {}
    run: dict[str, dict[str, float]] = {}
    for q in range(60):
        qid = f"q{q}"
        qrels[qid] = {d: rng.choice([1, 1, 2]) for d in rng.sample(docs, rng.randint(1, 8))}
        qrels[qid].update({d: 0 for d in rng.sample(docs, 3)})  # some explicit zeros
        # Distinct scores: tie-breaking differs between libraries and is tested elsewhere.
        scores = rng.sample(range(10_000), 150)
        run[qid] = {d: float(s) for d, s in zip(rng.sample(docs, 150), scores, strict=True)}

    ours = evaluate(
        {q: list(r.items()) for q, r in run.items()},
        qrels,
        {"ndcg": 10, "recall": 100, "mrr": 10},
    )

    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.100", "recip_rank"})
    ref = evaluator.evaluate(run)
    for qid, per in ours.per_query.items():
        assert per["ndcg@10"] == pytest.approx(ref[qid]["ndcg_cut_10"], abs=1e-6)
        assert per["recall@100"] == pytest.approx(ref[qid]["recall_100"], abs=1e-6)
        # recip_rank is uncut in trec_eval; compare only where the first hit is in the top 10.
        ranked = sorted(run[qid].items(), key=lambda kv: -kv[1])[:10]
        if any(qrels[qid].get(d, 0) > 0 for d, _ in ranked):
            assert per["mrr@10"] == pytest.approx(ref[qid]["recip_rank"], abs=1e-6)

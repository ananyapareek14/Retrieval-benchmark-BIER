"""Metric tests against hand-computed values (worked out on paper, see comments)."""

from __future__ import annotations

import math

import pytest

from retrieval_bench.metrics import evaluate, mrr_at_k, ndcg_at_k, recall_at_k

LOG2_3 = math.log2(3)

# Ranking [d1, d2, d3]; relevant {d1, d3, d4}.
#   DCG@10  = 1/log2(2) + 1/log2(4)            = 1 + 0.5             = 1.5
#   IDCG@10 = 1 + 1/log2(3) + 1/log2(4)        = 1 + 0.63093 + 0.5   = 2.13093
#   nDCG    = 1.5 / 2.13093 = 0.70391 ; Recall = 2/3 ; MRR = 1/1
RANK = [("d1", 3.0), ("d2", 2.0), ("d3", 1.0)]
QREL = {"d1": 1, "d3": 1, "d4": 1}


def test_ndcg_hand_computed() -> None:
    assert ndcg_at_k(RANK, QREL, 10) == pytest.approx(1.5 / (1 + 1 / LOG2_3 + 0.5), abs=1e-9)
    assert ndcg_at_k(RANK, QREL, 10) == pytest.approx(0.70391, abs=1e-5)


def test_recall_hand_computed() -> None:
    assert recall_at_k(RANK, QREL, 100) == pytest.approx(2 / 3)
    # Cut-off matters: only d1 is in the top 1.
    assert recall_at_k(RANK, QREL, 1) == pytest.approx(1 / 3)


def test_mrr_hand_computed() -> None:
    assert mrr_at_k(RANK, QREL, 10) == 1.0
    # First relevant doc at rank 3 -> 1/3.
    assert mrr_at_k([("x", 3.0), ("y", 2.0), ("d1", 1.0)], {"d1": 1}, 10) == pytest.approx(1 / 3)


def test_mrr_relevant_beyond_cutoff_is_zero() -> None:
    ranking = [(f"x{i}", float(20 - i)) for i in range(10)] + [("d1", 0.0)]  # d1 at rank 11
    assert mrr_at_k(ranking, {"d1": 1}, 10) == 0.0


def test_ndcg_graded_relevance_uses_linear_gain() -> None:
    # Ranking [b, a], qrels a=2, b=1.
    #   DCG  = 1/log2(2) + 2/log2(3) = 1 + 2/log2(3)
    #   IDCG = 2/log2(2) + 1/log2(3) = 2 + 1/log2(3)
    expected = (1 + 2 / LOG2_3) / (2 + 1 / LOG2_3)
    assert ndcg_at_k([("b", 2.0), ("a", 1.0)], {"a": 2, "b": 1}, 10) == pytest.approx(expected)
    assert expected == pytest.approx(0.85970, abs=1e-4)


def test_perfect_ranking_scores_one() -> None:
    assert ndcg_at_k([("a", 2.0), ("b", 1.0)], {"a": 1, "b": 1}, 10) == pytest.approx(1.0)


def test_k_larger_than_list_and_empty_list() -> None:
    assert ndcg_at_k([("d1", 1.0)], {"d1": 1}, 10) == pytest.approx(1.0)
    assert ndcg_at_k([], {"d1": 1}, 10) == 0.0
    assert recall_at_k([], {"d1": 1}, 100) == 0.0
    assert mrr_at_k([], {"d1": 1}, 10) == 0.0


def test_zero_relevance_labels_are_not_relevant() -> None:
    qrel = {"d1": 0, "d2": 1}
    assert recall_at_k([("d1", 2.0), ("d2", 1.0)], qrel, 100) == 1.0
    assert mrr_at_k([("d1", 2.0), ("d2", 1.0)], qrel, 10) == pytest.approx(0.5)


def test_query_without_relevant_docs_raises() -> None:
    with pytest.raises(ValueError):
        ndcg_at_k([("d1", 1.0)], {"d1": 0}, 10)


def test_ties_are_broken_by_doc_id_not_input_order() -> None:
    # Equal scores: ranking is by score desc, then doc id asc (trec_eval convention).
    a = ndcg_at_k([("b", 1.0), ("a", 1.0)], {"a": 1}, 10)
    b = ndcg_at_k([("a", 1.0), ("b", 1.0)], {"a": 1}, 10)
    assert a == b == pytest.approx(1.0)


def test_evaluate_averages_over_judged_queries_and_counts_missing_as_zero() -> None:
    qrels = {"q1": {"d1": 1}, "q2": {"d9": 1}, "q3": {"d5": 0}}  # q3 has no relevant docs
    run = {"q1": [("d1", 1.0)]}  # q2 missing from run -> scores 0
    res = evaluate(run, qrels, {"ndcg": 10, "recall": 100, "mrr": 10})
    assert res.num_queries == 2  # q3 excluded
    assert res.scores["ndcg@10"] == pytest.approx(0.5)
    assert res.scores["recall@100"] == pytest.approx(0.5)
    assert res.scores["mrr@10"] == pytest.approx(0.5)
    assert set(res.per_query) == {"q1", "q2"}
    assert res.per_query["q2"]["ndcg@10"] == 0.0


def test_evaluate_rejects_unknown_metric() -> None:
    with pytest.raises(ValueError):
        evaluate({}, {"q1": {"d1": 1}}, {"map": 10})

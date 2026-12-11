from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from retrieval_bench.config import MethodConfig, load_method_config
from retrieval_bench.data import Dataset, Doc
from retrieval_bench.retrievers import build_retriever
from retrieval_bench.retrievers.base import Retriever, SearchResults
from retrieval_bench.retrievers.hybrid import HybridRetriever, rrf_fuse
from retrieval_bench.tune import tune_fusion


class Fixed(Retriever):
    """Returns canned rankings per query id."""

    def __init__(self, rankings: dict[str, list[str]]) -> None:
        self._rankings = rankings
        self.indexed = False

    def index(self, corpus: Mapping[str, Doc]) -> None:
        self.indexed = True

    def search(self, queries: Mapping[str, str], k: int) -> SearchResults:
        return {q: [(d, 0.0) for d in self._rankings[q][:k]] for q in queries}


def ids(ranking: list[tuple[str, float]]) -> list[str]:
    return [d for d, _ in ranking]


def test_rrf_hand_computed() -> None:
    # A = [a, b, c], B = [b, c, d], rrf_k = 60, equal weights.
    # a = 1/61 = 0.016393; b = 1/62 + 1/61 = 0.032522;
    # c = 1/63 + 1/62 = 0.032002; d = 1/63 = 0.015873
    a = [("a", 9.0), ("b", 8.0), ("c", 7.0)]
    b = [("b", 1.0), ("c", 0.5), ("d", 0.1)]
    fused = rrf_fuse([a, b], 60, [1.0, 1.0], top_k=10)
    assert ids(fused) == ["b", "c", "a", "d"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1][1] == pytest.approx(1 / 63 + 1 / 62)
    assert fused[2][1] == pytest.approx(1 / 61)
    assert fused[3][1] == pytest.approx(1 / 63)


def test_rrf_weights_and_top_k() -> None:
    # rrf_k = 1. Weight 3 on A: a = 3/2 = 1.5, b = 3/3 + 1/2 = 1.5 (tie -> id order),
    # c = 3/4 + 1/3 = 1.0833, d = 1/4 = 0.25.
    a = [("a", 0.0), ("b", 0.0), ("c", 0.0)]
    b = [("b", 0.0), ("c", 0.0), ("d", 0.0)]
    fused = rrf_fuse([a, b], 1, [3.0, 1.0], top_k=3)
    assert ids(fused) == ["a", "b", "c"]
    assert fused[2][1] == pytest.approx(3 / 4 + 1 / 3)


def test_rrf_ignores_raw_scores_and_validates_weights() -> None:
    low = rrf_fuse([[("a", 0.001), ("b", 0.0005)]], 60, [1.0], top_k=2)
    high = rrf_fuse([[("a", 999.0), ("b", 1.0)]], 60, [1.0], top_k=2)
    assert low == high
    with pytest.raises(ValueError):
        rrf_fuse([[("a", 1.0)]], 60, [1.0, 1.0], top_k=1)


def test_hybrid_reorders_but_only_returns_candidate_docs() -> None:
    first = Fixed({"q": ["a", "b", "c"]})
    second = Fixed({"q": ["b", "c", "d"]})
    hybrid = HybridRetriever([first, second], rrf_k=60, depth=3)
    hybrid.index({})
    assert first.indexed and second.indexed
    out = ids(hybrid.search({"q": "x"}, k=10)["q"])
    assert out == ["b", "c", "a", "d"]
    assert set(out) == {"a", "b", "c", "d"}
    assert ids(hybrid.search({"q": "x"}, k=2)["q"]) == ["b", "c"]


def test_hybrid_depth_limits_candidates() -> None:
    hybrid = HybridRetriever(
        [Fixed({"q": ["a", "b", "c"]}), Fixed({"q": ["c", "b", "a"]})], depth=1
    )
    assert set(ids(hybrid.search({"q": "x"}, k=10)["q"])) == {"a", "c"}


def _tune_data(split: str) -> Dataset:
    # q1: relevant doc "a" is ranked first only by child 0; q2: "c" only by child 1.
    return Dataset(
        "toy",
        split,
        {},
        {"q1": "x", "q2": "y"},
        {"q1": {"a": 1}, "q2": {"c": 1}},
    )


def _tune_children() -> list[Retriever]:
    return [
        Fixed({"q1": ["a", "x", "y"], "q2": ["x", "y", "c"]}),
        Fixed({"q1": ["x", "y", "a"], "q2": ["c", "x", "y"]}),
    ]


def test_tune_refuses_eval_split() -> None:
    hybrid = HybridRetriever(_tune_children(), depth=3)
    with pytest.raises(ValueError, match="eval split"):
        tune_fusion(hybrid, _tune_data("test"), "test", {"ndcg": 10}, {"rrf_k": [60]})


def test_tune_picks_best_logs_grid_and_applies_it() -> None:
    hybrid = HybridRetriever(_tune_children(), depth=3)
    grid = {"rrf_k": [60, 1], "weights": [[1.0, 1.0], [1.0, 5.0]]}
    result = tune_fusion(hybrid, _tune_data("train"), "test", {"ndcg": 10}, grid)
    assert result.split == "train"
    assert len(result.grid) == 4  # every grid point is logged
    best_score = max(p["scores"]["ndcg@10"] for p in result.grid)
    assert result.best_score == pytest.approx(best_score)
    assert (hybrid.rrf_k, hybrid.weights) == (result.best["rrf_k"], result.best["weights"])


def test_tune_tie_goes_to_first_grid_point() -> None:
    hybrid = HybridRetriever(_tune_children(), depth=3)
    grid = {"rrf_k": [60, 30], "weights": [[1.0, 1.0]]}  # symmetric data: identical scores
    result = tune_fusion(hybrid, _tune_data("train"), "test", {"ndcg": 10}, grid)
    assert result.best["rrf_k"] == 60


def test_config_resolves_children_and_registry_builds_hybrid(tmp_path: Path) -> None:
    (tmp_path / "bm25.yaml").write_text(
        "method:\n  name: bm25\n  type: bm25\n"
        "  params: {k1: 1.5, b: 0.75, stopwords: english, stemmer: english}\nseeds: [0]\n"
    )
    (tmp_path / "h.yaml").write_text(
        "method:\n  name: h\n  type: hybrid\n  params:\n    children: [bm25.yaml]\n    rrf_k: 20\n"
        "tune:\n  rrf_k: [20, 40]\nseeds: [0]\n"
    )
    cfg = load_method_config(tmp_path / "h.yaml")
    assert cfg.params["children"][0]["type"] == "bm25"
    assert cfg.tune == {"rrf_k": [20, 40]}
    built = build_retriever(cfg, "toy", tmp_path)
    assert isinstance(built, HybridRetriever)
    assert built.rrf_k == 20
    assert built.weights == [1.0]


def test_bundled_hybrid_config_loads() -> None:
    cfg = load_method_config(Path("configs/methods/hybrid.yaml"))
    assert [c["type"] for c in cfg.params["children"]] == ["bm25", "dense"]
    assert cfg.tune["rrf_k"][0] == cfg.params["rrf_k"]  # default is first (wins ties)
    assert cfg.tune["weights"][0] == cfg.params["weights"]
    assert MethodConfig("x", "hybrid", {}, [0]).tune == {}

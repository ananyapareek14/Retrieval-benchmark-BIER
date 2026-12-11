from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from retrieval_bench.config import (
    BenchConfig,
    DatasetConfig,
    MethodConfig,
    load_method_config,
)
from retrieval_bench.data import Doc
from retrieval_bench.retrievers import build_retriever
from retrieval_bench.retrievers.bm25 import BM25Retriever
from retrieval_bench.runner import new_results_dir, run_one
from retrieval_bench.timing import summarize_ms

CORPUS = {
    "d1": Doc("Cats", "Cats purr and sleep on sofas."),
    "d2": Doc("Dogs", "Dogs bark and chase balls in parks."),
    "d3": Doc("Birds", "Birds sing songs in the morning."),
    "d4": Doc("Fish", "Fish swim in rivers and oceans."),
    "d5": Doc("Horses", "Horses gallop across wide green fields."),
    "d6": Doc("Cars", "Engines power cars on highways."),
}
PARAMS: dict[str, Any] = {"k1": 1.5, "b": 0.75, "stopwords": "english", "stemmer": "english"}


def test_bm25_ranks_matching_doc_first_with_descending_scores() -> None:
    bm25 = BM25Retriever(**PARAMS)
    bm25.index(CORPUS)
    res = bm25.search({"q1": "which animal barks at balls", "q2": "purring cats"}, k=3)
    assert res["q1"][0][0] == "d2"
    assert res["q2"][0][0] == "d1"
    for ranked in res.values():
        assert len(ranked) == 3
        scores = [s for _, s in ranked]
        assert scores == sorted(scores, reverse=True)


def test_bm25_stemming_matches_inflected_forms() -> None:
    bm25 = BM25Retriever(**PARAMS)
    bm25.index(CORPUS)
    assert bm25.search({"q": "swimming"}, k=1)["q"][0][0] == "d4"  # swim/swimming


def test_bm25_k_is_clamped_to_corpus_size() -> None:
    bm25 = BM25Retriever(**PARAMS)
    bm25.index(CORPUS)
    assert len(bm25.search({"q": "cats"}, k=100)["q"]) == len(CORPUS)


def test_bm25_search_before_index_raises() -> None:
    with pytest.raises(RuntimeError):
        BM25Retriever(**PARAMS).search({"q": "x"}, k=1)


def test_bm25_is_deterministic() -> None:
    a, b = BM25Retriever(**PARAMS), BM25Retriever(**PARAMS)
    a.index(CORPUS)
    b.index(CORPUS)
    assert a.search({"q": "birds sing"}, k=5) == b.search({"q": "birds sing"}, k=5)


def test_unknown_retriever_type_raises() -> None:
    with pytest.raises(ValueError, match="unknown retriever"):
        build_retriever(MethodConfig("x", "nope", {}, [0]))


def test_summarize_ms_hand_computed() -> None:
    # 1..5 ms: p50 = 3, mean = 3, p95 = 4 + 0.8 * 1 = 4.8 (linear interpolation).
    out = summarize_ms([0.001, 0.002, 0.003, 0.004, 0.005])
    assert out["p50_ms"] == pytest.approx(3.0)
    assert out["mean_ms"] == pytest.approx(3.0)
    assert out["p95_ms"] == pytest.approx(4.8)


def test_load_method_config(tmp_path: Path) -> None:
    f = tmp_path / "m.yaml"
    f.write_text("method:\n  name: m\n  type: bm25\n  params: {k1: 1.2}\nseeds: [0, 1, 2]\n")
    cfg = load_method_config(f)
    assert (cfg.name, cfg.type, cfg.params, cfg.seeds) == ("m", "bm25", {"k1": 1.2}, [0, 1, 2])
    f.write_text("method:\n  name: m\n  type: bm25\nseeds: []\n")
    with pytest.raises(ValueError, match="seeds"):
        load_method_config(f)


def _write_toy_dataset(cache: Path) -> None:
    folder = cache / "datasets" / "toy"
    (folder / "qrels").mkdir(parents=True)
    with (folder / "corpus.jsonl").open("w", encoding="utf-8") as fh:
        for doc_id, d in CORPUS.items():
            fh.write(json.dumps({"_id": doc_id, "title": d.title, "text": d.text}) + "\n")
    queries = [
        {"_id": "q1", "text": "which animal barks at balls"},
        {"_id": "q2", "text": "purring cats"},
    ]
    (folder / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries))
    (folder / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td2\t1\nq2\td1\t1\n")


def test_run_one_writes_complete_results_folder(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _write_toy_dataset(cache)
    bench = BenchConfig(
        dataset=DatasetConfig("toy", "http://unused.invalid/x.zip", "0" * 32, "test", "test"),
        cache_dir=cache,
        metrics={"ndcg": 10, "recall": 100, "mrr": 10},
        retrieval_k=100,
    )
    method = MethodConfig("bm25", "bm25", PARAMS, [0])
    cfg_file = tmp_path / "ds.yaml"
    cfg_file.write_text("dataset: {}\n")

    out_root = new_results_dir(tmp_path / "results")
    summary = run_one(bench, method, seed=7, out_root=out_root, config_files=[cfg_file])

    run_dir = out_root / "toy_bm25_seed7"
    assert {p.name for p in run_dir.iterdir()} >= {"run.json", "per_query.json"}
    assert any(p.name.startswith("config_") for p in run_dir.iterdir())  # config copy
    saved = json.loads((run_dir / "run.json").read_text())
    assert saved["seed"] == 7
    assert "commit" in saved["git"]
    assert saved["num_queries"] == 2
    assert summary["scores"]["ndcg@10"] == pytest.approx(1.0)
    assert summary["scores"]["recall@100"] == pytest.approx(1.0)
    assert summary["query_latency"]["n"] == 2
    assert saved["index_time_s"] >= 0

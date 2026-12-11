"""config -> data -> retriever -> metrics -> results/<timestamp>/<run>/ ."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import random
import shutil
import subprocess
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from retrieval_bench.config import BenchConfig, MethodConfig
from retrieval_bench.data import load_dataset
from retrieval_bench.metrics import evaluate
from retrieval_bench.retrievers import build_retriever
from retrieval_bench.retrievers.hybrid import HybridRetriever
from retrieval_bench.timing import summarize_ms
from retrieval_bench.tune import tune_fusion

_TRACKED_PACKAGES = ("bm25s", "numpy", "torch", "sentence-transformers")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # torch is optional for BM25-only runs
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def git_info() -> dict[str, Any]:
    """Commit hash plus a dirty flag; 'unknown' if git is unavailable."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
            ).stdout.strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": "unknown", "dirty": None}
    return {"commit": commit, "dirty": dirty}


def environment_info() -> dict[str, Any]:
    versions: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {"python": platform.python_version(), "os": platform.platform(), "packages": versions}


def new_results_dir(root: Path) -> Path:
    out = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    return out


def run_one(
    bench: BenchConfig,
    method: MethodConfig,
    seed: int,
    out_root: Path,
    config_files: list[Path],
) -> dict[str, Any]:
    """Run one (dataset, method, seed) combination and write its results folder."""
    set_seed(seed)
    split = bench.dataset.eval_split
    data = load_dataset(bench.dataset, split, bench.cache_dir)

    retriever = build_retriever(method, bench.dataset.name, bench.cache_dir)
    start = time.perf_counter()
    retriever.index(data.corpus)
    index_s = time.perf_counter() - start

    tuning: dict[str, Any] | None = None
    if isinstance(retriever, HybridRetriever) and method.tune:
        # Tune on the tune split only (guarded in tune_fusion); eval queries are untouched.
        tune_data = load_dataset(bench.dataset, bench.dataset.tune_split, bench.cache_dir)
        tuned = tune_fusion(retriever, tune_data, split, bench.metrics, method.tune)
        tuning = asdict(tuned)

    k = bench.retrieval_k
    query_items = list(data.queries.items())
    retriever.search(dict(query_items[:1]), k)  # untimed warm-up (JIT, caches)
    run: dict[str, list[tuple[str, float]]] = {}
    latencies: list[float] = []
    for query_id, text in query_items:
        start = time.perf_counter()
        results = retriever.search({query_id: text}, k)
        latencies.append(time.perf_counter() - start)
        run.update(results)

    result = evaluate(run, data.qrels, bench.metrics)

    run_dir = out_root / f"{bench.dataset.name}_{method.name}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    for config_file in config_files:
        shutil.copy2(config_file, run_dir / f"config_{config_file.parent.name}_{config_file.name}")

    summary: dict[str, Any] = {
        "dataset": bench.dataset.name,
        "split": split,
        "method": method.name,
        "method_config": asdict(method),
        "seed": seed,
        "retrieval_k": k,
        "git": git_info(),
        "environment": environment_info(),
        "corpus_size": len(data.corpus),
        "num_queries": result.num_queries,
        "scores": result.scores,
        "index_time_s": index_s,
        "index_info": retriever.index_info(),
        "tuning": tuning,
        "query_latency": summarize_ms(latencies),
        "latency_note": "one query per call after one untimed warm-up query",
    }
    (run_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "per_query.json").write_text(json.dumps(result.per_query), encoding="utf-8")
    return summary

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from retrieval_bench.cache import EmbeddingCache, cache_key
from retrieval_bench.config import MethodConfig
from retrieval_bench.data import Doc
from retrieval_bench.retrievers import build_retriever
from retrieval_bench.retrievers import dense as dense_module
from retrieval_bench.retrievers.dense import DenseRetriever

CORPUS = {
    "d1": Doc("Cats", "purr"),
    "d2": Doc("Dogs", "bark"),
    "d3": Doc("Birds", "sing"),
}


class FakeDense(DenseRetriever):
    """Hash-based 8-d embeddings; counts encode calls. No model download."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.encode_calls = 0

    def _encode(self, texts: list[str]) -> npt.NDArray[np.float32]:
        self.encode_calls += 1
        rows = []
        for t in texts:
            digest = hashlib.sha256(t.encode()).digest()[:8]
            vec = np.frombuffer(digest, dtype=np.uint8).astype(np.float32) - 127.5
            rows.append(vec / np.linalg.norm(vec))
        return np.stack(rows)


def make(tmp_path: Path, **overrides: Any) -> FakeDense:
    params: dict[str, Any] = {"model": "m", "dataset": "toy", "cache_dir": tmp_path / "c"}
    params.update(overrides)
    return FakeDense(**params)


def test_cache_key_changes_with_each_input() -> None:
    base = cache_key("m", "d", {"a": 1}, 1)
    assert base == cache_key("m", "d", {"a": 1}, 1)
    assert base != cache_key("m2", "d", {"a": 1}, 1)
    assert base != cache_key("m", "d2", {"a": 1}, 1)
    assert base != cache_key("m", "d", {"a": 2}, 1)
    assert base != cache_key("m", "d", {"a": 1}, 2)


def test_warm_run_skips_encoding_and_matches_cold(tmp_path: Path) -> None:
    cold = make(tmp_path)
    cold.index(CORPUS)
    assert cold.encode_calls == 1
    assert cold.index_info()["cache_hit"] is False

    warm = make(tmp_path)
    warm.index(CORPUS)
    assert warm.encode_calls == 0  # embeddings came from disk
    assert warm.index_info()["cache_hit"] is True
    assert warm.index_info()["encode_time_s_cold"] is not None

    q = {"q": "cats purr"}
    assert cold.search(q, k=3) == warm.search(q, k=3)


@pytest.mark.parametrize(
    "override",
    [
        {"model": "other"},
        {"dataset": "other"},
        {"revision": "abc"},
        {"max_seq_length": 128},
        {"normalize": False},
        {"fp16": True},
    ],
)
def test_changing_a_relevant_field_busts_the_cache(
    tmp_path: Path, override: dict[str, Any]
) -> None:
    make(tmp_path).index(CORPUS)
    other = make(tmp_path, **override)
    other.index(CORPUS)
    assert other.encode_calls == 1
    assert other.index_info()["cache_hit"] is False


def test_bumping_cache_version_busts_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make(tmp_path).index(CORPUS)
    monkeypatch.setattr(dense_module, "CACHE_VERSION", dense_module.CACHE_VERSION + 1)
    bumped = make(tmp_path)
    bumped.index(CORPUS)
    assert bumped.encode_calls == 1


def test_irrelevant_fields_do_not_bust_the_cache(tmp_path: Path) -> None:
    make(tmp_path).index(CORPUS)
    other = make(tmp_path, batch_size=1, query_prefix="q: ", device="cpu")
    other.index(CORPUS)
    assert other.encode_calls == 0


def test_changed_corpus_is_a_miss_and_use_cache_false_never_reads(tmp_path: Path) -> None:
    make(tmp_path).index(CORPUS)
    bigger = make(tmp_path)
    bigger.index({**CORPUS, "d4": Doc("Fish", "swim")})
    assert bigger.encode_calls == 1  # same key, but doc ids differ -> recompute
    no_cache = make(tmp_path, use_cache=False)
    no_cache.index(CORPUS)
    assert no_cache.encode_calls == 1


def test_corrupt_cache_file_is_a_miss(tmp_path: Path) -> None:
    first = make(tmp_path)
    first.index(CORPUS)
    EmbeddingCache(tmp_path / "c").path(first.cache_key()).write_bytes(b"garbage")
    again = make(tmp_path)
    again.index(CORPUS)
    assert again.encode_calls == 1


def test_search_returns_sorted_exact_top_k(tmp_path: Path) -> None:
    r = make(tmp_path)
    r.index(CORPUS)
    res = r.search({"q": "Dogs bark"}, k=2)["q"]
    assert res[0][0] == "d2"  # identical text -> cosine 1.0
    assert res[0][1] == pytest.approx(1.0, abs=1e-5)
    assert len(res) == 2
    assert [s for _, s in res] == sorted((s for _, s in res), reverse=True)
    assert len(r.search({"q": "x"}, k=100)["q"]) == len(CORPUS)  # k clamped


def test_search_before_index_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        make(tmp_path).search({"q": "x"}, k=1)


def test_registry_builds_dense(tmp_path: Path) -> None:
    method = MethodConfig("d", "dense", {"model": "m"}, [0])
    assert isinstance(build_retriever(method, "toy", tmp_path), DenseRetriever)

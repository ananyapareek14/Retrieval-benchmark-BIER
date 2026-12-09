from __future__ import annotations

import functools
import hashlib
import http.server
import json
import threading
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from retrieval_bench.config import DatasetConfig, load_config
from retrieval_bench.data import download, extract_zip, load_dataset


def _make_beir_zip(path: Path, name: str = "toy") -> None:
    corpus = [
        {"_id": "d1", "title": "Cats", "text": "Cats purr."},
        {"_id": "d2", "title": "", "text": "Dogs bark."},
        {"_id": "d3", "title": "Birds", "text": "Birds sing."},
    ]
    queries = [
        {"_id": "q1", "text": "which animal purrs"},
        {"_id": "q2", "text": "which animal barks"},
        {"_id": "q3", "text": "unjudged in test"},
    ]
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{name}/corpus.jsonl", "\n".join(json.dumps(r) for r in corpus))
        zf.writestr(f"{name}/queries.jsonl", "\n".join(json.dumps(r) for r in queries))
        zf.writestr(
            f"{name}/qrels/test.tsv",
            "query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td2\t1\nq2\td3\t0\n",
        )
        zf.writestr(f"{name}/qrels/train.tsv", "query-id\tcorpus-id\tscore\nq3\td3\t1\n")


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    serve_dir = tmp_path / "www"
    serve_dir.mkdir()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", serve_dir
    server.shutdown()


def test_download_extract_and_load(served: tuple[str, Path], tmp_path: Path) -> None:
    base, serve_dir = served
    _make_beir_zip(serve_dir / "toy.zip")
    md5 = hashlib.md5((serve_dir / "toy.zip").read_bytes()).hexdigest()
    cfg = DatasetConfig("toy", f"{base}/toy.zip", md5, "test", "train")

    test = load_dataset(cfg, "test", tmp_path / "cache")
    assert len(test.corpus) == 3
    assert test.corpus["d1"].title == "Cats"
    assert set(test.queries) == {"q1", "q2"}  # q3 has no test judgments
    assert test.qrels == {"q1": {"d1": 1}, "q2": {"d2": 1, "d3": 0}}

    train = load_dataset(cfg, "train", tmp_path / "cache")  # reuses the extracted folder
    assert set(train.queries) == {"q3"}


def test_md5_mismatch_raises_and_leaves_no_file(served: tuple[str, Path], tmp_path: Path) -> None:
    base, serve_dir = served
    _make_beir_zip(serve_dir / "toy.zip")
    dest = tmp_path / "out" / "toy.zip"
    with pytest.raises(RuntimeError, match="md5 mismatch"):
        download(f"{base}/toy.zip", dest, md5="0" * 32)
    assert not dest.exists()


def test_unknown_split_raises(served: tuple[str, Path], tmp_path: Path) -> None:
    base, serve_dir = served
    _make_beir_zip(serve_dir / "toy.zip")
    md5 = hashlib.md5((serve_dir / "toy.zip").read_bytes()).hexdigest()
    cfg = DatasetConfig("toy", f"{base}/toy.zip", md5, "test", "train")
    with pytest.raises(ValueError, match="no split 'dev'"):
        load_dataset(cfg, "dev", tmp_path / "cache")


def test_zip_slip_is_rejected(tmp_path: Path) -> None:
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.txt", "nope")
    with pytest.raises(RuntimeError, match="unsafe path"):
        extract_zip(evil, tmp_path / "target")
    assert not (tmp_path / "escape.txt").exists()


def test_shipped_configs_parse() -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    sci = load_config(root / "scifact.yaml")
    fiqa = load_config(root / "fiqa.yaml")
    assert (sci.dataset.name, sci.dataset.tune_split) == ("scifact", "train")
    assert (fiqa.dataset.name, fiqa.dataset.tune_split) == ("fiqa", "dev")
    assert sci.metrics == {"ndcg": 10, "recall": 100, "mrr": 10}

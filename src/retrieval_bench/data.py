"""The only place that downloads and parses corpus, queries and qrels.

Every retriever receives data through this module so comparisons stay fair.
BEIR zip layout: <name>/corpus.jsonl, <name>/queries.jsonl, <name>/qrels/<split>.tsv
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests

from retrieval_bench.config import DatasetConfig

CONNECT_TIMEOUT_S = 15
READ_TIMEOUT_S = 60
MAX_ATTEMPTS = 8
CHUNK_BYTES = 1 << 16


@dataclass(frozen=True)
class Doc:
    title: str
    text: str


@dataclass(frozen=True)
class Dataset:
    name: str
    split: str
    corpus: dict[str, Doc]
    queries: dict[str, str]  # only queries that have judgments in this split
    qrels: dict[str, dict[str, int]]


def md5_of(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - integrity check against a published checksum
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, md5: str | None = None) -> Path:
    """Download with resume + retry. Verifies md5 when given. Returns dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (md5 is None or md5_of(dest) == md5):
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(
                url, headers=headers, stream=True, timeout=(CONNECT_TIMEOUT_S, READ_TIMEOUT_S)
            ) as resp:
                if resp.status_code == 416:  # already complete
                    break
                resp.raise_for_status()
                resumed = resp.status_code == 206
                with part.open("ab" if resumed else "wb") as out:
                    for chunk in resp.iter_content(CHUNK_BYTES):
                        out.write(chunk)
            break
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(min(2**attempt, 30))
    else:
        raise RuntimeError(f"download failed after {MAX_ATTEMPTS} attempts: {url}: {last_error}")

    if md5 is not None and md5_of(part) != md5:
        part.unlink()
        raise RuntimeError(f"md5 mismatch for {url}; partial file deleted, retry the download")
    part.replace(dest)
    return dest


def extract_zip(archive: Path, target: Path) -> None:
    """Extract, rejecting members that would escape `target` (zip-slip)."""
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            if not (root / member.filename).resolve().is_relative_to(root):
                raise RuntimeError(f"unsafe path in archive: {member.filename}")
        zf.extractall(root)


def _read_corpus(path: Path) -> dict[str, Doc]:
    corpus: dict[str, Doc] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            corpus[str(row["_id"])] = Doc(title=row.get("title", ""), text=row.get("text", ""))
    return corpus


def _read_queries(path: Path) -> dict[str, str]:
    queries: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]
    return queries


def _read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)  # header: query-id, corpus-id, score
        for query_id, doc_id, score in reader:
            qrels.setdefault(query_id, {})[doc_id] = int(score)
    return qrels


def load_dataset(cfg: DatasetConfig, split: str, cache_dir: Path) -> Dataset:
    """Download (if needed), verify, extract and parse one split of a BEIR dataset."""
    root = cache_dir / "datasets"
    folder = root / cfg.name
    if not (folder / "corpus.jsonl").exists():
        archive = download(cfg.url, root / f"{cfg.name}.zip", cfg.md5)
        extract_zip(archive, root)

    qrels_path = folder / "qrels" / f"{split}.tsv"
    if not qrels_path.exists():
        raise ValueError(f"{cfg.name} has no split '{split}' ({qrels_path} not found)")

    qrels = _read_qrels(qrels_path)
    all_queries = _read_queries(folder / "queries.jsonl")
    queries = {qid: text for qid, text in all_queries.items() if qid in qrels}
    return Dataset(
        name=cfg.name,
        split=split,
        corpus=_read_corpus(folder / "corpus.jsonl"),
        queries=queries,
        qrels=qrels,
    )

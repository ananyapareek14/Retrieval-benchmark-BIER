"""On-disk embedding cache. Key = hash(model, dataset, relevant config fields, version)."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


def cache_key(model: str, dataset: str, fields: Mapping[str, Any], version: int) -> str:
    """Stable 32-hex-char key; changing any argument (or any field value) changes it."""
    payload = json.dumps(
        {"model": model, "dataset": dataset, "fields": dict(fields), "version": version},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class CachedEmbeddings:
    embeddings: npt.NDArray[np.float32]
    meta: dict[str, Any]


class EmbeddingCache:
    """One .npz per key under <root>/embeddings/. The key and doc ids are stored inside."""

    def __init__(self, root: Path) -> None:
        self._dir = root / "embeddings"

    def path(self, key: str) -> Path:
        return self._dir / f"{key}.npz"

    def load(self, key: str, doc_ids: Sequence[str]) -> CachedEmbeddings | None:
        """Return cached embeddings, or None on miss or any mismatch (key, ids, shape)."""
        path = self.path(key)
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data["key"]) != key:
                    return None
                if data["doc_ids"].tolist() != list(doc_ids):
                    return None
                embeddings = np.asarray(data["embeddings"], dtype=np.float32)
                meta = json.loads(str(data["meta"]))
        except (OSError, ValueError, KeyError):
            return None  # corrupt or partial file: treat as a miss
        if embeddings.shape[0] != len(doc_ids):
            return None
        return CachedEmbeddings(embeddings, meta)

    def save(
        self,
        key: str,
        doc_ids: Sequence[str],
        embeddings: npt.NDArray[np.float32],
        meta: Mapping[str, Any],
    ) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        tmp = self._dir / f"{key}.tmp"
        with tmp.open("wb") as handle:
            np.savez(
                handle,
                key=np.array(key),
                doc_ids=np.array(list(doc_ids)),
                embeddings=embeddings,
                meta=np.array(json.dumps(dict(meta))),
            )
        os.replace(tmp, self.path(key))

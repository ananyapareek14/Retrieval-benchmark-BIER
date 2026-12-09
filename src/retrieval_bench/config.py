"""YAML config loading. Dataset names, URLs and k values live in configs/, not in code."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    url: str
    md5: str
    eval_split: str
    tune_split: str


@dataclass(frozen=True)
class BenchConfig:
    dataset: DatasetConfig
    cache_dir: Path
    metrics: dict[str, int]


def _require(section: dict[str, Any], key: str, where: str) -> Any:
    if key not in section:
        raise ValueError(f"missing '{key}' in {where}")
    return section[key]


def load_config(path: str | Path) -> BenchConfig:
    """Parse a dataset/run YAML file into typed config objects."""
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at top level")

    ds = _require(raw, "dataset", str(path))
    dataset = DatasetConfig(
        name=str(_require(ds, "name", "dataset")),
        url=str(_require(ds, "url", "dataset")),
        md5=str(_require(ds, "md5", "dataset")),
        eval_split=str(_require(ds, "eval_split", "dataset")),
        tune_split=str(_require(ds, "tune_split", "dataset")),
    )
    metrics = {str(k): int(v) for k, v in _require(raw, "metrics", str(path)).items()}
    return BenchConfig(
        dataset=dataset,
        cache_dir=Path(str(_require(raw, "cache_dir", str(path)))),
        metrics=metrics,
    )

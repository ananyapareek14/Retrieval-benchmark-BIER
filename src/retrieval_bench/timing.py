"""Latency summaries. Index and query times are always reported separately."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def summarize_ms(latencies_s: Sequence[float]) -> dict[str, float]:
    """p50 / p95 / mean in milliseconds (numpy linear-interpolated percentiles)."""
    if not latencies_s:
        raise ValueError("no latencies to summarize")
    ms = np.asarray(latencies_s, dtype=np.float64) * 1000.0
    return {
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "mean_ms": float(ms.mean()),
        "n": float(len(ms)),
    }

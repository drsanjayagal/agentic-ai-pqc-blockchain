"""Metric summarizers over block results."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def summarize_block_results(results: List[Any]) -> Dict[str, float]:
    if not results:
        return {}
    tps = np.array([r.tps for r in results], dtype=float)
    lat = np.array([r.total_latency_ms for r in results], dtype=float)
    val = np.array([r.validation_ms for r in results], dtype=float)
    cons = np.array([r.consensus_ms for r in results], dtype=float)
    prop = np.array([r.propagation_ms for r in results], dtype=float)
    inv = np.array([r.invalid_rate for r in results], dtype=float)
    return {
        "n_blocks": float(len(results)),
        "tps_mean": float(tps.mean()),
        "tps_std": float(tps.std()),
        "latency_mean_ms": float(lat.mean()),
        "latency_std_ms": float(lat.std()),
        "validation_mean_ms": float(val.mean()),
        "consensus_mean_ms": float(cons.mean()),
        "propagation_mean_ms": float(prop.mean()),
        "invalid_rate_mean": float(inv.mean()),
    }
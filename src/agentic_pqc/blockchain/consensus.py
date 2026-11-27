"""Simulated PBFT-like consensus."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict

import numpy as np


@dataclass
class ConsensusOutcome:
    n_nodes: int
    n_byzantine: int
    reached_consensus: bool
    latency_ms: float
    n_rounds: int

    def as_row(self) -> Dict[str, Any]:
        return asdict(self)


class PBFTConsensus:
    """Simulate a PBFT-like consensus round.

    Consensus is *reached* if the Byzantine fraction is strictly below the
    configured threshold (default 1/3). Latency is sampled from a base value
    plus jitter; it is a **simulated** quantity, not a deployment measurement.
    """

    def __init__(
        self,
        byzantine_fraction_threshold: float = 0.33,
        latency_base_ms: float = 20.0,
        latency_jitter_ms: float = 5.0,
        seed_bundle: Any = None,
    ):
        self.threshold = byzantine_fraction_threshold
        self.latency_base_ms = latency_base_ms
        self.latency_jitter_ms = latency_jitter_ms
        self.rng = np.random.default_rng(getattr(seed_bundle, "numpy_seed", 0))

    def run_round(self, n_nodes: int, n_byzantine: int) -> ConsensusOutcome:
        frac = n_byzantine / n_nodes if n_nodes else 0.0
        reached = frac < self.threshold
        base = self.latency_base_ms * (1.0 + 2.0 * frac)
        lat = max(0.0, float(self.rng.normal(base, self.latency_jitter_ms)))
        rounds = 1 if reached else 2
        return ConsensusOutcome(
            n_nodes=n_nodes,
            n_byzantine=n_byzantine,
            reached_consensus=reached,
            latency_ms=lat,
            n_rounds=rounds,
        )
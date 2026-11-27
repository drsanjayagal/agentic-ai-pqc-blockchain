"""Transaction schema and pool."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List

import numpy as np

from agentic_pqc.random_state import SeedBundle


@dataclass
class Transaction:
    tx_id: str
    sender_agent_id: str
    receiver_agent_id: str
    amount: float
    timestamp_iso: str
    nonce: int
    signature_valid: int
    is_malicious_ground_truth: int
    is_replay_ground_truth: int
    is_manipulated_ground_truth: int
    crypto_scheme: str
    verification_latency_ms: float
    scenario_id: str
    experiment_id: str

    def as_row(self) -> Dict[str, Any]:
        return asdict(self)


class TransactionPool:
    def __init__(self, seed_bundle: SeedBundle):
        self.rng = seed_bundle.numpy_rng()
        self.txs: List[Transaction] = []

    def add(self, tx: Transaction) -> None:
        self.txs.append(tx)

    def sample(self, n: int) -> List[Transaction]:
        if n >= len(self.txs):
            out = list(self.txs)
            self.txs.clear()
            return out
        idx = self.rng.choice(len(self.txs), size=n, replace=False)
        chosen = [self.txs[i] for i in idx]
        self.txs = [t for i, t in enumerate(self.txs) if i not in set(idx)]
        return chosen
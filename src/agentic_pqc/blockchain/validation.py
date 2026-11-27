"""Block and transaction validation with simulated cryptographic cost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from agentic_pqc.blockchain.transactions import Transaction


@dataclass
class ValidationResult:
    n_valid: int
    n_invalid: int
    total_validation_ms: float
    per_tx_ms: float
    invalid_tx_rate: float


class BlockValidator:
    """Validate a batch of transactions.

    Verification cost is *simulated* by sampling the configured per-tx latency
    (in ms) for the chosen crypto scheme, not by executing real crypto here.
    Real per-algorithm measurements are produced by the ``cryptography`` module.
    """

    def __init__(self, crypto_latency_ms: Dict[str, float], seed_bundle=None):
        import numpy as np
        self.rng = np.random.default_rng(getattr(seed_bundle, "numpy_seed", 0))
        self.crypto_latency_ms = crypto_latency_ms

    def validate_batch(self, batch: List[Transaction]) -> ValidationResult:
        if not batch:
            return ValidationResult(0, 0, 0.0, 0.0, 0.0)
        per_tx: List[float] = []
        n_valid = 0
        for tx in batch:
            mean = float(self.crypto_latency_ms.get(tx.crypto_scheme, 1.0))
            sim_ms = max(0.0, float(self.rng.normal(mean, mean * 0.1)))
            # Intrinsic validity: signature must be valid and not manipulated
            if tx.signature_valid and not tx.is_manipulated_ground_truth:
                n_valid += 1
            per_tx.append(sim_ms)
        total = float(sum(per_tx))
        n = len(batch)
        return ValidationResult(
            n_valid=n_valid,
            n_invalid=n - n_valid,
            total_validation_ms=total,
            per_tx_ms=total / n,
            invalid_tx_rate=(n - n_valid) / n,
        )
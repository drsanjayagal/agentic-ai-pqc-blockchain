"""Simulated blockchain network: nodes, propagation, congestion."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List

import numpy as np

from agentic_pqc.blockchain.consensus import PBFTConsensus
from agentic_pqc.blockchain.transactions import Transaction, TransactionPool
from agentic_pqc.blockchain.validation import BlockValidator
from agentic_pqc.random_state import SeedBundle


@dataclass
class BlockResult:
    block_id: int
    n_tx: int
    n_valid: int
    n_invalid: int
    validation_ms: float
    consensus_ms: float
    propagation_ms: float
    total_latency_ms: float
    reached_consensus: bool
    n_byzantine: int
    n_nodes: int
    tps: float
    invalid_rate: float
    crypto_scheme: str

    def as_row(self) -> Dict[str, Any]:
        return asdict(self)


class BlockchainNetwork:
    """Simulated multi-node blockchain network.

    .. warning::
        This is a **simulation**. It does not deploy to any production blockchain.
        Latencies are sampled from configured distributions and are not real
        network measurements.
    """

    def __init__(
        self,
        blockchain_cfg: Dict[str, Any],
        crypto_latency_ms: Dict[str, float],
        crypto_scheme: str,
        seed_bundle: SeedBundle,
    ):
        self.cfg = blockchain_cfg
        self.n_nodes = int(blockchain_cfg["n_nodes"])
        self.block_capacity = int(blockchain_cfg["block_capacity"])
        self.rng = seed_bundle.numpy_rng()
        self.consensus = PBFTConsensus(
            byzantine_fraction_threshold=blockchain_cfg["consensus"]["byzantine_fraction_threshold"],
            latency_base_ms=blockchain_cfg["consensus"]["latency_base_ms"],
            latency_jitter_ms=blockchain_cfg["consensus"]["latency_jitter_ms"],
            seed_bundle=seed_bundle,
        )
        self.validator = BlockValidator(crypto_latency_ms=crypto_latency_ms, seed_bundle=seed_bundle)
        self.prop_mean = float(blockchain_cfg["network"]["propagation_delay_ms_mean"])
        self.prop_std = float(blockchain_cfg["network"]["propagation_delay_ms_std"])
        self.congestion = float(blockchain_cfg["network"]["congestion_level"])
        self.crypto_scheme = crypto_scheme

    def process_block(self, block_id: int, pool: TransactionPool) -> BlockResult:
        batch = pool.sample(self.block_capacity)
        vr = self.validator.validate_batch(batch)
        n_byz = int(round(self.n_nodes * self.cfg["consensus"]["byzantine_fraction_threshold"] * self.rng.uniform(0.0, 1.2)))
        n_byz = min(n_byz, self.n_nodes - 1)
        cons = self.consensus.run_round(self.n_nodes, n_byz)
        prop = max(0.0, float(self.rng.normal(self.prop_mean, self.prop_std))) * (1.0 + 2.0 * self.congestion)
        total = vr.total_validation_ms + cons.latency_ms + prop
        tps = (len(batch) / (total / 1000.0)) if total > 0 else 0.0
        return BlockResult(
            block_id=block_id,
            n_tx=len(batch),
            n_valid=vr.n_valid,
            n_invalid=vr.n_invalid,
            validation_ms=vr.total_validation_ms,
            consensus_ms=cons.latency_ms,
            propagation_ms=prop,
            total_latency_ms=total,
            reached_consensus=cons.reached_consensus,
            n_byzantine=n_byz,
            n_nodes=self.n_nodes,
            tps=tps,
            invalid_rate=vr.invalid_tx_rate,
            crypto_scheme=self.crypto_scheme,
        )
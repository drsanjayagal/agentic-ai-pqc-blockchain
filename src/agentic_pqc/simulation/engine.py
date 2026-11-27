"""High-level simulation engine used by scripts/run_simulation.py."""

from __future__ import annotations

from typing import Any, Dict, List

from agentic_pqc.config import load_config
from agentic_pqc.random_state import make_seed_bundle
from agentic_pqc.simulation.environment import SimulationEnvironment, EnvironmentOutputs


class SimulationEngine:
    def __init__(self, config: Dict[str, Any] | None = None, master_seed: int | None = None):
        self.cfg = config or load_config(["default", "dataset", "agents", "blockchain", "pqc", "attacks"])
        if master_seed is None:
            master_seed = int(self.cfg["random"]["master_seed"])
        self.master_seed = master_seed
        self.bundle = make_seed_bundle(master_seed, "engine")

    def build_crypto_latency_map(self, scheme: str) -> Dict[str, float]:
        estimates = self.cfg.get("pqc", {}).get("simulated_estimates", {})
        return {
            "ML-KEM-768": estimates.get("ML-KEM-768", {}).get("decaps_ms", 0.2),
            "ML-DSA-65": estimates.get("ML-DSA-65", {}).get("verify_ms", 0.4),
            "SLH-DSA-SHA2-128s": estimates.get("SLH-DSA-SHA2-128s", {}).get("verify_ms", 3.0),
            "RSA-2048": estimates.get("RSA-2048", {}).get("verify_ms", 0.2),
            "ECDSA-P256": estimates.get("ECDSA-P256", {}).get("verify_ms", 1.2),
        }

    def run_once(
        self,
        n_agents: int,
        n_tx: int,
        n_blocks: int = 10,
        events_per_agent: int = 5,
        n_attacks: int = 0,
        crypto_scheme: str = "ML-DSA-65",
        scenario_id: str = "S0",
        experiment_id: str = "E0",
    ):
        latency_map = self.build_crypto_latency_map(crypto_scheme)
        env = SimulationEnvironment(self.cfg, self.bundle, latency_map, crypto_scheme=crypto_scheme)
        outputs = env.run(n_agents, n_tx, events_per_agent, n_attacks, scenario_id, experiment_id)
        blocks = env.run_blockchain(outputs.transactions, n_blocks)
        return outputs, blocks
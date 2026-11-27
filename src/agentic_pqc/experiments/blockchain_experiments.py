"""Experiment 2: Blockchain performance."""

from __future__ import annotations

from typing import Any, Dict, List

from agentic_pqc.config import load_config
from agentic_pqc.simulation.engine import SimulationEngine
from agentic_pqc.simulation.metrics import summarize_block_results


def run_experiment_2(config: Dict[str, Any] | None = None) -> List[Dict[str, Any]]:
    cfg = config or load_config(["default", "dataset", "agents", "blockchain", "pqc", "attacks", "experiments"])
    mode = cfg["run"]["mode"]
    n_agents = cfg["dataset"]["sizes"][mode]["agent_profiles"]
    n_tx = cfg["dataset"]["sizes"][mode]["blockchain_transactions"]

    rows: List[Dict[str, Any]] = []
    for pqc_enabled in cfg["experiments"]["blockchain"]["pqc_enabled"]:
        scheme = "ML-DSA-65" if pqc_enabled else "ECDSA-P256"
        engine = SimulationEngine(cfg)
        outputs, blocks = engine.run_once(
            n_agents=n_agents, n_tx=n_tx, n_blocks=20, crypto_scheme=scheme,
            experiment_id="E2_blockchain_performance",
        )
        summary = summarize_block_results(blocks)
        summary["pqc_enabled"] = int(pqc_enabled)
        summary["crypto_scheme"] = scheme
        summary["experiment"] = "E2_blockchain_performance"
        rows.append(summary)
    return rows
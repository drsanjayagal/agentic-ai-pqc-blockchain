"""Experiment 3: Agent trustworthiness under normal vs adversarial conditions."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from agentic_pqc.agents.trust import TrustEngine
from agentic_pqc.config import load_config
from agentic_pqc.random_state import make_seed_bundle
from agentic_pqc.simulation.environment import SimulationEnvironment


def _summarize_trust(agents) -> Dict[str, float]:
    trust = np.array([a.trust_score for a in agents])
    anomaly = np.array([a.behavioural_anomaly_score for a in agents])
    mal = np.array([a.is_malicious_ground_truth for a in agents], dtype=float)
    return {
        "n_agents": int(len(agents)),
        "trust_mean": float(trust.mean()),
        "trust_std": float(trust.std()),
        "anomaly_mean": float(anomaly.mean()),
        "malicious_rate": float(mal.mean()),
        "trust_gap_mean": float(trust[mal == 0].mean() - trust[mal == 1].mean()) if mal.sum() > 0 and (mal == 0).sum() > 0 else float("nan"),
    }


def run_experiment_3(config: Dict[str, Any] | None = None) -> List[Dict[str, Any]]:
    cfg = config or load_config(["default", "dataset", "agents", "blockchain", "pqc", "attacks", "experiments"])
    mode = cfg["run"]["mode"]
    n = cfg["dataset"]["sizes"][mode]["agent_profiles"]
    bundle = make_seed_bundle(cfg["random"]["master_seed"], "exp3")
    env = SimulationEnvironment(cfg, bundle, env_crypto_latency_fallback(cfg), crypto_scheme="ML-DSA-65")
    rows = []
    for scenario in cfg["experiments"]["trust"]["scenarios"]:
        n_attacks = 0 if scenario == "normal" else max(5, n // 50)
        out = env.run(n_agents=n, n_tx=max(10, n), n_attacks=n_attacks,
                      scenario_id=scenario.upper(), experiment_id="E3_trust")
        summary = _summarize_trust(out.agents)
        summary["scenario"] = scenario
        summary["experiment"] = "E3_trust"
        rows.append(summary)
    return rows


def env_crypto_latency_fallback(cfg):
    from agentic_pqc.simulation.engine import SimulationEngine
    return SimulationEngine(cfg).build_crypto_latency_map("ML-DSA-65")
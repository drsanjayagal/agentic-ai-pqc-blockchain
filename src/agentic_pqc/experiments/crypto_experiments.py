"""Experiment 1: Cryptographic performance comparison."""

from __future__ import annotations

from typing import Any, Dict, List

from agentic_pqc.config import load_config
from agentic_pqc.cryptography.benchmarks import BenchmarkRunner


def run_experiment_1(config: Dict[str, Any] | None = None) -> List[Dict[str, Any]]:
    cfg = config or load_config(["default", "pqc", "experiments"])
    mode = cfg["run"]["mode"]
    n_iter = cfg["pqc"]["benchmark"][f"n_iterations_{mode}"]
    algos = cfg["experiments"]["crypto"]["algorithms"]

    pqc_algos = [a for a in algos if a.startswith(("ML-", "SLH-"))]
    classical_algos = [a for a in algos if a not in pqc_algos]
    runner = BenchmarkRunner(
        pqc_algorithms=pqc_algos,
        classical_algorithms=classical_algos,
        n_iterations=n_iter,
        sim_cfg=cfg["pqc"]["simulated_estimates"],
        mode=cfg["pqc"].get("mode", "auto"),
    )
    rows = [r.as_row() for r in runner.run_all()]
    for r in rows:
        r["experiment"] = "E1_crypto_performance"
        r["master_seed"] = cfg["random"]["master_seed"]
    return rows
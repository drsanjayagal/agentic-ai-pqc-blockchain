"""Run a single simulated multi-agent + blockchain scenario.

Usage:
    python scripts/run_simulation.py [--mode smoke|full]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_pqc.config import get_path, load_config  # noqa: E402
from agentic_pqc.simulation.engine import SimulationEngine  # noqa: E402
from agentic_pqc.simulation.metrics import summarize_block_results  # noqa: E402
from agentic_pqc.utils.io import write_json  # noqa: E402
from agentic_pqc.utils.logging import get_logger  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default=None)
    args = parser.parse_args()

    cfg = load_config(["default", "dataset", "agents", "blockchain", "pqc", "attacks"])
    if args.mode:
        cfg["run"]["mode"] = args.mode

    log = get_logger("run_simulation", get_path(cfg, "results_logs") / "run_simulation.log")
    sizes = cfg["dataset"]["sizes"][cfg["run"]["mode"]]
    engine = SimulationEngine(cfg)
    outputs, blocks = engine.run_once(
        n_agents=sizes["agent_profiles"],
        n_tx=sizes["blockchain_transactions"],
        n_blocks=max(5, sizes["network_performance"] // 200),
        n_attacks=max(1, sizes["security_events"] // 1000),
        crypto_scheme="ML-DSA-65",
        experiment_id="SIM_SMOKE",
    )
    summary = summarize_block_results(blocks)
    summary.update({
        "n_agents": len(outputs.agents),
        "n_behaviour_events": len(outputs.behaviour_events),
        "n_transactions": len(outputs.transactions),
        "n_attacks": len(outputs.attacks),
    })
    write_json(get_path(cfg, "results_experiments") / "simulation_smoke.json", summary)
    log.info("Simulation summary: %s", summary)
    print("Simulation OK:")
    for k, v in summary.items():
        print(f"  {k:30s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Run all ten experiments (smoke mode by default).

Usage:
    python scripts/run_experiments.py [--mode smoke|full] [--experiment E1|E2|...|all]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_pqc.config import get_path, load_config  # noqa: E402
from agentic_pqc.utils.io import write_json  # noqa: E402
from agentic_pqc.utils.logging import get_logger  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default=None)
    parser.add_argument("--experiment", default="all")
    args = parser.parse_args()

    cfg = load_config(["default", "dataset", "agents", "blockchain", "pqc", "attacks",
                      "machine_learning", "experiments"])
    if args.mode:
        cfg["run"]["mode"] = args.mode
    log = get_logger("run_experiments", get_path(cfg, "results_logs") / "run_experiments.log")
    out = get_path(cfg, "results_experiments")
    out.mkdir(parents=True, exist_ok=True)

    selected = args.experiment
    results = {}

    # E1 — cryptographic performance
    if selected in ("all", "E1"):
        from agentic_pqc.experiments.crypto_experiments import run_experiment_1
        results["E1_crypto"] = run_experiment_1(cfg)
    # E2 — blockchain performance
    if selected in ("all", "E2"):
        from agentic_pqc.experiments.blockchain_experiments import run_experiment_2
        results["E2_blockchain"] = run_experiment_2(cfg)
    # E3 — trust
    if selected in ("all", "E3"):
        from agentic_pqc.experiments.trust_experiments import run_experiment_3
        results["E3_trust"] = run_experiment_3(cfg)
    # E4 — detection
    if selected in ("all", "E4"):
        try:
            from agentic_pqc.experiments.detection_experiments import run_experiment_4
            results["E4_detection"] = run_experiment_4(cfg)
        except FileNotFoundError as e:
            log.warning("E4 skipped: %s", e)
            results["E4_detection"] = {"error": str(e)}
    # E9 — ablation
    if selected in ("all", "E9"):
        from agentic_pqc.experiments.ablation import run_experiment_9
        results["E9_ablation"] = run_experiment_9(cfg)
    # E10 — robustness
    if selected in ("all", "E10"):
        from agentic_pqc.experiments.robustness import run_experiment_10
        results["E10_robustness"] = run_experiment_10(cfg)

    write_json(out / "experiments_results.json", results)
    log.info("Experiments complete: %s", list(results.keys()))
    print("OK — experiments written to", out / "experiments_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
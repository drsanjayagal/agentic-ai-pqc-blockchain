"""Generate all synthetic datasets.

Usage:
    python scripts/generate_dataset.py [--mode smoke|full]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_pqc.config import load_config, get_path  # noqa: E402
from agentic_pqc.datasets.generator import DatasetGenerator  # noqa: E402
from agentic_pqc.utils.logging import get_logger  # noqa: E402
from agentic_pqc.utils.reproducibility import write_environment_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default=None)
    parser.add_argument("--config", default=None, help="Optional override YAML.")
    args = parser.parse_args()

    cfg = load_config(["default", "dataset", "agents", "blockchain", "pqc", "attacks", "machine_learning"])
    if args.mode:
        cfg["run"]["mode"] = args.mode

    log = get_logger("generate_dataset", get_path(cfg, "results_logs") / "generate_dataset.log")
    log.info("Starting dataset generation (mode=%s)", cfg["run"]["mode"])

    out_dir = get_path(cfg, "data_raw")
    write_environment_report(get_path(cfg, "data_metadata") / "environment.json")

    gen = DatasetGenerator(cfg, mode=cfg["run"]["mode"])
    frames = gen.generate_all(output_dir=out_dir)
    log.info("Dataset sizes: %s", {k: len(v) for k, v in frames.items()})
    log.info("Wrote CSV+Parquet to %s", out_dir)
    print("OK — datasets generated in", out_dir)
    for name, df in frames.items():
        print(f"  {name:35s} rows={len(df):>8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
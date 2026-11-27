"""Evaluate saved models against the held-out test split.

Usage:
    python scripts/evaluate_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_pqc.config import get_path, load_config  # noqa: E402
from agentic_pqc.ml.evaluation import evaluate_classifier  # noqa: E402
from agentic_pqc.ml.preprocessing import build_agent_feature_matrix  # noqa: E402
from agentic_pqc.utils.io import write_json  # noqa: E402
from agentic_pqc.utils.logging import get_logger  # noqa: E402


def main() -> int:
    cfg = load_config(["default", "machine_learning", "dataset"])
    log = get_logger("evaluate_models", get_path(cfg, "results_logs") / "evaluate_models.log")
    raw = get_path(cfg, "data_raw") / "agent_profiles.csv"
    if not raw.exists():
        log.error("Missing %s", raw)
        return 2
    df = pd.read_csv(raw)
    splits = build_agent_feature_matrix(
        df, "is_malicious_ground_truth",
        test_size=cfg["ml"]["test_size"], val_size=cfg["ml"]["val_size"],
        random_state=cfg["ml"]["random_state"],
    )
    model_dir = get_path(cfg, "results_models")
    metrics = {}
    for path in sorted(model_dir.glob("*.joblib")):
        pack = joblib.load(path)
        m = evaluate_classifier(pack["model"], pack["kind"], splits["X_test"], splits["y_test"])
        metrics[path.stem] = m
        log.info("%s F1=%.3f", path.stem, m["f1"])
    out = get_path(cfg, "results_metrics") / "model_evaluation.json"
    write_json(out, metrics)
    print("OK — metrics written to", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
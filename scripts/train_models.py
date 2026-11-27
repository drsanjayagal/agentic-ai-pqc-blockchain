"""Train all configured ML models on agent-profile data.

Usage:
    python scripts/train_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_pqc.config import get_path, load_config  # noqa: E402
from agentic_pqc.ml.preprocessing import build_agent_feature_matrix  # noqa: E402
from agentic_pqc.ml.training import train_models  # noqa: E402
from agentic_pqc.utils.io import write_json  # noqa: E402
from agentic_pqc.utils.logging import get_logger  # noqa: E402


def main() -> int:
    cfg = load_config(["default", "machine_learning", "dataset"])
    log = get_logger("train_models", get_path(cfg, "results_logs") / "train_models.log")

    raw = get_path(cfg, "data_raw") / "agent_profiles.csv"
    if not raw.exists():
        log.error("Missing %s — run generate_dataset.py first.", raw)
        return 2
    df = pd.read_csv(raw)
    splits = build_agent_feature_matrix(
        df,
        target="is_malicious_ground_truth",
        test_size=cfg["ml"]["test_size"],
        val_size=cfg["ml"]["val_size"],
        random_state=cfg["ml"]["random_state"],
    )
    models = train_models(splits, cfg["ml"])
    model_dir = get_path(cfg, "results_models")
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, pack in models.items():
        path = model_dir / f"{name}.joblib"
        joblib.dump(pack, path)
        manifest[name] = {"kind": pack["kind"], "path": str(path)}
        log.info("Saved %s", path)
    write_json(model_dir / "manifest.json", manifest)
    print("Trained models:", list(models.keys()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
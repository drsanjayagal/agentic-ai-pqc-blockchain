"""Experiment 4: ML threat detection comparison."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from agentic_pqc.config import get_path, load_config
from agentic_pqc.ml.evaluation import evaluate_classifier
from agentic_pqc.ml.preprocessing import build_agent_feature_matrix
from agentic_pqc.ml.training import train_models


def _load_agent_profiles(cfg: Dict[str, Any]) -> pd.DataFrame:
    path = get_path(cfg, "data_raw") / "agent_profiles.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/generate_dataset.py` first."
        )
    return pd.read_csv(path)


def run_experiment_4(config: Dict[str, Any] | None = None) -> List[Dict[str, Any]]:
    cfg = config or load_config(["default", "machine_learning", "dataset", "experiments"])
    df = _load_agent_profiles(cfg)
    splits = build_agent_feature_matrix(
        df,
        target="is_malicious_ground_truth",
        test_size=cfg["ml"]["test_size"],
        val_size=cfg["ml"]["val_size"],
        random_state=cfg["ml"]["random_state"],
    )
    models = train_models(splits, cfg["ml"], model_names=cfg["experiments"]["detection"]["models"])
    rows: List[Dict[str, Any]] = []
    for name, pack in models.items():
        metrics = evaluate_classifier(pack["model"], pack["kind"], splits["X_test"], splits["y_test"])
        metrics["model"] = name
        metrics["experiment"] = "E4_detection"
        rows.append(metrics)
    return rows
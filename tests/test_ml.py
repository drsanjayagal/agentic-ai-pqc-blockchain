import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from agentic_pqc.ml.preprocessing import build_agent_feature_matrix
from agentic_pqc.ml.training import train_models
from agentic_pqc.ml.evaluation import evaluate_classifier


def _synthetic_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    cats = ["honest", "malicious", "selfish", "compromised", "byzantine",
            "colluding", "resource_constrained", "untrusted_external"]
    risk = ["low", "moderate", "elevated", "high", "critical"]
    cat = rng.choice(cats, size=n)
    df = pd.DataFrame({
        "agent_category": cat,
        "trust_score": rng.uniform(0, 1, n),
        "reputation_score": rng.uniform(0, 1, n),
        "historical_behaviour_score": rng.uniform(0, 1, n),
        "transaction_frequency": rng.integers(0, 20, n),
        "communication_frequency": rng.integers(0, 20, n),
        "decision_confidence": rng.uniform(0, 1, n),
        "resource_utilization": rng.uniform(0, 1, n),
        "behavioural_anomaly_score": rng.uniform(0, 1, n),
        "risk_classification": rng.choice(risk, size=n),
        "risk_class_id": rng.integers(0, 5, n),
        "is_malicious_ground_truth": np.isin(cat, ["malicious", "colluding"]).astype(int),
        "scenario_id": "S0",
    })
    return df


def test_preprocessing_no_leakage():
    df = _synthetic_df()
    s = build_agent_feature_matrix(df, "is_malicious_ground_truth", group_col=None)
    for feat in s["feature_names"]:
        assert "ground_truth" not in feat


def test_training_and_evaluation_smoke():
    df = _synthetic_df()
    s = build_agent_feature_matrix(df, "is_malicious_ground_truth", group_col=None)
    cfg = {"random_state": 0, "models": {"decision_tree": {"max_depth": 4}}}
    models = train_models(s, cfg, model_names=["decision_tree"])
    m = evaluate_classifier(models["decision_tree"]["model"], "classifier", s["X_test"], s["y_test"])
    assert 0.0 <= m["accuracy"] <= 1.0
    assert 0.0 <= m["f1"] <= 1.0
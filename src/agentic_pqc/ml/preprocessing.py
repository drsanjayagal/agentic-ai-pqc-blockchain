"""Feature engineering and train/test splitting with group awareness.

Leakage guards
--------------
Two columns are *identity attributes*, not behavioural observables:

- ``agent_category`` — the true category is a deterministic function of
  the label (``malicious`` / ``colluding`` → ``is_malicious_ground_truth=1``).
  Using this column leaks the label directly.
- ``risk_classification`` (and its one-hot) — derived from the generative
  ``(trust, anomaly)`` variables, which are themselves category-conditioned.
  Using it also leaks the label.

Both are therefore **excluded from the feature matrix**. All ``*_ground_truth``
columns are also excluded, and ``risk_class_id`` is excluded.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Behavioural / observable numeric features only.
NUMERIC_FEATURES = [
    "trust_score",
    "reputation_score",
    "historical_behaviour_score",
    "transaction_frequency",
    "communication_frequency",
    "decision_confidence",
    "resource_utilization",
    "behavioural_anomaly_score",
]

# Columns known to leak the label — never included.
LEAKY_COLUMNS = {
    "agent_category",          # identity attribute == label source
    "risk_classification",     # derived from generative variables
    "risk_class_id",           # derived from generative variables
}

# ID / timestamp columns are not predictive.
NON_FEATURE_COLUMNS = {
    "agent_id",
    "scenario_id",
    "experiment_id",
    "logical_timestamp",
}


def build_agent_feature_matrix(
    df: pd.DataFrame,
    target: str = "is_malicious_ground_truth",
    group_col: str | None = "scenario_id",
    test_size: float = 0.25,
    val_size: float = 0.15,
    random_state: int = 20250101,
) -> Dict[str, Any]:
    """Build X/y splits without target leakage.

    Only behavioural numeric features are used. Identity and derived-label
    columns are explicitly excluded (see module docstring). A group-aware
    split (``group_col``) is used when the column has >2 unique values,
    which prevents the same scenario appearing in train and test.
    """
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found.")

    feature_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    if not feature_cols:
        raise ValueError(
            "None of the expected numeric features are present. "
            f"Available columns: {list(df.columns)}"
        )

    # Sanity check: no leaky column may sneak in.
    for bad in LEAKY_COLUMNS | NON_FEATURE_COLUMNS:
        assert bad not in feature_cols, f"Leaky column '{bad}' present in feature set."

    X = df[feature_cols].copy()
    y = df[target].astype(int).copy()

    groups = df[group_col] if group_col in df.columns else None

    if groups is not None and groups.nunique() > 2:
        unique_groups = groups.dropna().unique().tolist()
        rng = np.random.default_rng(random_state)
        rng.shuffle(unique_groups)
        n_test_groups = max(1, int(round(len(unique_groups) * test_size)))
        test_groups = set(unique_groups[:n_test_groups])
        test_mask = groups.isin(test_groups).values
        X_train_full, y_train_full = X.loc[~test_mask], y.loc[~test_mask]
        X_test, y_test = X.loc[test_mask], y.loc[test_mask]
    else:
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state,
            stratify=y if y.nunique() > 1 else None,
        )

    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full, test_size=val_size,
            random_state=random_state,
            stratify=y_train_full if y_train_full.nunique() > 1 else None,
        )
    except ValueError:
        X_train = X_train_full
        X_val = X_train_full.iloc[:0]
        y_train = y_train_full
        y_val = y_train_full.iloc[:0]

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "feature_names": list(X.columns),
    }
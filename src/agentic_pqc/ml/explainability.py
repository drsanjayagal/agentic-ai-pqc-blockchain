"""Explainability utilities: permutation importance and optional SHAP."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def permutation_importance_table(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 10,
    random_state: int = 20250101,
) -> List[Dict[str, Any]]:
    """Permutation importance for any sklearn-style classifier."""
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=random_state, scoring="f1"
    )
    rows = []
    for i, feat in enumerate(X.columns):
        rows.append({
            "feature": str(feat),
            "importance_mean": float(result.importances_mean[i]),
            "importance_std": float(result.importances_std[i]),
        })
    rows.sort(key=lambda r: r["importance_mean"], reverse=True)
    return rows


def try_shap_values(model: Any, X: pd.DataFrame, max_samples: int = 200) -> Dict[str, Any] | None:
    """Return SHAP values dict, or None if SHAP is not installed."""
    try:
        import shap  # type: ignore
    except Exception:
        return None
    Xs = X.iloc[: max(1, min(max_samples, len(X)))]
    try:
        explainer = shap.Explainer(model, Xs)
        values = explainer(Xs)
        return {
            "feature_names": list(Xs.columns),
            "values": np.asarray(values.values).tolist(),
            "base_values": np.asarray(values.base_values).tolist() if hasattr(values, "base_values") else None,
        }
    except Exception:
        return None
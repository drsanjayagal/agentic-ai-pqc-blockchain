"""Model construction and training for the ML threat-detection pipeline.

Design notes
------------
- **Class imbalance**: the malicious rate in the synthetic dataset is ~7%.
  All supervised classifiers are constructed with ``class_weight="balanced"``
  (where supported) so the minority class is not collapsed to all-zero
  predictions.
- **SVM calibration**: ``SVC(probability=True)`` is deprecated in
  scikit-learn 1.9+. We instead wrap an ``SVC`` in ``CalibratedClassifierCV``
  with ``method="sigmoid"`` and internal 3-fold CV. The resulting estimator
  exposes ``predict_proba`` and behaves consistently in ``evaluate_classifier``.
- **LOF novelty mode**: ``LocalOutlierFactor`` must be created with
  ``novelty=True`` so that ``.predict()`` and ``.decision_function()`` are
  available on held-out data. Without it, sklearn raises
  ``AttributeError: predict is not available when novelty=False``.
- **Optional dependencies**: XGBoost is used only if installed. If missing,
  the model is silently omitted and the rest of the pipeline proceeds
  unaffected.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

# --- optional dependency flags ------------------------------------------------
try:
    from xgboost import XGBClassifier  # type: ignore
    _HAS_XGB = True
except Exception:  # pragma: no cover
    _HAS_XGB = False


# --- sklearn imports ----------------------------------------------------------
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import SVC, OneClassSVM
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# Classifier construction
# ---------------------------------------------------------------------------


def _make_classifiers(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Build a mapping of supervised-classifier name -> unfitted estimator."""
    m = cfg.get("models", {}) or {}
    rs = int(cfg.get("random_state", 20250101))

    # --- Decision Tree ---------------------------------------------------
    dt_cfg = dict(m.get("decision_tree", {}) or {})
    dt_cfg.setdefault("random_state", rs)
    dt_cfg.setdefault("class_weight", "balanced")
    models: Dict[str, Any] = {
        "decision_tree": DecisionTreeClassifier(**dt_cfg),
    }

    # --- Random Forest ---------------------------------------------------
    rf_cfg = dict(m.get("random_forest", {}) or {})
    rf_cfg.setdefault("random_state", rs)
    rf_cfg.setdefault("class_weight", "balanced")
    # n_jobs default: -1 already; respect a configured value if present
    models["random_forest"] = RandomForestClassifier(**rf_cfg)

    # --- Logistic Regression --------------------------------------------
    lr_cfg = dict(m.get("logistic_regression", {}) or {})
    lr_cfg.setdefault("max_iter", 1000)
    lr_cfg.setdefault("class_weight", "balanced")
    models["logistic_regression"] = LogisticRegression(**lr_cfg)

    # --- SVM (calibrated, balanced) -------------------------------------
    svm_cfg = dict(m.get("svm", {}) or {})
    svm_cfg.pop("probability", None)            # remove deprecated arg
    svm_cfg.setdefault("class_weight", "balanced")
    svm_cfg.setdefault("kernel", "rbf")
    svm_cfg.setdefault("C", 1.0)
    svm_cfg.setdefault("gamma", "scale")
    svm_cfg.setdefault("random_state", rs)
    models["svm"] = CalibratedClassifierCV(
        estimator=SVC(**svm_cfg),
        method="sigmoid",
        cv=3,
    )

    # --- Gradient Boosting ----------------------------------------------
    gb_cfg = dict(m.get("gradient_boosting", {}) or {})
    gb_cfg.setdefault("random_state", rs)
    # GradientBoostingClassifier has no class_weight parameter
    models["gradient_boosting"] = GradientBoostingClassifier(**gb_cfg)

    # --- XGBoost (optional) ---------------------------------------------
    if _HAS_XGB:
        xg_cfg = dict(m.get("xgboost", {}) or {})
        # Accept both new and old sklearn/xgboost arg names
        xg_cfg.pop("use_label_encoder", None)
        xg_cfg.setdefault("random_state", rs)
        xg_cfg.setdefault("eval_metric", "logloss")
        xg_cfg.setdefault("n_jobs", -1)
        # scale_pos_weight helps with ~7% minority; use sqrt-inverse ratio
        xg_cfg.setdefault("scale_pos_weight", 4.0)
        models["xgboost"] = XGBClassifier(**xg_cfg)

    return models


# ---------------------------------------------------------------------------
# Anomaly detector construction
# ---------------------------------------------------------------------------


def _make_anomaly_detectors(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Build unfitted anomaly detectors.

    ``LocalOutlierFactor`` is forced into ``novelty=True`` mode; without this,
    sklearn exposes no ``predict`` / ``decision_function`` on held-out data.
    """
    a = cfg.get("anomaly", {}) or {}
    rs = int(cfg.get("random_state", 20250101))

    if_cfg = dict(a.get("isolation_forest", {}) or {})
    if_cfg.setdefault("random_state", rs)

    lof_cfg = dict(a.get("lof", {}) or {})
    lof_cfg["novelty"] = True  # force novelty mode
    lof_cfg.setdefault("n_neighbors", 20)
    lof_cfg.setdefault("contamination", 0.15)

    oc_cfg = dict(a.get("one_class_svm", {}) or {})
    oc_cfg.setdefault("nu", 0.15)
    oc_cfg.setdefault("kernel", "rbf")
    oc_cfg.setdefault("gamma", "scale")

    return {
        "isolation_forest": IsolationForest(**if_cfg),
        "lof": LocalOutlierFactor(**lof_cfg),
        "one_class_svm": OneClassSVM(**oc_cfg),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def train_models(
    splits: Dict[str, Any],
    cfg: Dict[str, Any],
    model_names: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Fit all requested models on the training split.

    Parameters
    ----------
    splits
        Dict returned by
        :func:`agentic_pqc.ml.preprocessing.build_agent_feature_matrix`.
        Must contain ``X_train`` and ``y_train``.
    cfg
        The ``ml`` section of the merged configuration.
    model_names
        If provided, only these models are trained. Unknown names are skipped
        with a warning. If ``None``, all available models are trained.

    Returns
    -------
    Dict mapping model name to a dict with keys:
        - ``"model"``: the fitted estimator
        - ``"kind"``: ``"classifier"`` or ``"anomaly"``
    """
    if "X_train" not in splits or "y_train" not in splits:
        raise KeyError("splits must contain 'X_train' and 'y_train'.")

    X_train = splits["X_train"]
    y_train = splits["y_train"]

    classifiers = _make_classifiers(cfg)
    anomaly = _make_anomaly_detectors(cfg)

    if model_names is None:
        model_names = list(classifiers.keys()) + list(anomaly.keys())

    results: Dict[str, Dict[str, Any]] = {}
    for name in model_names:
        if name in classifiers:
            clf = classifiers[name]
            clf.fit(X_train, y_train)
            results[name] = {"model": clf, "kind": "classifier"}
        elif name in anomaly:
            det = anomaly[name]
            det.fit(X_train)
            results[name] = {"model": det, "kind": "anomaly"}
        else:
            # Unknown / unavailable model — skip silently but mark in log.
            results.setdefault("_skipped", {}).setdefault("names", []).append(name)

    results.pop("_skipped", None) if "_skipped" in results and not results["_skipped"].get("names") else None
    return results


__all__ = ["train_models"]
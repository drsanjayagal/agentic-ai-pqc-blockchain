"""Classification and anomaly-detection metrics.

Conventions
-----------
- **Labels**: ``y_true`` / ``y_pred`` are ``{0, 1}`` where ``1 == malicious``.
- **Anomaly detectors**: scikit-learn's ``IsolationForest``,
  ``LocalOutlierFactor`` and ``OneClassSVM`` return ``-1`` for anomalies and
  ``+1`` for normal samples. ``decision_function`` / ``score_samples`` are
  **higher for normal** samples. This module inverts that convention so that
  "higher score == more malicious" consistently across every model type.
- **Defensive fallbacks**: if a model exposes neither ``predict_proba`` nor
  ``decision_function``, we fall back to ``predict()`` and binarise
  ``(-1, +1) -> (1, 0)`` for anomaly detectors.
- **Edge cases**: when the test set contains only one class, ROC-AUC and
  PR-AUC are returned as ``NaN`` (not raised) so downstream pipelines do not
  crash.
"""

from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Score / label extraction
# ---------------------------------------------------------------------------


def _predict_scores(model: Any, kind: str, X) -> np.ndarray:
    """Return a score array where **higher = more malicious/anomalous**.

    For classifiers, the score is ``P(y=1)`` when ``predict_proba`` is
    available, otherwise a sigmoid of the decision function. For anomaly
    detectors, the score is the negated ``score_samples`` (or
    ``decision_function``) so that higher scores correspond to more anomalous
    points — matching the ``1 == malicious`` label convention.
    """
    if kind == "classifier":
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            if proba.ndim == 2 and proba.shape[1] >= 2:
                return np.asarray(proba[:, 1], dtype=float)
            # Degenerate single-class classifier
            return np.asarray(proba).ravel().astype(float)
        if hasattr(model, "decision_function"):
            raw = np.asarray(model.decision_function(X), dtype=float).ravel()
            return 1.0 / (1.0 + np.exp(-raw))  # sigmoid
        # Last resort
        pred = np.asarray(model.predict(X)).astype(float).ravel()
        return pred

    # --- anomaly detectors ---
    if hasattr(model, "score_samples"):
        return -np.asarray(model.score_samples(X), dtype=float).ravel()
    if hasattr(model, "decision_function"):
        return -np.asarray(model.decision_function(X), dtype=float).ravel()
    pred = np.asarray(model.predict(X)).ravel()
    # sklearn anomaly convention: -1 = anomaly, +1 = normal
    return np.where(pred == -1, 1.0, 0.0)


def _predict_labels(model: Any, kind: str, X) -> np.ndarray:
    """Return binary labels ``{0, 1}`` where ``1 == malicious/anomalous``."""
    if kind == "classifier":
        return np.asarray(model.predict(X)).astype(int).ravel()

    pred = np.asarray(model.predict(X)).ravel()
    return np.where(pred == -1, 1, 0).astype(int)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_classifier(
    model: Any,
    kind: str,
    X,
    y_true,
) -> Dict[str, Any]:
    """Compute a full metric suite for one fitted model.

    Parameters
    ----------
    model
        A fitted estimator (classifier or anomaly detector).
    kind
        ``"classifier"`` or ``"anomaly"``.
    X
        Held-out feature matrix (typically ``splits["X_test"]``).
    y_true
        Held-out ground-truth labels ``{0, 1}``.

    Returns
    -------
    Dict with keys: ``accuracy``, ``precision``, ``recall``, ``f1``,
    ``macro_f1``, ``roc_auc``, ``pr_auc``, ``fpr``, ``fnr``,
    ``confusion_matrix``, ``inference_ms``, ``n_test``, ``positive_rate``.
    """
    y_true = np.asarray(y_true).astype(int).ravel()

    t0 = time.perf_counter()
    scores = _predict_scores(model, kind, X)
    y_pred = _predict_labels(model, kind, X)
    infer_ms = (time.perf_counter() - t0) * 1e3

    # --- ranking metrics need both classes present -----------------------
    n_classes = int(np.unique(y_true).size)
    roc = float("nan")
    pr = float("nan")
    if n_classes > 1:
        try:
            roc = float(roc_auc_score(y_true, scores))
        except Exception:
            roc = float("nan")
        try:
            pr = float(average_precision_score(y_true, scores))
        except Exception:
            pr = float("nan")

    # --- confusion matrix + derived rates --------------------------------
    if n_classes > 1:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        cm_list = cm.tolist()
    else:
        tn = fp = fn = tp = 0
        cm_list = [[0, 0], [0, 0]]

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": roc,
        "pr_auc": pr,
        "fpr": fpr,
        "fnr": fnr,
        "confusion_matrix": cm_list,
        "inference_ms": float(infer_ms),
        "n_test": int(y_true.size),
        "positive_rate": float(y_true.mean()) if y_true.size else 0.0,
    }


__all__ = ["evaluate_classifier"]
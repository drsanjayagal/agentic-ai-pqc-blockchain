"""Machine-learning threat detection, preprocessing, evaluation, explainability."""

from agentic_pqc.ml.preprocessing import build_agent_feature_matrix
from agentic_pqc.ml.training import train_models
from agentic_pqc.ml.evaluation import evaluate_classifier
from agentic_pqc.ml.explainability import permutation_importance_table

__all__ = ["build_agent_feature_matrix", "train_models", "evaluate_classifier", "permutation_importance_table"]
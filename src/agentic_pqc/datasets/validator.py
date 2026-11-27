"""DataFrame schema & integrity validation."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd


def validate_dataframe(df: pd.DataFrame, schema: Dict[str, str], name: str = "dataset") -> List[str]:
    """Return a list of human-readable validation issues (empty == valid)."""
    issues: List[str] = []

    # Column presence
    missing = [c for c in schema if c not in df.columns]
    if missing:
        issues.append(f"[{name}] missing columns: {missing}")
    extra = [c for c in df.columns if c not in schema]
    if extra:
        issues.append(f"[{name}] unexpected columns: {extra}")

    # Dtype kind check (lenient)
    for col, tag in schema.items():
        if col not in df.columns:
            continue
        kind = df[col].dtype.kind
        if tag == "int" and kind not in ("i", "u"):
            issues.append(f"[{name}] column '{col}' expected int, got dtype {df[col].dtype}")
        if tag == "float" and kind != "f":
            issues.append(f"[{name}] column '{col}' expected float, got dtype {df[col].dtype}")
        if tag == "str" and kind not in ("O", "U", "S"):
            issues.append(f"[{name}] column '{col}' expected string/object, got dtype {df[col].dtype}")
        if tag == "bool" and kind != "b":
            issues.append(f"[{name}] column '{col}' expected bool, got dtype {df[col].dtype}")

    # Duplicate primary IDs
    #
    # NOTE: ``agent_id`` is NOT a unique ID in event-style datasets — one
    # agent emits many behaviour events. Only check columns whose name
    # guarantees uniqueness by construction.
    unique_id_cols = ["event_id", "tx_id", "attack_id", "block_id", "experiment_run_id"]
    for idc in unique_id_cols:
        if idc in df.columns and df[idc].duplicated().any():
            n_dup = int(df[idc].duplicated().sum())
            issues.append(f"[{name}] {n_dup} duplicate values in '{idc}'")

    # Range checks
    for col in ("trust_score", "reputation_score", "historical_behaviour_score",
                "behavioural_anomaly_score", "decision_confidence", "resource_utilization"):
        if col in df.columns:
            s = df[col]
            if ((s < 0.0) | (s > 1.0)).any():
                issues.append(f"[{name}] {col} outside [0, 1]")

    return issues
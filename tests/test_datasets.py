import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from agentic_pqc.datasets.schemas import DATASET_SCHEMAS
from agentic_pqc.datasets.validator import validate_dataframe


def test_schemas_present():
    assert "agent_profiles" in DATASET_SCHEMAS
    assert "cryptographic_benchmarks" in DATASET_SCHEMAS


def test_validator_catches_missing_columns():
    schema = DATASET_SCHEMAS["agent_trust"]
    df = pd.DataFrame({"agent_id": ["A"]})  # missing others
    issues = validate_dataframe(df, schema, "agent_trust")
    assert any("missing columns" in i for i in issues)


def test_validator_passes_on_small_valid_frame():
    schema = DATASET_SCHEMAS["agent_trust"]
    df = pd.DataFrame([{
        "agent_id": "A", "trust_prior": 0.5, "trust_new": 0.6,
        "reputation_prior": 0.5, "reputation_new": 0.55,
        "interaction_consistency": 0.7, "authentication_status": 1,
    }])
    issues = validate_dataframe(df, schema, "agent_trust")
    assert issues == []
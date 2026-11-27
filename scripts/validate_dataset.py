"""Validate generated datasets against schemas.

Usage:
    python scripts/validate_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_pqc.config import get_path, load_config  # noqa: E402
from agentic_pqc.datasets.schemas import DATASET_SCHEMAS  # noqa: E402
from agentic_pqc.datasets.validator import validate_dataframe  # noqa: E402
from agentic_pqc.utils.io import write_json  # noqa: E402
from agentic_pqc.utils.logging import get_logger  # noqa: E402


def main() -> int:
    cfg = load_config()
    log = get_logger("validate_dataset", get_path(cfg, "results_logs") / "validate_dataset.log")
    raw = get_path(cfg, "data_raw")
    meta = get_path(cfg, "data_metadata")
    report = {"timestamp": pd.Timestamp.now(tz="UTC").isoformat(), "files": {}}
    failed = False
    for name, schema in DATASET_SCHEMAS.items():
        path = raw / f"{name}.csv"
        if not path.exists():
            report["files"][name] = {"exists": False, "issues": ["missing file"]}
            failed = True
            continue
        df = pd.read_csv(path)
        issues = validate_dataframe(df, schema, name)
        report["files"][name] = {"exists": True, "rows": int(len(df)), "issues": issues}
        log.info("%s: rows=%d issues=%d", name, len(df), len(issues))
        if issues:
            for i in issues:
                log.warning(i)
            failed = True
    write_json(meta / "validation_report.json", report)
    if failed:
        print("Validation FAILED. See", meta / "validation_report.json")
        return 1
    print("Validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
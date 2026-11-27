"""Environment recording for reproducible runs."""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


def environment_report() -> Dict[str, Any]:
    try:
        import numpy, pandas, sklearn, scipy, matplotlib  # noqa: F401
        versions = {
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        }
    except Exception:
        versions = {}

    def _opt(modname: str) -> str:
        try:
            mod = __import__(modname)
            return getattr(mod, "__version__", "installed")
        except Exception:
            return "not_installed"

    versions["liboqs-python"] = _opt("oqs")
    versions["cryptography"] = _opt("cryptography")
    versions["shap"] = _opt("shap")
    versions["xgboost"] = _opt("xgboost")
    versions["torch"] = _opt("torch")

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "library_versions": versions,
    }


def write_environment_report(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(environment_report(), indent=2), encoding="utf-8")
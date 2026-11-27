"""Prepare a Zenodo-ready dataset package.

Usage:
    python scripts/prepare_zenodo_release.py
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_pqc.config import get_path, load_config  # noqa: E402
from agentic_pqc.utils.io import sha256_file, write_json  # noqa: E402
from agentic_pqc.utils.logging import get_logger  # noqa: E402


_DATASETS = [
    "agent_behaviour",
    "agent_trust",
    "blockchain_transactions",
    "cryptographic_benchmarks",
    "security_events",
    "network_performance",
    "integrated_experiments",
]


def main() -> int:
    cfg = load_config()
    log = get_logger("zenodo", get_path(cfg, "results_logs") / "zenodo.log")
    raw = get_path(cfg, "data_raw")
    meta = get_path(cfg, "data_metadata")

    stage = ROOT / "zenodo_release"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "dataset").mkdir(parents=True)
    (stage / "metadata").mkdir(parents=True)
    (stage / "documentation").mkdir(parents=True)

    # 1. Copy datasets
    for name in _DATASETS:
        src = raw / f"{name}.csv"
        if not src.exists():
            log.warning("Missing dataset: %s", src)
            continue
        shutil.copy2(src, stage / "dataset" / f"{name}.csv")

    # 2. Copy metadata
    for fname in ("generation_metadata.json", "validation_report.json", "environment.json"):
        src = meta / fname
        if src.exists():
            shutil.copy2(src, stage / "metadata" / fname)

    # 3. Documentation
    for fname in ("methodology.md", "reproducibility.md", "limitations.md"):
        src = ROOT / "docs" / fname
        if src.exists():
            shutil.copy2(src, stage / "documentation" / fname)

    # 4. .zenodo.json
    zenodo_src = ROOT / "zenodo" / ".zenodo.json"
    if zenodo_src.exists():
        shutil.copy2(zenodo_src, stage / ".zenodo.json")

    # 5. Checksums
    checksums = []
    for f in sorted((stage / "dataset").glob("*.csv")):
        checksums.append(f"{sha256_file(f)}  dataset/{f.name}")
    for f in sorted((stage / "metadata").glob("*")):
        if f.is_file():
            checksums.append(f"{sha256_file(f)}  metadata/{f.name}")
    (stage / "metadata" / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")

    # 6. File inventory
    inventory = []
    for f in sorted(stage.rglob("*")):
        if f.is_file():
            inventory.append({"path": str(f.relative_to(stage)), "size_bytes": f.stat().st_size})
    write_json(stage / "metadata" / "file_inventory.json", inventory)

    # 7. ZIP archive
    zip_path = ROOT / "zenodo_release.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(stage))

    # 8. Verification report
    report = {
        "datasets": _DATASETS,
        "n_files": len(inventory),
        "total_bytes": sum(x["size_bytes"] for x in inventory),
        "checksums_count": len(checksums),
        "zip": str(zip_path),
        "status": "ready_for_manual_upload",
        "note": "Zenodo upload NOT performed automatically. Review zenodo_release/ and upload manually.",
    }
    write_json(stage / "metadata" / "release_validation_report.json", report)

    log.info("Release package created at %s", stage)
    print("OK — Zenodo package ready at", stage)
    print("ZIP:", zip_path)
    print("Files:", report["n_files"], "| Total bytes:", report["total_bytes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
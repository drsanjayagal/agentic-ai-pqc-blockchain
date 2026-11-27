# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2025-01-01

### Added
- Initial repository structure with modular `agentic_pqc` package.
- Agentic AI simulation (agent generator, behaviour, trust engine).
- Cryptography module (classical + post-quantum with optional liboqs backend).
- Blockchain simulation (network, transactions, consensus, validation).
- Attack scenario generator (malicious, Byzantine, Sybil-like, replay, etc.).
- Synthetic dataset pipeline with schema validation and CSV/Parquet export.
- ML threat-detection pipeline (RF, DT, LR, SVM, GB, IsolationForest, LOF, OneClassSVM).
- Explainability utilities (permutation importance, optional SHAP).
- Ten experiment scripts (crypto, blockchain, trust, detection, XAI, scalability, resilience, integrated, ablation, robustness).
- Visualization generator (16 required figures, 300 DPI PNG + PDF + SVG).
- Zenodo packaging utility (checksums, inventory, ZIP archive).
- Full documentation set under `docs/` and `zenodo/`.
- Automated tests under `tests/`.
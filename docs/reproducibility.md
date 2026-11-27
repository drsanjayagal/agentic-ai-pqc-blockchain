# Reproducibility

1. Create a virtual environment with Python 3.11+.
2. `pip install -r requirements.txt`
3. `python scripts/generate_dataset.py --mode smoke` (or `--mode full`)
4. `python scripts/validate_dataset.py`
5. `python scripts/run_experiments.py`
6. `python scripts/train_models.py`
7. `python scripts/evaluate_models.py`
8. `python scripts/generate_visualizations.py`
9. `python scripts/prepare_zenodo_release.py`

All runs derive seeds from the master seed in `configs/default.yaml`. The
environment report written to `data/metadata/environment.json` records the
Python version, platform, and installed library versions for each run.
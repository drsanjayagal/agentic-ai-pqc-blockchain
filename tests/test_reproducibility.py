import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_pqc.random_state import make_seed_bundle
from agentic_pqc.utils.reproducibility import environment_report


def test_seed_bundle_deterministic():
    a = make_seed_bundle(42, "x")
    b = make_seed_bundle(42, "x")
    assert a.seed == b.seed
    assert a.numpy_seed == b.numpy_seed


def test_seed_bundle_differs_on_tokens():
    a = make_seed_bundle(42, "x")
    b = make_seed_bundle(42, "y")
    assert a.seed != b.seed


def test_environment_report_structure():
    rep = environment_report()
    assert "python_version" in rep
    assert "library_versions" in rep
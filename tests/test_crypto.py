import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_pqc.config import load_config
from agentic_pqc.cryptography.benchmarks import BenchmarkRunner, simulate_estimate
from agentic_pqc.cryptography.post_quantum import PQBenchmarker


def test_simulated_estimate_is_labelled():
    """A simulated estimate must carry is_simulated=True and echo the note."""
    cfg = load_config(["pqc"])["pqc"]
    note = "Simulated mode: analytical estimate, NOT a measured benchmark."
    rec = simulate_estimate("ML-KEM-768", cfg["simulated_estimates"], note)
    assert rec.is_simulated is True
    assert rec.backend == "simulated"
    assert rec.measurement_note == note


def test_pq_benchmarker_emits_provenance_note():
    """The production caller must attach the provenance disclaimer."""
    cfg = load_config(["pqc"])["pqc"]
    recs = PQBenchmarker(sim_cfg=cfg["simulated_estimates"], mode="simulated").run(
        "ML-DSA-65", n_iterations=1
    )
    assert len(recs) == 1
    assert recs[0].is_simulated is True
    assert "NOT a measured benchmark" in recs[0].measurement_note


def test_pq_benchmarker_simulated_mode():
    cfg = load_config(["pqc"])["pqc"]
    bench = PQBenchmarker(sim_cfg=cfg["simulated_estimates"], mode="simulated")
    recs = bench.run("ML-DSA-65", n_iterations=3)
    assert len(recs) == 3
    assert all(r.is_simulated for r in recs)


def test_benchmark_runner_smoke():
    cfg = load_config(["pqc"])["pqc"]
    runner = BenchmarkRunner(
        pqc_algorithms=["ML-KEM-768"],
        classical_algorithms=["ECDSA-P256"],
        n_iterations=2,
        sim_cfg=cfg["simulated_estimates"],
        mode="simulated",
    )
    out = runner.run_all()
    assert len(out) >= 2
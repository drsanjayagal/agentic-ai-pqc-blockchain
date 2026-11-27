"""Shared benchmark record schema and simulation helper."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Mapping

import numpy as np


@dataclass
class BenchmarkRecord:
    algorithm: str
    operation: str
    keygen_ms: float
    sign_ms: float
    verify_ms: float
    encaps_ms: float
    decaps_ms: float
    public_key_bytes: int
    private_key_bytes: int
    signature_bytes: int
    ciphertext_bytes: int
    is_simulated: bool
    backend: str
    measurement_note: str

    def as_row(self) -> Dict[str, Any]:
        return asdict(self)


def simulate_estimate(
    algorithm: str,
    sim_cfg: Mapping[str, Mapping[str, float]],
    measurement_note: str,
    jitter: float = 0.05,
    rng: np.random.Generator | None = None,
) -> BenchmarkRecord:
    """Generate a *simulated* analytical estimate for an algorithm.

    Values are sampled around the published/analytical central values with a
    small multiplicative jitter. These are not measured benchmarks.
    """
    r = rng if rng is not None else np.random.default_rng(0)
    if algorithm not in sim_cfg:
        raise KeyError(f"No simulated coefficients for algorithm '{algorithm}'.")
    c = sim_cfg[algorithm]

    def jit(v: float) -> float:
        return max(0.0, float(v) * (1.0 + r.normal(0.0, jitter)))

    return BenchmarkRecord(
        algorithm=algorithm,
        operation=c.get("operation", "signature_cycle"),
        keygen_ms=jit(c.get("keygen_ms", 0.0)),
        sign_ms=jit(c.get("sign_ms", float("nan"))) if "sign_ms" in c else float("nan"),
        verify_ms=jit(c.get("verify_ms", float("nan"))) if "verify_ms" in c else float("nan"),
        encaps_ms=jit(c.get("encaps_ms", float("nan"))) if "encaps_ms" in c else float("nan"),
        decaps_ms=jit(c.get("decaps_ms", float("nan"))) if "decaps_ms" in c else float("nan"),
        public_key_bytes=int(c.get("public_key_bytes", 0)),
        private_key_bytes=int(c.get("private_key_bytes", 0)),
        signature_bytes=int(c.get("signature_bytes", 0)),
        ciphertext_bytes=int(c.get("ciphertext_bytes", 0)),
        is_simulated=True,
        backend="simulated",
        measurement_note=measurement_note,
    )


@dataclass
class BenchmarkRunner:
    pqc_algorithms: List[str]
    classical_algorithms: List[str]
    n_iterations: int
    sim_cfg: Dict[str, Dict[str, float]]
    mode: str = "auto"

    def run_all(self) -> List[BenchmarkRecord]:
        from agentic_pqc.cryptography.classical import ClassicalBenchmarker
        from agentic_pqc.cryptography.post_quantum import PQBenchmarker

        cb = ClassicalBenchmarker(sim_cfg=self.sim_cfg, mode=self.mode)
        pb = PQBenchmarker(sim_cfg=self.sim_cfg, mode=self.mode)
        records: List[BenchmarkRecord] = []
        for alg in self.classical_algorithms:
            records.extend(cb.run(alg, self.n_iterations))
        for alg in self.pqc_algorithms:
            records.extend(pb.run(alg, self.n_iterations))
        return records
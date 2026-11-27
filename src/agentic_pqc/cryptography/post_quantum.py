"""Post-quantum benchmarker for ML-KEM (FIPS 203), ML-DSA (FIPS 204), SLH-DSA (FIPS 205).

Real execution is attempted through ``liboqs-python`` when available. When
the backend is not installed, the module returns clearly-labelled *simulated*
analytical estimates — never claiming they are measured benchmarks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from agentic_pqc.cryptography.benchmarks import BenchmarkRecord, simulate_estimate

try:  # optional dependency
    import oqs  # type: ignore
    _HAS_LIBOQS = True
except Exception:  # pragma: no cover
    _HAS_LIBOQS = False


# liboqs naming used below: ML-KEM-768 -> "ML-KEM-768", ML-DSA-65 -> "ML-DSA-65",
# SLH-DSA-SHA2-128s -> "SLH-DSA-SHA2-128s" (requires matching liboqs build).
_LIBOQS_NAME = {
    "ML-KEM-768": "ML-KEM-768",
    "ML-DSA-65": "ML-DSA-65",
    "SLH-DSA-SHA2-128s": "SLH-DSA-SHA2-128s",
}


@dataclass
class PQBenchmarker:
    sim_cfg: Dict[str, Any]
    mode: str = "auto"  # auto | real | simulated

    def _backend_available(self, algo: str) -> bool:
        return self.mode != "simulated" and _HAS_LIBOQS and algo in _LIBOQS_NAME

    def run(self, algorithm: str, n_iterations: int) -> list[BenchmarkRecord]:
        if algorithm not in _LIBOQS_NAME:
            raise ValueError(f"Unsupported PQC algorithm: {algorithm}")
        if self._backend_available(algorithm):
            try:
                return self._bench_real(algorithm, n_iterations)
            except Exception:
                # fall through to simulated estimates on backend failure
                return self._simulate(algorithm, n_iterations, reason="liboqs execution failed")
        return self._simulate(algorithm, n_iterations)

    def _bench_real(self, algo: str, n: int) -> list[BenchmarkRecord]:
        name = _LIBOQS_NAME[algo]
        records = []
        is_kem = "KEM" in algo
        for _ in range(n):
            if is_kem:
                with oqs.KeyEncapsulation(name) as kem:
                    t0 = time.perf_counter()
                    public_key = kem.generate_keypair()
                    t1 = time.perf_counter()
                    ciphertext, shared_secret_enc = kem.encap_secret(public_key)
                    t2 = time.perf_counter()
                    shared_secret_dec = kem.decap_secret(ciphertext)
                    t3 = time.perf_counter()
                    records.append(BenchmarkRecord(
                        algorithm=algo,
                        operation="kem_cycle",
                        keygen_ms=(t1 - t0) * 1e3,
                        sign_ms=float("nan"),
                        verify_ms=float("nan"),
                        encaps_ms=(t2 - t1) * 1e3,
                        decaps_ms=(t3 - t2) * 1e3,
                        public_key_bytes=len(public_key),
                        private_key_bytes=len(kem.export_secret_key()),
                        signature_bytes=0,
                        ciphertext_bytes=len(ciphertext),
                        is_simulated=False,
                        backend="liboqs-python",
                        measurement_note=f"Measured via liboqs-python. Shared secrets match: {shared_secret_enc == shared_secret_dec}",
                    ))
            else:
                with oqs.Signature(name) as sig:
                    t0 = time.perf_counter()
                    public_key = sig.generate_keypair()
                    t1 = time.perf_counter()
                    msg = b"benchmark message for post-quantum signature"
                    signature = sig.sign(msg)
                    t2 = time.perf_counter()
                    ok = sig.verify(msg, signature, public_key)
                    t3 = time.perf_counter()
                    records.append(BenchmarkRecord(
                        algorithm=algo,
                        operation="signature_cycle",
                        keygen_ms=(t1 - t0) * 1e3,
                        sign_ms=(t2 - t1) * 1e3,
                        verify_ms=(t3 - t2) * 1e3,
                        encaps_ms=float("nan"),
                        decaps_ms=float("nan"),
                        public_key_bytes=len(public_key),
                        private_key_bytes=len(sig.export_secret_key()),
                        signature_bytes=len(signature),
                        ciphertext_bytes=0,
                        is_simulated=False,
                        backend="liboqs-python",
                        measurement_note=f"Measured via liboqs-python. Verify: {ok}",
                    ))
        return records

    def _simulate(self, algo: str, n: int, reason: str = "") -> list[BenchmarkRecord]:
        note = "Simulated mode: analytical estimate, NOT a measured benchmark."
        if reason:
            note = f"{note} Reason: {reason}."
        return [simulate_estimate(algo, self.sim_cfg, measurement_note=note) for _ in range(n)]
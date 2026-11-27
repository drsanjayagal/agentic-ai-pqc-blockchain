"""Conventional cryptographic benchmarks (RSA / ECDSA) using the standard library.

These measurements use ``cryptography`` (PyCA) if available, otherwise they
fall back to a clearly-labelled *simulated* mode with analytical estimates.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from agentic_pqc.cryptography.benchmarks import BenchmarkRecord, simulate_estimate

try:  # optional dependency
    from cryptography.hazmat.primitives.asymmetric import rsa, ec, padding
    from cryptography.hazmat.primitives import hashes, serialization
    _HAS_CRYPTOGRAPHY = True
except Exception:  # pragma: no cover
    _HAS_CRYPTOGRAPHY = False


@dataclass
class ClassicalBenchmarker:
    """Benchmark RSA-2048 and ECDSA-P256 signature operations."""

    sim_cfg: Dict[str, Any]
    mode: str = "auto"  # auto | real | simulated

    def _backend_available(self) -> bool:
        return self.mode != "simulated" and _HAS_CRYPTOGRAPHY

    def run(self, algorithm: str, n_iterations: int) -> list[BenchmarkRecord]:
        if algorithm == "RSA-2048":
            return self._bench_rsa(n_iterations)
        if algorithm == "ECDSA-P256":
            return self._bench_ecdsa(n_iterations)
        raise ValueError(f"Unsupported classical algorithm: {algorithm}")

    # -- Real backends --------------------------------------------------
    def _bench_rsa(self, n: int) -> list[BenchmarkRecord]:
        if not self._backend_available():
            return self._simulate("RSA-2048", n)
        records = []
        for _ in range(n):
            t0 = time.perf_counter()
            key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            t1 = time.perf_counter()
            msg = b"benchmark message for RSA-2048"
            t2 = time.perf_counter()
            sig = key.sign(msg, padding.PKCS1v15(), hashes.SHA256())
            t3 = time.perf_counter()
            pub = key.public_key()
            pub.verify(sig, msg, padding.PKCS1v15(), hashes.SHA256())
            t4 = time.perf_counter()
            records.append(BenchmarkRecord(
                algorithm="RSA-2048",
                operation="signature_cycle",
                keygen_ms=(t1 - t0) * 1e3,
                sign_ms=(t3 - t2) * 1e3,
                verify_ms=(t4 - t3) * 1e3,
                encaps_ms=float("nan"),
                decaps_ms=float("nan"),
                public_key_bytes=len(pub.public_bytes(
                    serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)),
                private_key_bytes=len(key.private_bytes(
                    serialization.Encoding.DER, serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption())),
                signature_bytes=len(sig),
                ciphertext_bytes=0,
                is_simulated=False,
                backend="cryptography",
                measurement_note="Measured with PyCA cryptography.",
            ))
        return records

    def _bench_ecdsa(self, n: int) -> list[BenchmarkRecord]:
        if not self._backend_available():
            return self._simulate("ECDSA-P256", n)
        records = []
        for _ in range(n):
            t0 = time.perf_counter()
            key = ec.generate_private_key(ec.SECP256R1())
            t1 = time.perf_counter()
            msg = b"benchmark message for ECDSA-P256"
            t2 = time.perf_counter()
            sig = key.sign(msg, ec.ECDSA(hashes.SHA256()))
            t3 = time.perf_counter()
            pub = key.public_key()
            pub.verify(sig, msg, ec.ECDSA(hashes.SHA256()))
            t4 = time.perf_counter()
            records.append(BenchmarkRecord(
                algorithm="ECDSA-P256",
                operation="signature_cycle",
                keygen_ms=(t1 - t0) * 1e3,
                sign_ms=(t3 - t2) * 1e3,
                verify_ms=(t4 - t3) * 1e3,
                encaps_ms=float("nan"),
                decaps_ms=float("nan"),
                public_key_bytes=len(pub.public_bytes(
                    serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)),
                private_key_bytes=len(key.private_bytes(
                    serialization.Encoding.DER, serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption())),
                signature_bytes=len(sig),
                ciphertext_bytes=0,
                is_simulated=False,
                backend="cryptography",
                measurement_note="Measured with PyCA cryptography.",
            ))
        return records

    def _simulate(self, algo: str, n: int) -> list[BenchmarkRecord]:
        return [
            simulate_estimate(algo, self.sim_cfg, measurement_note="Simulated mode: analytical estimate, NOT a measured benchmark.")
            for _ in range(n)
        ]
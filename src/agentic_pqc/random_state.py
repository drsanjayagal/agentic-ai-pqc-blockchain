"""Deterministic random-number handling and reproducibility helpers."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class SeedBundle:
    master_seed: int
    seed: int
    numpy_seed: int
    random_seed: int

    def numpy_rng(self) -> np.random.Generator:
        return np.random.default_rng(self.numpy_seed)

    def python_rng(self) -> random.Random:
        return random.Random(self.random_seed)


def derive_seed(master_seed: int, *tokens: object) -> int:
    """Derive a deterministic 64-bit seed from a master seed and tokens."""
    h = hashlib.sha256()
    h.update(str(master_seed).encode("utf-8"))
    for token in tokens:
        h.update(b"|")
        h.update(str(token).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "big")


def make_seed_bundle(master_seed: int, *tokens: object) -> SeedBundle:
    seed = derive_seed(master_seed, *tokens)
    return SeedBundle(
        master_seed=master_seed,
        seed=seed,
        numpy_seed=seed % (2**32 - 1),
        random_seed=seed % (2**32 - 1),
    )


def seed_everything(seed: Optional[int] = None) -> SeedBundle:
    """Seed Python, NumPy for a given master seed (best-effort global seeding)."""
    if seed is None:
        seed = 20250101
    bundle = make_seed_bundle(seed, "global")
    random.seed(bundle.random_seed)
    np.random.seed(bundle.numpy_seed)
    return bundle
"""Configurable trust and reputation engine with documented formulations.

Trust formulation
-----------------
For an agent with prior trust ``t``, reputation ``r``, historical behaviour
score ``h``, authentication status ``a`` (0/1), and interaction consistency
``c`` (derived from the fraction of successful recent interactions), the
updated trust is:

    T_new = w_b * t + w_h * h + w_r * r + w_a * a + w_c * c

with weights summing to 1. Reputation is an exponentially-weighted moving
average over a sliding window of interaction outcomes:

    R_new = (1 - alpha) * R_old + alpha * outcome

These are *documented rule-based formulations*, not learned parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

WEIGHTS = {
    "prior_trust": 0.35,
    "historical_behaviour": 0.20,
    "reputation": 0.20,
    "authentication": 0.10,
    "interaction_consistency": 0.15,
}
ALPHA_REPUTATION = 0.2


@dataclass
class TrustUpdate:
    agent_id: str
    trust_prior: float
    trust_new: float
    reputation_prior: float
    reputation_new: float
    interaction_consistency: float
    authentication_status: int


class TrustEngine:
    """Compute trust/reputation updates from a sequence of interaction outcomes."""

    def __init__(self, weights: dict | None = None, alpha: float = ALPHA_REPUTATION):
        self.weights = dict(weights or WEIGHTS)
        assert abs(sum(self.weights.values()) - 1.0) < 1e-6, "Trust weights must sum to 1."
        self.alpha = alpha

    @staticmethod
    def interaction_consistency(outcomes: Sequence[int]) -> float:
        if len(outcomes) == 0:
            return 0.5
        arr = np.asarray(outcomes, dtype=float)
        return float(np.clip(arr.mean(), 0.0, 1.0))

    def update(
        self,
        agent_id: str,
        trust_prior: float,
        reputation_prior: float,
        historical_behaviour: float,
        authentication_status: int,
        outcomes: Sequence[int],
    ) -> TrustUpdate:
        c = self.interaction_consistency(outcomes)
        new_trust = (
            self.weights["prior_trust"] * trust_prior
            + self.weights["historical_behaviour"] * historical_behaviour
            + self.weights["reputation"] * reputation_prior
            + self.weights["authentication"] * float(authentication_status)
            + self.weights["interaction_consistency"] * c
        )
        new_trust = float(np.clip(new_trust, 0.0, 1.0))
        if outcomes:
            last = float(outcomes[-1])
            new_rep = (1 - self.alpha) * reputation_prior + self.alpha * last
        else:
            new_rep = reputation_prior
        new_rep = float(np.clip(new_rep, 0.0, 1.0))
        return TrustUpdate(
            agent_id=agent_id,
            trust_prior=round(trust_prior, 6),
            trust_new=round(new_trust, 6),
            reputation_prior=round(reputation_prior, 6),
            reputation_new=round(new_rep, 6),
            interaction_consistency=round(c, 6),
            authentication_status=int(authentication_status),
        )

    def batch_update(self, records: List[TrustUpdate]) -> np.ndarray:
        return np.array([r.trust_new for r in records], dtype=float)
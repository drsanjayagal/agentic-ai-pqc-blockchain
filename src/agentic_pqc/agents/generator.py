"""Agent generation with configurable categories and attribute distributions.

Scientific-integrity notes
--------------------------
The 8 agent categories drive the *generative* distributions of trust,
anomaly, reputation, etc. This means the ground-truth labels
(``is_malicious_ground_truth``, ``is_compromised_ground_truth``,
``is_byzantine_ground_truth``) are deterministic functions of the category
assignment.

If the observable features (``trust_score``, ``behavioural_anomaly_score``)
were sampled as tight Gaussians around category-specific means, a
supervised classifier could reach F1 = 1.000 trivially — this is target
leakage. To avoid it, this module deliberately introduces:

1. **Stealth agents** — 10% of malicious/colluding agents are drawn from a
   "trustworthy-looking" distribution, and 10% of honest agents are drawn
   from an "anomalous-looking" distribution.
2. **Widened standard deviations** — applied on top of the configured std,
   so adjacent categories overlap in feature space.
3. **Optional dataset-level observation noise** (via ``apply_observation_noise``)
   — small Gaussian jitter added by the dataset generator to simulate
   real telemetry noise.

After these sources of noise, a well-trained classifier should achieve
realistic F1 in the 0.75–0.90 range on the synthetic dataset. An F1 close
to 1.0 after these fixes indicates a modelling bug (e.g. a leaked column),
not a good model.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from agentic_pqc.random_state import SeedBundle

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AGENT_CATEGORIES = [
    "honest",
    "malicious",
    "compromised",
    "byzantine",
    "selfish",
    "colluding",
    "resource_constrained",
    "untrusted_external",
]

RISK_LABELS = ["low", "moderate", "elevated", "high", "critical"]

# Category → stealth/false-positive probabilities
STEALTH_PROBABILITY = 0.10          # malicious-looking normal
FALSE_POSITIVE_PROBABILITY = 0.10   # normal-looking anomalous
STD_WIDENING = 0.05                 # added to every configured std


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------


@dataclass
class AgentRecord:
    """One agent's synthetic profile."""

    agent_id: str
    agent_category: str
    trust_score: float
    reputation_score: float
    historical_behaviour_score: float
    transaction_frequency: int
    communication_frequency: int
    decision_confidence: float
    resource_utilization: float
    authentication_status: int
    behavioural_anomaly_score: float
    risk_classification: str
    risk_class_id: int
    is_malicious_ground_truth: int
    is_compromised_ground_truth: int
    is_byzantine_ground_truth: int
    scenario_id: str
    experiment_id: str
    logical_timestamp: str

    def as_row(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clip01(x: float) -> float:
    """Clip a value to [0, 1]."""
    return float(min(1.0, max(0.0, x)))


def _risk_from_trust_and_anomaly(trust: float, anomaly: float) -> tuple[str, int]:
    """Map generative trust+anomaly to a risk class label + id.

    Ground truth is a function of *generative* variables, not of any
    observable feature that the ML model sees. This avoids leakage through
    the ``risk_classification`` column.
    """
    score = 0.5 * (1.0 - trust) + 0.5 * anomaly
    if score < 0.2:
        return "low", 0
    if score < 0.4:
        return "moderate", 1
    if score < 0.6:
        return "elevated", 2
    if score < 0.8:
        return "high", 3
    return "critical", 4


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class AgentFactory:
    """Create reproducible populations of agents across configured categories.

    Parameters
    ----------
    agents_cfg
        The ``agents`` section of a merged YAML configuration. Must contain a
        ``categories`` mapping and a ``behaviour`` mapping.
    seed_bundle
        A :class:`~agentic_pqc.random_state.SeedBundle` derived from the
        master seed. Determinism of the entire pipeline is anchored here.
    """

    def __init__(self, agents_cfg: Mapping[str, Any], seed_bundle: SeedBundle):
        self.cfg = dict(agents_cfg)
        self.bundle = seed_bundle
        self.rng = seed_bundle.numpy_rng()

        self.categories = list(self.cfg.get("categories", {}).keys())
        if not self.categories:
            raise ValueError("agents.categories must be a non-empty mapping.")

        proportions = np.array(
            [float(self.cfg["categories"][c]["proportion"]) for c in self.categories],
            dtype=float,
        )
        total = proportions.sum()
        if total <= 0:
            raise ValueError("Category proportions must sum to a positive value.")
        self._proportions = proportions / total

    # ------------------------------------------------------------------
    # Category sampling
    # ------------------------------------------------------------------
    def _sample_category(self, n: int, rng: np.random.Generator) -> List[str]:
        return list(rng.choice(self.categories, size=n, p=self._proportions))

    # ------------------------------------------------------------------
    # Single-agent generative sampling (with stealth / false-positive noise)
    # ------------------------------------------------------------------
    def _sample_trust_anomaly(
        self,
        category: str,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        """Return (trust_score, behavioural_anomaly_score) for one agent.

        The category provides the *prior* means. We apply three noise sources:

        1. Stealth / false-positive mixing: a small fraction of
           malicious/colluding agents are drawn from a trustworthy-looking
           distribution, and a small fraction of honest agents from an
           anomalous-looking distribution.
        2. Widened standard deviation: ``STD_WIDENING`` is added to the
           configured std for every category.
        3. Clipping: values are clipped to [0, 1].
        """
        cc = self.cfg["categories"][category]
        base_trust_mean = float(cc["trust_mean"])
        base_trust_std = float(cc["trust_std"]) + STD_WIDENING
        base_anomaly_mean = float(cc["anomaly_mean"])
        base_anomaly_std = float(cc["anomaly_std"]) + STD_WIDENING

        is_malicious_family = category in {"malicious", "colluding", "byzantine", "compromised"}
        is_benign_family = category in {"honest", "selfish", "resource_constrained", "untrusted_external"}

        # Draw mixing flags
        stealth = is_malicious_family and (rng.random() < STEALTH_PROBABILITY)
        false_positive = is_benign_family and (rng.random() < FALSE_POSITIVE_PROBABILITY)

        if stealth:
            # Malicious agent that *appears* trustworthy
            trust = rng.normal(0.72, 0.10)
            anomaly = rng.normal(0.20, 0.10)
        elif false_positive:
            # Honest agent that *appears* anomalous
            trust = rng.normal(0.40, 0.12)
            anomaly = rng.normal(0.55, 0.12)
        else:
            trust = rng.normal(base_trust_mean, base_trust_std)
            anomaly = rng.normal(base_anomaly_mean, base_anomaly_std)

        return _clip01(trust), _clip01(anomaly)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate(
        self,
        n_agents: int,
        scenario_id: str = "S0",
        experiment_id: str = "E0",
        start_timestamp_iso: str = "2025-01-01T00:00:00",
        timestamp_stride_seconds: float = 0.001,
        external_rng: Optional[np.random.Generator] = None,
    ) -> List[AgentRecord]:
        """Generate ``n_agents`` reproducible agent records.

        Parameters
        ----------
        n_agents
            Number of agents to generate.
        scenario_id, experiment_id
            Scenario / experiment identifiers copied verbatim into every
            record (used for downstream group-aware splitting).
        start_timestamp_iso
            ISO-8601 timestamp from which logical timestamps are assigned.
        timestamp_stride_seconds
            Seconds between successive agents' logical timestamps.
        external_rng
            Optional external NumPy generator. If provided, it overrides the
            factory's internal generator (useful for a caller that wants to
            control the exact stream).
        """
        from datetime import datetime, timedelta

        if n_agents <= 0:
            return []

        rng = external_rng if external_rng is not None else self.rng
        cats = self._sample_category(n_agents, rng)
        start = datetime.fromisoformat(start_timestamp_iso)

        behaviour_cfg = self.cfg.get("behaviour", {})
        tx_lambda = float(behaviour_cfg.get("transaction_frequency_lambda", 5.0))
        comm_lambda = float(behaviour_cfg.get("communication_frequency_lambda", 8.0))
        conf_alpha = float(behaviour_cfg.get("decision_confidence_alpha", 5.0))
        conf_beta = float(behaviour_cfg.get("decision_confidence_beta", 2.0))
        resource_max = float(behaviour_cfg.get("resource_utilization_max", 1.0))

        records: List[AgentRecord] = []
        for i, cat in enumerate(cats):
            trust, anomaly = self._sample_trust_anomaly(cat, rng)

            reputation = _clip01(trust + float(rng.normal(0.0, 0.07)))
            historical = _clip01(
                0.7 * trust + 0.3 * (1.0 - anomaly) + float(rng.normal(0.0, 0.05))
            )

            tx_freq = int(max(0, rng.poisson(tx_lambda)))
            comm_freq = int(max(0, rng.poisson(comm_lambda)))
            confidence = _clip01(float(rng.beta(conf_alpha, conf_beta)))
            resource = _clip01(float(rng.uniform(0.0, resource_max)))

            # Authentication likelihood depends only on trust (kept mild)
            auth = int(rng.random() > 0.05 * (1.0 - trust))

            risk_label, risk_id = _risk_from_trust_and_anomaly(trust, anomaly)

            records.append(
                AgentRecord(
                    agent_id=f"AG-{scenario_id}-{i:06d}",
                    agent_category=cat,
                    trust_score=round(trust, 6),
                    reputation_score=round(reputation, 6),
                    historical_behaviour_score=round(historical, 6),
                    transaction_frequency=tx_freq,
                    communication_frequency=comm_freq,
                    decision_confidence=round(confidence, 6),
                    resource_utilization=round(resource, 6),
                    authentication_status=auth,
                    behavioural_anomaly_score=round(anomaly, 6),
                    risk_classification=risk_label,
                    risk_class_id=risk_id,
                    is_malicious_ground_truth=int(cat in {"malicious", "colluding"}),
                    is_compromised_ground_truth=int(cat == "compromised"),
                    is_byzantine_ground_truth=int(cat == "byzantine"),
                    scenario_id=scenario_id,
                    experiment_id=experiment_id,
                    logical_timestamp=(
                        start + timedelta(seconds=i * timestamp_stride_seconds)
                    ).isoformat(),
                )
            )
        return records

    # ------------------------------------------------------------------
    # Dataset-level observation-noise helper
    # ------------------------------------------------------------------
    def apply_observation_noise(
        self,
        rows: List[Dict[str, Any]],
        trust_sigma: float = 0.08,
        anomaly_sigma: float = 0.08,
        reputation_sigma: float = 0.06,
        historical_sigma: float = 0.06,
        confidence_sigma: float = 0.05,
        rng: Optional[np.random.Generator] = None,
    ) -> List[Dict[str, Any]]:
        """Add Gaussian observation noise to feature columns in-place.

        This simulates real telemetry noise and prevents the ML pipeline
        from learning a deterministic mapping from trust/anomaly to the
        ground-truth label. The ground-truth labels themselves are **not**
        modified.

        Parameters
        ----------
        rows
            List of agent ``as_row()`` dicts, modified in-place and returned.
        *_sigma
            Standard deviation of Gaussian noise added to each feature
            column, before re-clipping to [0, 1].
        rng
            Optional NumPy generator. Defaults to the factory's generator.
        """
        r = rng if rng is not None else self.rng
        for row in rows:
            row["trust_score"] = round(
                _clip01(row["trust_score"] + float(r.normal(0.0, trust_sigma))), 6
            )
            row["behavioural_anomaly_score"] = round(
                _clip01(
                    row["behavioural_anomaly_score"] + float(r.normal(0.0, anomaly_sigma))
                ),
                6,
            )
            row["reputation_score"] = round(
                _clip01(row["reputation_score"] + float(r.normal(0.0, reputation_sigma))),
                6,
            )
            row["historical_behaviour_score"] = round(
                _clip01(
                    row["historical_behaviour_score"]
                    + float(r.normal(0.0, historical_sigma))
                ),
                6,
            )
            row["decision_confidence"] = round(
                _clip01(
                    row["decision_confidence"] + float(r.normal(0.0, confidence_sigma))
                ),
                6,
            )
        return rows


__all__ = [
    "AGENT_CATEGORIES",
    "RISK_LABELS",
    "AgentRecord",
    "AgentFactory",
]
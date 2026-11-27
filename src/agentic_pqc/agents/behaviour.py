"""Agent behaviour simulation: transactions, communications, authentication."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from agentic_pqc.agents.generator import AgentRecord
from agentic_pqc.random_state import SeedBundle


BEHAVIOUR_EVENT_TYPES = [
    "transaction_initiated",
    "communication_sent",
    "authentication_request",
    "consensus_participation",
    "data_exchange",
    "suspicious_interaction",
    "malicious_action",
]


@dataclass
class BehaviourEvent:
    event_id: str
    agent_id: str
    agent_category: str
    event_type: str
    event_severity: float
    is_suspicious_ground_truth: int
    scenario_id: str
    experiment_id: str
    logical_timestamp: str

    def as_row(self) -> Dict[str, Any]:
        return asdict(self)


class BehaviourSimulator:
    """Generate behavioural events for each agent over a simulated horizon."""

    def __init__(self, seed_bundle: SeedBundle):
        self.bundle = seed_bundle
        self.rng = seed_bundle.numpy_rng()

    def _event_probabilities(self, agent: AgentRecord) -> Dict[str, float]:
        base = {
            "transaction_initiated": 0.30,
            "communication_sent": 0.35,
            "authentication_request": 0.15,
            "consensus_participation": 0.10,
            "data_exchange": 0.08,
            "suspicious_interaction": 0.015,
            "malicious_action": 0.005,
        }
        # Malicious / compromised agents shift probability mass toward malicious events.
        boost = {
            "malicious": {"suspicious_interaction": 6.0, "malicious_action": 8.0},
            "colluding": {"suspicious_interaction": 5.0, "malicious_action": 6.0},
            "compromised": {"suspicious_interaction": 3.0, "malicious_action": 2.0},
            "byzantine": {"suspicious_interaction": 4.0, "malicious_action": 3.0},
            "untrusted_external": {"suspicious_interaction": 2.0, "malicious_action": 1.5},
        }
        for key, factor in boost.get(agent.agent_category, {}).items():
            base[key] *= factor
        total = sum(base.values())
        return {k: v / total for k, v in base.items()}

    def generate_for_agent(
        self,
        agent: AgentRecord,
        n_events: int,
        start_timestamp_iso: str = "2025-01-01T00:00:00",
        timestamp_stride_seconds: float = 0.1,
        rng: Optional[np.random.Generator] = None,
    ) -> List[BehaviourEvent]:
        from datetime import datetime, timedelta

        r = rng if rng is not None else self.rng
        probs = self._event_probabilities(agent)
        types = list(probs.keys())
        p = np.array([probs[t] for t in types])
        start = datetime.fromisoformat(start_timestamp_iso)
        events: List[BehaviourEvent] = []
        for j in range(n_events):
            et = str(r.choice(types, p=p))
            is_suspicious = int(et in {"suspicious_interaction", "malicious_action"})
            severity = float(np.clip(r.normal(0.6 if is_suspicious else 0.15, 0.1), 0.0, 1.0))
            events.append(
                BehaviourEvent(
                    event_id=f"EV-{agent.agent_id}-{j:05d}",
                    agent_id=agent.agent_id,
                    agent_category=agent.agent_category,
                    event_type=et,
                    event_severity=round(severity, 6),
                    is_suspicious_ground_truth=is_suspicious,
                    scenario_id=agent.scenario_id,
                    experiment_id=agent.experiment_id,
                    logical_timestamp=(start + timedelta(seconds=j * timestamp_stride_seconds)).isoformat(),
                )
            )
        return events
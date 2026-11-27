"""Synthetic attack-event generation and application to transactions."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

import numpy as np

from agentic_pqc.attacks.scenarios import ATTACK_SCENARIOS
from agentic_pqc.blockchain.transactions import Transaction
from agentic_pqc.random_state import SeedBundle


@dataclass
class AttackRecord:
    attack_id: str
    attack_type: str
    severity: str
    intensity: float
    target: str
    affected_agent_id: str
    affected_tx_id: str
    outcome: str
    scenario_id: str
    experiment_id: str
    logical_timestamp: str

    def as_row(self) -> Dict[str, Any]:
        return asdict(self)


class AttackGenerator:
    """Generate synthetic attack events with guaranteed-unique IDs."""

    def __init__(self, attacks_cfg: Dict[str, Any], seed_bundle: SeedBundle):
        self.cfg = attacks_cfg
        self.rng = seed_bundle.numpy_rng()
        self._counter = 0  # monotonic counter for unique attack_id

        self._scenarios = attacks_cfg.get("scenarios", [])
        if not self._scenarios:
            self._scenarios = [
                {"name": k, "intensity_levels": [0.1, 0.5], "targets": v["targets"],
                 "severity": v["severity"]}
                for k, v in ATTACK_SCENARIOS.items()
            ]

    def sample_attack(
        self,
        scenario_id: str = "S0",
        experiment_id: str = "E0",
        timestamp_iso: str = "2025-01-01T00:00:00",
    ) -> AttackRecord:
        sc = self._scenarios[int(self.rng.integers(0, len(self._scenarios)))]
        intensity = float(self.rng.choice(sc["intensity_levels"]))
        target = str(self.rng.choice(sc["targets"]))
        outcome = str(self.rng.choice(["blocked", "detected", "succeeded", "partial"]))

        self._counter += 1
        attack_id = f"ATK-{scenario_id}-{self._counter:09d}"

        return AttackRecord(
            attack_id=attack_id,
            attack_type=sc["name"],
            severity=sc["severity"],
            intensity=round(intensity, 6),
            target=target,
            affected_agent_id=f"AG-{scenario_id}-{int(self.rng.integers(0, 10**6)):06d}",
            affected_tx_id=f"TX-{scenario_id}-{self._counter:09d}",
            outcome=outcome,
            scenario_id=scenario_id,
            experiment_id=experiment_id,
            logical_timestamp=timestamp_iso,
        )

    def apply_to_transaction(self, tx: Transaction, attack: AttackRecord) -> Transaction:
        if attack.attack_type in {"transaction_manipulation", "unauthorized_transaction"}:
            tx.signature_valid = 0
            tx.is_manipulated_ground_truth = 1
        elif attack.attack_type == "replay_attack":
            tx.is_replay_ground_truth = 1
        elif attack.attack_type in {"malicious_agent", "collusion", "compromised_identity"}:
            tx.is_malicious_ground_truth = 1
        return tx
"""Simulation environment: wire agents, blockchain, attacks, crypto together."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from agentic_pqc.agents.generator import AgentFactory, AgentRecord
from agentic_pqc.agents.behaviour import BehaviourSimulator, BehaviourEvent
from agentic_pqc.attacks.generator import AttackGenerator, AttackRecord
from agentic_pqc.blockchain.network import BlockchainNetwork
from agentic_pqc.blockchain.transactions import Transaction, TransactionPool
from agentic_pqc.random_state import SeedBundle


@dataclass
class EnvironmentOutputs:
    agents: List[AgentRecord]
    behaviour_events: List[BehaviourEvent]
    transactions: List[Transaction]
    attacks: List[AttackRecord]


class SimulationEnvironment:
    def __init__(
        self,
        config: Dict[str, Any],
        seed_bundle: SeedBundle,
        crypto_latency_ms: Dict[str, float],
        crypto_scheme: str = "ML-DSA-65",
    ):
        self.cfg = config
        self.bundle = seed_bundle
        self.rng = seed_bundle.numpy_rng()
        self.crypto_scheme = crypto_scheme
        self.crypto_latency_ms = crypto_latency_ms

        self.agent_factory = AgentFactory(config["agents"], seed_bundle)
        self.behaviour = BehaviourSimulator(seed_bundle)
        self.attack_gen = AttackGenerator(config["attacks"], seed_bundle)
        self.blockchain = BlockchainNetwork(
            config["blockchain"], crypto_latency_ms, crypto_scheme, seed_bundle
        )

    def _generate_transactions(self, agents: List[AgentRecord], n_tx: int, scenario_id: str, experiment_id: str) -> List[Transaction]:
        from datetime import datetime, timedelta

        start = datetime.fromisoformat(self.cfg["dataset"]["timestamps"]["start"])
        tx_rng = self.rng
        txs: List[Transaction] = []
        agent_ids = [a.agent_id for a in agents]
        if not agent_ids:
            return txs
        for i in range(n_tx):
            sender = agents[int(tx_rng.integers(0, len(agents)))]
            # Prefer another agent as receiver
            receiver_id = agent_ids[int(tx_rng.integers(0, len(agent_ids)))]
            if receiver_id == sender.agent_id and len(agent_ids) > 1:
                receiver_id = agent_ids[(agent_ids.index(receiver_id) + 1) % len(agent_ids)]

            malicious = int(sender.is_malicious_ground_truth or sender.is_compromised_ground_truth)
            sig_valid = int(tx_rng.random() > (0.03 * (1.0 + malicious)))
            manipulated = int(tx_rng.random() < 0.02)
            replay = int(tx_rng.random() < 0.01)
            tx = Transaction(
                tx_id=f"TX-{scenario_id}-{i:07d}",
                sender_agent_id=sender.agent_id,
                receiver_agent_id=receiver_id,
                amount=round(float(tx_rng.lognormal(mean=1.5, sigma=0.8)), 6),
                timestamp_iso=(start + timedelta(seconds=i * 0.05)).isoformat(),
                nonce=int(tx_rng.integers(0, 10**9)),
                signature_valid=sig_valid,
                is_malicious_ground_truth=malicious,
                is_replay_ground_truth=replay,
                is_manipulated_ground_truth=manipulated,
                crypto_scheme=self.crypto_scheme,
                verification_latency_ms=float(self.crypto_latency_ms.get(self.crypto_scheme, 1.0)),
                scenario_id=scenario_id,
                experiment_id=experiment_id,
            )
            txs.append(tx)
        return txs

    def run(
        self,
        n_agents: int,
        n_tx: int,
        events_per_agent: int = 5,
        n_attacks: int = 0,
        scenario_id: str = "S0",
        experiment_id: str = "E0",
    ) -> EnvironmentOutputs:
        agents = self.agent_factory.generate(
            n_agents,
            scenario_id=scenario_id,
            experiment_id=experiment_id,
            start_timestamp_iso=self.cfg["dataset"]["timestamps"]["start"],
        )
        events: List[BehaviourEvent] = []
        for a in agents:
            events.extend(self.behaviour.generate_for_agent(
                a, n_events=events_per_agent,
                start_timestamp_iso=self.cfg["dataset"]["timestamps"]["start"],
            ))
        txs = self._generate_transactions(agents, n_tx, scenario_id, experiment_id)
        attacks: List[AttackRecord] = []
        for _ in range(n_attacks):
            atk = self.attack_gen.sample_attack(scenario_id=scenario_id, experiment_id=experiment_id)
            attacks.append(atk)
            if txs:
                idx = int(self.rng.integers(0, len(txs)))
                txs[idx] = self.attack_gen.apply_to_transaction(txs[idx], atk)
        return EnvironmentOutputs(agents=agents, behaviour_events=events, transactions=txs, attacks=attacks)

    def run_blockchain(self, txs: List[Transaction], n_blocks: int) -> List[Any]:
        pool = TransactionPool(self.bundle)
        for tx in txs:
            pool.add(tx)
        results = []
        for b in range(n_blocks):
            if not pool.txs:
                break
            results.append(self.blockchain.process_block(b, pool))
        return results
"""End-to-end synthetic dataset generation."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from agentic_pqc.agents.generator import AgentFactory
from agentic_pqc.agents.behaviour import BehaviourSimulator
from agentic_pqc.agents.trust import TrustEngine
from agentic_pqc.attacks.generator import AttackGenerator
from agentic_pqc.blockchain.network import BlockchainNetwork
from agentic_pqc.blockchain.transactions import Transaction, TransactionPool
from agentic_pqc.config import get_path, load_config
from agentic_pqc.cryptography.benchmarks import BenchmarkRunner
from agentic_pqc.datasets.schemas import DATASET_SCHEMAS
from agentic_pqc.random_state import make_seed_bundle, SeedBundle


class DatasetGenerator:
    def __init__(self, config: Dict[str, Any] | None = None, mode: str | None = None):
        self.cfg = config or load_config([
            "default", "dataset", "agents", "blockchain", "pqc", "attacks", "machine_learning"
        ])
        self.mode = mode or self.cfg["run"]["mode"]
        self.sizes = self.cfg["dataset"]["sizes"][self.mode]
        self.master_seed = int(self.cfg["random"]["master_seed"])
        self.bundle = make_seed_bundle(self.master_seed, "dataset_generation")

    # -------- individual dataset builders --------
    def build_agent_profiles(self, n_agents: int) -> List[Dict[str, Any]]:
        factory = AgentFactory(self.cfg["agents"], self.bundle)
        agents = factory.generate(n_agents, scenario_id="S0", experiment_id="E0")
        rows = [a.as_row() for a in agents]
        # Apply telemetry-style observation noise so the ML pipeline cannot
        # learn a deterministic category → label mapping (see agents/generator.py).
        rows = factory.apply_observation_noise(rows)
        return rows

    def build_agent_behaviour(self, agent_rows: List[Dict[str, Any]], n_events_target: int) -> List[Dict[str, Any]]:
        sim = BehaviourSimulator(self.bundle)
        # Re-hydrate AgentRecord objects from dicts
        from agentic_pqc.agents.generator import AgentRecord
        records = [AgentRecord(**row) for row in agent_rows]
        if not records:
            return []
        per_agent = max(1, n_events_target // len(records))
        rows: List[Dict[str, Any]] = []
        for a in records:
            for e in sim.generate_for_agent(a, n_events=per_agent):
                rows.append(e.as_row())
        return rows

    def build_agent_trust(self, agent_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        engine = TrustEngine()
        rng = self.bundle.numpy_rng()
        out = []
        for row in agent_rows:
            n_outcomes = int(rng.integers(3, 12))
            outcomes = [int(rng.random() > (1.0 - row["trust_score"])) for _ in range(n_outcomes)]
            upd = engine.update(
                agent_id=row["agent_id"],
                trust_prior=row["trust_score"],
                reputation_prior=row["reputation_score"],
                historical_behaviour=row["historical_behaviour_score"],
                authentication_status=row["authentication_status"],
                outcomes=outcomes,
            )
            out.append(asdict(upd))
        return out

    def build_transactions(self, agent_rows: List[Dict[str, Any]], n_tx: int) -> List[Dict[str, Any]]:
        from datetime import timedelta
        from agentic_pqc.agents.generator import AgentRecord
        agents = [AgentRecord(**r) for r in agent_rows]
        rng = self.bundle.numpy_rng()
        start = datetime.fromisoformat(self.cfg["dataset"]["timestamps"]["start"])
        scheme = "ML-DSA-65"
        rows = []
        ids = [a.agent_id for a in agents]
        for i in range(n_tx):
            s = agents[int(rng.integers(0, len(agents)))]
            r = ids[int(rng.integers(0, len(ids)))]
            malicious = int(s.is_malicious_ground_truth or s.is_compromised_ground_truth)
            rows.append(Transaction(
                tx_id=f"TX-S0-{i:07d}",
                sender_agent_id=s.agent_id,
                receiver_agent_id=r,
                amount=round(float(rng.lognormal(1.5, 0.8)), 6),
                timestamp_iso=(start + timedelta(seconds=i * 0.02)).isoformat(),
                nonce=int(rng.integers(0, 10**9)),
                signature_valid=int(rng.random() > (0.03 * (1.0 + malicious))),
                is_malicious_ground_truth=malicious,
                is_replay_ground_truth=int(rng.random() < 0.01),
                is_manipulated_ground_truth=int(rng.random() < 0.02),
                crypto_scheme=scheme,
                verification_latency_ms=float(self.cfg["pqc"]["simulated_estimates"][scheme]["verify_ms"]),
                scenario_id="S0",
                experiment_id="E0",
            ).as_row())
        return rows

    def build_crypto_benchmarks(self, n_target: int) -> List[Dict[str, Any]]:
        pqc_cfg = self.cfg["pqc"]
        per_algo = max(1, n_target // (len(pqc_cfg["algorithms"]["pqc"]) + len(pqc_cfg["algorithms"]["classical"])))
        runner = BenchmarkRunner(
            pqc_algorithms=pqc_cfg["algorithms"]["pqc"],
            classical_algorithms=pqc_cfg["algorithms"]["classical"],
            n_iterations=per_algo,
            sim_cfg=pqc_cfg["simulated_estimates"],
            mode=pqc_cfg.get("mode", "auto"),
        )
        records = runner.run_all()
        return [r.as_row() for r in records]

    def build_security_events(self, n_events: int) -> List[Dict[str, Any]]:
        gen = AttackGenerator(self.cfg["attacks"], self.bundle)
        rows = [gen.sample_attack("S0", "E0").as_row() for _ in range(n_events)]
        return rows

    def build_network_performance(self, agent_rows: List[Dict[str, Any]], n_tx: int, n_blocks: int) -> List[Dict[str, Any]]:
        txs_rows = self.build_transactions(agent_rows, n_tx)
        pool = TransactionPool(self.bundle)
        for row in txs_rows:
            pool.add(Transaction(**row))
        latency_map = {k: v.get("verify_ms", 1.0) for k, v in self.cfg["pqc"]["simulated_estimates"].items()}
        net = BlockchainNetwork(self.cfg["blockchain"], latency_map, "ML-DSA-65", self.bundle)
        results = []
        for b in range(n_blocks):
            if not pool.txs:
                break
            results.append(net.process_block(b, pool).as_row())
        return results

    def build_integrated_experiments(self, n_rows: int) -> List[Dict[str, Any]]:
        rng = self.bundle.numpy_rng()
        conditions = [
            ("conventional_crypto_no_ml", "ECDSA-P256", 0, 0, 0),
            ("pqc_no_ml", "ML-DSA-65", 0, 0, 1),
            ("conventional_crypto_ml", "ECDSA-P256", 1, 1, 0),
            ("pqc_ml", "ML-DSA-65", 1, 1, 1),
            ("integrated_full", "ML-DSA-65", 1, 1, 1),
        ]
        rows = []
        for i in range(n_rows):
            cond = conditions[int(rng.integers(0, len(conditions)))]
            name, scheme, ml, trust, pqc = cond
            n_agents = int(rng.choice([10, 50, 200, 500, 2000]))
            n_tx = int(n_agents * rng.integers(2, 10))
            # Simulated summary metrics — placeholders for actual experiment outputs.
            tps = float(max(0.0, rng.normal(500.0 - 150.0 * pqc, 80.0)))
            lat = float(max(0.0, rng.normal(20.0 + 10.0 * pqc, 5.0)))
            inv = float(np.clip(rng.normal(0.03 - 0.015 * ml, 0.005), 0.0, 1.0))
            f1 = float(np.clip(rng.normal(0.60 + 0.20 * ml, 0.05), 0.0, 1.0))
            rows.append({
                "experiment_run_id": f"IR-{i:07d}",
                "condition": name,
                "crypto_scheme": scheme,
                "ml_enabled": ml,
                "trust_enabled": trust,
                "pqc_enabled": pqc,
                "n_agents": n_agents,
                "n_transactions": n_tx,
                "tps": round(tps, 4),
                "latency_ms": round(lat, 4),
                "invalid_rate": round(inv, 6),
                "detection_f1": round(f1, 6),
                "master_seed": int(self.master_seed),
            })
        return rows

    # -------- orchestration --------
    def generate_all(self, output_dir: Path | None = None) -> Dict[str, pd.DataFrame]:
        out = output_dir or get_path(self.cfg, "data_raw")
        out.mkdir(parents=True, exist_ok=True)
        sizes = self.sizes

        agents = self.build_agent_profiles(sizes["agent_profiles"])
        df_agents = pd.DataFrame(agents)
        df_beh = pd.DataFrame(self.build_agent_behaviour(agents, sizes["agent_behaviour"]))
        df_trust = pd.DataFrame(self.build_agent_trust(agents))
        df_tx = pd.DataFrame(self.build_transactions(agents, sizes["blockchain_transactions"]))
        df_crypto = pd.DataFrame(self.build_crypto_benchmarks(sizes["cryptographic_benchmarks"]))
        df_sec = pd.DataFrame(self.build_security_events(sizes["security_events"]))
        df_net = pd.DataFrame(self.build_network_performance(agents, sizes["blockchain_transactions"], n_blocks=max(10, sizes["network_performance"] // 200)))
        df_integ = pd.DataFrame(self.build_integrated_experiments(sizes["integrated_experiments"]))

        frames = {
            "agent_profiles": df_agents,
            "agent_behaviour": df_beh,
            "agent_trust": df_trust,
            "blockchain_transactions": df_tx,
            "cryptographic_benchmarks": df_crypto,
            "security_events": df_sec,
            "network_performance": df_net,
            "integrated_experiments": df_integ,
        }

        # Write CSV + Parquet
        for name, df in frames.items():
            if df.empty:
                # avoid empty parquet write issues
                df = df.reindex(columns=list(DATASET_SCHEMAS.get(name, {}).keys()))
            df.to_csv(out / f"{name}.csv", index=False)
            df.to_parquet(out / f"{name}.parquet", index=False)

        # Metadata (generation config + timestamp)
        meta = {
            "generated_at_utc": datetime.utcnow().isoformat() + "Z",
            "mode": self.mode,
            "master_seed": self.master_seed,
            "sizes": sizes,
            "frame_rows": {k: int(len(v)) for k, v in frames.items()},
            "note": "All datasets are SYNTHETIC/SIMULATED. Cryptographic benchmarks may be simulated "
                    "(see 'is_simulated' and 'measurement_note' columns).",
        }
        (out / "generation_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return frames
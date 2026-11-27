import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_pqc.config import load_config
from agentic_pqc.random_state import make_seed_bundle
from agentic_pqc.blockchain.network import BlockchainNetwork
from agentic_pqc.blockchain.transactions import Transaction, TransactionPool


def _make_tx(i, sig=1, manip=0):
    return Transaction(
        tx_id=f"T-{i}", sender_agent_id="A", receiver_agent_id="B",
        amount=1.0, timestamp_iso="2025-01-01T00:00:00", nonce=i,
        signature_valid=sig, is_malicious_ground_truth=0,
        is_replay_ground_truth=0, is_manipulated_ground_truth=manip,
        crypto_scheme="ML-DSA-65", verification_latency_ms=0.4,
        scenario_id="S0", experiment_id="E0",
    )


def test_block_processing_smoke():
    cfg = load_config(["blockchain", "pqc"])
    bundle = make_seed_bundle(1, "bc")
    latency = {"ML-DSA-65": 0.4}
    net = BlockchainNetwork(cfg["blockchain"], latency, "ML-DSA-65", bundle)
    pool = TransactionPool(bundle)
    for i in range(50):
        pool.add(_make_tx(i, sig=int(i % 5 != 0)))
    res = net.process_block(0, pool)
    assert res.n_tx == 50
    assert res.n_valid + res.n_invalid == 50
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_pqc.config import load_config
from agentic_pqc.agents.generator import AgentFactory
from agentic_pqc.agents.trust import TrustEngine
from agentic_pqc.random_state import make_seed_bundle


def test_agent_factory_reproducible():
    cfg = load_config(["agents"])
    b1 = make_seed_bundle(123, "t")
    b2 = make_seed_bundle(123, "t")
    f1 = AgentFactory(cfg["agents"], b1)
    f2 = AgentFactory(cfg["agents"], b2)
    a1 = f1.generate(50)
    a2 = f2.generate(50)
    assert [x.agent_id for x in a1] == [x.agent_id for x in a2]
    assert all(0.0 <= x.trust_score <= 1.0 for x in a1)


def test_trust_engine_weights_sum_one():
    engine = TrustEngine()
    assert abs(sum(engine.weights.values()) - 1.0) < 1e-9


def test_trust_update_in_range():
    engine = TrustEngine()
    upd = engine.update("A", 0.5, 0.5, 0.6, 1, [1, 1, 0, 1])
    assert 0.0 <= upd.trust_new <= 1.0
    assert 0.0 <= upd.reputation_new <= 1.0
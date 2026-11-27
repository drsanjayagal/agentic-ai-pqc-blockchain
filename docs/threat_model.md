
### `docs/threat_model.md`

```markdown
# Threat Model

## Assumptions

- Agents are autonomous, may be honest or adversarial, and communicate over
  a simulated network.
- A fraction of consensus nodes may be Byzantine, up to a threshold.
- Classical cryptographic primitives (RSA, ECDSA) are assumed secure against
  classical adversaries but vulnerable to a future quantum adversary.
- Post-quantum primitives (ML-KEM, ML-DSA, SLH-DSA) are assumed to provide
  NIST-standardized post-quantum security.
- Quantum threats are modelled as **threat scenarios**, not as executed
  quantum-computer simulations.

## Attack scenarios

See `configs/attacks.yaml` and `src/agentic_pqc/attacks/scenarios.py`. Each
scenario documents its severity, targets, and behavioural assumption.

## Out of scope

- Formal cryptographic proofs.
- Production blockchain deployment.
- Functional quantum-computer simulation.
- Real-world network measurements.
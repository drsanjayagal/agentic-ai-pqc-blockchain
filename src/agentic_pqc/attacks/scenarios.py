"""Documented attack scenarios and their assumptions.

Each entry describes: name, severity, targets, and the assumption behind the
threat. Quantum attacks are represented as **threat scenarios** — no functional
quantum computer is implemented.
"""

ATTACK_SCENARIOS = {
    "malicious_agent": {
        "severity": "high",
        "targets": ["transaction", "communication"],
        "assumption": "An adversary-controlled agent behaves autonomously to defraud the network.",
    },
    "compromised_identity": {
        "severity": "high",
        "targets": ["authentication", "transaction"],
        "assumption": "A legitimate agent's private key is stolen; the adversary signs valid-looking transactions.",
    },
    "byzantine_behaviour": {
        "severity": "critical",
        "targets": ["consensus"],
        "assumption": "A fraction of nodes send conflicting messages to break consensus.",
    },
    "sybil_like": {
        "severity": "high",
        "targets": ["identity", "consensus"],
        "assumption": "An adversary creates many low-cost pseudo-identities (no formal sybil-resistance assumed).",
    },
    "replay_attack": {
        "severity": "medium",
        "targets": ["transaction"],
        "assumption": "Validly signed transactions are replayed without anti-replay nonces.",
    },
    "transaction_manipulation": {
        "severity": "high",
        "targets": ["transaction", "network"],
        "assumption": "Transaction payload is modified in-flight, invalidating the signature.",
    },
    "unauthorized_transaction": {
        "severity": "medium",
        "targets": ["transaction", "authentication"],
        "assumption": "Unregistered agents attempt to submit transactions.",
    },
    "signature_failure": {
        "severity": "low",
        "targets": ["authentication"],
        "assumption": "Low-probability signature verification failures occur naturally.",
    },
    "communication_interception": {
        "severity": "high",
        "targets": ["communication"],
        "assumption": "MITM intercepts agent-to-agent traffic.",
    },
    "dos_congestion": {
        "severity": "high",
        "targets": ["network"],
        "assumption": "Adversary induces network congestion (simulated).",
    },
    "collusion": {
        "severity": "high",
        "targets": ["transaction", "consensus", "trust"],
        "assumption": "A group of colluding agents coordinate fraudulent behaviour.",
    },
    "adversarial_manipulation": {
        "severity": "medium",
        "targets": ["ml_features"],
        "assumption": "Adversary perturbs observable features to evade detection.",
    },
    "quantum_threat": {
        "severity": "critical",
        "targets": ["classical_cryptography"],
        "assumption": "A future quantum adversary breaks classical key exchange/signatures. "
                      "This is a **threat scenario only**; no quantum computer is implemented.",
    },
}
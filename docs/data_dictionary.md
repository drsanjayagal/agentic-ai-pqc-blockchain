# Data Dictionary

See `src/agentic_pqc/datasets/schemas.py` for the authoritative schema
definitions. Key columns:

- `agent_id`, `event_id`, `tx_id`, `attack_id`, `block_id`,
  `experiment_run_id`: primary identifiers.
- `is_malicious_ground_truth`, `is_compromised_ground_truth`,
  `is_byzantine_ground_truth`, `is_suspicious_ground_truth`,
  `is_replay_ground_truth`, `is_manipulated_ground_truth`: ground-truth
  labels generated from category assignment; excluded from ML features.
- `risk_classification` / `risk_class_id`: derived from generative trust +
  anomaly; excludes target leakage.
- `is_simulated`, `measurement_note`: cryptographic benchmark provenance.
- `scenario_id`, `experiment_id`: experiment linkage.
- `logical_timestamp`: logical (not wall-clock) time.
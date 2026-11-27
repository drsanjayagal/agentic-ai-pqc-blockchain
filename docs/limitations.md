# Limitations

1. **Simulated cryptography**: When `liboqs-python` or `cryptography` is not
   installed, cryptographic benchmarks are **analytical estimates**, not
   measured values. The `is_simulated` column distinguishes them.
2. **Simulated blockchain**: This is not a production blockchain. Latencies,
   consensus rounds, and propagation delays are sampled from configured
   distributions.
3. **Synthetic data**: All agent, transaction, event, and integrated data is
   synthetic. Distributions are chosen to be plausible but are not derived
   from real-world traces.
4. **Quantum threats**: Represented as threat scenarios. No functional
   quantum computer is simulated.
5. **Formal security**: No formal cryptographic proofs are provided.
6. **Deep learning models**: MLP / LSTM are *optional* (require PyTorch).
   When PyTorch is not installed, deep models are unavailable.
7. **XGBoost / SHAP**: Optional. When unavailable, the core pipeline still
   runs; those models/explanations are skipped.
# Architecture

```text
scripts/                    Executable entrypoints
src/agentic_pqc/            Core package
├── agents/                 Agent generation, behaviour, trust
├── cryptography/           Classical + post-quantum benchmarks
├── blockchain/             Network, transactions, consensus, validation
├── attacks/                Attack scenarios and application
├── simulation/             Integrated environment + engine
├── datasets/               Schema, generation, validation
├── ml/                     Preprocessing, training, evaluation, XAI
├── experiments/            Ten reproducible experiments
└── utils/                  Logging, IO, reproducibility
configs/                    YAML configuration files
tests/                      Pytest suite
docs/                       Methodology, architecture, threat model, dataset docs
zenodo/                     Zenodo metadata
data/                       raw / processed / metadata
results/                    experiments / metrics / models / logs
visualizations/             distributions / performance / security / explainability / scalability
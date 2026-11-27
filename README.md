
# A Machine Learning-Driven Post-Quantum Secure Framework for Trustworthy Agentic AI in Decentralized Blockchain Ecosystems

<p align="center">
  <strong>Research Repository | Synthetic Dataset | Machine Learning | Post-Quantum Cryptography | Blockchain Security</strong>
</p>

<p align="center">
  <a href="https://github.com/drsanjayagal/agentic-ai-pqc-blockchain">GitHub Repository</a> |
  <a href="https://zenodo.org/">Zenodo Dataset</a>
</p>

---

## 1. Overview

This repository provides a research-oriented Python framework for investigating trustworthy Agentic Artificial Intelligence in decentralized blockchain ecosystems using Machine Learning (ML) and Post-Quantum Cryptography (PQC).

The project explores the integration of autonomous AI agents, quantum-resistant cryptographic mechanisms, decentralized transaction validation, behavioural trust management, and intelligent security monitoring.

The framework is designed to generate reproducible synthetic datasets, simulate decentralized agent interactions, benchmark cryptographic algorithms, evaluate blockchain performance, and investigate machine learning-based threat detection mechanisms.

The computational framework will serve as the foundation for a future scientific research manuscript.

**Research Title:**

*A Machine Learning-Driven Post-Quantum Secure Framework for Trustworthy Agentic AI in Decentralized Blockchain Ecosystems*

## 2. Research Objectives

The primary objectives are:

- Develop a configurable multi-agent simulation environment.
- Investigate post-quantum cryptographic mechanisms for secure agent communication.
- Evaluate decentralized blockchain transaction integrity and performance.
- Develop trust and reputation evaluation mechanisms for autonomous agents.
- Implement machine learning-based malicious agent detection.
- Investigate explainable AI for trustworthy security decisions.
- Evaluate system resilience under different adversarial scenarios.
- Generate reproducible synthetic datasets for independent research.
- Conduct comparative, scalability, robustness, and ablation experiments.

## 3. Research Framework

The framework integrates seven major research components:

| Component | Description |
|---|---|
| Agentic AI | Multi-agent behaviour and autonomous interactions |
| Post-Quantum Cryptography | Quantum-resistant cryptographic benchmarking |
| Blockchain | Decentralized transaction and consensus simulation |
| Trust Management | Behavioural trust and reputation evaluation |
| Machine Learning | Threat detection and agent classification |
| Explainable AI | Interpretation of ML-based security decisions |
| Experimental Evaluation | Performance, robustness, and scalability analysis |

### Conceptual Research Workflow

```text
        Autonomous AI Agents
                 |
                 v
       Agent Behaviour Simulation
                 |
                 v
        Trust and Reputation
                 |
                 v
       Decentralized Blockchain
                 |
                 v
      Post-Quantum Cryptography
                 |
                 v
       Security Event Generation
                 |
                 v
       Machine Learning Models
                 |
                 v
        Explainable AI Analysis
                 |
                 v
      Integrated Security Evaluation
                 |
                 v
       Dataset and Experimental Results
```

## 4. Post-Quantum Cryptographic Algorithms

The framework is designed to investigate standardized post-quantum cryptographic algorithms:

- ML-KEM (FIPS 203)
- ML-DSA (FIPS 204)
- SLH-DSA (FIPS 205)

Conventional cryptographic algorithms, including RSA and ECDSA, are considered as comparative baselines.

The cryptographic evaluation considers:

- Key generation latency
- Encapsulation and decapsulation latency
- Digital signature generation
- Digital signature verification
- Public and private key sizes
- Ciphertext size
- Signature size
- Communication overhead
- Computational performance

Actual cryptographic measurements are distinguished from simulated estimates.

## 5. Machine Learning Algorithms

The framework supports comparative evaluation of traditional machine learning and anomaly detection algorithms.

### Traditional Machine Learning

- Random Forest
- Decision Tree
- Logistic Regression
- Support Vector Machine
- Gradient Boosting
- XGBoost (optional)

### Anomaly Detection

- Isolation Forest
- Local Outlier Factor
- One-Class SVM

### Deep Learning (Optional)

- Multilayer Perceptron
- LSTM-based behavioural sequence model

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Macro F1-score
- ROC-AUC
- PR-AUC
- False Positive Rate
- False Negative Rate
- Confusion Matrix
- Inference Latency

## 6. Security and Attack Scenarios

The simulation environment considers multiple adversarial scenarios:

1. Malicious autonomous agent behaviour.
2. Compromised agent identities.
3. Byzantine behaviour.
4. Sybil-like identity attacks.
5. Replay attacks.
6. Transaction manipulation.
7. Unauthorized transaction attempts.
8. Signature verification failures.
9. Communication interception scenarios.
10. Denial-of-service-like network congestion.
11. Colluding agents.
12. Adversarial behavioural manipulation.
13. Quantum-capability threat scenarios.

Quantum-related scenarios represent explicitly defined threat assumptions and do not claim to implement functional quantum attacks.

## 7. Dataset Description

The repository is designed to generate multiple interconnected synthetic datasets.

| Dataset | Initial Target |
|---|---:|
| Agent Behaviour | 100,000 records |
| Blockchain Transactions | 100,000 records |
| Cryptographic Benchmarks | 50,000 records, subject to actual benchmark feasibility |
| Security Events | 50,000 records |
| Agent Profiles | 20,000 records |
| Integrated Experimental Observations | Configurable |

Dataset generation parameters are configurable.

### Dataset Categories

- Agent behaviour dataset
- Agent trust and reputation dataset
- Blockchain transaction dataset
- Cryptographic performance dataset
- Security event dataset
- Network performance dataset
- Machine learning evaluation dataset
- Integrated experimental dataset

### Data Formats

- CSV
- Parquet
- JSON metadata
- YAML configurations

All generated observations are explicitly identified as synthetic or simulated.

They must not be interpreted as real-world blockchain traffic or real-world attack records.

## 8. Experimental Studies

The framework is designed to support the following experiments:

| Experiment | Research Focus |
|---|---|
| E1 | Conventional versus post-quantum cryptographic performance |
| E2 | Blockchain transaction performance |
| E3 | Agent trustworthiness evaluation |
| E4 | Machine learning threat detection |
| E5 | Explainable AI analysis |
| E6 | System scalability |
| E7 | Attack resilience |
| E8 | Integrated framework evaluation |
| E9 | Component-wise ablation study |
| E10 | Robustness and generalization |

All experiments are designed to produce machine-readable results, statistical summaries, and scientific visualizations.

## 9. Repository Structure

```text
agentic-ai-pqc-blockchain/
│
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── .gitattributes
├── CHANGELOG.md
│
├── configs/
│   ├── default.yaml
│   ├── dataset.yaml
│   ├── agents.yaml
│   ├── blockchain.yaml
│   ├── pqc.yaml
│   ├── attacks.yaml
│   ├── machine_learning.yaml
│   └── experiments.yaml
│
├── src/
│   └── agentic_pqc/
│       ├── agents/
│       ├── cryptography/
│       ├── blockchain/
│       ├── attacks/
│       ├── simulation/
│       ├── datasets/
│       ├── ml/
│       ├── experiments/
│       └── utils/
│
├── scripts/
│   ├── generate_dataset.py
│   ├── validate_dataset.py
│   ├── run_simulation.py
│   ├── run_experiments.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   ├── generate_visualizations.py
│   └── prepare_zenodo_release.py
│
├── tests/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── metadata/
│
├── results/
│   ├── experiments/
│   ├── metrics/
│   ├── models/
│   └── logs/
│
├── visualizations/
│   ├── distributions/
│   ├── performance/
│   ├── security/
│   ├── explainability/
│   └── scalability/
│
├── docs/
│   ├── methodology.md
│   ├── architecture.md
│   ├── threat_model.md
│   ├── dataset_description.md
│   ├── data_dictionary.md
│   ├── reproducibility.md
│   └── limitations.md
│
└── zenodo/
    ├── .zenodo.json
    └── DATASET_METADATA.md
```

## 10. Installation

### Prerequisites

- Python 3.11 or later
- pip
- Git
- Windows, Linux, or macOS

### Clone the Repository

```bash
git clone https://github.com/drsanjayagal/agentic-ai-pqc-blockchain.git

cd agentic-ai-pqc-blockchain
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install --upgrade pip

pip install -r requirements.txt
```

For development and testing:

```bash
pip install -e ".[dev]"
```

Optional cryptographic and deep learning dependencies should be installed according to the project configuration.

## 11. Execution Guide

The following commands represent the intended project workflow and must correspond to implemented scripts.

### Step 1: Generate Synthetic Dataset

```bash
python scripts/generate_dataset.py
```

### Step 2: Validate Dataset

```bash
python scripts/validate_dataset.py
```

### Step 3: Run Agent and Blockchain Simulation

```bash
python scripts/run_simulation.py
```

### Step 4: Execute Research Experiments

```bash
python scripts/run_experiments.py
```

### Step 5: Train Machine Learning Models

```bash
python scripts/train_models.py
```

### Step 6: Evaluate Trained Models

```bash
python scripts/evaluate_models.py
```

### Step 7: Generate Research Visualizations

```bash
python scripts/generate_visualizations.py
```

### Step 8: Prepare Zenodo Dataset Package

```bash
python scripts/prepare_zenodo_release.py
```

Use the configuration files in the `configs/` directory to control dataset sizes, simulation parameters, cryptographic benchmarks, model configurations, and experimental settings.

Start with small-scale execution before running the complete experiments.

## 12. Reproducibility

Reproducibility is a fundamental requirement of this research project.

The framework incorporates:

- Fixed random seeds.
- Configuration-driven experiments.
- Dataset schema validation.
- Experiment logging.
- Software environment recording.
- SHA-256 checksums.
- Dataset version tracking.
- Automated testing.
- Machine-readable experimental outputs.

Each experiment should preserve its configuration, execution information, random seed, dataset version, model configuration, and evaluation metrics.

## 13. Scientific Visualization

The framework is designed to generate publication-quality visualizations, including:

- Agent behaviour distributions.
- Trust score distributions.
- Cryptographic performance comparisons.
- Blockchain throughput and latency.
- ML model performance comparisons.
- Confusion matrices.
- ROC and precision-recall curves.
- Feature importance.
- SHAP explanations.
- Attack detection performance.
- Scalability analysis.
- Ablation study comparisons.

Supported output formats:

- PNG (300 DPI or higher)
- PDF
- SVG

All figures must be generated from actual experimental results.

## 14. Zenodo Dataset Publication

The repository includes utilities for preparing a separate dataset publication package.

The package is intended to contain:

- Validated datasets.
- Dataset descriptions.
- Data dictionaries.
- Generation configurations.
- Experiment manifests.
- Checksums.
- Reproducibility documentation.
- Zenodo metadata.

The resulting package can be manually uploaded to Zenodo.

**Zenodo DOI:** To be assigned after dataset publication.

**Dataset URL:** To be added after publication.

No DOI or publication status is claimed before the actual Zenodo deposition.

## 15. Dataset and Research Limitations

The generated datasets are synthetic and are intended for controlled experimental evaluation.

The simulation environment does not automatically represent the complexity of production blockchain networks or real-world autonomous agent deployments.

Cryptographic performance depends on the underlying hardware, software implementation, algorithm parameters, and execution environment.

Simulated quantum-capability scenarios do not constitute actual quantum attacks.

Machine learning performance must be interpreted in the context of the data-generation process, threat assumptions, and evaluation methodology.

The framework does not claim formal cryptographic security verification or production-grade blockchain security certification.

## 16. Author and Affiliation

**Dr. Sanjay Agal**

Professor and Head of Department  
Department of Artificial Intelligence and Data Science  
Parul Institute of Engineering and Technology  
Faculty of Engineering & Technology  
Parul University  
Vadodara, Gujarat, India.

## 17. Repository

GitHub:

https://github.com/drsanjayagal/agentic-ai-pqc-blockchain

## 18. Citation

If you use this repository or its associated dataset, please cite the relevant repository release or Zenodo dataset version.

Suggested citation format:

Agal, S. (Year). *A Machine Learning-Driven Post-Quantum Secure Framework for Trustworthy Agentic AI in Decentralized Blockchain Ecosystems: Research Code and Synthetic Dataset*. GitHub Repository. https://github.com/drsanjayagal/agentic-ai-pqc-blockchain

The final dataset citation and DOI will be updated after Zenodo publication.

## 19. License

The project license is specified in the `LICENSE` file.

Please review the license before redistributing or adapting the source code and generated datasets.

## 20. Acknowledgement

This repository is developed as a research initiative in Artificial Intelligence, Machine Learning, Post-Quantum Cryptography, Blockchain Security, and Trustworthy Autonomous Systems.

The primary objective is to provide a reproducible computational foundation for investigating secure and trustworthy agentic AI in decentralized ecosystems.

---

<p align="center">
  <strong>Research Code | Reproducible Experiments | Open Scientific Dataset</strong>
</p>

<p align="center">
  Developed by Dr. Sanjay Agal
</p>

# ETHAU: Uncertainty-Aware Dual-Perspective Graph Neural Networks for Ethereum Account De-Anonymization

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![PyG 2.3+](https://img.shields.io/badge/PyG-2.3+-3C2179.svg)](https://pytorch-geometric.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![IEEE TIFS](https://img.shields.io/badge/IEEE-TIFS-blue.svg)](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=10206)

Official implementation of **"ETHAU: Uncertainty-Aware Dual-Perspective Graph Neural Networks for Ethereum Account De-Anonymization"** submitted to IEEE Transactions on Information Forensics and Security (TIFS).

---

## Table of Contents

- [Abstract](#abstract)
- [Key Contributions](#key-contributions)
- [Framework Architecture](#framework-architecture)
- [Installation](#installation)
- [Dataset](#dataset)
- [Usage](#usage)
  - [Training](#training)
  - [Evaluation](#evaluation)
  - [Inference](#inference)
- [Project Structure](#project-structure)
- [Experimental Results](#experimental-results)
- [Configuration](#configuration)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)
- [License](#license)
- [Contact](#contact)

---

## Abstract

Cryptocurrency fraud caused $502 million in losses during Q1 2024, underscoring the critical need for reliable account de-anonymization in blockchain forensics. Existing graph-based methods achieve reasonable accuracy but lack principled uncertainty quantification, precluding deployment in high-stakes regulatory applications where prediction confidence determines operational decisions.

This repository presents **ETHAU**, a dual-perspective framework integrating static topological analysis with temporal behavioral modeling for uncertainty-aware Ethereum account classification. The framework introduces three contributions:

1. **Bayesian graph neural networks** with scale-mixture priors that decompose predictive uncertainty into aleatoric and epistemic components
2. **Bidirectional cross-attention fusion** capturing complementary information across structural and temporal perspectives
3. **Adaptive calibration ensemble** combining six methods for reliable probability estimation

Evaluation on 2,643 labeled accounts spanning six behavioral categories demonstrates **95.73% macro F1-score** with statistically significant improvement over all baselines. The calibration ensemble reduces expected calibration error by **79.0%**, while uncertainty-error correlation of **0.782** enables selective prediction achieving **99.87% F1-score at 58.42% coverage**.

---

## Key Contributions

| Contribution | Description | Key Metric |
|:-------------|:------------|:-----------|
| **Dual-Perspective Encoding** | Static GAT encoder + Temporal GRU encoder with bidirectional cross-attention fusion | +6.28–8.50% F1 vs. single-perspective |
| **Bayesian Uncertainty** | Scale-mixture priors with MC Dropout decomposition into aleatoric/epistemic components | r = 0.782 uncertainty-error correlation |
| **Adaptive Calibration** | Six-method ensemble (temperature, vector, matrix scaling; beta, histogram, isotonic) | 79.0% ECE reduction |
| **Selective Prediction** | Uncertainty-guided human-in-the-loop workflow | 99.87% F1 @ 58.42% coverage |

---

## Framework Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           ETHAU FRAMEWORK ARCHITECTURE                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────┐                                                        │
│  │   Raw Ethereum  │                                                        │
│  │   Transactions  │                                                        │
│  └────────┬────────┘                                                        │
│           │                                                                 │
│           ▼                                                                 │
│  ┌─────────────────────────────────────────────────────────────────┐       │
│  │                    STAGE A: GRAPH CONSTRUCTION                   │       │
│  │  ┌──────────────────────┐    ┌──────────────────────────────┐   │       │
│  │  │   Static Graph Gₛ    │    │  Temporal Sequence {G₁...G₁₀} │   │       │
│  │  │  (Aggregated edges)  │    │   (10 time slices)           │   │       │
│  │  └──────────────────────┘    └──────────────────────────────┘   │       │
│  │         Node Features: 64D          Edge Features: 16D          │       │
│  └─────────────────────────────────────────────────────────────────┘       │
│           │                                    │                           │
│           ▼                                    ▼                           │
│  ┌─────────────────────────────────────────────────────────────────┐       │
│  │                    STAGE B: DUAL-PERSPECTIVE ENCODING            │       │
│  │  ┌──────────────────────┐    ┌──────────────────────────────┐   │       │
│  │  │   STATIC ENCODER     │    │     TEMPORAL ENCODER         │   │       │
│  │  │  ┌────────────────┐  │    │  ┌────────────────────────┐  │   │       │
│  │  │  │ 3× GAT Layers  │  │    │  │ Intra: 2× GAT/slice    │  │   │       │
│  │  │  │ 8 heads, 128D  │  │    │  │ Inter: GRU (128 units) │  │   │       │
│  │  │  │ + LayerNorm    │  │    │  │ + Temporal Attention   │  │   │       │
│  │  │  │ + Residual     │  │    │  └────────────────────────┘  │   │       │
│  │  │  └────────────────┘  │    │                              │   │       │
│  │  │  ┌────────────────┐  │    │                              │   │       │
│  │  │  │ Bayesian Layer │  │    │                              │   │       │
│  │  │  │ (Scale-Mixture │  │    │                              │   │       │
│  │  │  │  Prior)        │  │    │                              │   │       │
│  │  │  └────────────────┘  │    │                              │   │       │
│  │  │     Output: zₛ∈ℝ¹²⁸  │    │      Output: zₜ∈ℝ¹²⁸         │   │       │
│  │  └──────────────────────┘    └──────────────────────────────┘   │       │
│  └─────────────────────────────────────────────────────────────────┘       │
│           │                                    │                           │
│           └──────────────┬─────────────────────┘                           │
│                          ▼                                                 │
│  ┌─────────────────────────────────────────────────────────────────┐       │
│  │                STAGE C: CROSS-ATTENTION FUSION                   │       │
│  │         ┌─────────────────────────────────────────┐             │       │
│  │         │   Bidirectional Cross-Attention         │             │       │
│  │         │   (8 heads, dₖ=16)                      │             │       │
│  │         │   + Gated Information Flow              │             │       │
│  │         │   Output: z_F ∈ ℝ²⁵⁶                    │             │       │
│  │         └─────────────────────────────────────────┘             │       │
│  └─────────────────────────────────────────────────────────────────┘       │
│                          │                                                 │
│                          ▼                                                 │
│  ┌─────────────────────────────────────────────────────────────────┐       │
│  │           STAGE D: CALIBRATED PREDICTION + UNCERTAINTY           │       │
│  │  ┌──────────────────────────┐  ┌────────────────────────────┐   │       │
│  │  │  Adaptive Calibration    │  │   MC Dropout (S=30)        │   │       │
│  │  │  Ensemble (6 methods)    │  │   ┌──────────────────────┐ │   │       │
│  │  │  ┌────────────────────┐  │  │   │ Epistemic: Model     │ │   │       │
│  │  │  │ • Temperature      │  │  │   │ uncertainty (var)    │ │   │       │
│  │  │  │ • Vector Scaling   │  │  │   ├──────────────────────┤ │   │       │
│  │  │  │ • Matrix Scaling   │  │  │   │ Aleatoric: Data      │ │   │       │
│  │  │  │ • Beta Calibration │  │  │   │ uncertainty (entropy)│ │   │       │
│  │  │  │ • Histogram Binning│  │  │   └──────────────────────┘ │   │       │
│  │  │  │ • Isotonic Regress.│  │  │                            │   │       │
│  │  │  └────────────────────┘  │  │                            │   │       │
│  │  └──────────────────────────┘  └────────────────────────────┘   │       │
│  └─────────────────────────────────────────────────────────────────┘       │
│                          │                                                 │
│                          ▼                                                 │
│  ┌─────────────────────────────────────────────────────────────────┐       │
│  │                         OUTPUT                                   │       │
│  │    Calibrated Probabilities + Uncertainty Estimates + Class     │       │
│  │    [Exchange | ICO-Wallet | Mining | Phish-Hack | DeFi | Bridge]│       │
│  └─────────────────────────────────────────────────────────────────┘       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA 11.7+ (for GPU acceleration)
- 16GB+ RAM recommended
- 4× NVIDIA RTX 3090 GPUs (for distributed training as reported in paper)

### Environment Setup

```bash
# Clone the repository
git clone https://github.com/[your-username]/ETHAU.git
cd ETHAU

# Create and activate conda environment
conda create -n ethau python=3.10 -y
conda activate ethau

# Install PyTorch with CUDA support
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 --extra-index-url https://download.pytorch.org/whl/cu117

# Install PyTorch Geometric
pip install torch-geometric==2.3.1
pip install pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.0.1+cu117.html

# Install additional dependencies
pip install -r requirements.txt
```

### Requirements

Create a `requirements.txt` file with the following dependencies:

```
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.10.0
scikit-learn>=1.2.0
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0
pyyaml>=6.0
```

### Verification

```bash
# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch_geometric; print(f'PyG: {torch_geometric.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

## Dataset

### Overview

The ETHAU dataset comprises **2,643 labeled Ethereum accounts** with **12.5 million transactions** spanning January 2019 to December 2021, sourced from XBlock blockchain analytics platform with labels from Etherscan Label Cloud and XBlock LabelCloud.

### Account Categories

| Category | Count | Ratio | Transactions | Avg. Tx/Account |
|:---------|------:|------:|-------------:|----------------:|
| Exchange | 847 | 32.0% | 4.01M | 4,734 |
| ICO-Wallet | 523 | 19.8% | 2.47M | 4,722 |
| Mining | 412 | 15.6% | 1.95M | 4,733 |
| Phish-Hack | 287 | 10.9% | 1.36M | 4,739 |
| DeFi | 356 | 13.5% | 1.68M | 4,719 |
| Bridge | 218 | 8.2% | 1.03M | 4,725 |
| **Total** | **2,643** | **100%** | **12.5M** | **4,729** |

### Data Structure

```
data/
├── raw/
│   ├── transactions.csv          # Raw transaction records
│   └── accounts.csv              # Account metadata
├── processed/
│   ├── static_graphs/            # Preprocessed static graphs
│   │   └── {account_id}.pt       # PyG Data objects
│   ├── temporal_graphs/          # Preprocessed temporal sequences
│   │   └── {account_id}/
│   │       └── slice_{t}.pt      # Time slice t ∈ {0,...,9}
│   └── features/
│       ├── node_features.npy     # 64D node features
│       └── edge_features.npy     # 16D edge features
├── labels/
│   └── account_labels.csv        # Ground truth labels
└── splits/
    ├── train.txt                 # Training set (70%)
    ├── val.txt                   # Validation set (15%)
    └── test.txt                  # Test set (15%)
```

### Data Preparation

```bash
# Download raw data (requires authentication)
python scripts/download_data.py --source xblock --output data/raw/

# Preprocess and construct graphs
python data_processor.py \
    --raw_path data/raw/ \
    --output_path data/processed/ \
    --num_time_steps 10 \
    --max_neighbors 2000 \
    --hop 2

# Generate train/val/test splits
python scripts/generate_splits.py \
    --labels data/labels/account_labels.csv \
    --output data/splits/ \
    --train_ratio 0.70 \
    --val_ratio 0.15 \
    --test_ratio 0.15 \
    --seed 42
```

### Feature Specification

**Node Features (64 dimensions):**

| Feature Group | Dimensions | Components |
|:--------------|:----------:|:-----------|
| Transaction Volume | 4 | Sent/received counts, total, ratio |
| Sent Value Statistics | 8 | Sum, mean, std, median, min, max, Q1, Q3 |
| Received Value Statistics | 8 | Sum, mean, std, median, min, max, Q1, Q3 |
| Gas Patterns | 8 | Price/usage statistics, cost, efficiency |
| Temporal Patterns | 12 | Activity span, interval stats, peak hour, variance |
| Contract Interactions | 8 | Creations, calls, ratio, input length stats |
| Network Position | 8 | Counterparty counts, diversity metrics |
| Behavioral Indicators | 8 | Nonce patterns, volatility, flow indicators |

**Edge Features (16 dimensions):**

| Feature Group | Dimensions | Components |
|:--------------|:----------:|:-----------|
| Value Metrics | 4 | Amount, log-amount, normalized value, value ratio |
| Temporal Encoding | 4 | Sinusoidal time encoding (learnable frequencies) |
| Gas Patterns | 4 | Gas price, gas used, gas limit, efficiency |
| Transaction Metadata | 4 | Contract call flag, input length, nonce delta, index |

---

## Usage

### Training

**Single GPU Training:**

```bash
python ethau.py \
    --config configs/default.yaml \
    --mode train \
    --gpu_ids 0 \
    --experiment_name ethau_single_gpu
```

**Multi-GPU Distributed Training (Recommended):**

```bash
# 4-GPU distributed training as used in paper
torchrun --nproc_per_node=4 ethau.py \
    --config configs/default.yaml \
    --mode train \
    --distributed \
    --experiment_name ethau_distributed
```

**Training with Custom Configuration:**

```bash
python ethau.py \
    --config configs/default.yaml \
    --mode train \
    --epochs 200 \
    --batch_size 64 \
    --lr 1e-3 \
    --seed 42 \
    --experiment_name custom_experiment
```

### Evaluation

**Evaluate Trained Model:**

```bash
python ethau.py \
    --config configs/default.yaml \
    --mode eval \
    --checkpoint output/checkpoints/ethau_best.pth \
    --experiment_name evaluation
```

**Comprehensive Evaluation with Uncertainty Analysis:**

```bash
python trainer.py \
    --checkpoint output/checkpoints/ethau_best.pth \
    --test_data data/processed/ \
    --mc_samples 30 \
    --compute_calibration \
    --compute_selective \
    --output_dir output/evaluation/
```

### Inference

**Single Account Inference:**

```bash
python scripts/inference.py \
    --checkpoint output/checkpoints/ethau_best.pth \
    --account 0x742d35Cc6634C0532925a3b844Bc9e7595f2bD08 \
    --return_uncertainty
```

**Batch Inference:**

```bash
python scripts/inference.py \
    --checkpoint output/checkpoints/ethau_best.pth \
    --accounts_file data/inference/accounts.txt \
    --output_file output/predictions.csv \
    --batch_size 32 \
    --mc_samples 30
```

**Selective Prediction Mode:**

```bash
python scripts/selective_predict.py \
    --checkpoint output/checkpoints/ethau_best.pth \
    --accounts_file data/inference/accounts.txt \
    --threshold 0.025 \
    --output_confident output/confident_predictions.csv \
    --output_uncertain output/flagged_for_review.csv
```

---

## Project Structure

```
ETHAU/
├── README.md                     # This file
├── LICENSE                       # MIT License
├── requirements.txt              # Python dependencies
├── setup.py                      # Package installation
│
├── ethau.py                      # Main entry point
├── config.py                     # Configuration management
├── models.py                     # Neural network architectures
├── data_processor.py             # Data loading and preprocessing
├── trainer.py                    # Training and evaluation logic
├── theory.py                     # Theoretical foundations and metrics
├── utils.py                      # Utility functions
│
├── configs/
│   ├── default.yaml              # Default configuration
│   ├── ablation_static.yaml      # Static-only ablation
│   ├── ablation_temporal.yaml    # Temporal-only ablation
│   └── distributed.yaml          # Multi-GPU configuration
│
├── scripts/
│   ├── download_data.py          # Data download utility
│   ├── generate_splits.py        # Train/val/test split generation
│   ├── inference.py              # Inference script
│   ├── selective_predict.py      # Selective prediction script
│   ├── visualize_results.py      # Result visualization
│   └── generate_latex_tables.py  # LaTeX table generation
│
├── data/
│   ├── raw/                      # Raw transaction data
│   ├── processed/                # Preprocessed graphs
│   ├── labels/                   # Account labels
│   └── splits/                   # Data splits
│
├── output/
│   ├── checkpoints/              # Model checkpoints
│   ├── logs/                     # Training logs
│   ├── figures/                  # Generated figures
│   └── results/                  # Evaluation results
│
├── notebooks/
│   ├── data_exploration.ipynb    # Dataset exploration
│   ├── model_analysis.ipynb      # Model interpretation
│   └── uncertainty_viz.ipynb     # Uncertainty visualization
│
└── tests/
    ├── test_models.py            # Model unit tests
    ├── test_data.py              # Data processing tests
    └── test_config.py            # Configuration tests
```

---

## Experimental Results

### Overall Performance Comparison

| Method | Venue | Accuracy | Precision | Recall | F1 | AUC |
|:-------|:------|:--------:|:---------:|:------:|:--:|:---:|
| Trans2Vec | WWW '19 | 81.24 | 80.87 | 79.42 | 79.84 | 88.45 |
| GCN | ICLR '17 | 83.67 | 83.21 | 82.14 | 82.45 | 90.23 |
| GraphSAGE | NeurIPS '17 | 84.52 | 84.18 | 83.47 | 83.71 | 91.12 |
| GAT | ICLR '18 | 85.89 | 85.34 | 84.68 | 84.92 | 92.34 |
| EvolveGCN | AAAI '20 | 86.54 | 86.12 | 85.38 | 85.67 | 93.18 |
| TGAT | ICLR '20 | 87.21 | 86.89 | 85.94 | 86.34 | 93.87 |
| 2DynEthNet | TIFS '24 | 89.12 | 88.78 | 87.84 | 88.23 | 95.24 |
| DBG4ETH | ICDE '25 | 90.28 | 89.94 | 89.02 | 89.41 | 95.89 |
| TLMG4Eth | Inf. Fus. '25 | 91.47 | 91.12 | 90.28 | 90.64 | 96.34 |
| SAMamba | TIFS '25 | 92.68 | 92.34 | 91.52 | 91.87 | 97.12 |
| **ETHAU (Ours)** | -- | **96.48** | **95.89** | **95.58** | **95.73** | **99.12** |

*95% CI for ETHAU F1: [95.12%, 96.34%]*

### Per-Class Performance

| Category | Precision | Recall | F1 | AUC |
|:---------|:---------:|:------:|:--:|:---:|
| Exchange | 98.12 | 97.56 | 97.84 | 99.67 |
| ICO-Wallet | 96.89 | 96.15 | 96.52 | 99.34 |
| Mining | 95.67 | 94.71 | 95.18 | 98.89 |
| Phish-Hack | 94.23 | 92.74 | 93.47 | 98.12 |
| DeFi | 95.48 | 94.95 | 95.21 | 98.94 |
| Bridge | 96.47 | 95.86 | 96.16 | 99.21 |
| **Macro Average** | **95.89** | **95.58** | **95.73** | **99.12** |

### Uncertainty Quantification

| Metric | Value |
|:-------|------:|
| Uncertainty-Error Correlation | 0.782 |
| Error Detection AUROC | 0.891 |
| Uncertainty Ratio (Incorrect/Correct) | 7.89× |
| Mean Epistemic (Correct) | 0.0234 ± 0.0089 |
| Mean Epistemic (Incorrect) | 0.1847 ± 0.0423 |

### Calibration Results

| Configuration | ECE | Reduction |
|:--------------|:---:|:---------:|
| Uncalibrated | 0.0892 | -- |
| Temperature Scaling | 0.0423 | 52.6% |
| **Adaptive Ensemble** | **0.0187** | **79.0%** |

### Selective Prediction

| Threshold | Coverage | F1-Score | Accuracy |
|:---------:|:--------:|:--------:|:--------:|
| 0.01 | 42.34% | 99.95% | 99.91% |
| 0.025 | 58.42% | 99.87% | 99.78% |
| 0.05 | 71.23% | 99.12% | 98.89% |
| 0.10 | 84.67% | 97.89% | 97.45% |
| 0.20 | 93.45% | 96.34% | 95.89% |

### Computational Efficiency

| Metric | Value |
|:-------|------:|
| Total Parameters | 2.48M |
| Model Size | 9.46 MB |
| Training Time (4× RTX 3090) | 5.47 hours |
| Inference Throughput | 1,247 tx/sec |
| Deterministic Inference Latency | 1.23 ms/account |
| MC Dropout Inference Latency (S=30) | 8.67 ms/account |

---

## Configuration

### Default Configuration (`configs/default.yaml`)

```yaml
# ETHAU Configuration File
# Aligned with IEEE TIFS paper specifications

# Data Configuration
data:
  data_root: "./data"
  dataset_name: "xblock_ethereum"
  num_classes: 6
  num_time_steps: 10
  hop: 2
  max_neighbors: 2000
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15

# Static Encoder Configuration
static_encoder:
  hidden_dim: 128
  num_layers: 3
  num_heads: 8
  input_dim: 64
  edge_dim: 16
  output_dim: 128
  dropout: 0.3
  use_bayesian: true
  prior_pi: 0.5
  prior_sigma1: 1.0
  prior_sigma2: 0.1

# Dynamic Encoder Configuration
dynamic_encoder:
  intra_hidden_dim: 128
  intra_num_layers: 2
  gru_hidden_dim: 128
  gru_num_layers: 1
  output_dim: 128
  dropout: 0.3

# Fusion Configuration
fusion:
  fusion_type: "cross_attention"
  num_heads: 8
  hidden_dim: 128
  attention_dropout: 0.1
  bidirectional: true
  use_gating: true

# Calibration Configuration
calibration:
  methods:
    - "temperature_scaling"
    - "vector_scaling"
    - "matrix_scaling"
    - "beta_calibration"
    - "histogram_binning"
    - "isotonic_regression"
  ensemble_strategy: "adaptive"
  num_bins: 15

# Uncertainty Configuration
uncertainty:
  mc_samples: 30
  mc_dropout_rate: 0.1
  compute_epistemic: true
  compute_aleatoric: true

# Training Configuration
training:
  epochs: 200
  batch_size: 64
  learning_rate: 0.001
  weight_decay: 0.0005
  lambda_kl: 0.1
  lambda_contrast: 0.1
  early_stopping_patience: 30
  gradient_clip: 1.0

# Contrastive Learning Configuration
contrastive:
  enabled: true
  temperature: 0.07
  aug_ratio: 0.2

# System Configuration
system:
  seed: 42
  num_workers: 4
  gpu_ids: [0, 1, 2, 3]
  distributed: true
  mixed_precision: true
```

---

## Reproducibility

### Random Seeds

All experiments use seed `42` for reproducibility. Seeds are set for:
- Python's `random` module
- NumPy
- PyTorch (CPU and CUDA)
- CUDA cuDNN (deterministic mode)

### Hardware Configuration

Results reported in the paper were obtained using:
- 4× NVIDIA RTX 3090 (24GB VRAM each)
- Intel Xeon Gold 6248R CPU
- 256GB RAM
- Ubuntu 20.04 LTS
- CUDA 11.7, cuDNN 8.5

### Reproducing Paper Results

```bash
# Ensure deterministic behavior
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Run training with paper configuration
torchrun --nproc_per_node=4 ethau.py \
    --config configs/default.yaml \
    --mode train \
    --distributed \
    --seed 42 \
    --experiment_name reproduce_paper

# Evaluate on test set
python ethau.py \
    --config configs/default.yaml \
    --mode eval \
    --checkpoint output/checkpoints/reproduce_paper_best.pth
```

### Expected Results

With the default configuration and seed 42, you should obtain:

| Metric | Expected | Tolerance |
|:-------|:--------:|:---------:|
| Accuracy | 96.48% | ±0.3% |
| F1 (Macro) | 95.73% | ±0.3% |
| AUC | 99.12% | ±0.2% |
| ECE | 0.0187 | ±0.002 |

---

## Citation

If you find this work useful for your research, please cite our paper:

```bibtex
@article{ethau2025,
  author    = {Kombou, Victor and Xia, Qi and Gao, Jianbin and Xia, Hu and 
               Befoum, Stephane Richard and Eyezo'o, Benjamin Fabien and 
               Jonathan, Anto Leoba and Leaticia, Kuiche Sop Brinda},
  title     = {{ETHAU}: Uncertainty-Aware Dual-Perspective Graph Neural Networks 
               for Ethereum Account De-Anonymization},
  journal   = {IEEE Transactions on Information Forensics and Security},
  year      = {2025},
  volume    = {},
  number    = {},
  pages     = {},
  doi       = {},
  note      = {Submitted}
}
```

---

## Acknowledgments

This work was supported by:
- National Natural Science Foundation of China (No. U22B2029)
- Open Research Fund of The State Key Laboratory of Blockchain and Data Security, Zhejiang University

We thank the XBlock team for providing the blockchain analytics platform and the Etherscan team for the account labeling infrastructure.

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2025 ETHAU Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Contact

For questions, issues, or collaboration inquiries:

**Corresponding Author:**
- **Jianbin Gao** - gaojb@uestc.edu.cn

**Primary Contact:**
- **Kombou Victor** - kombouvictor5@gmail.com

**Affiliation:**
- School of Computer Science and Engineering (School of Cyber Security)
- University of Electronic Science and Technology of China (UESTC)
- Chengdu, 611731, China

**Issue Tracker:** [GitHub Issues](https://github.com/[your-username]/ETHAU/issues)

---

<p align="center">
  <i>ETHAU: Enabling trustworthy blockchain forensics through uncertainty-aware intelligence.</i>
</p>

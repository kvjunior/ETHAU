<div align="center">

# ETHAU

### Uncertainty-Aware Graph Neural Networks with Risk-Controlled Triage for Ethereum Account De-Anonymization

Code, configurations and experiment pipeline for the revised manuscript **T-IFS-24848-2025**, submitted to *IEEE Transactions on Information Forensics and Security*.

[Overview](#overview) · [Results](#main-results) · [Installation](#installation) · [Data](#data) · [Reproduction](#reproducing-the-paper) · [Protocol](#evaluation-protocol) · [Citation](#citation)

</div>

---

## Overview

ETHAU labels Ethereum accounts (exchange, ICO wallet, mining, phish-hack) from their two-hop transaction subgraphs. Each label comes with a calibrated probability and an uncertainty estimate. A referral rule then decides which accounts can be labelled automatically and which go to an analyst, with a certified bound on the error rate among the accounts it labels automatically.

The repository implements the four technical contributions of the paper.

| Contribution | What it provides | Code |
|---|---|---|
| **Leakage-controlled evaluation protocol** | Five disjoint account roles (train, val, calib, thresh, test) and grouped splits that keep accounts with shared subgraph content in the same role | `ethau.data.splits`, `ethau.data.leakage` |
| **Stochastic graph encoder with switchable randomness** | Hidden dropout, DropEdge, attention dropout and a Bayesian head, each switchable at inference on fixed weights | `ethau.models`, `ethau.reinfer` |
| **Tested uncertainty decomposition** | Total, aleatoric and epistemic uncertainty (entropy, expected entropy, mutual information), evaluated by six interventions with directions fixed in advance and a withheld-class study | `ethau.uncertainty`, `ethau.interventions` |
| **Risk-controlled triage** | Cost-sensitive Bayes labels and a Learn-then-Test threshold that guarantees `P(error rate among accepted ≤ α) ≥ 1 − δ` | `ethau.selective`, `ethau.calibration` |

Every number, table and figure in the paper is produced from stored predictions by one manifest-driven pipeline (`python -m ethau.pipeline`). No result is typed in by hand.

## Method at a Glance

For an account `v` with two-hop subgraph `𝒢_v = (𝒱_v, ℰ_v, X_v, E_v)` (node set, edge set, node-feature matrix, edge-feature matrix), ETHAU runs `S` stochastic forward passes and averages them:

```text
p̄_v   = (1/S) Σ_s p_v^(s)

U_t(v) = H(p̄_v)                          total uncertainty
U_a(v) = (1/S) Σ_s H(p_v^(s))            aleatoric (expected entropy)
U_e(v) = U_t(v) − U_a(v) ≥ 0             epistemic (mutual information)
```

The probabilities are calibrated on the `calib` role. Labels are Bayes decisions under a cost matrix `C`:

```text
k̂_v = argmin_k Σ_y p̃_{v,y} C_{yk}
```

The triage rule accepts the label when the score `s(v) ≤ θ` and defers the account otherwise. The threshold `θ̂` is selected on the `thresh` role by Learn-then-Test (fixed-sequence testing with exact binomial p-values), so that

```text
P( R(θ̂) ≤ α ) ≥ 1 − δ,    where R(θ) = P( k̂_v ≠ y_v | s(v) ≤ θ ).
```

The guarantee holds in finite samples when future accounts are exchangeable with the threshold accounts.

**Reference configuration** (`configs/ethau_static.yaml`): GATv2 encoder with 2 layers, 64 hidden units, 4 heads and a target + mean read-out, using edge features. Randomness: hidden dropout `p_H = 0.2`, DropEdge `p_E = 0.1`, attention dropout `p_A = 0.1`, and a Bayesian head with scale-mixture prior (`π = 0.5, σ₁ = 1, σ₂ = 0.1`). Inference uses `S = 30` passes.

## Main Results

Leakage-controlled (grouped) splits, four-class task, mean ± s.d. over 5 repetitions × 3 seeds. The full tables are in the paper and in `results/report/`.

**Accuracy and the value of the graph** (paper Table III, selected rows)

| Model | Neighbourhood | Macro-F1 | ECE (uncalibrated) |
|---|---|---|---|
| Gradient boosting, own + first-hop aggregates | hand-built | 0.813 ± 0.010 | 0.021 |
| Deep ensemble (ETHAU encoder, 5 members) | learned | 0.808 ± 0.009 | 0.034 |
| GAT | learned | 0.802 ± 0.014 | 0.036 |
| **ETHAU** | learned | **0.781 ± 0.016** | 0.078 |
| Gradient boosting, own features | none | 0.752 ± 0.012 | 0.020 |
| MLP, own features (MC dropout) | none | 0.724 ± 0.015 | 0.121 |

Random splits inflate the macro-F1 of ETHAU by 4.6 points and that of the own-feature MLP by 0.4 points (paper Fig. 3). On this benchmark, 20.9% of random-split test accounts appear inside the subgraphs used for fitting.

**Uncertainty, calibration and triage (ETHAU)**

| Quantity | Value | Paper |
|---|---|---|
| Error-detection AUROC of `U_e` (all four sources, S = 30) | 0.848 | Table IV |
| Mean `U_e` from the Bayesian head alone vs. all sources | 0.0005 vs. 0.0532 | Table IV |
| Withheld-class AUROC of `U_e` (exchange / ICO wallet / mining) | 0.829 / 0.816 / 0.681 | Table VI |
| Test ECE: uncalibrated → temperature scaling | 0.078 → 0.019 | Table VII |
| Certified coverage at α = 0.1, symmetric costs | 88.1% on 5/5 folds, error 0.052 | Table VIII |
| Test folds whose realised error exceeded α (all settings) | 0 of 450 | Section VI-E |
| Latency per account, S = 1 / S = 30 (median, 1 CPU thread) | 3.8 ms / 64.7 ms | Table IX |

## Repository Structure

```text
.
├── configs/
│   ├── experiments.yaml               # full manifest: every experiment of the paper
│   ├── experiments_integration.yaml   # end-to-end check, about 30 min on a laptop CPU
│   ├── experiments_smoke.yaml         # minutes-long pipeline check
│   ├── ethau_static.yaml              # reference ETHAU configuration
│   ├── ablation/                      # no Bayesian head, no edge features, target read-out
│   ├── baselines/                     # MLP, GCN, GraphSAGE, GAT, GAT+MC dropout, ensemble member, GBDT
│   └── tuning/                        # shared hyper-parameter search spaces
├── docs/
│   ├── DATASHEET.md                   # benchmark construction, overlap audit, known biases
│   └── LITERATURE_NOTES.md
├── scripts/
│   ├── build_public_benchmark.py      # builds the dataset and splits from a DBG4ETH checkout
│   ├── check_paper.py                 # pre-submission checks of the built manuscript
│   ├── draw_architecture.py           # Fig. 2
│   ├── draw_positioning.py            # Fig. 1
│   └── make_diff.py                   # highlighted revision of the manuscript
├── src/ethau/
│   ├── data/                          # benchmark loader, subgraphs, leakage audit, splits
│   ├── models/                        # stochastic encoder, layers, MC inference
│   ├── baselines/                     # gradient-boosting baselines
│   ├── uncertainty/                   # entropy decomposition
│   ├── calibration/                   # ten calibrators and the calibration study
│   ├── selective/                     # cost model, Learn-then-Test, triage rules
│   ├── metrics/                       # classification, calibration, selective, OOD, statistics
│   ├── pipeline.py                    # manifest → tasks → results
│   ├── train.py / evaluate.py         # training and pooled test metrics
│   ├── reinfer.py                     # re-inference with chosen randomness sources
│   ├── interventions.py               # training-time and test-time interventions
│   ├── ensemble.py                    # deep ensembles from stored members
│   ├── efficiency.py                  # latency and throughput
│   └── report.py                      # every table, figure and number of the paper
└── tests/                             # unit and end-to-end tests
```

## Installation

Python 3.10 or later is required. Install PyTorch and PyTorch Geometric for your platform first (see their installation guides for CUDA builds), then the remaining packages:

```bash
python -m venv .venv && source .venv/bin/activate

pip install torch torch_geometric
pip install numpy scipy scikit-learn matplotlib pyyaml pytest

# the package is used from source
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

The pipeline passes `src/` to every task it starts, so `PYTHONPATH` only needs to be set for the commands you type yourself.

Check the installation:

```bash
pytest -q tests
```

## Data

ETHAU is evaluated on the public four-class benchmark released with DBG4ETH (Miao et al., ICDE 2025). The data are **not redistributed** here; the builder reads them from the original repository and records the SHA-256 of every source file.

```bash
mkdir -p external
git clone https://github.com/msy0513/DBG4ETH-main external/DBG4ETH-main
git -C external/DBG4ETH-main checkout 3d129eb86cc698017e6417ca940cd09a551a3968   # verified commit
```

| Class | Accounts | Mean nodes | Mean edges |
|---|---:|---:|---:|
| exchange | 231 | 114.4 | 134.8 |
| ico-wallet | 155 | 93.8 | 103.8 |
| mining | 56 | 122.5 | 148.5 |
| phish-hack | 1,991 | 70.5 | 75.0 |
| **total** | **2,433** | | |

Each account is the target node of a two-hop subgraph with 15 node features (transaction counts, values, fees, inter-transaction intervals, contract calls) and 2 edge features (total value, transaction count). The `data` step of the pipeline builds the dataset and both split protocols; to build them on their own:

```bash
python scripts/build_public_benchmark.py \
    --dbg4eth-root external/DBG4ETH-main --out-dir results/data \
    --seed 0 --n-folds 5 --n-repeats 5
```

This writes `dataset.npz`, `splits_grouped.json`, `splits_random.json` and `report.json` (class counts and leakage audit). Construction details, the overlap audit and known biases are documented in [`docs/DATASHEET.md`](docs/DATASHEET.md).

## Reproducing the Paper

All experiments are listed in a single manifest. Tasks whose outputs already exist are skipped, so an interrupted run resumes where it stopped.

```bash
# 1. a few minutes: checks every step on the real data (not for reporting)
python -m ethau.pipeline --manifest configs/experiments_smoke.yaml --jobs 2

# 2. about 30 minutes on a laptop CPU: every experiment at reduced size (not for reporting)
python -m ethau.pipeline --manifest configs/experiments_integration.yaml --jobs 2

# 3. the full study reported in the paper
python -m ethau.pipeline --manifest configs/experiments.yaml --jobs 4
```

Useful options:

```bash
python -m ethau.pipeline --manifest configs/experiments.yaml --dry-run                # list the tasks
python -m ethau.pipeline --manifest configs/experiments.yaml --steps evaluate report  # selected steps
python -m ethau.pipeline --manifest configs/experiments.yaml --root my_results        # other output root
python -m ethau.pipeline --manifest configs/experiments.yaml --force                  # rerun everything
```

### Pipeline steps and paper outputs

| Step | What it does | Paper |
|---|---|---|
| `data` | Builds the benchmark, the leakage audit and the grouped and random splits | Table II, Section V-A |
| `configs`, `tune` | Equal twelve-trial search per model, on the validation accounts of repetition 0 | Section V-C |
| `train` | Every model × protocol × seed on all splits | |
| `ensemble` | Deep ensembles from stored members | |
| `evaluate` | Pooled test metrics with Holm-adjusted Wilcoxon tests against ETHAU | Table III, Fig. 3 |
| `mc_ablation` | Re-inference of fixed weights with each source of randomness | Table IV |
| `interventions` | Label noise, training size, withheld class, feature noise, edge removal, neighbour shuffle | Tables V–VI, Fig. 4 |
| `calibration` | Ten calibrators fitted on `calib`, evaluated on `test`, with reduced calibration data | Table VII |
| `risk` | Learn-then-Test, Chow's rule and cost-optimal thresholds under three cost matrices | Table VIII |
| `latency` | Per-account latency and batch throughput for 1, 5, 10 and 30 passes | Table IX |
| `report` | All tables, figures and cited numbers | all |

Run the `latency` step on an otherwise idle machine; its tasks run one at a time.

### Outputs

```text
results/
├── data/                 dataset.npz, splits_{grouped,random}.json, report.json
├── configs/              effective configuration of every model (after tuning)
├── runs/<model>/<protocol>/kfold_r<r>_f<f>/seed<s>/   trained weights, predictions, run.json
├── metrics/              pooled test metrics per model, protocol, repetition and member
├── calibration/  risk/  interventions/  latency/
├── logs/<step>/<task>.log
└── report/
    ├── summary.md        all tables, with links to the figures
    ├── numbers.tex       every number cited in the paper, as \res{<key>}
    ├── tables/           main_grouped, main_random, mc_ablation, calibration, risk,
    │                     interventions, loco, latency, dataset  (.md and .tex)
    └── figures/          leakage, interventions, reliability_risk_coverage, latency  (.pdf and .png)
```

### Running components individually

```bash
# train one model on chosen splits
python -m ethau.train --dataset results/data/dataset.npz --splits results/data/splits_grouped.json \
    --split kfold_r0_f0 --config configs/ethau_static.yaml --seed 0 --out results/runs/ethau_static/grouped

# test metrics from stored predictions
python -m ethau.evaluate --predictions <predictions files> --out metrics.json

# a test-time intervention on trained runs
python -m ethau.interventions perturb --kind edge_drop --levels 0 0.25 0.5 0.75 \
    --runs results/runs/ethau_static/grouped --splits-glob 'kfold_r0_*' \
    --dataset results/data/dataset.npz --splits results/data/splits_grouped.json --out results/interventions/runs

# latency and throughput of a trained run
python -m ethau.efficiency --run-dir results/runs/ethau_static/grouped/kfold_r0_f0/seed0 \
    --dataset results/data/dataset.npz --splits results/data/splits_grouped.json --out latency.json

# tables and figures from whatever results exist
python -m ethau.report --manifest-root results --reference ethau_static
```

Each module documents its full set of options with `--help`.

## Evaluation Protocol

The protocol makes sure that no account informs more than one decision and that test accounts inform none.

| Role | Used for |
|---|---|
| `train` | model weights and feature standardisation |
| `val` | early stopping and hyper-parameter selection |
| `calib` | calibrators, including ensemble weights (out-of-fold) |
| `thresh` | the referral threshold (Learn-then-Test) |
| `test` | reporting only |

- **Cross-fitting.** Five-fold stratified cross-fitting, repeated five times. The four non-test folds are divided 5:1:1:1 into `train`, `val`, `calib` and `thresh`, so every account is tested once per repetition. Neural models use three seeds per repetition.
- **Grouped splits (primary).** 489 of the 2,433 labelled accounts appear inside another labelled account's subgraph. Accounts linked in this way form 1,986 groups that never cross roles, which reduces test exposure from 20.9% (random splits) to 0.0%. Random splits are reported only for comparison with prior work.
- **Threshold selection.** The candidate grid (quantiles of `calib` scores at coverage 0.05, 0.10, …, 1) and the start of the fixed-sequence test are set on `calib`. Learn-then-Test runs on `thresh`, and the selected threshold is applied once to `test`.
- **Equal tuning budget.** Every model receives twelve trials from a shared search space, and the reference configuration is always one of them.
- **Integrity.** Every split and test set carries a SHA-256 fingerprint, and every stored prediction is checked against its split before use. Seeds are derived by hashing the base seed with the purpose of each random draw, and deterministic algorithms are enforced.

## Scope and Responsible Use

- **Scope.** Results concern the four classes, the labelling sources and the sampling period of the public benchmark, in its static view. The static files carry no per-transaction timestamps, so a temporal view is left to future work on releasable data.
- **Guarantee.** Learn-then-Test assumes that future accounts are exchangeable with the threshold accounts. Under drift or adversarial adaptation, re-certify the threshold on recent, analyst-verified accounts and monitor the realised error rate of accepted labels.
- **Use.** A behavioural label is evidence for an analyst to verify, never a conclusion about a person. Log each automatic decision with the model version, the configuration hash, and the calibration and threshold data behind it.

## Citation

If you use this code or the evaluation protocol, please cite the paper (bibliographic details will be updated on publication) and the benchmark it builds on:

```bibtex
@article{victor2026ethau,
  author  = {Kombou Victor and Qi Xia and Jianbin Gao and Hu Xia and Stephane Richard Befoum
             and Eyezo'o Benjamin Fabien and Anto Leoba Jonathan and Kuiche Sop Brinda Leaticia},
  title   = {{ETHAU}: Uncertainty-Aware Graph Neural Networks with Risk-Controlled Triage
             for {E}thereum Account De-Anonymization},
  journal = {IEEE Transactions on Information Forensics and Security},
  note    = {Manuscript T-IFS-24848-2025, under review},
  year    = {2026}
}

@inproceedings{miao2025dbg4eth,
  author    = {S. Miao and others},
  title     = {Know Your Account: Double Graph Inference-Based Account De-Anonymization on {E}thereum},
  booktitle = {Proc. IEEE 41st Int. Conf. Data Eng. (ICDE)},
  pages     = {1305--1318},
  year      = {2025},
  doi       = {10.1109/ICDE65448.2025.00102}
}
```

## Acknowledgments

This work was supported by the National Natural Science Foundation of China (No. U22B2029) and the Open Research Fund of the State Key Laboratory of Blockchain and Data Security, Zhejiang University. We thank the authors of DBG4ETH for releasing their benchmark.

## Contact

For questions about the paper or the code, please open an issue or contact the corresponding author, Prof. Jianbin Gao (gaojb@uestc.edu.cn), University of Electronic Science and Technology of China.

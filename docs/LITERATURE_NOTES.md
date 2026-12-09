# Notes from the 16 papers read for the revision

For each paper: what it says that matters for ETHAU, where the revision uses it,
and any consequence for the code. Section numbers refer to the revised
manuscript (`paper/main.tex`).

## 1. Ethereum account work

### Miao et al., "Know your account: Double graph inference-based account de-anonymization on Ethereum" (ICDE 2025), plus the DBG4ETH repository

**Data.**
- Blocks from 2015-08-07 to 2024-02-18, downloaded from XBlock.
- Labels from XLabelCloud and Etherscan's label cloud.
- Two-hop subgraphs sampled top-K by average transaction value. The paper uses K = 2000 transactions per hop for the dynamic graphs; the released static folder is `2hop-20`, so K = 20 neighbours, as in Ethident.
- 15 node features and 2 edge features (value, count), identical to ours.

**Classes.** Table II of the paper counts positives:

| exchange | ICO wallet | mining | phish/hack | bridge | DeFi |
|---|---|---|---|---|---|
| 231 | 155 | 56 | 1,991 | 105 | 105 |

- Each class is a separate **binary** task: positives plus an equal number of negatives drawn from other labels.
- The total of 2,433 matches our four-class data.
- Bridge and DeFi serve as "novel account types" (their RQ4), and are again evaluated as binary tasks.

**Method.**
- A global static graph (hierarchical GAT plus graph contrastive learning).
- A local dynamic graph: T = 10 time slices of normalised timestamps, GCN + GRU + DiffPool.
- Six post-hoc calibrators per branch: temperature, beta, logistic, histogram, isotonic and BBQ.
- Weights proportional to each calibrator's ECE reduction, normalised; a weight can be negative when the ECE increases.
- LightGBM on the two calibrated probabilities.
- **The calibration ensemble of our first submission follows this design.**

**Reported findings to cite.**
- Parametric calibrators sometimes increased the ECE (negative weights) for exchange, ICO wallet and mining, which the authors attribute to overfitting on small samples.
- On their static branch all six calibrators performed similarly, which they attribute to a weakness of ECE.

**Released code** (`modeladd/classification.py`, commit 3d129eb). These observations are stated in Section V-A and in the reply to Weakness 2:
- Lines 93 and 97: the branch confidences are standardised with means and standard deviations computed separately for each **true** label.
- Lines 116 and 120: the calibrators are fitted on all accounts, and their ECE gains are computed on the same accounts.
- Line 221: the 80/20 random split happens only afterwards.
- Line 30: LightGBM is early-stopped on the test split (`eval_set=[(x_test, y_test)]`).
- Minor issues: line 131 writes the LDG calibrations to the GSG file; line 150 measures the same calibration repeatedly; line 192 multiplies by the raw ECE differences, not the normalised weights.

**Temporal data.** `LDGEncoder/datasets/TEGs_*.npz` are **Git LFS pointer files** in a plain checkout.
- The real objects total about 760 MB.
- One download returned HTTP 404 in Nov. 2026.
- They are pickled; open them only in a sandbox.

**Consequence for the paper.** The claim "the public data have no timestamps" was wrong and has been corrected everywhere (paper, letter, README, model card, datasheet, loader docstring).

### Zhou et al., "Behavior-aware account de-anonymization on Ethereum interaction graph" (TIFS 2022), known as Ethident

- First 10 M blocks (2015-07-03 to 2020-05-04) from XBlock; labels from Etherscan's label word cloud: 73 ICO wallet, 65 mining, 193 exchange, 2,535 phish/hack.
- The lightweight account-interaction graph (lw-AIG): top-K subgraphs with h = 2 and **K = 20**, using edge weights by amount, times or average amount. Our benchmark uses average amount.
- Evaluation:
  - per class, positives against an equal number of other-label subgraphs;
  - split 1:1:1 into train, validation and test;
  - 3-fold cross-validation repeated 10 times.
- Used in Section II-A as the origin of the data construction and of the per-class binary formulation.

### Huang et al., "SAMamba: Structure-aware Mamba for Ethereum fraud detection" (TIFS 2025)

- Data: lw-AIG with four sub-datasets (ICO, mining, exchange, phish/hack), sampled by Amount, Times or avgAmount, with a 1:1 balance of positives and negatives. The second dataset, EPTransNet, is a node-level phishing task.
- Protocol: random 3-fold cross-validation repeated 3 times; Micro-F1 on the balanced lw-AIG.
- Used in Section II-A as evidence that this line of work uses binary per-class tasks with random splits.

### Du et al., "Fine-grained and class-incremental malicious account detection in Ethereum via dynamic graph learning" (FiMAD, TIFS 2025)

- Seven classes (normal plus six malicious, among them Ponzi, gambling, phishing, honeypot and rug pull); labels from Etherscan, CryptoScamDB and XLabelCloud as of March 2024.
- A pre-trained encoder on the classes with many labels, then **few-shot fine-tuning** on newly emerging classes from a support set of N labelled examples.
- Normal-to-malicious ratios of 5:1, 100:1 and 200:1; 10 repetitions.
- It compares against DBG4ETH as the previous state of the art.
- Difference from our leave-one-class-out experiment: FiMAD *adds* a new class with labels, whereas we *detect* a class with **no** labels. Cited as related in Section II-A.

### Liu et al., "Adaptive multi-channel Bayesian graph attention network for IoT transaction security" (AMBGAT, DCN 2024)

- One Ethereum transaction network: 1.12 M nodes and 3.75 M edges.
- 3,785 labelled accounts in 7 classes (ICO wallet, token contract, exchange, miner, investment, phish/hack, Ponzi), with 22 features.
- Transductive, semi-supervised node classification: 10, 20 or 40 labels per class for training, 1,000 test nodes.
- "Bayesian" refers to **inferring the graph structure** (EM with Bernoulli edge posteriors), not to predictive uncertainty. There is no calibration and no abstention.
- Used in Section II-A to state the novelty precisely.

## 2. Uncertainty and its decomposition

### Mucsányi, Kirchhof and Oh, "Benchmarking uncertainty disentanglement" (NeurIPS 2024)

- 19 methods and 13 tasks on ImageNet and CIFAR-10.
- None of the methods disentangles the two components. All twelve distributional methods give a rank correlation of at least 0.78 between the aleatoric and epistemic estimates of the information-theoretic decomposition on ImageNet.
- Their protocol is task-based (soft labels for aleatoric uncertainty, OOD detection for epistemic uncertainty); our interventions differ.
- The docstring of `ethau.interventions` was corrected from "following their protocol" to "in the spirit of".
- Section VI-C now compares our Spearman correlation with their 0.78.

### Wimmer et al., "Quantifying aleatoric and epistemic uncertainty in machine learning: Are conditional entropy and mutual information appropriate measures?" (UAI 2023)

- The aleatoric estimate (expected entropy) cannot be separated from the learner's epistemic state; it is computed under a belief that is expected to be wrong.
- Additivity is questionable; the difference between total and epistemic uncertainty is at best a lower bound on the true aleatoric uncertainty.
- Used in Section VI-C to explain why graph perturbations also raise the aleatoric component.

## 3. Calibration

### Kull et al., "Beyond temperature scaling: Obtaining well-calibrated multi-class probabilities with Dirichlet calibration" (NeurIPS 2019)

- The ODIR loss is log-loss plus λ·(mean of squared off-diagonal weights) plus μ·(mean of squared biases), with λ and μ **tuned by internal cross-validation**.
- **Code changed:** Dirichlet calibration now selects (λ, μ) from {1e-3, 1e-2, 1e-1, 1}² by five-fold cross-validation of the NLL on the calibration role (`AffineCalibrator(tune=True)`).
- Effect on the smoke run: the NLL of ETHAU's Dirichlet calibration fell from 0.407 to 0.295. Dirichlet calibration no longer overfits, and Section VI-D was updated accordingly.

### Wang et al., "Be confident! Towards trustworthy graph neural networks via confidence calibration" (NeurIPS 2021)

- GNNs tend to be **under-confident**, unlike most deep networks.
- ETHAU is under-confident before calibration, which is consistent with this; cited in Sections II-C and VI-D.

### Kumar, Liang and Ma, "Verified uncertainty calibration" (NeurIPS 2019)

- The debiased estimator subtracts p̂_s·ŷ_s(1 − ŷ_s)/(p̂_s·n − 1) per bin.
- `metrics.calibration.debiased_squared_ece` implements exactly this; no change.

## 4. Selective prediction and risk control

### Angelopoulos et al., "Learn then test: Calibrating predictive algorithms to achieve risk control" (Ann. Appl. Statist. 2025)

- Proposition 2.2 defines the Hoeffding–Bentkus p-value.
- Fixed-sequence testing (Proposition 2.5) is valid for any ordering chosen without the calibration data; learning the ordering on held-out data is allowed, which is what we do on the calibration role.
- Section 3.2 treats selective classification with the conditional risk computed among accepted points. For binary losses it uses the **exact binomial tail** (the HB bound without its factor e), and it clips thresholds that accept fewer than 25 points.
- **Code changed:** `learn_then_test(p_value="auto")` uses the exact binomial p-value when every loss is 0 or `max_loss`, and Hoeffding–Bentkus otherwise.
- Effect on the smoke run: certified coverage at α = 0.1 rose from 62.3% to 68.0% (symmetric costs) and from 65.5% to 90.1% (missed phish ×10), with no fold exceeding α.
- Section IV-F, Eq. (9), was updated.

### Bates et al., "Distribution-free, risk-controlling prediction sets" (J. ACM 2021)

- The source of the HB p-value; our implementation matches it.

### Angelopoulos et al., "Conformal risk control" (ICLR 2024)

- Controls E[loss] for losses that are **non-increasing in λ**; without monotonicity there is no control (their Proposition 2).
- Used in Section II-D and the reply to Weakness 3 to justify LTT: the selective error rate is a ratio and is not monotone in the threshold.

### Traub et al., "Overcoming common flaws in the evaluation of selective classification systems" (NeurIPS 2024)

- AUGRC is the integral of P(failure, accepted) over coverage. It lies in [0, 1/2] and equals (1 − AUROC_f)·acc·(1 − acc) + ½(1 − acc)² (their Eq. 7).
- `metrics.selective.augrc` matches it; no change.

## 5. Evaluation methodology

### Arp et al., "Dos and don'ts of machine learning in computer security" (USENIX Security 2022)

- Ten pitfalls. Data snooping (P3) was present in 57% of the reviewed papers and comes in three kinds: test, temporal and selective snooping.
- Neighbourhood overlap between labelled accounts is a form of test snooping.
- The DBG4ETH script's class-wise standardisation and in-sample calibration are test and selective snooping.
- Cited in Section II-E.

### Errica et al., "A fair comparison of graph neural networks for graph classification" (ICLR 2020)

- Separate model selection (an inner split within each outer fold) from model assessment.
- Structure-agnostic baselines are competitive with GNNs on some datasets.
- Our tuning selects on validation roles of repetition 0. A fold's validation accounts are test accounts of other folds, so the selection is **not nested**; this is now stated as a limitation in Section V-C.
- Nested selection would multiply the training cost by the number of splits. If time allows, run nested selection for ETHAU and the strongest baseline only.

## Remaining actions for the authors

1. Decide whether to keep the paragraph on the DBG4ETH script (Section V-A). It is factual and verifiable, but it criticises another group's public code.
2. Try to obtain the LFS objects (`git lfs pull` in a clone of the repository). If they are available, the temporal view could be tested; otherwise keep the limitation.
3. Read the remaining papers named in the audit (Meta-IFD, EPSD-HOT, Fishing for Fraudsters, Across-Platform). The paper cites them only by their topic, as given in their titles.

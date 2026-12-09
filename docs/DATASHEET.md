# Data notes: public DBG4ETH four-class benchmark

## Source

- Repository: <https://github.com/msy0513/DBG4ETH-main>, verified at commit
  `3d129eb86cc698017e6417ca940cd09a551a3968`.
- Format: TU graph-classification files, one folder per class task.
- The builder (`ethau.data.public_benchmark`) records the SHA-256 of every
  source file and stops if the structure differs from the verified one.
- The data are not redistributed with this code; cite the original authors.

## Contents after building

| Class | Accounts | Mean nodes | Mean edges |
|---|---|---|---|
| exchange | 231 | 114.4 | 134.8 |
| ico-wallet | 155 | 93.8 | 103.8 |
| mining | 56 | 122.5 | 148.5 |
| phish-hack | 1,991 | 70.5 | 75.0 |
| **total** | **2,433** | | |

- **Subgraphs:** each account is the target (node 0) of a two-hop subgraph, with
  the top 20 neighbours per hop ranked by average transaction value.
- **Node features (15):** sent/received counts, totals, averages and fees; the
  minimum and maximum time interval between transactions; and the number of
  contract calls (`NODE_FEATURE_NAMES`). Second-hop nodes carry all-zero
  features in the release.
- **Edge features (2):** total value and transaction count.
- **What is missing:** the static subgraph files carry no per-transaction
  timestamps. The repository also references local dynamic graphs
  (`LDGEncoder/datasets/TEGs_*.npz`, about 760 MB, stored with Git LFS); a plain
  checkout contains only pointer files, and an attempt to download one object
  returned HTTP 404 (Nov. 2026). They are pickled NumPy files; open them only in
  a sandbox.
- **Task formulation in prior work:** DBG4ETH and Ethident evaluate one binary
  task per class (positives plus an equal number of accounts of other classes)
  with random splits; this release is used here as one four-class task.

## Construction notes

- The phish-hack folder lists every account. The other folders hold their
  positives plus as many negatives.
- The exchange folder has no address file. Exchange accounts are therefore
  identified by elimination and verified against the target feature rows.
- The per-class counts printed in the original manuscript do not match these
  files. The revised paper reports the counts above.

## Overlap between accounts

- 489 of the 2,433 labelled accounts occur inside another labelled account's
  subgraph.
- Identity is matched by the target's feature row, because neighbour addresses
  are not released.
- Under random splits, 20.9 % of the test accounts are visible to the fitting
  roles on average. Grouped splits (`StratifiedGroupKFold` over connected
  overlap groups) remove this.
- The leakage inflates the macro-F1 of the proposed model by about six points.
  Grouped splits are therefore the primary protocol.

## Known biases

- **Class imbalance.** Mining has 56 accounts, so per-class results for mining
  have wide intervals.
- **Labels.** The labels come from public tags (exchanges, ICO wallets, mining
  pools, reported phishing and hacks). They cover accounts that someone chose to
  tag, not a random sample of Ethereum.
- **Time.** The sampling period is fixed, so results say nothing about later
  periods.

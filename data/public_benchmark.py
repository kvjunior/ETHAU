"""Build the public four-class benchmark and its evaluation splits.

Input: a checkout of the DBG4ETH repository (see ``ethau.data.tu_format``).
Output, written to one directory:

``dataset.npz``          the 2,433 account subgraphs (``ethau.data.graphs`` format)
``splits_random.json``   repeated stratified 5-fold cross-fitting splits; the
                         protocol comparable with prior work
``splits_grouped.json``  the same, with accounts whose subgraphs contain each
                         other kept in one role; the leakage-controlled protocol
``report.json``          dataset summary, overlap statistics, per-protocol leakage
                         and role sizes, and the digests of all files

The gap between a model's results under the two protocols measures how much of
its performance depends on test accounts being visible during training.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ethau.data.graphs import save_dataset
from ethau.data.leakage import OverlapIndex, overlap_report, split_leakage
from ethau.data.splits import Split, class_counts, make_kfold_splits, save_splits
from ethau.data.tu_format import DBG4ETH_CLASS_COUNTS, load_dbg4eth_public

__all__ = ["build_public_benchmark"]


def _protocol_report(
    dataset_ids: list[str], labels: list[str], splits: list[Split], leaks: list[dict[str, Any]]
) -> dict[str, Any]:
    leaking = np.asarray([leak["n_test_leaking"] for leak in leaks], dtype=np.float64)
    share = np.asarray([leak["share_test_leaking"] for leak in leaks], dtype=np.float64)
    test_counts = [class_counts(split, dataset_ids, labels)["test"] for split in splits]
    classes = sorted(test_counts[0])
    return {
        "n_splits": len(splits),
        "role_sizes_first_split": splits[0].sizes(),
        "class_counts_first_split": class_counts(splits[0], dataset_ids, labels),
        "test_accounts_per_class_range": {
            name: [
                min(count[name] for count in test_counts),
                max(count[name] for count in test_counts),
            ]
            for name in classes
        },
        "test_accounts_leaking_per_split": {
            "mean": float(leaking.mean()),
            "min": int(leaking.min()),
            "max": int(leaking.max()),
            "mean_share": float(share.mean()),
        },
    }


def build_public_benchmark(
    repo_root: str | Path,
    out_dir: str | Path,
    *,
    seed: int = 0,
    n_folds: int = 5,
    n_repeats: int = 5,
    inner_parts: Mapping[str, int] | None = None,
    source_commit: str | None = None,
    expected_counts: Mapping[str, int] | None = DBG4ETH_CLASS_COUNTS,
) -> dict[str, Any]:
    """Build the dataset file, both split files and the report.

    Args:
        repo_root: Root of the DBG4ETH repository checkout.
        out_dir: Output directory (created if needed).
        seed: Base seed of the splits.
        n_folds: Number of outer folds.
        n_repeats: Number of cross-fitting repetitions.
        inner_parts: Inner parts per fitting role (default 5:1:1:1).
        source_commit: Commit hash of the checkout, recorded in the dataset.
        expected_counts: Required number of accounts per class (see
            :func:`ethau.data.tu_format.load_dbg4eth_public`).

    Returns:
        The report that is also written to ``report.json``.
    """
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    dataset = load_dbg4eth_public(
        repo_root, source_commit=source_commit, expected_counts=expected_counts
    )
    ids, labels = dataset.ids, dataset.labels
    index = OverlapIndex(dataset)
    groups = index.groups()

    random_splits = make_kfold_splits(
        ids, labels, n_folds=n_folds, n_repeats=n_repeats, inner_parts=inner_parts, seed=seed
    )
    grouped_splits = make_kfold_splits(
        ids,
        labels,
        n_folds=n_folds,
        n_repeats=n_repeats,
        inner_parts=inner_parts,
        seed=seed,
        groups=groups,
    )
    random_leaks = [split_leakage(dataset, split, index) for split in random_splits]
    grouped_leaks = [split_leakage(dataset, split, index) for split in grouped_splits]
    if any(leak["n_test_leaking"] for leak in grouped_leaks):
        raise RuntimeError("grouped splits leak test accounts")  # pragma: no cover

    report: dict[str, Any] = {
        "dataset": {**dataset.summary(), "meta": dict(dataset.meta)},
        "overlap": overlap_report(dataset, index),
        "protocols": {
            "random": _protocol_report(ids, labels, random_splits, random_leaks),
            "grouped": _protocol_report(ids, labels, grouped_splits, grouped_leaks),
        },
        "parameters": {"seed": seed, "n_folds": n_folds, "n_repeats": n_repeats},
        "files_sha256": {
            "dataset.npz": save_dataset(dataset, target / "dataset.npz"),
            "splits_random.json": save_splits(random_splits, target / "splits_random.json"),
            "splits_grouped.json": save_splits(grouped_splits, target / "splits_grouped.json"),
        },
    }
    temporary = target / "report.json.tmp"
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, target / "report.json")
    return report


def _git_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def main() -> None:
    """Command-line entry point (also used by ``scripts/build_public_benchmark.py``)."""
    parser = argparse.ArgumentParser(description="Build the public four-class benchmark.")
    parser.add_argument(
        "--dbg4eth-root", type=Path, required=True, help="DBG4ETH repository checkout"
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="output directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=5)
    args = parser.parse_args()
    report = build_public_benchmark(
        args.dbg4eth_root,
        args.out_dir,
        seed=args.seed,
        n_folds=args.n_folds,
        n_repeats=args.n_repeats,
        source_commit=_git_commit(args.dbg4eth_root),
    )
    summary = {
        "accounts_per_class": {
            name: row["accounts"] for name, row in report["dataset"]["per_class"].items()
        },
        "overlap": report["overlap"],
        "leaking_test_accounts_random": report["protocols"]["random"][
            "test_accounts_leaking_per_split"
        ],
        "leaking_test_accounts_grouped": report["protocols"]["grouped"][
            "test_accounts_leaking_per_split"
        ],
        "written_to": str(args.out_dir),
    }
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

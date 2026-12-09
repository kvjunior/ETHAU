"""Tests for the benchmark builder, on a miniature repository and on the real data.

The real-data tests run when the environment variable ``ETHAU_DBG4ETH_ROOT``
points to a checkout of https://github.com/msy0513/DBG4ETH-main (commit
3d129eb86cc698017e6417ca940cd09a551a3968); they are skipped otherwise.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import MINI_COUNTS
from ethau.data.graphs import load_dataset
from ethau.data.leakage import OverlapIndex, split_leakage
from ethau.data.public_benchmark import build_public_benchmark
from ethau.data.splits import assert_cross_fitted, load_splits
from ethau.data.tu_format import DBG4ETH_CLASS_COUNTS, NODE_FEATURE_NAMES, load_dbg4eth_public
from ethau.utils.hashing import sha256_file

REAL_ROOT = os.environ.get("ETHAU_DBG4ETH_ROOT")
needs_real_data = pytest.mark.skipif(not REAL_ROOT, reason="ETHAU_DBG4ETH_ROOT is not set")
PARTS = {"train": 1, "val": 1, "calib": 1, "thresh": 1}


def test_builder_on_miniature_repository(
    mini_repo: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    root, truth = mini_repo
    out = tmp_path / "out"
    options: dict[str, Any] = {
        "seed": 1,
        "n_folds": 2,
        "n_repeats": 3,
        "inner_parts": PARTS,
        "source_commit": "abc",
        "expected_counts": MINI_COUNTS,
    }
    report = build_public_benchmark(root, out, **options)

    assert sorted(path.name for path in out.iterdir()) == [
        "dataset.npz",
        "report.json",
        "splits_grouped.json",
        "splits_random.json",
    ]
    assert json.loads((out / "report.json").read_text()) == report
    for name, digest in report["files_sha256"].items():
        assert sha256_file(out / name) == digest

    dataset = load_dataset(out / "dataset.npz")
    assert dict(zip(dataset.ids, dataset.labels, strict=True)) == truth
    assert report["dataset"]["content_hash"] == dataset.content_hash()
    assert report["dataset"]["meta"]["source_commit"] == "abc"
    index = OverlapIndex(dataset)
    for protocol in ("random", "grouped"):
        splits = load_splits(out / f"splits_{protocol}.json")
        assert len(splits) == 6 == report["protocols"][protocol]["n_splits"]
        assert_cross_fitted(list(splits.values()), dataset.ids)
        leaks = [
            split_leakage(dataset, split, index)["n_test_leaking"] for split in splits.values()
        ]
        stats = report["protocols"][protocol]["test_accounts_leaking_per_split"]
        assert np.isclose(stats["mean"], np.mean(leaks)) and stats["max"] == max(leaks)
    assert report["protocols"]["grouped"]["test_accounts_leaking_per_split"]["max"] == 0
    assert report["protocols"]["random"]["test_accounts_leaking_per_split"]["max"] > 0

    # Building twice gives byte-identical outputs.
    again = build_public_benchmark(root, tmp_path / "again", **options)
    assert again["files_sha256"] == report["files_sha256"]


@needs_real_data
def test_real_data_classes_and_structure() -> None:
    dataset = load_dbg4eth_public(str(REAL_ROOT))
    summary = dataset.summary()
    assert {
        name: row["accounts"] for name, row in summary["per_class"].items()
    } == DBG4ETH_CLASS_COUNTS
    assert (summary["n_accounts"], summary["total_nodes"], summary["total_edges"]) == (
        2433,
        188183,
        204900,
    )
    assert (
        summary["content_hash"]
        == "215c74d1834cf14fb479e9dc14e939c228cdb43167b8367191e85c7517b79128"
    )
    x = np.vstack([graph.x for graph in dataset])
    hop = np.concatenate([graph.hop for graph in dataset])
    # Features exist for the target and the first hop only.
    assert np.all(x[hop == 2] == 0) and np.all(np.any(x[hop < 2] != 0, axis=1))
    assert max(int((graph.hop == 1).sum()) for graph in dataset) == 20  # top-20 sampling
    # Edges run from sender to receiver: no target without sent transactions has an out-edge.
    nts = NODE_FEATURE_NAMES.index("NTS")
    silent = [graph for graph in dataset if graph.x[0, nts] == 0]
    assert len(silent) == 315 and not any((graph.edge_index[0] == 0).any() for graph in silent)


@needs_real_data
def test_real_data_benchmark_build(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_public_benchmark.py"
    env = {**os.environ, "PYTHONPATH": str(script.parents[1] / "src")}
    command = [
        sys.executable,
        str(script),
        "--dbg4eth-root",
        str(REAL_ROOT),
        "--out-dir",
        str(tmp_path),
        "--n-repeats",
        "2",
    ]
    printed = json.loads(
        subprocess.run(command, capture_output=True, text=True, check=True, env=env).stdout
    )
    assert printed["accounts_per_class"] == DBG4ETH_CLASS_COUNTS
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["overlap"]["n_accounts_inside_other_graphs"] == 489
    assert report["overlap"]["largest_groups"][:3] == [139, 45, 35]
    random, grouped = report["protocols"]["random"], report["protocols"]["grouped"]
    assert grouped["test_accounts_leaking_per_split"]["max"] == 0
    assert 0.15 < random["test_accounts_leaking_per_split"]["mean_share"] < 0.25
    assert random["role_sizes_first_split"] == {
        "train": 1217,
        "val": 243,
        "calib": 243,
        "thresh": 243,
        "test": 487,
    }
    for protocol in ("random", "grouped"):
        splits = load_splits(tmp_path / f"splits_{protocol}.json")
        assert_cross_fitted(list(splits.values()), load_dataset(tmp_path / "dataset.npz").ids)

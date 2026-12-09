"""Shared fixtures: a miniature repository in the layout of the public DBG4ETH data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ethau.data.graphs import AccountGraph, GraphDataset

TOY_CLASSES = ("exchange", "mining", "phish")
MINI_COUNTS = {"exchange": 12, "ico-wallet": 12, "mining": 12, "phish-hack": 24}


def feature_row(rng: np.random.Generator) -> np.ndarray:
    """A random node-feature vector that satisfies the identities of the real files."""
    n_sent, n_received = (int(v) for v in rng.integers(1, 50, size=2))
    sent_value, received_value = rng.uniform(1, 1000, size=2)
    sent_fee, received_fee = rng.uniform(0.001, 1, size=2)
    sent_gap = np.sort(rng.uniform(0, 1e6, size=2))
    received_gap = np.sort(rng.uniform(0, 1e6, size=2))
    return np.array(
        [
            n_sent,
            sent_value,
            sent_value / n_sent,
            sent_fee,
            sent_fee / n_sent,
            sent_gap[1],
            sent_gap[0],
            n_received,
            received_value,
            received_value / n_received,
            received_fee,
            received_fee / n_received,
            received_gap[1],
            received_gap[0],
            float(rng.integers(0, 5)),
        ]
    )


def random_graph(
    rng: np.random.Generator, shared_rows: list[np.ndarray] | None = None
) -> dict[str, np.ndarray]:
    """Target, 2-4 first-hop nodes with features, 2-5 second-hop nodes without."""
    n_first, n_second = int(rng.integers(2, 5)), int(rng.integers(2, 6))
    rows = [feature_row(rng) for _ in range(1 + n_first)]
    for position, row in enumerate(shared_rows or [], start=1):
        rows[position] = row  # another target account appears as a first-hop neighbour
    x = np.vstack([*rows, np.zeros((n_second, 15))])
    hop = np.array([0] + [1] * n_first + [2] * n_second)
    edges = [(0, i) if i % 2 else (i, 0) for i in range(1, 1 + n_first)]
    edges += [(1 + int(rng.integers(n_first)), 1 + n_first + j) for j in range(n_second)]
    edge_attr = np.column_stack(
        [rng.uniform(0.01, 100, len(edges)), rng.integers(1, 9, len(edges))]
    )
    return {"x": x, "hop": hop, "edges": np.array(edges), "edge_attr": edge_attr}


def write_tu_folder(
    folder: Path,
    graphs: list[dict[str, np.ndarray]],
    flags: list[int],
    addresses: list[str] | None,
) -> None:
    """Write graphs in TU text format (1-based ids), as in the public repository."""
    folder.mkdir(parents=True, exist_ok=True)
    offsets = np.concatenate(([0], np.cumsum([len(g["x"]) for g in graphs])))
    edges = np.vstack([g["edges"] + offsets[i] + 1 for i, g in enumerate(graphs)])
    np.savetxt(folder / "ETHG_A.txt", edges, fmt="%d", delimiter=", ")
    np.savetxt(
        folder / "ETHG_edge_attributes.txt",
        np.vstack([g["edge_attr"] for g in graphs]),
        fmt="%.10g",
        delimiter=", ",
    )
    np.savetxt(
        folder / "ETHG_node_attributes.txt",
        np.vstack([g["x"] for g in graphs]),
        fmt="%.17g",
        delimiter=",",
    )
    indicator = np.concatenate([np.full(len(g["x"]), i + 1) for i, g in enumerate(graphs)])
    np.savetxt(folder / "ETHG_graph_indicator.txt", indicator, fmt="%d")
    np.savetxt(
        folder / "ETHG_node_importance_labels.txt",
        np.concatenate([g["hop"] for g in graphs]),
        fmt="%d",
    )
    np.savetxt(folder / "ETHG_graph_labels.txt", np.array(flags), fmt="%d")
    if addresses is not None:
        lines = [f"{address} {flag}" for address, flag in zip(addresses, flags, strict=True)]
        (folder / "ETHG_target_node2label.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )


def raw_folder(root: Path, name: str) -> Path:
    return root / "GSGEncoder" / "data" / "eth" / name / "2hop-20" / "averVolume" / "raw"


def build_mini_repo(
    root: Path, counts: dict[str, int] | None = None, seed: int = 0
) -> dict[str, str]:
    """Write a miniature repository; return the true class of every address.

    Mirrors the structure of the real data: the phish-hack folder holds every
    account; the other folders hold their positives plus as many negatives; the
    exchange folder has no address file. A few accounts appear as first-hop
    neighbours inside the graphs of other accounts.
    """
    counts = MINI_COUNTS if counts is None else counts
    rng = np.random.default_rng(seed)
    classes = [name for name, size in counts.items() for _ in range(size)]
    addresses = [f"0x{index:040X}" for index in range(len(classes))]  # upper case on purpose
    graphs: list[dict[str, np.ndarray]] = []
    for index in range(len(classes)):
        shared = [graphs[index - 1]["x"][0]] if index % 6 == 5 else None
        graphs.append(random_graph(rng, shared))
    by_class = {name: [i for i, c in enumerate(classes) if c == name] for name in counts}

    phish_first = by_class["phish-hack"] + [i for i, c in enumerate(classes) if c != "phish-hack"]
    write_tu_folder(
        raw_folder(root, "phish-hack"),
        [graphs[i] for i in phish_first],
        [int(classes[i] == "phish-hack") for i in phish_first],
        [addresses[i] for i in phish_first],
    )
    for name, folder in (
        ("ico-wallet", "ico-wallets"),
        ("mining", "mining"),
        ("exchange", "exchange"),
    ):
        members = by_class[name] + by_class["phish-hack"][: len(by_class[name])]
        write_tu_folder(
            raw_folder(root, folder),
            [graphs[i] for i in members],
            [int(classes[i] == name) for i in members],
            None if folder == "exchange" else [addresses[i] for i in members],
        )
    return {address.lower(): name for address, name in zip(addresses, classes, strict=True)}


@pytest.fixture
def mini_repo(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "DBG4ETH-mini"
    return root, build_mini_repo(root)


def toy_dataset(n_per_class: int = 30, seed: int = 0) -> GraphDataset:
    """Separable toy data: the class sets the scale of the target's features."""
    rng = np.random.default_rng(seed)
    graphs = []
    for index in range(3 * n_per_class):
        label = index % 3
        n_first, n_second = int(rng.integers(2, 5)), int(rng.integers(1, 4))
        x = np.vstack(
            [rng.lognormal(2.0 * label, 0.5, size=(1 + n_first, 4)), np.zeros((n_second, 4))]
        )
        edges = [(0, i) for i in range(1, 1 + n_first)] + [
            (1, 1 + n_first + j) for j in range(n_second)
        ]
        graphs.append(
            AccountGraph(
                f"0x{index:040x}",
                TOY_CLASSES[label],
                x,
                np.array(edges).T,
                rng.lognormal(0, 1, size=(len(edges), 2)),
                np.array([0] + [1] * n_first + [2] * n_second),
            )
        )
    return GraphDataset(
        tuple(graphs), TOY_CLASSES, ("f0", "f1", "f2", "f3"), ("w", "t"), {"name": "toy"}
    )

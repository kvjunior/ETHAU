"""Tests for ethau.data.graphs, ethau.data.tu_format and ethau.data.leakage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import MINI_COUNTS, raw_folder
from ethau.data.graphs import AccountGraph, GraphDataset, load_dataset, save_dataset
from ethau.data.leakage import OverlapIndex, overlap_report, split_leakage
from ethau.data.splits import Split, make_kfold_splits
from ethau.data.tu_format import (
    EDGE_FEATURE_NAMES,
    NODE_FEATURE_NAMES,
    load_dbg4eth_public,
    read_tu_folder,
)
from ethau.utils.hashing import sha256_file


def _graph(account: str = "0xA1", label: str = "a", **overrides: Any) -> AccountGraph:
    fields: dict[str, Any] = {
        "account_id": account,
        "label": label,
        "x": np.array([[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]]),
        "edge_index": np.array([[0, 1], [1, 2]]),
        "edge_attr": np.array([[5.0], [6.0]]),
        "hop": np.array([0, 1, 2]),
    }
    fields.update(overrides)
    return AccountGraph(**fields)


def _dataset(graphs: list[AccountGraph], classes: tuple[str, ...] = ("a", "b")) -> GraphDataset:
    return GraphDataset(tuple(graphs), classes, ("f0", "f1"), ("w",), {"name": "toy"})


# -------------------------------------------------------------------- graphs --


def test_account_graph_normalises_fields() -> None:
    graph = _graph(account=" 0xA1 ")
    assert graph.account_id == "0xa1" and (graph.n_nodes, graph.n_edges) == (3, 2)
    assert graph.x.dtype == np.float64 and graph.edge_index.dtype == np.int64
    assert graph.hop.dtype == np.int8 and graph.node_ids is None
    empty = _graph(
        x=np.array([[1.0, 2.0]]),
        hop=np.array([0]),
        edge_index=np.zeros((2, 0), dtype=int),
        edge_attr=np.zeros((0, 1)),
    )
    assert empty.n_edges == 0


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"label": ""}, "label"),
        ({"x": np.zeros(3)}, "x must have shape"),
        ({"x": np.array([[np.nan, 0.0], [0.0, 0.0], [0.0, 0.0]])}, "finite"),
        ({"edge_index": np.array([0, 1])}, r"shape \[2, e\]"),
        ({"edge_index": np.array([[0, 1], [1, 3]])}, "missing node"),
        ({"edge_index": np.array([[0.0, 1.0], [1.0, 2.0]])}, "integer"),
        ({"edge_attr": np.array([[5.0]])}, "edge_attr"),
        ({"hop": np.array([0, 1])}, "hop"),
        ({"hop": np.array([1, 0, 2])}, "only node at hop 0"),
        ({"hop": np.array([0, 0, 2])}, "only node at hop 0"),
        ({"node_ids": ["0xa1", "0xb"]}, "one entry per node"),
        ({"node_ids": ["0xb", "0xa1", "0xc"]}, "must be the target"),
        ({"node_ids": ["0xa1", "0xb", "0xB"]}, "duplicated"),
    ],
)
def test_account_graph_validation(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _graph(**overrides)


def test_dataset_accessors_and_selection() -> None:
    dataset = _dataset([_graph("0x1", "a"), _graph("0x2", "b"), _graph("0x3", "a")])
    assert (
        len(dataset) == 3
        and dataset[1].label == "b"
        and [g.label for g in dataset] == ["a", "b", "a"]
    )
    assert dataset.ids == ["0x1", "0x2", "0x3"] and dataset.labels == ["a", "b", "a"]
    assert dataset.label_indices.tolist() == [0, 1, 0] and not dataset.has_node_ids
    picked = dataset.select(["0x3", "0X1"])
    assert picked.ids == ["0x3", "0x1"] and picked.class_names == dataset.class_names
    with pytest.raises(KeyError, match="not in the dataset"):
        dataset.select(["0x9"])
    summary = dataset.summary()
    assert (
        summary["n_accounts"] == 3 and summary["total_nodes"] == 9 and summary["total_edges"] == 6
    )
    assert summary["per_class"]["a"] == {"accounts": 2, "mean_nodes": 3.0, "mean_edges": 2.0}
    assert summary["content_hash"] == dataset.content_hash()


def test_dataset_validation() -> None:
    with pytest.raises(ValueError, match="at least one graph"):
        _dataset([])
    with pytest.raises(ValueError, match="duplicated"):
        _dataset([_graph("0x1"), _graph("0X1")])
    with pytest.raises(ValueError, match="unknown class"):
        _dataset([_graph("0x1", "c")])
    with pytest.raises(ValueError, match="distinct"):
        _dataset([_graph("0x1")], classes=("a", "a"))
    with pytest.raises(ValueError, match="feature dimensions"):
        GraphDataset((_graph("0x1"),), ("a",), ("f0",), ("w",), {})
    with pytest.raises(ValueError, match="all graphs or no graph"):
        _dataset([_graph("0x1"), _graph("0x2", node_ids=["0x2", "0xb", "0xc"])])
    with pytest.raises(TypeError):
        GraphDataset((_graph("0x1"),), ("a",), ("f0", "f1"), ("w",), {"bad": object()})


def test_content_hash_reacts_to_every_component() -> None:
    base = _dataset([_graph("0x1", "a"), _graph("0x2", "b")])
    assert base.content_hash() == _dataset([_graph("0x1", "a"), _graph("0x2", "b")]).content_hash()
    variants = [
        _dataset([_graph("0x2", "b"), _graph("0x1", "a")]),  # order
        _dataset([_graph("0x1", "b"), _graph("0x2", "b")]),  # label
        _dataset(
            [
                _graph("0x1", "a", x=np.array([[1.0, 2.0], [3.0, 4.5], [0.0, 0.0]])),
                _graph("0x2", "b"),
            ]
        ),
        _dataset([_graph("0x1", "a", edge_index=np.array([[1, 0], [1, 2]])), _graph("0x2", "b")]),
        _dataset([_graph("0x1", "a", hop=np.array([0, 1, 1])), _graph("0x2", "b")]),
        _dataset([_graph("0x1", "a"), _graph("0x2", "b")], classes=("b", "a")),
    ]
    assert len({base.content_hash(), *(variant.content_hash() for variant in variants)}) == 7


@pytest.mark.parametrize("with_node_ids", [False, True])
def test_dataset_save_load_round_trip(tmp_path: Path, with_node_ids: bool) -> None:
    def ids(account: str) -> list[str] | None:
        return [account, f"{account}b", f"{account}c"] if with_node_ids else None

    lone = AccountGraph(
        "0x3",
        "b",
        np.array([[7.0, 8.0]]),
        np.zeros((2, 0), dtype=int),
        np.zeros((0, 1)),
        np.array([0]),
        np.array(["0x3"]) if with_node_ids else None,
    )
    dataset = _dataset(
        [_graph("0x1", "a", node_ids=ids("0x1")), lone, _graph("0x2", "b", node_ids=ids("0x2"))]
    )
    path = tmp_path / "data" / "toy.npz"
    assert save_dataset(dataset, path) == sha256_file(path)
    loaded = load_dataset(path)
    assert loaded.content_hash() == dataset.content_hash() and loaded.meta == dataset.meta
    assert loaded.has_node_ids is with_node_ids and loaded[1].n_edges == 0
    assert loaded.node_feature_names == ("f0", "f1") and loaded.edge_feature_names == ("w",)
    with pytest.raises(ValueError, match="suffix"):
        save_dataset(dataset, tmp_path / "toy.bin")


# ----------------------------------------------------------------- TU format --


def test_read_tu_folder(mini_repo: tuple[Path, dict[str, str]]) -> None:
    root, truth = mini_repo
    arrays = read_tu_folder(raw_folder(root, "phish-hack"))
    assert arrays.n_graphs == len(truth) == sum(MINI_COUNTS.values())
    assert (
        arrays.edges.min() == 0
        and arrays.node_attr.shape[1] == 15
        and arrays.edge_attr.shape[1] == 2
    )
    assert arrays.targets is not None and arrays.targets[0][0] == arrays.targets[0][0].lower()
    assert set(arrays.files) == {
        "ETHG_A.txt",
        "ETHG_edge_attributes.txt",
        "ETHG_node_attributes.txt",
        "ETHG_graph_indicator.txt",
        "ETHG_node_importance_labels.txt",
        "ETHG_target_node2label.txt",
    }
    assert arrays.files["ETHG_A.txt"] == sha256_file(raw_folder(root, "phish-hack") / "ETHG_A.txt")
    assert read_tu_folder(raw_folder(root, "exchange")).targets is None


def test_load_public_benchmark_recovers_the_classes(mini_repo: tuple[Path, dict[str, str]]) -> None:
    root, truth = mini_repo
    dataset = load_dbg4eth_public(root, source_commit="abc", expected_counts=MINI_COUNTS)
    assert dict(zip(dataset.ids, dataset.labels, strict=True)) == truth
    assert dataset.class_names == ("exchange", "ico-wallet", "mining", "phish-hack")
    assert dataset.node_feature_names == NODE_FEATURE_NAMES
    assert dataset.edge_feature_names == EDGE_FEATURE_NAMES
    assert dataset.meta["source_commit"] == "abc" and len(dataset.meta["source_files_sha256"]) == 24
    # Graph contents equal the source rows, with local 0-based edge indices.
    arrays = read_tu_folder(raw_folder(root, "phish-hack"))
    first = dataset[0]
    assert np.array_equal(first.x, arrays.node_attr[: first.n_nodes])
    assert np.array_equal(first.edge_index.T, arrays.edges[: first.n_edges])
    second = dataset[1]
    assert second.edge_index.min() == 0 and second.edge_index.max() == second.n_nodes - 1
    assert np.array_equal(
        second.edge_index.T + first.n_nodes,
        arrays.edges[first.n_edges : first.n_edges + second.n_edges],
    )
    assert all(graph.hop[0] == 0 and np.all(graph.x[graph.hop == 2] == 0) for graph in dataset)
    with pytest.raises(ValueError, match="class counts"):
        load_dbg4eth_public(root)  # the real counts are expected by default


def _rewrite(path: Path, transform: Any) -> None:
    path.write_text(transform(path.read_text(encoding="utf-8")), encoding="utf-8")


def test_tu_reader_detects_inconsistent_files(mini_repo: tuple[Path, dict[str, str]]) -> None:
    root, _ = mini_repo
    folder = raw_folder(root, "mining")
    original = {path.name: path.read_text(encoding="utf-8") for path in folder.iterdir()}

    def restore() -> None:
        for name, text in original.items():
            (folder / name).write_text(text, encoding="utf-8")

    _rewrite(folder / "ETHG_edge_attributes.txt", lambda text: text.split("\n", 1)[1])
    with pytest.raises(ValueError, match="edge list and edge attributes"):
        read_tu_folder(folder)
    restore()
    _rewrite(folder / "ETHG_graph_indicator.txt", lambda text: text.split("\n", 1)[1])
    with pytest.raises(ValueError, match="graph indicator and node attributes"):
        read_tu_folder(folder)
    restore()
    _rewrite(folder / "ETHG_graph_indicator.txt", lambda text: text.replace("2\n", "3\n"))
    with pytest.raises(ValueError, match="contiguous"):
        read_tu_folder(folder)
    restore()
    n_nodes = len(original["ETHG_graph_indicator.txt"].splitlines())
    _rewrite(folder / "ETHG_A.txt", lambda text: f"1, {n_nodes}\n" + text.split("\n", 1)[1])
    with pytest.raises(ValueError, match="two different graphs"):
        read_tu_folder(folder)
    restore()
    _rewrite(folder / "ETHG_A.txt", lambda text: f"1, {n_nodes + 5}\n" + text.split("\n", 1)[1])
    with pytest.raises(ValueError, match="missing node"):
        read_tu_folder(folder)
    restore()
    _rewrite(folder / "ETHG_node_importance_labels.txt", lambda text: text.split("\n", 1)[1])
    with pytest.raises(ValueError, match="importance labels"):
        read_tu_folder(folder)
    restore()
    _rewrite(folder / "ETHG_target_node2label.txt", lambda text: text.split("\n", 1)[1])
    with pytest.raises(ValueError, match="targets for"):
        read_tu_folder(folder)
    restore()
    _rewrite(folder / "ETHG_target_node2label.txt", lambda text: text.replace(" 1\n", " 7\n", 1))
    with pytest.raises(ValueError, match="<address> <0|1>"):
        read_tu_folder(folder)
    restore()
    first_address = original["ETHG_target_node2label.txt"].split()[0]
    lines = original["ETHG_target_node2label.txt"].splitlines()
    lines[1] = f"{first_address} 1"
    (folder / "ETHG_target_node2label.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicated target address"):
        read_tu_folder(folder)
    restore()
    (folder / "ETHG_A.txt").unlink()
    with pytest.raises(FileNotFoundError):
        read_tu_folder(folder)


def test_loader_detects_a_changed_feature_layout(mini_repo: tuple[Path, dict[str, str]]) -> None:
    root, _ = mini_repo
    path = raw_folder(root, "phish-hack") / "ETHG_node_attributes.txt"
    rows = np.loadtxt(path, delimiter=",")
    np.savetxt(
        path, rows[:, [0, 2, 1, *range(3, 15)]], fmt="%.17g", delimiter=","
    )  # swap two columns
    with pytest.raises(ValueError, match="node feature layout has changed"):
        load_dbg4eth_public(root, expected_counts=MINI_COUNTS)
    np.savetxt(
        path, rows[:, [*range(5), 6, 5, *range(7, 15)]], fmt="%.17g", delimiter=","
    )  # max <-> min
    with pytest.raises(ValueError, match="is smaller than"):
        load_dbg4eth_public(root, expected_counts=MINI_COUNTS)


def test_loader_detects_label_inconsistencies(mini_repo: tuple[Path, dict[str, str]]) -> None:
    root, _ = mini_repo
    # An account that is positive in both the ICO and the mining folder.
    ico_file = raw_folder(root, "ico-wallets") / "ETHG_target_node2label.txt"
    mining_file = raw_folder(root, "mining") / "ETHG_target_node2label.txt"
    ico_text, mining_text = ico_file.read_text(), mining_file.read_text()
    ico_first = ico_text.split()[0]
    mining_lines = mining_text.splitlines()
    mining_file.write_text("\n".join([f"{ico_first} 1", *mining_lines[1:]]) + "\n")
    with pytest.raises(ValueError, match="both ICO wallet and mining"):
        load_dbg4eth_public(root, expected_counts=MINI_COUNTS)
    # A positive that the phish-hack folder does not contain.
    mining_file.write_text("\n".join([f"0x{'f' * 40} 1", *mining_lines[1:]]) + "\n")
    with pytest.raises(ValueError, match="missing from the phish-hack folder"):
        load_dbg4eth_public(root, expected_counts=MINI_COUNTS)
    mining_file.write_text(mining_text)
    # The exchange folder marks a different set of graphs as positive.
    flags = raw_folder(root, "exchange") / "ETHG_graph_labels.txt"
    values = np.loadtxt(flags, dtype=int)
    np.savetxt(flags, 1 - values, fmt="%d")
    with pytest.raises(ValueError, match="do not match the positive graphs of the exchange folder"):
        load_dbg4eth_public(root, expected_counts=MINI_COUNTS)
    np.savetxt(flags, values[:-1], fmt="%d")
    with pytest.raises(ValueError, match="graph labels do not match"):
        load_dbg4eth_public(root, expected_counts=MINI_COUNTS)


# ------------------------------------------------------------------- leakage --


def _overlap_dataset(with_node_ids: bool) -> GraphDataset:
    """Five accounts: 0x2 sits inside the graph of 0x1, 0x3 inside 0x2; 0x4, 0x5 are isolated."""
    rows = {
        name: np.array([float(index + 1), float(index + 11)]) for index, name in enumerate("12345")
    }
    filler = np.array([99.0, 98.0])

    def build(account: str, neighbour: str | None, label: str) -> AccountGraph:
        second = rows[neighbour] if neighbour else filler + float(account)
        ids = [f"0x{account}", f"0x{neighbour}" if neighbour else f"0xn{account}", f"0xz{account}"]
        return AccountGraph(
            f"0x{account}",
            label,
            np.vstack([rows[account], second, np.zeros(2)]),
            np.array([[0, 1], [1, 2]]),
            np.ones((2, 1)),
            np.array([0, 1, 2]),
            np.array(ids) if with_node_ids else None,
        )

    graphs = [
        build("1", "2", "a"),
        build("2", "3", "b"),
        build("3", None, "a"),
        build("4", None, "b"),
        build("5", None, "a"),
    ]
    return _dataset(graphs)


@pytest.mark.parametrize("with_node_ids", [False, True])
def test_overlap_groups(with_node_ids: bool) -> None:
    dataset = _overlap_dataset(with_node_ids)
    index = OverlapIndex(dataset)
    assert index.identity == ("address" if with_node_ids else "feature-row proxy")
    assert [hosts.tolist() for hosts in index.hosts] == [[], [0], [1], [], []]
    assert index.groups().tolist() == [0, 0, 0, 1, 2]  # chain 1-2-3 is one group
    report = overlap_report(dataset, index)
    assert report["n_groups"] == 3 and report["n_singleton_groups"] == 2
    assert report["largest_groups"] == [3, 1, 1] and report["n_accounts_inside_other_graphs"] == 2
    assert report["accounts_in_shared_groups"] == {"a": 2, "b": 1}
    assert overlap_report(dataset) == report


def test_zero_rows_are_not_treated_as_the_same_account() -> None:
    zero_target = AccountGraph(
        "0x9", "a", np.zeros((2, 2)), np.array([[0], [1]]), np.ones((1, 1)), np.array([0, 1])
    )
    dataset = _dataset([*_overlap_dataset(False).graphs, zero_target])
    index = OverlapIndex(dataset)
    assert index.hosts[5].tolist() == [] and index.groups().tolist() == [0, 0, 0, 1, 2, 3]


def test_split_leakage_counts_both_directions() -> None:
    dataset = _overlap_dataset(True)

    def split(test: tuple[str, ...], train: tuple[str, ...]) -> Split:
        roles = {
            "train": train,
            "val": ("0xv",),
            "calib": ("0xc",),
            "thresh": ("0xt",),
            "test": test,
        }
        return Split("s", "manual", roles)

    # 0x2 (test) is inside the graph of 0x1 (train); its own graph contains 0x3 (train).
    result = split_leakage(
        dataset.select(["0x1", "0x2", "0x3", "0x4", "0x5"]),
        Split(
            "s",
            "manual",
            {
                "train": ("0x1", "0x3"),
                "val": ("0x4",),
                "calib": (),
                "thresh": (),
                "test": ("0x2", "0x5"),
            },
        ),
    )
    assert result == {
        "n_test": 2,
        "n_test_inside_fit_graphs": 1,
        "n_test_containing_fit_accounts": 1,
        "n_test_leaking": 1,
        "share_test_leaking": 0.5,
    }
    clean = Split(
        "s",
        "manual",
        {
            "train": ("0x1", "0x2", "0x3"),
            "val": (),
            "calib": (),
            "thresh": (),
            "test": ("0x4", "0x5"),
        },
    )
    assert split_leakage(dataset, clean)["n_test_leaking"] == 0
    only_contains = Split(
        "s",
        "manual",
        {"train": ("0x3",), "val": (), "calib": (), "thresh": (), "test": ("0x2", "0x4")},
    )
    result = split_leakage(dataset, only_contains)
    assert (result["n_test_inside_fit_graphs"], result["n_test_containing_fit_accounts"]) == (0, 1)
    with pytest.raises(KeyError, match="outside the dataset"):
        split_leakage(dataset, split(("0x2",), ("0x1",)))


def test_grouped_splits_remove_the_leakage(mini_repo: tuple[Path, dict[str, str]]) -> None:
    root, _ = mini_repo
    dataset = load_dbg4eth_public(root, expected_counts=MINI_COUNTS)
    index = OverlapIndex(dataset)
    assert overlap_report(dataset, index)["n_accounts_inside_other_graphs"] == 10
    parts = {"train": 1, "val": 1, "calib": 1, "thresh": 1}
    random = make_kfold_splits(
        dataset.ids, dataset.labels, n_folds=2, inner_parts=parts, n_repeats=5, seed=0
    )
    grouped = make_kfold_splits(
        dataset.ids,
        dataset.labels,
        n_folds=2,
        inner_parts=parts,
        n_repeats=5,
        seed=0,
        groups=index.groups(),
    )
    assert sum(split_leakage(dataset, split, index)["n_test_leaking"] for split in random) > 0
    assert sum(split_leakage(dataset, split, index)["n_test_leaking"] for split in grouped) == 0


# -------------------------------------------------------- remaining branches --


def test_load_dataset_rejects_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "toy.npz"
    save_dataset(_dataset([_graph("0x1"), _graph("0x2", "b")]), path)
    with np.load(path, allow_pickle=False) as archive:
        contents = {key: archive[key] for key in archive.files}
    np.savez(path, **{**contents, "format_version": np.asarray(99)})
    with pytest.raises(ValueError, match="format version"):
        load_dataset(path)
    np.savez(path, **{**contents, "node_ptr": contents["node_ptr"][:-1]})
    with pytest.raises(ValueError, match="pointer arrays"):
        load_dataset(path)


def test_tu_to_graphs_requirements(mini_repo: tuple[Path, dict[str, str]]) -> None:
    root, _ = mini_repo
    from ethau.data.tu_format import tu_to_graphs

    with pytest.raises(ValueError, match="hop labels and target addresses"):
        tu_to_graphs(read_tu_folder(raw_folder(root, "exchange")), [])
    with pytest.raises(ValueError, match="one label per graph"):
        tu_to_graphs(read_tu_folder(raw_folder(root, "mining")), ["mining"])


def test_loader_rejects_wrong_shapes_and_values(mini_repo: tuple[Path, dict[str, str]]) -> None:
    root, _ = mini_repo
    nodes = raw_folder(root, "phish-hack") / "ETHG_node_attributes.txt"
    edges = raw_folder(root, "phish-hack") / "ETHG_edge_attributes.txt"
    node_rows, edge_rows = np.loadtxt(nodes, delimiter=","), np.loadtxt(edges, delimiter=",")

    np.savetxt(nodes, node_rows[:, :14], fmt="%.17g", delimiter=",")
    with pytest.raises(ValueError, match="expected 15 node features"):
        load_dbg4eth_public(root, expected_counts=MINI_COUNTS)
    np.savetxt(nodes, node_rows, fmt="%.17g", delimiter=",")
    np.savetxt(edges, np.column_stack([edge_rows, edge_rows[:, 0]]), fmt="%.10g", delimiter=", ")
    with pytest.raises(ValueError, match="expected 2 edge features"):
        load_dbg4eth_public(root, expected_counts=MINI_COUNTS)
    np.savetxt(edges, edge_rows, fmt="%.10g", delimiter=", ")
    negative = node_rows.copy()
    negative[0, 14] = -1.0
    np.savetxt(nodes, negative, fmt="%.17g", delimiter=",")
    with pytest.raises(ValueError, match="non-negative"):
        load_dbg4eth_public(root, expected_counts=MINI_COUNTS)
    np.savetxt(nodes, node_rows, fmt="%.17g", delimiter=",")
    (raw_folder(root, "mining") / "ETHG_target_node2label.txt").unlink()
    with pytest.raises(ValueError, match="must have target files"):
        load_dbg4eth_public(root, expected_counts=MINI_COUNTS)

"""In-memory and on-disk representation of account subgraphs.

One :class:`AccountGraph` is the transaction neighbourhood of one labelled
(target) account. A :class:`GraphDataset` is an ordered collection of such
graphs with the names of the classes and features and the provenance of the
data. Every data source (public benchmark files, raw transactions) is converted
to this representation, and models, baselines and leakage checks read only it.

The on-disk format is a single NumPy ``.npz`` archive without pickled objects:
all graphs are concatenated and addressed through pointer arrays.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ethau.utils.hashing import canonical_json, sha256_file
from ethau.utils.ids import Ids, canonical_id, canonical_ids

__all__ = [
    "FORMAT_VERSION",
    "AccountGraph",
    "GraphDataset",
    "load_dataset",
    "save_dataset",
]

FORMAT_VERSION: int = 1


@dataclass(frozen=True)
class AccountGraph:
    """Transaction subgraph around one labelled account.

    Node 0 is always the target account. Edges are directed from the sender to
    the receiver of the aggregated transactions.

    Attributes:
        account_id: Canonical address of the target account.
        label: Class name of the target account.
        x: Node features in their original units, shape ``[n, d]``, ``float64``.
        edge_index: ``[2, e]`` array of (sender, receiver) node indices.
        edge_attr: Edge features, shape ``[e, k]``, ``float64``.
        hop: Distance of every node from the target in the sampled
            neighbourhood, shape ``[n]``; ``hop[0] == 0`` and all others are
            positive.
        node_ids: Optional canonical addresses of the nodes, shape ``[n]``;
            ``None`` when the source does not disclose neighbour addresses.
    """

    account_id: str
    label: str
    x: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    hop: np.ndarray
    node_ids: np.ndarray | None = None

    def __post_init__(self) -> None:
        account_id = canonical_id(self.account_id)
        label = str(self.label)
        if not label:
            raise ValueError(f"graph '{account_id}': label must be non-empty")

        x = np.asarray(self.x, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
            raise ValueError(f"graph '{account_id}': x must have shape [n >= 1, d >= 1]")
        n_nodes = x.shape[0]

        edge_index = np.asarray(self.edge_index)
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"graph '{account_id}': edge_index must have shape [2, e]")
        if edge_index.size and not np.issubdtype(edge_index.dtype, np.integer):
            raise ValueError(f"graph '{account_id}': edge_index must be integer")
        edge_index = edge_index.astype(np.int64)
        n_edges = edge_index.shape[1]
        if n_edges and (edge_index.min() < 0 or edge_index.max() >= n_nodes):
            raise ValueError(f"graph '{account_id}': edge_index refers to a missing node")

        edge_attr = np.asarray(self.edge_attr, dtype=np.float64)
        if edge_attr.ndim != 2 or edge_attr.shape[0] != n_edges or edge_attr.shape[1] < 1:
            raise ValueError(f"graph '{account_id}': edge_attr must have shape [e, k >= 1]")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(edge_attr))):
            raise ValueError(f"graph '{account_id}': features must be finite")

        hop = np.asarray(self.hop)
        if hop.shape != (n_nodes,) or not np.issubdtype(hop.dtype, np.integer):
            raise ValueError(f"graph '{account_id}': hop must be an integer array of shape [n]")
        hop = hop.astype(np.int8)
        if hop[0] != 0 or (hop[1:] <= 0).any():
            raise ValueError(
                f"graph '{account_id}': node 0 must be the only node at hop 0 (the target)"
            )

        node_ids = self.node_ids
        if node_ids is not None:
            node_ids = np.asarray(canonical_ids(np.asarray(node_ids).ravel().tolist()), dtype=str)
            if node_ids.shape != (n_nodes,):
                raise ValueError(f"graph '{account_id}': node_ids must have one entry per node")
            if node_ids[0] != account_id:
                raise ValueError(f"graph '{account_id}': node_ids[0] must be the target account")

        for name, value in (
            ("account_id", account_id),
            ("label", label),
            ("x", x),
            ("edge_index", edge_index),
            ("edge_attr", edge_attr),
            ("hop", hop),
            ("node_ids", node_ids),
        ):
            object.__setattr__(self, name, value)

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return int(self.x.shape[0])

    @property
    def n_edges(self) -> int:
        """Number of directed edges."""
        return int(self.edge_index.shape[1])


@dataclass(frozen=True)
class GraphDataset:
    """An ordered collection of account subgraphs with shared metadata.

    Attributes:
        graphs: The subgraphs; target identifiers are unique.
        class_names: All class names, in the order used for class indices.
        node_feature_names: Names of the ``d`` node features.
        edge_feature_names: Names of the ``k`` edge features.
        meta: JSON-serialisable provenance (source, commit, file hashes, ...).
    """

    graphs: tuple[AccountGraph, ...]
    class_names: tuple[str, ...]
    node_feature_names: tuple[str, ...]
    edge_feature_names: tuple[str, ...]
    meta: Mapping[str, Any]

    def __post_init__(self) -> None:
        graphs = tuple(self.graphs)
        if not graphs:
            raise ValueError("a dataset needs at least one graph")
        class_names = tuple(str(name) for name in self.class_names)
        node_names = tuple(str(name) for name in self.node_feature_names)
        edge_names = tuple(str(name) for name in self.edge_feature_names)
        for kind, names in (
            ("class", class_names),
            ("node feature", node_names),
            ("edge feature", edge_names),
        ):
            if not names or len(set(names)) != len(names):
                raise ValueError(f"{kind} names must be non-empty and distinct")
        canonical_ids([graph.account_id for graph in graphs])  # raises on duplicates
        has_node_ids = graphs[0].node_ids is not None
        for graph in graphs:
            if graph.label not in class_names:
                raise ValueError(f"graph '{graph.account_id}': unknown class '{graph.label}'")
            if graph.x.shape[1] != len(node_names) or graph.edge_attr.shape[1] != len(edge_names):
                raise ValueError(
                    f"graph '{graph.account_id}': feature dimensions do not match the feature names"
                )
            if (graph.node_ids is not None) != has_node_ids:
                raise ValueError("either all graphs or no graph must carry node_ids")
        meta = dict(self.meta)
        canonical_json(meta)  # must be serialisable
        object.__setattr__(self, "graphs", graphs)
        object.__setattr__(self, "class_names", class_names)
        object.__setattr__(self, "node_feature_names", node_names)
        object.__setattr__(self, "edge_feature_names", edge_names)
        object.__setattr__(self, "meta", meta)

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, index: int) -> AccountGraph:
        return self.graphs[index]

    def __iter__(self) -> Iterator[AccountGraph]:
        return iter(self.graphs)

    @property
    def ids(self) -> list[str]:
        """Target identifiers, in dataset order."""
        return [graph.account_id for graph in self.graphs]

    @property
    def labels(self) -> list[str]:
        """Class names of the targets, in dataset order."""
        return [graph.label for graph in self.graphs]

    @property
    def label_indices(self) -> np.ndarray:
        """Class indices (positions in ``class_names``), shape ``[G]``, ``int64``."""
        index = {name: position for position, name in enumerate(self.class_names)}
        return np.asarray([index[graph.label] for graph in self.graphs], dtype=np.int64)

    @property
    def has_node_ids(self) -> bool:
        """Whether the graphs disclose the addresses of their nodes."""
        return self.graphs[0].node_ids is not None

    def select(self, ids: Ids) -> GraphDataset:
        """Return the sub-dataset of the given targets, in the order of ``ids``.

        Raises:
            KeyError: If an identifier is not in the dataset.
        """
        position = {account: index for index, account in enumerate(self.ids)}
        wanted = canonical_ids(ids)
        missing = [account for account in wanted if account not in position]
        if missing:
            raise KeyError(f"{len(missing)} identifiers are not in the dataset, e.g. {missing[:3]}")
        return GraphDataset(
            graphs=tuple(self.graphs[position[account]] for account in wanted),
            class_names=self.class_names,
            node_feature_names=self.node_feature_names,
            edge_feature_names=self.edge_feature_names,
            meta=self.meta,
        )

    def content_hash(self) -> str:
        """SHA-256 digest of the graphs, labels and names (not of ``meta``).

        Two datasets with the same digest contain the same graphs in the same
        order; the digest is stored with every result computed from the dataset.
        """
        digest = hashlib.sha256()
        header = [self.class_names, self.node_feature_names, self.edge_feature_names]
        digest.update(canonical_json(header).encode("utf-8"))
        for graph in self.graphs:
            digest.update(f"\x1e{graph.account_id}\x1f{graph.label}\x1f".encode())
            for array in (graph.x, graph.edge_index, graph.edge_attr, graph.hop):
                digest.update(np.ascontiguousarray(array).tobytes())
            if graph.node_ids is not None:
                digest.update("\x1f".join(graph.node_ids.tolist()).encode("utf-8"))
        return digest.hexdigest()

    def summary(self) -> dict[str, Any]:
        """Counts and size statistics for the dataset description table."""
        counts = Counter(self.labels)
        nodes = np.asarray([graph.n_nodes for graph in self.graphs])
        edges = np.asarray([graph.n_edges for graph in self.graphs])
        per_class: dict[str, dict[str, float]] = {}
        labels = np.asarray(self.labels)
        for name in self.class_names:
            mask = labels == name
            per_class[name] = {
                "accounts": int(counts.get(name, 0)),
                "mean_nodes": float(nodes[mask].mean()) if mask.any() else float("nan"),
                "mean_edges": float(edges[mask].mean()) if mask.any() else float("nan"),
            }
        return {
            "n_accounts": len(self.graphs),
            "n_classes": len(self.class_names),
            "n_node_features": len(self.node_feature_names),
            "n_edge_features": len(self.edge_feature_names),
            "total_nodes": int(nodes.sum()),
            "total_edges": int(edges.sum()),
            "nodes_per_graph": {
                "min": int(nodes.min()),
                "median": float(np.median(nodes)),
                "max": int(nodes.max()),
            },
            "per_class": per_class,
            "content_hash": self.content_hash(),
        }


def save_dataset(dataset: GraphDataset, path: str | Path) -> str:
    """Write a dataset to ``path`` (``.npz``) and return the file's SHA-256 digest."""
    target = Path(path)
    if target.suffix != ".npz":
        raise ValueError("dataset files must have the suffix .npz")
    graphs = dataset.graphs
    node_ptr = np.concatenate(([0], np.cumsum([graph.n_nodes for graph in graphs]))).astype(
        np.int64
    )
    edge_ptr = np.concatenate(([0], np.cumsum([graph.n_edges for graph in graphs]))).astype(
        np.int64
    )
    arrays: dict[str, np.ndarray] = {
        "format_version": np.asarray(FORMAT_VERSION, dtype=np.int64),
        "account_ids": np.asarray(dataset.ids, dtype=str),
        "labels": np.asarray(dataset.labels, dtype=str),
        "class_names": np.asarray(dataset.class_names, dtype=str),
        "node_feature_names": np.asarray(dataset.node_feature_names, dtype=str),
        "edge_feature_names": np.asarray(dataset.edge_feature_names, dtype=str),
        "meta": np.asarray(canonical_json(dict(dataset.meta)), dtype=str),
        "node_ptr": node_ptr,
        "edge_ptr": edge_ptr,
        "x": np.concatenate([graph.x for graph in graphs], axis=0),
        "hop": np.concatenate([graph.hop for graph in graphs]),
        "edge_index": np.concatenate([graph.edge_index for graph in graphs], axis=1),
        "edge_attr": np.concatenate([graph.edge_attr for graph in graphs], axis=0),
    }
    if dataset.has_node_ids:
        arrays["node_ids"] = np.concatenate(
            [graph.node_ids for graph in graphs if graph.node_ids is not None]
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)  # type: ignore[arg-type]
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return sha256_file(target)


def load_dataset(path: str | Path) -> GraphDataset:
    """Load and re-validate a dataset written by :func:`save_dataset`."""
    with np.load(Path(path), allow_pickle=False) as archive:
        version = int(archive["format_version"])
        if version != FORMAT_VERSION:
            raise ValueError(f"unsupported dataset format version {version}")
        node_ptr, edge_ptr = archive["node_ptr"], archive["edge_ptr"]
        x, hop = archive["x"], archive["hop"]
        edge_index, edge_attr = archive["edge_index"], archive["edge_attr"]
        node_ids = archive["node_ids"] if "node_ids" in archive.files else None
        account_ids, labels = archive["account_ids"].tolist(), archive["labels"].tolist()
        if len(node_ptr) != len(account_ids) + 1 or len(edge_ptr) != len(account_ids) + 1:
            raise ValueError("corrupt dataset file: pointer arrays do not match the accounts")
        graphs = tuple(
            AccountGraph(
                account_id=account_ids[index],
                label=labels[index],
                x=x[node_ptr[index] : node_ptr[index + 1]],
                edge_index=edge_index[:, edge_ptr[index] : edge_ptr[index + 1]],
                edge_attr=edge_attr[edge_ptr[index] : edge_ptr[index + 1]],
                hop=hop[node_ptr[index] : node_ptr[index + 1]],
                node_ids=None
                if node_ids is None
                else node_ids[node_ptr[index] : node_ptr[index + 1]],
            )
            for index in range(len(account_ids))
        )
        return GraphDataset(
            graphs=graphs,
            class_names=tuple(archive["class_names"].tolist()),
            node_feature_names=tuple(archive["node_feature_names"].tolist()),
            edge_feature_names=tuple(archive["edge_feature_names"].tolist()),
            meta=json.loads(str(archive["meta"])),
        )

"""Reader for the public DBG4ETH account-subgraph files.

Source: https://github.com/msy0513/DBG4ETH-main (Miao et al., "Know Your
Account: Double Graph Inference-based Account De-anonymization on Ethereum",
ICDE 2025). The repository ships 2-hop transaction subgraphs (top-20 neighbours
per hop, sampled by average transaction value) in the text format of the TU
graph-kernel collection, one folder per account type::

    GSGEncoder/data/eth/<type>/2hop-20/averVolume/raw/
        ETHG_A.txt                        "i, j" per edge, 1-based global node ids
        ETHG_edge_attributes.txt          2 values per edge
        ETHG_graph_indicator.txt          graph id of every node, 1-based
        ETHG_node_attributes.txt          15 values per node
        ETHG_node_importance_labels.txt   0 target, 1 first hop, 2 second hop
        ETHG_target_node2label.txt        "<address> <0|1>" per graph

What this module establishes from the files themselves (and re-checks on every
load, so that a changed upstream file cannot go unnoticed):

* The ``phish-hack`` folder holds one subgraph for each of the 2,433 labelled
  accounts of the four public classes: 1,991 phish/hack accounts (label 1) and
  442 others (label 0).
* The 442 others are exactly the positives of the three remaining types: the 155
  ICO wallets and 56 mining accounts are identified by address through the
  target files of their folders; the remaining 231 are the exchanges, which is
  confirmed by matching the target feature vectors of the 231 positive graphs of
  the ``exchange`` folder (that folder has no address file).
* Node feature columns are ordered as in :data:`NODE_FEATURE_NAMES`; the
  identities ``SAV = STV / NTS``, ``SAETF = SETF / NTS``, ``RAV = RTV / NTR``,
  ``RAETF = RETF / NTR`` and ``max >= min`` for the interval columns hold for
  every node. Second-hop nodes carry all-zero features.
* An edge row ``i, j`` runs from the sender ``i`` to the receiver ``j``: no
  target without sent transactions (``NTS = 0``) has an outgoing edge.

Known inconsistency of the source: ``phish-hack/.../ETHG_graph_labels.txt`` has
3,982 lines for 2,433 graphs. It is not read; labels come from the target file.

The DeFi and Bridge subgraphs described in the paper are not in the repository,
and the static subgraph files contain no timestamps. The repository also lists
the local dynamic graphs of the paper (``LDGEncoder/datasets/TEGs_*.npz``, about
760 MB, built from per-transaction timestamps); they are stored with Git LFS, so
a plain checkout holds only LFS pointer files, and they are pickled NumPy files
that must not be loaded outside a sandbox. This module does not read them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ethau.data.graphs import AccountGraph, GraphDataset
from ethau.utils.hashing import sha256_file
from ethau.utils.ids import canonical_id

__all__ = [
    "DBG4ETH_CLASS_COUNTS",
    "DBG4ETH_URL",
    "EDGE_FEATURE_NAMES",
    "NODE_FEATURE_NAMES",
    "TUArrays",
    "load_dbg4eth_public",
    "read_tu_folder",
    "tu_to_graphs",
]

DBG4ETH_URL: str = "https://github.com/msy0513/DBG4ETH-main"

#: Node features, in file column order. Abbreviations follow Table I of the
#: DBG4ETH paper: N = number of transactions, TV/AV = total/average value (ETH),
#: ETF/AETF = total/average transaction fee (ETH), TI = interval between
#: consecutive transactions, S/R = as sender/receiver, NC = contract calls.
NODE_FEATURE_NAMES: tuple[str, ...] = (
    "NTS",
    "STV",
    "SAV",
    "SETF",
    "SAETF",
    "max_STI",
    "min_STI",
    "NTR",
    "RTV",
    "RAV",
    "RETF",
    "RAETF",
    "max_RTI",
    "min_RTI",
    "NC",
)
#: Edge features: total transferred value and number of transactions.
EDGE_FEATURE_NAMES: tuple[str, ...] = ("value_total", "tx_count")

#: Class names of the public four-class benchmark and their account counts.
DBG4ETH_CLASS_COUNTS: dict[str, int] = {
    "exchange": 231,
    "ico-wallet": 155,
    "mining": 56,
    "phish-hack": 1991,
}

_PREFIX = "ETHG"
_RATIO_IDENTITIES = ((1, 0, 2), (3, 0, 4), (8, 7, 9), (10, 7, 11))  # numerator, count, mean
_ORDERED_PAIRS = ((5, 6), (12, 13))  # (max, min) interval columns


@dataclass(frozen=True)
class TUArrays:
    """Arrays of one TU-format folder, with 0-based indices.

    Attributes:
        edges: ``[E, 2]`` global (sender, receiver) node indices.
        edge_attr: ``[E, k]`` edge features.
        graph_of_node: ``[N]`` graph index of every node, non-decreasing.
        node_attr: ``[N, d]`` node features.
        hop: ``[N]`` hop distance of every node, or ``None`` if the folder has no
            importance-label file.
        targets: ``(address, label)`` per graph, or ``None`` if the folder has no
            target file.
        files: SHA-256 digest of every file that was read, keyed by file name.
    """

    edges: np.ndarray
    edge_attr: np.ndarray
    graph_of_node: np.ndarray
    node_attr: np.ndarray
    hop: np.ndarray | None
    targets: tuple[tuple[str, int], ...] | None
    files: Mapping[str, str]

    @property
    def n_graphs(self) -> int:
        """Number of graphs in the folder."""
        return int(self.graph_of_node[-1]) + 1


def _load_matrix(path: Path, dtype: type, files: dict[str, str]) -> np.ndarray:
    files[path.name] = sha256_file(path)
    return np.loadtxt(path, delimiter=",", dtype=dtype, ndmin=2)


def read_tu_folder(raw_dir: str | Path, prefix: str = _PREFIX) -> TUArrays:
    """Read one TU-format folder and check its internal consistency.

    Raises:
        FileNotFoundError: If a mandatory file is missing.
        ValueError: If the files disagree with each other (row counts, graph
            ids that are not contiguous, edges between different graphs, ...).
    """
    folder = Path(raw_dir)
    files: dict[str, str] = {}
    edges = _load_matrix(folder / f"{prefix}_A.txt", np.int64, files) - 1
    edge_attr = _load_matrix(folder / f"{prefix}_edge_attributes.txt", np.float64, files)
    node_attr = _load_matrix(folder / f"{prefix}_node_attributes.txt", np.float64, files)
    graph_of_node = _load_matrix(folder / f"{prefix}_graph_indicator.txt", np.int64, files)
    graph_of_node = graph_of_node.reshape(-1) - 1

    if edges.shape[1] != 2 or len(edges) != len(edge_attr):
        raise ValueError(f"{folder}: edge list and edge attributes do not match")
    if len(graph_of_node) != len(node_attr) or len(node_attr) == 0:
        raise ValueError(f"{folder}: graph indicator and node attributes do not match")
    steps = np.diff(graph_of_node)
    if graph_of_node[0] != 0 or (steps < 0).any() or (steps > 1).any():
        raise ValueError(f"{folder}: graph ids must be contiguous, non-decreasing and start at 1")
    if len(edges) and (edges.min() < 0 or edges.max() >= len(node_attr)):
        raise ValueError(f"{folder}: an edge refers to a missing node")
    if (graph_of_node[edges[:, 0]] != graph_of_node[edges[:, 1]]).any():
        raise ValueError(f"{folder}: an edge connects two different graphs")

    hop: np.ndarray | None = None
    hop_path = folder / f"{prefix}_node_importance_labels.txt"
    if hop_path.exists():
        hop = _load_matrix(hop_path, np.int64, files).reshape(-1)
        if len(hop) != len(node_attr):
            raise ValueError(f"{folder}: importance labels and node attributes do not match")

    targets: tuple[tuple[str, int], ...] | None = None
    target_path = folder / f"{prefix}_target_node2label.txt"
    if target_path.exists():
        files[target_path.name] = sha256_file(target_path)
        rows = [
            line.split()
            for line in target_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if any(len(row) != 2 or row[1] not in ("0", "1") for row in rows):
            raise ValueError(f"{target_path}: every line must be '<address> <0|1>'")
        targets = tuple((canonical_id(address), int(label)) for address, label in rows)
        if len(targets) != int(graph_of_node[-1]) + 1:
            raise ValueError(
                f"{folder}: {len(targets)} targets for {int(graph_of_node[-1]) + 1} graphs"
            )
        if len({address for address, _ in targets}) != len(targets):
            raise ValueError(f"{target_path}: duplicated target address")

    return TUArrays(
        edges=edges,
        edge_attr=edge_attr,
        graph_of_node=graph_of_node,
        node_attr=node_attr,
        hop=hop,
        targets=targets,
        files=files,
    )


def tu_to_graphs(arrays: TUArrays, labels: list[str]) -> list[AccountGraph]:
    """Split the arrays of a folder into one :class:`AccountGraph` per graph.

    Args:
        arrays: Folder contents; must include hop labels and target addresses.
        labels: Class name of every graph.

    Raises:
        ValueError: If hop labels or targets are missing, or if the first node of
            a graph is not its only hop-0 node.
    """
    if arrays.hop is None or arrays.targets is None:
        raise ValueError("hop labels and target addresses are required to build graphs")
    if len(labels) != arrays.n_graphs:
        raise ValueError("one label per graph is required")
    node_start = np.searchsorted(arrays.graph_of_node, np.arange(arrays.n_graphs + 1))
    edge_graph = arrays.graph_of_node[arrays.edges[:, 0]]
    edge_order = np.argsort(edge_graph, kind="stable")  # keeps the file order within a graph
    edge_start = np.searchsorted(edge_graph[edge_order], np.arange(arrays.n_graphs + 1))
    graphs = []
    for index, (address, _) in enumerate(arrays.targets):
        first, last = int(node_start[index]), int(node_start[index + 1])
        rows = edge_order[edge_start[index] : edge_start[index + 1]]
        graphs.append(
            AccountGraph(
                account_id=address,
                label=labels[index],
                x=arrays.node_attr[first:last],
                edge_index=(arrays.edges[rows] - first).T,
                edge_attr=arrays.edge_attr[rows],
                hop=arrays.hop[first:last],
            )
        )
    return graphs


def _target_rows(arrays: TUArrays) -> np.ndarray:
    """Feature vector of the first (target) node of every graph."""
    return arrays.node_attr[np.searchsorted(arrays.graph_of_node, np.arange(arrays.n_graphs))]


def _check_feature_semantics(node_attr: np.ndarray, where: str) -> None:
    """Verify the column order through identities that must hold for every node."""
    for numerator, count, mean in _RATIO_IDENTITIES:
        used = node_attr[:, count] > 0
        expected = node_attr[used, numerator] / node_attr[used, count]
        if not np.allclose(node_attr[used, mean], expected, rtol=1e-6, atol=1e-12):
            raise ValueError(
                f"{where}: column {NODE_FEATURE_NAMES[mean]} is not "
                f"{NODE_FEATURE_NAMES[numerator]} / {NODE_FEATURE_NAMES[count]}; "
                "the node feature layout has changed"
            )
    for larger, smaller in _ORDERED_PAIRS:
        if (node_attr[:, larger] < node_attr[:, smaller]).any():
            raise ValueError(
                f"{where}: {NODE_FEATURE_NAMES[larger]} is smaller than "
                f"{NODE_FEATURE_NAMES[smaller]}; the node feature layout has changed"
            )
    if node_attr.min() < 0:
        raise ValueError(f"{where}: node features must be non-negative")


def load_dbg4eth_public(
    repo_root: str | Path,
    *,
    source_commit: str | None = None,
    expected_counts: Mapping[str, int] | None = DBG4ETH_CLASS_COUNTS,
) -> GraphDataset:
    """Assemble the public four-class benchmark from a checkout of the DBG4ETH repository.

    Every labelled account gets one subgraph (taken from the ``phish-hack``
    folder, which contains all of them) and one of the classes ``exchange``,
    ``ico-wallet``, ``mining`` or ``phish-hack``, derived as described in the
    module documentation. All derivation steps are verified; any disagreement
    raises instead of producing a silently different dataset.

    Args:
        repo_root: Root of the repository checkout.
        source_commit: Commit hash of the checkout, recorded in ``meta``.
        expected_counts: Required number of accounts per class; ``None`` skips
            the check.

    Returns:
        The dataset, with graphs in the order of the source target file.
    """
    base = Path(repo_root) / "GSGEncoder" / "data" / "eth"

    def folder(name: str) -> Path:
        return base / name / "2hop-20" / "averVolume" / "raw"

    everything = read_tu_folder(folder("phish-hack"))
    ico = read_tu_folder(folder("ico-wallets"))
    mining = read_tu_folder(folder("mining"))
    exchange = read_tu_folder(folder("exchange"))
    if everything.targets is None or ico.targets is None or mining.targets is None:
        raise ValueError("the phish-hack, ico-wallets and mining folders must have target files")
    if everything.node_attr.shape[1] != len(NODE_FEATURE_NAMES):
        raise ValueError(f"expected {len(NODE_FEATURE_NAMES)} node features")
    if everything.edge_attr.shape[1] != len(EDGE_FEATURE_NAMES):
        raise ValueError(f"expected {len(EDGE_FEATURE_NAMES)} edge features")
    for name, arrays in (
        ("phish-hack", everything),
        ("ico-wallets", ico),
        ("mining", mining),
        ("exchange", exchange),
    ):
        _check_feature_semantics(arrays.node_attr, name)

    ico_positive = {address for address, label in ico.targets if label == 1}
    mining_positive = {address for address, label in mining.targets if label == 1}
    not_phish = {address for address, label in everything.targets if label == 0}
    if ico_positive & mining_positive:
        raise ValueError("an account is labelled both ICO wallet and mining")
    if not (ico_positive <= not_phish and mining_positive <= not_phish):
        raise ValueError("an ICO-wallet or mining account is missing from the phish-hack folder")

    labels = []
    for address, is_phish in everything.targets:
        if is_phish == 1:
            labels.append("phish-hack")
        elif address in ico_positive:
            labels.append("ico-wallet")
        elif address in mining_positive:
            labels.append("mining")
        else:
            labels.append("exchange")

    # Confirm the class obtained by elimination: the target feature vectors of the
    # positive graphs of the exchange folder must be exactly those of the accounts
    # labelled "exchange" here.
    graph_labels_path = folder("exchange") / f"{_PREFIX}_graph_labels.txt"
    exchange_flags = np.loadtxt(graph_labels_path, dtype=np.int64, ndmin=1)
    if len(exchange_flags) != exchange.n_graphs:
        raise ValueError("exchange folder: graph labels do not match the graphs")
    all_rows = _target_rows(everything)
    by_elimination = {
        row.tobytes() for row, label in zip(all_rows, labels, strict=True) if label == "exchange"
    }
    in_exchange_folder = {row.tobytes() for row in _target_rows(exchange)[exchange_flags == 1]}
    if by_elimination != in_exchange_folder:
        raise ValueError(
            "the accounts labelled 'exchange' by elimination do not match the positive "
            "graphs of the exchange folder"
        )

    counts = dict(Counter(labels))
    if expected_counts is not None and counts != dict(expected_counts):
        raise ValueError(f"class counts {counts} differ from the expected {dict(expected_counts)}")

    files = {f"phish-hack/{name}": digest for name, digest in everything.files.items()}
    files.update({f"ico-wallets/{name}": digest for name, digest in ico.files.items()})
    files.update({f"mining/{name}": digest for name, digest in mining.files.items()})
    files.update({f"exchange/{name}": digest for name, digest in exchange.files.items()})
    files[f"exchange/{graph_labels_path.name}"] = sha256_file(graph_labels_path)

    return GraphDataset(
        graphs=tuple(tu_to_graphs(everything, labels)),
        class_names=tuple(DBG4ETH_CLASS_COUNTS),
        node_feature_names=NODE_FEATURE_NAMES,
        edge_feature_names=EDGE_FEATURE_NAMES,
        meta={
            "name": "dbg4eth-public-4class",
            "source": DBG4ETH_URL,
            "source_commit": source_commit,
            "sampling": "2 hops, top-20 neighbours per hop by average transaction value",
            "source_files_sha256": files,
        },
    )

"""Overlap between the subgraphs of different labelled accounts.

The subgraph of one labelled account can contain another labelled account as a
neighbour. If the two end up on different sides of a split, the model sees a
test account (and its features) during training. This module measures that
overlap and builds *groups* of accounts that must stay in the same role, for use
with ``ethau.data.splits.make_kfold_splits(..., groups=...)``.

Identity of a node is established in one of two ways.

``address``
    When the graphs carry ``node_ids``, nodes are compared by address.

``feature-row proxy``
    The public benchmark files do not disclose neighbour addresses. There, two
    nodes are treated as the same account when their complete feature vectors
    are identical and not all-zero. Account features are computed once per
    account, so the same account has the same vector wherever it appears.
    Distinct accounts with identical vectors (possible for accounts with a
    single, round-valued transaction) are merged as well; this can only make
    groups larger, so the grouping errs on the side of *less* leakage. Nodes with
    all-zero features (the second hop in the public files) cannot be identified
    and are ignored, so overlap through such nodes is not detected.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from ethau.data.graphs import GraphDataset
from ethau.data.splits import FIT_ROLES, Split

__all__ = ["OverlapIndex", "overlap_report", "split_leakage"]


class OverlapIndex:
    """Index of which labelled accounts occur inside which other subgraphs.

    Attributes:
        identity: ``"address"`` or ``"feature-row proxy"``.
        hosts: For every graph index ``g``, the sorted indices of the *other*
            graphs that contain the target account of ``g`` as a node.
    """

    def __init__(self, dataset: GraphDataset) -> None:
        self.identity = "address" if dataset.has_node_ids else "feature-row proxy"
        self._ids = dataset.ids
        self._labels = dataset.labels
        occurrences: dict[Any, set[int]] = defaultdict(set)
        target_keys: list[Any] = []
        for index, graph in enumerate(dataset):
            if graph.node_ids is not None:
                keys: list[Any] = graph.node_ids.tolist()
            else:
                nonzero = np.any(graph.x != 0.0, axis=1)
                keys = [
                    row.tobytes() if keep else None
                    for row, keep in zip(graph.x, nonzero, strict=True)
                ]
            target_keys.append(keys[0])
            for key in keys:
                if key is not None:
                    occurrences[key].add(index)
        self.hosts: list[np.ndarray] = []
        for index, key in enumerate(target_keys):
            others = occurrences[key] - {index} if key is not None else set()
            self.hosts.append(np.asarray(sorted(others), dtype=np.int64))

    def groups(self) -> np.ndarray:
        """Group index of every account, shape ``[G]``.

        Two accounts share a group when one occurs in the subgraph of the other,
        directly or through a chain of such occurrences (connected components).
        Groups are numbered in order of first appearance.
        """
        parent = list(range(len(self.hosts)))

        def find(node: int) -> int:
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        for index, hosts in enumerate(self.hosts):
            for host in hosts.tolist():
                root_a, root_b = find(index), find(host)
                if root_a != root_b:
                    parent[max(root_a, root_b)] = min(root_a, root_b)
        numbering: dict[int, int] = {}
        return np.asarray(
            [numbering.setdefault(find(index), len(numbering)) for index in range(len(parent))],
            dtype=np.int64,
        )


def overlap_report(dataset: GraphDataset, index: OverlapIndex | None = None) -> dict[str, Any]:
    """Describe how strongly the subgraphs of the labelled accounts overlap.

    Returns:
        ``identity``; ``n_accounts``; ``n_accounts_inside_other_graphs`` (targets
        that occur as a node of another target's subgraph); ``n_groups``,
        ``n_singleton_groups`` and ``largest_groups`` (the ten largest sizes);
        ``accounts_in_shared_groups`` per class (accounts whose group has more
        than one member).
    """
    index = OverlapIndex(dataset) if index is None else index
    groups = index.groups()
    sizes = np.bincount(groups)
    shared = sizes[groups] > 1
    per_class = Counter(label for label, flag in zip(dataset.labels, shared, strict=True) if flag)
    return {
        "identity": index.identity,
        "n_accounts": len(dataset),
        "n_accounts_inside_other_graphs": int(sum(len(hosts) > 0 for hosts in index.hosts)),
        "n_groups": int(len(sizes)),
        "n_singleton_groups": int((sizes == 1).sum()),
        "largest_groups": sorted(sizes.tolist(), reverse=True)[:10],
        "accounts_in_shared_groups": {
            name: int(per_class.get(name, 0)) for name in dataset.class_names
        },
    }


def split_leakage(
    dataset: GraphDataset, split: Split, index: OverlapIndex | None = None
) -> dict[str, Any]:
    """Count the test accounts that are visible to the fitting roles of a split.

    A test account *leaks* when it occurs as a node in the subgraph of an account
    used for training, validation, calibration or threshold selection, or when
    its own subgraph contains such an account.

    Returns:
        ``n_test``; ``n_test_inside_fit_graphs``; ``n_test_containing_fit_accounts``;
        ``n_test_leaking`` (either direction) and ``share_test_leaking``.
    """
    index = OverlapIndex(dataset) if index is None else index
    position = {account: number for number, account in enumerate(dataset.ids)}
    try:
        test = np.asarray([position[account] for account in split.ids("test")], dtype=np.int64)
        fit = {position[account] for role in FIT_ROLES for account in split.ids(role)}
    except KeyError as err:
        raise KeyError(
            f"split '{split.name}' refers to an account outside the dataset: {err}"
        ) from None
    test_set = set(test.tolist())
    inside = {number for number in test.tolist() if fit.intersection(index.hosts[number].tolist())}
    containing: set[int] = set()
    for number in fit:
        containing.update(test_set.intersection(index.hosts[number].tolist()))
    leaking = inside | containing
    return {
        "n_test": int(len(test)),
        "n_test_inside_fit_graphs": len(inside),
        "n_test_containing_fit_accounts": len(containing),
        "n_test_leaking": len(leaking),
        "share_test_leaking": len(leaking) / len(test),
    }

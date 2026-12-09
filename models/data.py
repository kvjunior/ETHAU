"""Conversion of account subgraphs to tensors.

Three steps turn an :class:`~ethau.data.graphs.AccountGraph` into model input.

1. *Symmetric log transform.* Transaction counts, values and intervals span many
   orders of magnitude; ``sign(v) * log(1 + |v|)`` compresses them.
2. *Standardisation* with a mean and standard deviation that are computed on the
   **training accounts of the split only** (:meth:`FeatureScaler.fit`), so no
   statistic of validation, calibration, threshold or test accounts enters the
   model. Nodes whose features are all zero (accounts for which the source
   provides no features) stay exactly zero and are excluded from the statistics.
3. *Reverse edges.* Each directed edge (sender, receiver) is duplicated in the
   opposite direction and a flag is appended to its features, so that information
   can flow against the direction of payment without losing the direction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from ethau.data.graphs import AccountGraph
from ethau.predictions import OOD_LABEL

__all__ = ["FeatureScaler", "make_loader", "symlog", "to_data"]

_MIN_STD = 1e-8


def symlog(values: np.ndarray) -> np.ndarray:
    """Symmetric log transform ``sign(v) * log(1 + |v|)``."""
    return np.sign(values) * np.log1p(np.abs(values))


@dataclass(frozen=True)
class FeatureScaler:
    """Mean and standard deviation of the log-transformed features of the training accounts.

    Attributes:
        node_mean, node_std: Shape ``[d]``.
        edge_mean, edge_std: Shape ``[k]``.
    """

    node_mean: np.ndarray
    node_std: np.ndarray
    edge_mean: np.ndarray
    edge_std: np.ndarray

    @classmethod
    def fit(cls, graphs: Sequence[AccountGraph]) -> FeatureScaler:
        """Compute the statistics from ``graphs`` (the training accounts).

        Constant features get a standard deviation of one, so they are centred
        but not rescaled.
        """
        if not graphs:
            raise ValueError("at least one graph is required to fit the scaler")
        nodes = np.concatenate([graph.x for graph in graphs], axis=0)
        nodes = symlog(nodes[np.any(nodes != 0.0, axis=1)])
        if len(nodes) == 0:
            raise ValueError("the training graphs contain no node with features")
        edge_dim = graphs[0].edge_attr.shape[1]
        edges = symlog(np.concatenate([graph.edge_attr for graph in graphs], axis=0))
        node_std = nodes.std(axis=0)
        edge_mean = edges.mean(axis=0) if len(edges) else np.zeros(edge_dim)
        edge_std = edges.std(axis=0) if len(edges) else np.ones(edge_dim)
        return cls(
            node_mean=nodes.mean(axis=0),
            node_std=np.where(node_std < _MIN_STD, 1.0, node_std),
            edge_mean=edge_mean,
            edge_std=np.where(edge_std < _MIN_STD, 1.0, edge_std),
        )

    def transform_nodes(self, x: np.ndarray) -> np.ndarray:
        """Scale node features; all-zero rows stay zero."""
        scaled = (symlog(x) - self.node_mean) / self.node_std
        scaled[~np.any(x != 0.0, axis=1)] = 0.0
        return np.asarray(scaled)

    def transform_edges(self, edge_attr: np.ndarray) -> np.ndarray:
        """Scale edge features."""
        return np.asarray((symlog(edge_attr) - self.edge_mean) / self.edge_std)

    def to_dict(self) -> dict[str, list[float]]:
        """Return the statistics as lists, for storage with a checkpoint."""
        return {
            "node_mean": self.node_mean.tolist(),
            "node_std": self.node_std.tolist(),
            "edge_mean": self.edge_mean.tolist(),
            "edge_std": self.edge_std.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FeatureScaler:
        """Rebuild a scaler from :meth:`to_dict` output."""
        return cls(
            **{
                key: np.asarray(data[key], dtype=np.float64)
                for key in ("node_mean", "node_std", "edge_mean", "edge_std")
            }
        )


def to_data(graph: AccountGraph, scaler: FeatureScaler, class_index: Mapping[str, int]) -> Data:
    """Convert one subgraph to a PyTorch Geometric ``Data`` object.

    The result has ``x`` ``[n, d]``, ``edge_index`` ``[2, 2e]`` (original edges
    followed by their reverses), ``edge_attr`` ``[2e, k + 1]`` (scaled features
    plus the reverse flag), ``hop`` ``[n]`` and ``y`` ``[1]``. Node 0 is the
    target. A class that is not in ``class_index`` (a class withheld from
    training) gets the label :data:`~ethau.predictions.OOD_LABEL`.
    """
    forward = graph.edge_index
    edge_attr = scaler.transform_edges(graph.edge_attr)
    flag = np.concatenate([np.zeros(graph.n_edges), np.ones(graph.n_edges)])[:, None]
    return Data(
        x=torch.from_numpy(scaler.transform_nodes(graph.x)).float(),
        edge_index=torch.from_numpy(np.concatenate([forward, forward[::-1]], axis=1)).long(),
        edge_attr=torch.from_numpy(
            np.concatenate([np.concatenate([edge_attr, edge_attr]), flag], axis=1)
        ).float(),
        hop=torch.from_numpy(graph.hop.astype(np.int64)),
        y=torch.tensor([class_index.get(graph.label, OOD_LABEL)], dtype=torch.long),
        num_nodes=graph.n_nodes,
    )


def make_loader(
    graphs: Sequence[AccountGraph],
    scaler: FeatureScaler,
    class_index: Mapping[str, int],
    batch_size: int,
    *,
    shuffle: bool = False,
    seed: int = 0,
) -> DataLoader:
    """Build a loader over ``graphs``.

    Without shuffling the batches follow the order of ``graphs``, so predictions
    can be matched to accounts by position. With shuffling the order is drawn
    from a generator seeded with ``seed`` and is reproducible.
    """
    data = [to_data(graph, scaler, class_index) for graph in graphs]
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, generator=generator)

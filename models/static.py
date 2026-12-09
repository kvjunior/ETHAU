"""Static-graph account classifier with controllable inference-time randomness.

Architecture::

    node features --linear--> + hop embedding --> [graph layer + residual + LayerNorm] x L
    read-out: target node representation (optionally with the mean over all nodes)
    --> MLP --> linear or Bayesian linear --> class logits

The model has four independent sources of randomness (see
:data:`ethau.config.MC_SOURCES`). All of them are active during training, where
they act as regularisers. At inference each can be switched on separately with
:meth:`EthauStatic.set_mc_sources`, which makes it possible to measure which
source the epistemic uncertainty comes from: read-out noise only, noise inside
message passing (edges, attention), or the weights of the last layer.

Layer normalisation is used throughout, so no statistic depends on the
composition of a batch and predictions for an account are the same whatever
other accounts are evaluated with it.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch_geometric.data import Batch
from torch_geometric.nn import GATConv, GATv2Conv, GCNConv, SAGEConv, global_mean_pool
from torch_geometric.utils import dropout_edge

from ethau.config import ATTENTION_CONVS, MC_SOURCES, ModelConfig
from ethau.models.layers import BayesianLinear

__all__ = ["MAX_HOP", "EthauStatic", "make_conv"]

#: Largest hop distance with its own embedding; farther nodes share it.
MAX_HOP: int = 2


def make_conv(config: ModelConfig, edge_dim: int) -> nn.Module:
    """Build one message-passing layer mapping ``hidden_dim`` to ``hidden_dim`` features."""
    hidden = config.hidden_dim
    if config.conv in ATTENTION_CONVS:
        layer = GATv2Conv if config.conv == "gatv2" else GATConv
        return layer(
            hidden,
            hidden // config.heads,
            heads=config.heads,
            edge_dim=edge_dim if config.use_edge_features else None,
            dropout=config.p_attention,
            add_self_loops=True,
        )
    if config.conv == "gcn":
        return GCNConv(hidden, hidden, add_self_loops=True)
    return SAGEConv(hidden, hidden, aggr="mean")


class EthauStatic(nn.Module):
    """Graph attention classifier for account subgraphs.

    Args:
        node_dim: Number of node features.
        edge_dim: Number of edge features as produced by
            :func:`ethau.models.data.to_data` (scaled features plus reverse flag).
        n_classes: Number of output classes.
        config: Architecture settings.
    """

    def __init__(self, node_dim: int, edge_dim: int, n_classes: int, config: ModelConfig) -> None:
        super().__init__()
        if node_dim < 1 or edge_dim < 1 or n_classes < 2:
            raise ValueError("node_dim, edge_dim must be positive and n_classes at least 2")
        self.config = config
        hidden = config.hidden_dim
        self.node_in = nn.Linear(node_dim, hidden)
        self.hop_embedding = nn.Embedding(MAX_HOP + 1, hidden)
        self.convs = nn.ModuleList(make_conv(config, edge_dim) for _ in range(config.n_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(config.n_layers))
        readout_dim = hidden * (2 if config.readout == "target+mean" else 1)
        self.readout = nn.Sequential(
            nn.Linear(readout_dim, hidden), nn.LayerNorm(hidden), nn.GELU()
        )
        self.head: nn.Module
        if config.head == "bayes":
            self.head = BayesianLinear(
                hidden, n_classes, config.prior_pi, config.prior_sigma1, config.prior_sigma2
            )
        else:
            self.head = nn.Linear(hidden, n_classes)
        self._mc_sources: frozenset[str] = frozenset()

    # -- control of randomness --------------------------------------------- #

    @property
    def mc_sources(self) -> frozenset[str]:
        """Sources of randomness that stay active in evaluation mode."""
        return self._mc_sources

    def set_mc_sources(self, sources: Iterable[str]) -> None:
        """Choose the sources of randomness that stay active in evaluation mode.

        An empty collection makes evaluation deterministic.

        Raises:
            ValueError: If a source is unknown or cannot produce randomness with
                this architecture (rate 0, no graph layer, or no Bayesian head).
        """
        chosen = frozenset(sources)
        unknown = chosen - set(MC_SOURCES)
        if unknown:
            raise ValueError(f"unknown sources {sorted(unknown)}; choose from {MC_SOURCES}")
        rates = {
            "hidden": self.config.p_hidden,
            "edge": self.config.p_edge if self.convs else 0.0,
            "attention": (
                self.config.p_attention
                if self.convs and self.config.conv in ATTENTION_CONVS
                else 0.0
            ),
            "weights": 1.0 if isinstance(self.head, BayesianLinear) else 0.0,
        }
        idle = sorted(source for source in chosen if rates[source] == 0.0)
        if idle:
            raise ValueError(f"sources {idle} are inactive in this model configuration")
        self._mc_sources = chosen
        self._sync_attention_dropout()

    def train(self, mode: bool = True) -> EthauStatic:
        """Set training mode, keeping attention dropout consistent with the active sources."""
        super().train(mode)
        self._sync_attention_dropout()
        return self

    def _sync_attention_dropout(self) -> None:
        # The attention layers apply attention dropout when their own ``training``
        # flag is set and have no other behaviour that depends on it. GCN and
        # SAGE layers do not depend on the flag at all.
        for conv in self.convs:
            nn.Module.train(conv, self._active("attention"))

    def _active(self, source: str) -> bool:
        return self.training or source in self._mc_sources

    def _dropout(self, values: Tensor) -> Tensor:
        return functional.dropout(values, self.config.p_hidden, training=self._active("hidden"))

    # -- computation -------------------------------------------------------- #

    def embed(self, batch: Batch) -> Tensor:
        """Return the account representations, shape ``[batch size, hidden_dim]``."""
        hidden = self.node_in(batch.x) + self.hop_embedding(batch.hop.clamp(max=MAX_HOP))
        hidden = self._dropout(hidden)
        edge_index, edge_attr = batch.edge_index, batch.edge_attr
        if self.convs and self.config.p_edge > 0.0 and self._active("edge"):
            edge_index, kept = dropout_edge(edge_index, p=self.config.p_edge, training=True)
            edge_attr = edge_attr[kept]
        for conv, norm in zip(self.convs, self.norms, strict=True):
            if self.config.use_edge_features:
                update = conv(hidden, edge_index, edge_attr)
            else:
                update = conv(hidden, edge_index)
            update = functional.gelu(update)
            hidden = norm(hidden + self._dropout(update))
        account = hidden[batch.ptr[:-1]]  # node 0 of every graph is the target
        if self.config.readout == "target+mean":
            account = torch.cat([account, global_mean_pool(hidden, batch.batch)], dim=-1)
        return self._dropout(self.readout(account))

    def forward(self, batch: Batch) -> Tensor:
        """Return class logits, shape ``[batch size, n_classes]``."""
        embedding = self.embed(batch)
        if isinstance(self.head, BayesianLinear):
            return self.head(embedding, sample=self._active("weights"))
        return self.head(embedding)

    def kl(self) -> Tensor:
        """KL estimate of the Bayesian head from the latest forward pass (zero otherwise)."""
        if isinstance(self.head, BayesianLinear):
            return self.head.kl
        return torch.zeros((), device=self.node_in.weight.device)

    def n_parameters(self) -> int:
        """Number of trainable parameters."""
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

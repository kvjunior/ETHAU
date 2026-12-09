"""Run configuration.

A run is described by three small, flat records. They are plain dataclasses so
that a configuration can be written as YAML, hashed, stored with every result
and compared between runs. Unknown keys are rejected: a misspelt option must not
silently fall back to its default.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from ethau.utils.hashing import sha256_json

__all__ = [
    "ATTENTION_CONVS",
    "CONVS",
    "MC_SOURCES",
    "MCConfig",
    "ModelConfig",
    "RunConfig",
    "TrainConfig",
    "load_config",
]

#: Message-passing operators. ``gatv2`` (Brody et al., ICLR 2022) is the ETHAU
#: default; ``gat`` (Velickovic et al., ICLR 2018), ``gcn`` (Kipf and Welling,
#: ICLR 2017) and ``sage`` (Hamilton et al., NeurIPS 2017, mean aggregator) are
#: the classic baselines. All four are used inside the same encoder (hop
#: embedding, residual connections, layer normalisation, read-out), so a
#: comparison between them isolates the operator.
CONVS: tuple[str, ...] = ("gatv2", "gat", "gcn", "sage")
#: Operators with attention coefficients (and hence attention dropout and edge features).
ATTENTION_CONVS: tuple[str, ...] = ("gatv2", "gat")

#: Sources of randomness that can be kept active at inference (Monte Carlo passes).
#: ``hidden``    dropout on node representations and in the read-out network
#: ``edge``      random removal of edges (DropEdge)
#: ``attention`` dropout on the attention coefficients of the graph layers
#: ``weights``   sampling of the Bayesian last-layer weights
MC_SOURCES: tuple[str, ...] = ("hidden", "edge", "attention", "weights")


def _check_probability(name: str, value: float) -> None:
    if not 0.0 <= value < 1.0:
        raise ValueError(f"{name} must be in [0, 1), got {value}")


@dataclass(frozen=True)
class ModelConfig:
    """Architecture of the static graph model.

    Attributes:
        conv: Message-passing operator, one of :data:`CONVS`.
        hidden_dim: Width of the node representations; divisible by ``heads``.
        n_layers: Number of graph layers. With 0 layers and the ``"target"``
            read-out the model is an MLP on the target account's own features;
            with ``"target+mean"`` it also sees the mean of all node features of
            the subgraph, without any message passing.
        heads: Attention heads per layer (attention operators only).
        readout: ``"target"`` uses the target node only; ``"target+mean"`` also
            appends the mean over all nodes of the subgraph.
        use_edge_features: Whether attention is conditioned on edge features
            (attention operators only).
        p_hidden: Dropout rate on node representations and in the read-out.
        p_edge: Probability of removing each edge (DropEdge).
        p_attention: Dropout rate on attention coefficients.
        head: ``"linear"`` or ``"bayes"`` (mean-field Gaussian weights with a
            scale-mixture prior, trained by variational inference).
        prior_pi, prior_sigma1, prior_sigma2: Scale-mixture prior of the
            Bayesian head: ``pi N(0, sigma1^2) + (1 - pi) N(0, sigma2^2)``.
    """

    conv: str = "gatv2"
    hidden_dim: int = 64
    n_layers: int = 2
    heads: int = 4
    readout: str = "target+mean"
    use_edge_features: bool = True
    p_hidden: float = 0.2
    p_edge: float = 0.1
    p_attention: float = 0.1
    head: str = "bayes"
    prior_pi: float = 0.5
    prior_sigma1: float = 1.0
    prior_sigma2: float = 0.1

    def __post_init__(self) -> None:
        if self.hidden_dim < 1 or self.heads < 1 or self.hidden_dim % self.heads:
            raise ValueError("hidden_dim must be a positive multiple of heads")
        if self.n_layers < 0:
            raise ValueError("n_layers must be non-negative")
        if self.conv not in CONVS:
            raise ValueError(f"unknown conv '{self.conv}'; choose from {CONVS}")
        if self.use_edge_features and self.conv not in ATTENTION_CONVS:
            raise ValueError(f"the '{self.conv}' operator cannot use edge features")
        if self.readout not in ("target", "target+mean"):
            raise ValueError(f"unknown readout '{self.readout}'")
        if self.head not in ("linear", "bayes"):
            raise ValueError(f"unknown head '{self.head}'")
        for name in ("p_hidden", "p_edge", "p_attention"):
            _check_probability(name, getattr(self, name))
        if not 0.0 < self.prior_pi <= 1.0 or self.prior_sigma1 <= 0 or self.prior_sigma2 <= 0:
            raise ValueError("invalid scale-mixture prior")


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings.

    Attributes:
        max_epochs: Upper limit on the number of epochs.
        patience: Epochs without improvement of the validation macro-F1 before
            training stops; the best epoch's weights are kept.
        batch_size: Accounts per mini-batch.
        learning_rate, weight_decay: AdamW settings.
        grad_clip: Maximum gradient norm (0 disables clipping).
        class_weighting: ``"balanced"`` weights the loss of each class by the
            inverse of its training frequency; ``"none"`` uses plain
            cross-entropy.
        kl_weight: Multiplier of the KL term of the Bayesian head. The KL term is
            always divided by the number of training accounts, so that 1.0 gives
            the evidence lower bound; values below 1 temper the prior.
    """

    max_epochs: int = 200
    patience: int = 30
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 5e-4
    grad_clip: float = 1.0
    class_weighting: str = "balanced"
    kl_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.max_epochs < 1 or self.patience < 1 or self.batch_size < 1:
            raise ValueError("max_epochs, patience and batch_size must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.grad_clip < 0:
            raise ValueError("invalid optimiser settings")
        if self.class_weighting not in ("balanced", "none"):
            raise ValueError(f"unknown class_weighting '{self.class_weighting}'")
        if self.kl_weight < 0:
            raise ValueError("kl_weight must be non-negative")


@dataclass(frozen=True)
class MCConfig:
    """Stochastic inference settings.

    Attributes:
        n_passes: Number of forward passes ``S`` per account. With no active
            source the model is deterministic and one pass is stored.
        sources: Sources of randomness kept active at inference; a subset of
            :data:`MC_SOURCES`.
    """

    n_passes: int = 30
    sources: tuple[str, ...] = ("hidden", "edge", "attention", "weights")

    def __post_init__(self) -> None:
        object.__setattr__(self, "sources", tuple(self.sources))
        if self.n_passes < 1:
            raise ValueError("n_passes must be positive")
        unknown = [source for source in self.sources if source not in MC_SOURCES]
        if unknown or len(set(self.sources)) != len(self.sources):
            raise ValueError(
                f"sources must be distinct members of {MC_SOURCES}, got {self.sources}"
            )


@dataclass(frozen=True)
class RunConfig:
    """Complete configuration of one experiment."""

    experiment: str = "ethau_static"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    mc: MCConfig = field(default_factory=MCConfig)

    def __post_init__(self) -> None:
        if not self.experiment:
            raise ValueError("experiment must be non-empty")
        if "weights" in self.mc.sources and self.model.head != "bayes":
            raise ValueError("the 'weights' source needs the Bayesian head")
        idle = {
            "hidden": self.model.p_hidden,
            "edge": self.model.p_edge,
            "attention": self.model.p_attention,
        }
        for source, rate in idle.items():
            if source in self.mc.sources and rate == 0.0:
                raise ValueError(f"the '{source}' source is listed but its dropout rate is 0")
        if self.model.n_layers == 0 and {"attention", "edge"} & set(self.mc.sources):
            raise ValueError("the 'attention' and 'edge' sources need at least one graph layer")
        if "attention" in self.mc.sources and self.model.conv not in ATTENTION_CONVS:
            raise ValueError(f"the '{self.model.conv}' operator has no attention to drop out")

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as nested plain dictionaries."""
        data = asdict(self)
        data["mc"]["sources"] = list(self.mc.sources)
        return data

    def config_hash(self) -> str:
        """SHA-256 digest of the configuration; stored with every result."""
        return sha256_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        """Build a configuration from nested dictionaries, rejecting unknown keys."""
        sections = {"model": ModelConfig, "train": TrainConfig, "mc": MCConfig}
        unknown = set(data) - {"experiment", *sections}
        if unknown:
            raise ValueError(f"unknown configuration sections {sorted(unknown)}")
        built: dict[str, Any] = {}
        for name, section in sections.items():
            values = dict(data.get(name) or {})
            extra = set(values) - {item.name for item in fields(section)}
            if extra:
                raise ValueError(f"unknown keys in section '{name}': {sorted(extra)}")
            built[name] = section(**values)
        if "experiment" in data:
            built["experiment"] = str(data["experiment"])
        return cls(**built)


def load_config(path: str | Path) -> RunConfig:
    """Load a :class:`RunConfig` from a YAML file."""
    with Path(path).open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the configuration must be a mapping")
    return RunConfig.from_dict(data)

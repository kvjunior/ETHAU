"""Gradient-boosted trees on tabular account features.

This baseline answers the question of Reviewer 1 (comment 2.3) from the
tabular side: how much of the performance is available without learning on the
graph at all? Two feature sets are offered.

``target``
    The account's own features only (row 0 of its subgraph).

``target+neighbours``
    The account's own features, the mean and the maximum of every feature over
    its first-hop neighbours, the numbers of first- and second-hop nodes, and the
    sum of every edge feature over the account's outgoing and incoming edges.
    This gives the trees the same neighbourhood information a one-layer graph
    model receives, as fixed aggregates instead of learned messages.

The classifier is scikit-learn's histogram gradient boosting with class weights
that balance the classes, as for the graph models. Training uses the ``train``
role only. The number of boosting iterations is chosen on the ``val`` role by
macro-F1 (the criterion of the graph models' early stopping; ties go to the
earlier iteration). Gradient boosting has no randomness when every account and
feature is used, so the model seed only names the run, and predictions are a
single deterministic pass: the stored "logits" are the trees' raw class scores,
whose softmax is the predicted probability.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

from ethau.data.graphs import AccountGraph, GraphDataset, load_dataset
from ethau.data.splits import Split, load_splits
from ethau.predictions import OOD_LABEL, PredictionSet, save_predictions
from ethau.train import RunResult, model_classes, role_graphs, write_json
from ethau.utils.hashing import sha256_json

__all__ = [
    "FEATURE_SETS",
    "TabularConfig",
    "feature_names",
    "load_tabular_config",
    "tabular_features",
    "train_tabular_split",
]

FEATURE_SETS: tuple[str, ...] = ("target", "target+neighbours")


@dataclass(frozen=True)
class TabularConfig:
    """Settings of the gradient-boosting baseline.

    Attributes:
        experiment: Experiment name.
        features: One of :data:`FEATURE_SETS`.
        learning_rate, max_iter, max_leaf_nodes, min_samples_leaf,
        l2_regularization: Hyper-parameters of
            ``sklearn.ensemble.HistGradientBoostingClassifier``; ``max_iter`` is
            the largest number of iterations considered on the validation role.
        class_weighting: ``"balanced"`` or ``"none"``.
    """

    experiment: str = "gbdt"
    features: str = "target+neighbours"
    learning_rate: float = 0.05
    max_iter: int = 500
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 20
    l2_regularization: float = 0.0
    class_weighting: str = "balanced"

    def __post_init__(self) -> None:
        if not self.experiment:
            raise ValueError("experiment must be non-empty")
        if self.features not in FEATURE_SETS:
            raise ValueError(f"unknown feature set '{self.features}'; choose from {FEATURE_SETS}")
        if self.learning_rate <= 0 or self.max_iter < 1 or self.max_leaf_nodes < 2:
            raise ValueError("invalid boosting settings")
        if self.min_samples_leaf < 1 or self.l2_regularization < 0:
            raise ValueError("invalid boosting settings")
        if self.class_weighting not in ("balanced", "none"):
            raise ValueError(f"unknown class_weighting '{self.class_weighting}'")

    def config_hash(self) -> str:
        """SHA-256 digest of the settings."""
        return sha256_json(asdict(self))


def load_tabular_config(path: str | Path) -> TabularConfig:
    """Load a :class:`TabularConfig` from YAML, rejecting unknown keys."""
    with Path(path).open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the configuration must be a mapping")
    unknown = set(data) - {item.name for item in fields(TabularConfig)}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    return TabularConfig(**data)


def feature_names(dataset: GraphDataset, features: str) -> list[str]:
    """Names of the columns produced by :func:`tabular_features`."""
    own = list(dataset.node_feature_names)
    if features == "target":
        return own
    if features != "target+neighbours":
        raise ValueError(f"unknown feature set '{features}'")
    edge = list(dataset.edge_feature_names)
    return [
        *own,
        *(f"hop1_mean_{name}" for name in own),
        *(f"hop1_max_{name}" for name in own),
        "n_hop1",
        "n_hop2",
        *(f"out_sum_{name}" for name in edge),
        *(f"in_sum_{name}" for name in edge),
    ]


def _row(graph: AccountGraph, features: str) -> np.ndarray:
    own = graph.x[0]
    if features == "target":
        return own
    first_hop = graph.x[graph.hop == 1]
    if len(first_hop):
        mean, maximum = first_hop.mean(axis=0), first_hop.max(axis=0)
    else:
        mean = maximum = np.zeros_like(own)
    outgoing = graph.edge_index[0] == 0
    incoming = graph.edge_index[1] == 0
    return np.concatenate(
        [
            own,
            mean,
            maximum,
            [float((graph.hop == 1).sum()), float((graph.hop >= 2).sum())],
            graph.edge_attr[outgoing].sum(axis=0),
            graph.edge_attr[incoming].sum(axis=0),
        ]
    )


def tabular_features(graphs: list[AccountGraph], features: str) -> np.ndarray:
    """Feature matrix of ``graphs``, one row per account, in the given order."""
    if features not in FEATURE_SETS:
        raise ValueError(f"unknown feature set '{features}'")
    return np.vstack([_row(graph, features) for graph in graphs])


def _as_logits(scores: np.ndarray) -> np.ndarray:
    """Raw scores as ``[N, C]`` logits; binary models return one score per account."""
    if scores.ndim == 1:
        return np.column_stack([np.zeros_like(scores), scores])
    return scores


def train_tabular_split(
    dataset: GraphDataset,
    split: Split,
    config: TabularConfig,
    *,
    model_seed: int = 0,
    out_dir: str | Path | None = None,
) -> RunResult:
    """Fit the trees on ``train``, choose the iteration on ``val``, predict all roles.

    Output files follow :func:`ethau.train.train_split` (prediction files and
    ``run.json``; there is no ``model.pt``).
    """
    split.check_universe(dataset.ids, exhaustive=False)
    class_names, class_index = model_classes(dataset, split)
    graphs = role_graphs(dataset, split, class_index)
    train_graphs = list(dataset.select(split.ids("train")))
    x_train = tabular_features(train_graphs, config.features)
    y_train = np.asarray([class_index[graph.label] for graph in train_graphs])

    started = time.perf_counter()
    model = HistGradientBoostingClassifier(
        learning_rate=config.learning_rate,
        max_iter=config.max_iter,
        max_leaf_nodes=config.max_leaf_nodes,
        min_samples_leaf=config.min_samples_leaf,
        l2_regularization=config.l2_regularization,
        class_weight="balanced" if config.class_weighting == "balanced" else None,
        early_stopping=False,
        random_state=model_seed,
    )
    model.fit(x_train, y_train)

    x_val = tabular_features(graphs["val"], config.features)
    y_val = np.asarray([class_index[graph.label] for graph in graphs["val"]])
    labels = np.arange(len(class_names))
    history = [
        float(
            f1_score(
                y_val,
                _as_logits(scores).argmax(axis=1),
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )
        for scores in model.staged_decision_function(x_val)
    ]
    best = int(np.argmax(history))  # first maximum: the earliest best iteration
    train_seconds = time.perf_counter() - started

    meta = {
        "experiment": config.experiment,
        "split": split.name,
        "split_fingerprint": split.fingerprint,
        "test_fingerprint": split.test_fingerprint,
        "model_seed": int(model_seed),
        "config_hash": config.config_hash(),
        "dataset_hash": dataset.content_hash(),
        "mc_sources": [],
    }
    predictions: dict[str, PredictionSet] = {}
    for role, members in graphs.items():
        stages = model.staged_decision_function(tabular_features(members, config.features))
        scores = next(score for index, score in enumerate(stages) if index == best)
        predictions[role] = PredictionSet(
            ids=np.asarray([graph.account_id for graph in members]),
            labels=np.asarray(
                [class_index.get(graph.label, OOD_LABEL) for graph in members], dtype=np.int64
            ),
            logits=_as_logits(scores)[None].astype(np.float32),
            class_names=class_names,
            role=role,
            meta=meta,
        )
        predictions[role].check_against_split(split)

    info: dict[str, Any] = {
        **meta,
        "config": asdict(config),
        "class_names": list(class_names),
        "feature_names": feature_names(dataset, config.features),
        "n_train": len(train_graphs),
        "best_iteration": best + 1,
        "best_val_macro_f1": history[best],
        "val_macro_f1_per_iteration": history,
        "train_seconds": train_seconds,
    }
    if out_dir is not None:
        run_dir = Path(out_dir) / split.name / f"seed{model_seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        info["prediction_files_sha256"] = {
            f"{role}.npz": save_predictions(item, run_dir / f"{role}.npz")
            for role, item in predictions.items()
        }
        write_json(info, run_dir / "run.json")
    return RunResult(predictions=predictions, info=info)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Train the gradient-boosting baseline.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--split", nargs="+", required=True, help="split names, or 'all'")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, nargs="+", default=[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    splits = load_splits(args.splits)
    names = list(splits) if args.split == ["all"] else args.split
    missing = [name for name in names if name not in splits]
    if missing:
        raise SystemExit(f"unknown splits: {missing}")
    config = load_tabular_config(args.config)
    for name in names:
        for seed in args.seed:
            info = train_tabular_split(
                dataset, splits[name], config, model_seed=seed, out_dir=args.out
            ).info
            print(
                f"{name} seed={seed}: best iteration {info['best_iteration']} "
                f"(val macro-F1 {info['best_val_macro_f1']:.4f}), {info['train_seconds']:.1f} s"
            )


if __name__ == "__main__":
    main()

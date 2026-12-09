"""Train one model on one split and store its predictions.

For a given dataset, split, configuration and model seed, :func:`train_split`

1. fits the feature scaler on the training accounts,
2. trains the model with early stopping on the validation macro-F1,
3. writes one prediction file per role (``val``, ``calib``, ``thresh``, ``test``
   and, for a split with a withheld class, ``ood``) holding the logits of all
   stochastic passes, and
4. writes ``run.json`` (configuration, seed record, training history, hashes)
   and ``model.pt`` (weights and scaler statistics).

Nothing of the ``calib``, ``thresh`` or ``test`` accounts is used in steps 1-2.

Command line::

    python -m ethau.train --dataset data/public/dataset.npz \\
        --splits data/public/splits_grouped.json --split kfold_r0_f0 \\
        --config configs/ethau_static.yaml --seed 0 --out results/ethau_static/grouped
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional

from ethau.config import RunConfig, load_config
from ethau.data.graphs import AccountGraph, GraphDataset, load_dataset
from ethau.data.splits import OOD_ROLE, Split, load_splits
from ethau.models.data import FeatureScaler, make_loader
from ethau.models.inference import predict_logits
from ethau.models.static import EthauStatic
from ethau.predictions import OOD_LABEL, PredictionSet, save_predictions
from ethau.utils.seed import derive_seed, set_global_seed

__all__ = [
    "PREDICTED_ROLES",
    "RunResult",
    "model_classes",
    "predict_roles",
    "role_graphs",
    "train_split",
    "write_json",
]

#: Roles for which predictions are stored (every role except ``train``).
PREDICTED_ROLES: tuple[str, ...] = ("val", "calib", "thresh", "test", OOD_ROLE)


@dataclass(frozen=True)
class RunResult:
    """Outcome of :func:`train_split`.

    Attributes:
        predictions: Prediction set of every predicted role.
        info: The content of ``run.json``.
    """

    predictions: dict[str, PredictionSet]
    info: dict[str, Any]


def _class_weights(labels: np.ndarray, n_classes: int, scheme: str) -> torch.Tensor | None:
    if scheme == "none":
        return None
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    # n / (C * n_c): the "balanced" heuristic; the weights average to one over the accounts.
    return torch.tensor(len(labels) / (n_classes * counts), dtype=torch.float32)


def write_json(data: dict[str, Any], path: Path) -> None:
    """Write ``data`` as JSON through a temporary file, so a crash leaves no partial file."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def model_classes(dataset: GraphDataset, split: Split) -> tuple[tuple[str, ...], dict[str, int]]:
    """Classes known to a model trained on ``split``: those present in its training role.

    A class withheld from training (``leave_one_class_out``) is unknown to the
    model; its accounts are labelled :data:`~ethau.predictions.OOD_LABEL`.

    Returns:
        The class names in dataset order and the map from name to class index.

    Raises:
        ValueError: If fewer than two classes are present in training.
    """
    present = {graph.label for graph in dataset.select(split.ids("train"))}
    class_names = tuple(name for name in dataset.class_names if name in present)
    if len(class_names) < 2:
        raise ValueError("the training role must contain at least two classes")
    return class_names, {name: position for position, name in enumerate(class_names)}


def role_graphs(
    dataset: GraphDataset, split: Split, class_index: dict[str, int]
) -> dict[str, list[AccountGraph]]:
    """Graphs of every non-empty predicted role, in the (sorted) order of the split.

    Raises:
        ValueError: If the validation role is empty or contains a class that is
            unknown to the model.
    """
    graphs = {
        role: list(dataset.select(split.ids(role)))
        for role in PREDICTED_ROLES
        if role in split.roles and split.ids(role)
    }
    if "val" not in graphs:
        raise ValueError("the validation role is empty")
    if any(graph.label not in class_index for graph in graphs["val"]):
        raise ValueError("the validation role contains a class that is absent from training")
    return graphs


def predict_roles(
    model: EthauStatic,
    loaders: dict[str, Any],
    graphs: dict[str, list[AccountGraph]],
    class_names: tuple[str, ...],
    split: Split,
    meta: dict[str, Any],
    *,
    n_passes: int,
    sources: tuple[str, ...],
    model_seed: int,
    device: torch.device | str,
) -> dict[str, PredictionSet]:
    """Predict every role and wrap the logits as verified prediction sets.

    The random numbers of role ``r`` come from ``derive_seed(model_seed,
    "inference", r)``, so predictions with the same model, sources and number of
    passes are identical whether they are computed right after training or
    later from the stored checkpoint.
    """
    class_index = {name: position for position, name in enumerate(class_names)}
    predictions: dict[str, PredictionSet] = {}
    for role, loader in loaders.items():
        logits = predict_logits(
            model,
            loader,
            n_passes=n_passes,
            sources=sources,
            seed=derive_seed(model_seed, "inference", role),
            device=device,
        )
        predictions[role] = PredictionSet(
            ids=np.asarray([graph.account_id for graph in graphs[role]]),
            labels=np.asarray(
                [class_index.get(graph.label, OOD_LABEL) for graph in graphs[role]],
                dtype=np.int64,
            ),
            logits=logits,
            class_names=class_names,
            role=role,
            meta=meta,
        )
        predictions[role].check_against_split(split)
    return predictions


def train_split(
    dataset: GraphDataset,
    split: Split,
    config: RunConfig,
    *,
    model_seed: int = 0,
    out_dir: str | Path | None = None,
    device: str | None = None,
    deterministic: bool = True,
) -> RunResult:
    """Train on ``split`` and predict all non-training roles.

    Args:
        dataset: The account subgraphs.
        split: Role assignment; every account of the split must be in the dataset.
        config: Model, optimisation and inference settings.
        model_seed: Seed of weight initialisation, batch order and dropout.
        out_dir: If given, predictions, ``run.json`` and ``model.pt`` are written
            to ``out_dir / split.name / seed{model_seed}``.
        device: ``"cpu"``, ``"cuda"`` ...; by default CUDA when available.
        deterministic: Request deterministic PyTorch algorithms.

    Returns:
        Predictions and run information.

    Raises:
        ValueError: If a class of the model has no training account, or if the
            validation role contains no account of a known class.
    """
    seed_record = set_global_seed(model_seed, deterministic=deterministic)
    run_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    split.check_universe(dataset.ids, exhaustive=False)

    train_graphs = list(dataset.select(split.ids("train")))
    class_names, class_index = model_classes(dataset, split)
    graphs = role_graphs(dataset, split, class_index)

    scaler = FeatureScaler.fit(train_graphs)
    batch_size = config.train.batch_size
    train_loader = make_loader(
        train_graphs,
        scaler,
        class_index,
        batch_size,
        shuffle=True,
        seed=derive_seed(model_seed, "batch-order"),
    )
    loaders = {
        role: make_loader(members, scaler, class_index, batch_size)
        for role, members in graphs.items()
    }
    val_labels = np.asarray([class_index[graph.label] for graph in graphs["val"]])

    node_dim = dataset[0].x.shape[1]
    edge_dim = dataset[0].edge_attr.shape[1] + 1  # plus the reverse-edge flag
    model = EthauStatic(node_dim, edge_dim, len(class_names), config.model).to(run_device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.train.learning_rate, weight_decay=config.train.weight_decay
    )
    train_labels = np.asarray([class_index[graph.label] for graph in train_graphs])
    weights = _class_weights(train_labels, len(class_names), config.train.class_weighting)
    if weights is not None:
        weights = weights.to(run_device)
    kl_scale = config.train.kl_weight / len(train_graphs)

    history: list[dict[str, float]] = []
    best_f1, best_epoch, best_state = -1.0, -1, None
    started = time.perf_counter()
    for epoch in range(config.train.max_epochs):
        model.train()
        total_loss, total_kl, n_seen, n_batches = 0.0, 0.0, 0, 0
        for batch in train_loader:
            batch = batch.to(run_device)
            optimiser.zero_grad()
            logits = model(batch)
            nll = functional.cross_entropy(logits, batch.y, weight=weights)
            kl = model.kl()
            loss = nll + kl_scale * kl
            loss.backward()
            if config.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            optimiser.step()
            total_loss += float(nll.detach()) * batch.num_graphs
            total_kl += float(kl.detach())
            n_seen += batch.num_graphs
            n_batches += 1

        val_logits = predict_logits(model, loaders["val"], device=run_device)[0]
        val_f1 = float(
            f1_score(
                val_labels,
                val_logits.argmax(axis=1),
                labels=np.arange(len(class_names)),
                average="macro",
                zero_division=0,
            )
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_nll": total_loss / n_seen,
                "train_kl": total_kl / n_batches,
                "val_macro_f1": val_f1,
            }
        )
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        elif epoch - best_epoch >= config.train.patience:
            break
    train_seconds = time.perf_counter() - started
    assert best_state is not None
    model.load_state_dict(best_state)

    meta_common = {
        "experiment": config.experiment,
        "split": split.name,
        "split_fingerprint": split.fingerprint,
        "test_fingerprint": split.test_fingerprint,
        "model_seed": int(model_seed),
        "config_hash": config.config_hash(),
        "dataset_hash": dataset.content_hash(),
        "mc_sources": list(config.mc.sources),
    }
    predictions = predict_roles(
        model,
        loaders,
        graphs,
        class_names,
        split,
        meta_common,
        n_passes=config.mc.n_passes,
        sources=config.mc.sources,
        model_seed=model_seed,
        device=run_device,
    )

    info: dict[str, Any] = {
        **meta_common,
        "config": config.to_dict(),
        "class_names": list(class_names),
        "seed_record": seed_record,
        "device": str(run_device),
        "n_parameters": model.n_parameters(),
        "n_train": len(train_graphs),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "epochs_run": len(history),
        "train_seconds": train_seconds,
        "history": history,
    }

    if out_dir is not None:
        run_dir = Path(out_dir) / split.name / f"seed{model_seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        info["prediction_files_sha256"] = {
            f"{role}.npz": save_predictions(item, run_dir / f"{role}.npz")
            for role, item in predictions.items()
        }
        torch.save(
            {
                "state_dict": best_state,
                "scaler": scaler.to_dict(),
                "class_names": list(class_names),
            },
            run_dir / "model.pt",
        )
        write_json(info, run_dir / "run.json")
    return RunResult(predictions=predictions, info=info)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Train one model on one or more splits.")
    parser.add_argument("--dataset", type=Path, required=True, help="dataset .npz file")
    parser.add_argument("--splits", type=Path, required=True, help="splits .json file")
    parser.add_argument("--split", nargs="+", required=True, help="split names, or 'all'")
    parser.add_argument("--config", type=Path, required=True, help="YAML configuration")
    parser.add_argument("--seed", type=int, nargs="+", default=[0], help="model seeds")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    splits = load_splits(args.splits)
    names = list(splits) if args.split == ["all"] else args.split
    missing = [name for name in names if name not in splits]
    if missing:
        raise SystemExit(f"unknown splits: {missing}")
    config = load_config(args.config)
    for name in names:
        for seed in args.seed:
            result = train_split(
                dataset, splits[name], config, model_seed=seed, out_dir=args.out, device=args.device
            )
            info = result.info
            print(
                f"{name} seed={seed}: best epoch {info['best_epoch']} "
                f"(val macro-F1 {info['best_val_macro_f1']:.4f}), "
                f"{info['epochs_run']} epochs, {info['train_seconds']:.0f} s"
            )


if __name__ == "__main__":
    main()

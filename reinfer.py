"""Re-run inference of a trained model with other sources of randomness.

This is how the sources of epistemic uncertainty are compared (Reviewer 1,
comment 2.1): every model is trained once, with all regularising randomness
active, and its stored weights are then evaluated with each set of sources in
:data:`ABLATION_SOURCE_SETS` switched on at inference. Differences between the
resulting uncertainty estimates are therefore due to where the randomness is
injected, not to differences in training.

Re-inference with the training configuration's own sources and number of passes
reproduces the stored predictions exactly.

Input: a run directory written by :mod:`ethau.train` (``run.json`` and
``model.pt``), the dataset and the split it was trained on. The dataset and the
split are verified against the hashes recorded in ``run.json``.

Command line (all source sets, every run below ``--runs``)::

    python -m ethau.reinfer --runs results/ethau_static/grouped \\
        --dataset data/public/dataset.npz --splits data/public/splits_grouped.json \\
        --ablation --out results/mc_source_ablation/grouped
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ethau.config import MC_SOURCES, RunConfig
from ethau.data.graphs import GraphDataset, load_dataset
from ethau.data.splits import Split, load_splits
from ethau.models.data import FeatureScaler, make_loader
from ethau.models.static import EthauStatic
from ethau.predictions import PredictionSet, save_predictions
from ethau.train import predict_roles, role_graphs

__all__ = ["ABLATION_SOURCE_SETS", "LoadedRun", "load_run", "reinfer_run", "source_tag"]

#: Source sets compared in the ablation: none, each source alone, everything
#: inside the graph encoder and read-out without the Bayesian weights, and all.
ABLATION_SOURCE_SETS: tuple[tuple[str, ...], ...] = (
    (),
    ("hidden",),
    ("edge",),
    ("attention",),
    ("weights",),
    ("hidden", "edge", "attention"),
    MC_SOURCES,
)


def source_tag(sources: Iterable[str]) -> str:
    """Short name of a source set, e.g. ``"edge+hidden"``; ``"deterministic"`` if empty."""
    chosen = sorted(set(sources))
    return "+".join(chosen) if chosen else "deterministic"


@dataclass(frozen=True)
class LoadedRun:
    """A trained model restored from its run directory.

    Attributes:
        model: The classifier, in evaluation mode, on ``device``.
        scaler: The feature scaler fitted on the run's training accounts.
        class_names: Classes known to the model.
        config: The run configuration.
        info: The content of ``run.json``.
        device: Device holding the model.
    """

    model: EthauStatic
    scaler: FeatureScaler
    class_names: tuple[str, ...]
    config: RunConfig
    info: dict[str, Any]
    device: torch.device

    @property
    def class_index(self) -> dict[str, int]:
        """Map from class name to class index."""
        return {name: position for position, name in enumerate(self.class_names)}


def load_run(
    run_dir: str | Path,
    dataset: GraphDataset,
    split: Split,
    *,
    device: str | None = None,
    check_dataset: bool = True,
) -> LoadedRun:
    """Restore the model of a run and verify that ``dataset`` and ``split`` are its own.

    Args:
        run_dir: Directory with ``run.json`` and ``model.pt``.
        dataset: The dataset the run was trained on (only its feature dimensions
            are used to rebuild the model).
        split: The split the run was trained on.
        device: Device; CUDA when available by default.
        check_dataset: Compare the dataset hash with the run's. Disable only to
            evaluate deliberately perturbed copies of the training dataset.

    Raises:
        ValueError: If the dataset (when checked) or the split differ from the
            run's, or ``run.json`` and ``model.pt`` disagree.
    """
    folder = Path(run_dir)
    info: dict[str, Any] = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if check_dataset and info["dataset_hash"] != dataset.content_hash():
        raise ValueError(f"{folder}: the run was trained on a different dataset")
    if info["split"] != split.name or info["split_fingerprint"] != split.fingerprint:
        raise ValueError(f"{folder}: the run was trained on a different split")
    config = RunConfig.from_dict(info["config"])
    checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    class_names = tuple(checkpoint["class_names"])
    if list(class_names) != info["class_names"]:
        raise ValueError(f"{folder}: run.json and model.pt disagree on the classes")
    run_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = EthauStatic(
        dataset[0].x.shape[1], dataset[0].edge_attr.shape[1] + 1, len(class_names), config.model
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(run_device).eval()
    return LoadedRun(
        model=model,
        scaler=FeatureScaler.from_dict(checkpoint["scaler"]),
        class_names=class_names,
        config=config,
        info=info,
        device=run_device,
    )


def reinfer_run(
    run_dir: str | Path,
    dataset: GraphDataset,
    split: Split,
    *,
    sources: Iterable[str],
    n_passes: int,
    device: str | None = None,
    experiment: str | None = None,
) -> dict[str, PredictionSet]:
    """Predict all roles of a stored run with the given sources of randomness.

    Args:
        run_dir: Directory with ``run.json`` and ``model.pt``.
        dataset: The dataset the run was trained on.
        split: The split the run was trained on.
        sources: Sources to keep active at inference.
        n_passes: Number of passes (one pass is computed if ``sources`` is empty).
        device: Device; CUDA when available by default.
        experiment: Experiment name of the predictions; by default
            ``<training experiment>@<source tag>``.

    Raises:
        ValueError: If the dataset or split differs from the one of the run, or
            if a source cannot act in this model.
    """
    run = load_run(run_dir, dataset, split, device=device)
    info, config, class_names = run.info, run.config, run.class_names
    class_index, scaler, model, run_device = run.class_index, run.scaler, run.model, run.device

    chosen = tuple(sorted(set(sources)))
    graphs = role_graphs(dataset, split, class_index)
    loaders = {
        role: make_loader(members, scaler, class_index, config.train.batch_size)
        for role, members in graphs.items()
    }
    meta = {
        "experiment": experiment or f"{info['experiment']}@{source_tag(chosen)}",
        "split": split.name,
        "split_fingerprint": split.fingerprint,
        "test_fingerprint": split.test_fingerprint,
        "model_seed": int(info["model_seed"]),
        "config_hash": info["config_hash"],
        "dataset_hash": info["dataset_hash"],
        "mc_sources": list(chosen),
        "trained_as": info["experiment"],
    }
    return predict_roles(
        model,
        loaders,
        graphs,
        class_names,
        split,
        meta,
        n_passes=n_passes,
        sources=chosen,
        model_seed=int(info["model_seed"]),
        device=run_device,
    )


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Re-run inference of stored runs.")
    parser.add_argument("--runs", type=Path, required=True, help="directory <split>/seed<k>/")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sources", nargs="+", help="sources, or 'none' for deterministic")
    group.add_argument("--ablation", action="store_true", help="all ABLATION_SOURCE_SETS")
    parser.add_argument("--n-passes", type=int, default=30)
    parser.add_argument("--member", default="seed*", help="run directory name(s), e.g. 'seed0'")
    parser.add_argument("--splits-glob", default="*", help="e.g. 'kfold_r0_*'")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.ablation:
        source_sets = list(ABLATION_SOURCE_SETS)
    else:
        source_sets = [() if args.sources == ["none"] else tuple(args.sources)]
    dataset = load_dataset(args.dataset)
    splits = load_splits(args.splits)
    run_dirs = sorted(
        path.parent for path in args.runs.glob(f"{args.splits_glob}/{args.member}/run.json")
    )
    if not run_dirs:
        raise SystemExit(f"no runs found below {args.runs}")
    for run_dir in run_dirs:
        split = splits[run_dir.parent.name]
        for sources in source_sets:
            predictions = reinfer_run(
                run_dir, dataset, split, sources=sources, n_passes=args.n_passes, device=args.device
            )
            target = args.out / source_tag(sources) / run_dir.parent.name / run_dir.name
            for role, item in predictions.items():
                save_predictions(item, target / f"{role}.npz")
        print(f"{run_dir}: {len(source_sets)} source sets")


if __name__ == "__main__":
    main()

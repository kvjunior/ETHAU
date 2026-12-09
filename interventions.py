"""Intervention experiments that test the uncertainty decomposition (Reviewer 2, comment 1).

Correlation between uncertainty and errors does not show that the aleatoric and
epistemic components mean what their names say. In the spirit of the
disentanglement benchmark of Mucsanyi, Kirchhof and Oh (NeurIPS 2024), which
evaluates each component on its own task, each component is tested here by
manipulating what it should respond to and checking the direction of the change,
with paired bootstrap intervals over the same test accounts.

Training-time interventions (the model is retrained at every level):

``label_noise``   a fraction of the *training* labels is replaced by a uniformly
                  drawn other class. Irreducible label ambiguity grows: aleatoric
                  uncertainty should rise.
``train_size``    only a fraction of the training accounts is used (nested,
                  class-stratified subsets). Less evidence: epistemic uncertainty
                  should fall as the fraction grows.
``loco``          one class is withheld from all fitting roles; its accounts form
                  the ``ood`` role. Unknown accounts should have higher epistemic
                  uncertainty than known ones (out-of-distribution detection).

Test-time interventions (the trained model is re-evaluated on perturbed test
accounts; nothing is retrained):

``feature_noise``      every non-zero node feature ``v`` becomes ``v * exp(level * e)``
                       with ``e ~ N(0, 1)``: the account statistics are blurred.
``edge_drop``          a fraction ``level`` of the edges of every subgraph is removed.
``neighbour_shuffle``  with probability ``level`` the features of each first-hop
                       neighbour are replaced by those of a first-hop neighbour of a
                       random other test account: the structural context no longer
                       belongs to the account.

The expected directions are fixed in :data:`EXPECTED` before any experiment is
run, so the tests are falsifiable; :func:`summarise` reports whether each
observed change agrees with them. Agreement is a necessary, not a sufficient,
condition for a meaningful decomposition (Wimmer et al., UAI 2023).

Directory layout: ``<out>/<kind>/<level>/<split>/<member>/<role>.npz``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from ethau.config import load_config
from ethau.data.graphs import AccountGraph, GraphDataset, load_dataset
from ethau.data.splits import Split, leave_one_class_out, load_splits, subsample_train
from ethau.metrics.calibration import expected_calibration_error
from ethau.metrics.classification import classification_report
from ethau.metrics.ood import ood_detection
from ethau.metrics.stats import paired_bootstrap
from ethau.models.data import make_loader
from ethau.predictions import PredictionSet, load_predictions, pool_predictions, save_predictions
from ethau.reinfer import load_run
from ethau.train import predict_roles, train_split
from ethau.uncertainty.decomposition import SCORE_NAMES, decompose
from ethau.utils.seed import make_rng

__all__ = [
    "EXPECTED",
    "PERTURBATIONS",
    "TRAINING_INTERVENTIONS",
    "level_tag",
    "noisy_labels",
    "perturb_graphs",
    "run_perturbation",
    "run_training_intervention",
    "summarise",
]

TRAINING_INTERVENTIONS: tuple[str, ...] = ("label_noise", "train_size", "loco")
PERTURBATIONS: tuple[str, ...] = ("feature_noise", "edge_drop", "neighbour_shuffle")

#: Expected sign of the change of the mean component when the level increases
#: (``+`` rises, ``-`` falls, ``0`` no systematic change). For ``loco`` the
#: expectation concerns out-of-distribution detection instead (see ``summarise``).
EXPECTED: dict[str, dict[str, str]] = {
    "label_noise": {"aleatoric": "+", "epistemic": "0"},
    "train_size": {"aleatoric": "0", "epistemic": "-"},
    "feature_noise": {"aleatoric": "+", "epistemic": "+"},
    "edge_drop": {"aleatoric": "0", "epistemic": "+"},
    "neighbour_shuffle": {"aleatoric": "0", "epistemic": "+"},
}


def level_tag(level: float | str) -> str:
    """Directory name of an intervention level (``0.25`` -> ``"0.25"``)."""
    return level if isinstance(level, str) else f"{float(level):g}"


# --------------------------------------------------------------------------- #
# Training-time interventions
# --------------------------------------------------------------------------- #


def _relabelled(graph: AccountGraph, label: str) -> AccountGraph:
    return AccountGraph(
        graph.account_id,
        label,
        graph.x,
        graph.edge_index,
        graph.edge_attr,
        graph.hop,
        graph.node_ids,
    )


def noisy_labels(
    dataset: GraphDataset, split: Split, rate: float, *, seed: int = 0
) -> GraphDataset:
    """Copy of ``dataset`` with each training label replaced with probability ``rate``.

    A replaced label is drawn uniformly from the *other* classes. Accounts outside
    the training role keep their labels, so validation, calibration, threshold
    and test labels stay clean. For a fixed seed the replaced accounts at a lower
    rate are a subset of those at a higher rate.
    """
    if not 0.0 <= rate < 1.0:
        raise ValueError("rate must be in [0, 1)")
    training = set(split.ids("train"))
    rng = make_rng(seed, "label-noise", split.fingerprint)
    draws = rng.uniform(size=len(dataset))
    shifts = rng.integers(1, len(dataset.class_names), size=len(dataset))
    index = {name: position for position, name in enumerate(dataset.class_names)}
    graphs = []
    flipped = 0
    for position, graph in enumerate(dataset):
        if graph.account_id in training and draws[position] < rate:
            new = dataset.class_names[
                (index[graph.label] + shifts[position]) % len(dataset.class_names)
            ]
            graphs.append(_relabelled(graph, new))
            flipped += 1
        else:
            graphs.append(graph)
    meta = {**dataset.meta, "label_noise": {"rate": rate, "seed": seed, "flipped": flipped}}
    return GraphDataset(
        tuple(graphs),
        dataset.class_names,
        dataset.node_feature_names,
        dataset.edge_feature_names,
        meta,
    )


def run_training_intervention(
    kind: str,
    levels: Sequence[float | str],
    dataset: GraphDataset,
    split: Split,
    config_path: str | Path,
    out_dir: str | Path,
    *,
    model_seed: int = 0,
    device: str | None = None,
) -> list[Path]:
    """Train one model per level and store its predictions under ``<out>/<kind>/<level>``.

    Levels are noise rates (``label_noise``), training fractions (``train_size``)
    or class names (``loco``).

    Returns:
        The run directories.
    """
    if kind not in TRAINING_INTERVENTIONS:
        raise ValueError(f"unknown training intervention '{kind}'")
    config = load_config(config_path)
    written = []
    for level in levels:
        data, part = dataset, split
        if kind == "label_noise":
            data = noisy_labels(dataset, split, float(level), seed=model_seed)
        elif kind == "train_size":
            part = subsample_train(
                split, dataset.ids, dataset.labels, float(level), seed=model_seed
            )
        else:
            part = leave_one_class_out(split, dataset.ids, dataset.labels, str(level))
        target = Path(out_dir) / kind / level_tag(level)
        train_split(data, part, config, model_seed=model_seed, out_dir=target, device=device)
        # A derived split names its run directory after itself; file it under the parent
        # split so that all levels share one layout. run.json keeps the derived name.
        produced = target / part.name / f"seed{model_seed}"
        final = target / split.name / f"seed{model_seed}"
        if produced != final:
            if final.exists():
                shutil.rmtree(final)
            final.parent.mkdir(parents=True, exist_ok=True)
            produced.rename(final)
            if not any(produced.parent.iterdir()):
                produced.parent.rmdir()
        written.append(final)
    return written


# --------------------------------------------------------------------------- #
# Test-time perturbations
# --------------------------------------------------------------------------- #


def perturb_graphs(
    graphs: Sequence[AccountGraph], kind: str, level: float, *, seed: int = 0
) -> list[AccountGraph]:
    """Return perturbed copies of ``graphs`` (see the module documentation).

    Level 0 returns the graphs unchanged. Randomness comes from a stream derived
    from ``seed`` and ``kind``, so a perturbation is reproducible.
    """
    if kind not in PERTURBATIONS:
        raise ValueError(f"unknown perturbation '{kind}'")
    if level < 0 or (kind != "feature_noise" and level > 1):
        raise ValueError(
            "level must be non-negative (and at most 1 for edge_drop/neighbour_shuffle)"
        )
    if level == 0:
        return list(graphs)
    rng = make_rng(seed, "perturb", kind, f"{level:g}")
    if kind == "neighbour_shuffle":
        pool = [
            (owner, row) for owner, graph in enumerate(graphs) for row in graph.x[graph.hop == 1]
        ]
    perturbed = []
    for owner, graph in enumerate(graphs):
        x, edge_index, edge_attr = graph.x.copy(), graph.edge_index, graph.edge_attr
        if kind == "feature_noise":
            x = x * np.exp(level * rng.standard_normal(x.shape))  # zeros stay zero
        elif kind == "edge_drop":
            keep = rng.uniform(size=graph.n_edges) >= level
            edge_index, edge_attr = edge_index[:, keep], edge_attr[keep]
        else:
            for node in np.flatnonzero(graph.hop == 1):
                if rng.uniform() < level and len(pool) > 1:
                    while True:
                        donor, row = pool[int(rng.integers(len(pool)))]
                        if donor != owner:
                            break
                    x[node] = row
        perturbed.append(
            AccountGraph(
                graph.account_id, graph.label, x, edge_index, edge_attr, graph.hop, graph.node_ids
            )
        )
    return perturbed


def run_perturbation(
    kind: str,
    levels: Sequence[float],
    run_dir: str | Path,
    dataset: GraphDataset,
    split: Split,
    out_dir: str | Path,
    *,
    seed: int = 0,
    device: str | None = None,
) -> list[Path]:
    """Evaluate a trained run on perturbed test accounts, one prediction file per level.

    The run's own inference settings (sources of randomness, number of passes)
    are used. Only the ``test`` role is perturbed and predicted.

    Returns:
        The written prediction files.
    """
    run = load_run(run_dir, dataset, split, device=device)
    test_graphs = list(dataset.select(split.ids("test")))
    written = []
    for level in levels:
        graphs = perturb_graphs(test_graphs, kind, float(level), seed=seed)
        loader = make_loader(graphs, run.scaler, run.class_index, run.config.train.batch_size)
        meta = {
            "experiment": f"{run.info['experiment']}@{kind}={level_tag(level)}",
            "split": split.name,
            "split_fingerprint": split.fingerprint,
            "test_fingerprint": split.test_fingerprint,
            "model_seed": int(run.info["model_seed"]),
            "config_hash": run.info["config_hash"],
            "dataset_hash": run.info["dataset_hash"],
            "mc_sources": list(run.config.mc.sources),
            "perturbation": {"kind": kind, "level": float(level), "seed": seed},
        }
        predictions = predict_roles(
            run.model,
            {"test": loader},
            {"test": graphs},
            run.class_names,
            split,
            meta,
            n_passes=run.config.mc.n_passes,
            sources=run.config.mc.sources,
            model_seed=int(run.info["model_seed"]),
            device=run.device,
        )
        target = (
            Path(out_dir) / kind / level_tag(level) / split.name / Path(run_dir).name / "test.npz"
        )
        save_predictions(predictions["test"], target)
        written.append(target)
    return written


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #


def _pooled(folder: Path, member: str, role: str) -> PredictionSet:
    files = sorted(folder.glob(f"*/{member}/{role}.npz"))
    if not files:
        raise FileNotFoundError(f"no '{role}' predictions of '{member}' below {folder}")
    sets = [load_predictions(path) for path in files]
    return sets[0] if len(sets) == 1 else pool_predictions(sets)


def _sign(lower: float, upper: float) -> str:
    return "+" if lower > 0 else "-" if upper < 0 else "0"


def summarise(
    root: str | Path,
    kind: str,
    *,
    member: str = "seed0",
    reference: str | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Summarise an intervention stored under ``<root>/<kind>``.

    For graded interventions, every level is compared with the ``reference``
    level (by default the smallest) on the same test accounts: mean aleatoric,
    epistemic and total uncertainty, macro-F1 and ECE, and paired-bootstrap
    intervals for the change of each mean component. The sign of a change is
    ``+``/``-`` when its 95 % interval excludes zero and ``0`` otherwise; it is
    compared with :data:`EXPECTED` at the largest level. The Spearman correlation
    between level and component mean is also given (descriptive; few levels).

    For ``loco``, every withheld class is evaluated by how well each uncertainty
    score separates its accounts (``ood`` role) from the known test accounts,
    per split and averaged over splits.
    """
    base = Path(root) / kind
    tags = sorted((path.name for path in base.iterdir() if path.is_dir()), key=_tag_key)
    if not tags:
        raise FileNotFoundError(f"no levels below {base}")
    if kind == "loco":
        return {
            "kind": kind,
            "member": member,
            "classes": {tag: _loco(base / tag, member) for tag in tags},
        }

    reference = reference or tags[0]
    ref_set = _pooled(base / reference, member, "test")
    ref = decompose(ref_set.probs())
    levels: dict[str, Any] = {}
    for tag in tags:
        current_set = _pooled(base / tag, member, "test").reorder(ref_set.ids)
        if not np.array_equal(current_set.labels, ref_set.labels):
            raise ValueError(f"level {tag}: test labels differ from the reference level")
        current = decompose(current_set.probs())
        report = classification_report(
            current_set.labels, current.prediction, current_set.n_classes
        )
        entry: dict[str, Any] = {
            "macro_f1": report["macro_f1"],
            "accuracy": report["accuracy"],
            "ece": expected_calibration_error(current.mean_probs, current_set.labels),
        }
        for component in ("aleatoric", "epistemic", "total"):
            values = getattr(current, component)
            entry[f"mean_{component}"] = float(values.mean())
            if tag != reference:
                change = paired_bootstrap(
                    np.mean, (values,), (getattr(ref, component),), n_boot=n_boot, seed=seed
                )
                entry[f"change_{component}"] = {
                    **change,
                    "sign": _sign(change["lower"], change["upper"]),
                }
        levels[tag] = entry

    numeric = [(_tag_key(tag), tag) for tag in tags]
    correlation = {}
    for component in ("aleatoric", "epistemic"):
        means = [levels[tag][f"mean_{component}"] for _, tag in numeric]
        rho = (
            spearmanr([value for value, _ in numeric], means).statistic
            if len(numeric) > 2
            else np.nan
        )
        correlation[component] = None if np.isnan(rho) else float(rho)
    top = tags[-1]
    agreement = {}
    if top != reference:
        for component, expected in EXPECTED.get(kind, {}).items():
            observed = levels[top][f"change_{component}"]["sign"]
            agreement[component] = {
                "expected": expected,
                "observed": observed,
                "agrees": observed == expected,
            }
    return {
        "kind": kind,
        "member": member,
        "reference": reference,
        "levels": levels,
        "spearman_level_vs_mean": correlation,
        "agreement_at_largest_level": agreement,
        "n_test": ref_set.n_accounts,
    }


def _loco(folder: Path, member: str) -> dict[str, Any]:
    """Out-of-distribution detection for one withheld class, per split and averaged.

    The withheld accounts are the same in every split (the whole class), so they
    are not pooled across splits: each split's model separates them from that
    split's own known test accounts, and the metrics are averaged over splits.
    """
    per_split: dict[str, Any] = {}
    for run_dir in sorted(path for path in folder.glob(f"*/{member}") if path.is_dir()):
        known = load_predictions(run_dir / "test.npz")
        unknown = load_predictions(run_dir / "ood.npz")
        known_result, unknown_result = decompose(known.probs()), decompose(unknown.probs())
        report = classification_report(known.labels, known_result.prediction, known.n_classes)
        per_split[run_dir.parent.name] = {
            "n_known": known.n_accounts,
            "n_unknown": unknown.n_accounts,
            "macro_f1_known": report["macro_f1"],
            "mean_epistemic_known": float(known_result.epistemic.mean()),
            "mean_epistemic_unknown": float(unknown_result.epistemic.mean()),
            "detection": {
                name: ood_detection(known_result.score(name), unknown_result.score(name))
                for name in SCORE_NAMES
            },
        }
    if not per_split:
        raise FileNotFoundError(f"no runs '{member}' below {folder}")
    rows = list(per_split.values())
    mean_detection = {
        name: {
            metric: float(np.mean([row["detection"][name][metric] for row in rows]))
            for metric in ("auroc", "aupr", "fpr_at_95_tpr")
        }
        for name in SCORE_NAMES
    }
    return {
        "n_splits": len(rows),
        "n_unknown": rows[0]["n_unknown"],
        "macro_f1_known": float(np.mean([row["macro_f1_known"] for row in rows])),
        "mean_epistemic_known": float(np.mean([row["mean_epistemic_known"] for row in rows])),
        "mean_epistemic_unknown": float(np.mean([row["mean_epistemic_unknown"] for row in rows])),
        "detection": mean_detection,
        "per_split": per_split,
    }


def _tag_key(tag: str) -> float:
    try:
        return float(tag)
    except ValueError:
        return float("inf")


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #


def _write(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    """Command-line entry point with the sub-commands ``train``, ``perturb`` and ``summarise``."""
    parser = argparse.ArgumentParser(description="Intervention experiments.")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="retrain at every level")
    train.add_argument("--kind", required=True, choices=TRAINING_INTERVENTIONS)
    train.add_argument("--levels", nargs="+", required=True)
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--splits", type=Path, required=True)
    train.add_argument("--split", nargs="+", required=True)
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--device", default=None)

    perturb = commands.add_parser(
        "perturb", help="re-evaluate trained runs on perturbed test accounts"
    )
    perturb.add_argument("--kind", required=True, choices=PERTURBATIONS)
    perturb.add_argument("--levels", type=float, nargs="+", required=True)
    perturb.add_argument("--runs", type=Path, required=True)
    perturb.add_argument("--member", default="seed0")
    perturb.add_argument("--splits-glob", default="*", help="e.g. 'kfold_r0_*'")
    perturb.add_argument("--dataset", type=Path, required=True)
    perturb.add_argument("--splits", type=Path, required=True)
    perturb.add_argument("--seed", type=int, default=0)
    perturb.add_argument("--out", type=Path, required=True)
    perturb.add_argument("--device", default=None)

    summary = commands.add_parser("summarise", help="summarise stored intervention results")
    summary.add_argument("--root", type=Path, required=True)
    summary.add_argument("--kind", required=True, choices=(*TRAINING_INTERVENTIONS, *PERTURBATIONS))
    summary.add_argument("--member", default="seed0")
    summary.add_argument("--n-boot", type=int, default=1000)
    summary.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "summarise":
        report = summarise(args.root, args.kind, member=args.member, n_boot=args.n_boot)
        _write(report, args.out)
        print(json.dumps(report.get("agreement_at_largest_level", {}), indent=1))
        return

    dataset = load_dataset(args.dataset)
    splits = load_splits(args.splits)
    if args.command == "train":
        levels: list[Any] = (
            args.levels if args.kind == "loco" else [float(value) for value in args.levels]
        )
        for name in args.split:
            if name not in splits:
                raise SystemExit(f"unknown split: {name}")
            run_training_intervention(
                args.kind,
                levels,
                dataset,
                splits[name],
                args.config,
                args.out,
                model_seed=args.seed,
                device=args.device,
            )
            print(f"{name}: {args.kind} at {len(levels)} levels")
        return

    pattern = f"{args.splits_glob}/{args.member}/run.json"
    run_dirs = sorted(path.parent for path in args.runs.glob(pattern))
    if not run_dirs:
        raise SystemExit(f"no runs '{args.member}' below {args.runs}")
    for run_dir in run_dirs:
        run_perturbation(
            args.kind,
            args.levels,
            run_dir,
            dataset,
            splits[run_dir.parent.name],
            args.out,
            seed=args.seed,
            device=args.device,
        )
        print(f"{run_dir.parent.name}: {args.kind} at {len(args.levels)} levels")


if __name__ == "__main__":
    main()

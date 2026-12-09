"""Compare calibration methods on stored runs (Reviewer 1, comment 2.2).

For every split, each method is fitted on the ``calib`` role (optionally on a
random fraction of it) and applied to the ``test`` role. Test predictions of
all splits are pooled, so every account is calibrated by a calibrator that never
saw it. Reported per method and calibration-set fraction: accuracy, macro-F1
(non-scaling methods can change the predicted class), NLL, Brier score, ECE
(equal width and equal mass), classwise ECE and the debiased squared ECE, with
stratified-bootstrap intervals for NLL and ECE and a paired bootstrap of the NLL
difference to temperature scaling.

Shrinking the calibration set shows how quickly methods with many parameters
(matrix scaling, learned ensembles) overfit compared with one-parameter
temperature scaling.

Command line::

    python -m ethau.calibration.study --runs results/ethau_static/grouped --member seed0 \\
        --methods all --fractions 0.25 0.5 1.0 --out results/calibration_ethau_grouped.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from ethau.calibration.methods import CALIBRATORS, log_mean_probs, make_calibrator
from ethau.metrics.calibration import (
    brier_score,
    classwise_ece,
    debiased_squared_ece,
    expected_calibration_error,
    negative_log_likelihood,
)
from ethau.metrics.stats import bootstrap_ci, paired_bootstrap
from ethau.predictions import PredictionSet
from ethau.runs import iter_runs
from ethau.utils.seed import make_rng

__all__ = ["REPORTED_METHODS", "calibration_study", "fit_on_calib"]

#: Methods compared by default (the in-sample ensemble is added only on request).
REPORTED_METHODS: tuple[str, ...] = tuple(
    name for name in CALIBRATORS if name != "ensemble_learned_insample"
)


def fit_on_calib(
    method: str,
    calib: PredictionSet,
    *,
    fraction: float = 1.0,
    seed: int = 0,
) -> Any:
    """Fit ``method`` on the calibration predictions (or a random fraction of them).

    The subsample keeps at least one account of every class present.
    """
    if calib.is_ood.any():
        raise ValueError("the calibration role must not contain out-of-distribution accounts")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    z, labels = log_mean_probs(calib.probs()), calib.labels
    if fraction < 1.0:
        rng = make_rng(seed, "calib-subsample", str(calib.meta["split"]), f"{fraction:g}")
        keep = rng.permutation(len(labels))[: max(2, int(round(fraction * len(labels))))]
        for label in np.unique(labels):
            if not np.isin(label, labels[keep]):
                keep = np.append(keep, rng.choice(np.flatnonzero(labels == label)))
        z, labels = z[keep], labels[keep]
    return make_calibrator(method).fit(z, labels)


def _metrics(probs: np.ndarray, labels: np.ndarray, n_classes: int) -> dict[str, float]:
    predicted = probs.argmax(axis=1)
    return {
        "accuracy": float((predicted == labels).mean()),
        "macro_f1": float(
            f1_score(
                labels, predicted, labels=np.arange(n_classes), average="macro", zero_division=0
            )
        ),
        "nll": negative_log_likelihood(probs, labels),
        "brier": brier_score(probs, labels),
        "ece": expected_calibration_error(probs, labels),
        "ece_equal_mass": expected_calibration_error(probs, labels, scheme="equal_mass"),
        "classwise_ece": classwise_ece(probs, labels),
        "debiased_squared_ece": debiased_squared_ece(probs, labels),
    }


def calibration_study(
    runs_dir: str | Path,
    member: str,
    *,
    methods: Sequence[str] = REPORTED_METHODS,
    fractions: Sequence[float] = (1.0,),
    n_boot: int = 1000,
    seed: int = 0,
    splits_glob: str = "*",
) -> dict[str, Any]:
    """Fit every method on every split's calibration role and evaluate the pooled test role.

    ``splits_glob`` selects the splits (one cross-fitting repetition, e.g.
    ``"kfold_r0_*"``); a test account must not occur in two selected splits.

    Returns:
        ``{"methods": {method: {fraction: metrics}}, "parameters": {...},
        "n_test": ..., "splits": [...], "experiment": ...}``. Each metrics entry
        holds the point estimates, ``intervals`` for NLL and ECE and, for methods
        other than temperature scaling, ``nll_minus_temperature`` (paired
        bootstrap; negative means better than temperature scaling).
    """
    unknown = [name for name in methods if name not in CALIBRATORS]
    if unknown:
        raise KeyError(f"unknown calibrators {unknown}")
    runs = list(iter_runs(runs_dir, member, splits_glob=splits_glob))
    test_ids = np.concatenate([roles["test"].ids for _, roles in runs])
    if len(set(test_ids.tolist())) != len(test_ids):
        raise ValueError("a test account occurs in several splits; select one repetition")
    labels = np.concatenate([roles["test"].labels for _, roles in runs])
    if (labels < 0).any():
        raise ValueError("the test role must not contain out-of-distribution accounts")
    n_classes = runs[0][1]["test"].n_classes
    test_z = [log_mean_probs(roles["test"].probs()) for _, roles in runs]

    def pooled(method: str, fraction: float) -> tuple[np.ndarray, list[dict[str, Any]]]:
        parts, fitted = [], []
        for (name, roles), z in zip(runs, test_z, strict=True):
            calibrator = fit_on_calib(method, roles["calib"], fraction=fraction, seed=seed)
            parts.append(calibrator.predict_proba(z))
            fitted.append({"split": name, **calibrator.describe()})
        return np.concatenate(parts), fitted

    def interval(metric: Any, probs: np.ndarray) -> dict[str, float]:
        return bootstrap_ci(metric, probs, labels, n_boot=n_boot, seed=seed, strata=labels)

    results: dict[str, dict[str, Any]] = {}
    parameters: dict[str, Any] = {}
    for fraction in fractions:
        reference, _ = pooled("temperature", fraction)
        for method in methods:
            probs, fitted = pooled(method, fraction)
            entry: dict[str, Any] = _metrics(probs, labels, n_classes)
            entry["intervals"] = {
                "nll": interval(negative_log_likelihood, probs),
                "ece": interval(expected_calibration_error, probs),
            }
            if method != "temperature":
                entry["nll_minus_temperature"] = paired_bootstrap(
                    negative_log_likelihood,
                    (probs, labels),
                    (reference, labels),
                    n_boot=n_boot,
                    seed=seed,
                    strata=labels,
                )
            results.setdefault(method, {})[f"{fraction:g}"] = entry
            if fraction == max(fractions):
                parameters[method] = fitted
    first = runs[0][1]["test"]
    return {
        "experiment": first.meta["experiment"],
        "member": member,
        "splits": [name for name, _ in runs],
        "n_test": int(len(labels)),
        "class_names": list(first.class_names),
        "fractions": [float(f) for f in fractions],
        "methods": results,
        "parameters": parameters,
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Compare calibration methods on stored runs.")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--member", default="seed0")
    parser.add_argument("--methods", nargs="+", default=["all"])
    parser.add_argument("--fractions", type=float, nargs="+", default=[1.0])
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--splits-glob", default="*", help="e.g. 'kfold_r0_*'")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    methods = list(REPORTED_METHODS) if args.methods == ["all"] else args.methods
    study = calibration_study(
        args.runs,
        args.member,
        methods=methods,
        fractions=args.fractions,
        n_boot=args.n_boot,
        seed=args.seed,
        splits_glob=args.splits_glob,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + ".tmp")
    temporary.write_text(
        json.dumps(study, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, args.out)
    top = f"{max(args.fractions):g}"
    print(f"{study['experiment']}: {study['n_test']} test accounts, calibration fraction {top}")
    for method in methods:
        row = study["methods"][method][top]
        print(
            f"  {method:26s} NLL {row['nll']:.4f}  ECE {row['ece']:.4f}  "
            f"classwise {row['classwise_ece']:.4f}  macro-F1 {row['macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()

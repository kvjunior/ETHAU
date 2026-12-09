"""Compute all evaluation metrics from stored test predictions.

The input is one or more prediction files of the ``test`` role. Several files
(the folds of one cross-fitting repetition) are pooled first, so every metric is
computed once over all accounts, each predicted by a model that never saw it.

The probabilities evaluated here are the *uncalibrated* means over the
stochastic passes. Calibrated probabilities are evaluated by the calibration
module, which fits its calibrators on the ``calib`` role.

Command line::

    python -m ethau.evaluate \\
        --predictions results/ethau_static/grouped/kfold_r0_f*/seed0/test.npz \\
        --out results/ethau_static/grouped/metrics_r0_seed0.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

from ethau.metrics.calibration import (
    brier_score,
    classwise_ece,
    debiased_squared_ece,
    expected_calibration_error,
    maximum_calibration_error,
    negative_log_likelihood,
)
from ethau.metrics.classification import classification_report
from ethau.metrics.ood import failure_detection
from ethau.metrics.selective import selective_summary, zero_one_loss
from ethau.metrics.stats import bootstrap_ci
from ethau.predictions import PredictionSet, load_predictions, pool_predictions
from ethau.uncertainty.decomposition import SCORE_NAMES, decompose

__all__ = ["evaluate_predictions"]


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats by ``None`` so that the result is valid JSON."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def evaluate_predictions(
    predictions: PredictionSet,
    *,
    n_bins: int = 15,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate the test predictions of one model.

    Args:
        predictions: Test predictions without out-of-distribution accounts.
        n_bins: Number of bins of the binned calibration errors.
        n_boot: Number of bootstrap resamples of the confidence intervals.
        seed: Seed of the bootstrap.

    Returns:
        A JSON-serialisable dictionary with the sections

        ``classification``  accuracy, macro and per-class precision/recall/F1/AUROC
        ``calibration``     NLL, Brier score and binned calibration errors
        ``uncertainty``     mean total/aleatoric/epistemic uncertainty and the
                            rank correlation between the latter two
        ``scores``          for every uncertainty score: AURC, E-AURC, AUGRC and
                            failure-detection AUROC/AUPR/FPR@95
        ``intervals``       stratified-bootstrap 95 % intervals of accuracy,
                            macro-F1, NLL and ECE
        ``provenance``      counts and the metadata of the predictions

        Undefined values (for example a rank correlation of a constant) are
        ``None``.

    Raises:
        ValueError: If the predictions contain out-of-distribution accounts.
    """
    if predictions.is_ood.any():
        raise ValueError("evaluate in-distribution accounts only; split off the 'ood' role first")
    labels = predictions.labels
    n_classes = predictions.n_classes
    result = decompose(predictions.probs())
    probs, predicted = result.mean_probs, result.prediction

    def macro_f1(true: np.ndarray, pred: np.ndarray) -> float:
        return float(
            f1_score(true, pred, labels=np.arange(n_classes), average="macro", zero_division=0)
        )

    def accuracy(true: np.ndarray, pred: np.ndarray) -> float:
        return float((true == pred).mean())

    def ece(prob: np.ndarray, true: np.ndarray) -> float:
        return expected_calibration_error(prob, true, n_bins)

    losses = zero_one_loss(labels, predicted)
    scores: dict[str, Any] = {}
    for name in SCORE_NAMES:
        score = result.score(name)
        scores[name] = {
            **selective_summary(losses, score),
            "failure_detection": failure_detection(score, labels, predicted),
        }

    if np.ptp(result.aleatoric) > 0 and np.ptp(result.epistemic) > 0:
        rank_correlation = float(spearmanr(result.aleatoric, result.epistemic).statistic)
    else:
        rank_correlation = float("nan")

    def interval(metric: Callable[..., float], *arrays: np.ndarray) -> dict[str, float]:
        return bootstrap_ci(metric, *arrays, n_boot=n_boot, seed=seed, strata=labels)

    output = {
        "classification": classification_report(
            labels, predicted, n_classes, probs=probs, class_names=predictions.class_names
        ),
        "calibration": {
            "nll": negative_log_likelihood(probs, labels),
            "brier": brier_score(probs, labels),
            "ece": expected_calibration_error(probs, labels, n_bins),
            "ece_equal_mass": expected_calibration_error(probs, labels, n_bins, "equal_mass"),
            "classwise_ece": classwise_ece(probs, labels, n_bins),
            "debiased_squared_ece": debiased_squared_ece(probs, labels, n_bins),
            "mce": maximum_calibration_error(probs, labels, n_bins),
            "n_bins": n_bins,
        },
        "uncertainty": {
            "mean_total": float(result.total.mean()),
            "mean_aleatoric": float(result.aleatoric.mean()),
            "mean_epistemic": float(result.epistemic.mean()),
            "spearman_aleatoric_epistemic": rank_correlation,
        },
        "scores": scores,
        "intervals": {
            "accuracy": interval(accuracy, labels, predicted),
            "macro_f1": interval(macro_f1, labels, predicted),
            "nll": interval(negative_log_likelihood, probs, labels),
            "ece": interval(ece, probs, labels),
        },
        "provenance": {
            "n_accounts": predictions.n_accounts,
            "n_passes": predictions.n_passes,
            "class_names": list(predictions.class_names),
            "meta": dict(predictions.meta),
        },
    }
    safe: dict[str, Any] = _json_safe(output)
    return safe


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Evaluate stored test predictions.")
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="output .json file")
    parser.add_argument("--n-bins", type=int, default=15)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    loaded = [load_predictions(path) for path in args.predictions]
    pooled = loaded[0] if len(loaded) == 1 else pool_predictions(loaded)
    metrics = evaluate_predictions(pooled, n_bins=args.n_bins, n_boot=args.n_boot, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=1, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, args.out)

    interval = metrics["intervals"]["macro_f1"]
    print(
        f"{metrics['provenance']['n_accounts']} accounts: "
        f"macro-F1 {interval['estimate']:.4f} [{interval['lower']:.4f}, {interval['upper']:.4f}], "
        f"accuracy {metrics['classification']['accuracy']:.4f}, "
        f"NLL {metrics['calibration']['nll']:.4f}, ECE {metrics['calibration']['ece']:.4f}, "
        f"AUGRC(epistemic) {metrics['scores']['epistemic']['augrc']:.4f}"
    )


if __name__ == "__main__":
    main()

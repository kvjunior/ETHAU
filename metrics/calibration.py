"""Calibration metrics.

Proper scoring rules (negative log-likelihood and Brier score) are the primary
measures: they need no binning and cannot be improved by reporting less
informative probabilities. The binned errors (ECE and variants) are reported next
to them because they are the convention in the literature, with these caveats.

* The plug-in ECE is biased upwards, and the bias grows with the number of bins
  and shrinks with the sample size (Kumar et al., NeurIPS 2019; Roelofs et al.,
  AISTATS 2022). On a few hundred test accounts a difference of one or two
  hundredths between methods can be estimation noise. Always report it with a
  bootstrap confidence interval (``ethau.metrics.stats.bootstrap_ci``) and fix
  the number of bins before looking at the results.
* Top-label ECE only examines the predicted class. :func:`classwise_ece` examines
  every class probability (Kull et al., NeurIPS 2019; Nixon et al., CVPR-W 2019).
* :func:`debiased_squared_ece` removes the leading bias term and is the quantity
  to use when comparing calibrators on small samples.

All functions take calibrated or uncalibrated probabilities of shape ``[N, C]``
(for stochastic models, the mean over passes) and labels of shape ``[N]``.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from ethau.metrics._validate import check_probs

__all__ = [
    "brier_score",
    "classwise_ece",
    "debiased_squared_ece",
    "expected_calibration_error",
    "maximum_calibration_error",
    "negative_log_likelihood",
    "reliability_diagram",
]

Scheme = Literal["equal_width", "equal_mass"]


def _assign_bins(confidence: np.ndarray, n_bins: int, scheme: str) -> np.ndarray:
    """Return the bin index in ``[0, n_bins)`` of every confidence value."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    if scheme == "equal_width":
        # Bins are (e_k, e_{k+1}] for the edges e = linspace(0, 1, B + 1), the
        # convention of Guo et al. (ICML 2017); a confidence of zero goes to the
        # first bin. Comparing against the edges themselves (instead of computing
        # ceil(confidence * B)) keeps values such as 0.7 in the bin that ends there.
        interior_edges = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        return np.searchsorted(interior_edges, confidence, side="left").astype(np.int64)
    if scheme == "equal_mass":
        # Bins hold (almost) equally many accounts; ties are split by input order.
        ranks = np.empty(len(confidence), dtype=np.int64)
        ranks[np.argsort(confidence, kind="stable")] = np.arange(len(confidence))
        return ranks * n_bins // len(confidence)
    raise ValueError(f"unknown binning scheme '{scheme}'")


def _bin_statistics(
    confidence: np.ndarray,
    outcome: np.ndarray,
    n_bins: int,
    scheme: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-bin count, mean confidence and mean outcome (NaN means for empty bins)."""
    bins = _assign_bins(confidence, n_bins, scheme)
    count = np.bincount(bins, minlength=n_bins).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_confidence = np.bincount(bins, weights=confidence, minlength=n_bins) / count
        mean_outcome = np.bincount(bins, weights=outcome, minlength=n_bins) / count
    return count, mean_confidence, mean_outcome


def _top_label(probs: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    return confidence, correct


def reliability_diagram(
    probs: ArrayLike,
    labels: ArrayLike,
    n_bins: int = 15,
    scheme: Scheme = "equal_width",
) -> dict[str, Any]:
    """Data of the top-label reliability diagram.

    Returns:
        ``count``, ``confidence`` and ``accuracy`` per bin (lists of length
        ``n_bins``; the two means are NaN for empty bins), and ``n``.
    """
    prob_array, label_array = check_probs(probs, labels)
    confidence, correct = _top_label(prob_array, label_array)
    count, mean_confidence, mean_accuracy = _bin_statistics(confidence, correct, n_bins, scheme)
    return {
        "n": int(len(label_array)),
        "count": count.astype(np.int64).tolist(),
        "confidence": mean_confidence.tolist(),
        "accuracy": mean_accuracy.tolist(),
    }


def expected_calibration_error(
    probs: ArrayLike,
    labels: ArrayLike,
    n_bins: int = 15,
    scheme: Scheme = "equal_width",
) -> float:
    """Top-label expected calibration error.

    ``ECE = sum_b (n_b / n) * |accuracy_b - confidence_b|`` over the non-empty
    bins of the maximum predicted probability.
    """
    prob_array, label_array = check_probs(probs, labels)
    confidence, correct = _top_label(prob_array, label_array)
    count, mean_confidence, mean_accuracy = _bin_statistics(confidence, correct, n_bins, scheme)
    filled = count > 0
    gaps = np.abs(mean_accuracy[filled] - mean_confidence[filled])
    return float((count[filled] / count.sum() * gaps).sum())


def maximum_calibration_error(
    probs: ArrayLike,
    labels: ArrayLike,
    n_bins: int = 15,
    scheme: Scheme = "equal_width",
) -> float:
    """Largest ``|accuracy_b - confidence_b|`` over the non-empty bins.

    The maximum is taken over bins of any size, so it is noisy on small samples.
    """
    prob_array, label_array = check_probs(probs, labels)
    confidence, correct = _top_label(prob_array, label_array)
    count, mean_confidence, mean_accuracy = _bin_statistics(confidence, correct, n_bins, scheme)
    filled = count > 0
    return float(np.abs(mean_accuracy[filled] - mean_confidence[filled]).max())


def classwise_ece(
    probs: ArrayLike,
    labels: ArrayLike,
    n_bins: int = 15,
    scheme: Scheme = "equal_width",
) -> float:
    """Classwise expected calibration error.

    For every class ``c`` the probability assigned to ``c`` is binned and compared
    with the frequency of ``c`` in the bin; the result is the mean over classes of
    ``sum_b (n_b / n) * |frequency_b - probability_b|``.
    """
    prob_array, label_array = check_probs(probs, labels)
    n_accounts, n_classes = prob_array.shape
    total = 0.0
    for index in range(n_classes):
        outcome = (label_array == index).astype(np.float64)
        count, mean_probability, frequency = _bin_statistics(
            prob_array[:, index], outcome, n_bins, scheme
        )
        filled = count > 0
        gaps = np.abs(frequency[filled] - mean_probability[filled])
        total += float((count[filled] / n_accounts * gaps).sum())
    return total / n_classes


def debiased_squared_ece(
    probs: ArrayLike,
    labels: ArrayLike,
    n_bins: int = 15,
    scheme: Scheme = "equal_mass",
) -> float:
    """Bias-corrected estimate of the squared top-label calibration error.

    The plug-in estimate ``sum_b (n_b / n) * (accuracy_b - confidence_b)^2`` is
    positive even for a perfectly calibrated model, because ``accuracy_b`` is an
    average of ``n_b`` random outcomes. Following Kumar et al. (NeurIPS 2019),
    the sampling variance of that average, ``accuracy_b * (1 - accuracy_b) /
    (n_b - 1)``, is subtracted in every bin with at least two accounts.

    The result is on the squared scale and can be slightly negative; that is
    expected of an (approximately) unbiased estimator and must not be clipped
    before averaging over runs. The correction treats the mean confidence of a
    bin as fixed, which is accurate when bins are narrow.
    """
    prob_array, label_array = check_probs(probs, labels)
    confidence, correct = _top_label(prob_array, label_array)
    count, mean_confidence, mean_accuracy = _bin_statistics(confidence, correct, n_bins, scheme)
    filled = count > 0
    squared_gap = (mean_accuracy[filled] - mean_confidence[filled]) ** 2
    variance = np.zeros_like(squared_gap)
    correctable = count[filled] > 1
    accuracy = mean_accuracy[filled][correctable]
    variance[correctable] = accuracy * (1.0 - accuracy) / (count[filled][correctable] - 1.0)
    return float((count[filled] / count.sum() * (squared_gap - variance)).sum())


def negative_log_likelihood(probs: ArrayLike, labels: ArrayLike, eps: float = 1e-12) -> float:
    """Mean negative log-probability of the true class, in nats.

    Probabilities are clipped at ``eps`` so that a single zero does not make the
    score infinite.
    """
    prob_array, label_array = check_probs(probs, labels)
    true_class = prob_array[np.arange(len(label_array)), label_array]
    return float(-np.log(np.clip(true_class, eps, 1.0)).mean())


def brier_score(probs: ArrayLike, labels: ArrayLike) -> float:
    """Multi-class Brier score: mean squared distance to the one-hot label.

    Ranges from 0 (perfect) to 2 (certain and wrong).
    """
    prob_array, label_array = check_probs(probs, labels)
    one_hot = np.zeros_like(prob_array)
    one_hot[np.arange(len(label_array)), label_array] = 1.0
    return float(((prob_array - one_hot) ** 2).sum(axis=1).mean())

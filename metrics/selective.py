"""Selective-prediction metrics.

A selective classifier accepts an account when its uncertainty score is at most
a threshold and otherwise defers it to a human analyst. With a per-account loss
``l_i`` (0/1 error, or a misclassification cost) and the accounts ordered from
the least to the most uncertain, accepting the first ``k`` of ``n`` accounts gives

    coverage           k / n
    selective risk     (l_1 + ... + l_k) / k    mean loss among accepted accounts
    generalized risk   (l_1 + ... + l_k) / n    loss of accepted accounts, per
                                                account of the whole population

Three summaries over all coverage levels are provided.

``aurc``    Area under the risk-coverage curve (Geifman et al., ICLR 2019).
``e_aurc``  Excess AURC over the best possible ordering of the same losses.
``augrc``   Area under the generalized-risk curve (Traub et al., NeurIPS 2024):
            the average rate of *undetected* failures. Unlike AURC it does not
            over-weight the low-coverage region, and it is the summary to prefer
            when ranking uncertainty scores.

Lower is better for all three.

Ties in the score are handled exactly: accounts with equal scores cannot be
separated by a threshold, so each of them is given the mean loss of its tie
group. This equals the expectation over random tie-breaking and makes every
quantity independent of the input order.

The values computed here describe the accounts they are computed on. Choosing a
threshold on one set and guaranteeing its risk on future accounts is a separate
statistical problem, handled in ``ethau.selective``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ethau.metrics._validate import check_scores

__all__ = [
    "at_threshold",
    "augrc",
    "aurc",
    "e_aurc",
    "risk_coverage_curve",
    "selective_summary",
    "zero_one_loss",
]


def zero_one_loss(labels: ArrayLike, predictions: ArrayLike) -> np.ndarray:
    """Per-account 0/1 loss: one where the prediction is wrong."""
    true = np.asarray(labels)
    pred = np.asarray(predictions)
    if true.ndim != 1 or true.shape != pred.shape or true.size == 0:
        raise ValueError("labels and predictions must be non-empty 1-D arrays of equal length")
    return (true != pred).astype(np.float64)


def _prepare(losses: ArrayLike, scores: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Order by ascending score and average the losses within tie groups."""
    loss_array, score_array = check_scores(losses, scores)
    if loss_array.min() < 0.0:
        raise ValueError("losses must be non-negative")
    order = np.argsort(score_array, kind="stable")
    sorted_scores = score_array[order]
    sorted_losses = loss_array[order]
    group = np.concatenate(([0], np.cumsum(np.diff(sorted_scores) != 0)))
    group_mean = np.bincount(group, weights=sorted_losses) / np.bincount(group)
    return sorted_scores, group_mean[group]


def risk_coverage_curve(losses: ArrayLike, scores: ArrayLike) -> dict[str, np.ndarray]:
    """Risk-coverage curve of an uncertainty score.

    Args:
        losses: Non-negative per-account losses, shape ``[N]``.
        scores: Uncertainty scores, shape ``[N]``; larger means less reliable.

    Returns:
        Arrays of length ``N``: ``coverage`` (``k / N`` for ``k = 1..N``),
        ``threshold`` (the score of the ``k``-th accepted account),
        ``selective_risk`` and ``generalized_risk``. Inside a tie group the
        values are expectations under random tie-breaking; only the last point of
        each group corresponds to a threshold.
    """
    sorted_scores, sorted_losses = _prepare(losses, scores)
    n = len(sorted_losses)
    cumulative = np.cumsum(sorted_losses)
    accepted = np.arange(1, n + 1, dtype=np.float64)
    return {
        "coverage": accepted / n,
        "threshold": sorted_scores,
        "selective_risk": cumulative / accepted,
        "generalized_risk": cumulative / n,
    }


def aurc(losses: ArrayLike, scores: ArrayLike) -> float:
    """Area under the risk-coverage curve: mean selective risk over ``k = 1..N``."""
    return float(risk_coverage_curve(losses, scores)["selective_risk"].mean())


def e_aurc(losses: ArrayLike, scores: ArrayLike) -> float:
    """Excess AURC over the oracle that accepts accounts in order of increasing loss.

    Zero means the score orders the accounts as well as is possible for these
    losses. Subtracting the oracle removes most of the dependence of AURC on the
    accuracy of the classifier, which makes different models more comparable.
    """
    loss_array, _ = check_scores(losses, scores)
    return aurc(loss_array, scores) - aurc(loss_array, loss_array)


def augrc(losses: ArrayLike, scores: ArrayLike) -> float:
    """Area under the generalized-risk curve: mean generalized risk over ``k = 1..N``.

    For 0/1 losses with accuracy ``a`` and failure-detection AUROC ``A`` this is
    ``(1 - A) * a * (1 - a) + (1 - a)^2 / 2`` up to a term of order ``1 / N``.
    """
    return float(risk_coverage_curve(losses, scores)["generalized_risk"].mean())


def at_threshold(losses: ArrayLike, scores: ArrayLike, threshold: float) -> dict[str, float]:
    """Coverage and risks when accounts with ``score <= threshold`` are accepted.

    Returns:
        ``coverage``, ``selective_risk`` (NaN if nothing is accepted),
        ``generalized_risk``, ``n_accepted`` and ``n_deferred``.
    """
    loss_array, score_array = check_scores(losses, scores)
    if loss_array.min() < 0.0:
        raise ValueError("losses must be non-negative")
    accepted = score_array <= threshold
    n_accepted = int(accepted.sum())
    n = len(loss_array)
    accepted_loss = float(loss_array[accepted].sum())
    return {
        "coverage": n_accepted / n,
        "selective_risk": accepted_loss / n_accepted if n_accepted else float("nan"),
        "generalized_risk": accepted_loss / n,
        "n_accepted": float(n_accepted),
        "n_deferred": float(n - n_accepted),
    }


def selective_summary(losses: ArrayLike, scores: ArrayLike) -> dict[str, float]:
    """AURC, E-AURC, AUGRC and the full-coverage risk of an uncertainty score."""
    loss_array, _ = check_scores(losses, scores)
    return {
        "aurc": aurc(loss_array, scores),
        "e_aurc": e_aurc(loss_array, scores),
        "augrc": augrc(loss_array, scores),
        "risk_full_coverage": float(loss_array.mean()),
    }

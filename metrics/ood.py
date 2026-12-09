"""Detection metrics for uncertainty scores.

An uncertainty score is useful if it is larger for the accounts that should not
be trusted. Two detection problems are evaluated with the same metrics:

* failure detection - positives are the misclassified accounts;
* out-of-distribution detection - positives are accounts of a class the model
  was never trained on (see ``ethau.data.splits.leave_one_class_out``).

In both cases a *larger* score must indicate a positive.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from ethau.metrics._validate import check_scores

__all__ = ["detection_metrics", "failure_detection", "ood_detection"]


def detection_metrics(scores: ArrayLike, positive: ArrayLike) -> dict[str, float]:
    """AUROC, AUPR and FPR at 95 % TPR of a score for a binary detection problem.

    Args:
        scores: Scores, shape ``[N]``; larger means more likely positive.
        positive: Boolean array, shape ``[N]``; true for the accounts to detect.

    Returns:
        ``auroc`` (0.5 is chance; ties count one half), ``aupr`` (average
        precision; its chance level is ``prevalence``), ``fpr_at_95_tpr`` (the
        fraction of negatives flagged when at least 95 % of the positives are),
        ``prevalence``, ``n_positive`` and ``n_negative``. The three detection
        metrics are NaN when only one class is present.
    """
    (score_array,) = check_scores(scores)
    target = np.asarray(positive)
    if target.dtype != np.bool_ or target.shape != score_array.shape:
        raise ValueError("positive must be a boolean array aligned with scores")
    n_positive = int(target.sum())
    n_negative = int(len(target) - n_positive)
    result = {
        "auroc": float("nan"),
        "aupr": float("nan"),
        "fpr_at_95_tpr": float("nan"),
        "prevalence": n_positive / len(target),
        "n_positive": float(n_positive),
        "n_negative": float(n_negative),
    }
    if n_positive == 0 or n_negative == 0:
        return result
    false_positive_rate, true_positive_rate, _ = roc_curve(
        target, score_array, drop_intermediate=False
    )
    result["auroc"] = float(roc_auc_score(target, score_array))
    result["aupr"] = float(average_precision_score(target, score_array))
    result["fpr_at_95_tpr"] = float(false_positive_rate[true_positive_rate >= 0.95].min())
    return result


def failure_detection(
    scores: ArrayLike, labels: ArrayLike, predictions: ArrayLike
) -> dict[str, float]:
    """Detection metrics with the misclassified accounts as positives."""
    true = np.asarray(labels)
    pred = np.asarray(predictions)
    if true.ndim != 1 or true.shape != pred.shape:
        raise ValueError("labels and predictions must be 1-D arrays of equal length")
    return detection_metrics(scores, true != pred)


def ood_detection(scores_in: ArrayLike, scores_out: ArrayLike) -> dict[str, float]:
    """Detection metrics with out-of-distribution accounts as positives.

    Args:
        scores_in: Scores of in-distribution accounts (test role).
        scores_out: Scores of out-of-distribution accounts (withheld class).
    """
    (inside,) = check_scores(scores_in)
    (outside,) = check_scores(scores_out)
    scores = np.concatenate([inside, outside])
    positive = np.concatenate(
        [np.zeros(len(inside), dtype=bool), np.ones(len(outside), dtype=bool)]
    )
    return detection_metrics(scores, positive)

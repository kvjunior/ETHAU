"""Classification metrics with a fixed label set.

All averages are taken over an explicit list of classes, so a class that happens
to be absent from a subset of accounts cannot silently change what "macro" means.

Macro F1 is the unweighted mean of the per-class F1 scores (the definition used
by scikit-learn and by the related work); it is *not* the harmonic mean of macro
precision and macro recall, and the two differ in general.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from ethau.metrics._validate import check_labels, check_probs

__all__ = ["classification_report", "macro_auroc"]


def macro_auroc(probs: ArrayLike, labels: ArrayLike) -> tuple[float, np.ndarray]:
    """One-vs-rest AUROC per class and its unweighted mean.

    A class without both positive and negative accounts has no defined AUROC; its
    entry is NaN and it is left out of the mean.

    Returns:
        ``(macro, per_class)``; ``macro`` is NaN if no class is defined.
    """
    prob_array, label_array = check_probs(probs, labels)
    n_classes = prob_array.shape[1]
    per_class = np.full(n_classes, np.nan)
    for index in range(n_classes):
        positive = label_array == index
        if positive.any() and not positive.all():
            per_class[index] = roc_auc_score(positive, prob_array[:, index])
    defined = ~np.isnan(per_class)
    macro = float(per_class[defined].mean()) if defined.any() else float("nan")
    return macro, per_class


def classification_report(
    labels: ArrayLike,
    predictions: ArrayLike,
    n_classes: int,
    *,
    probs: ArrayLike | None = None,
    class_names: Sequence[str] | None = None,
    present_only: bool = False,
) -> dict[str, Any]:
    """Compute accuracy, per-class and macro precision/recall/F1, and the confusion matrix.

    Args:
        labels: True class indices, shape ``[N]``.
        predictions: Predicted class indices, shape ``[N]``.
        n_classes: Number of classes ``C``; fixes the label set.
        probs: Optional ``[N, C]`` probabilities; adds one-vs-rest AUROC.
        class_names: Optional names of the classes, used as keys of ``per_class``.
        present_only: If true, macro averages run over the classes that occur in
            ``labels`` only. Use this for subsets (for example, the accepted
            accounts of a selective classifier) in which a class may be absent.
            By default all ``C`` classes are averaged and an absent class counts
            as zero.

    Returns:
        A dictionary with ``n``, ``accuracy``, ``balanced_accuracy``,
        ``macro_precision``, ``macro_recall``, ``macro_f1``, ``weighted_f1``,
        ``per_class`` (precision, recall, f1, support per class),
        ``confusion_matrix`` (rows: true class, columns: predicted class) and,
        if ``probs`` is given, ``macro_auroc`` and per-class ``auroc``.
    """
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2")
    true = check_labels(labels, n_classes, "labels")
    pred = check_labels(predictions, n_classes, "predictions")
    if len(true) != len(pred):
        raise ValueError("labels and predictions must have the same length")
    names = [str(i) for i in range(n_classes)] if class_names is None else list(class_names)
    if len(names) != n_classes or len(set(names)) != n_classes:
        raise ValueError(f"class_names must be {n_classes} distinct names")

    class_ids = np.arange(n_classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=class_ids, zero_division=0
    )
    present = support > 0
    averaged = present if present_only else np.ones(n_classes, dtype=bool)

    report: dict[str, Any] = {
        "n": int(len(true)),
        "accuracy": float((true == pred).mean()),
        # Mean recall over the classes that occur; equals scikit-learn's definition.
        "balanced_accuracy": float(recall[present].mean()),
        "macro_precision": float(precision[averaged].mean()),
        "macro_recall": float(recall[averaged].mean()),
        "macro_f1": float(f1[averaged].mean()),
        "weighted_f1": float((f1 * support).sum() / support.sum()),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(names)
        },
        "confusion_matrix": confusion_matrix(true, pred, labels=class_ids).tolist(),
    }
    if probs is not None:
        macro, per_class = macro_auroc(probs, true)
        report["macro_auroc"] = macro
        for index, name in enumerate(names):
            report["per_class"][name]["auroc"] = float(per_class[index])
    return report

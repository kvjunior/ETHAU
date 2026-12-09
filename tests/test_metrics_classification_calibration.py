"""Tests for ethau.metrics.classification and ethau.metrics.calibration."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ethau.metrics.calibration import (
    brier_score,
    classwise_ece,
    debiased_squared_ece,
    expected_calibration_error,
    maximum_calibration_error,
    negative_log_likelihood,
    reliability_diagram,
)
from ethau.metrics.classification import classification_report, macro_auroc

C = 6
NAMES = ["exchange", "ico-wallet", "mining", "phish-hack", "defi", "bridge"]


def _data(seed: int = 0, n: int = 529) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Imbalanced labels with informative but imperfect probabilities."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(C, size=n, p=[0.32, 0.20, 0.16, 0.11, 0.13, 0.08])
    logits = rng.normal(size=(n, C))
    logits[np.arange(n), labels] += 2.0
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return labels, probs.argmax(axis=1), probs


# ------------------------------------------------------------ classification --


def test_report_matches_scikit_learn() -> None:
    labels, pred, probs = _data()
    report = classification_report(labels, pred, C, probs=probs, class_names=NAMES)
    assert report["n"] == 529
    assert np.isclose(report["accuracy"], (labels == pred).mean())
    assert np.isclose(report["balanced_accuracy"], balanced_accuracy_score(labels, pred))
    assert np.isclose(report["macro_f1"], f1_score(labels, pred, average="macro"))
    assert np.isclose(report["weighted_f1"], f1_score(labels, pred, average="weighted"))
    assert np.isclose(report["macro_precision"], precision_score(labels, pred, average="macro"))
    assert np.isclose(report["macro_recall"], recall_score(labels, pred, average="macro"))
    assert np.isclose(
        report["macro_auroc"], roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    )


def test_macro_values_are_the_means_of_the_per_class_rows() -> None:
    # The property a results table must satisfy: its "macro" row is the mean of its rows.
    labels, pred, probs = _data(1)
    report = classification_report(labels, pred, C, probs=probs, class_names=NAMES)
    rows = report["per_class"]
    for key in ("precision", "recall", "f1", "auroc"):
        mean = np.mean([rows[name][key] for name in NAMES])
        macro_key = "macro_auroc" if key == "auroc" else f"macro_{key}"
        assert np.isclose(report[macro_key], mean)
    # Accuracy is the support-weighted mean of the per-class recalls.
    support = np.array([rows[name]["support"] for name in NAMES])
    recall = np.array([rows[name]["recall"] for name in NAMES])
    assert np.isclose(report["accuracy"], (support * recall).sum() / support.sum())
    assert support.sum() == report["n"]
    matrix = np.array(report["confusion_matrix"])
    assert matrix.shape == (C, C) and np.array_equal(matrix.sum(axis=1), support)
    assert np.isclose(np.trace(matrix) / matrix.sum(), report["accuracy"])


def test_macro_f1_is_not_the_harmonic_mean_of_macro_precision_and_recall() -> None:
    labels, pred, _ = _data(2)
    report = classification_report(labels, pred, C)
    p, r = report["macro_precision"], report["macro_recall"]
    assert not np.isclose(report["macro_f1"], 2 * p * r / (p + r), atol=1e-6)


def test_perfect_predictions() -> None:
    labels = np.arange(C).repeat(5)
    report = classification_report(labels, labels, C)
    assert report["accuracy"] == report["macro_f1"] == report["balanced_accuracy"] == 1.0


def test_absent_class_handling() -> None:
    labels = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 0, 1, 1, 2, 1])
    full = classification_report(labels, pred, 4)
    present = classification_report(labels, pred, 4, present_only=True)
    assert full["per_class"]["3"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    assert np.isclose(full["macro_f1"] * 4, present["macro_f1"] * 3)
    assert np.isclose(present["macro_f1"], f1_score(labels, pred, average="macro"))
    assert np.isclose(full["balanced_accuracy"], balanced_accuracy_score(labels, pred))


def test_macro_auroc_skips_undefined_classes() -> None:
    labels = np.array([0, 0, 1, 1])
    probs = np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.4, 0.5, 0.1], [0.2, 0.7, 0.1]])
    macro, per_class = macro_auroc(probs, labels)
    assert np.isnan(per_class[2]) and per_class[0] == per_class[1] == 1.0 and macro == 1.0
    macro_none, _ = macro_auroc(probs[:2], labels[:2])
    assert np.isnan(macro_none)


def test_classification_validation() -> None:
    with pytest.raises(ValueError, match="n_classes"):
        classification_report([0], [0], 1)
    with pytest.raises(ValueError, match="same length"):
        classification_report([0, 1], [0], 2)
    with pytest.raises(ValueError, match="must lie"):
        classification_report([0, 2], [0, 1], 2)
    with pytest.raises(ValueError, match="integer"):
        classification_report([0.0, 1.0], [0, 1], 2)
    with pytest.raises(ValueError, match="distinct names"):
        classification_report([0, 1], [0, 1], 2, class_names=["a", "a"])
    with pytest.raises(ValueError, match="non-empty"):
        classification_report([], [], 2)


# --------------------------------------------------------------- calibration --


def test_ece_hand_computed_example() -> None:
    # Two bins of five accounts. Bin (0.5, 0.6]: confidence 0.6, accuracy 0.4.
    # Bin (0.9, 1.0]: confidence 1.0, accuracy 0.8.  ECE = 0.5*0.2 + 0.5*0.2 = 0.2.
    probs = np.array([[0.6, 0.4]] * 5 + [[1.0, 0.0]] * 5)
    labels = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 1])
    assert np.isclose(expected_calibration_error(probs, labels, n_bins=10), 0.2)
    assert np.isclose(maximum_calibration_error(probs, labels, n_bins=10), 0.2)
    diagram = reliability_diagram(probs, labels, n_bins=10)
    assert diagram["count"] == [0, 0, 0, 0, 0, 5, 0, 0, 0, 5] and diagram["n"] == 10
    assert np.isclose(diagram["accuracy"][5], 0.4) and np.isclose(diagram["confidence"][9], 1.0)
    assert np.isnan(diagram["accuracy"][0])
    # One bin: |overall accuracy - mean confidence| = |0.6 - 0.8|.
    assert np.isclose(expected_calibration_error(probs, labels, n_bins=1), 0.2)


def test_classwise_ece_hand_computed_example() -> None:
    # Binary, one bin per class: class 0 mean prob 0.8 vs frequency 0.6; class 1: 0.2 vs 0.4.
    probs = np.array([[0.6, 0.4]] * 5 + [[1.0, 0.0]] * 5)
    labels = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 1])
    assert np.isclose(classwise_ece(probs, labels, n_bins=1), 0.2)


def test_bin_edges_are_right_closed() -> None:
    # 0.6 must fall into (0.5, 0.6], not into (0.6, 0.7].
    probs = np.array([[0.6, 0.4], [0.5, 0.5], [1.0, 0.0]])
    counts = reliability_diagram(probs, np.array([0, 0, 0]), n_bins=10)["count"]
    assert counts == [0, 0, 0, 0, 1, 1, 0, 0, 0, 1]


def test_ece_matches_the_reference_loop_implementation() -> None:
    # Reference: the explicit loop over (lower, upper] bins of Guo et al. (2017).
    rng = np.random.default_rng(9)
    grid = np.round(rng.uniform(0.5, 1.0, size=2000), 1)  # many values exactly on bin edges
    confidence = np.where(rng.uniform(size=2000) < 0.5, grid, rng.uniform(0.5, 1.0, size=2000))
    probs = np.column_stack([confidence, 1.0 - confidence])
    labels = (rng.uniform(size=2000) > 0.8).astype(np.int64)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    top = probs.max(axis=1)
    for n_bins in (10, 15, 20):
        edges = np.linspace(0, 1, n_bins + 1)
        reference, counts = 0.0, []
        for lower, upper in zip(edges[:-1], edges[1:], strict=True):
            in_bin = (top > lower) & (top <= upper)
            counts.append(int(in_bin.sum()))
            if in_bin.any():
                reference += in_bin.mean() * abs(correct[in_bin].mean() - top[in_bin].mean())
        assert reliability_diagram(probs, labels, n_bins)["count"] == counts
        assert np.isclose(expected_calibration_error(probs, labels, n_bins), reference, atol=1e-12)


def test_equal_mass_bins_hold_equal_counts() -> None:
    labels, _, probs = _data(3, n=600)
    counts = reliability_diagram(probs, labels, n_bins=15, scheme="equal_mass")["count"]
    assert counts == [40] * 15
    assert 0.0 <= expected_calibration_error(probs, labels, scheme="equal_mass") <= 1.0


def test_calibrated_model_has_small_ece_and_overconfident_model_does_not() -> None:
    rng = np.random.default_rng(4)
    n = 200_000
    confidence = rng.uniform(0.5, 1.0, size=n)
    labels = (rng.uniform(size=n) > confidence).astype(np.int64)  # class 0 w.p. confidence
    probs = np.column_stack([confidence, 1.0 - confidence])
    assert expected_calibration_error(probs, labels) < 0.01
    assert classwise_ece(probs, labels) < 0.01
    sharpened = probs**3 / (probs**3).sum(axis=1, keepdims=True)
    assert expected_calibration_error(sharpened, labels) > 0.08


def test_debiased_squared_ece_removes_the_small_sample_bias() -> None:
    rng = np.random.default_rng(5)
    plug_in, debiased = [], []
    for _ in range(400):
        confidence = rng.uniform(0.5, 1.0, size=300)
        labels = (rng.uniform(size=300) > confidence).astype(np.int64)
        probs = np.column_stack([confidence, 1.0 - confidence])
        diagram = reliability_diagram(probs, labels, 15, "equal_mass")
        count = np.array(diagram["count"])
        gap = np.array(diagram["accuracy"]) - np.array(diagram["confidence"])
        plug_in.append(float((count / count.sum() * gap**2).sum()))
        debiased.append(debiased_squared_ece(probs, labels, 15))
    # The model is perfectly calibrated: the true squared error is zero.
    assert np.mean(plug_in) > 0.005
    assert abs(np.mean(debiased)) < 0.1 * np.mean(plug_in)
    assert min(debiased) < 0.0  # an unbiased estimator of zero must sometimes be negative


def test_debiased_squared_ece_detects_real_miscalibration() -> None:
    rng = np.random.default_rng(6)
    confidence = rng.uniform(0.5, 1.0, size=5000)
    labels = (rng.uniform(size=5000) > confidence).astype(np.int64)
    probs = np.column_stack([confidence, 1.0 - confidence])
    sharpened = probs**3 / (probs**3).sum(axis=1, keepdims=True)
    assert (
        debiased_squared_ece(sharpened, labels) > 0.005 > abs(debiased_squared_ece(probs, labels))
    )


def test_debiased_squared_ece_with_single_account_bins() -> None:
    probs = np.array([[0.9, 0.1], [0.6, 0.4]])
    labels = np.array([0, 1])
    # Two bins of one account: no correction possible, plug-in value is returned.
    expected = 0.5 * (1 - 0.9) ** 2 + 0.5 * (0 - 0.6) ** 2
    assert np.isclose(debiased_squared_ece(probs, labels, n_bins=2), expected)


def test_nll_and_brier_match_references() -> None:
    labels, _, probs = _data(7)
    assert np.isclose(
        negative_log_likelihood(probs, labels), log_loss(labels, probs, labels=range(C))
    )
    one_hot = np.eye(C)[labels]
    assert np.isclose(brier_score(probs, labels), ((probs - one_hot) ** 2).sum(axis=1).mean())
    perfect = np.eye(C)[labels]
    assert brier_score(perfect, labels) == 0.0 and negative_log_likelihood(perfect, labels) == 0.0
    wrong = np.eye(C)[(labels + 1) % C]
    assert np.isclose(brier_score(wrong, labels), 2.0)
    assert np.isclose(negative_log_likelihood(wrong, labels), -np.log(1e-12))


def test_calibration_metrics_are_invariant_to_account_order() -> None:
    labels, _, probs = _data(8)
    order = np.random.default_rng(0).permutation(len(labels))
    for metric in (
        expected_calibration_error,
        maximum_calibration_error,
        classwise_ece,
        negative_log_likelihood,
        brier_score,
    ):
        assert np.isclose(metric(probs, labels), metric(probs[order], labels[order]))


def test_calibration_validation() -> None:
    probs = np.array([[0.6, 0.4], [0.3, 0.7]])
    labels = np.array([0, 1])
    with pytest.raises(ValueError, match="sum to one"):
        expected_calibration_error(probs * 2, labels)
    with pytest.raises(ValueError, match="shape"):
        expected_calibration_error(probs[0], labels)
    with pytest.raises(ValueError, match="same length"):
        expected_calibration_error(probs, labels[:1])
    with pytest.raises(ValueError, match="must lie"):
        expected_calibration_error(probs, np.array([0, 2]))
    with pytest.raises(ValueError, match="non-negative"):
        expected_calibration_error(np.array([[1.2, -0.2], [0.3, 0.7]]), labels)
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error(probs, labels, n_bins=0)
    with pytest.raises(ValueError, match="binning scheme"):
        expected_calibration_error(probs, labels, scheme="quantile")  # type: ignore[arg-type]

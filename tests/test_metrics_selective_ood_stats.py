"""Tests for ethau.metrics.selective, ethau.metrics.ood and ethau.metrics.stats."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binomtest, norm
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from ethau.metrics.ood import detection_metrics, failure_detection, ood_detection
from ethau.metrics.selective import (
    at_threshold,
    augrc,
    aurc,
    e_aurc,
    risk_coverage_curve,
    selective_summary,
    zero_one_loss,
)
from ethau.metrics.stats import (
    bootstrap_ci,
    holm_correction,
    mcnemar_exact,
    paired_bootstrap,
    wilcoxon_signed_rank,
)


def _errors_and_scores(seed: int = 0, n: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Errors (about 8 %) with an informative, continuous uncertainty score."""
    rng = np.random.default_rng(seed)
    errors = (rng.uniform(size=n) < 0.08).astype(np.float64)
    scores = rng.normal(size=n) + 1.5 * errors
    return errors, scores


# ----------------------------------------------------------------- selective --


def test_risk_coverage_curve_hand_computed() -> None:
    losses = np.array([0.0, 1.0, 0.0, 1.0])
    scores = np.array([0.1, 0.4, 0.2, 0.3])  # order: 0, 0, 1, 1
    curve = risk_coverage_curve(losses, scores)
    assert np.allclose(curve["coverage"], [0.25, 0.5, 0.75, 1.0])
    assert np.allclose(curve["threshold"], [0.1, 0.2, 0.3, 0.4])
    assert np.allclose(curve["selective_risk"], [0, 0, 1 / 3, 0.5])
    assert np.allclose(curve["generalized_risk"], [0, 0, 0.25, 0.5])
    assert np.isclose(aurc(losses, scores), (0 + 0 + 1 / 3 + 0.5) / 4)
    assert np.isclose(augrc(losses, scores), (0 + 0 + 0.25 + 0.5) / 4)
    assert np.isclose(e_aurc(losses, scores), 0.0)  # this ordering is the oracle


def test_worst_ordering_and_uninformative_score() -> None:
    losses = np.array([0.0, 1.0, 0.0, 1.0])
    worst = np.array([0.3, 0.1, 0.4, 0.2])  # errors accepted first
    assert np.isclose(aurc(losses, worst), (1 + 1 + 2 / 3 + 0.5) / 4)
    assert e_aurc(losses, worst) > 0
    # A constant score cannot rank: the selective risk equals the error rate everywhere.
    constant = risk_coverage_curve(losses, np.zeros(4))
    assert np.allclose(constant["selective_risk"], 0.5)
    assert np.isclose(aurc(losses, np.zeros(4)), 0.5)


def test_ties_make_results_independent_of_input_order() -> None:
    rng = np.random.default_rng(1)
    losses = (rng.uniform(size=500) < 0.2).astype(float)
    scores = rng.integers(0, 6, size=500).astype(float)  # heavy ties
    reference = selective_summary(losses, scores)
    for seed in range(5):
        order = np.random.default_rng(seed).permutation(500)
        shuffled = selective_summary(losses[order], scores[order])
        for key, value in reference.items():
            assert np.isclose(shuffled[key], value, atol=1e-12), key


def test_tie_handling_equals_the_average_over_random_tie_breaking() -> None:
    rng = np.random.default_rng(2)
    losses = (rng.uniform(size=60) < 0.3).astype(float)
    scores = rng.integers(0, 4, size=60).astype(float)
    values = []
    for _ in range(4000):
        jitter = scores + rng.uniform(0, 1e-6, size=60)  # break ties at random
        values.append(aurc(losses, jitter))
    assert np.isclose(aurc(losses, scores), np.mean(values), atol=2e-3)


def test_augrc_identity_with_failure_auroc() -> None:
    errors, scores = _errors_and_scores()
    n, m = len(errors), errors.sum()
    accuracy = 1 - m / n
    auroc = roc_auc_score(errors.astype(bool), scores)
    expected = (1 - auroc) * accuracy * (1 - accuracy) + 0.5 * (1 - accuracy) ** 2 + m / (2 * n**2)
    assert np.isclose(augrc(errors, scores), expected, atol=1e-12)


def test_informative_score_beats_random_and_oracle_is_a_lower_bound() -> None:
    errors, scores = _errors_and_scores(3)
    random_scores = np.random.default_rng(0).normal(size=len(errors))
    assert aurc(errors, scores) < aurc(errors, random_scores)
    assert augrc(errors, scores) < augrc(errors, random_scores)
    assert abs(aurc(errors, random_scores) - errors.mean()) < 0.02
    assert e_aurc(errors, scores) > 0 and np.isclose(e_aurc(errors, errors), 0.0)
    summary = selective_summary(errors, scores)
    assert np.isclose(summary["risk_full_coverage"], errors.mean())
    assert np.isclose(summary["aurc"] - summary["e_aurc"], aurc(errors, errors))


def test_curve_end_point_and_cost_weighted_losses() -> None:
    rng = np.random.default_rng(4)
    costs = rng.choice([0.0, 1.0, 10.0], size=300, p=[0.9, 0.07, 0.03])
    scores = rng.normal(size=300)
    curve = risk_coverage_curve(costs, scores)
    assert np.isclose(curve["selective_risk"][-1], costs.mean())
    assert np.isclose(curve["generalized_risk"][-1], costs.mean())
    assert np.all(np.diff(curve["generalized_risk"]) >= -1e-15)  # never decreases
    assert np.allclose(curve["generalized_risk"], curve["selective_risk"] * curve["coverage"])


def test_at_threshold() -> None:
    losses = np.array([0.0, 1.0, 0.0, 1.0])
    scores = np.array([0.1, 0.4, 0.2, 0.3])
    result = at_threshold(losses, scores, 0.3)
    assert result == {
        "coverage": 0.75,
        "selective_risk": 1 / 3,
        "generalized_risk": 0.25,
        "n_accepted": 3.0,
        "n_deferred": 1.0,
    }
    # Consistent with the curve at the same coverage.
    curve = risk_coverage_curve(losses, scores)
    assert np.isclose(curve["selective_risk"][2], result["selective_risk"])
    nothing = at_threshold(losses, scores, 0.0)
    assert nothing["coverage"] == 0.0 and np.isnan(nothing["selective_risk"])
    assert nothing["generalized_risk"] == 0.0
    assert at_threshold(losses, scores, 1.0)["selective_risk"] == 0.5


def test_zero_one_loss_and_validation() -> None:
    assert np.array_equal(zero_one_loss([0, 1, 2], [0, 2, 2]), [0.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="equal length"):
        zero_one_loss([0, 1], [0])
    with pytest.raises(ValueError, match="non-negative"):
        aurc([-1.0, 0.0], [0.1, 0.2])
    with pytest.raises(ValueError, match="non-negative"):
        at_threshold([-1.0, 0.0], [0.1, 0.2], 0.5)
    with pytest.raises(ValueError, match="equal length"):
        aurc([0.0, 1.0], [0.1])
    with pytest.raises(ValueError, match="finite"):
        aurc([0.0, 1.0], [0.1, np.nan])
    with pytest.raises(ValueError, match="equal length"):
        aurc([], [])
    assert aurc([1.0], [0.3]) == 1.0 and augrc([1.0], [0.3]) == 1.0


# ----------------------------------------------------------------- detection --


def test_detection_metrics_match_scikit_learn() -> None:
    errors, scores = _errors_and_scores(5)
    positive = errors.astype(bool)
    result = detection_metrics(scores, positive)
    assert np.isclose(result["auroc"], roc_auc_score(positive, scores))
    assert np.isclose(result["aupr"], average_precision_score(positive, scores))
    assert np.isclose(result["prevalence"], positive.mean())
    assert result["n_positive"] == positive.sum() and result["n_negative"] == (~positive).sum()
    # Brute-force FPR at the largest threshold that still catches 95 % of the positives.
    best = min(
        (scores[~positive] >= t).mean()
        for t in np.unique(scores)
        if (scores[positive] >= t).mean() >= 0.95
    )
    assert np.isclose(result["fpr_at_95_tpr"], best)


def test_detection_extremes_and_ties() -> None:
    positive = np.array([False] * 50 + [True] * 50)
    perfect = detection_metrics(np.arange(100.0), positive)
    assert perfect["auroc"] == 1.0 and perfect["aupr"] == 1.0 and perfect["fpr_at_95_tpr"] == 0.0
    inverted = detection_metrics(-np.arange(100.0), positive)
    assert inverted["auroc"] == 0.0 and inverted["fpr_at_95_tpr"] == 1.0
    tied = detection_metrics(np.zeros(100), positive)
    assert tied["auroc"] == 0.5 and tied["fpr_at_95_tpr"] == 1.0
    single = detection_metrics(np.arange(4.0), np.zeros(4, dtype=bool))
    assert np.isnan(single["auroc"]) and np.isnan(single["aupr"]) and single["prevalence"] == 0.0


def test_failure_and_ood_wrappers() -> None:
    labels = np.array([0, 1, 2, 0, 1, 2])
    pred = np.array([0, 1, 1, 0, 2, 2])
    scores = np.array([0.1, 0.2, 0.9, 0.3, 0.8, 0.4])
    assert failure_detection(scores, labels, pred)["auroc"] == 1.0
    result = ood_detection([0.1, 0.2, 0.3], [0.25, 0.9])
    assert np.isclose(result["auroc"], 5 / 6) and result["n_positive"] == 2.0
    with pytest.raises(ValueError, match="boolean"):
        detection_metrics(scores, labels)
    with pytest.raises(ValueError, match="equal length"):
        failure_detection(scores, labels, pred[:-1])


# --------------------------------------------------------------------- stats --


def _accuracy(labels: np.ndarray, pred: np.ndarray) -> float:
    return float((labels == pred).mean())


def test_bootstrap_ci_matches_the_binomial_interval() -> None:
    rng = np.random.default_rng(6)
    labels = np.zeros(529, dtype=np.int64)
    pred = (rng.uniform(size=529) < 0.05).astype(np.int64)  # about 95 % accuracy
    result = bootstrap_ci(_accuracy, labels, pred, n_boot=4000, seed=1)
    accuracy = _accuracy(labels, pred)
    half_width = norm.ppf(0.975) * np.sqrt(accuracy * (1 - accuracy) / 529)
    assert result["estimate"] == accuracy and result["n_valid"] == 4000
    assert abs(result["lower"] - (accuracy - half_width)) < 0.004
    assert abs(result["upper"] - (accuracy + half_width)) < 0.004
    assert abs(result["std_error"] - half_width / norm.ppf(0.975)) < 0.001


def test_bootstrap_ci_is_reproducible_and_seed_dependent() -> None:
    labels = np.arange(200) % 3
    pred = np.where(np.arange(200) % 7 == 0, (labels + 1) % 3, labels)
    first = bootstrap_ci(_accuracy, labels, pred, seed=3)
    assert first == bootstrap_ci(_accuracy, labels, pred, seed=3)
    assert first != bootstrap_ci(_accuracy, labels, pred, seed=4)
    wide = bootstrap_ci(_accuracy, labels, pred, seed=3, alpha=0.01)
    assert wide["lower"] <= first["lower"] and wide["upper"] >= first["upper"]


def test_stratified_bootstrap_keeps_class_sizes() -> None:
    labels = np.array([0] * 90 + [1] * 10)
    seen: list[int] = []

    def minority_count(resampled: np.ndarray) -> float:
        seen.append(int((resampled == 1).sum()))
        return float((resampled == 1).mean())

    bootstrap_ci(minority_count, labels, n_boot=50, strata=labels)
    assert set(seen) == {10}
    seen.clear()
    bootstrap_ci(minority_count, labels, n_boot=50)
    assert len(set(seen)) > 1

    def macro_f1(true: np.ndarray, pred: np.ndarray) -> float:
        return float(f1_score(true, pred, average="macro", zero_division=0))

    pred = labels.copy()
    pred[[0, 95]] = [1, 0]
    result = bootstrap_ci(macro_f1, labels, pred, n_boot=200, strata=labels)
    assert result["lower"] <= result["estimate"] <= result["upper"]


def test_bootstrap_drops_undefined_resamples_and_validates() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0])

    def undefined_when_first_is_one(sample: np.ndarray) -> float:
        return float("nan") if sample[0] == 1.0 else float(sample.mean())

    result = bootstrap_ci(undefined_when_first_is_one, values, n_boot=400)
    assert 0 < result["n_valid"] < 400
    with pytest.raises(ValueError, match="not finite on any"):
        bootstrap_ci(lambda sample: float("nan"), values)
    with pytest.raises(ValueError, match="alpha"):
        bootstrap_ci(np.mean, values, alpha=1.0)
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_ci(np.mean, values, n_boot=0)
    with pytest.raises(ValueError, match="share their first dimension"):
        bootstrap_ci(_accuracy, values, values[:2])
    with pytest.raises(ValueError, match="at least one array"):
        bootstrap_ci(lambda: 0.0)
    with pytest.raises(ValueError, match="strata"):
        bootstrap_ci(np.mean, values, strata=[0, 1])


def test_paired_bootstrap_detects_a_real_difference_only() -> None:
    rng = np.random.default_rng(7)
    labels = np.zeros(600, dtype=np.int64)
    strong = (rng.uniform(size=600) < 0.05).astype(np.int64)
    weak = np.where(rng.uniform(size=600) < 0.10, 1, strong)  # strictly more errors
    better = paired_bootstrap(_accuracy, (labels, strong), (labels, weak), n_boot=2000)
    assert better["difference"] > 0 and better["lower"] > 0 and better["p_value"] < 0.01
    same = paired_bootstrap(_accuracy, (labels, strong), (labels, strong), n_boot=500)
    assert same["difference"] == 0.0 and same["lower"] == same["upper"] == 0.0
    assert same["p_value"] == 1.0
    reverse = paired_bootstrap(_accuracy, (labels, weak), (labels, strong), n_boot=2000)
    assert np.isclose(reverse["difference"], -better["difference"])
    assert np.isclose(reverse["p_value"], better["p_value"])
    assert np.isclose(better["p_value"], 2 / 2001)  # smallest attainable value


def test_paired_bootstrap_is_tighter_than_two_independent_intervals() -> None:
    rng = np.random.default_rng(8)
    labels = np.zeros(500, dtype=np.int64)
    a = (rng.uniform(size=500) < 0.10).astype(np.int64)
    b = a.copy()
    b[np.flatnonzero(a == 0)[:10]] = 1  # B makes ten additional errors
    paired = paired_bootstrap(_accuracy, (labels, a), (labels, b), n_boot=2000)
    single = bootstrap_ci(_accuracy, labels, a, n_boot=2000)
    assert (paired["upper"] - paired["lower"]) < (single["upper"] - single["lower"])
    assert paired["lower"] > 0


def test_paired_bootstrap_validation() -> None:
    labels = np.zeros(10, dtype=np.int64)
    with pytest.raises(ValueError, match="same accounts"):
        paired_bootstrap(_accuracy, (labels, labels), (labels[:5], labels[:5]))
    with pytest.raises(ValueError, match="alpha"):
        paired_bootstrap(_accuracy, (labels, labels), (labels, labels), alpha=0.0)
    with pytest.raises(ValueError, match="not finite on any"):
        paired_bootstrap(lambda *_: float("nan"), (labels,), (labels,))


def test_mcnemar_exact() -> None:
    a = np.array([True] * 80 + [True] * 15 + [False] * 3 + [False] * 2)
    b = np.array([True] * 80 + [False] * 15 + [True] * 3 + [False] * 2)
    result = mcnemar_exact(a, b)
    assert (result["n_only_a"], result["n_only_b"], result["n_discordant"]) == (15.0, 3.0, 18.0)
    assert np.isclose(result["p_value"], binomtest(15, 18, 0.5).pvalue)
    # Two-sided: 2 * P(X <= 3), X ~ Binomial(18, 1/2) = 2 * (1 + 18 + 153 + 816) / 2**18.
    assert np.isclose(result["p_value"], 2 * 988 / 2**18)
    assert np.isclose(mcnemar_exact(b, a)["p_value"], result["p_value"])  # symmetric
    assert mcnemar_exact(a, a) == {
        "n_only_a": 0.0,
        "n_only_b": 0.0,
        "n_discordant": 0.0,
        "p_value": 1.0,
    }
    with pytest.raises(ValueError, match="boolean"):
        mcnemar_exact(a.astype(int), b)
    with pytest.raises(ValueError, match="at least one"):
        mcnemar_exact(np.array([], dtype=bool), np.array([], dtype=bool))


def test_mcnemar_statistic_is_bounded_by_the_number_of_discordant_accounts() -> None:
    # A test set of n accounts cannot produce more than n discordant pairs; this is the
    # consistency check that the reported comparison tables must pass.
    rng = np.random.default_rng(9)
    a, b = rng.uniform(size=396) < 0.96, rng.uniform(size=396) < 0.81
    assert mcnemar_exact(a, b)["n_discordant"] <= 396


def test_wilcoxon_signed_rank() -> None:
    a = np.array([0.95, 0.94, 0.96, 0.95, 0.97, 0.96, 0.95, 0.96, 0.94, 0.95])
    b = a - np.array([0.03, 0.02, 0.04, 0.01, 0.05, 0.03, 0.02, 0.06, 0.01, 0.04])
    result = wilcoxon_signed_rank(a, b)
    assert result["n_pairs"] == 10.0 and result["n_nonzero"] == 10.0
    assert np.isclose(result["p_value"], 2 / 2**10)  # all ten differences favour A
    assert np.isclose(result["median_difference"], 0.03)
    assert np.isclose(wilcoxon_signed_rank(b, a)["p_value"], result["p_value"])
    # Five pairs can never reach p < 0.05.
    assert np.isclose(wilcoxon_signed_rank(a[:5], b[:5])["p_value"], 2 / 2**5)
    same = wilcoxon_signed_rank(a, a)
    assert same["p_value"] == 1.0 and same["n_nonzero"] == 0.0
    with pytest.raises(ValueError, match="equal length"):
        wilcoxon_signed_rank(a, b[:5])
    with pytest.raises(ValueError, match="finite"):
        wilcoxon_signed_rank([0.1, np.nan], [0.1, 0.2])


def test_holm_correction() -> None:
    assert np.allclose(holm_correction([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm_correction([0.5]), [0.5])
    assert np.allclose(holm_correction([0.4, 0.5, 0.6]), [1.0, 1.0, 1.0])
    raw = np.array([0.001, 0.02, 0.0004, 0.3, 0.012, 0.04, 0.0001, 0.049, 0.2, 0.006])
    adjusted = holm_correction(raw)
    bonferroni = np.minimum(1.0, raw * len(raw))
    assert np.all(adjusted >= raw) and np.all(adjusted <= bonferroni + 1e-15)
    assert np.all(np.diff(adjusted[np.argsort(raw)]) >= 0)  # order is preserved
    assert np.isclose(adjusted[6], 0.001)  # smallest: multiplied by m
    for bad in ([], [1.2], [-0.1], [np.nan]):
        with pytest.raises(ValueError):
            holm_correction(bad)

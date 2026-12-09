"""Statistical comparison of results.

Which test fits which comparison in this project:

* One metric on one set of accounts - :func:`bootstrap_ci`. Accounts are
  resampled with replacement; with ``strata`` the class sizes are kept fixed.
* Two methods on the *same* accounts (pooled out-of-fold predictions) -
  :func:`paired_bootstrap` for any metric, :func:`mcnemar_exact` for accuracy.
  Both use the pairing, which is far more sensitive than comparing two
  independent intervals.
* Two methods over several runs (folds times seeds), one score per run -
  :func:`wilcoxon_signed_rank` on the paired scores.
* Several comparisons at once (one method against many baselines) -
  :func:`holm_correction`, which controls the family-wise error rate and is
  uniformly more powerful than the Bonferroni correction (Holm, 1979;
  recommended for comparing classifiers by Demsar, JMLR 2006).

Bootstrap intervals quantify the uncertainty due to the finite set of test
accounts for a *fixed* trained model. They do not include the variance due to
training (initialisation, data order); that is reported separately as the spread
over seeds and folds.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import binomtest, wilcoxon

from ethau.utils.seed import make_rng

__all__ = [
    "bootstrap_ci",
    "holm_correction",
    "mcnemar_exact",
    "paired_bootstrap",
    "wilcoxon_signed_rank",
]

Metric = Callable[..., float]


def _as_arrays(arrays: Sequence[ArrayLike]) -> tuple[list[np.ndarray], int]:
    converted = [np.asarray(array) for array in arrays]
    if not converted:
        raise ValueError("at least one array is required")
    n = len(converted[0])
    if n == 0 or any(len(array) != n for array in converted):
        raise ValueError("arrays must be non-empty and share their first dimension")
    return converted, n


def _resample_indices(
    n: int,
    n_boot: int,
    seed: int,
    strata: ArrayLike | None,
) -> np.ndarray:
    """Return ``[n_boot, n]`` bootstrap indices, optionally stratified.

    With strata, the rows of a resample are grouped by stratum; metrics must not
    depend on the order of the accounts (none in this package does).
    """
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    rng = make_rng(seed, "bootstrap")
    if strata is None:
        return rng.integers(0, n, size=(n_boot, n))
    strata_array = np.asarray(strata)
    if strata_array.shape != (n,):
        raise ValueError("strata must have one entry per account")
    columns = []
    for value in np.unique(strata_array):
        members = np.flatnonzero(strata_array == value)
        columns.append(members[rng.integers(0, len(members), size=(n_boot, len(members)))])
    return np.concatenate(columns, axis=1)


def bootstrap_ci(
    metric: Metric,
    *arrays: ArrayLike,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    strata: ArrayLike | None = None,
) -> dict[str, float]:
    """Percentile bootstrap confidence interval of ``metric(*arrays)``.

    Args:
        metric: Function of the (resampled) arrays returning a number.
        *arrays: Arrays aligned on their first dimension (one row per account).
        n_boot: Number of bootstrap resamples.
        alpha: One minus the confidence level; 0.05 gives a 95 % interval.
        seed: Seed of the resampling stream.
        strata: Optional per-account stratum (usually the true class). Resampling
            then happens within each stratum, so every resample has the original
            class sizes and no class can vanish.

    Returns:
        ``estimate`` (the metric on the original data), ``lower``, ``upper``,
        ``std_error`` and ``n_valid`` (resamples on which the metric was finite).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    converted, n = _as_arrays(arrays)
    indices = _resample_indices(n, n_boot, seed, strata)
    values = np.asarray(
        [metric(*(array[row] for array in converted)) for row in indices], dtype=np.float64
    )
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("the metric was not finite on any bootstrap resample")
    lower, upper = np.quantile(finite, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate": float(metric(*converted)),
        "lower": float(lower),
        "upper": float(upper),
        "std_error": float(finite.std(ddof=1)) if finite.size > 1 else float("nan"),
        "n_valid": float(finite.size),
    }


def paired_bootstrap(
    metric: Metric,
    arrays_a: Sequence[ArrayLike],
    arrays_b: Sequence[ArrayLike],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    strata: ArrayLike | None = None,
) -> dict[str, float]:
    """Paired bootstrap of ``metric(*arrays_a) - metric(*arrays_b)``.

    Both methods are evaluated on the same resampled accounts, so the interval
    reflects the difference between the methods and not the difficulty of the
    resample. ``arrays_a`` and ``arrays_b`` must refer to the same accounts in
    the same order.

    Returns:
        ``difference``, ``lower``, ``upper`` and ``p_value``: the two-sided
        bootstrap p-value ``2 * min(P(d* <= 0), P(d* >= 0))`` with add-one
        smoothing, so it is never exactly zero and its resolution is
        ``2 / (n_boot + 1)``. Also ``n_valid``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    converted_a, n = _as_arrays(arrays_a)
    converted_b, n_b = _as_arrays(arrays_b)
    if n != n_b:
        raise ValueError("both methods must be evaluated on the same accounts")
    indices = _resample_indices(n, n_boot, seed, strata)
    values = np.asarray(
        [
            metric(*(array[row] for array in converted_a))
            - metric(*(array[row] for array in converted_b))
            for row in indices
        ],
        dtype=np.float64,
    )
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("the metric was not finite on any bootstrap resample")
    lower, upper = np.quantile(finite, [alpha / 2.0, 1.0 - alpha / 2.0])
    below = (np.sum(finite <= 0.0) + 1.0) / (finite.size + 1.0)
    above = (np.sum(finite >= 0.0) + 1.0) / (finite.size + 1.0)
    return {
        "difference": float(metric(*converted_a) - metric(*converted_b)),
        "lower": float(lower),
        "upper": float(upper),
        "p_value": float(min(1.0, 2.0 * min(below, above))),
        "n_valid": float(finite.size),
    }


def mcnemar_exact(correct_a: ArrayLike, correct_b: ArrayLike) -> dict[str, float]:
    """Exact McNemar test for two classifiers evaluated on the same accounts.

    Only the discordant accounts carry information: ``n_only_a`` accounts that
    only A classifies correctly and ``n_only_b`` that only B does. Under the null
    hypothesis of equal accuracy each discordant account is equally likely to
    fall on either side, so the p-value is that of a two-sided binomial test.
    The exact test is used because the chi-square approximation is unreliable
    when there are few discordant accounts.

    Args:
        correct_a: Boolean array, true where classifier A is correct.
        correct_b: Boolean array, true where classifier B is correct.

    Returns:
        ``n_only_a``, ``n_only_b``, ``n_discordant`` and ``p_value`` (1.0 when
        there are no discordant accounts).
    """
    a = np.asarray(correct_a)
    b = np.asarray(correct_b)
    if a.dtype != np.bool_ or b.dtype != np.bool_ or a.ndim != 1 or a.shape != b.shape:
        raise ValueError("correct_a and correct_b must be boolean 1-D arrays of equal length")
    if a.size == 0:
        raise ValueError("at least one account is required")
    n_only_a = int(np.sum(a & ~b))
    n_only_b = int(np.sum(~a & b))
    discordant = n_only_a + n_only_b
    p_value = 1.0 if discordant == 0 else float(binomtest(n_only_a, discordant, 0.5).pvalue)
    return {
        "n_only_a": float(n_only_a),
        "n_only_b": float(n_only_b),
        "n_discordant": float(discordant),
        "p_value": p_value,
    }


def wilcoxon_signed_rank(scores_a: ArrayLike, scores_b: ArrayLike) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test on paired per-run scores.

    Each pair must come from the same run configuration (same split, same seed).
    With ``m`` pairs the smallest attainable two-sided p-value is ``2 / 2**m``:
    five pairs can never give ``p < 0.05``, so use at least six. Runs that share
    training accounts (folds of one cross-validation) are not independent, which
    makes the test somewhat optimistic; report it together with the effect size.

    Returns:
        ``statistic``, ``p_value``, ``n_pairs``, ``n_nonzero`` and
        ``median_difference`` (A minus B). The p-value is 1.0 if all differences
        are zero.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1-D arrays of equal length")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("scores must be finite")
    difference = a - b
    n_nonzero = int(np.count_nonzero(difference))
    if n_nonzero == 0:
        statistic, p_value = 0.0, 1.0
    else:
        outcome: Any = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        statistic, p_value = float(outcome.statistic), float(outcome.pvalue)
    return {
        "statistic": statistic,
        "p_value": p_value,
        "n_pairs": float(a.size),
        "n_nonzero": float(n_nonzero),
        "median_difference": float(np.median(difference)),
    }


def holm_correction(p_values: ArrayLike) -> np.ndarray:
    """Holm step-down adjustment of a family of p-values.

    The adjusted p-value of the ``i``-th smallest raw p-value (``i = 1..m``) is
    ``max_{j <= i} min(1, (m - j + 1) * p_(j))``. Rejecting the hypotheses whose
    adjusted p-value is at most ``alpha`` controls the family-wise error rate at
    ``alpha``.

    Returns:
        Adjusted p-values in the order of the input.
    """
    raw = np.asarray(p_values, dtype=np.float64)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("p_values must be a non-empty 1-D array")
    if not np.all(np.isfinite(raw)) or raw.min() < 0.0 or raw.max() > 1.0:
        raise ValueError("p_values must lie in [0, 1]")
    m = raw.size
    order = np.argsort(raw, kind="stable")
    scaled = np.minimum(1.0, (m - np.arange(m)) * raw[order])
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = np.maximum.accumulate(scaled)
    return adjusted

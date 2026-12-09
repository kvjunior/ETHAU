"""Learn-then-Test: an abstention threshold with a finite-sample risk guarantee.

Angelopoulos, Bates, Candes, Jordan and Lei, "Learn then Test: Calibrating
predictive algorithms to achieve risk control", Ann. Appl. Stat. 19(2), 2025.

An account is accepted when its uncertainty score is at most ``theta``. For
every candidate ``theta`` on a grid that is fixed before looking at the
threshold data, the null hypothesis

    H_theta: the selective risk E[loss | accepted] exceeds alpha

is tested on the accounts of the ``thresh`` role. For losses in ``[0, 1]`` the
p-value is the Hoeffding-Bentkus p-value (Bates et al., J. ACM 2021). For binary
losses (error or no error) it is the exact binomial tail ``P(Bin(n, alpha) <= k)``,
the Bentkus bound without its factor ``e``, as Angelopoulos et al. use for
selective classification (their Section 3.2); it is valid because the number of
errors among ``n`` accepted accounts is ``Bin(n, R)`` with ``R > alpha`` under the
null, and it is never larger than the Hoeffding-Bentkus p-value. The hypotheses
are tested with a procedure that controls the family-wise error rate at
``delta``; the chosen threshold is the most permissive certified one. Then, if
the threshold accounts and future accounts are exchangeable,

    P( selective risk of the chosen threshold > alpha ) <= delta.

Conditioning on which accounts are accepted is valid because acceptance depends
on each account's own score only: given the number accepted, the accepted
losses are an i.i.d. sample from the loss distribution of accepted accounts.

The guarantee is about the risk on the population. The realised risk on a
finite test set can exceed ``alpha`` by sampling noise even when the guarantee
holds, and the guarantee does not hold under distribution shift.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

__all__ = [
    "PROCEDURES",
    "P_VALUES",
    "binomial_pvalue",
    "LTTResult",
    "hoeffding_bentkus_pvalue",
    "learn_then_test",
    "minimum_accepted",
]

PROCEDURES: tuple[str, ...] = ("bonferroni", "fixed_sequence")
P_VALUES: tuple[str, ...] = ("auto", "hoeffding_bentkus", "binomial")


def _kl_bernoulli(a: float, b: float) -> float:
    """``KL(Bernoulli(a) || Bernoulli(b))`` for ``0 <= a <= b < 1``."""
    first = 0.0 if a == 0.0 else a * math.log(a / b)
    second = 0.0 if a == 1.0 else (1.0 - a) * math.log((1.0 - a) / (1.0 - b))
    return first + second


def hoeffding_bentkus_pvalue(risk_hat: float, n: int, alpha: float) -> float:
    """Hoeffding-Bentkus p-value for ``H: risk > alpha`` from ``n`` losses in ``[0, 1]``.

    ``p = min(1, exp(-n KL(min(risk_hat, alpha) || alpha)),
    e * P(Binomial(n, alpha) <= ceil(n * risk_hat)))``.
    Valid (super-uniform under the null) for any loss distribution on ``[0, 1]``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n < 0 or not 0.0 <= risk_hat <= 1.0:
        raise ValueError("n must be non-negative and risk_hat in [0, 1]")
    if n == 0:
        return 1.0
    hoeffding = math.exp(-n * _kl_bernoulli(min(risk_hat, alpha), alpha))
    successes = math.ceil(n * risk_hat - 1e-9)
    bentkus = math.e * float(binom.cdf(successes, n, alpha))
    return float(min(1.0, hoeffding, bentkus))


def binomial_pvalue(n_errors: int, n: int, alpha: float) -> float:
    """Exact p-value for ``H: P(error) > alpha`` from ``n_errors`` errors in ``n`` trials."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n < 0 or not 0 <= n_errors <= max(n, 0):
        raise ValueError("need 0 <= n_errors <= n")
    if n == 0:
        return 1.0
    return float(min(1.0, binom.cdf(n_errors, n, alpha)))


def minimum_accepted(alpha: float, level: float, limit: int = 1_000_000) -> int:
    """Smallest number of accepted accounts for which certification is possible at all.

    That is the smallest ``n`` whose Hoeffding-Bentkus p-value with no loss at all
    (``risk_hat = 0``) is at most ``level``; with no loss both p-values equal
    ``(1 - alpha)^n``, so the binomial p-value gives the same answer. It depends
    on ``alpha`` (losses rescaled to ``[0, 1]``) and ``level`` only, not on any data, so it can be
    used to place the start of a fixed testing sequence.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    low, high = 1, 1
    while hoeffding_bentkus_pvalue(0.0, high, alpha) > level:
        high *= 2
        if high > limit:
            raise ValueError("certification is impossible within the sample-size limit")
    while low < high:
        middle = (low + high) // 2
        if hoeffding_bentkus_pvalue(0.0, middle, alpha) <= level:
            high = middle
        else:
            low = middle + 1
    return low


@dataclass(frozen=True)
class LTTResult:
    """Outcome of :func:`learn_then_test`.

    Attributes:
        thresholds: The candidate thresholds, ascending.
        n_accepted: Threshold accounts accepted at every candidate.
        risk_hat: Their mean loss (in cost units; NaN if none accepted).
        p_values: P-values (Hoeffding-Bentkus or exact binomial).
        p_value_kind: Which p-value was used.
        certified: Candidates whose null hypothesis was rejected.
        threshold: The chosen threshold, or ``-inf`` (defer every account) if no
            candidate is certified.
    """

    thresholds: np.ndarray
    n_accepted: np.ndarray
    risk_hat: np.ndarray
    p_values: np.ndarray
    certified: np.ndarray
    threshold: float
    p_value_kind: str = "hoeffding_bentkus"

    @property
    def any_certified(self) -> bool:
        """Whether at least one threshold is certified."""
        return bool(self.certified.any())


def learn_then_test(
    scores: np.ndarray,
    losses: np.ndarray,
    thresholds: np.ndarray,
    *,
    alpha: float,
    delta: float,
    max_loss: float,
    procedure: str = "bonferroni",
    p_value: str = "auto",
) -> LTTResult:
    """Certify thresholds whose selective risk is at most ``alpha`` with probability ``1 - delta``.

    Args:
        scores: Uncertainty scores of the threshold accounts (accept if ``<= theta``).
        losses: Their losses if accepted, in ``[0, max_loss]``.
        thresholds: Candidate thresholds, strictly increasing, chosen without
            using these accounts.
        alpha: Target selective risk, in loss units, ``0 < alpha < max_loss``.
        delta: Tolerated probability that the guarantee fails.
        max_loss: Upper bound of the losses; used to rescale them to ``[0, 1]``.
        procedure: ``"bonferroni"`` (each p-value against ``delta / m``) or
            ``"fixed_sequence"`` (test in increasing order of ``theta`` at level
            ``delta`` and stop at the first failure). Fixed-sequence testing is
            more powerful when the first candidates already accept enough
            accounts; Bonferroni is robust to a poor ordering.
        p_value: ``"hoeffding_bentkus"``, ``"binomial"`` (binary losses only) or
            ``"auto"``: binomial when every loss is ``0`` or ``max_loss``.
    """
    score_array = np.asarray(scores, dtype=np.float64)
    loss_array = np.asarray(losses, dtype=np.float64)
    grid = np.asarray(thresholds, dtype=np.float64)
    if score_array.ndim != 1 or score_array.shape != loss_array.shape or score_array.size == 0:
        raise ValueError("scores and losses must be non-empty 1-D arrays of equal length")
    if grid.ndim != 1 or grid.size == 0 or np.any(np.diff(grid) <= 0):
        raise ValueError("thresholds must be a non-empty, strictly increasing 1-D array")
    if max_loss <= 0 or loss_array.min() < 0 or loss_array.max() > max_loss:
        raise ValueError("losses must lie in [0, max_loss] with max_loss > 0")
    if not 0.0 < alpha < max_loss or not 0.0 < delta < 1.0:
        raise ValueError("alpha must be in (0, max_loss) and delta in (0, 1)")
    if procedure not in PROCEDURES:
        raise ValueError(f"unknown procedure '{procedure}'; choose from {PROCEDURES}")
    if p_value not in P_VALUES:
        raise ValueError(f"unknown p-value '{p_value}'; choose from {P_VALUES}")
    binary = bool(np.all((loss_array == 0.0) | (loss_array == max_loss)))
    if p_value == "binomial" and not binary:
        raise ValueError("the binomial p-value needs losses that are 0 or max_loss")
    kind = (
        "binomial"
        if p_value == "binomial" or (p_value == "auto" and binary)
        else ("hoeffding_bentkus")
    )

    accepted = score_array[None, :] <= grid[:, None]
    n_accepted = accepted.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        risk_hat = (accepted * loss_array[None, :]).sum(axis=1) / n_accepted
    if kind == "binomial":
        n_errors = (accepted & (loss_array[None, :] > 0)).sum(axis=1)
        p_values = np.asarray(
            [
                binomial_pvalue(int(k), int(n), alpha / max_loss)
                for k, n in zip(n_errors, n_accepted, strict=True)
            ]
        )
    else:
        p_values = np.asarray(
            [
                hoeffding_bentkus_pvalue(
                    0.0 if n == 0 else float(r) / max_loss, int(n), alpha / max_loss
                )
                for n, r in zip(n_accepted, risk_hat, strict=True)
            ]
        )
    if procedure == "bonferroni":
        certified = p_values <= delta / len(grid)
    else:
        failures = np.flatnonzero(p_values > delta)
        stop = failures[0] if failures.size else len(grid)
        certified = np.arange(len(grid)) < stop
    chosen = float(grid[np.flatnonzero(certified)[-1]]) if certified.any() else -math.inf
    return LTTResult(
        thresholds=grid,
        n_accepted=n_accepted,
        risk_hat=risk_hat,
        p_values=p_values,
        certified=certified,
        threshold=chosen,
        p_value_kind=kind,
    )

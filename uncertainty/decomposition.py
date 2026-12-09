"""Information-theoretic decomposition of predictive uncertainty.

Given ``S`` stochastic forward passes for each account (Monte Carlo dropout,
sampled Bayesian weights, or members of a deep ensemble), with class
probabilities ``p_s(y | x)``, the uncertainty of the averaged prediction
``p_bar = (1/S) sum_s p_s`` is split as

    total      TU(x) = H[p_bar]                 entropy of the mean
    aleatoric  AU(x) = (1/S) sum_s H[p_s]       mean of the entropies
    epistemic  EU(x) = TU(x) - AU(x)            mutual information I(y; w | x)

(Depeweg et al., ICML 2018; Kendall and Gal, NeurIPS 2017; Smith and Gal,
UAI 2018). ``EU`` is non-negative by Jensen's inequality and is zero exactly when
all passes agree; ``AU`` is what remains when the model is certain about its
parameters.

Two points matter when reading results computed with this module.

* The entropy of the mean prediction is the *total* uncertainty. It is not the
  aleatoric part, and it must not be reported as such.
* With finitely many passes the estimate of ``EU`` is biased downwards (the
  entropy of an ``S``-sample mean underestimates the entropy of the true mean),
  and ``EU`` is identically zero for ``S = 1``. Comparisons between methods must
  therefore use the same ``S``.

The decomposition is a convention, not a guarantee that the two parts respond
only to data noise and only to model ignorance respectively (Wimmer et al.,
UAI 2023; Mucsanyi et al., NeurIPS 2024). Whether they do on this task is tested
empirically by the intervention experiments.

All functions work on NumPy arrays, so they can be applied to predictions stored
on disk, independently of the framework that produced them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import entr, log_softmax

__all__ = [
    "SCORE_NAMES",
    "UncertaintyDecomposition",
    "decompose",
    "entropy",
    "probs_from_logits",
]

#: Uncertainty scores available from :meth:`UncertaintyDecomposition.score`.
#: For every score, a larger value means a less reliable prediction.
SCORE_NAMES: tuple[str, ...] = ("total", "aleatoric", "epistemic", "variance", "max_prob")

# Jensen's inequality guarantees EU >= 0; allow for floating-point round-off only.
_NEGATIVE_TOLERANCE = 1e-9


def entropy(probs: np.ndarray, axis: int = -1) -> np.ndarray:
    """Shannon entropy in nats along ``axis``, with ``0 * log(0) = 0``.

    The input is not validated; use :func:`decompose` for checked inputs.
    """
    return np.asarray(entr(np.asarray(probs, dtype=np.float64)).sum(axis=axis))


def probs_from_logits(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax in double precision.

    Computed as ``exp(log_softmax(logits))``, which neither overflows for large
    logits nor returns NaN when all logits are very negative.
    """
    array = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("logits must be finite")
    return np.asarray(np.exp(log_softmax(array, axis=axis)))


@dataclass(frozen=True)
class UncertaintyDecomposition:
    """Result of :func:`decompose` for ``N`` accounts and ``C`` classes.

    Attributes:
        mean_probs: Averaged class probabilities, shape ``[N, C]``.
        prediction: Arg-max class of ``mean_probs``, shape ``[N]``.
        confidence: Maximum of ``mean_probs``, shape ``[N]``.
        total: Total uncertainty ``H[p_bar]``, shape ``[N]``.
        aleatoric: Expected entropy, shape ``[N]``.
        epistemic: Mutual information, shape ``[N]``; ``total - aleatoric``.
        variance: Sum over classes of the variance across passes, shape ``[N]``;
            equals ``(1/S) sum_s ||p_s - p_bar||^2``.
        n_passes: Number of stochastic passes ``S``.
        normalized: Whether the three entropy terms are divided by ``log(C)``.
    """

    mean_probs: np.ndarray
    prediction: np.ndarray
    confidence: np.ndarray
    total: np.ndarray
    aleatoric: np.ndarray
    epistemic: np.ndarray
    variance: np.ndarray
    n_passes: int
    normalized: bool

    def score(self, name: str) -> np.ndarray:
        """Return an uncertainty score by name; larger means less reliable.

        ``"max_prob"`` is ``1 - confidence`` (the maximum-softmax-probability
        baseline); the other names return the attribute of the same name.
        """
        if name == "max_prob":
            return 1.0 - self.confidence
        if name in SCORE_NAMES:
            return np.asarray(getattr(self, name))
        raise KeyError(f"unknown score '{name}'; choose from {SCORE_NAMES}")


def decompose(
    probs: np.ndarray,
    *,
    normalize: bool = False,
    atol: float = 1e-4,
) -> UncertaintyDecomposition:
    """Decompose predictive uncertainty from stochastic forward passes.

    Args:
        probs: Class probabilities of shape ``[S, N, C]``: ``S`` passes, ``N``
            accounts, ``C`` classes. A deterministic model is the case ``S = 1``.
        normalize: If true, divide the entropy terms by ``log(C)``, so that they
            lie in ``[0, 1]`` and are comparable across label spaces.
        atol: Tolerance for the check that every probability vector sums to one.
            Vectors within the tolerance are renormalised exactly.

    Returns:
        The decomposition; see :class:`UncertaintyDecomposition`.

    Raises:
        ValueError: If ``probs`` is not a valid ``[S, N, C]`` probability array.
    """
    array = np.asarray(probs, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError(f"probs must have shape [S, N, C], got {array.shape}")
    n_passes, n_accounts, n_classes = array.shape
    if n_passes < 1 or n_accounts < 1 or n_classes < 2:
        raise ValueError(f"probs needs S >= 1, N >= 1 and C >= 2, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("probs must be finite")
    if array.min() < 0.0:
        raise ValueError("probs must be non-negative")
    sums = array.sum(axis=-1, keepdims=True)
    if np.abs(sums - 1.0).max() > atol:
        raise ValueError(
            "probs must sum to one over the class axis "
            f"(maximum deviation {float(np.abs(sums - 1.0).max()):.3g}); pass probabilities, "
            "not logits"
        )
    array = array / sums

    mean_probs = array.mean(axis=0)
    total = entropy(mean_probs)
    aleatoric = entropy(array).mean(axis=0)
    epistemic = total - aleatoric
    if epistemic.min() < -_NEGATIVE_TOLERANCE:  # pragma: no cover - mathematically impossible
        raise FloatingPointError("epistemic uncertainty is negative beyond round-off")
    epistemic = np.maximum(epistemic, 0.0)
    variance = array.var(axis=0, ddof=0).sum(axis=-1)

    if normalize:
        scale = float(np.log(n_classes))
        total, aleatoric, epistemic = total / scale, aleatoric / scale, epistemic / scale

    return UncertaintyDecomposition(
        mean_probs=mean_probs,
        prediction=mean_probs.argmax(axis=-1),
        confidence=mean_probs.max(axis=-1),
        total=total,
        aleatoric=aleatoric,
        epistemic=epistemic,
        variance=variance,
        n_passes=int(n_passes),
        normalized=bool(normalize),
    )

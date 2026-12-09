"""Cost model of the account-review workflow.

Every account is either decided automatically or deferred to an analyst. An
automatic decision ``k`` for an account of true class ``y`` costs ``C[y, k]``
(zero on the diagonal); a deferral costs ``review_cost``, whatever the class.
The expected total cost per account of a selective classifier that accepts the
accounts with ``g(x) = 1`` is

    R(f, g) = E[ g(x) C[y, f(x)] + (1 - g(x)) review_cost ],

Chow's reject-option risk (Chow, IEEE Trans. Inf. Theory 1970) with a cost
matrix. Costs are in units of one ordinary misclassification.

The presets reflect the asymmetry of forensic triage: missing a fraudulent
account (letting a phish/hack account pass as benign) is worse than flagging a
benign one. ``missed_<class>_x<k>`` makes every error on a true ``<class>``
account ``k`` times as expensive; results should be reported over a range of
``k`` rather than for one arbitrary value.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["CostModel", "cost_model_from_spec"]


@dataclass(frozen=True)
class CostModel:
    """Misclassification costs and the cost of a review.

    Attributes:
        class_names: Classes, in the order of the matrix rows and columns.
        matrix: ``[C, C]`` costs ``C[true, decided]``, non-negative, zero diagonal.
        review_cost: Cost of deferring one account to an analyst.
        name: Short description used in reports.
    """

    class_names: tuple[str, ...]
    matrix: np.ndarray
    review_cost: float
    name: str

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, dtype=np.float64)
        c = len(self.class_names)
        if c < 2 or matrix.shape != (c, c):
            raise ValueError("the cost matrix must be [C, C] with C >= 2 class names")
        if not np.all(np.isfinite(matrix)) or matrix.min() < 0 or np.any(np.diag(matrix) != 0):
            raise ValueError("costs must be finite, non-negative and zero on the diagonal")
        if not np.isfinite(self.review_cost) or self.review_cost < 0:
            raise ValueError("review_cost must be finite and non-negative")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "class_names", tuple(self.class_names))

    @property
    def max_cost(self) -> float:
        """Largest misclassification cost; per-account losses lie in ``[0, max_cost]``."""
        return float(self.matrix.max())

    def expected_costs(self, probs: np.ndarray) -> np.ndarray:
        """Expected cost of every decision under ``probs``: ``[N, C]``, entry ``(i, k)``."""
        array = np.asarray(probs, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != len(self.class_names):
            raise ValueError("probs must have shape [N, C] matching the cost model")
        return np.asarray(array @ self.matrix)

    def decide(self, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bayes decision ``argmin_k sum_y p_y C[y, k]`` and its expected cost.

        With the symmetric 0/1 cost this is the arg-max of ``probs``.
        """
        expected = self.expected_costs(probs)
        decision = expected.argmin(axis=1)
        return decision, expected[np.arange(len(decision)), decision]

    def losses(self, labels: np.ndarray, decisions: np.ndarray) -> np.ndarray:
        """Realised cost ``C[y_i, k_i]`` of every automatic decision."""
        true, decided = np.asarray(labels), np.asarray(decisions)
        if true.shape != decided.shape or true.ndim != 1:
            raise ValueError("labels and decisions must be 1-D arrays of equal length")
        return np.asarray(self.matrix[true, decided])

    def total_cost(self, losses: np.ndarray, accepted: np.ndarray) -> float:
        """Mean cost per account: the loss if accepted, ``review_cost`` if deferred."""
        loss_array, mask = np.asarray(losses, dtype=np.float64), np.asarray(accepted)
        if mask.dtype != np.bool_ or mask.shape != loss_array.shape or loss_array.size == 0:
            raise ValueError("accepted must be a boolean mask aligned with losses")
        return float(np.where(mask, loss_array, self.review_cost).mean())


def cost_model_from_spec(spec: str, class_names: Sequence[str], review_cost: float) -> CostModel:
    """Build a cost model from a short specification.

    ``"symmetric"``          every error costs 1.
    ``"missed_<class>_x<k>"``  errors on true ``<class>`` accounts cost ``k``,
                               all other errors 1 (``<class>`` as in ``class_names``).
    """
    names = tuple(class_names)
    matrix = 1.0 - np.eye(len(names))
    if spec == "symmetric":
        return CostModel(names, matrix, review_cost, spec)
    match = re.fullmatch(r"missed_(.+)_x(\d+(?:\.\d+)?)", spec)
    if match is None:
        raise ValueError(f"unknown cost specification '{spec}'")
    target, factor = match.group(1), float(match.group(2))
    if target not in names:
        raise ValueError(f"class '{target}' is not one of {names}")
    if factor < 1:
        raise ValueError("the cost factor must be at least 1")
    row = names.index(target)
    matrix[row] *= factor
    return CostModel(names, matrix, review_cost, spec)

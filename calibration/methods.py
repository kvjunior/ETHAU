"""Post-hoc calibration methods.

Every calibrator maps the log of a model's mean predictive distribution,
``z = log(mean_s p_s)`` with shape ``[N, C]``, to calibrated class probabilities.
Working on ``z`` makes all methods applicable to deterministic models, Monte
Carlo models and ensembles alike. ``z`` is always a normalised log-probability
(``logsumexp(z) = 0`` per row), never raw logits: temperature scaling is
indifferent to that choice, but vector and matrix scaling are not invariant to
adding a constant to a row, so their input has to be fixed.

Methods (``CALIBRATORS``):

``none``         identity.
``temperature``  ``softmax(z / T)`` (Guo et al., ICML 2017).
``vector``       ``softmax(a * z + b)``, per-class scale and bias (Guo et al.).
``matrix``       ``softmax(W z + b)`` (Guo et al.).
``dirichlet``    matrix scaling with ODIR regularisation of the off-diagonal
                 weights and the biases, penalties chosen by 5-fold CV of the NLL
                 on the calibration accounts (Kull et al., NeurIPS 2019).
``beta``         one-vs-rest beta calibration (Kull et al., AISTATS 2017).
``histogram``    one-vs-rest equal-mass histogram binning (Zadrozny and Elkan,
                 ICML 2001): the frequency of the class in the bin.
``isotonic``     one-vs-rest isotonic regression (Zadrozny and Elkan, KDD 2002).
``ets``          ensemble temperature scaling of Mix-n-Match (Zhang et al.,
                 ICML 2020): a weighted mix of the temperature-scaled, the
                 uncalibrated and the uniform distribution.
``ensemble_uniform``           average of the six methods of the submitted paper
                               (temperature, vector, matrix, beta, histogram,
                               isotonic).
``ensemble_learned``           the same six methods with mixture weights learned
                               on out-of-fold predictions inside the calibration
                               set (cross-fitting), then refitted on all of it.
``ensemble_learned_insample``  weights learned on the same predictions the
                               members were fitted on. Kept only to quantify the
                               optimism this causes; never use it for reporting.

One-vs-rest methods renormalise the class-wise values to sum to one. Weighted
mixtures are learned by minimising the negative log-likelihood with a small L2
penalty on the unnormalised weights, which pulls the mixture towards uniform.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

__all__ = [
    "CALIBRATORS",
    "PAPER_ENSEMBLE_MEMBERS",
    "AffineCalibrator",
    "Calibrator",
    "log_mean_probs",
    "make_calibrator",
]

_EPS = 1e-12
#: Members of the ensemble of the submitted paper.
PAPER_ENSEMBLE_MEMBERS: tuple[str, ...] = (
    "temperature",
    "vector",
    "matrix",
    "beta",
    "histogram",
    "isotonic",
)


def log_mean_probs(probs: np.ndarray) -> np.ndarray:
    """``log(mean over passes)`` of ``[S, N, C]`` probabilities, clipped away from zero."""
    array = np.asarray(probs, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError("probs must have shape [S, N, C]")
    return np.asarray(np.log(np.clip(array.mean(axis=0), _EPS, 1.0)))


def _check(z: np.ndarray, labels: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    array = np.asarray(z, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 2:
        raise ValueError("z must have shape [N, C] with C >= 2")
    if not np.all(np.isfinite(array)):
        raise ValueError("z must be finite")
    if labels is None:
        return array, None
    label_array = np.asarray(labels)
    if label_array.shape != (len(array),) or not np.issubdtype(label_array.dtype, np.integer):
        raise ValueError("labels must be integer class indices, one per row")
    if label_array.min() < 0 or label_array.max() >= array.shape[1]:
        raise ValueError("labels out of range")
    return array, label_array.astype(np.int64)


def _normalise(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0.0, None) + 1e-6
    return np.asarray(values / values.sum(axis=1, keepdims=True))


_SelfCalibrator = TypeVar("_SelfCalibrator", bound="Calibrator")


class Calibrator(ABC):
    """Base class: ``fit`` on ``(z, labels)`` of the calibration role, then ``predict_proba``."""

    name: str = "base"

    def __init__(self) -> None:
        self.n_classes: int | None = None

    def fit(self: _SelfCalibrator, z: np.ndarray, labels: np.ndarray) -> _SelfCalibrator:
        """Fit the calibrator; returns ``self``."""
        array, label_array = _check(z, labels)
        assert label_array is not None
        self.n_classes = array.shape[1]
        self._fit(array, label_array)
        return self

    def predict_proba(self, z: np.ndarray) -> np.ndarray:
        """Calibrated probabilities, shape ``[N, C]``, rows summing to one."""
        if self.n_classes is None:
            raise RuntimeError(f"{self.name}: call fit first")
        array, _ = _check(z)
        if array.shape[1] != self.n_classes:
            raise ValueError(
                f"{self.name}: fitted for {self.n_classes} classes, got {array.shape[1]}"
            )
        return self._predict(array)

    @abstractmethod
    def _fit(self, z: np.ndarray, labels: np.ndarray) -> None: ...

    @abstractmethod
    def _predict(self, z: np.ndarray) -> np.ndarray: ...

    def describe(self) -> dict[str, Any]:
        """Fitted parameters, for the run record."""
        return {"name": self.name}


class Identity(Calibrator):
    """No calibration: ``softmax(z)``."""

    name = "none"

    def _fit(self, z: np.ndarray, labels: np.ndarray) -> None:
        return None

    def _predict(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(softmax(z, axis=1))


#: Candidate values of the two ODIR penalties (Dirichlet calibration).
ODIR_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)


class AffineCalibrator(Calibrator):
    """``softmax(z W^T + b)`` with ``W`` constrained to ``s I`` (temperature),
    ``diag(a)`` (vector) or unconstrained (matrix, dirichlet).

    Fitted by L-BFGS on the mean negative log-likelihood plus a penalty, with
    analytic gradients.

    Args:
        kind: ``"temperature"``, ``"vector"``, ``"matrix"`` or ``"dirichlet"``.
        l2: Ridge penalty on ``W - I`` and ``b`` (vector and matrix scaling). The
            default is negligible; it only keeps the optimum finite when the
            calibration set is separable.
        odir: Off-diagonal penalty ``lambda`` of Dirichlet calibration (Kull et al.,
            NeurIPS 2019): ``lambda * mean of squared off-diagonal weights``.
        odir_bias: Intercept penalty ``mu``: ``mu * mean of squared biases``
            (default: equal to ``odir``).
        tune: Dirichlet only. Choose ``lambda`` and ``mu`` from :data:`ODIR_GRID`
            by stratified 5-fold cross-validation of the NLL on the calibration
            accounts, as Kull et al. do, then refit on all of them. Falls back to
            the given values when a class has fewer than five accounts.
    """

    def __init__(
        self,
        kind: str,
        l2: float = 1e-4,
        odir: float = 1e-2,
        odir_bias: float | None = None,
        tune: bool = False,
    ) -> None:
        super().__init__()
        if kind not in ("temperature", "vector", "matrix", "dirichlet"):
            raise ValueError(f"unknown affine calibrator '{kind}'")
        if l2 < 0 or odir < 0 or (odir_bias is not None and odir_bias < 0):
            raise ValueError("penalties must be non-negative")
        if tune and kind != "dirichlet":
            raise ValueError("only Dirichlet calibration tunes its penalties")
        self.name = kind
        self.kind = kind
        self.l2 = l2
        self.odir = odir
        self.odir_bias = odir if odir_bias is None else odir_bias
        self.tune = tune
        self.weight: np.ndarray | None = None
        self.bias: np.ndarray | None = None

    def _unpack(self, theta: np.ndarray, c: int) -> tuple[np.ndarray, np.ndarray]:
        if self.kind == "temperature":
            return theta[0] * np.eye(c), np.zeros(c)
        if self.kind == "vector":
            return np.diag(theta[:c]), theta[c:]
        return theta[: c * c].reshape(c, c), theta[c * c :]

    def objective(
        self, theta: np.ndarray, z: np.ndarray, labels: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """Penalised mean NLL and its gradient with respect to ``theta``."""
        n, c = z.shape
        weight, bias = self._unpack(theta, c)
        logits = z @ weight.T + bias
        log_probs = log_softmax(logits, axis=1)
        loss = float(-log_probs[np.arange(n), labels].mean())
        residual = np.exp(log_probs)
        residual[np.arange(n), labels] -= 1.0
        residual /= n
        grad_weight = residual.T @ z
        grad_bias = residual.sum(axis=0)
        if self.kind == "temperature":
            return loss, np.asarray([np.trace(grad_weight)])
        if self.kind == "vector":
            scale = theta[:c]
            loss += self.l2 * (float(((scale - 1.0) ** 2).sum()) + float((bias**2).sum()))
            grad = np.concatenate(
                [np.diag(grad_weight) + 2 * self.l2 * (scale - 1.0), grad_bias + 2 * self.l2 * bias]
            )
            return loss, grad
        if self.kind == "matrix":
            offset = weight - np.eye(c)
            loss += self.l2 * (float((offset**2).sum()) + float((bias**2).sum()))
            return loss, np.concatenate(
                [(grad_weight + 2 * self.l2 * offset).ravel(), grad_bias + 2 * self.l2 * bias]
            )
        off_diagonal = weight * (1.0 - np.eye(c))
        k_off, k_bias = self.odir / (c * (c - 1)), self.odir_bias / c
        loss += k_off * float((off_diagonal**2).sum()) + k_bias * float((bias**2).sum())
        grad = np.concatenate(
            [(grad_weight + 2 * k_off * off_diagonal).ravel(), grad_bias + 2 * k_bias * bias]
        )
        return loss, grad

    def initial(self, c: int) -> np.ndarray:
        """Parameters of the identity map."""
        if self.kind == "temperature":
            return np.ones(1)
        if self.kind == "vector":
            return np.concatenate([np.ones(c), np.zeros(c)])
        return np.concatenate([np.eye(c).ravel(), np.zeros(c)])

    def _fit(self, z: np.ndarray, labels: np.ndarray) -> None:
        if self.tune:
            self._select_penalties(z, labels)
        self._fit_fixed(z, labels)

    def _select_penalties(self, z: np.ndarray, labels: np.ndarray, n_folds: int = 5) -> None:
        counts = np.bincount(labels, minlength=z.shape[1])
        if counts.min() < n_folds:
            return
        folds = list(
            StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=0).split(z, labels)
        )
        best: tuple[float, float, float] | None = None
        for off in ODIR_GRID:
            for bias in ODIR_GRID:
                trial = AffineCalibrator("dirichlet", l2=self.l2, odir=off, odir_bias=bias)
                losses = []
                for fit_index, held_index in folds:
                    trial._fit_fixed(z[fit_index], labels[fit_index])
                    probs = trial._predict(z[held_index])
                    true = probs[np.arange(len(held_index)), labels[held_index]]
                    losses.append(float(-np.log(np.clip(true, 1e-12, 1.0)).mean()))
                score = float(np.mean(losses))
                if best is None or score < best[0]:
                    best = (score, off, bias)
        assert best is not None
        self.odir, self.odir_bias = best[1], best[2]

    def _fit_fixed(self, z: np.ndarray, labels: np.ndarray) -> None:
        c = z.shape[1]
        bounds = [(1e-3, 1e3)] if self.kind == "temperature" else None
        result = minimize(
            self.objective,
            self.initial(c),
            args=(z, labels),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000},
        )
        self.weight, self.bias = self._unpack(result.x, c)

    def _predict(self, z: np.ndarray) -> np.ndarray:
        assert self.weight is not None and self.bias is not None
        return np.asarray(softmax(z @ self.weight.T + self.bias, axis=1))

    @property
    def temperature(self) -> float:
        """Fitted temperature ``T = 1 / s`` (temperature scaling only)."""
        if self.kind != "temperature" or self.weight is None:
            raise AttributeError("temperature is defined for fitted temperature scaling only")
        return float(1.0 / self.weight[0, 0])

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {"name": self.name}
        if self.kind == "dirichlet":
            info["odir_lambda"], info["odir_mu"] = self.odir, self.odir_bias
        if self.weight is not None and self.bias is not None:
            info["weight"] = self.weight.tolist()
            info["bias"] = self.bias.tolist()
        return info


class _OneVsRest(Calibrator):
    """Base of the class-wise methods: calibrate each ``p_c`` against ``1[y = c]``."""

    def _fit(self, z: np.ndarray, labels: np.ndarray) -> None:
        probs = softmax(z, axis=1)
        self.maps: list[Callable[[np.ndarray], np.ndarray] | None] = []
        for c in range(z.shape[1]):
            target = (labels == c).astype(np.float64)
            # A class without positives or without negatives cannot be calibrated: keep p_c.
            self.maps.append(
                self._fit_class(probs[:, c], target) if 0 < target.sum() < len(target) else None
            )

    @abstractmethod
    def _fit_class(
        self, p: np.ndarray, target: np.ndarray
    ) -> Callable[[np.ndarray], np.ndarray]: ...

    def _predict(self, z: np.ndarray) -> np.ndarray:
        probs = softmax(z, axis=1)
        columns = [probs[:, c] if fn is None else fn(probs[:, c]) for c, fn in enumerate(self.maps)]
        return _normalise(np.column_stack(columns))


class Beta(_OneVsRest):
    """One-vs-rest beta calibration: logistic regression on ``[log p, -log(1 - p)]``.

    This is the unconstrained three-parameter beta map; the original method also
    constrains both slopes to be non-negative.
    """

    name = "beta"

    def _fit_class(self, p: np.ndarray, target: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        def features(values: np.ndarray) -> np.ndarray:
            clipped = np.clip(values, 1e-7, 1 - 1e-7)
            return np.column_stack([np.log(clipped), -np.log1p(-clipped)])

        model = LogisticRegression(C=1e4, max_iter=5000).fit(features(p), target)
        return lambda values: model.predict_proba(features(values))[:, 1]


class Histogram(_OneVsRest):
    """One-vs-rest equal-mass histogram binning: each bin maps to the class frequency in it.

    Args:
        n_bins: Number of bins per class (fewer if the calibration set is small:
            at most one bin per five accounts).
    """

    name = "histogram"

    def __init__(self, n_bins: int = 10) -> None:
        super().__init__()
        if n_bins < 1:
            raise ValueError("n_bins must be positive")
        self.n_bins = n_bins

    def _fit_class(self, p: np.ndarray, target: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        n_bins = max(1, min(self.n_bins, len(p) // 5))
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1]))
        bins = np.searchsorted(edges, p, side="right")
        positives = np.bincount(bins, weights=target, minlength=len(edges) + 1)
        counts = np.bincount(bins, minlength=len(edges) + 1)
        values = positives / np.maximum(counts, 1)
        return lambda new: values[np.searchsorted(edges, new, side="right")]


class Isotonic(_OneVsRest):
    """One-vs-rest isotonic regression."""

    name = "isotonic"

    def _fit_class(self, p: np.ndarray, target: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, target)
        return lambda values: np.asarray(model.predict(values))


def _fit_mixture(components: list[np.ndarray], labels: np.ndarray, l2: float) -> np.ndarray:
    """Simplex weights ``softmax(v)`` minimising NLL of ``sum_k w_k P_k`` plus ``l2 * |v|^2``."""
    stacked = np.stack(components)  # [K, N, C]
    true = stacked[:, np.arange(len(labels)), labels].T  # [N, K]

    def objective(v: np.ndarray) -> tuple[float, np.ndarray]:
        weights = softmax(v)
        mixed = np.clip(true @ weights, _EPS, None)
        loss = float(-np.log(mixed).mean()) + l2 * float(v @ v)
        grad_w = -(true / mixed[:, None]).mean(axis=0)
        grad_v = weights * (grad_w - weights @ grad_w) + 2 * l2 * v
        return loss, grad_v

    result = minimize(objective, np.zeros(len(components)), jac=True, method="L-BFGS-B")
    return np.asarray(softmax(result.x))


class EnsembleTemperature(Calibrator):
    """Mix-n-Match ensemble temperature scaling: ``w1 softmax(z/T) + w2 softmax(z) + w3 / C``."""

    name = "ets"

    def __init__(self, l2: float = 0.0) -> None:
        super().__init__()
        self.l2 = l2
        self.scaling = AffineCalibrator("temperature")
        self.weights: np.ndarray | None = None

    def _components(self, z: np.ndarray) -> list[np.ndarray]:
        uniform = np.full_like(z, 1.0 / z.shape[1])
        return [self.scaling.predict_proba(z), softmax(z, axis=1), uniform]

    def _fit(self, z: np.ndarray, labels: np.ndarray) -> None:
        self.scaling.fit(z, labels)
        self.weights = _fit_mixture(self._components(z), labels, self.l2)

    def _predict(self, z: np.ndarray) -> np.ndarray:
        assert self.weights is not None
        return np.asarray(np.tensordot(self.weights, np.stack(self._components(z)), axes=1))

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "temperature": self.scaling.temperature if self.weights is not None else None,
            "weights": None if self.weights is None else self.weights.tolist(),
        }


class Ensemble(Calibrator):
    """Mixture of member calibrators.

    Args:
        members: Names of the member methods.
        weighting: ``"uniform"``, ``"crossfit"`` (weights learned on out-of-fold
            member predictions inside the calibration set) or ``"insample"``.
        n_folds: Folds of the cross-fitting (reduced if a class is too small).
        l2: Penalty pulling the learned weights towards uniform.
        seed: Seed of the fold assignment.
    """

    def __init__(
        self,
        members: tuple[str, ...] = PAPER_ENSEMBLE_MEMBERS,
        weighting: str = "crossfit",
        n_folds: int = 5,
        l2: float = 1e-2,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if weighting not in ("uniform", "crossfit", "insample"):
            raise ValueError(f"unknown weighting '{weighting}'")
        if len(members) < 2 or n_folds < 2:
            raise ValueError("an ensemble needs at least two members and two folds")
        self.name = {
            "uniform": "ensemble_uniform",
            "crossfit": "ensemble_learned",
            "insample": "ensemble_learned_insample",
        }[weighting]
        self.member_names = members
        self.weighting = weighting
        self.n_folds = n_folds
        self.l2 = l2
        self.seed = seed
        self.members: list[Calibrator] = []
        self.weights: np.ndarray | None = None

    def _folds(self, labels: np.ndarray) -> list[np.ndarray]:
        present = np.bincount(labels)
        smallest = int(present[present > 0].min())
        if smallest >= 2:
            splitter: Any = StratifiedKFold(
                min(self.n_folds, smallest), shuffle=True, random_state=self.seed
            )
            parts = splitter.split(np.zeros(len(labels)), labels)
        else:
            parts = KFold(
                min(self.n_folds, len(labels)), shuffle=True, random_state=self.seed
            ).split(labels)
        return [held_out for _, held_out in parts]

    def _fit(self, z: np.ndarray, labels: np.ndarray) -> None:
        self.members = [make_calibrator(name).fit(z, labels) for name in self.member_names]
        k = len(self.members)
        if self.weighting == "uniform":
            self.weights = np.full(k, 1.0 / k)
            return
        if self.weighting == "insample":
            components = [member.predict_proba(z) for member in self.members]
        else:
            components = [np.zeros_like(z) for _ in range(k)]
            for held_out in self._folds(labels):
                fit_rows = np.setdiff1d(np.arange(len(labels)), held_out)
                for index, name in enumerate(self.member_names):
                    member = make_calibrator(name).fit(z[fit_rows], labels[fit_rows])
                    components[index][held_out] = member.predict_proba(z[held_out])
        self.weights = _fit_mixture(components, labels, self.l2)

    def _predict(self, z: np.ndarray) -> np.ndarray:
        assert self.weights is not None
        return np.asarray(
            np.tensordot(self.weights, np.stack([m.predict_proba(z) for m in self.members]), axes=1)
        )

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "members": list(self.member_names),
            "weights": None if self.weights is None else self.weights.tolist(),
        }


CALIBRATORS: dict[str, Callable[[], Calibrator]] = {
    "none": Identity,
    "temperature": lambda: AffineCalibrator("temperature"),
    "vector": lambda: AffineCalibrator("vector"),
    "matrix": lambda: AffineCalibrator("matrix"),
    "dirichlet": lambda: AffineCalibrator("dirichlet", tune=True),
    "beta": Beta,
    "histogram": Histogram,
    "isotonic": Isotonic,
    "ets": EnsembleTemperature,
    "ensemble_uniform": lambda: Ensemble(weighting="uniform"),
    "ensemble_learned": lambda: Ensemble(weighting="crossfit"),
    "ensemble_learned_insample": lambda: Ensemble(weighting="insample"),
}


def make_calibrator(name: str) -> Calibrator:
    """Create an unfitted calibrator by name (see :data:`CALIBRATORS`)."""
    if name not in CALIBRATORS:
        raise KeyError(f"unknown calibrator '{name}'; choose from {sorted(CALIBRATORS)}")
    return CALIBRATORS[name]()

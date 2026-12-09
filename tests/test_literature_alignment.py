"""Tests for the changes that align the code with the cited methods papers.

* Learn-then-Test uses the exact binomial p-value for binary losses
  (Angelopoulos et al., Ann. Appl. Stat. 2025, Section 3.2).
* Dirichlet calibration chooses its ODIR penalties by cross-validation
  (Kull et al., NeurIPS 2019).
"""

from __future__ import annotations

import numpy as np
import pytest

from ethau.calibration.methods import ODIR_GRID, AffineCalibrator, make_calibrator
from ethau.selective.ltt import (
    binomial_pvalue,
    hoeffding_bentkus_pvalue,
    learn_then_test,
    minimum_accepted,
)


def test_binomial_pvalue_is_valid_and_never_larger_than_hoeffding_bentkus() -> None:
    for n in (10, 50, 200):
        for k in range(0, n + 1, max(1, n // 10)):
            p_binomial = binomial_pvalue(k, n, 0.1)
            assert 0.0 <= p_binomial <= 1.0
            assert p_binomial <= hoeffding_bentkus_pvalue(k / n, n, 0.1) + 1e-12
    # Validity: under a null with risk exactly alpha the p-value is super-uniform.
    rng = np.random.default_rng(0)
    errors = rng.binomial(100, 0.1, size=20000)
    p_values = np.asarray([binomial_pvalue(int(k), 100, 0.1) for k in errors])
    for level in (0.05, 0.1, 0.2):
        assert (p_values <= level).mean() <= level + 0.01
    assert binomial_pvalue(0, 0, 0.1) == 1.0
    with pytest.raises(ValueError):
        binomial_pvalue(5, 3, 0.1)
    with pytest.raises(ValueError):
        binomial_pvalue(0, 3, 1.0)


def test_minimum_accepted_matches_both_p_values() -> None:
    n = minimum_accepted(0.05, 0.1)
    assert binomial_pvalue(0, n, 0.05) <= 0.1 < binomial_pvalue(0, n - 1, 0.05)


def test_learn_then_test_selects_the_p_value_automatically() -> None:
    rng = np.random.default_rng(1)
    scores = rng.uniform(size=600)
    errors = (rng.uniform(size=600) < 0.02 + 0.3 * scores).astype(float)
    grid = np.quantile(scores, np.linspace(0.1, 1.0, 10))
    auto = learn_then_test(scores, errors, grid, alpha=0.1, delta=0.1, max_loss=1.0)
    forced = learn_then_test(
        scores, errors, grid, alpha=0.1, delta=0.1, max_loss=1.0, p_value="hoeffding_bentkus"
    )
    assert auto.p_value_kind == "binomial" and forced.p_value_kind == "hoeffding_bentkus"
    assert np.all(auto.p_values <= forced.p_values + 1e-12)
    assert auto.threshold >= forced.threshold  # at least as many accounts certified
    costs = errors * rng.choice([1.0, 5.0], size=600)
    graded = learn_then_test(scores, costs, grid, alpha=0.3, delta=0.1, max_loss=5.0)
    assert graded.p_value_kind == "hoeffding_bentkus"
    with pytest.raises(ValueError, match="binomial"):
        learn_then_test(scores, costs, grid, alpha=0.3, delta=0.1, max_loss=5.0, p_value="binomial")
    with pytest.raises(ValueError, match="unknown p-value"):
        learn_then_test(scores, errors, grid, alpha=0.1, delta=0.1, max_loss=1.0, p_value="x")


def _logits(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, size=n)
    z = rng.normal(size=(n, 4))
    z[np.arange(n), labels] += 1.5
    return np.log(np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)), labels


def test_dirichlet_tunes_odir_penalties_by_cross_validation() -> None:
    z, labels = _logits(400, 0)
    calibrator = make_calibrator("dirichlet").fit(z, labels)
    info = calibrator.describe()
    assert info["odir_lambda"] in ODIR_GRID and info["odir_mu"] in ODIR_GRID
    probs = calibrator.predict_proba(z)
    assert np.allclose(probs.sum(axis=1), 1.0)
    # Too few accounts per class: the given penalties are kept.
    small_z, small_labels = z[:12], np.asarray([0, 1, 2, 3] * 3)
    fallback = AffineCalibrator("dirichlet", odir=0.5, tune=True).fit(small_z, small_labels)
    assert fallback.describe()["odir_lambda"] == 0.5
    with pytest.raises(ValueError, match="only Dirichlet"):
        AffineCalibrator("matrix", tune=True)
    with pytest.raises(ValueError):
        AffineCalibrator("dirichlet", odir_bias=-1.0)

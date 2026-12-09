"""Tests for ethau.uncertainty.decomposition."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import softmax as scipy_softmax
from scipy.stats import entropy as scipy_entropy

from ethau.uncertainty.decomposition import SCORE_NAMES, decompose, entropy, probs_from_logits

C = 6
LOG_C = float(np.log(C))


def _random_probs(seed: int, s: int = 30, n: int = 50, c: int = C) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.full(c, 0.5), size=(s, n))


def test_entropy_matches_scipy_and_handles_zeros() -> None:
    probs = _random_probs(0)[0]
    assert np.allclose(entropy(probs), scipy_entropy(probs, axis=-1), atol=1e-12)
    assert entropy(np.array([1.0, 0.0, 0.0])) == 0.0
    assert np.isclose(entropy(np.full(C, 1 / C)), LOG_C)


def test_identical_passes_have_zero_epistemic() -> None:
    one = _random_probs(1, s=1)
    result = decompose(np.repeat(one, 30, axis=0))
    assert np.allclose(result.epistemic, 0.0, atol=1e-12)
    assert np.allclose(result.aleatoric, result.total, atol=1e-12)
    assert np.allclose(result.variance, 0.0, atol=1e-15)


def test_single_pass_has_zero_epistemic() -> None:
    result = decompose(_random_probs(2, s=1))
    assert result.n_passes == 1
    assert np.array_equal(result.epistemic, np.zeros_like(result.epistemic))


def test_confident_but_disagreeing_passes_are_purely_epistemic() -> None:
    # Six passes, each certain of a different class: no data noise, full disagreement.
    probs = np.eye(C)[:, None, :]
    result = decompose(probs)
    assert np.allclose(result.aleatoric, 0.0, atol=1e-12)
    assert np.allclose(result.total, LOG_C, atol=1e-12)
    assert np.allclose(result.epistemic, LOG_C, atol=1e-12)


def test_uniform_passes_are_purely_aleatoric() -> None:
    result = decompose(np.full((30, 4, C), 1 / C))
    assert np.allclose(result.aleatoric, LOG_C, atol=1e-12)
    assert np.allclose(result.epistemic, 0.0, atol=1e-12)


def test_additivity_bounds_and_reference_values() -> None:
    probs = _random_probs(3)
    result = decompose(probs)
    assert np.allclose(result.total, result.aleatoric + result.epistemic, atol=1e-12)
    assert (result.epistemic >= 0).all() and (result.aleatoric >= 0).all()
    assert (result.total <= LOG_C + 1e-12).all()
    # Independent reference computed with scipy.
    mean = probs.mean(axis=0)
    assert np.allclose(result.total, scipy_entropy(mean, axis=-1), atol=1e-12)
    assert np.allclose(result.aleatoric, scipy_entropy(probs, axis=-1).mean(axis=0), atol=1e-12)
    assert np.allclose(result.mean_probs, mean, atol=1e-12)
    assert np.array_equal(result.prediction, mean.argmax(axis=-1))
    assert np.allclose(result.confidence, mean.max(axis=-1), atol=1e-12)


def test_variance_matches_the_squared_distance_formula() -> None:
    probs = _random_probs(4)
    mean = probs.mean(axis=0, keepdims=True)
    reference = ((probs - mean) ** 2).sum(axis=-1).mean(axis=0)
    assert np.allclose(decompose(probs).variance, reference, atol=1e-12)


def test_epistemic_equals_mean_kl_to_the_average() -> None:
    # I(y; w) = E_s KL(p_s || p_bar): a second, independent formula for the same quantity.
    probs = _random_probs(5) * 0.98 + 0.02 / C
    mean = probs.mean(axis=0)
    kl = (probs * (np.log(probs) - np.log(mean))).sum(axis=-1).mean(axis=0)
    assert np.allclose(decompose(probs).epistemic, kl, atol=1e-10)


def test_invariant_to_pass_and_class_permutations() -> None:
    probs = _random_probs(6)
    rng = np.random.default_rng(0)
    base = decompose(probs)
    shuffled_passes = decompose(probs[rng.permutation(probs.shape[0])])
    shuffled_classes = decompose(probs[:, :, rng.permutation(C)])
    for other in (shuffled_passes, shuffled_classes):
        for name in ("total", "aleatoric", "epistemic", "variance", "confidence"):
            assert np.allclose(getattr(base, name), getattr(other, name), atol=1e-12)


def test_normalize_scales_entropies_to_unit_interval() -> None:
    probs = _random_probs(7)
    raw, scaled = decompose(probs), decompose(probs, normalize=True)
    assert scaled.normalized and not raw.normalized
    for name in ("total", "aleatoric", "epistemic"):
        assert np.allclose(getattr(scaled, name), getattr(raw, name) / LOG_C, atol=1e-12)
        assert (getattr(scaled, name) <= 1 + 1e-12).all()
    assert np.allclose(scaled.variance, raw.variance)


def test_float32_inputs_are_accepted_and_renormalised() -> None:
    probs = _random_probs(8).astype(np.float32)
    result = decompose(probs)
    assert result.mean_probs.dtype == np.float64
    assert np.allclose(result.mean_probs.sum(axis=-1), 1.0, atol=1e-12)


def test_scores() -> None:
    result = decompose(_random_probs(9))
    for name in SCORE_NAMES:
        assert result.score(name).shape == (50,)
    assert np.allclose(result.score("max_prob"), 1.0 - result.confidence)
    assert np.array_equal(result.score("epistemic"), result.epistemic)
    with pytest.raises(KeyError):
        result.score("entropy")


@pytest.mark.parametrize(
    "bad",
    [
        np.full((30, C), 1 / C),  # missing pass axis
        np.full((0, 4, C), 1 / C),  # no passes
        np.ones((3, 4, 1)),  # one class
        np.full((3, 4, C), 0.5),  # does not sum to one
        np.random.default_rng(0).normal(size=(3, 4, C)),  # logits, not probabilities
        np.full((3, 4, C), np.nan),
    ],
)
def test_invalid_inputs_raise(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        decompose(bad)


def test_negative_probabilities_raise() -> None:
    bad = np.full((2, 3, C), 1 / C)
    bad[0, 0, 0], bad[0, 0, 1] = -0.1, 1 / C + 0.1 + 1 / C
    with pytest.raises(ValueError, match="non-negative"):
        decompose(bad)


def test_probs_from_logits_matches_scipy_and_is_stable() -> None:
    logits = np.random.default_rng(1).normal(scale=5.0, size=(30, 20, C))
    assert np.allclose(probs_from_logits(logits), scipy_softmax(logits, axis=-1), atol=1e-12)
    extreme = np.array([[1e4, 0.0, -1e4], [-1e4, -1e4, -1e4]])
    probs = probs_from_logits(extreme)
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs[0], [1.0, 0.0, 0.0]) and np.allclose(probs[1], 1 / 3)
    with pytest.raises(ValueError):
        probs_from_logits(np.array([[0.0, np.inf]]))


def test_more_disagreement_gives_more_epistemic_uncertainty() -> None:
    # Two passes move apart symmetrically around the uniform distribution (binary case).
    values = []
    for delta in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        probs = np.array([[[0.5 + delta, 0.5 - delta]], [[0.5 - delta, 0.5 + delta]]])
        values.append(float(decompose(probs).epistemic[0]))
    assert values[0] == 0.0
    assert all(b > a for a, b in zip(values, values[1:], strict=False))
    assert np.isclose(values[-1], np.log(2))

"""Input checks shared by the metric modules."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["check_labels", "check_probs", "check_scores"]


def check_labels(labels: ArrayLike, n_classes: int, name: str = "labels") -> np.ndarray:
    """Return ``labels`` as a 1-D ``int64`` array of class indices in ``[0, n_classes)``."""
    array = np.asarray(labels)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must contain integer class indices")
    if array.min() < 0 or array.max() >= n_classes:
        raise ValueError(f"{name} must lie in [0, {n_classes - 1}]")
    return array.astype(np.int64)


def check_probs(
    probs: ArrayLike, labels: ArrayLike, atol: float = 1e-4
) -> tuple[np.ndarray, np.ndarray]:
    """Validate an ``[N, C]`` probability matrix and its ``[N]`` labels.

    Returns the probabilities in double precision, renormalised exactly, and the
    labels as ``int64``.
    """
    array = np.asarray(probs, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 2:
        raise ValueError(f"probs must have shape [N, C] with C >= 2, got {array.shape}")
    if not np.all(np.isfinite(array)) or array.min() < 0.0:
        raise ValueError("probs must be finite and non-negative")
    sums = array.sum(axis=1, keepdims=True)
    if np.abs(sums - 1.0).max() > atol:
        raise ValueError("probs must sum to one over the class axis")
    label_array = check_labels(labels, array.shape[1])
    if len(label_array) != len(array):
        raise ValueError("probs and labels must have the same length")
    return array / sums, label_array


def check_scores(*arrays: ArrayLike) -> tuple[np.ndarray, ...]:
    """Validate equally long, finite, non-empty 1-D arrays and return them as ``float64``."""
    converted = tuple(np.asarray(array, dtype=np.float64) for array in arrays)
    length = converted[0].shape[0] if converted[0].ndim == 1 else -1
    for array in converted:
        if array.ndim != 1 or array.shape[0] != length or length == 0:
            raise ValueError("inputs must be non-empty one-dimensional arrays of equal length")
        if not np.all(np.isfinite(array)):
            raise ValueError("inputs must be finite")
    return converted

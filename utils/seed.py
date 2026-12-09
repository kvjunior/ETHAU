"""Seeding and reproducibility.

Two mechanisms are provided.

``derive_seed`` / ``make_rng``
    Independent, named random streams derived from one base seed. Data
    splitting, noise injection and bootstrap resampling each draw from their own
    stream, so adding or reordering one experiment never changes the random
    numbers seen by another.

``set_global_seed``
    Seeds the global generators of ``random``, NumPy and (when installed)
    PyTorch, for code that cannot take an explicit generator (weight
    initialisation, dropout masks).
"""

from __future__ import annotations

import hashlib
import os
import random
from typing import Any

import numpy as np

__all__ = ["derive_seed", "make_rng", "seed_worker", "set_global_seed"]

_MAX_SEED = 2**32 - 1


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    seed = int(seed)
    if not 0 <= seed <= _MAX_SEED:
        raise ValueError(f"seed must be in [0, {_MAX_SEED}], got {seed}")
    return seed


def derive_seed(base_seed: int, *keys: str | int) -> int:
    """Derive a 32-bit child seed from ``base_seed`` and a sequence of keys.

    The derivation uses SHA-256, so it is identical across processes, platforms
    and Python versions (unlike the built-in ``hash``, which is salted per
    process). Different key sequences give statistically independent seeds.

    Example: ``derive_seed(0, "outer", 3)`` is the seed of the outer
    cross-validation shuffle in repetition 3 of base seed 0.
    """
    base_seed = _check_seed(base_seed)
    parts = [str(base_seed)]
    for key in keys:
        if isinstance(key, bool) or not isinstance(key, (str, int, np.integer)):
            raise TypeError(f"keys must be str or int, got {type(key).__name__}")
        # The type tag keeps the string "1" and the integer 1 distinct.
        tag = "s" if isinstance(key, str) else "i"
        parts.append(f"{tag}:{key}")
    # A control-character separator keeps ("a", "b") and ("a/b",) distinct.
    payload = "\x1f".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def make_rng(base_seed: int, *keys: str | int) -> np.random.Generator:
    """Return a NumPy generator for the stream named by ``base_seed`` and ``keys``."""
    return np.random.default_rng(derive_seed(base_seed, *keys))


def set_global_seed(seed: int, deterministic: bool = True) -> dict[str, Any]:
    """Seed ``random``, NumPy and PyTorch global generators.

    Call this once, at the very start of a run, before any CUDA operation.

    Args:
        seed: Seed in ``[0, 2**32 - 1]``.
        deterministic: If true and PyTorch is installed, also request
            deterministic algorithms (cuDNN determinism on, benchmark mode off,
            ``torch.use_deterministic_algorithms(True, warn_only=True)``).
            Operations without a deterministic implementation then emit a
            warning instead of silently varying between runs.

    Returns:
        A record of what was set, to be stored with the run's results.

    Notes:
        ``PYTHONHASHSEED`` cannot be changed after the interpreter has started;
        its current value is only recorded. No code in this package depends on
        hash ordering.
    """
    seed = _check_seed(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - legacy global state used by third-party code

    record: dict[str, Any] = {
        "seed": seed,
        "deterministic": bool(deterministic),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "numpy_version": np.__version__,
        "torch_version": None,
        "cuda_available": False,
    }

    try:
        import torch
    except ImportError:
        return record

    if deterministic:
        # Required by cuBLAS for deterministic matrix products on CUDA >= 10.2.
        # It is read when cuBLAS initialises, hence "before any CUDA operation".
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    torch.manual_seed(seed)
    cuda_available = bool(torch.cuda.is_available())
    if cuda_available:
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

    record["torch_version"] = str(torch.__version__)
    record["cuda_available"] = cuda_available
    record["cublas_workspace_config"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    return record


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and ``random`` inside a ``DataLoader`` worker process.

    The ``worker_id`` argument is required by PyTorch and is not used.

    Pass as ``worker_init_fn`` together with a seeded ``torch.Generator`` given
    to the loader's ``generator`` argument. PyTorch assigns every worker its own
    seed derived from that generator; this function propagates it to the two
    libraries PyTorch does not seed itself.
    """
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)  # noqa: NPY002
    random.seed(worker_seed)

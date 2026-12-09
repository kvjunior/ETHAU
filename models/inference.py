"""Deterministic and Monte Carlo inference."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from ethau.models.static import EthauStatic
from ethau.utils.seed import derive_seed

__all__ = ["predict_logits"]


@torch.no_grad()
def predict_logits(
    model: EthauStatic,
    loader: DataLoader,
    *,
    n_passes: int = 1,
    sources: Iterable[str] = (),
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Run ``n_passes`` forward passes over ``loader`` and return the logits.

    The model is put in evaluation mode with exactly the given sources of
    randomness active; its previous mode and sources are restored afterwards.
    With no source the model is deterministic and a single pass is computed,
    whatever ``n_passes`` is.

    The random numbers of pass ``s`` are drawn from a generator state derived
    from ``seed`` and ``s``, so the result is reproducible and does not depend
    on what was computed before the call. The global random state of PyTorch is
    saved before and restored after the call, so calling this function (for
    example for validation during training) does not alter the random numbers
    used by the caller.

    Args:
        model: The classifier.
        loader: Loader over the accounts, without shuffling.
        n_passes: Number of stochastic passes ``S``.
        sources: Sources of randomness to keep active.
        seed: Base seed of the passes.
        device: Device on which to run.

    Returns:
        ``float32`` array of shape ``[S, N, C]`` (``S = 1`` if deterministic),
        with accounts in loader order.
    """
    if n_passes < 1:
        raise ValueError("n_passes must be positive")
    chosen = frozenset(sources)
    was_training, previous = model.training, model.mc_sources
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    model.eval()
    model.set_mc_sources(chosen)
    try:
        passes = []
        for index in range(n_passes if chosen else 1):
            if chosen:
                torch.manual_seed(derive_seed(seed, "mc-pass", index))
            outputs = [model(batch.to(device)).float().cpu() for batch in loader]
            passes.append(torch.cat(outputs, dim=0))
        return torch.stack(passes, dim=0).numpy()
    finally:
        model.set_mc_sources(previous)
        model.train(was_training)
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

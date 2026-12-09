"""Access to stored runs laid out as ``<runs>/<split>/<member>/<role>.npz``.

``member`` is ``seed<k>`` for a single model and ``ensemble`` for a deep
ensemble. Calibration and risk control read the ``calib``, ``thresh`` and
``test`` roles of every split.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from ethau.predictions import PredictionSet, load_predictions

__all__ = ["iter_runs"]


def iter_runs(
    runs_dir: str | Path,
    member: str,
    roles: Sequence[str] = ("calib", "thresh", "test"),
    splits_glob: str = "*",
) -> Iterator[tuple[str, dict[str, PredictionSet]]]:
    """Yield ``(split name, {role: predictions})`` for every split, in sorted order.

    The roles of one split are checked to come from the same experiment, split
    and model seed. ``splits_glob`` restricts the splits, e.g. ``"kfold_r0_*"``
    for the folds of one cross-fitting repetition: analyses that pool test
    accounts must use one repetition, in which every account occurs once.

    Raises:
        FileNotFoundError: If no split has the member, or a split lacks a role.
        ValueError: If the roles of one split are inconsistent.
    """
    root = Path(runs_dir)
    folders = sorted(path for path in root.glob(f"{splits_glob}/{member}") if path.is_dir())
    if not folders:
        raise FileNotFoundError(f"no runs '{member}' below {root}")
    for folder in folders:
        missing = [role for role in roles if not (folder / f"{role}.npz").exists()]
        if missing:
            raise FileNotFoundError(f"{folder}: missing roles {missing}")
        loaded = {role: load_predictions(folder / f"{role}.npz") for role in roles}
        first = loaded[roles[0]]
        for role, item in loaded.items():
            for key in ("experiment", "split", "split_fingerprint", "model_seed"):
                if item.meta[key] != first.meta[key]:
                    raise ValueError(f"{folder}: role '{role}' differs in '{key}'")
            if item.class_names != first.class_names:
                raise ValueError(f"{folder}: role '{role}' has different classes")
        yield folder.parent.name, loaded

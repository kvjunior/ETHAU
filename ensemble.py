"""Assemble deep ensembles from stored runs.

The members are ordinary runs of :mod:`ethau.train` with different model seeds,
stored as ``<runs>/<split>/seed<k>/<role>.npz``. For every split and role this
module stacks the members' predictions (:func:`ethau.predictions.combine_members`)
and writes them to ``<out>/<split>/ensemble/<role>.npz``, where they can be
evaluated, calibrated and thresholded like the predictions of a single model.

Command line::

    python -m ethau.ensemble --runs results/ensemble_member/grouped --seeds 0 1 2 3 4 \\
        --out results/deep_ensemble/grouped --experiment deep_ensemble
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ethau.predictions import combine_members, load_predictions, save_predictions
from ethau.train import PREDICTED_ROLES

__all__ = ["build_ensembles"]


def build_ensembles(
    runs_dir: str | Path,
    seeds: Sequence[int],
    out_dir: str | Path,
    *,
    experiment: str | None = None,
) -> list[Path]:
    """Combine the runs of ``seeds`` for every split found in ``runs_dir``.

    A split is used only when every requested seed is present for it; a split
    with some seeds missing raises, so that an incomplete ensemble is never
    reported as complete.

    Returns:
        The written prediction files.

    Raises:
        FileNotFoundError: If no split has runs, or a split lacks a seed or a role.
    """
    root = Path(runs_dir)
    if len(seeds) < 2:
        raise ValueError("an ensemble needs at least two seeds")
    split_dirs = sorted(path for path in root.iterdir() if path.is_dir()) if root.is_dir() else []
    if not split_dirs:
        raise FileNotFoundError(f"no runs found in {root}")
    written: list[Path] = []
    for split_dir in split_dirs:
        member_dirs = [split_dir / f"seed{seed}" for seed in seeds]
        missing = [path.name for path in member_dirs if not path.is_dir()]
        if missing:
            raise FileNotFoundError(f"{split_dir.name}: missing members {missing}")
        roles = [role for role in PREDICTED_ROLES if (member_dirs[0] / f"{role}.npz").exists()]
        for role in roles:
            files = [path / f"{role}.npz" for path in member_dirs]
            absent = [str(path) for path in files if not path.exists()]
            if absent:
                raise FileNotFoundError(f"missing prediction files {absent}")
            combined = combine_members([load_predictions(path) for path in files], experiment)
            target = Path(out_dir) / split_dir.name / "ensemble" / f"{role}.npz"
            save_predictions(combined, target)
            written.append(target)
    return written


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Assemble deep ensembles from stored runs.")
    parser.add_argument("--runs", type=Path, required=True, help="directory of member runs")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--experiment", default=None)
    args = parser.parse_args()
    files = build_ensembles(args.runs, args.seeds, args.out, experiment=args.experiment)
    print(f"wrote {len(files)} prediction files to {args.out}")


if __name__ == "__main__":
    main()

"""Hyper-parameter search with the same budget for every model.

A fair comparison gives every method the same tuning effort. For each model the
search evaluates the same number of trials (``n_trials``), drawn from a search
space shared by all models of its kind, and selects the trial with the best mean
validation macro-F1 over the given splits (usually the five folds of one
cross-fitting repetition). The base configuration is always trial 0, so tuning
can only improve on it.

Only the ``train`` and ``val`` roles are used: the calibration, threshold and
test accounts never influence the choice.

Search spaces are YAML files mapping dotted keys of the configuration to lists
of values, for example::

    kind: graph                # or: tabular
    n_trials: 12
    seed: 0
    space:
      model.hidden_dim: [32, 64, 128]
      train.learning_rate: [0.0003, 0.001, 0.003]

If the full grid has at most ``n_trials`` points it is evaluated completely;
otherwise ``n_trials - 1`` points are drawn without replacement. Combinations
that are invalid for a model (for example an attention setting for GCN) are
skipped and reported.

Command line::

    python -m ethau.tuning --base configs/baselines/gat.yaml --space configs/tuning/graph.yaml \\
        --dataset data/public/dataset.npz --splits data/public/splits_grouped.json \\
        --split kfold_r0_f0 kfold_r0_f1 kfold_r0_f2 kfold_r0_f3 kfold_r0_f4 \\
        --out results/tuning/gat --select-to results/configs/gat.yaml
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ethau.data.graphs import GraphDataset, load_dataset
from ethau.data.splits import Split, load_splits
from ethau.utils.seed import make_rng

__all__ = ["SearchSpace", "load_base", "load_space", "sample_trials", "tune"]


class SearchSpace:
    """A search space: the kind of model, the number of trials, the seed and the values."""

    def __init__(self, kind: str, n_trials: int, seed: int, space: dict[str, list[Any]]) -> None:
        if kind not in ("graph", "tabular"):
            raise ValueError(f"unknown kind '{kind}'")
        if n_trials < 1:
            raise ValueError("n_trials must be positive")
        if not space or any(
            not isinstance(values, list) or not values for values in space.values()
        ):
            raise ValueError("every key of the space needs a non-empty list of values")
        self.kind, self.n_trials, self.seed, self.space = kind, n_trials, seed, dict(space)


def load_space(path: str | Path) -> SearchSpace:
    """Load a search space from YAML."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(data) - {"kind", "n_trials", "seed", "space"}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    return SearchSpace(
        data.get("kind", "graph"),
        int(data.get("n_trials", 12)),
        int(data.get("seed", 0)),
        data.get("space") or {},
    )


def load_base(path: str | Path) -> dict[str, Any]:
    """Load a base configuration as a nested dictionary."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the configuration must be a mapping")
    return data


def _apply(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(base)
    for dotted, value in overrides.items():
        node = config
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
            if not isinstance(node, dict):
                raise ValueError(f"'{dotted}' does not address a configuration section")
        node[leaf] = value
    return config


def sample_trials(space: SearchSpace) -> list[dict[str, Any]]:
    """Overrides of every trial; trial 0 is the empty override (the base configuration)."""
    keys = sorted(space.space)
    grid = [
        dict(zip(keys, values, strict=True))
        for values in itertools.product(*(space.space[k] for k in keys))
    ]
    if len(grid) + 1 <= space.n_trials:
        chosen = grid
    else:
        rng = make_rng(space.seed, "tuning")
        chosen = [
            grid[index]
            for index in sorted(
                rng.choice(len(grid), size=space.n_trials - 1, replace=False).tolist()
            )
        ]
    return [{}, *chosen]


def _validate(kind: str, config: dict[str, Any]) -> Any:
    if kind == "graph":
        from ethau.config import RunConfig

        return RunConfig.from_dict(config)
    from ethau.baselines.tabular import TabularConfig

    return TabularConfig(**config)


def _train(kind: str, dataset: GraphDataset, split: Split, config: Any, out: Path) -> float:
    if kind == "graph":
        from ethau.train import train_split

        info = train_split(dataset, split, config, model_seed=0, out_dir=out).info
    else:
        from ethau.baselines.tabular import train_tabular_split

        info = train_tabular_split(dataset, split, config, model_seed=0, out_dir=out).info
    return float(info["best_val_macro_f1"])


def _to_plain(config: Any) -> dict[str, Any]:
    if hasattr(config, "to_dict"):
        plain: dict[str, Any] = config.to_dict()
        return plain
    return asdict(config)


def tune(
    base_path: str | Path,
    space: SearchSpace,
    dataset: GraphDataset,
    splits: Sequence[Split],
    out_dir: str | Path,
    *,
    select_to: str | Path | None = None,
) -> dict[str, Any]:
    """Run the search and return (and write to ``<out>/tuning.json``) its record.

    The selected configuration keeps the base experiment name, so downstream
    results are filed under the model's usual name. With ``select_to`` it is
    also written as YAML.
    """
    base = load_base(base_path)
    experiment = str(base.get("experiment", Path(base_path).stem))
    target = Path(out_dir)
    trials: list[dict[str, Any]] = []
    for index, overrides in enumerate(sample_trials(space)):
        record: dict[str, Any] = {"trial": index, "overrides": overrides}
        try:
            config = _validate(
                space.kind, _apply(base, {**overrides, "experiment": f"{experiment}_t{index}"})
            )
        except (ValueError, TypeError) as error:
            record["skipped"] = str(error)
            trials.append(record)
            continue
        scores = [
            _train(space.kind, dataset, split, config, target / f"t{index}") for split in splits
        ]
        record["val_macro_f1"] = scores
        record["mean_val_macro_f1"] = float(np.mean(scores))
        trials.append(record)
    scored = [trial for trial in trials if "mean_val_macro_f1" in trial]
    if not scored:
        raise ValueError("no valid trial")
    best = max(scored, key=lambda trial: (trial["mean_val_macro_f1"], -trial["trial"]))
    selected = _to_plain(_validate(space.kind, _apply(base, best["overrides"])))
    selected["experiment"] = experiment
    report = {
        "experiment": experiment,
        "base": str(base_path),
        "kind": space.kind,
        "space": space.space,
        "n_trials": space.n_trials,
        "splits": [split.name for split in splits],
        "trials": trials,
        "selected_trial": best["trial"],
        "selected_config": selected,
    }
    target.mkdir(parents=True, exist_ok=True)
    temporary = target / "tuning.json.tmp"
    temporary.write_text(
        json.dumps(report, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, target / "tuning.json")
    if select_to is not None:
        path = Path(select_to)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            f"# Selected by ethau.tuning (trial {best['trial']} of {len(trials)}) "
            f"from {base_path}\n"
        )
        path.write_text(header + yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")
    return report


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Hyper-parameter search on validation accounts.")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--space", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--split", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--select-to", type=Path, default=None)
    args = parser.parse_args()
    splits = load_splits(args.splits)
    missing = [name for name in args.split if name not in splits]
    if missing:
        raise SystemExit(f"unknown splits: {missing}")
    report = tune(
        args.base,
        load_space(args.space),
        load_dataset(args.dataset),
        [splits[n] for n in args.split],
        args.out,
        select_to=args.select_to,
    )
    best = report["trials"][report["selected_trial"]]
    print(
        f"{report['experiment']}: trial {report['selected_trial']} selected, "
        f"mean val macro-F1 {best['mean_val_macro_f1']:.4f}, overrides {best['overrides']}"
    )


if __name__ == "__main__":
    main()

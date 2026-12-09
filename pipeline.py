"""Run every experiment of the paper from one manifest.

The manifest (``configs/experiments.yaml``) lists the data, the models, the seeds
and repetitions, and the settings of every analysis. The pipeline turns it into
tasks, grouped in steps that run in order:

``data``           build the public benchmark and its splits
``configs``        write the effective configuration of every model (with the
                   manifest's ``overrides``) to ``<root>/configs/base``
``tune``           equal-budget hyper-parameter search per model (validation
                   accounts of one repetition only) -> ``<root>/configs/<model>.yaml``;
                   without tuning, the base configuration is copied
``train``          every model x protocol x seed on all splits
``ensemble``       deep ensembles from their members
``evaluate``       pooled test metrics per model, protocol, repetition and member
``mc_ablation``    re-inference with each set of randomness sources, and its metrics
``calibration``    calibration study per model
``risk``           risk-controlled triage per model, calibrator, cost and alpha
``interventions``  training-time and test-time interventions and their summaries
``latency``        latency and throughput (run one task at a time)
``report``         tables and figures

Within a step, tasks run in parallel (``--jobs``) unless the step is marked
exclusive. A task is skipped when all its outputs exist, so an interrupted run
continues where it stopped; ``--force`` reruns everything. The output of every
task goes to ``<root>/logs/<step>/<task>.log``.

Command line::

    python -m ethau.pipeline --manifest configs/experiments.yaml --jobs 4
    python -m ethau.pipeline --manifest configs/experiments.yaml --steps evaluate report
    python -m ethau.pipeline --manifest configs/experiments.yaml --dry-run
"""

from __future__ import annotations

import argparse
import copy
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import yaml

__all__ = ["STEPS", "Manifest", "Task", "build_tasks", "load_manifest", "run_pipeline"]

STEPS: tuple[str, ...] = (
    "data",
    "configs",
    "tune",
    "train",
    "ensemble",
    "evaluate",
    "mc_ablation",
    "calibration",
    "risk",
    "interventions",
    "latency",
    "report",
)
_EXCLUSIVE_STEPS = {"latency"}
_TRAINING_INTERVENTIONS = ("label_noise", "train_size", "loco")
_PERTURBATIONS = ("feature_noise", "edge_drop", "neighbour_shuffle")


@dataclass(frozen=True)
class Task:
    """One command of the pipeline.

    Attributes:
        step: Step the task belongs to.
        name: Unique name within the step (used for the log file).
        argv: Command, without the Python interpreter (``["-m", "ethau.train", ...]``)
            or ``None`` for an in-process action.
        outputs: Files whose existence marks the task as done.
        action: In-process action used instead of ``argv``.
    """

    step: str
    name: str
    argv: tuple[str, ...] | None
    outputs: tuple[Path, ...]
    action: Callable[[], None] | None = field(default=None, compare=False)

    def done(self) -> bool:
        """Whether every output exists."""
        return bool(self.outputs) and all(path.exists() for path in self.outputs)


@dataclass
class Manifest:
    """Parsed manifest; see ``configs/experiments.yaml`` for the meaning of the fields."""

    root: Path
    data: dict[str, Any]
    protocols: list[str]
    repeats: list[int]
    seeds: list[int]
    models: dict[str, Path]
    reference: str
    tuning: dict[str, Any]
    ensembles: dict[str, dict[str, Any]]
    mc_ablation: dict[str, Any] | None
    calibration: dict[str, Any] | None
    risk: dict[str, Any] | None
    interventions: dict[str, Any] | None
    latency: dict[str, Any] | None
    overrides: dict[str, Any]

    # -- derived quantities ------------------------------------------------- #

    @property
    def n_folds(self) -> int:
        return int(self.data.get("n_folds", 5))

    def split_names(self, repeats: Iterable[int] | None = None) -> list[str]:
        """Names of the splits of the given repetitions (all by default)."""
        chosen = self.repeats if repeats is None else list(repeats)
        return [f"kfold_r{r}_f{f}" for r in chosen for f in range(self.n_folds)]

    def is_tabular(self, model: str) -> bool:
        return model.startswith("gbdt")

    def is_stochastic(self, model: str) -> bool:
        """Whether the model's predictions carry several passes (epistemic score available)."""
        if model in self.ensembles:
            return True
        if self.is_tabular(model):
            return False
        config = yaml.safe_load(self.models[model].read_text(encoding="utf-8")) or {}
        return bool(
            (config.get("mc") or {}).get("sources", ["hidden", "edge", "attention", "weights"])
        )

    def seeds_of(self, model: str) -> list[int]:
        """Seeds trained for a model: tabular models are deterministic (seed 0)."""
        if self.is_tabular(model):
            return [0]
        seeds = set(self.seeds)
        for ensemble in self.ensembles.values():
            if ensemble["member"] == model:
                seeds |= set(ensemble["seeds"])
        return sorted(seeds)

    def config_path(self, model: str) -> Path:
        return self.root / "configs" / f"{model}.yaml"

    def runs_dir(self, model: str, protocol: str) -> Path:
        return self.root / "runs" / model / protocol

    @property
    def dataset(self) -> Path:
        return self.root / "data" / "dataset.npz"

    def splits_file(self, protocol: str) -> Path:
        return self.root / "data" / f"splits_{protocol}.json"


def load_manifest(path: str | Path, root: str | Path | None = None) -> Manifest:
    """Load and validate a manifest; relative paths are resolved against its directory's parent."""
    source = Path(path)
    data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    known = {
        "root",
        "data",
        "protocols",
        "repeats",
        "seeds",
        "models",
        "reference",
        "tuning",
        "ensembles",
        "mc_ablation",
        "calibration",
        "risk",
        "interventions",
        "latency",
        "overrides",
    }
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"{source}: unknown manifest keys {sorted(unknown)}")
    base = source.resolve().parent.parent

    def resolve(value: str | Path) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else base / candidate

    models = {name: resolve(config) for name, config in (data.get("models") or {}).items()}
    if not models:
        raise ValueError("the manifest lists no models")
    manifest = Manifest(
        root=Path(root) if root is not None else resolve(data.get("root", "results")),
        data=dict(data.get("data") or {}),
        protocols=list(data.get("protocols") or ["grouped"]),
        repeats=[int(r) for r in data.get("repeats") or [0]],
        seeds=[int(s) for s in data.get("seeds") or [0]],
        models=models,
        reference=str(data.get("reference", next(iter(models)))),
        tuning=dict(data.get("tuning") or {"enabled": False}),
        ensembles=dict(data.get("ensembles") or {}),
        mc_ablation=data.get("mc_ablation"),
        calibration=data.get("calibration"),
        risk=data.get("risk"),
        interventions=data.get("interventions"),
        latency=data.get("latency"),
        overrides=dict(data.get("overrides") or {}),
    )
    if "dbg4eth_root" in manifest.data:
        manifest.data["dbg4eth_root"] = str(resolve(manifest.data["dbg4eth_root"]))
    for key in ("graph_space", "tabular_space"):
        if key in manifest.tuning:
            manifest.tuning[key] = str(resolve(manifest.tuning[key]))
    unknown_kinds = set(manifest.overrides) - {"graph", "tabular"}
    if unknown_kinds:
        raise ValueError(
            f"overrides must be grouped under 'graph' and 'tabular', got {sorted(unknown_kinds)}"
        )
    for protocol in manifest.protocols:
        if protocol not in ("grouped", "random"):
            raise ValueError(f"unknown protocol '{protocol}'")
    if manifest.reference not in models:
        raise ValueError(f"reference model '{manifest.reference}' is not among the models")
    for name, ensemble in manifest.ensembles.items():
        if ensemble.get("member") not in models or len(ensemble.get("seeds", [])) < 2:
            raise ValueError(
                f"ensemble '{name}' needs a listed member model and at least two seeds"
            )
    for section in ("mc_ablation", "calibration", "risk", "interventions", "latency"):
        value = getattr(manifest, section)
        if value is None:
            continue
        listed = value.get("models", [value.get("model")])
        missing = [m for m in listed if m not in models and m not in manifest.ensembles]
        if missing:
            raise ValueError(f"{section}: unknown models {missing}")
    return manifest


# --------------------------------------------------------------------------- #
# Task construction
# --------------------------------------------------------------------------- #


def _py(module: str, *arguments: object) -> tuple[str, ...]:
    return ("-m", module, *(str(argument) for argument in arguments))


def _write_effective_config(manifest: Manifest, model: str) -> None:
    """Write the base configuration of ``model`` with the manifest overrides applied."""
    config = yaml.safe_load(manifest.models[model].read_text(encoding="utf-8")) or {}
    config = copy.deepcopy(config)
    kind = "tabular" if manifest.is_tabular(model) else "graph"
    for dotted, value in (manifest.overrides.get(kind) or {}).items():
        node = config
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    config["experiment"] = model
    target = manifest.root / "configs" / "base" / f"{model}.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        f"# Effective base configuration of '{model}' (manifest overrides applied)\n"
        + yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )


def _copy_base(manifest: Manifest, model: str) -> None:
    shutil.copyfile(
        manifest.root / "configs" / "base" / f"{model}.yaml", manifest.config_path(model)
    )


def _members(manifest: Manifest, model: str) -> list[str]:
    return (
        ["ensemble"]
        if model in manifest.ensembles
        else [f"seed{s}" for s in manifest.seeds_of(model)]
    )


def build_tasks(manifest: Manifest, step: str) -> list[Task]:
    """Tasks of one step (the split names follow from the manifest, so no file is read)."""
    m, root = manifest, manifest.root
    tasks: list[Task] = []
    if step == "data":
        tasks.append(
            Task(
                step,
                "public_benchmark",
                _py(
                    "ethau.data.public_benchmark",
                    "--dbg4eth-root",
                    m.data["dbg4eth_root"],
                    "--out-dir",
                    root / "data",
                    "--seed",
                    m.data.get("seed", 0),
                    "--n-folds",
                    m.n_folds,
                    "--n-repeats",
                    max(m.repeats) + 1,
                ),
                (root / "data" / "report.json", root / "data" / "dataset.npz"),
            )
        )
    elif step == "configs":
        for model in m.models:
            tasks.append(
                Task(
                    step,
                    model,
                    None,
                    (root / "configs" / "base" / f"{model}.yaml",),
                    action=partial(_write_effective_config, m, model),
                )
            )
    elif step == "tune":
        enabled = bool(m.tuning.get("enabled", False))
        protocol = m.tuning.get("protocol", m.protocols[0])
        repeat = int(m.tuning.get("repeat", m.repeats[0]))
        for model in m.models:
            output = (m.config_path(model),)
            if not enabled:
                tasks.append(Task(step, model, None, output, action=partial(_copy_base, m, model)))
                continue
            space = m.tuning["tabular_space" if m.is_tabular(model) else "graph_space"]
            tasks.append(
                Task(
                    step,
                    model,
                    _py(
                        "ethau.tuning",
                        "--base",
                        root / "configs" / "base" / f"{model}.yaml",
                        "--space",
                        space,
                        "--dataset",
                        m.dataset,
                        "--splits",
                        m.splits_file(protocol),
                        "--split",
                        *m.split_names([repeat]),
                        "--out",
                        root / "tuning" / model,
                        "--select-to",
                        m.config_path(model),
                    ),
                    output,
                )
            )
    elif step == "train":
        for model in m.models:
            module = "ethau.baselines.tabular" if m.is_tabular(model) else "ethau.train"
            for protocol in m.protocols:
                for seed in m.seeds_of(model):
                    outputs = tuple(
                        m.runs_dir(model, protocol) / split / f"seed{seed}" / "run.json"
                        for split in m.split_names()
                    )
                    argv = [
                        "--dataset",
                        m.dataset,
                        "--splits",
                        m.splits_file(protocol),
                        "--split",
                        *m.split_names(),
                        "--config",
                        m.config_path(model),
                        "--seed",
                        seed,
                        "--out",
                        m.runs_dir(model, protocol),
                    ]
                    tasks.append(
                        Task(step, f"{model}_{protocol}_seed{seed}", _py(module, *argv), outputs)
                    )
    elif step == "ensemble":
        for name, ensemble in m.ensembles.items():
            for protocol in m.protocols:
                outputs = tuple(
                    m.runs_dir(name, protocol) / split / "ensemble" / "test.npz"
                    for split in m.split_names()
                )
                tasks.append(
                    Task(
                        step,
                        f"{name}_{protocol}",
                        _py(
                            "ethau.ensemble",
                            "--runs",
                            m.runs_dir(ensemble["member"], protocol),
                            "--seeds",
                            *ensemble["seeds"],
                            "--out",
                            m.runs_dir(name, protocol),
                            "--experiment",
                            name,
                        ),
                        outputs,
                    )
                )
    elif step == "evaluate":
        for model in [*m.models, *m.ensembles]:
            for protocol in m.protocols:
                for member in _members(m, model):
                    for repeat in m.repeats:
                        files = [
                            m.runs_dir(model, protocol) / split / member / "test.npz"
                            for split in m.split_names([repeat])
                        ]
                        target = root / "metrics" / model / protocol / f"r{repeat}_{member}.json"
                        tasks.append(
                            Task(
                                step,
                                f"{model}_{protocol}_r{repeat}_{member}",
                                _py("ethau.evaluate", "--predictions", *files, "--out", target),
                                (target,),
                            )
                        )
    elif step == "mc_ablation" and m.mc_ablation:
        cfg = m.mc_ablation
        protocol, repeat, seed = (
            cfg.get("protocol", m.protocols[0]),
            int(cfg.get("repeat", 0)),
            int(cfg.get("seed", 0)),
        )
        out = root / "runs" / "mc_ablation" / protocol
        from ethau.reinfer import ABLATION_SOURCE_SETS, source_tag

        tags = [source_tag(sources) for sources in ABLATION_SOURCE_SETS]
        tasks.append(
            Task(
                step,
                "reinfer",
                _py(
                    "ethau.reinfer",
                    "--runs",
                    m.runs_dir(cfg["model"], protocol),
                    "--dataset",
                    m.dataset,
                    "--splits",
                    m.splits_file(protocol),
                    "--ablation",
                    "--n-passes",
                    cfg.get("n_passes", 30),
                    "--member",
                    f"seed{seed}",
                    "--splits-glob",
                    f"kfold_r{repeat}_*",
                    "--out",
                    out,
                ),
                tuple(
                    out / tag / split / f"seed{seed}" / "test.npz"
                    for tag in tags
                    for split in m.split_names([repeat])
                ),
            )
        )
    elif step == "calibration" and m.calibration:
        cfg = m.calibration
        protocol, repeat = cfg.get("protocol", m.protocols[0]), int(cfg.get("repeat", 0))
        for model in cfg["models"]:
            member = _members(m, model)[0]
            target = root / "calibration" / f"{model}_{protocol}.json"
            tasks.append(
                Task(
                    step,
                    model,
                    _py(
                        "ethau.calibration.study",
                        "--runs",
                        m.runs_dir(model, protocol),
                        "--member",
                        member,
                        "--methods",
                        "all",
                        "--fractions",
                        *cfg.get("fractions", [1.0]),
                        "--splits-glob",
                        f"kfold_r{repeat}_*",
                        "--out",
                        target,
                    ),
                    (target,),
                )
            )
    elif step == "risk" and m.risk:
        cfg = m.risk
        protocol, repeat = cfg.get("protocol", m.protocols[0]), int(cfg.get("repeat", 0))
        for model in cfg["models"]:
            member = _members(m, model)[0]
            score = "epistemic" if m.is_stochastic(model) else "max_prob"
            for calibration in cfg.get("calibration", ["temperature"]):
                for cost in cfg.get("costs", ["symmetric"]):
                    for alpha in cfg.get("alphas", [0.1]):
                        target = (
                            root / "risk" / model / protocol / f"{calibration}_{cost}_{alpha}.json"
                        )
                        tasks.append(
                            Task(
                                step,
                                f"{model}_{calibration}_{cost}_{alpha}",
                                _py(
                                    "ethau.selective.control",
                                    "--runs",
                                    m.runs_dir(model, protocol),
                                    "--member",
                                    member,
                                    "--calibration",
                                    calibration,
                                    "--score",
                                    score,
                                    "--cost",
                                    cost,
                                    "--review-cost",
                                    cfg.get("review_cost", 0.2),
                                    "--alpha",
                                    alpha,
                                    "--delta",
                                    cfg.get("delta", 0.1),
                                    "--budget",
                                    cfg.get("budget", 1.0),
                                    "--splits-glob",
                                    f"kfold_r{repeat}_*",
                                    "--out",
                                    target,
                                ),
                                (target,),
                            )
                        )
    elif step == "interventions" and m.interventions:
        cfg = m.interventions
        model, protocol = cfg["model"], cfg.get("protocol", m.protocols[0])
        repeat, seed = int(cfg.get("repeat", 0)), int(cfg.get("seed", 0))
        out = root / "interventions" / "runs"
        splits = m.split_names([repeat])
        for kind in _TRAINING_INTERVENTIONS:
            levels = cfg.get(kind)
            if not levels:
                continue
            for split in splits:
                outputs = tuple(
                    out / kind / str(_tag(level)) / split / f"seed{seed}" / "test.npz"
                    for level in levels
                )
                tasks.append(
                    Task(
                        step,
                        f"{kind}_{split}",
                        _py(
                            "ethau.interventions",
                            "train",
                            "--kind",
                            kind,
                            "--levels",
                            *levels,
                            "--dataset",
                            m.dataset,
                            "--splits",
                            m.splits_file(protocol),
                            "--split",
                            split,
                            "--config",
                            m.config_path(model),
                            "--seed",
                            seed,
                            "--out",
                            out,
                        ),
                        outputs,
                    )
                )
        for kind in _PERTURBATIONS:
            levels = cfg.get(kind)
            if not levels:
                continue
            outputs = tuple(
                out / kind / _tag(level) / split / f"seed{seed}" / "test.npz"
                for level in levels
                for split in splits
            )
            tasks.append(
                Task(
                    step,
                    kind,
                    _py(
                        "ethau.interventions",
                        "perturb",
                        "--kind",
                        kind,
                        "--levels",
                        *levels,
                        "--runs",
                        m.runs_dir(model, protocol),
                        "--member",
                        f"seed{seed}",
                        "--splits-glob",
                        f"kfold_r{repeat}_*",
                        "--dataset",
                        m.dataset,
                        "--splits",
                        m.splits_file(protocol),
                        "--out",
                        out,
                    ),
                    outputs,
                )
            )
    elif step == "latency" and m.latency:
        cfg = m.latency
        protocol = cfg.get("protocol", m.protocols[0])
        split = m.split_names([m.repeats[0]])[0]
        for model in cfg["models"]:
            target = root / "latency" / f"{model}.json"
            tasks.append(
                Task(
                    step,
                    model,
                    _py(
                        "ethau.efficiency",
                        "--run-dir",
                        m.runs_dir(model, protocol) / split / "seed0",
                        "--dataset",
                        m.dataset,
                        "--splits",
                        m.splits_file(protocol),
                        "--passes",
                        *cfg.get("passes", [1, 5, 10, 30]),
                        "--n-accounts",
                        cfg.get("n_accounts", 200),
                        "--out",
                        target,
                    ),
                    (target,),
                )
            )
    elif step == "report":
        tasks.append(
            Task(
                step,
                "report",
                _py("ethau.report", "--manifest-root", root, "--reference", m.reference),
                (root / "report" / "summary.md",),
            )
        )
    elif step not in STEPS:
        raise ValueError(f"unknown step '{step}'")
    return tasks


def _tag(level: Any) -> str:
    if isinstance(level, str):
        return level
    return f"{float(level):g}"


def _summary_tasks(manifest: Manifest) -> list[Task]:
    """Summaries of the interventions, run after their training and perturbation tasks."""
    cfg = manifest.interventions or {}
    out = manifest.root / "interventions" / "runs"
    member = f"seed{int(cfg.get('seed', 0))}"
    tasks = []
    for kind in (*_TRAINING_INTERVENTIONS, *_PERTURBATIONS):
        if cfg.get(kind):
            target = manifest.root / "interventions" / f"{kind}.json"
            tasks.append(
                Task(
                    "interventions",
                    f"summarise_{kind}",
                    _py(
                        "ethau.interventions",
                        "summarise",
                        "--root",
                        out,
                        "--kind",
                        kind,
                        "--member",
                        member,
                        "--out",
                        target,
                    ),
                    (target,),
                )
            )
    return tasks


def _ablation_metric_tasks(manifest: Manifest) -> list[Task]:
    cfg = manifest.mc_ablation or {}
    protocol, repeat, seed = (
        cfg.get("protocol", manifest.protocols[0]),
        int(cfg.get("repeat", 0)),
        int(cfg.get("seed", 0)),
    )
    from ethau.reinfer import ABLATION_SOURCE_SETS, source_tag

    tasks = []
    for sources in ABLATION_SOURCE_SETS:
        tag = source_tag(sources)
        files = [
            manifest.root
            / "runs"
            / "mc_ablation"
            / protocol
            / tag
            / split
            / f"seed{seed}"
            / "test.npz"
            for split in manifest.split_names([repeat])
        ]
        target = manifest.root / "metrics" / "mc_ablation" / protocol / f"{tag}.json"
        tasks.append(
            Task(
                "mc_ablation",
                f"evaluate_{tag}",
                _py("ethau.evaluate", "--predictions", *files, "--out", target),
                (target,),
            )
        )
    return tasks


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #


def _execute(task: Task, root: Path, env: dict[str, str]) -> tuple[Task, int]:
    if task.action is not None:
        task.action()
        return task, 0
    assert task.argv is not None
    log = root / "logs" / task.step / f"{task.name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join([sys.executable, *task.argv]) + "\n")
        handle.flush()
        completed = subprocess.run(
            [sys.executable, *task.argv], stdout=handle, stderr=subprocess.STDOUT, env=env
        )
    return task, completed.returncode


def _run_step(
    tasks: Sequence[Task], root: Path, jobs: int, force: bool, dry_run: bool, env: dict[str, str]
) -> list[Task]:
    pending = [task for task in tasks if force or not task.done()]
    for task in pending:
        if dry_run:
            print(
                f"[{task.step}] {task.name}: "
                + ("<in-process>" if task.argv is None else " ".join(task.argv))
            )
    if dry_run or not pending:
        return []
    failed = []
    workers = 1 if pending[0].step in _EXCLUSIVE_STEPS else max(1, jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for task, code in pool.map(lambda t: _execute(t, root, env), pending):
            status = (
                "ok"
                if code == 0 and (task.action is not None or task.done())
                else f"FAILED (exit {code})"
            )
            print(f"[{task.step}] {task.name}: {status}", flush=True)
            if status != "ok":
                failed.append(task)
    return failed


def run_pipeline(
    manifest: Manifest,
    steps: Sequence[str] = STEPS,
    *,
    jobs: int = 1,
    force: bool = False,
    dry_run: bool = False,
) -> bool:
    """Run the given steps in order; stop at the first step with a failed task.

    Returns:
        True if every task succeeded (or was already done).
    """
    unknown = [step for step in steps if step not in STEPS]
    if unknown:
        raise ValueError(f"unknown steps {unknown}")
    env = dict(os.environ)
    source_dir = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [source_dir, env.get("PYTHONPATH")]))
    for step in STEPS:
        if step not in steps:
            continue
        batches = [build_tasks(manifest, step)]
        if step == "interventions" and manifest.interventions:
            batches.append(_summary_tasks(manifest))
        if step == "mc_ablation" and manifest.mc_ablation:
            batches.append(_ablation_metric_tasks(manifest))
        for tasks in batches:
            failed = _run_step(tasks, manifest.root, jobs, force, dry_run, env)
            if failed:
                print(
                    f"step '{step}' failed: {[task.name for task in failed]}; "
                    f"see {manifest.root / 'logs' / step}"
                )
                return False
    return True


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Run the experiments listed in a manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, default=None, help="override the manifest's output root"
    )
    parser.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest, root=args.root)
    ok = run_pipeline(manifest, args.steps, jobs=args.jobs, force=args.force, dry_run=args.dry_run)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

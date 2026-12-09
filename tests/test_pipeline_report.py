"""Tests for ethau.tuning, ethau.pipeline and ethau.report."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml

from conftest import MINI_COUNTS, build_mini_repo, toy_dataset

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from ethau.config import load_config  # noqa: E402
from ethau.data.public_benchmark import build_public_benchmark  # noqa: E402
from ethau.data.splits import make_kfold_splits  # noqa: E402
from ethau.pipeline import STEPS, build_tasks, load_manifest, run_pipeline  # noqa: E402
from ethau.report import build_report  # noqa: E402
from ethau.tuning import (  # noqa: E402
    SearchSpace,
    _apply,
    load_base,
    load_space,
    sample_trials,
    tune,
)

ROOT = Path(__file__).resolve().parents[1]
PARTS = {"train": 2, "val": 1, "calib": 1, "thresh": 1}


# --------------------------------------------------------------------------- #
# Tuning
# --------------------------------------------------------------------------- #


def test_sample_trials_full_grid_random_subset_and_determinism() -> None:
    small = SearchSpace("graph", 10, 0, {"a": [1, 2], "b": [3, 4]})
    trials = sample_trials(small)
    assert trials[0] == {} and len(trials) == 5  # base + the full 2x2 grid
    large = SearchSpace("graph", 4, 7, {"a": list(range(5)), "b": list(range(5))})
    first, second = sample_trials(large), sample_trials(large)
    assert first == second and len(first) == 4 and first[0] == {}
    assert len({tuple(sorted(t.items())) for t in first[1:]}) == 3
    assert sample_trials(SearchSpace("graph", 4, 8, large.space)) != first


def test_shipped_search_spaces_have_equal_budgets() -> None:
    graph = load_space(ROOT / "configs" / "tuning" / "graph.yaml")
    tabular = load_space(ROOT / "configs" / "tuning" / "tabular.yaml")
    assert graph.kind == "graph" and tabular.kind == "tabular"
    assert graph.n_trials == tabular.n_trials


def test_search_space_rejects_bad_definitions(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        SearchSpace("other", 3, 0, {"a": [1]})
    with pytest.raises(ValueError):
        SearchSpace("graph", 0, 0, {"a": [1]})
    with pytest.raises(ValueError):
        SearchSpace("graph", 3, 0, {"a": []})
    path = tmp_path / "space.yaml"
    path.write_text("kind: graph\nn_trials: 2\nspace: {a: [1]}\nextra: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_space(path)


def test_base_and_overrides_are_validated(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_base(path)
    assert _apply({"train": {"lr": 1}}, {"train.lr": 2, "mc.n_passes": 3}) == {
        "train": {"lr": 2},
        "mc": {"n_passes": 3},
    }
    with pytest.raises(ValueError, match="does not address"):
        _apply({"experiment": "x"}, {"experiment.name": "y"})


def _quick_graph_config(path: Path) -> Path:
    config = {
        "experiment": "toy",
        "model": {"conv": "gatv2", "hidden_dim": 16, "heads": 2},
        "train": {"max_epochs": 2, "patience": 2, "batch_size": 16},
        "mc": {"n_passes": 2},
    }
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_tune_graph_selects_by_validation_and_skips_invalid_trials(tmp_path: Path) -> None:
    dataset = toy_dataset(n_per_class=12)
    splits = make_kfold_splits(dataset.ids, dataset.labels, n_folds=3, inner_parts=PARTS)[:2]
    base = _quick_graph_config(tmp_path / "base.yaml")
    space = SearchSpace("graph", 5, 0, {"model.hidden_dim": [8], "model.conv": ["gat", "nope"]})
    selected = tmp_path / "selected" / "toy.yaml"
    report = tune(base, space, dataset, splits, tmp_path / "out", select_to=selected)

    assert [t["trial"] for t in report["trials"]] == [0, 1, 2]
    skipped = [t for t in report["trials"] if "skipped" in t]
    assert len(skipped) == 1 and skipped[0]["overrides"]["model.conv"] == "nope"
    scored = [t for t in report["trials"] if "mean_val_macro_f1" in t]
    assert all(len(t["val_macro_f1"]) == 2 for t in scored)
    best = max(scored, key=lambda t: (t["mean_val_macro_f1"], -t["trial"]))
    assert report["selected_trial"] == best["trial"]
    assert report["splits"] == [split.name for split in splits]
    on_disk = json.loads((tmp_path / "out" / "tuning.json").read_text(encoding="utf-8"))
    assert on_disk["selected_trial"] == report["selected_trial"]
    config = load_config(selected)
    assert config.experiment == "toy"  # the base name is kept
    if best["overrides"]:
        assert config.model.conv == "gat" and config.model.hidden_dim == 8
    assert selected.read_text(encoding="utf-8").startswith("# Selected by ethau.tuning")


def test_tune_tabular(tmp_path: Path) -> None:
    dataset = toy_dataset(n_per_class=12)
    splits = make_kfold_splits(dataset.ids, dataset.labels, n_folds=3, inner_parts=PARTS)[:1]
    base = tmp_path / "gbdt.yaml"
    base.write_text("experiment: gbdt\nmax_iter: 10\nmin_samples_leaf: 2\n", encoding="utf-8")
    space = SearchSpace("tabular", 3, 0, {"learning_rate": [0.1, 0.3]})
    report = tune(base, space, dataset, splits, tmp_path / "out")
    assert len(report["trials"]) == 3
    assert report["selected_config"]["experiment"] == "gbdt"
    assert report["selected_config"]["max_iter"] == 10


def test_tune_fails_without_any_valid_trial(tmp_path: Path) -> None:
    dataset = toy_dataset(n_per_class=12)
    splits = make_kfold_splits(dataset.ids, dataset.labels, n_folds=3, inner_parts=PARTS)[:1]
    base = tmp_path / "bad.yaml"
    base.write_text("experiment: gbdt\nfeatures: unknown\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no valid trial"):
        tune(base, SearchSpace("tabular", 2, 0, {"max_iter": [5]}), dataset, splits, tmp_path)


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #


def _write_manifest(path: Path, content: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return path


def test_shipped_manifests_load_and_plan_every_step() -> None:
    for name in ("experiments.yaml", "experiments_smoke.yaml", "experiments_integration.yaml"):
        manifest = load_manifest(ROOT / "configs" / name)
        assert manifest.reference in manifest.models
        assert all(path.exists() for path in manifest.models.values())
        for step in STEPS:
            names = [task.name for task in build_tasks(manifest, step)]
            assert len(names) == len(set(names)), (name, step)
    full = load_manifest(ROOT / "configs" / "experiments.yaml")
    train = build_tasks(full, "train")
    # Per protocol: 10 graph models x 3 seeds, the ensemble member with its 5 seeds,
    # and 2 deterministic GBDT models (one seed each); two protocols.
    expected = 2 * (10 * 3 + 5 + 2 * 1)
    assert len(train) == expected
    assert all(len(task.outputs) == 25 for task in train)  # 5 repetitions x 5 folds
    assert full.seeds_of("ensemble_member") == [0, 1, 2, 3, 4]
    assert full.is_stochastic("ethau_static") and not full.is_stochastic("gbdt_target")


def test_manifest_validation(tmp_path: Path) -> None:
    config = str(ROOT / "configs" / "ethau_static.yaml")
    good = {"root": str(tmp_path / "out"), "models": {"m": config}, "reference": "m"}
    assert load_manifest(_write_manifest(tmp_path / "c" / "ok.yaml", good)).reference == "m"
    bad_cases = [
        {**good, "unexpected": 1},
        {**good, "models": {}},
        {**good, "protocols": ["temporal"]},
        {**good, "reference": "other"},
        {**good, "ensembles": {"e": {"member": "m", "seeds": [0]}}},
        {**good, "risk": {"models": ["missing"]}},
        {**good, "overrides": {"train.max_epochs": 1}},
    ]
    for index, case in enumerate(bad_cases):
        with pytest.raises(ValueError):
            load_manifest(_write_manifest(tmp_path / "c" / f"bad{index}.yaml", case))
    root = load_manifest(_write_manifest(tmp_path / "c" / "ok.yaml", good), root=tmp_path / "x")
    assert root.root == tmp_path / "x"
    with pytest.raises(ValueError):
        run_pipeline(root, ["nonexistent"])
    with pytest.raises(ValueError):
        build_tasks(root, "nonexistent")


# --------------------------------------------------------------------------- #
# Whole pipeline on the miniature repository
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def pipeline_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("pipeline")
    repo = base / "repo"
    build_mini_repo(repo)
    root = base / "results"
    # The miniature repository has other class counts than the real data, so the data
    # step is done here with those counts; the pipeline then finds its outputs and skips it.
    build_public_benchmark(
        repo, root / "data", n_folds=3, n_repeats=2, inner_parts=PARTS, expected_counts=MINI_COUNTS
    )
    configs = ROOT / "configs"
    manifest = {
        "root": str(root),
        "data": {"dbg4eth_root": str(repo), "n_folds": 3},
        "protocols": ["grouped"],
        "repeats": [0, 1],
        "seeds": [0],
        "tuning": {"enabled": False},
        "models": {
            "ethau_static": str(configs / "ethau_static.yaml"),
            "ensemble_member": str(configs / "baselines" / "ensemble_member.yaml"),
            "gbdt_neighbours": str(configs / "baselines" / "gbdt_neighbours.yaml"),
        },
        "reference": "ethau_static",
        "ensembles": {"deep_ensemble": {"member": "ensemble_member", "seeds": [0, 1]}},
        "mc_ablation": {"model": "ethau_static", "n_passes": 3},
        "calibration": {"models": ["ethau_static", "gbdt_neighbours"], "fractions": [0.5, 1.0]},
        "risk": {
            "models": ["ethau_static", "deep_ensemble"],
            "calibration": ["temperature"],
            "costs": ["symmetric"],
            "alphas": [0.3],
        },
        "interventions": {
            "model": "ethau_static",
            "label_noise": [0.0, 0.3],
            "loco": ["exchange", "mining"],
            "edge_drop": [0.0, 0.5],
        },
        "latency": {"models": ["ethau_static"], "passes": [1, 2], "n_accounts": 4},
        "overrides": {
            "graph": {
                "model.hidden_dim": 16,
                "model.heads": 2,
                "train.max_epochs": 3,
                "train.patience": 3,
                "train.batch_size": 16,
                "mc.n_passes": 3,
            },
            "tabular": {"max_iter": 10, "min_samples_leaf": 2},
        },
    }
    path = _write_manifest(base / "configs" / "experiments.yaml", manifest)
    assert run_pipeline(load_manifest(path), jobs=2)
    return root


def test_pipeline_produces_every_output(pipeline_root: Path) -> None:
    root = pipeline_root
    manifest = load_manifest(next(root.parent.glob("configs/experiments.yaml")))
    for step in STEPS:
        for task in build_tasks(manifest, step):
            assert task.done(), (step, task.name)
    effective = load_config(root / "configs" / "ethau_static.yaml")
    assert effective.train.max_epochs == 3 and effective.mc.n_passes == 3
    assert effective.experiment == "ethau_static"
    gbdt = yaml.safe_load((root / "configs" / "gbdt_neighbours.yaml").read_text(encoding="utf-8"))
    assert gbdt["max_iter"] == 10
    metrics = json.loads(
        (root / "metrics" / "ethau_static" / "grouped" / "r1_seed0.json").read_text()
    )
    # the three test folds of repetition 1 cover every account exactly once
    assert metrics["provenance"]["n_accounts"] == sum(MINI_COUNTS.values())
    assert (root / "logs" / "train" / "ethau_static_grouped_seed0.log").exists()


def test_pipeline_resumes_without_rerunning(
    pipeline_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = load_manifest(next(pipeline_root.parent.glob("configs/experiments.yaml")))
    marker = pipeline_root / "metrics" / "ethau_static" / "grouped" / "r0_seed0.json"
    before = marker.stat().st_mtime_ns
    assert run_pipeline(manifest, ["train", "evaluate"], jobs=2)
    assert marker.stat().st_mtime_ns == before
    assert capsys.readouterr().out == ""
    assert run_pipeline(manifest, ["evaluate"], dry_run=True, force=True)
    planned = capsys.readouterr().out
    assert "[evaluate] ethau_static_grouped_r0_seed0" in planned
    assert marker.stat().st_mtime_ns == before


def test_pipeline_reports_a_failed_task(pipeline_root: Path, tmp_path: Path) -> None:
    content = yaml.safe_load(
        next(pipeline_root.parent.glob("configs/experiments.yaml")).read_text(encoding="utf-8")
    )
    content["root"] = str(tmp_path / "empty")  # no data: evaluation cannot find predictions
    manifest = load_manifest(_write_manifest(tmp_path / "c" / "m.yaml", content))
    assert not run_pipeline(manifest, ["evaluate"])
    assert any((tmp_path / "empty" / "logs" / "evaluate").glob("*.log"))


def test_report_tables_and_figures(pipeline_root: Path) -> None:
    summary = build_report(pipeline_root, "ethau_static")
    text = summary.read_text(encoding="utf-8")
    for heading in (
        "## Dataset",
        "## Main results",
        "## Sources of randomness",
        "## Reliability and selective prediction",
        "## Calibration",
        "## Risk control",
        "## Interventions",
        "## Latency",
    ):
        assert heading in text, heading
    tables = pipeline_root / "report" / "tables"
    for name in (
        "dataset",
        "main_grouped",
        "mc_ablation",
        "calibration",
        "risk",
        "interventions",
        "loco",
        "latency",
    ):
        assert (tables / f"{name}.md").exists() and (tables / f"{name}.tex").exists(), name
    main = (tables / "main_grouped.md").read_text(encoding="utf-8")
    assert (
        "ethau_static (reference)" in main and "deep_ensemble" in main and "gbdt_neighbours" in main
    )
    latex = (tables / "main_grouped.tex").read_text(encoding="utf-8")
    assert r"\begin{tabular}" in latex and "ETHAU (reference)" in latex and "±" not in latex
    figures = pipeline_root / "report" / "figures"
    for name in ("reliability_risk_coverage", "calibration_fraction", "interventions", "latency"):
        assert (figures / f"{name}.pdf").exists() and (figures / f"{name}.png").exists(), name


def test_report_on_an_empty_root(tmp_path: Path) -> None:
    text = build_report(tmp_path).read_text(encoding="utf-8")
    assert text.startswith("# Results") and "##" not in text


def _fake_metrics(macro_f1: float) -> dict:
    scores = {"augrc": 0.02}
    return {
        "classification": {
            "macro_f1": macro_f1,
            "accuracy": 0.9,
            "balanced_accuracy": 0.8,
            "macro_auroc": 0.95,
        },
        "calibration": {"nll": 0.3, "ece": 0.05},
        "uncertainty": {"mean_epistemic": 0.01},
        "scores": {"max_prob": scores, "epistemic": scores},
    }


def test_main_table_pairs_runs_and_adjusts_p_values(tmp_path: Path) -> None:
    """Six paired runs give a Wilcoxon test per model, Holm-adjusted; one run gives no s.d."""
    base = tmp_path / "metrics"
    for repeat in range(3):
        for seed in range(2):
            stem = f"r{repeat}_seed{seed}.json"
            for model, shift in (("ref", 0.0), ("better", 0.05 + 0.01 * seed), ("same", 0.0)):
                path = base / model / "grouped" / stem
                path.parent.mkdir(parents=True, exist_ok=True)
                value = 0.7 + 0.01 * repeat + 0.003 * seed + shift
                path.write_text(json.dumps(_fake_metrics(value)), encoding="utf-8")
    single = base / "single" / "grouped" / "r0_ensemble.json"
    single.parent.mkdir(parents=True)
    single.write_text(json.dumps(_fake_metrics(0.5)), encoding="utf-8")
    build_report(tmp_path, "ref")
    table = (tmp_path / "report" / "tables" / "main_grouped.md").read_text(encoding="utf-8")
    rows = {
        line.split(" | ")[0].strip("| "): [cell.strip(" |") for cell in line.split(" | ")]
        for line in table.splitlines()[4:]
    }
    assert list(rows) == ["better", "ref (reference)", "same", "single"]  # by macro-F1
    assert rows["better"][1] == "6" and "±" in rows["better"][2]
    assert rows["better"][-2] == "+0.055" and rows["better"][-1].endswith("(n=6)")
    assert rows["same"][-2] == "+0.000"
    assert rows["single"][2] == "0.500"  # one run: no standard deviation
    assert rows["single"][-1] == "–"  # a single repetition cannot be tested
    assert rows["ref (reference)"][-2] == "–"


def test_git_commit_of_a_checkout(tmp_path: Path) -> None:
    import shutil
    import subprocess

    from ethau.data.public_benchmark import _git_commit

    assert _git_commit(tmp_path / "missing") is None
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
        "GIT_CEILING_DIRECTORIES": str(tmp_path.parent),
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
    }
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=env)
    (repo / "f").write_text("x", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "f"], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "m"], check=True, env=env)
    commit = _git_commit(repo)
    assert commit is not None and len(commit) == 40


def test_numbers_formatting_and_latex_export(tmp_path: Path) -> None:
    from ethau.report import Numbers, display

    numbers = Numbers()
    numbers.put("a.f1", 0.75649)
    numbers.put("a.delta", -0.0123, 3, signed=True)
    numbers.put("a.pct", 0.2086, 1, scale=100)
    numbers.put("a.missing", float("nan"))
    numbers.put("a.none", None)
    numbers.put("a.text", "x86_64")
    numbers.put_p("a.p", 0.0004)
    numbers.put_p("a.q", 0.0312)
    numbers.put("a.dash", "–")
    assert numbers == {
        "a.f1": "0.756",
        "a.delta": "-0.012",
        "a.pct": "20.9",
        "a.text": "x86_64",
        "a.p": "<0.001",
        "a.q": "0.031",
        "a.dash": "–",
    }
    latex = numbers.to_latex(tmp_path)
    assert r"\expandafter\def\csname ethau@res@a.f1\endcsname{0.756}" in latex
    assert r"{x86\_64}" in latex and r"{$<$0.001}" in latex
    numbers["bad key"] = "1"
    with pytest.raises(ValueError, match="invalid number key"):
        numbers.to_latex(tmp_path)
    assert display("ethau_static (reference)") == "ETHAU (reference)"
    assert display("missed_phish-hack_x10") == "missed phish-hack ×10"
    assert display("unknown_name") == "unknown_name"


def test_report_exports_numbers_and_bare_tabulars(pipeline_root: Path) -> None:
    build_report(pipeline_root, "ethau_static")
    numbers = (pipeline_root / "report" / "numbers.tex").read_text(encoding="utf-8")
    for key in (
        "data.n_accounts",
        "data.leak_share_random",
        "main.grouped.ethau_static.macro_f1",
        "main.grouped.ethau_static.macro_f1_sd",
        "main.grouped.deep_ensemble.delta",
        "main.grouped.deep_ensemble.p",
        "mcab.weights.mean_epistemic",
        "cal.ethau_static.grouped.temperature.nll",
        "cal.ethau_static.grouped.temperature.f0.5.nll",
        "risk.ethau_static.temperature.symmetric.0.3.coverage",
        "risk.all.exceed",
        "iv.label_noise.0.3.dau",
        "iv.edge_drop.agree.epistemic.observed",
        "loco.mining.auroc.epistemic",
        "lat.ethau_static.2.total",
        "lat.env.threads",
    ):
        assert rf"ethau@res@{key}\endcsname" in numbers, key
    tabular = (pipeline_root / "report" / "tables" / "main_grouped_tabular.tex").read_text()
    assert tabular.splitlines()[1].startswith(r"\begin{tabular}")
    assert "ETHAU (reference)" in tabular and "Deep ensemble" in tabular
    assert r"\begin{table}" not in tabular

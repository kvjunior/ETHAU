"""Tests for batch 7: intervention experiments and the latency benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import TOY_CLASSES, toy_dataset

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from ethau.config import MCConfig, ModelConfig, RunConfig, TrainConfig  # noqa: E402
from ethau.data.graphs import AccountGraph, save_dataset  # noqa: E402
from ethau.data.splits import make_kfold_splits, save_splits  # noqa: E402
from ethau.efficiency import benchmark, environment  # noqa: E402
from ethau.interventions import (  # noqa: E402
    EXPECTED,
    PERTURBATIONS,
    level_tag,
    noisy_labels,
    perturb_graphs,
    run_perturbation,
    run_training_intervention,
    summarise,
)
from ethau.predictions import load_predictions  # noqa: E402
from ethau.reinfer import load_run  # noqa: E402
from ethau.train import train_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ENV = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
DATASET = toy_dataset(n_per_class=40, seed=5)
SPLITS = make_kfold_splits(
    DATASET.ids,
    DATASET.labels,
    n_folds=2,
    inner_parts={"train": 2, "val": 1, "calib": 1, "thresh": 1},
    seed=0,
)
CONFIG = RunConfig(
    experiment="toy",
    model=ModelConfig(hidden_dim=16, heads=2),
    train=TrainConfig(max_epochs=6, patience=6, batch_size=16, learning_rate=5e-3),
    mc=MCConfig(n_passes=4),
)


@pytest.fixture(scope="module")
def config_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("config") / "toy.yaml"
    import yaml

    path.write_text(yaml.safe_dump(CONFIG.to_dict()))
    return path


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("runs")
    for split in SPLITS:
        train_split(DATASET, split, CONFIG, model_seed=0, out_dir=out)
    return out


# ------------------------------------------------------------- label noise --


def test_noisy_labels_touch_only_training_accounts() -> None:
    split = SPLITS[0]
    noisy = noisy_labels(DATASET, split, 0.4, seed=1)
    training = set(split.ids("train"))
    changed = [g.account_id for g, h in zip(DATASET, noisy, strict=True) if g.label != h.label]
    assert changed and set(changed) <= training
    assert abs(len(changed) / len(training) - 0.4) < 0.15
    assert noisy.meta["label_noise"] == {"rate": 0.4, "seed": 1, "flipped": len(changed)}
    for g, h in zip(DATASET, noisy, strict=True):
        assert np.array_equal(g.x, h.x) and h.label in TOY_CLASSES
    smaller = noisy_labels(DATASET, split, 0.2, seed=1)
    flipped_small = {
        g.account_id for g, h in zip(DATASET, smaller, strict=True) if g.label != h.label
    }
    assert flipped_small <= set(changed)  # nested across rates
    assert noisy_labels(DATASET, split, 0.0).content_hash() == DATASET.content_hash()
    with pytest.raises(ValueError, match="rate"):
        noisy_labels(DATASET, split, 1.0)


# ----------------------------------------------------------- perturbations --


def test_perturbations() -> None:
    graphs = list(DATASET)[:20]
    assert perturb_graphs(graphs, "feature_noise", 0.0) == graphs
    noisy = perturb_graphs(graphs, "feature_noise", 1.0, seed=3)
    for g, h in zip(graphs, noisy, strict=True):
        assert np.array_equal(g.x == 0, h.x == 0) and not np.allclose(g.x, h.x)
        assert np.array_equal(g.edge_index, h.edge_index) and g.label == h.label
    assert np.array_equal(noisy[0].x, perturb_graphs(graphs, "feature_noise", 1.0, seed=3)[0].x)
    dropped = perturb_graphs(graphs, "edge_drop", 0.5, seed=0)
    kept = sum(h.n_edges for h in dropped) / sum(g.n_edges for g in graphs)
    assert 0.3 < kept < 0.7 and all(
        h.n_nodes == g.n_nodes for g, h in zip(graphs, dropped, strict=True)
    )
    assert sum(h.n_edges for h in perturb_graphs(graphs, "edge_drop", 1.0)) == 0
    shuffled = perturb_graphs(graphs, "neighbour_shuffle", 1.0, seed=0)
    for g, h in zip(graphs, shuffled, strict=True):
        assert np.array_equal(g.x[0], h.x[0])  # the target keeps its own features
        assert np.array_equal(g.x[g.hop == 2], h.x[h.hop == 2])
        own = {row.tobytes() for row in g.x[g.hop == 1]}
        assert not any(row.tobytes() in own for row in h.x[h.hop == 1])
    with pytest.raises(ValueError, match="unknown perturbation"):
        perturb_graphs(graphs, "rewire", 0.5)
    with pytest.raises(ValueError, match="level"):
        perturb_graphs(graphs, "edge_drop", 1.5)


def test_run_perturbation_and_summary(trained: Path, tmp_path: Path) -> None:
    for split in SPLITS:
        files = run_perturbation(
            "feature_noise", [0, 1.0, 3.0], trained / split.name / "seed0", DATASET, split, tmp_path
        )
        assert len(files) == 3
        zero = load_predictions(files[0])
        stored = load_predictions(trained / split.name / "seed0" / "test.npz")
        assert np.array_equal(
            zero.logits, stored.logits
        )  # level 0 reproduces the stored predictions
        assert load_predictions(files[2]).meta["perturbation"] == {
            "kind": "feature_noise",
            "level": 3.0,
            "seed": 0,
        }
    report = summarise(tmp_path, "feature_noise", n_boot=100)
    assert report["reference"] == "0" and set(report["levels"]) == {"0", "1", "3"}
    assert report["n_test"] == len(DATASET)
    heavy = report["levels"]["3"]
    for component in ("aleatoric", "epistemic", "total"):
        change = heavy[f"change_{component}"]
        assert change["lower"] <= change["difference"] <= change["upper"]
        assert change["sign"] in "+-0"
    assert heavy["accuracy"] < report["levels"]["0"]["accuracy"]
    assert set(report["agreement_at_largest_level"]) == set(EXPECTED["feature_noise"])
    assert report["spearman_level_vs_mean"]["aleatoric"] is not None
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("kind", PERTURBATIONS)
def test_every_perturbation_runs_on_a_trained_model(
    trained: Path, tmp_path: Path, kind: str
) -> None:
    files = run_perturbation(
        kind, [0.5], trained / SPLITS[0].name / "seed0", DATASET, SPLITS[0], tmp_path
    )
    assert load_predictions(files[0]).n_accounts == len(SPLITS[0].ids("test"))


# ------------------------------------------------------ training interventions --


def test_training_interventions_and_summaries(config_file: Path, tmp_path: Path) -> None:
    for split in SPLITS:
        run_training_intervention("label_noise", [0.0, 0.3], DATASET, split, config_file, tmp_path)
        run_training_intervention("train_size", [0.5, 1.0], DATASET, split, config_file, tmp_path)
        dirs = run_training_intervention("loco", ["mining"], DATASET, split, config_file, tmp_path)
        assert dirs == [tmp_path / "loco" / "mining" / split.name / "seed0"]
    assert sorted(p.name for p in (tmp_path / "train_size" / "0.5").iterdir()) == sorted(
        s.name for s in SPLITS
    )
    info = json.loads(
        (tmp_path / "train_size" / "0.5" / SPLITS[0].name / "seed0" / "run.json").read_text()
    )
    assert info["split"].endswith("_trainfrac0.5") and info["n_train"] < len(SPLITS[0].ids("train"))
    noisy_info = json.loads(
        (tmp_path / "label_noise" / "0.3" / SPLITS[0].name / "seed0" / "run.json").read_text()
    )
    clean_info = json.loads(
        (tmp_path / "label_noise" / "0" / SPLITS[0].name / "seed0" / "run.json").read_text()
    )
    assert noisy_info["dataset_hash"] != clean_info["dataset_hash"]

    noise = summarise(tmp_path, "label_noise", n_boot=50)
    assert (
        set(noise["levels"]) == {"0", "0.3"}
        and noise["spearman_level_vs_mean"]["aleatoric"] is None
    )
    size = summarise(tmp_path, "train_size", n_boot=50)
    assert size["reference"] == "0.5" and "change_epistemic" in size["levels"]["1"]
    loco = summarise(tmp_path, "loco")
    mining = loco["classes"]["mining"]
    assert mining["n_unknown"] == 40 and mining["n_splits"] == 2
    assert sum(row["n_known"] for row in mining["per_split"].values()) == len(DATASET) - 40
    with pytest.raises(FileNotFoundError, match="no runs"):
        summarise(tmp_path, "loco", member="seed9")
    assert set(mining["detection"]) == {"total", "aleatoric", "epistemic", "variance", "max_prob"}
    json.dumps(loco, allow_nan=False)
    # Rerunning a level replaces the earlier run instead of failing.
    run_training_intervention("train_size", [0.5], DATASET, SPLITS[0], config_file, tmp_path)
    with pytest.raises(ValueError, match="unknown training intervention"):
        run_training_intervention("dropout", [0.1], DATASET, SPLITS[0], config_file, tmp_path)


def test_summary_errors(tmp_path: Path, trained: Path) -> None:
    (tmp_path / "edge_drop").mkdir()
    with pytest.raises(FileNotFoundError, match="no levels"):
        summarise(tmp_path, "edge_drop")
    (tmp_path / "edge_drop" / "0").mkdir()
    with pytest.raises(FileNotFoundError, match="no 'test' predictions"):
        summarise(tmp_path, "edge_drop")
    run_perturbation(
        "edge_drop",
        [0, 0.5],
        trained / SPLITS[0].name / "seed0",
        DATASET,
        SPLITS[0],
        tmp_path / "x",
    )
    relabelled_dir = tmp_path / "x" / "edge_drop" / "0.5" / SPLITS[0].name / "seed0"
    original = load_predictions(relabelled_dir / "test.npz")
    from ethau.predictions import PredictionSet, save_predictions

    swapped = PredictionSet(
        original.ids,
        (original.labels + 1) % 3,
        original.logits,
        original.class_names,
        "test",
        original.meta,
    )
    save_predictions(swapped, relabelled_dir / "test.npz")
    with pytest.raises(ValueError, match="labels differ"):
        summarise(tmp_path / "x", "edge_drop", n_boot=10)
    assert level_tag(0.25) == "0.25" and level_tag(1.0) == "1" and level_tag("mining") == "mining"


# --------------------------------------------------------------- efficiency --


def test_latency_benchmark(trained: Path) -> None:
    run = load_run(trained / SPLITS[0].name / "seed0", DATASET, SPLITS[0])
    report = benchmark(
        run, DATASET, SPLITS[0], passes=(1, 8), n_accounts=15, n_warmup=2, batch_size=8
    )
    assert set(report["latency"]) == {"1", "8"} and set(report["throughput"]) == {"1", "8"}
    # Timings depend on machine load, so only their structure is tested here.
    for n_passes in ("1", "8"):
        row = report["latency"][n_passes]
        assert row["n_accounts"] == 15
        for part in ("preparation", "inference", "total"):
            assert 0 < row[part]["median_ms"] <= row[part]["p95_ms"]
        assert np.isclose(
            row["total"]["mean_ms"], row["preparation"]["mean_ms"] + row["inference"]["mean_ms"]
        )
        rate = report["throughput"][n_passes]
        assert rate["n_accounts"] == len(SPLITS[0].ids("test")) and rate["accounts_per_second"] > 0
    assert (
        report["n_parameters"] == run.model.n_parameters() and run.model.mc_sources == frozenset()
    )
    assert report["environment"]["device"] == "cpu" and "torch" in report["environment"]
    with pytest.raises(ValueError, match="positive"):
        benchmark(run, DATASET, SPLITS[0], passes=())


def test_environment_reports_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "Test GPU")
    assert environment(torch.device("cuda"))["gpu"] == "Test GPU"


def test_load_run_checks(trained: Path) -> None:
    run_dir = trained / SPLITS[0].name / "seed0"
    other = AccountGraph(
        "0xabc",
        "exchange",
        np.ones((1, 4)),
        np.zeros((2, 0), dtype=int),
        np.zeros((0, 2)),
        np.array([0]),
    )
    from ethau.data.graphs import GraphDataset

    foreign = GraphDataset(
        (other,), DATASET.class_names, DATASET.node_feature_names, DATASET.edge_feature_names, {}
    )
    with pytest.raises(ValueError, match="different dataset"):
        load_run(run_dir, foreign, SPLITS[0])
    assert load_run(run_dir, foreign, SPLITS[0], check_dataset=False).class_names == TOY_CLASSES


# ------------------------------------------------------------ command lines --


def test_command_lines(trained: Path, config_file: Path, tmp_path: Path) -> None:
    save_dataset(DATASET, tmp_path / "dataset.npz")
    save_splits(SPLITS, tmp_path / "splits.json")
    data = ("--dataset", tmp_path / "dataset.npz", "--splits", tmp_path / "splits.json")

    def run(*arguments: object) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, "-W", "ignore", "-m", *map(str, arguments)]
        return subprocess.run(command, capture_output=True, text=True, env=ENV)

    perturbed = run(
        "ethau.interventions",
        "perturb",
        "--kind",
        "edge_drop",
        "--levels",
        0,
        0.5,
        "--runs",
        trained,
        *data,
        "--out",
        tmp_path / "iv",
        "--device",
        "cpu",
    )
    assert perturbed.returncode == 0, perturbed.stderr
    assert perturbed.stdout.count("edge_drop at 2 levels") == 2
    summary = run(
        "ethau.interventions",
        "summarise",
        "--root",
        tmp_path / "iv",
        "--kind",
        "edge_drop",
        "--n-boot",
        20,
        "--out",
        tmp_path / "s.json",
    )
    assert summary.returncode == 0, summary.stderr
    assert (
        "epistemic" in json.loads((tmp_path / "s.json").read_text())["agreement_at_largest_level"]
    )
    trained_iv = run(
        "ethau.interventions",
        "train",
        "--kind",
        "loco",
        "--levels",
        "mining",
        *data,
        "--split",
        SPLITS[0].name,
        "--config",
        config_file,
        "--out",
        tmp_path / "iv",
        "--device",
        "cpu",
    )
    assert trained_iv.returncode == 0, trained_iv.stderr
    unknown = run(
        "ethau.interventions",
        "train",
        "--kind",
        "label_noise",
        "--levels",
        0.1,
        *data,
        "--split",
        "nope",
        "--config",
        config_file,
        "--out",
        tmp_path / "iv",
    )
    assert unknown.returncode != 0 and "unknown split" in unknown.stderr
    no_runs = run(
        "ethau.interventions",
        "perturb",
        "--kind",
        "edge_drop",
        "--levels",
        0.5,
        "--runs",
        tmp_path / "none",
        *data,
        "--out",
        tmp_path / "iv",
    )
    assert no_runs.returncode != 0 and "no runs" in no_runs.stderr
    latency = run(
        "ethau.efficiency",
        "--run-dir",
        trained / SPLITS[0].name / "seed0",
        *data,
        "--passes",
        1,
        3,
        "--n-accounts",
        5,
        "--out",
        tmp_path / "lat.json",
        "--device",
        "cpu",
    )
    assert latency.returncode == 0, latency.stderr
    assert latency.stdout.count("accounts/s") == 2

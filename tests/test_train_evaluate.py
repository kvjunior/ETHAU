"""Tests for ethau.train and ethau.evaluate."""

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
from ethau.data.graphs import AccountGraph, GraphDataset, save_dataset  # noqa: E402
from ethau.data.splits import (  # noqa: E402
    OOD_ROLE,
    leave_one_class_out,
    make_kfold_splits,
    save_splits,
)
from ethau.evaluate import evaluate_predictions  # noqa: E402
from ethau.predictions import load_predictions, pool_predictions  # noqa: E402
from ethau.train import train_split  # noqa: E402
from ethau.uncertainty.decomposition import SCORE_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLASSES = TOY_CLASSES
PARTS = {"train": 2, "val": 1, "calib": 1, "thresh": 1}


DATASET = toy_dataset()
SPLITS = make_kfold_splits(DATASET.ids, DATASET.labels, n_folds=3, inner_parts=PARTS, seed=0)
CONFIG = RunConfig(
    experiment="toy",
    model=ModelConfig(hidden_dim=16, heads=2),
    train=TrainConfig(max_epochs=25, patience=25, batch_size=16, learning_rate=5e-3),
    mc=MCConfig(n_passes=6),
)
QUICK = RunConfig(
    experiment="toy",
    model=ModelConfig(hidden_dim=16, heads=2),
    train=TrainConfig(max_epochs=2, patience=2, batch_size=16),
    mc=MCConfig(n_passes=3),
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list]:
    out = tmp_path_factory.mktemp("runs")
    return out, [train_split(DATASET, split, CONFIG, model_seed=0, out_dir=out) for split in SPLITS]


def test_training_learns_and_writes_all_outputs(trained: tuple[Path, list]) -> None:
    out, results = trained
    for split, result in zip(SPLITS, results, strict=True):
        run_dir = out / split.name / "seed0"
        assert sorted(p.name for p in run_dir.iterdir()) == [
            "calib.npz",
            "model.pt",
            "run.json",
            "test.npz",
            "thresh.npz",
            "val.npz",
        ]
        info = json.loads((run_dir / "run.json").read_text())
        assert info["split_fingerprint"] == split.fingerprint and info["model_seed"] == 0
        assert info["config"] == CONFIG.to_dict() and info["config_hash"] == CONFIG.config_hash()
        assert info["dataset_hash"] == DATASET.content_hash() and info["class_names"] == list(
            CLASSES
        )
        assert info["n_train"] == len(split.ids("train")) and info["epochs_run"] == len(
            info["history"]
        )
        assert info["history"][-1]["train_nll"] < info["history"][0]["train_nll"]
        assert info["best_val_macro_f1"] == max(row["val_macro_f1"] for row in info["history"])
        for role in ("val", "calib", "thresh", "test"):
            stored = load_predictions(run_dir / f"{role}.npz")
            stored.check_against_split(split)
            assert stored.n_passes == 6 and stored.class_names == CLASSES
            assert np.array_equal(stored.logits, result.predictions[role].logits)
            assert stored.ids.tolist() == list(split.ids(role))
            assert stored.meta["mc_sources"] == list(CONFIG.mc.sources)
        checkpoint = torch.load(run_dir / "model.pt", weights_only=True)
        assert set(checkpoint) == {"state_dict", "scaler", "class_names"}
    pooled = pool_predictions([result.predictions["test"] for result in results])
    assert pooled.n_accounts == len(DATASET)
    accuracy = (pooled.probs().mean(axis=0).argmax(axis=1) == pooled.labels).mean()
    assert accuracy > 0.9  # the toy classes are separable


def test_same_seed_reproduces_and_other_seed_differs() -> None:
    first = train_split(DATASET, SPLITS[0], QUICK, model_seed=3)
    again = train_split(DATASET, SPLITS[0], QUICK, model_seed=3)
    other = train_split(DATASET, SPLITS[0], QUICK, model_seed=4)
    for role in ("val", "test"):
        assert np.array_equal(first.predictions[role].logits, again.predictions[role].logits)
        assert not np.array_equal(first.predictions[role].logits, other.predictions[role].logits)
    assert first.info["history"] == again.info["history"]


def test_training_never_reads_calibration_threshold_or_test_accounts() -> None:
    """Changing every non-training, non-validation account must not change the fitted model."""
    split = SPLITS[0]
    protected = {account for role in ("calib", "thresh", "test") for account in split.ids(role)}
    altered = GraphDataset(
        tuple(
            AccountGraph(
                g.account_id, g.label, g.x * 7.0 + 1.0, g.edge_index, g.edge_attr * 3.0, g.hop
            )
            if g.account_id in protected
            else g
            for g in DATASET
        ),
        DATASET.class_names,
        DATASET.node_feature_names,
        DATASET.edge_feature_names,
        DATASET.meta,
    )
    original = train_split(DATASET, split, QUICK, model_seed=0)
    changed = train_split(altered, split, QUICK, model_seed=0)
    assert np.array_equal(original.predictions["val"].logits, changed.predictions["val"].logits)
    assert original.info["history"] == changed.info["history"]
    assert not np.array_equal(
        original.predictions["test"].logits, changed.predictions["test"].logits
    )


def test_deterministic_configuration_stores_one_pass() -> None:
    config = RunConfig(
        experiment="toy-det",
        model=ModelConfig(hidden_dim=16, heads=2, head="linear"),
        train=TrainConfig(max_epochs=2, patience=2, class_weighting="none", grad_clip=0.0),
        mc=MCConfig(n_passes=30, sources=()),
    )
    result = train_split(DATASET, SPLITS[0], config)
    assert result.predictions["test"].n_passes == 1
    assert all(row["train_kl"] == 0.0 for row in result.info["history"])


def test_early_stopping_keeps_the_best_epoch() -> None:
    config = RunConfig(
        experiment="toy-stop",
        model=ModelConfig(hidden_dim=16, heads=2),
        train=TrainConfig(max_epochs=60, patience=3, batch_size=16, learning_rate=5e-3),
        mc=MCConfig(n_passes=2),
    )
    info = train_split(DATASET, SPLITS[0], config).info
    assert info["epochs_run"] < 60 and info["epochs_run"] == info["best_epoch"] + 3 + 1
    best = max(info["history"], key=lambda row: row["val_macro_f1"])
    assert info["best_val_macro_f1"] == best["val_macro_f1"]


def test_withheld_class_is_predicted_as_out_of_distribution() -> None:
    split = leave_one_class_out(SPLITS[0], DATASET.ids, DATASET.labels, "mining")
    result = train_split(DATASET, split, QUICK)
    assert result.info["class_names"] == ["exchange", "phish"]
    ood = result.predictions[OOD_ROLE]
    assert ood.n_accounts == 30 and ood.n_classes == 2 and ood.is_ood.all()
    test = result.predictions["test"]
    assert not test.is_ood.any() and set(test.labels.tolist()) <= {0, 1}
    with pytest.raises(ValueError, match="in-distribution"):
        evaluate_predictions(ood, n_boot=10)


def test_training_input_validation() -> None:
    one_class = make_kfold_splits(
        DATASET.ids[::3], ["exchange"] * 30, n_folds=3, inner_parts=PARTS
    )[0]
    with pytest.raises(ValueError, match="at least two classes"):
        train_split(DATASET, one_class, QUICK)
    foreign = make_kfold_splits(
        [f"0xf{i:039x}" for i in range(30)], ["a"] * 15 + ["b"] * 15, n_folds=3, inner_parts=PARTS
    )[0]
    with pytest.raises(ValueError, match="not in the dataset"):
        train_split(DATASET, foreign, QUICK)


def test_evaluation_report(trained: tuple[Path, list]) -> None:
    _, results = trained
    pooled = pool_predictions([result.predictions["test"] for result in results])
    metrics = evaluate_predictions(pooled, n_boot=100, seed=1)
    json.dumps(metrics, allow_nan=False)
    assert set(metrics) == {
        "classification",
        "calibration",
        "uncertainty",
        "scores",
        "intervals",
        "provenance",
    }
    assert set(metrics["scores"]) == set(SCORE_NAMES)
    classification = metrics["classification"]
    assert classification["n"] == 90 and set(classification["per_class"]) == set(CLASSES)
    mean_probs = pooled.probs().mean(axis=0)
    assert np.isclose(
        classification["accuracy"], (mean_probs.argmax(axis=1) == pooled.labels).mean()
    )
    for name in ("accuracy", "macro_f1", "nll", "ece"):
        interval = metrics["intervals"][name]
        assert interval["lower"] <= interval["estimate"] <= interval["upper"]
    assert metrics["intervals"]["macro_f1"]["estimate"] == classification["macro_f1"]
    assert metrics["intervals"]["nll"]["estimate"] == metrics["calibration"]["nll"]
    uncertainty = metrics["uncertainty"]
    assert np.isclose(
        uncertainty["mean_total"], uncertainty["mean_aleatoric"] + uncertainty["mean_epistemic"]
    )
    assert uncertainty["mean_epistemic"] > 0
    for name in SCORE_NAMES:
        row = metrics["scores"][name]
        assert np.isclose(row["risk_full_coverage"], 1 - classification["accuracy"])
        assert 0 <= row["augrc"] <= row["risk_full_coverage"] + 1e-12
    assert (
        metrics["provenance"]["n_passes"] == 6
        and metrics["provenance"]["meta"]["split"] == "pooled"
    )
    assert evaluate_predictions(pooled, n_boot=100, seed=1) == metrics


def test_evaluation_of_a_deterministic_model_reports_undefined_values_as_none() -> None:
    config = RunConfig(
        experiment="toy-det",
        model=ModelConfig(hidden_dim=16, heads=2, head="linear"),
        train=TrainConfig(max_epochs=2, patience=2),
        mc=MCConfig(sources=()),
    )
    metrics = evaluate_predictions(
        train_split(DATASET, SPLITS[0], config).predictions["test"], n_boot=20
    )
    assert metrics["uncertainty"]["mean_epistemic"] == 0.0
    assert metrics["uncertainty"]["spearman_aleatoric_epistemic"] is None
    assert metrics["scores"]["epistemic"]["failure_detection"]["auroc"] in (0.5, None)


def test_command_line_train_and_evaluate(tmp_path: Path) -> None:
    save_dataset(DATASET, tmp_path / "dataset.npz")
    save_splits(SPLITS, tmp_path / "splits.json")
    config = tmp_path / "config.yaml"
    config.write_text(
        "experiment: cli\n"
        "model: {hidden_dim: 16, heads: 2}\n"
        "train: {max_epochs: 2, patience: 2}\n"
        "mc: {n_passes: 3}\n"
    )
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}

    def run(module: str, *arguments: object) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, "-W", "ignore", "-m", module, *map(str, arguments)]
        return subprocess.run(command, capture_output=True, text=True, env=env)

    def train(split: str) -> subprocess.CompletedProcess[str]:
        return run(
            "ethau.train",
            *("--dataset", tmp_path / "dataset.npz", "--splits", tmp_path / "splits.json"),
            *("--split", split, "--config", config, "--seed", 0),
            *("--out", tmp_path / "runs", "--device", "cpu"),
        )

    trained = train("all")
    assert trained.returncode == 0, trained.stderr
    assert trained.stdout.count("best epoch") == 3
    files = sorted((tmp_path / "runs").glob("*/seed0/test.npz"))
    assert len(files) == 3
    target = tmp_path / "metrics" / "m.json"
    evaluated = run("ethau.evaluate", "--predictions", *files, "--out", target, "--n-boot", 50)
    assert evaluated.returncode == 0, evaluated.stderr
    assert evaluated.stdout.startswith("90 accounts: macro-F1")
    metrics = json.loads(target.read_text())
    assert metrics["provenance"]["n_accounts"] == 90
    assert len(metrics["provenance"]["meta"]["pooled_from"]) == 3
    bad = train("nope")
    assert bad.returncode != 0 and "unknown splits" in bad.stderr


def test_validation_role_requirements() -> None:
    from ethau.data.splits import Split

    by_class = {name: [g.account_id for g in DATASET if g.label == name] for name in CLASSES}
    exchange, mining, phish = by_class["exchange"], by_class["mining"], by_class["phish"]
    roles = {
        "train": (*exchange[:10], *mining[:10]),
        "val": (),
        "calib": (exchange[10],),
        "thresh": (exchange[11],),
        "test": (exchange[12], mining[12]),
    }
    with pytest.raises(ValueError, match="validation role is empty"):
        train_split(DATASET, Split("manual", "manual", roles), QUICK)
    roles["val"] = (exchange[13], phish[0])  # phish is absent from training
    with pytest.raises(ValueError, match="absent from training"):
        train_split(DATASET, Split("manual", "manual", roles), QUICK)

"""Tests for batch 5: graph operators, deep ensembles, re-inference and the tabular baseline."""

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

from torch_geometric.data import Batch  # noqa: E402

from ethau.baselines.tabular import (  # noqa: E402
    TabularConfig,
    feature_names,
    load_tabular_config,
    tabular_features,
    train_tabular_split,
)
from ethau.config import (  # noqa: E402
    CONVS,
    MCConfig,
    ModelConfig,
    RunConfig,
    TrainConfig,
    load_config,
)
from ethau.data.graphs import AccountGraph, GraphDataset, save_dataset  # noqa: E402
from ethau.data.splits import (  # noqa: E402
    Split,
    leave_one_class_out,
    make_kfold_splits,
    save_splits,
)
from ethau.ensemble import build_ensembles  # noqa: E402
from ethau.models.data import FeatureScaler, to_data  # noqa: E402
from ethau.models.static import EthauStatic  # noqa: E402
from ethau.predictions import (  # noqa: E402
    PredictionSet,
    combine_members,
    load_predictions,
    pool_predictions,
)
from ethau.reinfer import ABLATION_SOURCE_SETS, reinfer_run, source_tag  # noqa: E402
from ethau.train import train_split  # noqa: E402
from ethau.uncertainty.decomposition import decompose  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = toy_dataset()
PARTS = {"train": 2, "val": 1, "calib": 1, "thresh": 1}
SPLITS = make_kfold_splits(DATASET.ids, DATASET.labels, n_folds=3, inner_parts=PARTS, seed=0)
QUICK_TRAIN = TrainConfig(max_epochs=3, patience=3, batch_size=16, learning_rate=5e-3)
ENV = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}


def _run(module: str, *arguments: object) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-W", "ignore", "-m", module, *map(str, arguments)]
    return subprocess.run(command, capture_output=True, text=True, env=ENV)


# ---------------------------------------------------------- graph operators --


def test_operator_configuration_rules() -> None:
    assert ModelConfig().conv == "gatv2" and set(CONVS) == {"gatv2", "gat", "gcn", "sage"}
    with pytest.raises(ValueError, match="unknown conv"):
        ModelConfig(conv="gin")
    for conv in ("gcn", "sage"):
        with pytest.raises(ValueError, match="cannot use edge features"):
            ModelConfig(conv=conv)
        model = ModelConfig(conv=conv, use_edge_features=False)
        with pytest.raises(ValueError, match="no attention to drop out"):
            RunConfig(model=model, mc=MCConfig(sources=("attention",)))
        RunConfig(model=model, mc=MCConfig(sources=("hidden", "edge", "weights")))


def _toy_batch(graphs: list[AccountGraph]) -> Batch:
    scaler = FeatureScaler.fit(list(DATASET))
    index = {name: i for i, name in enumerate(TOY_CLASSES)}
    return Batch.from_data_list([to_data(g, scaler, index) for g in graphs])


@pytest.mark.parametrize("conv", CONVS)
def test_every_operator_runs_uses_the_graph_and_is_batch_independent(conv: str) -> None:
    torch.manual_seed(0)
    config = ModelConfig(
        conv=conv, hidden_dim=16, heads=2, use_edge_features=conv in ("gatv2", "gat")
    )
    model = EthauStatic(4, 3, 3, config).eval()
    graphs = list(DATASET)[:8]
    together = model(_toy_batch(graphs))
    alone = torch.cat([model(_toy_batch([graph])) for graph in graphs])
    assert together.shape == (8, 3) and torch.allclose(together, alone, atol=1e-5)
    graph = graphs[0]
    moved = AccountGraph(
        graph.account_id,
        graph.label,
        graph.x * np.r_[1.0, [3.0] * (graph.n_nodes - 1)][:, None],
        graph.edge_index,
        graph.edge_attr,
        graph.hop,
    )
    assert not torch.allclose(model(_toy_batch([graph])), model(_toy_batch([moved])), atol=1e-5)


@pytest.mark.parametrize("conv", ["gcn", "sage"])
def test_operators_without_attention_reject_the_attention_source(conv: str) -> None:
    model = EthauStatic(4, 3, 3, ModelConfig(conv=conv, use_edge_features=False))
    with pytest.raises(ValueError, match=r"\['attention'\] are inactive"):
        model.set_mc_sources(["attention"])
    model.set_mc_sources(["hidden", "edge", "weights"])


def test_shipped_baseline_and_ablation_configs_load() -> None:
    # Model configurations only: search spaces (tuning/) and manifests (experiments*) differ.
    paths = sorted(
        path
        for path in (ROOT / "configs").rglob("*.yaml")
        if path.parent.name != "tuning" and not path.stem.startswith("experiments")
    )
    graph = {p.stem: load_config(p) for p in paths if not p.stem.startswith("gbdt")}
    tabular = {p.stem: load_tabular_config(p) for p in paths if p.stem.startswith("gbdt")}
    loaded: dict[str, RunConfig | TabularConfig] = {**graph, **tabular}
    assert {
        "mlp_mcdropout",
        "mlp_subgraph_mean",
        "gcn",
        "sage",
        "gat",
        "gat_mcdropout",
        "ensemble_member",
        "gbdt_target",
        "gbdt_neighbours",
        "ethau_no_bayes",
        "ethau_no_edge_features",
        "ethau_target_readout",
        "ethau_static",
    } == set(loaded)
    assert graph["mlp_mcdropout"].model.n_layers == 0 and graph["mlp_mcdropout"].mc.sources == (
        "hidden",
    )
    assert graph["gcn"].model.conv == "gcn" and graph["gcn"].mc.sources == ()
    assert (
        graph["ensemble_member"].model.head == "linear"
        and graph["ensemble_member"].mc.sources == ()
    )
    for name, config in loaded.items():
        assert config.experiment == name


# ------------------------------------------------------------- deep ensembles --


@pytest.fixture(scope="module")
def member_runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("members")
    config = RunConfig(
        experiment="member",
        model=ModelConfig(hidden_dim=16, heads=2, head="linear"),
        train=QUICK_TRAIN,
        mc=MCConfig(sources=()),
    )
    for split in SPLITS:
        for seed in (0, 1, 2):
            train_split(DATASET, split, config, model_seed=seed, out_dir=out)
    return out


def test_combine_members_stacks_passes_and_measures_disagreement(member_runs: Path) -> None:
    members = [
        load_predictions(member_runs / SPLITS[0].name / f"seed{seed}" / "test.npz")
        for seed in (0, 1, 2)
    ]
    ensemble = combine_members(members)
    assert ensemble.n_passes == 3 and ensemble.meta["model_seed"] == "ensemble:0+1+2"
    assert ensemble.meta["experiment"] == "member-ensemble" and len(ensemble.meta["members"]) == 3
    for index, member in enumerate(members):
        assert np.array_equal(ensemble.logits[index], member.logits[0])
    result = decompose(ensemble.probs())
    assert result.epistemic.mean() > 0  # independently trained members disagree
    assert np.allclose(result.mean_probs, np.mean([m.probs()[0] for m in members], axis=0))
    assert combine_members(members, experiment="named").meta["experiment"] == "named"


def test_combine_members_validation(member_runs: Path) -> None:
    def load(split: Split, seed: int, role: str = "test") -> PredictionSet:
        return load_predictions(member_runs / split.name / f"seed{seed}" / f"{role}.npz")

    first = load(SPLITS[0], 0)
    with pytest.raises(ValueError, match="at least two"):
        combine_members([first])
    with pytest.raises(ValueError, match="distinct model seeds"):
        combine_members([first, first])
    with pytest.raises(ValueError, match="same accounts"):
        combine_members([first, load(SPLITS[1], 1)])
    with pytest.raises(ValueError, match="same accounts"):
        combine_members([first, load(SPLITS[0], 1, "val")])
    other = load(SPLITS[0], 1)
    reversed_classes = PredictionSet(
        other.ids, other.labels, other.logits, other.class_names[::-1], other.role, other.meta
    )
    with pytest.raises(ValueError, match="classes and role"):
        combine_members([first, reversed_classes])
    renamed = PredictionSet(
        other.ids,
        other.labels,
        other.logits,
        other.class_names,
        other.role,
        {**other.meta, "experiment": "x"},
    )
    with pytest.raises(ValueError, match="share 'experiment'"):
        combine_members([first, renamed])
    rehashed = PredictionSet(
        other.ids,
        other.labels,
        other.logits,
        other.class_names,
        other.role,
        {**other.meta, "dataset_hash": "0"},
    )
    with pytest.raises(ValueError, match="different datasets"):
        combine_members([first, rehashed])


def test_build_ensembles_and_pool_across_folds(member_runs: Path, tmp_path: Path) -> None:
    written = build_ensembles(member_runs, [0, 1, 2], tmp_path / "ens", experiment="deep_ensemble")
    assert len(written) == 3 * 4  # three splits, four roles
    folds = [
        load_predictions(tmp_path / "ens" / split.name / "ensemble" / "test.npz")
        for split in SPLITS
    ]
    for split, fold in zip(SPLITS, folds, strict=True):
        fold.check_against_split(split)
        assert fold.meta["experiment"] == "deep_ensemble" and fold.n_passes == 3
    assert pool_predictions(folds).n_accounts == len(DATASET)
    with pytest.raises(FileNotFoundError, match="missing members"):
        build_ensembles(member_runs, [0, 7], tmp_path / "bad")
    with pytest.raises(FileNotFoundError, match="no runs"):
        build_ensembles(tmp_path / "nothing", [0, 1], tmp_path / "bad")
    with pytest.raises(ValueError, match="at least two seeds"):
        build_ensembles(member_runs, [0], tmp_path / "bad")
    (member_runs / SPLITS[0].name / "seed2" / "thresh.npz").rename(tmp_path / "moved.npz")
    try:
        with pytest.raises(FileNotFoundError, match="missing prediction files"):
            build_ensembles(member_runs, [0, 1, 2], tmp_path / "bad")
    finally:
        (tmp_path / "moved.npz").rename(member_runs / SPLITS[0].name / "seed2" / "thresh.npz")
    result = _run(
        "ethau.ensemble", "--runs", member_runs, "--seeds", 0, 1, "--out", tmp_path / "cli"
    )
    assert result.returncode == 0, result.stderr
    assert "wrote 12 prediction files" in result.stdout


# ---------------------------------------------------------------- reinference --


@pytest.fixture(scope="module")
def ethau_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("ethau")
    config = RunConfig(
        experiment="ethau",
        model=ModelConfig(hidden_dim=16, heads=2),
        train=QUICK_TRAIN,
        mc=MCConfig(n_passes=5),
    )
    train_split(DATASET, SPLITS[0], config, model_seed=4, out_dir=out)
    return out / SPLITS[0].name / "seed4"


def test_reinference_reproduces_the_stored_predictions(ethau_run: Path) -> None:
    sources = ("hidden", "edge", "attention", "weights")
    again = reinfer_run(
        ethau_run, DATASET, SPLITS[0], sources=sources, n_passes=5, experiment="ethau"
    )
    for role, item in again.items():
        stored = load_predictions(ethau_run / f"{role}.npz")
        assert np.array_equal(item.logits, stored.logits), role
        assert item.meta["mc_sources"] == sorted(sources) and item.meta["model_seed"] == 4


def test_reinference_with_each_source_set(ethau_run: Path) -> None:
    spreads = {}
    for sources in ABLATION_SOURCE_SETS:
        predictions = reinfer_run(ethau_run, DATASET, SPLITS[0], sources=sources, n_passes=6)
        test = predictions["test"]
        assert test.meta["experiment"] == f"ethau@{source_tag(sources)}"
        assert test.meta["trained_as"] == "ethau"
        assert test.n_passes == (6 if sources else 1)
        spreads[source_tag(sources)] = float(decompose(test.probs()).epistemic.mean())
    assert spreads["deterministic"] == 0.0
    assert all(value > 0 for key, value in spreads.items() if key != "deterministic")
    assert source_tag(()) == "deterministic" and source_tag(("weights", "edge")) == "edge+weights"


def test_reinference_detects_mismatches(ethau_run: Path, tmp_path: Path) -> None:
    other = toy_dataset(seed=1)
    with pytest.raises(ValueError, match="different dataset"):
        reinfer_run(ethau_run, other, SPLITS[0], sources=(), n_passes=1)
    with pytest.raises(ValueError, match="different split"):
        reinfer_run(ethau_run, DATASET, SPLITS[1], sources=(), n_passes=1)
    copy = tmp_path / "run"
    copy.mkdir()
    (copy / "model.pt").write_bytes((ethau_run / "model.pt").read_bytes())
    info = json.loads((ethau_run / "run.json").read_text())
    info["class_names"] = info["class_names"][::-1]
    (copy / "run.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="disagree on the classes"):
        reinfer_run(copy, DATASET, SPLITS[0], sources=(), n_passes=1)


def test_reinference_command_line(ethau_run: Path, tmp_path: Path) -> None:
    save_dataset(DATASET, tmp_path / "dataset.npz")
    save_splits(SPLITS, tmp_path / "splits.json")
    runs = ethau_run.parents[1]
    common = (
        "--runs",
        runs,
        "--dataset",
        tmp_path / "dataset.npz",
        "--splits",
        tmp_path / "splits.json",
        "--device",
        "cpu",
        "--n-passes",
        3,
    )
    ablation = _run("ethau.reinfer", *common, "--out", tmp_path / "abl", "--ablation")
    assert ablation.returncode == 0, ablation.stderr
    tags = sorted(path.name for path in (tmp_path / "abl").iterdir())
    assert tags == sorted(source_tag(sources) for sources in ABLATION_SOURCE_SETS)
    deterministic = load_predictions(
        tmp_path / "abl" / "deterministic" / SPLITS[0].name / "seed4" / "test.npz"
    )
    assert deterministic.n_passes == 1
    single = _run("ethau.reinfer", *common, "--out", tmp_path / "one", "--sources", "none")
    assert single.returncode == 0 and (tmp_path / "one" / "deterministic").is_dir()
    empty = _run(
        "ethau.reinfer",
        *common[2:],
        "--runs",
        tmp_path,
        "--out",
        tmp_path / "x",
        "--sources",
        "hidden",
    )
    assert empty.returncode != 0 and "no runs found" in empty.stderr


# ------------------------------------------------------------ tabular baseline --


def test_tabular_features_by_hand() -> None:
    graph = AccountGraph(
        "0x1",
        "exchange",
        np.array([[1.0, 2.0], [3.0, 5.0], [7.0, 1.0], [0.0, 0.0]]),
        np.array([[0, 2, 1], [1, 0, 3]]),  # 0->1, 2->0, 1->3
        np.array([[10.0, 1.0], [20.0, 2.0], [40.0, 4.0]]),
        np.array([0, 1, 1, 2]),
    )
    dataset = GraphDataset((graph,), ("exchange", "mining"), ("a", "b"), ("w", "t"), {})
    own = tabular_features([graph], "target")
    assert own.tolist() == [[1.0, 2.0]] and feature_names(dataset, "target") == ["a", "b"]
    full = tabular_features([graph], "target+neighbours")[0]
    names = feature_names(dataset, "target+neighbours")
    assert len(full) == len(names) == 2 + 2 + 2 + 2 + 2 + 2
    row = dict(zip(names, full.tolist(), strict=True))
    assert row["hop1_mean_a"] == 5.0 and row["hop1_mean_b"] == 3.0
    assert row["hop1_max_a"] == 7.0 and row["hop1_max_b"] == 5.0
    assert row["n_hop1"] == 2.0 and row["n_hop2"] == 1.0
    assert row["out_sum_w"] == 10.0 and row["in_sum_w"] == 20.0 and row["in_sum_t"] == 2.0
    lonely = AccountGraph(
        "0x2",
        "mining",
        np.array([[4.0, 4.0]]),
        np.zeros((2, 0), dtype=int),
        np.zeros((0, 2)),
        np.array([0]),
    )
    assert tabular_features([lonely], "target+neighbours")[0].tolist() == [
        4,
        4,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
    with pytest.raises(ValueError, match="unknown feature set"):
        tabular_features([graph], "all")
    with pytest.raises(ValueError, match="unknown feature set"):
        feature_names(dataset, "all")


@pytest.mark.parametrize("features", ["target", "target+neighbours"])
def test_tabular_baseline_learns_and_writes_outputs(features: str, tmp_path: Path) -> None:
    config = TabularConfig(experiment="gbdt", features=features, max_iter=60, min_samples_leaf=5)
    results = [
        train_tabular_split(DATASET, split, config, model_seed=0, out_dir=tmp_path)
        for split in SPLITS
    ]
    for split, result in zip(SPLITS, results, strict=True):
        info = json.loads((tmp_path / split.name / "seed0" / "run.json").read_text())
        assert info["best_iteration"] == int(np.argmax(info["val_macro_f1_per_iteration"])) + 1
        assert (
            len(info["val_macro_f1_per_iteration"]) == 60
            and info["config_hash"] == config.config_hash()
        )
        for role in ("val", "calib", "thresh", "test"):
            stored = load_predictions(tmp_path / split.name / "seed0" / f"{role}.npz")
            stored.check_against_split(split)
            assert stored.n_passes == 1 and np.array_equal(
                stored.logits, result.predictions[role].logits
            )
    pooled = pool_predictions([result.predictions["test"] for result in results])
    assert (pooled.probs()[0].argmax(axis=1) == pooled.labels).mean() > 0.9


def test_tabular_baseline_uses_only_train_and_validation() -> None:
    split = SPLITS[1]
    protected = {account for role in ("calib", "thresh", "test") for account in split.ids(role)}
    altered = GraphDataset(
        tuple(
            AccountGraph(g.account_id, g.label, g.x * 9.0, g.edge_index, g.edge_attr, g.hop)
            if g.account_id in protected
            else g
            for g in DATASET
        ),
        DATASET.class_names,
        DATASET.node_feature_names,
        DATASET.edge_feature_names,
        DATASET.meta,
    )
    config = TabularConfig(max_iter=30, min_samples_leaf=5)
    original = train_tabular_split(DATASET, split, config)
    changed = train_tabular_split(altered, split, config)
    assert original.info["best_iteration"] == changed.info["best_iteration"]
    assert np.array_equal(original.predictions["val"].logits, changed.predictions["val"].logits)


def test_tabular_baseline_with_two_classes_and_a_withheld_class() -> None:
    split = leave_one_class_out(SPLITS[0], DATASET.ids, DATASET.labels, "mining")
    result = train_tabular_split(
        DATASET, split, TabularConfig(max_iter=20, min_samples_leaf=5, class_weighting="none")
    )
    assert result.info["class_names"] == ["exchange", "phish"]
    assert result.predictions["test"].n_classes == 2 and result.predictions["ood"].is_ood.all()
    assert np.all(result.predictions["test"].logits[..., 0] == 0)  # binary scores as [0, s] logits


def test_tabular_config_validation(tmp_path: Path) -> None:
    for kwargs in (
        {"features": "all"},
        {"experiment": ""},
        {"learning_rate": 0.0},
        {"max_iter": 0},
        {"max_leaf_nodes": 1},
        {"min_samples_leaf": 0},
        {"l2_regularization": -1.0},
        {"class_weighting": "sqrt"},
    ):
        with pytest.raises(ValueError):
            TabularConfig(**kwargs)
    path = tmp_path / "c.yaml"
    path.write_text("features: target\nmax_iterations: 5\n")
    with pytest.raises(ValueError, match="unknown keys"):
        load_tabular_config(path)
    path.write_text("[1, 2]\n")
    with pytest.raises(ValueError, match="mapping"):
        load_tabular_config(path)
    path.write_text("")
    assert load_tabular_config(path) == TabularConfig()


def test_tabular_command_line(tmp_path: Path) -> None:
    save_dataset(DATASET, tmp_path / "dataset.npz")
    save_splits(SPLITS, tmp_path / "splits.json")
    config = tmp_path / "gbdt.yaml"
    config.write_text("experiment: gbdt\nfeatures: target\nmax_iter: 20\nmin_samples_leaf: 5\n")
    common = (
        "--dataset",
        tmp_path / "dataset.npz",
        "--splits",
        tmp_path / "splits.json",
        "--config",
        config,
        "--out",
        tmp_path / "runs",
    )
    result = _run("ethau.baselines.tabular", *common, "--split", "all")
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("best iteration") == 3
    bad = _run("ethau.baselines.tabular", *common, "--split", "nope")
    assert bad.returncode != 0 and "unknown splits" in bad.stderr

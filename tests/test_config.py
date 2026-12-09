"""Tests for ethau.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from ethau.config import MC_SOURCES, MCConfig, ModelConfig, RunConfig, TrainConfig, load_config

CONFIG_FILE = Path(__file__).resolve().parents[1] / "configs" / "ethau_static.yaml"


def test_shipped_config_spells_out_the_defaults() -> None:
    assert load_config(CONFIG_FILE) == RunConfig()
    assert RunConfig().mc.sources == MC_SOURCES


def test_round_trip_and_hash() -> None:
    config = RunConfig(
        experiment="x",
        model=ModelConfig(hidden_dim=32, heads=2, head="linear"),
        train=TrainConfig(max_epochs=5),
        mc=MCConfig(n_passes=7, sources=["hidden", "edge"]),  # type: ignore[arg-type]
    )
    assert config.mc.sources == ("hidden", "edge")
    assert RunConfig.from_dict(config.to_dict()) == config
    assert config.config_hash() == RunConfig.from_dict(config.to_dict()).config_hash()
    assert config.config_hash() != RunConfig().config_hash()
    assert RunConfig.from_dict({}) == RunConfig()
    assert RunConfig.from_dict({"model": None, "experiment": "y"}).experiment == "y"


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown configuration sections"):
        RunConfig.from_dict({"modle": {}})
    with pytest.raises(ValueError, match=r"unknown keys in section 'train': \['lr'\]"):
        RunConfig.from_dict({"train": {"lr": 0.1}})
    path = tmp_path / "bad.yaml"
    path.write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_config(path)
    path.write_text("")
    assert load_config(path) == RunConfig()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hidden_dim": 30, "heads": 4},
        {"n_layers": -1},
        {"readout": "sum"},
        {"head": "laplace"},
        {"p_hidden": 1.0},
        {"p_edge": -0.1},
        {"prior_pi": 0.0},
        {"prior_sigma2": 0.0},
    ],
)
def test_model_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_epochs": 0},
        {"patience": 0},
        {"batch_size": 0},
        {"learning_rate": 0.0},
        {"weight_decay": -1.0},
        {"grad_clip": -1.0},
        {"class_weighting": "sqrt"},
        {"kl_weight": -1.0},
    ],
)
def test_train_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        TrainConfig(**kwargs)  # type: ignore[arg-type]


def test_mc_and_run_config_validation() -> None:
    with pytest.raises(ValueError, match="n_passes"):
        MCConfig(n_passes=0)
    with pytest.raises(ValueError, match="distinct members"):
        MCConfig(sources=("hidden", "noise"))
    with pytest.raises(ValueError, match="distinct members"):
        MCConfig(sources=("hidden", "hidden"))
    with pytest.raises(ValueError, match="experiment"):
        RunConfig(experiment="")
    with pytest.raises(ValueError, match="Bayesian head"):
        RunConfig(model=ModelConfig(head="linear"))
    with pytest.raises(ValueError, match="'edge' source is listed but its dropout rate is 0"):
        RunConfig(model=ModelConfig(p_edge=0.0))
    with pytest.raises(ValueError, match="at least one graph layer"):
        RunConfig(model=ModelConfig(n_layers=0))
    mlp = RunConfig(model=ModelConfig(n_layers=0), mc=MCConfig(sources=("hidden", "weights")))
    assert mlp.model.n_layers == 0
    deterministic = RunConfig(model=ModelConfig(head="linear"), mc=MCConfig(sources=()))
    assert deterministic.mc.sources == ()

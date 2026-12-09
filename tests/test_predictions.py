"""Tests for ethau.predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.special import softmax

from ethau.data.splits import make_kfold_splits
from ethau.predictions import (
    OOD_LABEL,
    PredictionSet,
    load_predictions,
    pool_predictions,
    save_predictions,
)
from ethau.utils.hashing import sha256_file

CLASSES = ("exchange", "ico-wallet", "mining", "phish-hack", "defi", "bridge")
META = {
    "experiment": "T4_main",
    "split": "kfold_r0_f0",
    "split_fingerprint": "abc",
    "model_seed": 0,
}


def _make(n: int = 20, s: int = 5, seed: int = 0, **overrides: Any) -> PredictionSet:
    rng = np.random.default_rng(seed)
    fields: dict[str, object] = {
        "ids": [f"0x{seed:02x}{i:038x}" for i in range(n)],
        "labels": rng.integers(0, len(CLASSES), size=n),
        "logits": rng.normal(size=(s, n, len(CLASSES))),
        "class_names": CLASSES,
        "role": "test",
        "meta": META,
    }
    fields.update(overrides)
    return PredictionSet(**fields)  # type: ignore[arg-type]


def test_construction_normalises_fields() -> None:
    preds = _make(ids=[f" 0xAB{i:02d} " for i in range(20)])
    assert preds.ids[0] == "0xab00"
    assert preds.labels.dtype == np.int64 and preds.logits.dtype == np.float32
    assert (preds.n_passes, preds.n_accounts, preds.n_classes) == (5, 20, 6)
    assert preds.class_names == CLASSES and preds.role == "test"


def test_probs_are_softmax_of_logits() -> None:
    preds = _make()
    probs = preds.probs()
    assert probs.dtype == np.float64 and probs.shape == (5, 20, 6)
    assert np.allclose(probs, softmax(preds.logits.astype(np.float64), axis=-1), atol=1e-12)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"logits": np.zeros((20, 6))}, "shape"),
        ({"logits": np.zeros((5, 20, 1))}, "C >= 2"),
        ({"logits": np.zeros((5, 20, 6), dtype=np.int64)}, "floating"),
        ({"logits": np.full((5, 20, 6), np.nan)}, "finite"),
        ({"class_names": CLASSES[:5]}, "distinct names"),
        ({"class_names": (*CLASSES[:5], "exchange")}, "distinct names"),
        ({"labels": np.zeros(19, dtype=np.int64)}, "one entry per account"),
        ({"labels": np.zeros(20)}, "integer"),
        ({"labels": np.full(20, 6)}, "labels must lie"),
        ({"labels": np.full(20, -2)}, "labels must lie"),
        ({"ids": ["0x1"] * 20}, "duplicated"),
        ({"role": "holdout"}, "unknown role"),
        ({"meta": {"experiment": "x"}}, "required keys"),
    ],
)
def test_invalid_fields_raise(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _make(**overrides)


def test_unserialisable_meta_raises() -> None:
    with pytest.raises(TypeError):
        _make(meta={**META, "bad": object()})


def test_ood_labels_and_subset() -> None:
    labels = np.array([0, 1, OOD_LABEL, 2] * 5)
    preds = _make(labels=labels, role="ood")
    assert preds.is_ood.sum() == 5
    inside = preds.subset(~preds.is_ood)
    assert inside.n_accounts == 15 and not inside.is_ood.any()
    assert np.array_equal(inside.logits, preds.logits[:, ~preds.is_ood, :])
    with pytest.raises(ValueError, match="boolean"):
        preds.subset(np.arange(20))
    with pytest.raises(ValueError, match="no account"):
        preds.subset(np.zeros(20, dtype=bool))


def test_reorder() -> None:
    preds = _make()
    order = np.random.default_rng(1).permutation(20)
    moved = preds.reorder(preds.ids[order])
    assert np.array_equal(moved.ids, preds.ids[order])
    assert np.array_equal(moved.labels, preds.labels[order])
    assert np.array_equal(moved.logits, preds.logits[:, order, :])
    with pytest.raises(ValueError, match="permutation"):
        preds.reorder(preds.ids[:-1])


def test_save_load_round_trip(tmp_path: Path) -> None:
    preds = _make(meta={**META, "config_hash": "ff", "n_params": 123})
    path = tmp_path / "runs" / "fold0.npz"
    digest = save_predictions(preds, path)
    assert digest == sha256_file(path)
    assert not path.with_name("fold0.npz.tmp").exists()
    loaded = load_predictions(path)
    assert np.array_equal(loaded.ids, preds.ids)
    assert np.array_equal(loaded.labels, preds.labels)
    assert np.array_equal(loaded.logits, preds.logits)
    assert loaded.class_names == preds.class_names and loaded.role == preds.role
    assert loaded.meta == preds.meta
    with pytest.raises(ValueError, match="suffix"):
        save_predictions(preds, tmp_path / "fold0.bin")


def test_load_rejects_unknown_format_version(tmp_path: Path) -> None:
    preds = _make()
    path = tmp_path / "fold0.npz"
    save_predictions(preds, path)
    with np.load(path, allow_pickle=False) as archive:
        contents = {key: archive[key] for key in archive.files}
    contents["format_version"] = np.asarray(99)
    np.savez(path, **contents)
    with pytest.raises(ValueError, match="format version"):
        load_predictions(path)


def test_check_against_split() -> None:
    sizes = {"a": 60, "b": 40}
    labels = [name for name, size in sizes.items() for _ in range(size)]
    ids = [f"0x{i:040x}" for i in range(100)]
    split = make_kfold_splits(ids, labels, seed=0)[0]
    test_ids = list(split.ids("test"))
    meta = {**META, "split": split.name, "split_fingerprint": split.fingerprint}
    rng = np.random.default_rng(0)

    def build(account_ids: list[str], **overrides: object) -> PredictionSet:
        fields: dict[str, object] = {
            "ids": account_ids,
            "labels": np.zeros(len(account_ids), dtype=np.int64),
            "logits": rng.normal(size=(1, len(account_ids), 2)),
            "class_names": ("a", "b"),
            "role": "test",
            "meta": meta,
        }
        fields.update(overrides)
        return PredictionSet(**fields)  # type: ignore[arg-type]

    build(test_ids).check_against_split(split)
    with pytest.raises(ValueError, match="cover 19 of 20"):
        build(test_ids[:-1]).check_against_split(split)
    leaked = [*test_ids[:-1], split.ids("train")[0]]
    with pytest.raises(ValueError, match="1 accounts outside the role"):
        build(leaked).check_against_split(split)
    with pytest.raises(ValueError, match="not 'kfold_r0_f0'"):
        build(test_ids, meta={**meta, "split": "other"}).check_against_split(split)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        build(test_ids, meta={**meta, "split_fingerprint": "0"}).check_against_split(split)


def test_pool_predictions() -> None:
    folds = [
        _make(seed=k, meta={**META, "split": f"kfold_r0_f{k}", "split_fingerprint": f"fp{k}"})
        for k in range(3)
    ]
    pooled = pool_predictions(folds)
    assert pooled.n_accounts == 60 and pooled.n_passes == 5
    assert np.array_equal(pooled.logits[:, 20:40, :], folds[1].logits)
    assert np.array_equal(pooled.labels[40:], folds[2].labels)
    assert pooled.meta["split"] == "pooled" and len(pooled.meta["pooled_from"]) == 3
    assert pooled.meta["experiment"] == "T4_main" and pooled.meta["model_seed"] == 0
    # The pooled fingerprint does not depend on the order of the folds.
    assert (
        pool_predictions(folds[::-1]).meta["split_fingerprint"] == pooled.meta["split_fingerprint"]
    )


def test_pool_rejects_inconsistent_sets() -> None:
    base = _make(seed=0)
    other_meta = {**META, "split": "kfold_r0_f1", "split_fingerprint": "fp1"}
    with pytest.raises(ValueError, match="at least one"):
        pool_predictions([])
    with pytest.raises(ValueError, match="same split"):
        pool_predictions([base, _make(seed=1)])
    with pytest.raises(ValueError, match="duplicated"):
        pool_predictions([base, _make(seed=0, meta=other_meta)])
    with pytest.raises(ValueError, match="numbers of passes"):
        pool_predictions([base, _make(seed=1, s=3, meta=other_meta)])
    with pytest.raises(ValueError, match="roles"):
        pool_predictions([base, _make(seed=1, role="calib", meta=other_meta)])
    with pytest.raises(ValueError, match="class names"):
        pool_predictions([base, _make(seed=1, class_names=CLASSES[::-1], meta=other_meta)])
    with pytest.raises(ValueError, match="model_seed"):
        pool_predictions([base, _make(seed=1, meta={**other_meta, "model_seed": 1})])

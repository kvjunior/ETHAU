"""Integration test: splits -> stored predictions -> pooled evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ethau.data.splits import load_splits, make_kfold_splits, save_splits
from ethau.metrics.calibration import expected_calibration_error, negative_log_likelihood
from ethau.metrics.classification import classification_report
from ethau.metrics.ood import failure_detection
from ethau.metrics.selective import selective_summary, zero_one_loss
from ethau.metrics.stats import bootstrap_ci
from ethau.predictions import PredictionSet, load_predictions, pool_predictions, save_predictions
from ethau.uncertainty.decomposition import decompose

CLASSES = ("exchange", "ico-wallet", "mining", "phish-hack", "defi", "bridge")
SIZES = (847, 523, 412, 287, 356, 218)


def test_cross_fitted_evaluation_pipeline(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(6), SIZES)
    ids = np.array([f"0x{i:040x}" for i in rng.permutation(len(labels))])
    label_of = dict(zip(ids.tolist(), labels.tolist(), strict=True))

    save_splits(make_kfold_splits(ids, labels, seed=0), tmp_path / "splits.json")
    splits = load_splits(tmp_path / "splits.json")

    # A stand-in "model": informative logits, with pass-to-pass noise that is larger
    # for the accounts it gets wrong (so that epistemic uncertainty is informative).
    for split in splits.values():
        test_ids = np.array(split.ids("test"))
        true = np.array([label_of[account] for account in test_ids])
        hard = rng.uniform(size=len(true)) < 0.1
        base = rng.normal(size=(len(true), 6))
        base[np.arange(len(true)), true] += np.where(hard, 0.0, 4.0)
        noise = rng.normal(size=(30, len(true), 6)) * np.where(hard, 2.0, 0.3)[None, :, None]
        predictions = PredictionSet(
            ids=test_ids,
            labels=true,
            logits=base[None] + noise,
            class_names=CLASSES,
            role="test",
            meta={
                "experiment": "integration",
                "split": split.name,
                "split_fingerprint": split.fingerprint,
                "model_seed": 0,
            },
        )
        predictions.check_against_split(split)
        save_predictions(predictions, tmp_path / "preds" / f"{split.name}.npz")

    pooled = pool_predictions(
        [load_predictions(tmp_path / "preds" / f"{name}.npz") for name in splits]
    )
    # Cross-fitting: every labelled account has exactly one out-of-fold prediction.
    assert pooled.n_accounts == len(labels) and set(pooled.ids.tolist()) == set(ids.tolist())

    result = decompose(pooled.probs())
    report = classification_report(
        pooled.labels, result.prediction, 6, probs=result.mean_probs, class_names=CLASSES
    )
    assert [report["per_class"][name]["support"] for name in CLASSES] == list(SIZES)
    assert 0.85 < report["macro_f1"] < 1.0

    losses = zero_one_loss(pooled.labels, result.prediction)
    epistemic = selective_summary(losses, result.score("epistemic"))
    random = selective_summary(losses, rng.normal(size=len(losses)))
    assert epistemic["augrc"] < random["augrc"] and epistemic["e_aurc"] < random["e_aurc"]
    detection = failure_detection(result.score("epistemic"), pooled.labels, result.prediction)
    assert detection["auroc"] > 0.8

    assert 0.0 <= expected_calibration_error(result.mean_probs, pooled.labels) <= 1.0
    assert negative_log_likelihood(result.mean_probs, pooled.labels) > 0.0

    interval = bootstrap_ci(
        lambda true, pred: float((true == pred).mean()),
        pooled.labels,
        result.prediction,
        n_boot=300,
        strata=pooled.labels,
    )
    assert interval["lower"] <= report["accuracy"] <= interval["upper"]
    # With 2,643 accounts a 95 % interval for an accuracy near 0.93 is about +/- 1 point.
    assert 0.01 < interval["upper"] - interval["lower"] < 0.03

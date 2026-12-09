"""Tests for batch 6: calibration methods and study, cost model, Learn-then-Test, risk control."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import log_softmax, softmax
from scipy.stats import binom

from conftest import toy_dataset
from ethau.calibration.methods import (
    CALIBRATORS,
    PAPER_ENSEMBLE_MEMBERS,
    AffineCalibrator,
    Ensemble,
    _fit_mixture,
    log_mean_probs,
    make_calibrator,
)
from ethau.metrics.calibration import expected_calibration_error, negative_log_likelihood
from ethau.selective.costs import CostModel, cost_model_from_spec
from ethau.selective.ltt import hoeffding_bentkus_pvalue, learn_then_test, minimum_accepted

ROOT = Path(__file__).resolve().parents[1]
ENV = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}


def _overconfident(n: int, seed: int, sharpen: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Labels drawn from softmax(z_true); the model reports log_softmax(sharpen * z_true)."""
    rng = np.random.default_rng(seed)
    z_true = rng.normal(size=(n, 4)) * 1.2
    z_true[:, 3] += 1.0  # an imbalanced majority class
    labels = np.array([rng.choice(4, p=p) for p in softmax(z_true, axis=1)])
    return log_softmax(sharpen * z_true, axis=1), labels


Z_CAL, Y_CAL = _overconfident(400, 0)
Z_TEST, Y_TEST = _overconfident(4000, 1)


# ------------------------------------------------------------- calibrators --


@pytest.mark.parametrize("name", sorted(CALIBRATORS))
def test_every_calibrator_returns_probabilities(name: str) -> None:
    calibrator = make_calibrator(name)
    with pytest.raises(RuntimeError, match="fit first"):
        calibrator.predict_proba(Z_TEST)
    probs = calibrator.fit(Z_CAL, Y_CAL).predict_proba(Z_TEST)
    assert (
        probs.shape == Z_TEST.shape and np.all(probs >= 0) and np.allclose(probs.sum(axis=1), 1.0)
    )
    assert calibrator.describe()["name"] == name
    with pytest.raises(ValueError, match="fitted for 4 classes"):
        calibrator.predict_proba(Z_TEST[:, :3])


@pytest.mark.parametrize("name", sorted(set(CALIBRATORS) - {"none", "histogram"}))
def test_calibrators_repair_overconfidence(name: str) -> None:
    raw = softmax(Z_TEST, axis=1)
    probs = make_calibrator(name).fit(Z_CAL, Y_CAL).predict_proba(Z_TEST)
    assert negative_log_likelihood(probs, Y_TEST) < negative_log_likelihood(raw, Y_TEST) - 0.05
    assert expected_calibration_error(probs, Y_TEST) < expected_calibration_error(raw, Y_TEST)


def test_histogram_binning_reduces_the_calibration_error() -> None:
    raw = softmax(Z_TEST, axis=1)
    probs = make_calibrator("histogram").fit(Z_CAL, Y_CAL).predict_proba(Z_TEST)
    assert expected_calibration_error(probs, Y_TEST) < 0.5 * expected_calibration_error(raw, Y_TEST)


def test_temperature_scaling_recovers_the_sharpening_and_leaves_calibrated_models_alone() -> None:
    sharp = AffineCalibrator("temperature").fit(*_overconfident(20000, 2, sharpen=3.0))
    assert abs(sharp.temperature - 3.0) < 0.15
    calibrated = AffineCalibrator("temperature").fit(*_overconfident(20000, 3, sharpen=1.0))
    assert abs(calibrated.temperature - 1.0) < 0.05
    with pytest.raises(AttributeError):
        _ = AffineCalibrator("vector").temperature


@pytest.mark.parametrize("kind", ["temperature", "vector", "matrix", "dirichlet"])
def test_affine_gradients_match_finite_differences(kind: str) -> None:
    calibrator = AffineCalibrator(kind, l2=0.01, odir=0.1)
    rng = np.random.default_rng(0)
    theta = calibrator.initial(4) + rng.normal(scale=0.1, size=calibrator.initial(4).shape)
    _, gradient = calibrator.objective(theta, Z_CAL, Y_CAL)
    step = 1e-6
    numeric = np.array(
        [
            (
                calibrator.objective(theta + e, Z_CAL, Y_CAL)[0]
                - calibrator.objective(theta - e, Z_CAL, Y_CAL)[0]
            )
            / (2 * step)
            for e in np.eye(len(theta)) * step
        ]
    )
    assert np.allclose(gradient, numeric, atol=1e-6)


def test_odir_regularisation_shrinks_off_diagonal_weights() -> None:
    z, y = _overconfident(120, 4)
    free = AffineCalibrator("matrix", l2=0.0)
    regularised = AffineCalibrator("dirichlet", odir=10.0)
    free.fit(z, y)
    regularised.fit(z, y)
    assert free.weight is not None and regularised.weight is not None
    assert free.bias is not None and regularised.bias is not None
    off = 1 - np.eye(4)
    assert np.abs(regularised.weight * off).sum() < 0.5 * np.abs(free.weight * off).sum()
    assert np.abs(regularised.bias).sum() < np.abs(free.bias).sum()
    with pytest.raises(ValueError, match="unknown affine"):
        AffineCalibrator("platt")
    with pytest.raises(ValueError, match="non-negative"):
        AffineCalibrator("matrix", l2=-1.0)


def test_one_vs_rest_methods_keep_a_class_missing_from_calibration() -> None:
    present = Y_CAL != 2
    for name in ("beta", "histogram", "isotonic"):
        calibrator = make_calibrator(name).fit(Z_CAL[present], Y_CAL[present])
        assert calibrator.maps[2] is None  # type: ignore[attr-defined]
        probs = calibrator.predict_proba(Z_TEST)
        assert np.allclose(probs.sum(axis=1), 1.0)


def test_mixture_weights_find_the_informative_component() -> None:
    rng = np.random.default_rng(5)
    good = rng.dirichlet(np.ones(4), size=500)
    labels = np.array([rng.choice(4, p=p) for p in good])
    weights = _fit_mixture([good, np.full_like(good, 0.25)], labels, l2=0.0)
    assert weights[0] > 0.9 and np.isclose(weights.sum(), 1.0)
    shrunk = _fit_mixture([good, np.full_like(good, 0.25)], labels, l2=10.0)
    assert abs(shrunk[0] - 0.5) < abs(weights[0] - 0.5)


def test_ensembles_and_ets() -> None:
    uniform = make_calibrator("ensemble_uniform").fit(Z_CAL, Y_CAL)
    learned = make_calibrator("ensemble_learned").fit(Z_CAL, Y_CAL)
    insample = make_calibrator("ensemble_learned_insample").fit(Z_CAL, Y_CAL)
    for model in (uniform, learned, insample):
        info = model.describe()
        assert info["members"] == list(PAPER_ENSEMBLE_MEMBERS)
        assert np.isclose(sum(info["weights"]), 1.0) and min(info["weights"]) >= 0
    assert np.allclose(uniform.describe()["weights"], 1 / 6)
    assert not np.allclose(learned.describe()["weights"], insample.describe()["weights"])
    ets = make_calibrator("ets").fit(Z_CAL, Y_CAL).describe()
    assert np.isclose(sum(ets["weights"]), 1.0) and ets["temperature"] > 1.5
    with pytest.raises(ValueError, match="weighting"):
        Ensemble(weighting="median")
    with pytest.raises(ValueError, match="two members"):
        Ensemble(members=("temperature",))


def test_ensemble_cross_fitting_handles_tiny_classes() -> None:
    labels = Y_CAL.copy()
    labels[np.flatnonzero(labels == 2)[1:]] = 3  # leave one account of class 2
    model = Ensemble(weighting="crossfit").fit(Z_CAL, labels)
    assert np.isclose(sum(model.describe()["weights"]), 1.0)


def test_calibrator_input_validation() -> None:
    with pytest.raises(KeyError, match="unknown calibrator"):
        make_calibrator("platt")
    calibrator = make_calibrator("temperature")
    with pytest.raises(ValueError, match="shape"):
        calibrator.fit(Z_CAL[:, :1], Y_CAL)
    with pytest.raises(ValueError, match="finite"):
        calibrator.fit(np.full_like(Z_CAL, np.nan), Y_CAL)
    with pytest.raises(ValueError, match="integer"):
        calibrator.fit(Z_CAL, Y_CAL.astype(float))
    with pytest.raises(ValueError, match="out of range"):
        calibrator.fit(Z_CAL, Y_CAL + 4)
    with pytest.raises(ValueError, match="n_bins"):
        from ethau.calibration.methods import Histogram

        Histogram(n_bins=0)
    probs = np.random.default_rng(0).dirichlet(np.ones(3), size=(5, 7))
    assert np.allclose(np.exp(log_mean_probs(probs)), probs.mean(axis=0))
    with pytest.raises(ValueError, match=r"\[S, N, C\]"):
        log_mean_probs(probs[0])


# --------------------------------------------------------------- cost model --


def test_cost_model_decisions() -> None:
    names = ("exchange", "mining", "phish-hack")
    symmetric = cost_model_from_spec("symmetric", names, 0.2)
    probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7], [0.4, 0.15, 0.45]])
    decisions, expected = symmetric.decide(probs)
    assert decisions.tolist() == [0, 2, 2] and np.allclose(expected, 1 - probs.max(axis=1))
    weighted = cost_model_from_spec("missed_phish-hack_x10", names, 0.2)
    assert weighted.matrix[2].tolist() == [10.0, 10.0, 0.0] and weighted.max_cost == 10.0
    assert weighted.decide(probs)[0].tolist() == [2, 2, 2]  # a 20 % phish chance is decisive now
    assert weighted.losses(np.array([2, 0]), np.array([0, 2])).tolist() == [10.0, 1.0]
    assert weighted.total_cost(
        np.array([10.0, 1.0, 0.0]), np.array([True, False, True])
    ) == pytest.approx(10.2 / 3)
    assert cost_model_from_spec("missed_mining_x2.5", names, 0.0).matrix[1, 0] == 2.5


def test_cost_model_validation() -> None:
    names = ("a", "b")
    for spec in ("expensive", "missed_c_x5", "missed_a_x0.5"):
        with pytest.raises(ValueError):
            cost_model_from_spec(spec, names, 0.1)
    with pytest.raises(ValueError, match="zero on the diagonal"):
        CostModel(names, np.ones((2, 2)), 0.1, "x")
    with pytest.raises(ValueError, match=r"\[C, C\]"):
        CostModel(names, np.zeros((3, 3)), 0.1, "x")
    with pytest.raises(ValueError, match="review_cost"):
        CostModel(names, 1 - np.eye(2), -1.0, "x")
    model = cost_model_from_spec("symmetric", names, 0.1)
    with pytest.raises(ValueError, match="matching the cost model"):
        model.expected_costs(np.ones((2, 3)) / 3)
    with pytest.raises(ValueError, match="equal length"):
        model.losses(np.array([0, 1]), np.array([0]))
    with pytest.raises(ValueError, match="boolean mask"):
        model.total_cost(np.array([0.0, 1.0]), np.array([1, 0]))


# ------------------------------------------------------------ Learn-then-Test --


def test_hoeffding_bentkus_reference_values() -> None:
    n, alpha = 100, 0.1
    for risk in (0.0, 0.03, 0.05):
        kl = (0 if risk == 0 else risk * math.log(risk / alpha)) + (1 - risk) * math.log(
            (1 - risk) / (1 - alpha)
        )
        expected = min(1.0, math.exp(-n * kl), math.e * binom.cdf(math.ceil(n * risk), n, alpha))
        assert math.isclose(hoeffding_bentkus_pvalue(risk, n, alpha), expected, rel_tol=1e-12)
    assert hoeffding_bentkus_pvalue(0.2, 100, 0.1) == 1.0  # above alpha: never rejected
    assert hoeffding_bentkus_pvalue(0.0, 0, 0.1) == 1.0
    assert hoeffding_bentkus_pvalue(0.0, 200, 0.1) < hoeffding_bentkus_pvalue(0.0, 50, 0.1)
    assert hoeffding_bentkus_pvalue(0.01, 200, 0.1) < hoeffding_bentkus_pvalue(0.05, 200, 0.1)
    for bad in ((0.0, 10, 0.0), (0.0, 10, 1.0), (-0.1, 10, 0.1), (0.0, -1, 0.1)):
        with pytest.raises(ValueError):
            hoeffding_bentkus_pvalue(*bad)


@pytest.mark.parametrize(("n", "alpha"), [(25, 0.2), (150, 0.05), (400, 0.1)])
def test_hoeffding_bentkus_is_valid_under_the_null(n: int, alpha: float) -> None:
    rng = np.random.default_rng(n)
    p = np.array(
        [hoeffding_bentkus_pvalue(rng.binomial(n, alpha) / n, n, alpha) for _ in range(20000)]
    )
    for level in (0.05, 0.1, 0.2):
        assert (p <= level).mean() <= level + 0.006
    bounded = np.array(
        [
            hoeffding_bentkus_pvalue(float(rng.beta(2, 2 / alpha - 2, size=n).mean()), n, alpha)
            for _ in range(5000)
        ]
    )
    assert (bounded <= 0.1).mean() <= 0.1 + 0.012  # continuous losses with mean alpha


def test_minimum_accepted() -> None:
    for alpha, level in ((0.05, 0.1), (0.1, 0.1), (0.02, 0.05)):
        n = minimum_accepted(alpha, level)
        assert (
            hoeffding_bentkus_pvalue(0.0, n, alpha)
            <= level
            < hoeffding_bentkus_pvalue(0.0, n - 1, alpha)
        )
    assert minimum_accepted(0.05, 0.1) == 45
    with pytest.raises(ValueError, match="impossible"):
        minimum_accepted(1e-9, 0.1, limit=1000)
    with pytest.raises(ValueError, match="level"):
        minimum_accepted(0.1, 1.0)


def _risky(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Scores uniform on [0, 1]; error probability 0.25 * score**2 (risk grows with the score)."""
    scores = rng.uniform(size=n)
    return scores, (rng.uniform(size=n) < 0.25 * scores**2).astype(float)


def _true_selective_risk(theta: float) -> float:
    theta = min(max(theta, 0.0), 1.0)
    return 0.25 * theta**2 / 3 if theta > 0 else 0.0


def test_learn_then_test_procedures() -> None:
    scores, losses = _risky(2000, np.random.default_rng(0))
    grid = np.linspace(0.1, 1.0, 10)
    for procedure in ("bonferroni", "fixed_sequence"):
        result = learn_then_test(
            scores, losses, grid, alpha=0.05, delta=0.1, max_loss=1.0, procedure=procedure
        )
        assert (
            result.any_certified and result.threshold == grid[np.flatnonzero(result.certified)[-1]]
        )
        assert np.array_equal(result.n_accepted, (scores[None] <= grid[:, None]).sum(axis=1))
        assert _true_selective_risk(result.threshold) <= 0.05
    sequence = learn_then_test(
        scores, losses, grid, alpha=0.05, delta=0.1, max_loss=1.0, procedure="fixed_sequence"
    )
    first_failure = np.argmax(~sequence.certified) if not sequence.certified.all() else len(grid)
    assert sequence.certified[:first_failure].all() and not sequence.certified[first_failure:].any()
    nothing = learn_then_test(scores[:20], losses[:20], grid, alpha=0.01, delta=0.1, max_loss=1.0)
    assert not nothing.any_certified and nothing.threshold == -math.inf
    scaled = learn_then_test(scores, losses * 10, grid, alpha=0.5, delta=0.1, max_loss=10.0)
    assert np.allclose(
        scaled.p_values,
        learn_then_test(scores, losses, grid, alpha=0.05, delta=0.1, max_loss=1.0).p_values,
    )


def test_learn_then_test_guarantee_holds_in_repeated_experiments() -> None:
    rng = np.random.default_rng(1)
    grid = np.linspace(0.05, 1.0, 20)
    for procedure in ("bonferroni", "fixed_sequence"):
        violations = 0
        for _ in range(400):
            scores, losses = _risky(300, rng)
            result = learn_then_test(
                scores, losses, grid, alpha=0.04, delta=0.1, max_loss=1.0, procedure=procedure
            )
            violations += _true_selective_risk(result.threshold) > 0.04
        assert violations / 400 <= 0.1 + 0.03, procedure


def test_learn_then_test_validation() -> None:
    scores, losses = np.array([0.1, 0.5]), np.array([0.0, 1.0])
    grid = np.array([0.2, 0.6])
    for kwargs in (
        {"alpha": 0.0},
        {"alpha": 1.0},
        {"delta": 1.0},
        {"procedure": "holm"},
        {"max_loss": 0.5},
    ):
        options = {"alpha": 0.1, "delta": 0.1, "max_loss": 1.0, **kwargs}
        with pytest.raises(ValueError):
            learn_then_test(scores, losses, grid, **options)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strictly increasing"):
        learn_then_test(scores, losses, np.array([0.6, 0.2]), alpha=0.1, delta=0.1, max_loss=1.0)
    with pytest.raises(ValueError, match="equal length"):
        learn_then_test(scores, losses[:1], grid, alpha=0.1, delta=0.1, max_loss=1.0)


# ------------------------------------------------------ study and risk control --

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from ethau.calibration.study import REPORTED_METHODS, calibration_study, fit_on_calib  # noqa: E402
from ethau.config import MCConfig, ModelConfig, RunConfig, TrainConfig  # noqa: E402
from ethau.data.splits import make_kfold_splits  # noqa: E402
from ethau.predictions import PredictionSet  # noqa: E402
from ethau.runs import iter_runs  # noqa: E402
from ethau.selective.control import SCORES, RiskSettings, control_split, risk_control  # noqa: E402
from ethau.train import train_split  # noqa: E402

DATASET = toy_dataset(n_per_class=60, seed=3)
SPLITS = make_kfold_splits(
    DATASET.ids,
    DATASET.labels,
    n_folds=3,
    inner_parts={"train": 2, "val": 1, "calib": 1, "thresh": 1},
    seed=0,
)


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("runs")
    config = RunConfig(
        experiment="toy",
        model=ModelConfig(hidden_dim=16, heads=2),
        train=TrainConfig(max_epochs=15, patience=15, batch_size=16, learning_rate=5e-3),
        mc=MCConfig(n_passes=5),
    )
    for split in SPLITS:
        train_split(DATASET, split, config, model_seed=0, out_dir=out)
    return out


def test_iter_runs(runs: Path, tmp_path: Path) -> None:
    loaded = list(iter_runs(runs, "seed0"))
    assert [name for name, _ in loaded] == sorted(split.name for split in SPLITS)
    assert set(loaded[0][1]) == {"calib", "thresh", "test"}
    with pytest.raises(FileNotFoundError, match="no runs"):
        list(iter_runs(runs, "seed9"))
    broken = tmp_path / "broken" / "kfold_r0_f0" / "seed0"
    broken.mkdir(parents=True)
    (broken / "calib.npz").write_bytes((runs / "kfold_r0_f0" / "seed0" / "calib.npz").read_bytes())
    with pytest.raises(FileNotFoundError, match="missing roles"):
        list(iter_runs(tmp_path / "broken", "seed0"))
    (broken / "thresh.npz").write_bytes(
        (runs / "kfold_r0_f1" / "seed0" / "thresh.npz").read_bytes()
    )
    (broken / "test.npz").write_bytes((runs / "kfold_r0_f0" / "seed0" / "test.npz").read_bytes())
    with pytest.raises(ValueError, match="differs in 'split'"):
        list(iter_runs(tmp_path / "broken", "seed0"))


def test_calibration_study(runs: Path) -> None:
    study = calibration_study(
        runs,
        "seed0",
        methods=("none", "temperature", "ensemble_learned"),
        fractions=(0.5, 1.0),
        n_boot=50,
    )
    assert (
        study["n_test"] == len(DATASET)
        and study["experiment"] == "toy"
        and len(study["splits"]) == 3
    )
    for method in ("none", "temperature", "ensemble_learned"):
        assert set(study["methods"][method]) == {"0.5", "1"}
        row = study["methods"][method]["1"]
        assert row["intervals"]["nll"]["lower"] <= row["nll"] <= row["intervals"]["nll"]["upper"]
        assert ("nll_minus_temperature" in row) == (method != "temperature")
    assert len(study["parameters"]["temperature"]) == 3
    json.dumps(study, allow_nan=False)
    assert "ensemble_learned_insample" not in REPORTED_METHODS
    with pytest.raises(KeyError, match="unknown calibrators"):
        calibration_study(runs, "seed0", methods=("platt",))


def test_fit_on_calib_subsampling(runs: Path) -> None:
    _, roles = next(iter_runs(runs, "seed0"))
    calib = roles["calib"]
    model = fit_on_calib("temperature", calib, fraction=0.1, seed=0)
    assert model.n_classes == calib.n_classes
    with pytest.raises(ValueError, match="fraction"):
        fit_on_calib("temperature", calib, fraction=0.0)
    ood = PredictionSet(
        calib.ids,
        np.full(calib.n_accounts, -1),
        calib.logits,
        calib.class_names,
        "calib",
        calib.meta,
    )
    with pytest.raises(ValueError, match="out-of-distribution"):
        fit_on_calib("temperature", ood)


@pytest.mark.parametrize("score", SCORES)
def test_risk_control_runs_with_every_score(runs: Path, score: str) -> None:
    report = risk_control(runs, "seed0", "symmetric", 0.2, RiskSettings(score=score, alpha=0.1))
    pooled = report["pooled"]
    assert pooled["accept_all"]["coverage"] == 1.0 and pooled["accept_all"]["n"] == len(DATASET)
    assert pooled["ltt"]["n_splits"] == 3 and 0 <= pooled["ltt"]["coverage"] <= 1
    json.dumps(report, allow_nan=False)


def test_risk_control_details(runs: Path) -> None:
    _, roles = next(iter_runs(runs, "seed0"))
    costs = cost_model_from_spec("symmetric", roles["test"].class_names, 0.2)
    record = control_split(roles, costs, RiskSettings(alpha=0.2, procedure="bonferroni"))
    assert record["ltt"]["certified"] and record["ltt"]["levels_tested"] == list(
        RiskSettings().levels
    )
    sequence = control_split(roles, costs, RiskSettings(alpha=0.2))
    tested = sequence["ltt"]["levels_tested"]
    assert tested == [level for level in RiskSettings().levels if level >= tested[0]]
    assert (
        tested[0] >= minimum_accepted(0.2, 0.1) / roles["thresh"].n_accounts - 1e-9
        or tested[0] > 0.05
    )
    test = record["test"]
    assert test["accepted"]["accept_all"].all()
    # The test accounts influence nothing but the outcome.
    altered = dict(roles)
    item = roles["test"]
    altered["test"] = PredictionSet(
        item.ids, item.labels, item.logits * -3.0, item.class_names, "test", item.meta
    )
    again = control_split(altered, costs, RiskSettings(alpha=0.2, procedure="bonferroni"))
    assert again["ltt"]["threshold"] == record["ltt"]["threshold"]
    assert again["cost_optimal_threshold"] == record["cost_optimal_threshold"]
    # Budget and guarantee variants.
    tight = control_split(roles, costs, RiskSettings(alpha=0.2, budget=0.01))
    assert tight["ltt"]["budget_respected"] == (1 - tight["ltt"]["thresh_coverage"] <= 0.01)
    by_cost = control_split(
        roles,
        cost_model_from_spec("missed_phish_x3", roles["test"].class_names, 0.2),
        RiskSettings(alpha=0.6, guarantee="cost", procedure="bonferroni"),
    )
    assert "guaranteed_risk" in by_cost["rules"]["ltt"]
    with pytest.raises(ValueError, match="different classes"):
        control_split(
            roles, cost_model_from_spec("symmetric", ("a", "b", "c"), 0.2), RiskSettings()
        )


def test_risk_settings_validation() -> None:
    for kwargs in (
        {"score": "entropy"},
        {"levels": (0.5, 0.4)},
        {"levels": (0.0, 0.5)},
        {"budget": 0.0},
        {"guarantee": "f1"},
    ):
        with pytest.raises(ValueError):
            RiskSettings(**kwargs)
    with pytest.raises(KeyError):
        RiskSettings(calibration="platt")


def test_command_lines(runs: Path, tmp_path: Path) -> None:
    def run(module: str, *arguments: object) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, "-W", "ignore", "-m", module, *map(str, arguments)]
        return subprocess.run(command, capture_output=True, text=True, env=ENV)

    study = run(
        "ethau.calibration.study",
        "--runs",
        runs,
        "--methods",
        "none",
        "temperature",
        "--n-boot",
        20,
        "--out",
        tmp_path / "c.json",
    )
    assert study.returncode == 0, study.stderr
    assert "temperature" in study.stdout and json.loads((tmp_path / "c.json").read_text())[
        "n_test"
    ] == len(DATASET)
    every = run(
        "ethau.calibration.study", "--runs", runs, "--n-boot", 10, "--out", tmp_path / "all.json"
    )
    assert every.returncode == 0, every.stderr
    control = run(
        "ethau.selective.control",
        "--runs",
        runs,
        "--alpha",
        0.1,
        "--cost",
        "missed_phish_x5",
        "--out",
        tmp_path / "r.json",
    )
    assert control.returncode == 0, control.stderr
    assert (
        "certified" in control.stdout
        and json.loads((tmp_path / "r.json").read_text())["cost"]["spec"] == "missed_phish_x5"
    )


def test_sequence_start_learned_on_calibration_accounts() -> None:
    from ethau.selective.control import _sequence_start

    rng = np.random.default_rng(7)
    scores, losses = _risky(3000, rng)
    levels = np.asarray(RiskSettings().levels)
    settings = RiskSettings(alpha=0.05)
    learned = _sequence_start(levels, scores, losses, 1.0, 300, settings)
    assert learned[0] > levels[0] and np.array_equal(learned, levels[levels >= learned[0] - 1e-12])
    certified = learn_then_test(
        scores,
        losses,
        np.quantile(scores, levels, method="higher"),
        alpha=0.05,
        delta=0.1,
        max_loss=1.0,
    )
    first = float(certified.thresholds[np.flatnonzero(certified.certified)[0]])
    assert np.isclose(learned[0], levels[levels >= (scores <= first).mean() - 1e-12][0])
    hopeless = _sequence_start(levels, scores, np.ones_like(losses), 1.0, 300, settings)
    assert hopeless[0] >= minimum_accepted(0.05, 0.1) / 300 - 1e-12
    tiny = _sequence_start(levels, scores, np.ones_like(losses), 1.0, 10, settings)
    assert tiny.tolist() == [1.0]


def test_out_of_distribution_and_class_mismatch_are_rejected(runs: Path, tmp_path: Path) -> None:
    _, roles = next(iter_runs(runs, "seed0"))
    test = roles["test"]
    ood_test = PredictionSet(
        test.ids, np.full(test.n_accounts, -1), test.logits, test.class_names, "test", test.meta
    )
    costs = cost_model_from_spec("symmetric", test.class_names, 0.2)
    with pytest.raises(ValueError, match="in-distribution accounts in every role"):
        control_split({**roles, "test": ood_test}, costs, RiskSettings())
    folder = tmp_path / "runs" / "kfold_r0_f0" / "seed0"
    folder.mkdir(parents=True)
    from ethau.predictions import save_predictions

    for role, item in roles.items():
        save_predictions(ood_test if role == "test" else item, folder / f"{role}.npz")
    with pytest.raises(ValueError, match="out-of-distribution"):
        calibration_study(tmp_path / "runs", "seed0", methods=("none",), n_boot=5)
    renamed = PredictionSet(
        test.ids, test.labels, test.logits, test.class_names[::-1], "test", test.meta
    )
    save_predictions(renamed, folder / "test.npz")
    with pytest.raises(ValueError, match="different classes"):
        list(iter_runs(tmp_path / "runs", "seed0"))

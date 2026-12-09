"""Risk-controlled triage of accounts (Reviewer 2, comments 2 and 3).

For every split of a stored run, with three disjoint roles:

1. ``calib``: fit the probability calibrator. The calibration-role scores also
   fix the grid of candidate thresholds (quantiles at ``levels``), so the grid is
   independent of the threshold accounts.
2. ``thresh``: choose the abstention threshold with Learn-then-Test
   (:mod:`ethau.selective.ltt`) for the target selective risk ``alpha`` in cost
   units, at confidence ``1 - delta``.
3. ``test``: apply the decision rule once and record what happens.

Decisions are cost-aware: an accepted account receives the Bayes decision
``argmin_k sum_y p_y C[y, k]`` under the calibrated probabilities, and its loss is
``C[y, k]``.

Four rules are compared on the test accounts:

``accept_all``     decide every account automatically.
``ltt``            accept if the score is at most the certified threshold.
``chow``           Chow's rule: accept if the expected cost of the best decision
                   is at most the review cost. Needs no threshold data, but is
                   only cost-optimal if the probabilities are calibrated.
``cost_optimal``   accept if the score is at most the grid threshold with the
                   lowest total cost on the threshold accounts (no guarantee).

Reported per rule: coverage, selective risk, total cost per 1,000 accounts and
the deferral rate per class; for ``ltt`` also whether a threshold was certified,
whether the review budget (maximum share of deferred accounts) is respected,
and whether the realised test risk exceeded ``alpha``.

Command line::

    python -m ethau.selective.control --runs results/ethau_static/grouped --member seed0 \\
        --calibration temperature --score epistemic --cost missed_phish-hack_x10 \\
        --review-cost 0.2 --alpha 0.05 --delta 0.1 --budget 0.3 --out risk.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ethau.calibration.methods import log_mean_probs, make_calibrator
from ethau.predictions import PredictionSet
from ethau.runs import iter_runs
from ethau.selective.costs import CostModel, cost_model_from_spec
from ethau.selective.ltt import learn_then_test, minimum_accepted
from ethau.uncertainty.decomposition import decompose

__all__ = ["DEFAULT_LEVELS", "RULES", "SCORES", "RiskSettings", "control_split", "risk_control"]

#: Scores available for thresholding; larger means less reliable.
SCORES: tuple[str, ...] = (
    "epistemic",
    "aleatoric",
    "total",
    "variance",
    "max_prob",
    "expected_cost",
)
#: Decision rules compared on the test accounts.
RULES: tuple[str, ...] = ("accept_all", "ltt", "chow", "cost_optimal")
#: Candidate coverage levels: quantiles of the calibration-role scores.
DEFAULT_LEVELS: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(1, 21))


@dataclass(frozen=True)
class RiskSettings:
    """Settings of the risk-controlled triage.

    Attributes:
        calibration: Calibration method (see ``ethau.calibration.methods``).
        score: Uncertainty score, one of :data:`SCORES`.
        alpha: Target selective risk, in cost units.
        delta: Tolerated probability that the guarantee fails.
        levels: Candidate coverage levels, strictly increasing in ``(0, 1]``.
        procedure: ``"fixed_sequence"`` (default) or ``"bonferroni"``. The fixed
            sequence tests levels in increasing order, starting at the lowest
            level that would be certified on the *calibration* accounts (which
            are independent of the threshold accounts, so the guarantee is
            unaffected; Angelopoulos et al. recommend learning the ordering on
            held-out data). If no level is certified there, it starts at the
            lowest level at which an error-free threshold sample could be
            certified at all (``minimum_accepted(alpha, delta) / n``).
        guarantee: Loss whose selective risk is guaranteed: ``"error"`` (the
            error rate among accepted accounts, ``alpha`` a probability) or
            ``"cost"`` (the mean misclassification cost among accepted accounts,
            ``alpha`` in cost units; needs many more threshold accounts when the
            largest cost is high). Decisions are cost-aware in both cases.
        budget: Largest acceptable share of deferred accounts (review capacity);
            1.0 means unlimited.
    """

    calibration: str = "temperature"
    score: str = "epistemic"
    alpha: float = 0.05
    delta: float = 0.1
    levels: tuple[float, ...] = DEFAULT_LEVELS
    procedure: str = "fixed_sequence"
    budget: float = 1.0
    guarantee: str = "error"

    def __post_init__(self) -> None:
        if self.score not in SCORES:
            raise ValueError(f"unknown score '{self.score}'; choose from {SCORES}")
        levels = np.asarray(self.levels, dtype=np.float64)
        if levels.size == 0 or np.any(np.diff(levels) <= 0) or levels[0] <= 0 or levels[-1] > 1:
            raise ValueError("levels must be strictly increasing within (0, 1]")
        if self.guarantee not in ("error", "cost"):
            raise ValueError(f"unknown guarantee '{self.guarantee}'")
        if not 0.0 < self.budget <= 1.0:
            raise ValueError("budget must be in (0, 1]")
        make_calibrator(self.calibration)  # raises on an unknown method


def _scores(
    name: str, predictions: PredictionSet, probs: np.ndarray, costs: CostModel
) -> np.ndarray:
    """Uncertainty score per account; decomposition terms use the uncalibrated passes."""
    if name == "max_prob":
        return np.asarray(1.0 - probs.max(axis=1))
    if name == "expected_cost":
        return costs.decide(probs)[1]
    return decompose(predictions.probs()).score(name)


def _grid(calib_scores: np.ndarray, levels: Sequence[float] | np.ndarray) -> np.ndarray:
    """Candidate thresholds: distinct quantiles of the calibration-role scores."""
    return np.unique(np.quantile(calib_scores, np.asarray(levels), method="higher"))


def _summary(
    losses: np.ndarray, accepted: np.ndarray, labels: np.ndarray, costs: CostModel
) -> dict[str, Any]:
    n_accepted = int(accepted.sum())
    deferred = {
        name: float((~accepted[labels == index]).mean()) if (labels == index).any() else None
        for index, name in enumerate(costs.class_names)
    }
    return {
        "n": int(len(losses)),
        "coverage": n_accepted / len(losses),
        "selective_risk": float(losses[accepted].mean()) if n_accepted else None,
        "error_rate_accepted": float((losses[accepted] > 0).mean()) if n_accepted else None,
        "total_cost_per_1000": 1000.0 * costs.total_cost(losses, accepted),
        "deferral_rate_per_class": deferred,
    }


def _sequence_start(
    levels: np.ndarray,
    calib_scores: np.ndarray,
    calib_losses: np.ndarray,
    max_loss: float,
    n_thresh: int,
    settings: RiskSettings,
) -> np.ndarray:
    """Levels of the fixed sequence, starting where the calibration accounts certify."""
    on_calib = learn_then_test(
        calib_scores,
        calib_losses,
        _grid(calib_scores, levels),
        alpha=settings.alpha,
        delta=settings.delta,
        max_loss=max_loss,
        procedure="bonferroni",
    )
    if on_calib.any_certified:
        first = float(on_calib.thresholds[np.flatnonzero(on_calib.certified)[0]])
        start = float((calib_scores <= first).mean())
    else:
        start = minimum_accepted(settings.alpha / max_loss, settings.delta) / n_thresh
    kept = levels[levels >= start - 1e-12]
    return kept if kept.size else levels[-1:]


def control_split(
    roles: dict[str, PredictionSet], costs: CostModel, settings: RiskSettings
) -> dict[str, Any]:
    """Run calibration, threshold selection and test evaluation for one split.

    Returns:
        A dictionary with the threshold-selection record (``ltt``), the summary
        of every rule on the test accounts (``rules``) and per-account arrays
        (``test``) for pooling across splits. The test accounts influence
        nothing but the reported outcome.
    """
    calib, thresh, test = roles["calib"], roles["thresh"], roles["test"]
    for item in (calib, thresh, test):
        if item.is_ood.any():
            raise ValueError("risk control needs in-distribution accounts in every role")
        if item.class_names != costs.class_names:
            raise ValueError("the cost model and the predictions have different classes")

    calibrator = make_calibrator(settings.calibration).fit(
        log_mean_probs(calib.probs()), calib.labels
    )
    probs = {
        name: calibrator.predict_proba(log_mean_probs(item.probs())) for name, item in roles.items()
    }
    scores = {
        name: _scores(settings.score, item, probs[name], costs) for name, item in roles.items()
    }
    decisions = {name: costs.decide(probs[name])[0] for name in roles}
    losses = {name: costs.losses(item.labels, decisions[name]) for name, item in roles.items()}

    if settings.guarantee == "error":
        guarded = {name: (losses[name] > 0).astype(np.float64) for name in roles}
        max_loss = 1.0
    else:
        guarded, max_loss = losses, costs.max_cost

    levels = np.asarray(settings.levels, dtype=np.float64)
    if settings.procedure == "fixed_sequence":
        levels = _sequence_start(
            levels, scores["calib"], guarded["calib"], max_loss, thresh.n_accounts, settings
        )
    grid = _grid(scores["calib"], levels)
    result = learn_then_test(
        scores["thresh"],
        guarded["thresh"],
        grid,
        alpha=settings.alpha,
        delta=settings.delta,
        max_loss=max_loss,
        procedure=settings.procedure,
    )
    thresh_coverage = float((scores["thresh"] <= result.threshold).mean())

    candidates = np.append(grid, np.inf)
    totals = [costs.total_cost(losses["thresh"], scores["thresh"] <= theta) for theta in candidates]
    cost_optimal = float(candidates[int(np.argmin(totals))])

    accepted = {
        "accept_all": np.ones(test.n_accounts, dtype=bool),
        "ltt": scores["test"] <= result.threshold,
        "chow": costs.decide(probs["test"])[1] <= costs.review_cost,
        "cost_optimal": scores["test"] <= cost_optimal,
    }
    rules = {
        rule: _summary(losses["test"], mask, test.labels, costs) for rule, mask in accepted.items()
    }
    kept = accepted["ltt"]
    guarded_risk = float(guarded["test"][kept].mean()) if kept.any() else None
    rules["ltt"]["guaranteed_risk"] = guarded_risk
    rules["ltt"]["exceeds_alpha"] = bool(guarded_risk is not None and guarded_risk > settings.alpha)
    return {
        "split": str(test.meta["split"]),
        "calibrator": calibrator.describe(),
        "ltt": {
            "certified": result.any_certified,
            "levels_tested": levels.tolist(),
            "threshold": None if math.isinf(result.threshold) else result.threshold,
            "thresh_coverage": thresh_coverage,
            "budget_respected": 1.0 - thresh_coverage <= settings.budget,
            "grid": result.thresholds.tolist(),
            "p_values": result.p_values.tolist(),
            "p_value_kind": result.p_value_kind,
            "n_accepted": result.n_accepted.tolist(),
        },
        "cost_optimal_threshold": None if math.isinf(cost_optimal) else cost_optimal,
        "rules": rules,
        "test": {
            "labels": test.labels,
            "losses": losses["test"],
            "accepted": accepted,
        },
    }


def risk_control(
    runs_dir: str | Path,
    member: str,
    cost_spec: str,
    review_cost: float,
    settings: RiskSettings,
    splits_glob: str = "*",
) -> dict[str, Any]:
    """Apply :func:`control_split` to every split and pool the test outcomes.

    Returns:
        ``settings``, ``cost`` (matrix and review cost), ``per_split`` records
        (without the per-account arrays) and ``pooled`` summaries of every rule
        over all test accounts, with the number of splits that certified a
        threshold, respected the budget, and exceeded ``alpha`` on their test
        accounts.
    """
    per_split, pooled_parts = [], []
    costs: CostModel | None = None
    experiment = None
    for _, roles in iter_runs(runs_dir, member, splits_glob=splits_glob):
        if costs is None:
            costs = cost_model_from_spec(cost_spec, roles["test"].class_names, review_cost)
            experiment = roles["test"].meta["experiment"]
        record = control_split(roles, costs, settings)
        pooled_parts.append(record.pop("test"))
        per_split.append(record)
    assert costs is not None
    labels = np.concatenate([part["labels"] for part in pooled_parts])
    losses = np.concatenate([part["losses"] for part in pooled_parts])
    pooled = {
        rule: _summary(
            losses, np.concatenate([part["accepted"][rule] for part in pooled_parts]), labels, costs
        )
        for rule in RULES
    }
    pooled["ltt"]["n_splits"] = len(per_split)
    pooled["ltt"]["n_certified"] = sum(record["ltt"]["certified"] for record in per_split)
    pooled["ltt"]["n_budget_respected"] = sum(
        record["ltt"]["budget_respected"] for record in per_split
    )
    pooled["ltt"]["n_exceeding_alpha"] = sum(
        record["rules"]["ltt"]["exceeds_alpha"] for record in per_split
    )
    return {
        "experiment": experiment,
        "member": member,
        "settings": {
            "calibration": settings.calibration,
            "score": settings.score,
            "alpha": settings.alpha,
            "delta": settings.delta,
            "levels": list(settings.levels),
            "procedure": settings.procedure,
            "budget": settings.budget,
            "guarantee": settings.guarantee,
        },
        "cost": {
            "spec": cost_spec,
            "matrix": costs.matrix.tolist(),
            "review_cost": review_cost,
            "class_names": list(costs.class_names),
        },
        "per_split": per_split,
        "pooled": pooled,
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Risk-controlled triage of stored runs.")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--member", default="seed0")
    parser.add_argument("--calibration", default="temperature")
    parser.add_argument("--score", default="epistemic", choices=SCORES)
    parser.add_argument("--cost", default="symmetric", help="'symmetric' or 'missed_<class>_x<k>'")
    parser.add_argument("--review-cost", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument(
        "--procedure", default="fixed_sequence", choices=("fixed_sequence", "bonferroni")
    )
    parser.add_argument("--budget", type=float, default=1.0)
    parser.add_argument("--guarantee", default="error", choices=("error", "cost"))
    parser.add_argument("--splits-glob", default="*", help="e.g. 'kfold_r0_*'")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    settings = RiskSettings(
        calibration=args.calibration,
        score=args.score,
        alpha=args.alpha,
        delta=args.delta,
        procedure=args.procedure,
        budget=args.budget,
        guarantee=args.guarantee,
    )
    report = risk_control(
        args.runs, args.member, args.cost, args.review_cost, settings, splits_glob=args.splits_glob
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, args.out)
    ltt = report["pooled"]["ltt"]
    print(
        f"{report['experiment']}: certified {ltt['n_certified']}/{ltt['n_splits']} splits, "
        f"coverage {ltt['coverage']:.3f}, error rate {ltt['error_rate_accepted']}, "
        f"exceeding alpha in {ltt['n_exceeding_alpha']} splits"
    )
    for rule in RULES:
        row = report["pooled"][rule]
        print(
            f"  {rule:13s} coverage {row['coverage']:.3f}  "
            f"cost/1000 {row['total_cost_per_1000']:.1f}"
        )


if __name__ == "__main__":
    main()

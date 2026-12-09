"""Paper tables and figures, generated only from stored results.

Reads the output tree of :mod:`ethau.pipeline` and writes

``<root>/report/tables/<name>.md`` and ``.tex``   one file pair per table
``<root>/report/figures/<name>.pdf`` and ``.png`` one file pair per figure
``<root>/report/tables/<name>_tabular.tex``      the bare tabular, for papers that set
                                                  their own caption and placement
``<root>/report/numbers.tex``                     every number the paper cites, as
                                                  ``\res{<key>}`` (see ``paper/``)
``<root>/report/summary.md``                      all tables and links to the figures

Sections whose inputs are missing are skipped, so the report can be produced
from a partial run. Numbers are never typed in by hand: every value in the paper
should come from these files.

Tables:

``dataset``         accounts per class, subgraph sizes, leakage of random splits
``main_<protocol>`` per model: mean and standard deviation over repetitions and
                    seeds of macro-F1, accuracy, balanced accuracy, macro-AUROC,
                    NLL, ECE and AUGRC; difference to the reference model with a
                    Wilcoxon signed-rank test (Holm-adjusted over the models)
``mc_ablation``     metrics of one trained model under each set of randomness sources
``calibration``     NLL and ECE of every calibration method per model
``risk``            certified coverage, error rate and total cost per rule
``interventions``   change of the uncertainty components per intervention
``loco``            detection of withheld classes by each uncertainty score
``latency``         single-account latency and batch throughput

Figures: reliability diagram and risk-coverage curves of the reference model,
calibration NLL against calibration-set size, intervention responses, latency.

Command line::

    python -m ethau.report --manifest-root results --reference ethau_static
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ethau.metrics.stats import holm_correction, wilcoxon_signed_rank

__all__ = ["DISPLAY", "Numbers", "build_report", "display"]

_MIN_PAIRS = 6  # below this a two-sided Wilcoxon test cannot reach p < 0.05
_MIN_BIN = 10  # smallest reliability-diagram bin that is drawn


# --------------------------------------------------------------------------- #
# Table output
# --------------------------------------------------------------------------- #


#: Names used in the LaTeX tables and in figure legends (the Markdown keeps identifiers).
DISPLAY: dict[str, str] = {
    "ethau_static": "ETHAU",
    "ethau_no_bayes": "ETHAU, linear head",
    "ethau_no_edge_features": "ETHAU, no edge features",
    "ethau_target_readout": "ETHAU, target readout",
    "mlp_mcdropout": "MLP, own features (MC dropout)",
    "mlp_subgraph_mean": "MLP, subgraph mean",
    "gcn": "GCN",
    "sage": "GraphSAGE",
    "gat": "GAT",
    "gat_mcdropout": "GAT (MC dropout)",
    "ensemble_member": "Ensemble member",
    "deep_ensemble": "Deep ensemble",
    "gbdt_target": "GBDT, own features",
    "gbdt_neighbours": "GBDT, + neighbour features",
    "none": "Uncalibrated",
    "temperature": "Temperature",
    "vector": "Vector",
    "matrix": "Matrix",
    "dirichlet": "Dirichlet (ODIR)",
    "beta": "Beta",
    "histogram": "Histogram binning",
    "isotonic": "Isotonic",
    "ets": "ETS",
    "ensemble_uniform": "Ensemble, uniform weights",
    "ensemble_learned": "Ensemble, cross-fitted weights",
    "ensemble_learned_insample": "Ensemble, in-sample weights",
    "deterministic": "None (deterministic)",
    "hidden": "Hidden dropout",
    "edge": "DropEdge",
    "attention": "Attention dropout",
    "weights": "Weight sampling",
    "attention+edge+hidden": "All three dropout sources",
    "attention+edge+hidden+weights": "All four sources",
    "label_noise": "Label noise",
    "train_size": "Training fraction",
    "feature_noise": "Feature noise",
    "edge_drop": "Edge removal",
    "neighbour_shuffle": "Neighbour shuffle",
    "symmetric": "symmetric",
    "uncalibrated": "Uncalibrated",
    "max_prob": "max. probability",
    "epistemic": "epistemic",
    "aleatoric": "aleatoric",
}
_REFERENCE_SUFFIX = " (reference)"


def display(name: str) -> str:
    """Display name of a model, calibrator, source set or intervention."""
    if name.endswith(_REFERENCE_SUFFIX):
        return display(name[: -len(_REFERENCE_SUFFIX)]) + _REFERENCE_SUFFIX
    if name.startswith("missed_"):  # cost specification missed_<class>_x<k>
        cls, _, factor = name[len("missed_") :].rpartition("_x")
        return f"missed {cls} ×{factor}"
    return DISPLAY.get(name, name)


_LATEX_SYMBOLS = {
    "±": r"$\pm$",
    "×": r"$\times$",
    "→": r"$\to$",
    "≥": r"$\geq$",
    "α": r"$\alpha$",
    "δ": r"$\delta$",
    "Δ": r"$\Delta$",
    "<": r"$<$",
    ">": r"$>$",
}
_DIRECTION = {"+": "increase", "-": "decrease", "0": "no change"}


def _latex_escape(text: str) -> str:
    escaped = re.sub(r"([_%&#$])", r"\\\1", text)
    for symbol, latex in _LATEX_SYMBOLS.items():
        escaped = escaped.replace(symbol, latex)
    return escaped


def _write_table(
    out: Path,
    name: str,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    latex_drop: Sequence[str] = (),
) -> str:
    """Write a table as Markdown and LaTeX; return the Markdown text.

    Columns named in ``latex_drop`` appear in the Markdown only (to keep the
    LaTeX table narrow enough for a printed page).
    """
    markdown = [
        f"### {caption}",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    markdown += ["| " + " | ".join(row) + " |" for row in rows]
    text = "\n".join(markdown) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.md").write_text(text, encoding="utf-8")
    keep = [index for index, header in enumerate(headers) if header not in latex_drop]
    latex_headers = [headers[index] for index in keep]
    latex_rows = [[row[index] for index in keep] for row in rows]
    tabular = [
        f"% Generated by ethau.report: {caption}",
        r"\begin{tabular}{" + "l" + "r" * (len(latex_headers) - 1) + "}",
        r"\toprule",
        " & ".join(_latex_escape(h) for h in latex_headers) + r" \\",
        r"\midrule",
        *(
            " & ".join([_latex_escape(display(row[0])), *(_latex_escape(c) for c in row[1:])])
            + r" \\"
            for row in latex_rows
        ),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (out / f"{name}_tabular.tex").write_text("\n".join(tabular) + "\n", encoding="utf-8")
    latex = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{_latex_escape(caption)}}}",
        rf"\label{{tab:{name}}}",
        *tabular[1:],
        r"\end{table}",
    ]
    (out / f"{name}.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    return text


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "–"
    return f"{value:.{digits}f}"


def _mean_sd(values: Sequence[float], digits: int = 3) -> str:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return "–"
    if array.size == 1:
        return _fmt(float(array[0]), digits)
    return f"{array.mean():.{digits}f} ± {array.std(ddof=1):.{digits}f}"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


class Numbers(dict[str, str]):
    """Formatted numbers cited by the paper, keyed like ``main.grouped.ethau_static.macro_f1``."""

    def put(
        self, key: str, value: Any, digits: int = 3, *, signed: bool = False, scale: float = 1.0
    ) -> None:
        """Store ``value`` (skipped when undefined) with fixed decimals."""
        if value is None:
            return
        if isinstance(value, str):
            self[key] = value
            return
        number = float(value) * scale
        if not np.isfinite(number):
            return
        self[key] = f"{number:+.{digits}f}" if signed else f"{number:.{digits}f}"

    def put_p(self, key: str, p_value: float) -> None:
        """Store a p-value the way papers print it."""
        self[key] = "<0.001" if p_value < 0.001 else f"{p_value:.3f}"

    def to_latex(self, source: Path) -> str:
        lines = [
            f"% Generated by ethau.report from {source}. Do not edit: rerun the report.",
            "% Use in LaTeX as \\res{<key>} (paper/preamble.tex).",
        ]
        for key in sorted(self):
            if re.search(r"[\\{}%#\s]", key):
                raise ValueError(f"invalid number key '{key}'")
            value = _latex_escape(self[key])
            lines.append(rf"\expandafter\def\csname ethau@res@{key}\endcsname{{{value}}}")
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #


def _dataset(root: Path, tables: Path, numbers: Numbers) -> str | None:
    path = root / "data" / "report.json"
    if not path.exists():
        return None
    report = _load(path)
    per_class = report["dataset"]["per_class"]
    rows = [
        [name, f"{row['accounts']:,}", _fmt(row["mean_nodes"], 1), _fmt(row["mean_edges"], 1)]
        for name, row in per_class.items()
    ]
    total = report["dataset"]
    rows.append(["total", f"{total['n_accounts']:,}", "", ""])
    text = _write_table(
        tables,
        "dataset",
        "Labelled accounts and their subgraphs",
        ["Class", "Accounts", "Mean nodes", "Mean edges"],
        rows,
    )
    random = report["protocols"]["random"]["test_accounts_leaking_per_split"]
    overlap = report["overlap"]
    numbers.put("data.n_accounts", f"{total['n_accounts']:,}")
    numbers.put("data.n_inside", str(overlap["n_accounts_inside_other_graphs"]))
    numbers.put("data.n_groups", f"{overlap['n_groups']:,}")
    numbers.put("data.leak_share_random", random["mean_share"], 1, scale=100)
    numbers.put("data.leak_accounts_random", random["mean"], 0)
    grouped = report["protocols"]["grouped"]["test_accounts_leaking_per_split"]
    numbers.put("data.leak_share_grouped", grouped["mean_share"], 1, scale=100)
    for name, row in per_class.items():
        numbers.put(f"data.class.{name}", f"{row['accounts']:,}")
    text += (
        f"\n{overlap['n_accounts_inside_other_graphs']} of {overlap['n_accounts']} labelled "
        "accounts occur inside another labelled account's subgraph. Under random splits "
        f"{100 * random['mean_share']:.1f} % of the test accounts are visible to the fitting "
        "roles on average; grouped splits remove this.\n"
    )
    return text


METRIC_KEYS = (
    "macro_f1",
    "accuracy",
    "balanced_accuracy",
    "macro_auroc",
    "nll",
    "ece",
    "augrc_max_prob",
    "augrc_epistemic",
)


def _metric_row(metrics: dict[str, Any]) -> dict[str, float]:
    c, cal, scores = metrics["classification"], metrics["calibration"], metrics["scores"]
    stochastic = metrics["uncertainty"]["mean_epistemic"] > 0
    return {
        "macro_f1": c["macro_f1"],
        "accuracy": c["accuracy"],
        "balanced_accuracy": c["balanced_accuracy"],
        "macro_auroc": c.get("macro_auroc", float("nan")),
        "nll": cal["nll"],
        "ece": cal["ece"],
        "augrc_max_prob": scores["max_prob"]["augrc"],
        "augrc_epistemic": scores["epistemic"]["augrc"] if stochastic else float("nan"),
    }


def _main_tables(root: Path, tables: Path, reference: str, numbers: Numbers) -> str | None:
    base = root / "metrics"
    if not base.is_dir():
        return None
    texts = []
    protocols = sorted(
        {
            path.parent.name
            for path in base.glob("*/*/r*_*.json")
            if path.parent.parent.name != "mc_ablation"
        }
    )
    for protocol in protocols:
        runs: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
        for path in sorted(base.glob(f"*/{protocol}/r*_*.json")):
            model = path.parent.parent.name
            if model == "mc_ablation":
                continue
            repeat, member = path.stem.split("_", 1)
            runs.setdefault(model, {})[(repeat, member)] = _metric_row(_load(path))
        if not runs:
            continue
        tests: dict[str, dict[str, Any]] = {}
        ref = runs.get(reference, {})
        for model, by_run in runs.items():
            if model == reference or not ref:
                continue
            keys = sorted(set(by_run) & set(ref))
            if len(keys) >= _MIN_PAIRS:
                a, b = [by_run[k]["macro_f1"] for k in keys], [ref[k]["macro_f1"] for k in keys]
            else:  # different members (e.g. an ensemble): pair repetition means
                reps = sorted({k[0] for k in by_run} & {k[0] for k in ref})
                a = [np.mean([v["macro_f1"] for k, v in by_run.items() if k[0] == r]) for r in reps]
                b = [np.mean([v["macro_f1"] for k, v in ref.items() if k[0] == r]) for r in reps]
            if len(a) >= 2:
                tests[model] = {
                    **wilcoxon_signed_rank(a, b),
                    "difference": float(np.mean(a) - np.mean(b)),
                }
        adjusted = (
            dict(zip(tests, holm_correction([t["p_value"] for t in tests.values()]), strict=True))
            if tests
            else {}
        )
        headers = [
            "Model",
            "Runs",
            "Macro-F1",
            "Accuracy",
            "Bal. acc.",
            "AUROC",
            "NLL",
            "ECE",
            "AUGRC×100 (max-prob)",
            "AUGRC×100 (epistemic)",
            f"ΔF1 vs {display(reference)}",
            "p (Holm)",
        ]
        rows = []
        order = sorted(runs, key=lambda m: -np.mean([v["macro_f1"] for v in runs[m].values()]))
        for model in order:
            values = list(runs[model].values())

            def column(
                key: str, scale: float = 1.0, values: list[dict[str, float]] = values
            ) -> str:
                data = [v[key] * scale for v in values if np.isfinite(v[key])]
                return _mean_sd(data) if data else "–"

            test = tests.get(model)
            prefix = f"main.{protocol}.{model}"
            numbers.put(f"{prefix}.runs", str(len(values)))
            for key in METRIC_KEYS:
                scale, digits = (100.0, 2) if key.startswith("augrc") else (1.0, 3)
                data = [v[key] * scale for v in values if np.isfinite(v[key])]
                if data:
                    numbers.put(f"{prefix}.{key}", float(np.mean(data)), digits)
                if len(data) > 1:
                    numbers.put(f"{prefix}.{key}_sd", float(np.std(data, ddof=1)), digits)
            if test is not None:
                numbers.put(f"{prefix}.delta", test["difference"], 3, signed=True)
                numbers.put(f"{prefix}.delta_pts", test["difference"], 1, signed=True, scale=100)
                numbers.put_p(f"{prefix}.p", adjusted[model])
                numbers.put(f"{prefix}.npairs", str(int(test["n_pairs"])))
            rows.append(
                [
                    model + (" (reference)" if model == reference else ""),
                    str(len(values)),
                    column("macro_f1"),
                    column("accuracy"),
                    column("balanced_accuracy"),
                    column("macro_auroc"),
                    column("nll"),
                    column("ece"),
                    column("augrc_max_prob", 100),
                    column("augrc_epistemic", 100),
                    "–" if test is None else f"{test['difference']:+.3f}",
                    "–"
                    if test is None
                    else _fmt(adjusted[model], 4) + (f" (n={int(test['n_pairs'])})"),
                ]
            )
        caption = f"Test results, {protocol} splits: mean ± s.d. over repetitions and seeds"
        texts.append(
            _write_table(tables, f"main_{protocol}", caption, headers, rows, ("Runs", "Accuracy"))
        )
    return "\n".join(texts) if texts else None


def _mc_ablation(root: Path, tables: Path, numbers: Numbers) -> str | None:
    from ethau.reinfer import ABLATION_SOURCE_SETS, source_tag

    order = {source_tag(sources): index for index, sources in enumerate(ABLATION_SOURCE_SETS)}
    files = sorted(
        (root / "metrics" / "mc_ablation").glob("*/*.json"),
        key=lambda path: (path.parent.name, order.get(path.stem, len(order)), path.stem),
    )
    if not files:
        return None
    rows = []
    for path in files:
        m = _load(path)
        epistemic = m["scores"]["epistemic"]
        key = f"mcab.{path.stem}"
        numbers.put(f"{key}.macro_f1", m["classification"]["macro_f1"])
        numbers.put(f"{key}.nll", m["calibration"]["nll"])
        numbers.put(f"{key}.ece", m["calibration"]["ece"])
        numbers.put(f"{key}.mean_epistemic", m["uncertainty"]["mean_epistemic"], 4)
        numbers.put(f"{key}.augrc", epistemic["augrc"], 2, scale=100)
        numbers.put(f"{key}.error_auroc", epistemic["failure_detection"]["auroc"])
        numbers.put(f"{key}.spearman", m["uncertainty"]["spearman_aleatoric_epistemic"], 2)
        rows.append(
            [
                path.stem,
                _fmt(m["classification"]["macro_f1"]),
                _fmt(m["calibration"]["nll"]),
                _fmt(m["calibration"]["ece"]),
                _fmt(m["uncertainty"]["mean_epistemic"], 4),
                _fmt(epistemic["augrc"] * 100, 2),
                _fmt(epistemic["failure_detection"]["auroc"]),
                _fmt(m["uncertainty"]["spearman_aleatoric_epistemic"], 2),
            ]
        )
    headers = [
        "Sources at inference",
        "Macro-F1",
        "NLL",
        "ECE",
        "Mean epistemic",
        "AUGRC×100",
        "Error AUROC",
        "Spearman(AU, EU)",
    ]
    return _write_table(
        tables,
        "mc_ablation",
        "Same trained weights, different sources of randomness at inference",
        headers,
        rows,
    )


def _calibration(
    root: Path, tables: Path, figures: Path, numbers: Numbers, reference: str
) -> str | None:
    files = sorted((root / "calibration").glob("*.json"))
    if not files:
        return None
    from ethau.calibration.methods import CALIBRATORS

    studies = {path.stem: _load(path) for path in files}
    listed = next(iter(studies.values()))["methods"]
    methods = [m for m in CALIBRATORS if m in listed] + sorted(set(listed) - set(CALIBRATORS))
    for stem, study in studies.items():
        model, _, protocol = stem.rpartition("_")
        for method, by_fraction in study["methods"].items():
            for fraction, row in by_fraction.items():
                key = f"cal.{model}.{protocol}.{method}"
                numbers.put(f"{key}.f{fraction}.nll", row["nll"])
                numbers.put(f"{key}.f{fraction}.ece", row["ece"])
                if fraction == f"{max(study['fractions']):g}":
                    numbers.put(f"{key}.nll", row["nll"])
                    numbers.put(f"{key}.ece", row["ece"])
    headers = [
        "Method",
        *(f"{display(stem.rpartition('_')[0])} NLL / ECE" for stem in studies),
    ]
    rows = []
    for method in methods:
        cells = [method]
        for study in studies.values():
            top = f"{max(study['fractions']):g}"
            row = study["methods"].get(method, {}).get(top)
            if row is None:
                cells.append("–")
                continue
            diff = row.get("nll_minus_temperature")
            mark = "*" if diff and (diff["lower"] > 0 or diff["upper"] < 0) else ""
            cells.append(f"{row['nll']:.3f}{mark} / {row['ece']:.3f}")
        rows.append(cells)
    text = _write_table(
        tables,
        "calibration",
        "Calibration methods fitted on the calibration accounts "
        "(* NLL differs from temperature scaling, 95 % paired bootstrap)",
        headers,
        rows,
    )

    plt = _pyplot()
    # The figure shows the reference model (grouped protocol first), else the first study.
    preferred = [f"{reference}_grouped", *(s for s in studies if s.startswith(f"{reference}_"))]
    shown = next((stem for stem in preferred if stem in studies), next(iter(studies)))
    first = studies[shown]
    if plt is not None and len(first["fractions"]) > 1:
        figure, axes = plt.subplots(figsize=(4.2, 3.2))
        fractions = [f"{f:g}" for f in first["fractions"]]
        for method in (
            "temperature",
            "vector",
            "matrix",
            "dirichlet",
            "isotonic",
            "ensemble_uniform",
            "ensemble_learned",
        ):
            if method in first["methods"]:
                axes.plot(
                    [float(f) for f in fractions],
                    [first["methods"][method][f]["nll"] for f in fractions],
                    marker="o",
                    label=display(method),
                )
        axes.set_xlabel("Fraction of calibration accounts used")
        axes.set_ylabel("Test NLL")
        axes.set_title(display(shown.rpartition("_")[0]), fontsize=9)
        axes.legend(fontsize=6)
        _save(figure, figures, "calibration_fraction", plt)
        text += (
            "\n![Calibration NLL against calibration-set size](figures/calibration_fraction.png)\n"
        )
    return text


def _risk(root: Path, tables: Path, numbers: Numbers) -> str | None:
    files = sorted((root / "risk").glob("*/*/*.json"))
    if not files:
        return None
    rows = []
    exceed, folds = 0, 0
    for path in files:
        r = _load(path)
        pooled, ltt, settings = r["pooled"], r["pooled"]["ltt"], r["settings"]
        key = (
            f"risk.{path.parent.parent.name}.{settings['calibration']}."
            f"{r['cost']['spec']}.{settings['alpha']:g}"
        )
        numbers.put(f"{key}.certified", f"{ltt['n_certified']}/{ltt['n_splits']}")
        numbers.put(f"{key}.coverage", ltt["coverage"])
        numbers.put(f"{key}.coverage_pct", ltt["coverage"], 1, scale=100)
        # Undefined when no fold accepts any account: print a dash, not a missing key.
        error = ltt["error_rate_accepted"]
        numbers.put(f"{key}.error", "–" if error is None else error)
        numbers.put(f"{key}.exceed", str(ltt["n_exceeding_alpha"]))
        budget = f"{ltt['n_budget_respected']}/{ltt['n_splits']}"
        numbers.put(f"{key}.budget", budget)
        for rule in ("accept_all", "chow", "cost_optimal"):
            numbers.put(f"{key}.cost.{rule}", pooled[rule]["total_cost_per_1000"], 0)
        numbers.put(f"{key}.cost.ltt", ltt["total_cost_per_1000"], 0)
        exceed += int(ltt["n_exceeding_alpha"])
        folds += int(ltt["n_splits"])
        rows.append(
            [
                path.parent.parent.name,
                display(settings["calibration"]),
                display(r["cost"]["spec"]),
                _fmt(settings["alpha"], 2),
                f"{ltt['n_certified']}/{ltt['n_splits']}",
                _fmt(ltt["coverage"]),
                _fmt(ltt["error_rate_accepted"]),
                str(ltt["n_exceeding_alpha"]),
                budget,
                _fmt(pooled["accept_all"]["total_cost_per_1000"], 0),
                _fmt(ltt["total_cost_per_1000"], 0),
                _fmt(pooled["chow"]["total_cost_per_1000"], 0),
                _fmt(pooled["cost_optimal"]["total_cost_per_1000"], 0),
            ]
        )
    numbers.put("risk.all.exceed", str(exceed))
    numbers.put("risk.all.folds", str(folds))
    headers = [
        "Model",
        "Calibration",
        "Cost",
        "α",
        "Certified",
        "Coverage",
        "Error rate (accepted)",
        "Splits > α",
        "Within budget",
        "Cost/1000 accept-all",
        "LTT",
        "Chow",
        "Cost-optimal",
    ]
    text = _write_table(
        tables,
        "risk",
        "Risk-controlled triage on the test accounts (Learn-then-Test, δ = 0.1)",
        headers,
        rows,
    )
    # The paper prints the temperature-scaled settings; the full table is in the report.
    paper_rows = [row for row in rows if row[1] == display("temperature")]
    if paper_rows:
        _write_table(
            tables,
            "risk_paper",
            "Risk-controlled triage, temperature scaling (paper table)",
            headers,
            paper_rows,
            ("Calibration",),
        )
    return text


def _interventions(
    root: Path, tables: Path, figures: Path, numbers: Numbers, stamp: str | None = None
) -> str | None:
    base = root / "interventions"
    graded = {path.stem: _load(path) for path in sorted(base.glob("*.json")) if path.stem != "loco"}
    texts = []
    if graded:
        rows = []
        for kind, summary in graded.items():
            for component, verdict in summary["agreement_at_largest_level"].items():
                for field in ("expected", "observed"):
                    numbers.put(
                        f"iv.{kind}.agree.{component}.{field}",
                        _DIRECTION.get(verdict[field], verdict[field]),
                    )
                numbers.put(
                    f"iv.{kind}.agree.{component}.agrees", "yes" if verdict["agrees"] else "no"
                )
            for tag, level in summary["levels"].items():
                numbers.put(f"iv.{kind}.{tag}.f1", level["macro_f1"])
                numbers.put(f"iv.{kind}.{tag}.mean_aleatoric", level["mean_aleatoric"], 4)
                numbers.put(f"iv.{kind}.{tag}.mean_epistemic", level["mean_epistemic"], 4)
                if tag == summary["reference"]:
                    continue
                for short, component in (("dau", "aleatoric"), ("deu", "epistemic")):
                    change = level[f"change_{component}"]
                    for suffix, field in (("", "difference"), ("_lo", "lower"), ("_hi", "upper")):
                        numbers.put(
                            f"iv.{kind}.{tag}.{short}{suffix}", change[field], 4, signed=True
                        )

                def change(component: str, level: dict[str, Any] = level) -> str:
                    c = level[f"change_{component}"]
                    return f"{c['difference']:+.4f} [{c['lower']:+.4f}, {c['upper']:+.4f}]"

                agreement = summary["agreement_at_largest_level"]
                rows.append(
                    [
                        display(kind),
                        tag,
                        _fmt(level["macro_f1"]),
                        change("aleatoric"),
                        change("epistemic"),
                        " ".join(
                            f"{c[0].upper()}:{v['expected']}→{v['observed']}"
                            for c, v in agreement.items()
                        )
                        if tag == list(summary["levels"])[-1]
                        else "",
                    ]
                )
        headers = [
            "Intervention",
            "Level",
            "Macro-F1",
            "Δ aleatoric [95% CI]",
            "Δ epistemic [95% CI]",
            "Expected → observed",
        ]
        texts.append(
            _write_table(
                tables,
                "interventions",
                "Response of the uncertainty components to interventions (vs. the reference level)",
                headers,
                rows,
            )
        )
        # The paper prints the largest level of each intervention; the full table is above.
        last = [row for row in rows if row[-1]]
        if last:
            _write_table(
                tables,
                "interventions_paper",
                "Response of the uncertainty components at the largest level of each intervention",
                headers,
                last,
            )
        plt = _pyplot()
        if plt is not None:
            figure = plot_interventions(plt, graded, stamp=stamp)
            _save_figure(figure, figures, "interventions", plt)
            texts.append("![Intervention responses](figures/interventions.png)\n")
    loco_path = base / "loco.json"
    if loco_path.exists():
        loco = _load(loco_path)
        for name, row in loco["classes"].items():
            numbers.put(f"loco.{name}.n", str(row["n_unknown"]))
            numbers.put(f"loco.{name}.f1", row["macro_f1_known"])
            for score, detection in row["detection"].items():
                numbers.put(f"loco.{name}.auroc.{score}", detection["auroc"])
        rows = [
            [
                name,
                str(row["n_unknown"]),
                _fmt(row["macro_f1_known"]),
                *(
                    _fmt(row["detection"][score]["auroc"])
                    for score in ("epistemic", "aleatoric", "total", "max_prob")
                ),
            ]
            for name, row in loco["classes"].items()
        ]
        headers = [
            "Withheld class",
            "Accounts",
            "Macro-F1 (known)",
            "AUROC epistemic",
            "AUROC aleatoric",
            "AUROC total",
            "AUROC max-prob",
        ]
        texts.append(
            _write_table(
                tables,
                "loco",
                "Detection of a class never seen in training (mean over splits)",
                headers,
                rows,
            )
        )
    return "\n".join(texts) if texts else None


def _latency(root: Path, tables: Path, figures: Path, numbers: Numbers) -> str | None:
    files = sorted((root / "latency").glob("*.json"))
    if not files:
        return None
    rows, curves = [], {}
    for path in files:
        r = _load(path)
        passes = sorted(r["latency"], key=int)
        curves[path.stem] = [(int(s), r["latency"][s]["total"]["median_ms"]) for s in passes]
        for s in passes:
            row = r["latency"][s]
            key = f"lat.{path.stem}.{s}"
            numbers.put(f"{key}.prep", row["preparation"]["median_ms"], 1)
            numbers.put(f"{key}.inference", row["inference"]["median_ms"], 1)
            numbers.put(f"{key}.total", row["total"]["median_ms"], 1)
            numbers.put(f"{key}.p95", row["total"]["p95_ms"], 1)
            numbers.put(f"{key}.throughput", r["throughput"][s]["accounts_per_second"], 0)
            rows.append(
                [
                    path.stem,
                    s,
                    _fmt(row["preparation"]["median_ms"], 1),
                    _fmt(row["inference"]["median_ms"], 1),
                    _fmt(row["total"]["median_ms"], 1),
                    _fmt(row["total"]["p95_ms"], 1),
                    _fmt(r["throughput"][s]["accounts_per_second"], 0),
                ]
            )
    environment = _load(files[0])["environment"]
    numbers.put("lat.env.device", str(environment["device"]))
    numbers.put("lat.env.processor", str(environment["processor"]))
    numbers.put("lat.env.threads", str(environment["torch_threads"]))
    caption = (
        f"Latency per account and batch throughput ({environment['device']}, "
        f"{environment['processor']}, {environment['torch_threads']} "
        f"thread{'' if environment['torch_threads'] == 1 else 's'}); "
        "subgraph retrieval excluded"
    )
    headers = [
        "Model",
        "Passes",
        "Prep. ms",
        "Inference ms",
        "Total ms (median)",
        "Total ms (p95)",
        "Accounts/s (batch)",
    ]
    text = _write_table(tables, "latency", caption, headers, rows)
    plt = _pyplot()
    if plt is not None:
        figure, axes = plt.subplots(figsize=(4.0, 3.0))
        for model, points in curves.items():
            axes.plot(*zip(*points, strict=True), marker="o", label=display(model))
        axes.set_xlabel("Stochastic passes S")
        axes.set_ylabel("Median latency per account (ms)")
        axes.legend(fontsize=7)
        _save(figure, figures, "latency", plt)
        text += "\n![Latency](figures/latency.png)\n"
    return text


# Style of the reliability / risk-coverage figure (Fig. "fig:reliability" of the paper).
# STIX fonts are metrically compatible with the Times family of IEEEtran; sizes are in
# points at the printed width (7.16 in, the text width of a two-column IEEE page).
_FIG_WIDTH_IN = 7.16
_FIG_STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#191919",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
}
#: Calibrations (left panel) and uncertainty scores (right panel): colour, marker, line.
#: Validated categorical slots; every series also has its own marker and line style, so
#: the figure stays readable in greyscale print and for colour-vision deficiencies.
_CAL_STYLE: dict[str, tuple[str, str, Any]] = {
    "uncalibrated": ("#6b6b6b", "o", (0, (4, 2))),
    "temperature": ("#257de0", "s", "-"),
    "ensemble_learned": ("#00b894", "^", (0, (6, 1.5, 1.5, 1.5))),
}
_CAL_SHORT = {
    "uncalibrated": "Uncalibrated",
    "temperature": "Temperature scaling",
    "ensemble_learned": "Ensemble, cross-fitted",
}
_SCORE_STYLE: dict[str, tuple[str, Any, str]] = {
    "epistemic": ("#f47230", "-", r"Epistemic $U_{\mathrm{e}}$"),
    "aleatoric": ("#6a4ce2", (0, (5, 1.8)), r"Aleatoric $U_{\mathrm{a}}$"),
    "max_prob": ("#008a17", (0, (1.2, 1.2)), r"Softmax $1-\mathrm{max}_k\,\tilde{p}_k$"),
}
_RELIABILITY_BINS = 15  # same equal-width bins as the reported ECE
_MIN_ACCEPTED = 50  # risk-coverage curves start at this many accepted accounts


def _wilson(successes: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[Any, Any]:
    """Wilson score interval of a binomial proportion (vectorised)."""
    n = np.maximum(n, 1)
    phat = successes / n
    centre = (phat + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def plot_reliability_risk(
    plt: Any,
    reliability: dict[str, tuple[np.ndarray, np.ndarray]],
    correct: np.ndarray,
    scores: dict[str, np.ndarray],
    n_classes: int,
    ltt: dict[str, Any] | None = None,
    stamp: str | None = None,
) -> Any:
    """Draw the two-panel reliability / risk-coverage figure and return it.

    Args:
        reliability: For each calibration (keys of :data:`_CAL_STYLE`), the top-label
            confidence and whether the top label is correct, pooled over the test folds.
            Binning and ECE follow
            :func:`ethau.metrics.calibration.expected_calibration_error`.
        correct: Whether the label used for triage is correct, shape ``[N]``
            (defines the losses of the risk-coverage panel).
        scores: Uncertainty score per account (keys of :data:`_SCORE_STYLE`);
            larger means less reliable.
        n_classes: Number of classes (sets the lower bound ``1/K`` of confidence).
        ltt: Optional pooled operating point of the Learn-then-Test rule, with keys
            ``coverage``, ``error``, ``alpha`` and ``certified`` (e.g. ``"5/5"``).
        stamp: Optional text printed in the top-right corner (used for previews).
    """
    from matplotlib.gridspec import GridSpec
    from matplotlib.ticker import MultipleLocator

    from ethau.metrics.calibration import _bin_statistics
    from ethau.metrics.selective import augrc, risk_coverage_curve

    correct = np.asarray(correct, dtype=bool)
    losses = (~correct).astype(np.float64)
    n = len(losses)
    with plt.rc_context(_FIG_STYLE):
        figure = plt.figure(figsize=(_FIG_WIDTH_IN, 2.62))
        grid = GridSpec(
            2,
            2,
            figure=figure,
            height_ratios=[3.1, 1.0],
            width_ratios=[1, 1.08],
            left=0.068,
            right=0.985,
            bottom=0.155,
            top=0.89,
            hspace=0.12,
            wspace=0.24,
        )
        rel = figure.add_subplot(grid[0, 0])
        hist = figure.add_subplot(grid[1, 0], sharex=rel)
        risk = figure.add_subplot(grid[:, 1])

        # ---- (a) reliability diagram ------------------------------------------------
        low = 1.0 / n_classes
        edges = np.linspace(0.0, 1.0, _RELIABILITY_BINS + 1)
        rel.fill_between([low, 1], [low, 1], [1, 1], color="#f4f6f8", zorder=0, lw=0)
        rel.plot([low, 1], [low, 1], color="#191919", lw=0.7, zorder=1)
        rel.text(
            low + 0.02,
            0.955,
            "under-confident",
            fontsize=7,
            style="italic",
            color="#666666",
            ha="left",
            va="center",
        )
        rel.text(
            0.985,
            0.60,
            "over-confident",
            fontsize=7,
            style="italic",
            color="#666666",
            ha="right",
            va="center",
        )
        offsets = dict(zip(_CAL_STYLE, (-0.006, 0.0, 0.006), strict=True))
        for name, (colour, marker, line) in _CAL_STYLE.items():
            if name not in reliability:
                continue
            conf = np.asarray(reliability[name][0], dtype=np.float64)
            hit = np.asarray(reliability[name][1], dtype=np.float64)
            counts, bin_conf, bin_acc = _bin_statistics(conf, hit, _RELIABILITY_BINS, "equal_width")
            filled = counts > 0
            ece = float((counts[filled] / counts.sum() * np.abs(bin_acc - bin_conf)[filled]).sum())
            keep = counts >= _MIN_BIN
            mean_conf, accuracy = bin_conf[keep], bin_acc[keep]
            lower, upper = _wilson(accuracy * counts[keep], counts[keep])
            x = mean_conf + offsets[name]
            rel.errorbar(
                x,
                accuracy,
                yerr=[accuracy - lower, upper - accuracy],
                fmt="none",
                ecolor=colour,
                elinewidth=0.5,
                capsize=1.6,
                capthick=0.6,
                alpha=0.6,
                zorder=2,
            )
            rel.plot(
                x,
                accuracy,
                color=colour,
                lw=1.1,
                ls=line,
                marker=marker,
                ms=3.6,
                mfc=colour,
                mec="white",
                mew=0.5,
                zorder=3,
                label=f"{_CAL_SHORT[name]}: {ece:.3f}",
            )
            if name in ("uncalibrated", "temperature"):
                centres = (edges[:-1] + edges[1:]) / 2
                hist.bar(
                    centres + (-0.0105 if name == "uncalibrated" else 0.0105),
                    counts,
                    width=0.021,
                    color=colour,
                    alpha=0.9 if name == "temperature" else 0.55,
                    lw=0,
                    label=display(name),
                    zorder=2,
                )
        rel.set_xlim(low - 0.01, 1.005)
        rel.set_ylim(low - 0.01, 1.005)
        rel.set_ylabel("Accuracy")
        rel.xaxis.set_major_locator(MultipleLocator(0.25))
        rel.yaxis.set_major_locator(MultipleLocator(0.25))
        rel.xaxis.set_minor_locator(MultipleLocator(0.05))
        rel.yaxis.set_minor_locator(MultipleLocator(0.05))
        rel.grid(True, which="major", color="#e6e6e6", lw=0.5, zorder=0)
        rel.tick_params(labelbottom=False)
        rel.legend(
            loc="lower right",
            handlelength=2.2,
            borderaxespad=0.25,
            labelspacing=0.3,
            title="ECE (15 bins)",
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.92,
            title_fontsize=7,
            alignment="left",
        )
        rel.set_title(
            r"(a) Reliability of top-label confidence (95% Wilson intervals)", loc="left", pad=4
        )
        hist.set_yscale("log")
        hist.set_ylim(1, n * 1.6)
        hist.set_ylabel("Accounts")
        hist.set_xlabel(r"Top-label confidence $\mathrm{max}_k\,\tilde{p}_{v,k}$")
        hist.grid(True, axis="y", which="major", color="#e6e6e6", lw=0.5, zorder=0)
        hist.axvline(low, color="#999999", lw=0.5, ls=":")
        hist.text(low + 0.008, n * 0.55, r"$1/K$", fontsize=7, color="#666666", va="top")
        hist.legend(
            loc="upper left",
            bbox_to_anchor=(0.11, 1.06),
            ncol=2,
            handlelength=1.0,
            columnspacing=1.0,
            fontsize=6.5,
        )

        # ---- (b) risk-coverage ------------------------------------------------------
        base = float(losses.mean())
        coverage = np.arange(1, n + 1) / n
        oracle = np.cumsum(np.sort(losses)) / np.arange(1, n + 1)
        oracle_augrc = 100 * float(np.mean(np.cumsum(np.sort(losses)) / n))
        risk.axhline(base, color="#999999", lw=0.7, ls=(0, (1, 2)), zorder=1)
        risk.plot(
            coverage,
            oracle,
            color="#191919",
            lw=0.8,
            ls=(0, (3, 1.5)),
            zorder=2,
            label=f"Oracle ranking, AUGRC {oracle_augrc:.2f}",
        )
        for name, (colour, line, label) in _SCORE_STYLE.items():
            if name not in scores:
                continue
            curve = risk_coverage_curve(losses, scores[name])
            shown = slice(_MIN_ACCEPTED - 1, None)  # noisy below 50 accepted accounts
            risk.plot(
                curve["coverage"][shown],
                curve["selective_risk"][shown],
                color=colour,
                ls=line,
                lw=1.25 if name == "epistemic" else 1.0,
                zorder=4 if name == "epistemic" else 3,
                label=f"{label}, AUGRC {100 * augrc(losses, scores[name]):.2f}",
            )
        risk.text(
            0.015,
            base + 0.0018,
            f"random ranking ({base:.3f})",
            fontsize=6.5,
            color="#666666",
            va="bottom",
        )
        top = max(0.05, 1.75 * base)  # room above the curves for the legend
        if ltt is not None:
            alpha = float(ltt["alpha"])
            top = max(top, alpha * 1.6)
            risk.axhline(alpha, color="#c0392b", lw=0.7, ls=(0, (5, 2)), zorder=1)
            risk.text(
                0.985,
                alpha + 0.0018,
                rf"target $\alpha={alpha:g}$",
                fontsize=6.5,
                color="#c0392b",
                ha="right",
                va="bottom",
            )
            cx, cy = float(ltt["coverage"]), float(ltt["error"])
            risk.plot([cx, cx], [0, cy], color="#191919", lw=0.5, ls=":", zorder=4)
            risk.plot(
                cx, cy, marker="*", ms=9, mfc="#191919", mec="white", mew=0.6, zorder=6, ls="none"
            )
            risk.annotate(
                "Learn-then-Test, "
                + rf"$\delta={float(ltt.get('delta', 0.1)):g}$"
                + "\n"
                + f"coverage {cx:.3f}, error {cy:.3f}\n"
                + f"certified on {ltt['certified']} folds",
                xy=(cx, cy),
                xytext=(0.40, 0.66 * base),
                fontsize=6.5,
                ha="left",
                va="bottom",
                color="#191919",
                bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none"},
                arrowprops=dict(
                    arrowstyle="-",
                    lw=0.5,
                    color="#191919",
                    shrinkA=0,
                    shrinkB=4,
                    connectionstyle="arc3,rad=-0.15",
                ),
                zorder=7,
            )
        risk.set_xlim(0, 1.0)
        risk.set_ylim(0, top)
        risk.set_xlabel("Coverage (share of accounts labelled automatically)")
        risk.set_ylabel("Error rate among accepted accounts")
        risk.xaxis.set_major_locator(MultipleLocator(0.2))
        risk.xaxis.set_minor_locator(MultipleLocator(0.05))
        step = 0.02 if top <= 0.18 else 0.05
        risk.yaxis.set_major_locator(MultipleLocator(step))
        risk.yaxis.set_minor_locator(MultipleLocator(step / 2))
        risk.grid(True, which="major", color="#e6e6e6", lw=0.5, zorder=0)
        risk.legend(loc="upper left", handlelength=2.4, labelspacing=0.3, borderaxespad=0.3)
        risk.set_title(
            r"(b) Risk–coverage (legend: AUGRC$\times$100, lower is better)",
            loc="left",
            pad=4,
        )
        if stamp:
            figure.text(
                0.985,
                0.995,
                stamp,
                ha="right",
                va="top",
                fontsize=7,
                color="#b03030",
                weight="bold",
            )
    return figure


# --------------------------------------------------------------------------- #
# Leakage figure (grouped vs random splits) and intervention figure
# --------------------------------------------------------------------------- #

_PROTOCOL_STYLE = {  # protocol: colour, marker, legend label
    "grouped": ("#257de0", "o", "Grouped splits (leakage-controlled)"),
    "random": ("#f47230", "D", "Random splits (leakage present)"),
}
_FAMILIES = (
    (
        "ETHAU and ablations",
        ("ethau_static", "ethau_no_bayes", "ethau_no_edge_features", "ethau_target_readout"),
    ),
    (
        "Graph networks and ensembles",
        ("gat", "gat_mcdropout", "sage", "gcn", "ensemble_member", "deep_ensemble"),
    ),
    (
        "No learned message passing",
        ("gbdt_neighbours", "gbdt_target", "mlp_mcdropout", "mlp_subgraph_mean"),
    ),
)
#: Components of the intervention figure (colours shared with the risk-coverage panel).
_COMPONENT_STYLE = {
    "aleatoric": ("#6a4ce2", "s", r"$\Delta U_{\mathrm{a}}$ (aleatoric)"),
    "epistemic": ("#f47230", "o", r"$\Delta U_{\mathrm{e}}$ (epistemic)"),
}
_INTERVENTION_ORDER = (
    "label_noise",
    "train_size",
    "feature_noise",
    "edge_drop",
    "neighbour_shuffle",
)
_INTERVENTION_AXIS = {
    "label_noise": "share of training labels flipped",
    "train_size": "fraction of the training role",
    "feature_noise": r"log-normal noise scale $\sigma$",
    "edge_drop": "share of edges removed",
    "neighbour_shuffle": "share of neighbours replaced",
}
_ARROW = {"+": "↑", "-": "↓", "0": "0"}
_GOOD, _BAD = "#006c10", "#b03030"


def _stamp(figure: Any, stamp: str | None, corner: str = "right") -> None:
    if stamp:
        x = 0.995 if corner == "right" else 0.005
        figure.text(x, 0.997, stamp, ha=corner, va="top", fontsize=7, color=_BAD, weight="bold")


def _protocol_runs(root: Path) -> dict[str, dict[str, list[float]]]:
    """Macro-F1 of every run, by protocol and model (the source of the main tables)."""
    runs: dict[str, dict[str, list[float]]] = {}
    for path in sorted((root / "metrics").glob("*/*/r*_*.json")):
        model, protocol = path.parent.parent.name, path.parent.name
        if model == "mc_ablation":
            continue
        runs.setdefault(protocol, {}).setdefault(model, []).append(
            _load(path)["classification"]["macro_f1"]
        )
    return runs


def plot_leakage(
    plt: Any,
    runs: dict[str, dict[str, list[float]]],
    reference: str,
    leak_share: float | None = None,
    stamp: str | None = None,
) -> Any:
    """Dumbbell chart of macro-F1 under grouped and random splits, and the gap per model."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    grouped, random = runs["grouped"], runs["random"]
    models = [m for m in grouped if m in random]
    mean = {p: {m: float(np.mean(runs[p][m])) for m in models} for p in ("grouped", "random")}
    sd = {
        p: {m: float(np.std(runs[p][m], ddof=1)) if len(runs[p][m]) > 1 else 0.0 for m in models}
        for p in ("grouped", "random")
    }
    rank = {
        p: {m: i + 1 for i, m in enumerate(sorted(models, key=lambda m: -mean[p][m]))}
        for p in ("grouped", "random")
    }
    listed = {m for _, members in _FAMILIES for m in members}
    families = [(name, [m for m in members if m in models]) for name, members in _FAMILIES]
    families.append(("Other models", [m for m in models if m not in listed]))
    families = [
        (name, sorted(ms, key=lambda m: -mean["grouped"][m])) for name, ms in families if ms
    ]
    rows: list[tuple[str, str | None]] = []  # (label, model or None for a header)
    for name, members in families:
        rows.append((name, None))
        rows += [(display(m), m) for m in members]
    y = {i: len(rows) - 1 - i for i in range(len(rows))}

    with plt.rc_context(_FIG_STYLE):
        height = 0.56 + 0.132 * len(rows)
        figure = plt.figure(figsize=(_FIG_WIDTH_IN, height))
        left, mid = 0.215, 0.665
        bottom, top = 0.42 / height, 1 - 0.27 / height
        ax = figure.add_axes([left, bottom, mid - left, top - bottom])
        gap_ax = figure.add_axes([mid + 0.03, bottom, 0.20, top - bottom], sharey=ax)
        rank_ax = figure.add_axes([0.915, bottom, 0.08, top - bottom], sharey=ax)
        rank_ax.set_xlim(0, 1)
        rank_ax.axis("off")
        lo = min(mean["grouped"][m] - sd["grouped"][m] for m in models)
        hi = max(mean["random"][m] + sd["random"][m] for m in models)
        span = hi - lo
        for i, (label, model) in enumerate(rows):
            yy = y[i]
            if model is None:
                ax.text(
                    lo - 0.035 * span,
                    yy,
                    label,
                    transform=ax.transData,
                    ha="left",
                    va="center",
                    fontsize=7,
                    weight="bold",
                    color="#191919",
                )
                for axis in (ax, gap_ax):
                    axis.axhline(yy + 0.5, color="#cfcfcf", lw=0.5, zorder=0)
                continue
            if i % 2 == 0:
                for axis in (ax, gap_ax):
                    axis.axhspan(yy - 0.5, yy + 0.5, color="#f6f7f9", lw=0, zorder=0)
            g, r = mean["grouped"][model], mean["random"][model]
            ax.plot([g, r], [yy, yy], color="#9a9a9a", lw=1.2, solid_capstyle="round", zorder=2)
            for protocol, value in (("grouped", g), ("random", r)):
                colour, marker, _ = _PROTOCOL_STYLE[protocol]
                ax.errorbar(
                    value,
                    yy,
                    xerr=sd[protocol][model],
                    fmt="none",
                    ecolor=colour,
                    elinewidth=0.6,
                    capsize=1.4,
                    capthick=0.6,
                    alpha=0.55,
                    zorder=3,
                )
                ax.plot(
                    value,
                    yy,
                    marker=marker,
                    ms=4.6 if marker == "o" else 4.0,
                    mfc=colour,
                    mec="white",
                    mew=0.6,
                    ls="none",
                    zorder=4,
                )
            emphasis = model == reference
            gap = 100 * (r - g)
            gap_ax.barh(
                yy, gap, height=0.56, color="#257de0" if emphasis else "#8fb7e8", lw=0, zorder=2
            )
            gap_ax.text(
                gap + 0.12,
                yy,
                f"{gap:+.1f}",
                va="center",
                ha="left",
                fontsize=6.5,
                color="#191919",
                weight="bold" if emphasis else "normal",
            )
            change = rank["random"][model] - rank["grouped"][model]
            arrow = "" if change == 0 else ("↓" if change > 0 else "↑")
            rank_ax.text(
                0.5,
                yy,
                f"{rank['grouped'][model]:>2d} → {rank['random'][model]:>2d}{arrow}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="#191919" if abs(change) < 3 else _BAD,
                weight="bold" if emphasis else "normal",
            )
        labels = [label if model is not None else "" for label, model in rows]
        ax.set_yticks([y[i] for i in range(len(rows))])
        ax.set_yticklabels(labels)
        for tick, (_, model) in zip(ax.get_yticklabels(), rows, strict=True):
            if model == reference:
                tick.set_fontweight("bold")
        ax.tick_params(axis="y", length=0, labelsize=7)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlim(lo - 0.04 * span, hi + 0.03 * span)
        ax.set_xlabel("Macro-F1 on the test accounts (mean ± s.d. over runs)")
        ax.xaxis.set_major_locator(MultipleLocator(0.02))
        ax.xaxis.set_minor_locator(MultipleLocator(0.01))
        ax.grid(True, axis="x", color="#e6e6e6", lw=0.5, zorder=0)
        ax.spines["left"].set_visible(False)
        handles = [
            Line2D([], [], marker=mk, color=c, mec="white", mew=0.6, ls="none", ms=4.6, label=lab)
            for c, mk, lab in _PROTOCOL_STYLE.values()
        ]
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.0),
            ncol=2,
            handletextpad=0.3,
            columnspacing=1.4,
            borderaxespad=0.15,
        )
        gap_ax.axvline(0, color="#333333", lw=0.6)
        gap_ax.tick_params(axis="y", left=False, labelleft=False)
        gap_ax.spines["left"].set_visible(False)
        gmax = max(100 * (mean["random"][m] - mean["grouped"][m]) for m in models)
        gap_ax.set_xlim(
            min(0.0, 1.15 * min(100 * (mean["random"][m] - mean["grouped"][m]) for m in models)),
            gmax * 1.32 + 0.3,
        )
        gap_ax.set_xlabel("Inflation by leakage (points)")
        gap_ax.xaxis.set_major_locator(MultipleLocator(2))
        gap_ax.grid(True, axis="x", color="#e6e6e6", lw=0.5, zorder=0)
        gap_ax.set_title("Random − grouped", fontsize=7.5, loc="left", pad=3)
        rank_ax.set_title("Rank G → R", fontsize=7.5, pad=3)
        if leak_share is not None:
            gap_ax.text(
                0.98,
                0.012,
                f"{100 * leak_share:.1f}% of random-split\ntest accounts leak",
                transform=gap_ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6.3,
                color="#666666",
                style="italic",
                linespacing=1.05,
            )
        _stamp(figure, stamp, corner="left")
    return figure


def plot_interventions(plt: Any, graded: dict[str, Any], stamp: str | None = None) -> Any:
    """Changes of both components (with 95 % intervals) and macro-F1 at every level."""
    from matplotlib.ticker import MaxNLocator

    kinds = [k for k in _INTERVENTION_ORDER if k in graded] + sorted(
        k for k in graded if k not in _INTERVENTION_ORDER
    )
    with plt.rc_context(_FIG_STYLE):
        figure, axes = plt.subplots(
            3,
            len(kinds),
            figsize=(_FIG_WIDTH_IN, 2.85),
            squeeze=False,
            sharex="col",
            gridspec_kw={
                "height_ratios": [1.0, 1.0, 0.62],
                "hspace": 0.16,
                "wspace": 0.42,
                "left": 0.075,
                "right": 0.99,
                "top": 0.83,
                "bottom": 0.14,
            },
        )
        for col, kind in enumerate(kinds):
            summary = graded[kind]
            tags = list(summary["levels"])
            x = np.array([float(t) for t in tags])
            ref = summary["reference"]
            for row, component in enumerate(("aleatoric", "epistemic")):
                ax = axes[row][col]
                colour, marker, _ = _COMPONENT_STYLE[component]
                zero = {"difference": 0.0, "lower": 0.0, "upper": 0.0}
                changes = [
                    zero if t == ref else summary["levels"][t][f"change_{component}"] for t in tags
                ]
                diff = [c["difference"] for c in changes]
                lower = [c["lower"] for c in changes]
                upper = [c["upper"] for c in changes]
                ax.axhline(0, color="#333333", lw=0.6, zorder=1)
                ax.fill_between(x, lower, upper, color=colour, alpha=0.18, lw=0, zorder=2)
                ax.plot(
                    x,
                    diff,
                    color=colour,
                    lw=1.2,
                    marker=marker,
                    ms=3.4,
                    mfc=colour,
                    mec="white",
                    mew=0.5,
                    zorder=3,
                )
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.grid(True, axis="y", color="#e6e6e6", lw=0.5, zorder=0)
                verdict = summary["agreement_at_largest_level"].get(component)
                if verdict:
                    ok = bool(verdict["agrees"])
                    ax.text(
                        0.03,
                        0.95,
                        f"expected {_ARROW.get(verdict['expected'], verdict['expected'])}, "
                        f"observed {_ARROW.get(verdict['observed'], verdict['observed'])} "
                        + ("✓" if ok else "×"),
                        transform=ax.transAxes,
                        ha="left",
                        va="top",
                        fontsize=6.3,
                        color=_GOOD if ok else _BAD,
                        bbox={
                            "boxstyle": "round,pad=0.18",
                            "fc": "white",
                            "ec": _GOOD if ok else _BAD,
                            "lw": 0.5,
                        },
                        zorder=5,
                    )
                lo_, hi_ = min(min(lower), 0.0), max(max(upper), 0.0)
                pad = 0.18 * (hi_ - lo_ or 1e-3)
                ax.set_ylim(lo_ - pad, hi_ + 2.2 * pad)
                ax.tick_params(labelbottom=False)
            f1 = axes[2][col]
            values = [summary["levels"][t]["macro_f1"] for t in tags]
            f1.plot(
                x,
                values,
                color="#555555",
                lw=1.0,
                marker="o",
                ms=2.8,
                mfc="#555555",
                mec="white",
                mew=0.4,
            )
            f1.yaxis.set_major_locator(MaxNLocator(3))
            f1.grid(True, axis="y", color="#e6e6e6", lw=0.5, zorder=0)
            f1.set_xlabel(_INTERVENTION_AXIS.get(kind, "level"), fontsize=7)
            if kind == "train_size" and np.all(x > 0):
                f1.set_xscale("log")  # levels roughly double: equal spacing on a log axis
                f1.xaxis.set_minor_locator(plt.NullLocator())
            f1.set_xticks(x)
            f1.set_xticklabels([f"{v:g}" for v in x])
            ref_x = float(ref)
            for row in range(3):
                axes[row][col].axvline(ref_x, color="#9a9a9a", lw=0.5, ls=":", zorder=0)
            axes[0][col].set_title(display(kind), fontsize=8, pad=3)
        axes[0][0].set_ylabel(_COMPONENT_STYLE["aleatoric"][2])
        axes[1][0].set_ylabel(_COMPONENT_STYLE["epistemic"][2])
        axes[2][0].set_ylabel("Macro-F1")
        for ax in axes[:, 0]:
            ax.yaxis.set_label_coords(-0.36, 0.5)
        # group brackets over the columns
        training = [i for i, k in enumerate(kinds) if k in ("label_noise", "train_size")]
        testing = [i for i, k in enumerate(kinds) if k not in ("label_noise", "train_size")]
        for cols, label in (
            (training, "Training-time interventions (model retrained)"),
            (testing, "Test-time perturbations (same trained model)"),
        ):
            if not cols:
                continue
            x0 = axes[0][cols[0]].get_position().x0
            x1 = axes[0][cols[-1]].get_position().x1
            yb = 0.915
            figure.add_artist(
                plt.Line2D(
                    [x0, x1], [yb, yb], transform=figure.transFigure, color="#333333", lw=0.6
                )
            )
            for xe in (x0, x1):
                figure.add_artist(
                    plt.Line2D(
                        [xe, xe],
                        [yb - 0.012, yb],
                        transform=figure.transFigure,
                        color="#333333",
                        lw=0.6,
                    )
                )
            figure.text((x0 + x1) / 2, yb + 0.008, label, ha="center", va="bottom", fontsize=7.5)
        _stamp(figure, stamp)
    return figure


def _ltt_point(root: Path, reference: str, protocol: str) -> dict[str, Any] | None:
    """Pooled Learn-then-Test operating point (temperature scaling, symmetric, alpha 0.1)."""
    path = root / "risk" / reference / protocol / "temperature_symmetric_0.1.json"
    if not path.exists():
        return None
    r = _load(path)
    ltt = r["pooled"]["ltt"]
    if not ltt["n_certified"] or ltt["error_rate_accepted"] is None:
        return None
    return {
        "coverage": ltt["coverage"],
        "error": ltt["error_rate_accepted"],
        "alpha": r["settings"]["alpha"],
        "delta": r["settings"].get("delta", 0.1),
        "certified": f"{ltt['n_certified']}/{ltt['n_splits']}",
    }


def _reference_figures(
    root: Path, figures: Path, reference: str, stamp: str | None = None
) -> str | None:
    """Reliability diagram and risk-coverage curves from the reference model's predictions."""
    from ethau.calibration.methods import log_mean_probs, make_calibrator
    from ethau.runs import iter_runs
    from ethau.uncertainty.decomposition import decompose

    plt = _pyplot()
    candidates = sorted((root / "runs" / reference).glob("*"))
    if plt is None or not candidates:
        return None
    protocol_dir = next((path for path in candidates if path.name == "grouped"), candidates[0])
    try:
        runs = list(iter_runs(protocol_dir, "seed0", splits_glob="kfold_r0_*"))
    except FileNotFoundError:
        return None
    probs: dict[str, list[np.ndarray]] = {name: [] for name in _CAL_STYLE}
    labels: list[np.ndarray] = []
    scores: dict[str, list[np.ndarray]] = {name: [] for name in ("epistemic", "aleatoric")}
    for _, roles in runs:
        z_calib = log_mean_probs(roles["calib"].probs())
        z_test = log_mean_probs(roles["test"].probs())
        for method in _CAL_STYLE:
            calibrator = make_calibrator("none" if method == "uncalibrated" else method)
            probs[method].append(
                calibrator.fit(z_calib, roles["calib"].labels).predict_proba(z_test)
            )
        result = decompose(roles["test"].probs())
        labels.append(roles["test"].labels)
        for name in scores:
            scores[name].append(result.score(name))
    y = np.concatenate(labels)
    pooled = {name: np.concatenate(parts) for name, parts in probs.items()}
    calibrated = pooled["temperature"]
    figure = plot_reliability_risk(
        plt,
        reliability={name: (p.max(axis=1), p.argmax(axis=1) == y) for name, p in pooled.items()},
        correct=calibrated.argmax(axis=1) == y,
        scores={
            **{name: np.concatenate(parts) for name, parts in scores.items()},
            "max_prob": 1.0 - calibrated.max(axis=1),
        },
        n_classes=calibrated.shape[1],
        ltt=_ltt_point(root, reference, protocol_dir.name),
        stamp=stamp,
    )
    figures.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(figures / f"reliability_risk_coverage.{suffix}", dpi=600)
    plt.close(figure)
    return (
        "![Reliability diagram and risk-coverage curves](figures/reliability_risk_coverage.png)\n"
    )


def _pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - matplotlib is optional
        return None
    return plt


def _save_figure(figure: Any, figures: Path, name: str, plt: Any) -> None:
    """Save a figure laid out by hand (no tight_layout) as PDF and PNG."""
    figures.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(figures / f"{name}.{suffix}", dpi=600)
    plt.close(figure)


def _leakage(root: Path, figures: Path, reference: str, stamp: str | None) -> str | None:
    runs = _protocol_runs(root)
    plt = _pyplot()
    if plt is None or not {"grouped", "random"} <= set(runs):
        return None
    report = root / "data" / "report.json"
    share = (
        _load(report)["protocols"]["random"]["test_accounts_leaking_per_split"]["mean_share"]
        if report.exists()
        else None
    )
    figure = plot_leakage(plt, runs, reference, leak_share=share, stamp=stamp)
    _save_figure(figure, figures, "leakage", plt)
    return "![Macro-F1 under grouped and random splits](figures/leakage.png)\n"


def _save(figure: Any, figures: Path, name: str, plt: Any) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    for suffix in ("pdf", "png"):
        figure.savefig(figures / f"{name}.{suffix}", dpi=200)
    plt.close(figure)


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #


def build_report(
    root: str | Path, reference: str = "ethau_static", stamp: str | None = None
) -> Path:
    """Write all tables, figures and the summary; return the path of ``summary.md``.

    ``stamp`` (for previews only) is printed in the corner of every figure.
    """
    base = Path(root)
    out = base / "report"
    tables, figures = out / "tables", out / "figures"
    numbers = Numbers()
    sections = [
        ("Dataset", _dataset(base, tables, numbers)),
        ("Main results", _main_tables(base, tables, reference, numbers)),
        ("Leakage", _leakage(base, figures, reference, stamp)),
        ("Sources of randomness", _mc_ablation(base, tables, numbers)),
        (
            "Reliability and selective prediction",
            _reference_figures(base, figures, reference, stamp),
        ),
        ("Calibration", _calibration(base, tables, figures, numbers, reference)),
        ("Risk control", _risk(base, tables, numbers)),
        ("Interventions", _interventions(base, tables, figures, numbers, stamp)),
        ("Latency", _latency(base, tables, figures, numbers)),
    ]
    lines = [
        "# Results",
        "",
        f"Generated by `ethau.report` from `{base}`. Reference model: `{reference}`.",
        "",
    ]
    for title, text in sections:
        if text:
            lines += [f"## {title}", "", text.rstrip(), ""]
    for model in {key.split(".")[2] for key in numbers if key.startswith("main.")}:
        grouped = numbers.get(f"main.grouped.{model}.macro_f1")
        random = numbers.get(f"main.random.{model}.macro_f1")
        if grouped is not None and random is not None:
            gap = float(random) - float(grouped)
            numbers.put(f"main.gap.{model}", gap, 3, signed=True)
            numbers.put(f"main.gap_pts.{model}", gap, 1, signed=True, scale=100)
    summary = out / "summary.md"
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.tex").write_text(numbers.to_latex(base), encoding="utf-8")
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Generate the paper tables and figures.")
    parser.add_argument(
        "--manifest-root", type=Path, required=True, help="output root of the pipeline"
    )
    parser.add_argument("--reference", default="ethau_static")
    parser.add_argument("--stamp", default=None, help="corner text on every figure (previews)")
    args = parser.parse_args()
    print(build_report(args.manifest_root, args.reference, args.stamp))


if __name__ == "__main__":
    main()

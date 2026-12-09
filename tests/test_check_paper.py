"""Tests for scripts/check_paper.py and for the paper sources."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_paper", ROOT / "scripts" / "check_paper.py")
assert _spec is not None and _spec.loader is not None
check_paper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_paper)


def test_braced_and_claims_handle_nesting_and_escapes() -> None:
    text = r"a \cc{x \res{k.a} and {y} \{z\}} b \cc{second}"
    content, end = check_paper.braced(text, text.index("{"))
    assert content == r"x \res{k.a} and {y} \{z\}" and text[end:].startswith(" b ")
    assert check_paper.claims("line1\n" + text) == [
        (2, r"x \res{k.a} and {y} \{z\}"),
        (2, "second"),
    ]
    with pytest.raises(ValueError):
        check_paper.braced("{open", 0)
    with pytest.raises(ValueError):
        check_paper.braced("x", 0)


def test_log_findings_and_pages() -> None:
    log = (
        "ETHAU-MISSING-NUMBER: main.a\nETHAU-MISSING-NUMBER: main.a\n"
        "ETHAU-MISSING-TABLE: loco\nETHAU-AUTHOR-NOTE\n"
        "LaTeX Warning: Reference `sec:x' on page 2 undefined on input line 3.\n"
        "Overfull \\hbox (13.9pt too wide) in paragraph at lines 398--399\n"
        "Output written on main.pdf (11 pages, 1 bytes).\n"
    )
    findings = check_paper.log_findings(log)
    assert findings["missing numbers"] == ["main.a"]
    assert findings["missing tables"] == ["loco"]
    assert findings["author notes"] == ["present"]
    assert findings["undefined"] == ["sec:x"]
    assert findings["overfull"] == [("13.9pt", "398--399")]
    assert check_paper.pages(log) == 11
    assert check_paper.pages("") is None


def test_projected_preview_is_blocking() -> None:
    """A log from a build with projected numbers is reported as a finding."""
    log = "ETHAU-PROJECTED-PREVIEW: numbers are projections, not results\n"
    assert check_paper.log_findings(log)["projected numbers"] == ["present"]
    assert check_paper.log_findings("")["projected numbers"] == []


def test_paper_keys_are_well_formed_and_citations_resolve() -> None:
    """Every \\res key is a valid key; every citation has a bibliography entry."""
    main = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    response = (ROOT / "paper" / "response.tex").read_text(encoding="utf-8")
    references = (ROOT / "paper" / "references.tex").read_text(encoding="utf-8")
    keys = re.findall(r"\\res\{([^}]*)\}", main + response)
    assert keys and all(re.fullmatch(r"[a-z0-9_.+\-]+", key) for key in keys)
    prefixes = {key.split(".")[0] for key in keys}
    assert prefixes <= {"data", "main", "mcab", "cal", "risk", "iv", "loco", "lat"}
    cited = {
        k.strip()
        for group in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]*)\}", main)
        for k in group.split(",")
    }
    entries = set(re.findall(r"\\bibitem\{([^}]*)\}", references))
    assert cited == entries

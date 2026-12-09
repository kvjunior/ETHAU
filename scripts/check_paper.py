#!/usr/bin/env python
"""Check the built manuscript and response letter before submission.

Reads the LaTeX logs written by ``make -C paper`` and the sources, and reports:

* numbers, tables and figures that the results did not provide (``\\res`` keys,
  ``\\gentable``, ``\\genfigure``);
* author notes (``\\authornote``) that are still in the response letter;
* undefined references or citations and overfull lines;
* the page count of the manuscript (16 pages at most; charges after 10);
* every result-dependent sentence (``\\cc{...}``) with the source line, for a
  final read against the numbers.

Exit status 1 if anything blocks submission (missing numbers, tables, figures,
author notes, undefined references or a manuscript over 16 pages).

Example::

    make -C paper RESULTS=../results/report && python scripts/check_paper.py --paper paper
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

MAX_PAGES = 16
FREE_PAGES = 10


def braced(text: str, start: int) -> tuple[str, int]:
    """Content of the brace group opening at ``text[start]`` and the index after it."""
    if text[start] != "{":
        raise ValueError("no brace group at the given position")
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "\\":
            continue
        if char == "{" and (index == 0 or text[index - 1] != "\\"):
            depth += 1
        elif char == "}" and text[index - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1 : index], index + 1
    raise ValueError("unbalanced braces")


def claims(source: str) -> list[tuple[int, str]]:
    """Every ``\\cc{...}`` with its line number, nested groups included."""
    found = []
    for match in re.finditer(r"\\cc\{", source):
        content, _ = braced(source, match.end() - 1)
        line = source.count("\n", 0, match.start()) + 1
        found.append((line, " ".join(content.split())))
    return found


def log_findings(log: str) -> dict[str, list[str]]:
    """Problems recorded in a LaTeX log."""
    return {
        "missing numbers": sorted(set(re.findall(r"ETHAU-MISSING-NUMBER: (\S+)", log))),
        "missing tables": sorted(set(re.findall(r"ETHAU-MISSING-TABLE: (\S+)", log))),
        "missing figures": sorted(set(re.findall(r"ETHAU-MISSING-FIGURE: (\S+)", log))),
        "missing numbers file": sorted(set(re.findall(r"ETHAU-MISSING-NUMBERS-FILE: (\S+)", log))),
        "author notes": ["present"] * log.count("ETHAU-AUTHOR-NOTE"),
        # A build from projected (not measured) numbers must never pass the check.
        "projected numbers": ["present"] if "ETHAU-PROJECTED-PREVIEW" in log else [],
        "undefined": sorted(
            set(re.findall(r"(?:Reference|Citation) `([^']+)' (?:on page \d+ )?undefined", log))
        ),
        "overfull": re.findall(
            r"Overfull \\hbox \(([\d.]+pt) too wide\)[^\n]*lines? ([\d-]+)", log
        ),
    }


def pages(log: str) -> int | None:
    match = re.search(r"Output written on \S+ \((\d+) pages?", log)
    return int(match.group(1)) if match else None


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Check the paper before submission.")
    parser.add_argument("--paper", type=Path, default=Path("paper"))
    args = parser.parse_args()
    blocking = False
    for name in ("main", "response"):
        log_path = args.paper / f"{name}.log"
        if not log_path.exists():
            print(f"{name}: no log; build it first (make -C {args.paper})")
            blocking = True
            continue
        log = log_path.read_text(encoding="utf-8", errors="replace")
        findings = log_findings(log)
        print(f"== {name}.pdf: {pages(log)} pages")
        for label, items in findings.items():
            if items:
                print(f"  {label} ({len(items)}): {items[:20]}")
                if label != "overfull":
                    blocking = True
        if name == "main":
            count = pages(log)
            if count is not None and count > MAX_PAGES:
                print(f"  over the limit of {MAX_PAGES} pages")
                blocking = True
            elif count is not None and count > FREE_PAGES:
                print(f"  note: {count - FREE_PAGES} page(s) above {FREE_PAGES} incur charges")
    for name in ("main", "response"):
        source = (args.paper / f"{name}.tex").read_text(encoding="utf-8")
        found = claims(source)
        print(f"== result-dependent sentences in {name}.tex ({len(found)}); verify each:")
        for line, text in found:
            print(f"  {name}.tex:{line}: {text}")
    print("BLOCKING ISSUES FOUND" if blocking else "No blocking issues.")
    sys.exit(1 if blocking else 0)


if __name__ == "__main__":
    main()

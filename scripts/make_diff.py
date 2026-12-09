"""Build the highlighted manuscript: original submission versus the revised paper.

Usage (from paper/):
    python ../scripts/make_diff.py --old original_submission/bare_jrnl.tex \\
        --results ../results/report --out main_diff.tex
then compile main_diff.tex with pdflatex (``make diff`` does both).

The revised paper is flattened first (generated tables, generated figures and the
reference list are inlined), so that new tables and references are highlighted too.
Text unchanged since the original submission stays black; new or rewritten text is
blue and underlined; removed text is red and struck through. A replaced passage
therefore appears as red text followed by blue text.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

OLD_PACKAGES = r"""
% Packages used by the original submission (needed to typeset its removed passages).
\usepackage{multirow}
\usepackage{makecell}
\usepackage{colortbl}
\usepackage{rotating}
\usepackage{siunitx}
\usepackage{textcomp}
\usepackage{balance}
\usepackage[normalem]{ulem}
"""

LEGEND = r"""
\noindent\fbox{\parbox{\dimexpr\columnwidth-2\fboxsep-2\fboxrule}{\footnotesize
\textbf{Changes with respect to the original submission.} Unchanged text is black.
\DIFadd{New or rewritten text is blue and underlined.} \DIFdel{Removed text is red and
struck through.} A replaced passage appears as removed text followed by new text.
New tables and figures are framed, new references are blue, and references
removed since the original submission are listed in red after the reference list.}}
\vspace{1ex}
"""


BIB = re.compile(r"\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}", re.S)
PLACEHOLDER = "ETHAUBIBLIOGRAPHYPLACEHOLDER"


def _entries(bibliography: str) -> list[tuple[str, str]]:
    parts = re.split(r"(?=\\bibitem\{)", bibliography.strip())
    return [
        (re.match(r"\\bibitem\{([^}]*)\}", part).group(1), part.strip())  # type: ignore[union-attr]
        for part in parts
        if part.startswith("\\bibitem")
    ]


def _identity(entry: str) -> set[str]:
    """Normalised title and DOI of a reference, used to match entries across versions."""
    ids = set()
    title = re.search(r"``(.+?)(?:,|)''", entry, re.S)
    if title:
        ids.add("t:" + re.sub(r"[^a-z0-9]", "", title.group(1).lower())[:60])
    doi = re.search(r"doi:\s*~?\s*(10\.\S+?)[.,]?\s*$", entry.strip(), re.M)
    if doi:
        ids.add("d:" + doi.group(1).lower().rstrip("."))
    return ids


def marked_bibliography(old_tex: str, new_bib: str) -> str:
    """New reference list with new entries in blue, followed by the removed entries."""
    old = _entries(BIB.search(old_tex).group(1)) if BIB.search(old_tex) else []
    new = _entries(BIB.search(new_bib).group(1))
    old_ids = [(_identity(e), e) for _, e in old]
    matched_old: set[int] = set()
    lines = ["\\begin{thebibliography}{99}", ""]
    for _, entry in new:
        ids = _identity(entry)
        hit = next((i for i, (o, _) in enumerate(old_ids) if ids & o), None)
        if hit is None:
            key, body = re.match(r"(\\bibitem\{[^}]*\})(.*)", entry, re.S).groups()  # type: ignore[union-attr]
            lines.append(f"{key}{{\\color{{blue}}{body.strip()}}}")
        else:
            matched_old.add(hit)
            lines.append(entry)
        lines.append("")
    lines.append("\\end{thebibliography}")
    removed = [e for i, (_, e) in enumerate(old_ids) if i not in matched_old]
    if removed:
        lines += ["", "\\section*{References Removed Since the Original Submission}"]
        lines.append("{\\footnotesize")
        for entry in removed:
            body = re.sub(r"\\bibitem\{[^}]*\}", "", entry).strip()
            lines.append(f"\\noindent{{\\color{{red}}{body}}}\\par\\smallskip")
        lines.append("}")
    return "\n".join(lines)


def flatten(main: Path, results: Path) -> str:
    """Inline generated tables, generated figures and the reference list."""
    text = main.read_text(encoding="utf-8")

    def table(match: re.Match[str]) -> str:
        path = results / "tables" / f"{match.group(1)}_tabular.tex"
        return path.read_text(encoding="utf-8") if path.exists() else match.group(0)

    def figure(match: re.Match[str]) -> str:
        options = match.group(1) or "[width=\\columnwidth]"
        path = results / "figures" / f"{match.group(2)}.pdf"
        return f"\\includegraphics{options}{{{path.as_posix()}}}"

    text = re.sub(r"\\gentable\{([^}]*)\}", table, text)
    text = re.sub(r"\\genfigure(\[[^\]]*\])?\{([^}]*)\}", figure, text)
    return text.replace("\\input{references.tex}", PLACEHOLDER)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--old", type=Path, required=True, help="original submission (.tex)")
    parser.add_argument("--new", type=Path, default=Path("main.tex"))
    parser.add_argument("--results", type=Path, required=True, help="report directory")
    parser.add_argument("--out", type=Path, default=Path("main_diff.tex"))
    args = parser.parse_args()
    if shutil.which("latexdiff") is None:
        sys.exit("latexdiff is not installed (TeX Live: texlive-extra-utils / latexdiff).")
    flat = args.out.with_name("main_flat.tex")
    flat.write_text(flatten(args.new, args.results), encoding="utf-8")
    old_tex = args.old.read_text(encoding="utf-8", errors="replace")
    old_nobib = args.out.with_name("old_nobib.tex")
    old_nobib.write_text(BIB.sub(lambda _m: PLACEHOLDER, old_tex), encoding="utf-8")
    result = subprocess.run(
        [
            "latexdiff",
            "--type=UNDERLINE",
            "--graphics-markup=new-only",
            "--math-markup=whole",
            "--allow-spaces",
            # section titles are marked as a whole (markup inside \section breaks LaTeX)
            "--exclude-textcmd=section,subsection,subsubsection,caption",
            # tables are marked as whole blocks (markup between table rules breaks LaTeX)
            "--config=PICTUREENV=(?:picture|DIFnomarkup|tikzpicture|tabular|tabular\\*|tabularx|algorithmic)[\\w\\d*@]*",
            str(old_nobib),
            str(flat),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    diff = result.stdout
    bibliography = marked_bibliography(
        old_tex, (args.new.parent / "references.tex").read_text(encoding="utf-8")
    )
    if PLACEHOLDER not in diff:
        sys.exit("bibliography placeholder lost in the diff")
    diff = diff.replace(PLACEHOLDER, bibliography.replace("\\", "\\"), 1)
    diff = diff.replace(PLACEHOLDER, "")
    diff = diff.replace("\\begin{document}", OLD_PACKAGES + "\n\\begin{document}", 1)
    diff = diff.replace("\\maketitle", "\\maketitle\n" + LEGEND, 1)
    args.out.write_text(diff, encoding="utf-8")
    flat.unlink()
    old_nobib.unlink()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from utils.pdf_utils import compile_latex

pytestmark = pytest.mark.tex
TEMPLATES = Path(__file__).resolve().parent.parent / "templates"
REFERENCE = (
    "@article{Good2024, author={Ada Baker}, title={Adapters},\n"
    "  journal={Example Journal}, year={2024}, volume={1}, pages={1--4}}\n"
)


def article(body, bibliography="references"):
    return (
        "\\documentclass{article}\n\\usepackage{graphicx}\n\\usepackage{natbib}\n"
        f"\\begin{{document}}\n{body}\n\\bibliographystyle{{plainnat}}\n"
        f"\\bibliography{{{bibliography}}}\n\\end{{document}}\n"
    )


def compile_article(tmp_path, body, bibliography="references"):
    (tmp_path / "paper.tex").write_text(article(body, bibliography))
    (tmp_path / "references.bib").write_text(REFERENCE)
    return compile_latex(str(tmp_path), str(tmp_path / "paper.pdf"), "paper")


def messages(result, kind):
    return [problem.message for problem in result.problems if problem.kind == kind]


def test_an_undefined_citation_is_reported(tmp_path):
    result = compile_article(tmp_path, "Adapters \\citep{Good2024,Bad2024} help.")

    assert not result.ok
    assert any(
        "Bad2024" in message for message in messages(result, "undefined_citation")
    )
    assert not (tmp_path / "paper.pdf").exists()


def test_a_bibtex_failure_is_rejected_although_pdflatex_wrote_a_pdf(
    tmp_path, monkeypatch
):
    pdf_before_bibtex = []
    run = subprocess.run

    def spy(command, **kwargs):
        if command[0] == "bibtex":
            pdf_before_bibtex.append((tmp_path / "paper.pdf").stat().st_size)
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy)

    result = compile_article(
        tmp_path, "Adapters \\citep{Good2024} help.", bibliography="missing"
    )

    assert pdf_before_bibtex and pdf_before_bibtex[0] > 0
    assert not result.ok
    assert result.commands[1].status != 0
    assert messages(result, "bibtex_error") == [
        "I couldn't open database file missing.bib",
        "I found no database files---while reading file paper.aux",
    ]
    assert not (tmp_path / "paper.pdf").exists()


def test_a_missing_figure_is_reported(tmp_path):
    result = compile_article(
        tmp_path,
        "Adapters \\citep{Good2024} help.\n"
        "\\includegraphics[width=\\linewidth]{figures/missing-p6.png}",
    )

    assert not result.ok
    assert any(
        "figures/missing-p6.png" in message
        for message in messages(result, "missing_file")
    )


@pytest.mark.parametrize("template", ["cvpr2025", "iclr2025"])
def test_a_minimal_body_compiles_cleanly_with_each_shipped_template(tmp_path, template):
    shutil.copytree(TEMPLATES / template, tmp_path, dirs_exist_ok=True)
    source = (tmp_path / "template.tex").read_text()
    source = source.replace(
        "Introduction here.", "We study adapters \\citep{Good2024}."
    )
    source = re.sub(r"(?m)^([A-Z][^\n%]* here\.)$", "One plain sentence.", source)
    (tmp_path / "template.tex").write_text(source)
    (tmp_path / "references.bib").write_text(REFERENCE)

    result = compile_latex(str(tmp_path), str(tmp_path / "template.pdf"), "template")

    assert result.problems == ()
    assert [run.status for run in result.commands] == [0, 0, 0, 0]
    assert result.ok
    assert (tmp_path / "template.pdf").stat().st_size > 0

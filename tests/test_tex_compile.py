import base64
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from methods.rewrite_gate import gate_rewrite
from utils.pdf_utils import compile_latex

pytestmark = pytest.mark.tex
TEMPLATES = Path(__file__).resolve().parent.parent / "templates"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGOUW2DDwMDAxAAGAAvEAP6oeSZeAAAAAElFTkSuQmCC"
)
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
def test_a_section_draft_with_a_figure_passes_the_gate_with_each_shipped_template(
    tmp_path, template
):
    shutil.copytree(TEMPLATES / template, tmp_path, dirs_exist_ok=True)
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "plot.png").write_bytes(PNG)
    (tmp_path / "references.bib").write_text(REFERENCE)
    literature = (
        (tmp_path / "template.tex")
        .read_text()
        .replace("Introduction here.", "We study adapters \\citep{Good2024}.")
        .replace("Related work here.", "Prior work trains dense adapters.")
    )
    draft = re.sub(
        r"(?m)^([A-Z][^\n%]* here\.)$", "One plain sentence.", literature
    ).replace(
        "\\section{Conclusion}",
        "Figure~\\ref{fig:plot} shows the result.\n\\begin{figure}[t]\n\\centering\n"
        "\\includegraphics[width=0.5\\linewidth]{figures/plot.png}\n"
        "\\caption{Accuracy per method.}\\label{fig:plot}\n\\end{figure}\n\n"
        "\\section{Conclusion}",
    )
    if template == "iclr2025":
        draft = draft.replace(
            "\\usepackage{url}", "\\usepackage{url}\n\\usepackage{graphicx}"
        )

    checked = gate_rewrite(
        draft,
        stage="sections",
        original=literature,
        citation_keys=frozenset({"Good2024"}),
        cwd=tmp_path,
        stem="template",
        repair=lambda note: pytest.fail(f"the gate rejected a valid draft:\n{note}"),
    )

    assert checked.tex == draft
    assert (tmp_path / "template.pdf").stat().st_size > 0


WIDE_TABLE = (
    "\\begin{table}[t]\n\\centering\n\\begin{tabular}{llrr}\n\\toprule\n"
    "Group & Model & Base & Ours \\\\\n\\midrule\n"
    "\\multirow{2}{*}{Adapters} & Sparse & 0.71 & 0.78 \\\\\n"
    " & Dense & 0.69 & 0.74 \\\\\n\\bottomrule\n\\end{tabular}\n"
    "\\caption{Accuracy per method.}\\label{tab:acc}\n\\end{table}\n\n"
)


def paper_with_wide_table(template):
    source = (TEMPLATES / template / "template.tex").read_text()
    written = re.sub(
        r"(?m)^([A-Z][^\n%]* here\.)$",
        "One plain sentence.",
        source.replace("Introduction here.", "We study adapters \\citep{Good2024}."),
    )
    return written.replace(
        "\\section{Conclusion}", WIDE_TABLE + "\\section{Conclusion}"
    ).replace(
        "\\begin{document}",
        "\\usepackage{booktabs}\n\\usepackage{multirow}\n\\begin{document}",
    )


def fitted(paper):
    return (
        paper.replace("\\begin{document}", "\\usepackage{adjustbox}\n\\begin{document}")
        .replace(
            "\\begin{tabular}",
            "\\begin{adjustbox}{max width=\\linewidth}\n\\begin{tabular}",
        )
        .replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}")
        .replace("\\toprule", "\\toprule[1pt]")
        .replace("\\midrule", "\\midrule[.6pt]")
        .replace(" & Dense", "\\addlinespace[2pt]\n & Dense")
        .replace("\\multirow{2}{*}", "\\multirow[t]{2}{1.5cm}")
    )


@pytest.mark.parametrize("template", ["cvpr2025", "iclr2025"])
def test_a_format_pass_that_fits_a_wide_table_passes_the_gate_with_each_shipped_template(
    tmp_path, template
):
    shutil.copytree(TEMPLATES / template, tmp_path, dirs_exist_ok=True)
    (tmp_path / "references.bib").write_text(REFERENCE)
    paper = paper_with_wide_table(template)

    checked = gate_rewrite(
        fitted(paper),
        stage="format",
        original=paper,
        citation_keys=frozenset({"Good2024"}),
        cwd=tmp_path,
        stem="template",
        repair=lambda note: pytest.fail(f"the gate rejected a layout fix:\n{note}"),
    )

    assert checked.tex == fitted(paper)
    assert (tmp_path / "template.pdf").stat().st_size > 0

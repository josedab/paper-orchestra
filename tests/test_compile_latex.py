from pathlib import Path

import pytest

from utils.pdf_utils import compile_latex

pytestmark = pytest.mark.usefixtures("hermetic")
PAPER = (
    "\\documentclass{article}\n\\usepackage{natbib}\n\\begin{document}\n"
    "Adapters \\citep{Good2024} help.\n"
    "\\bibliographystyle{plainnat}\n\\bibliography{references}\n\\end{document}\n"
)
STALE = ("paper.pdf", "paper.aux", "paper.bbl", "paper.blg", "paper.log", "paper.out")


def compile_paper(tmp_path, tex=PAPER, destination=None):
    (tmp_path / "paper.tex").write_text(tex)
    (tmp_path / "references.bib").write_text("@article{Good2024, title={A}}\n")
    destination = destination or tmp_path / "paper.pdf"
    return compile_latex(str(tmp_path), str(destination), "paper"), destination


def kinds(result):
    return [(problem.gate, problem.kind) for problem in result.problems]


def test_a_clean_compile_publishes_its_pdf(tmp_path, fake_tex):
    result, pdf = compile_paper(tmp_path)

    assert result.ok
    assert result.pdf_path == str(pdf)
    assert pdf.read_bytes() == b"%PDF-1.4\n"
    assert [(run.program, run.status) for run in result.commands] == [
        ("pdflatex", 0),
        ("bibtex", 0),
        ("pdflatex", 0),
        ("pdflatex", 0),
    ]
    assert result.problems == ()


def test_a_bibtex_failure_is_not_success_even_with_a_pdf(tmp_path, fake_tex):
    result, pdf = compile_paper(tmp_path, PAPER.replace("{references}", "{missing}"))

    assert not result.ok
    assert result.pdf_path is None
    assert not pdf.exists()
    assert result.commands[1].status == 2
    assert ("compile", "bibtex_error") in kinds(result)
    assert any(
        "I couldn't open database file missing.bib" in problem.message
        for problem in result.problems
    )


def test_a_timeout_is_not_success_and_stops_the_compile(tmp_path, fake_tex):
    fake_tex.timeout_on = "bibtex"

    result, pdf = compile_paper(tmp_path)

    assert not result.ok
    assert not pdf.exists()
    assert [(run.program, run.status) for run in result.commands] == [
        ("pdflatex", 0),
        ("bibtex", "timeout"),
    ]
    assert kinds(result) == [("compile", "timeout")]
    assert fake_tex.commands == [("pdflatex", "paper"), ("bibtex", "paper")]


def test_a_pdf_from_an_earlier_compile_is_not_success(tmp_path, fake_tex):
    for name in STALE:
        (tmp_path / name).write_text("left by an earlier compile")
    destination = tmp_path / "out" / "final.pdf"
    destination.parent.mkdir()
    destination.write_bytes(b"%PDF from an earlier compile")
    fake_tex.pdf_bytes = None

    result, _ = compile_paper(tmp_path, destination=destination)

    assert not result.ok
    assert kinds(result) == [("compile", "no_pdf")]
    assert not destination.exists()
    assert not (tmp_path / "paper.pdf").exists()
    assert not set(STALE) & set(fake_tex.listings[0])


def test_the_final_pass_must_write_its_own_pdf(tmp_path, fake_tex):
    fake_tex.first_pass_only = True

    result, pdf = compile_paper(tmp_path)

    assert not result.ok
    assert kinds(result) == [("compile", "no_pdf")]
    assert not pdf.exists()


def test_a_toolchain_that_cannot_start_stops_the_compile(tmp_path, fake_tex):
    fake_tex.missing_program = "pdflatex"

    result, pdf = compile_paper(tmp_path)

    assert not result.ok
    assert [(run.program, run.status) for run in result.commands] == [
        ("pdflatex", "not_started")
    ]
    assert kinds(result) == [("compile", "tool_unavailable")]


@pytest.mark.parametrize(
    "log_lines, status, blg_lines, kind",
    [
        (
            [
                "Package natbib Warning: Citation `Nope2024' on page 1 undefined on input line 44."
            ],
            0,
            ['Warning--I didn\'t find a database entry for "Nope2024"'],
            "undefined_citation",
        ),
        (
            [],
            0,
            ['Warning--I didn\'t find a database entry for "Nope2024"'],
            "undefined_citation",
        ),
        (
            [
                "LaTeX Warning: Reference `sec:nope' on page 1 undefined on input line 50."
            ],
            0,
            [],
            "undefined_reference",
        ),
        (
            [
                "LaTeX Warning: File `figures/missing.png' not found on input line 42.",
                "! Package pdftex.def Error: File `figures/missing.png' not found: using draft setting.",
            ],
            1,
            [],
            "missing_file",
        ),
        (
            ["! Undefined control sequence.", "l.62 Conclusion \\undefinedcommand"],
            1,
            [],
            "latex_error",
        ),
        (["No pages of output."], 0, [], "no_pages"),
    ],
    ids=[
        "undefined_citation",
        "bibtex_missing_entry",
        "undefined_reference",
        "missing_figure",
        "latex_error",
        "no_pages",
    ],
)
def test_a_blocking_log_line_fails_the_compile(
    tmp_path, fake_tex, log_lines, status, blg_lines, kind
):
    fake_tex.log_lines = log_lines
    fake_tex.pdflatex_status = status
    fake_tex.blg_lines = blg_lines

    result, pdf = compile_paper(tmp_path)

    assert not result.ok
    assert not pdf.exists()
    assert ("compile", kind) in kinds(result)
    assert any(
        line.lstrip("! ") in problem.message
        for problem in result.problems
        for line in log_lines + blg_lines
    )


def test_an_undefined_control_sequence_names_its_source_line(tmp_path, fake_tex):
    fake_tex.log_lines = [
        "! Undefined control sequence.",
        "l.62 Conclusion \\undefinedcommand",
    ]
    fake_tex.pdflatex_status = 1

    result, _ = compile_paper(tmp_path)

    assert [problem.message for problem in result.problems] == [
        "! Undefined control sequence. (l.62 Conclusion \\undefinedcommand)"
    ]


def test_warnings_that_do_not_change_the_paper_pass(tmp_path, fake_tex):
    fake_tex.log_lines = [
        "Package rerunfilecheck Warning: File `paper.brf' has changed.",
        "LaTeX Warning: Label(s) may have changed. Rerun to get cross-references right.",
        "LaTeX Font Warning: Font shape `OT1/ptm/m/scit' undefined",
        "Overfull \\hbox (2.5pt too wide) in paragraph at lines 10--12",
    ]
    fake_tex.blg_lines = ["Warning--empty journal in NoJournal2022"]

    result, _ = compile_paper(tmp_path)

    assert result.ok, result.problems


def test_the_toolchain_runs_without_wrapped_logs_or_stale_tex_paths(
    tmp_path, fake_tex, monkeypatch
):
    monkeypatch.setenv("TEXINPUTS", "/somewhere/else:")

    compile_paper(tmp_path)

    assert {env["max_print_line"] for env in fake_tex.environments} == {"10000"}
    assert not any("TEXINPUTS" in env for env in fake_tex.environments)

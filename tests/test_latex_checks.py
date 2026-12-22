from pathlib import Path, PurePosixPath

import pytest

from utils import latex_checks

TEMPLATES = Path(__file__).resolve().parent.parent / "templates"
KEYS = frozenset({"Good", "Hu2022Lora"})
ARTICLE = (
    "\\documentclass{article}\n\\usepackage{graphicx}\n\\usepackage{natbib}\n"
    "\\begin{document}\n%s\n\\bibliographystyle{plainnat}\n"
    "\\bibliography{references}\n\\end{document}\n"
)


def check(original, candidate, stage="refinement", files=(), keys=KEYS):
    return latex_checks.check_rewrite(
        original,
        candidate,
        stage=stage,
        citation_keys=keys,
        files=frozenset(PurePosixPath(name) for name in files),
    )


def found(problems):
    return [(problem.gate, problem.kind) for problem in problems]


def template(name):
    return (TEMPLATES / name / "template.tex").read_text()


def fill(source, **sections):
    for placeholder, text in sections.items():
        source = source.replace(f"{placeholder} here.", text)
    return source


FILLED = {
    "Abstract": "We train sparse adapters.",
    "Introduction": "Adapters \\citep{Hu2022Lora} are cheap.",
    "Related work": "Prior work \\citet{Hu2022Lora} uses low-rank updates.",
    "Methodology": "We mask most adapter weights.",
    "Experimental setup, results, and analysis": "Accuracy rises from 0.71 to 0.78.",
    "Conclusion": "Sparse adapters work.",
}


@pytest.mark.parametrize(
    "citation",
    [
        "\\cite{Good,Bad}",
        "\\citep*{Good, Bad}",
        "\\citet{Bad}",
        "\\citealp{Good,Bad}",
        "\\citeauthor{Bad}",
        "\\citeyear{Bad}",
        "\\Citep{Bad}",
        "\\nocite{Bad}",
        "\\citep[see {x[y]}][p.~7]{Good, Bad}",
    ],
)
def test_an_unknown_cite_key_is_rejected(citation):
    document = ARTICLE % f"Adapters {citation} help."

    problems = check(document, document)

    assert found(problems) == [("citations", "unknown_citation")]
    assert "`Bad`" in problems[0].message


def test_known_cite_keys_and_commented_cites_pass():
    document = ARTICLE % (
        "Adapters \\citep{Good} help. \\nocite{*}\n% \\citep{Bad} is commented out"
    )

    assert check(document, document) == ()


@pytest.mark.parametrize(
    "files, ok",
    [((), False), (("figures/loss.png",), True), (("loss.png",), True)],
)
def test_a_missing_figure_is_rejected(files, ok):
    document = ARTICLE % (
        "\\graphicspath{{plots/}{figures/}}\n"
        "\\includegraphics*[width=.8\\linewidth]{loss}"
    )

    problems = check(document, document, files=files)

    assert (problems == ()) is ok
    if not ok:
        assert found(problems) == [("figures", "missing_figure")]
        assert "loss" in problems[0].message
        assert "'plots/'" in problems[0].message


@pytest.mark.parametrize(
    "graphics, files, ok",
    [
        ("\\includegraphics{plot.pdf}", ("plot.pdf",), True),
        ("\\includegraphics{plot.pdf}", ("plot.png",), False),
        ("\\includegraphics{plot}", ("plot.jpg",), True),
        (
            "\\DeclareGraphicsExtensions{.png}\n\\includegraphics{plot}",
            ("plot.jpg",),
            False,
        ),
        ("\\includegraphics{../outside.png}", ("outside.png",), False),
        ("\\includegraphics{\\figurefile}", ("plot.png",), False),
    ],
    ids=[
        "explicit",
        "wrong_extension",
        "extension_search",
        "declared_extensions",
        "outside_the_paper",
        "macro_name",
    ],
)
def test_figure_targets_resolve_like_graphicx(graphics, files, ok):
    document = ARTICLE % graphics

    assert (check(document, document, files=files) == ()) is ok


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_an_edited_protected_region_is_rejected(name):
    source = template(name)
    literature = fill(
        source,
        Introduction="Adapters \\citep{Hu2022Lora} are cheap.",
        **{"Related work": "Prior work \\citet{Hu2022Lora} is related."},
    )
    sections = fill(literature, **FILLED)

    cases = [
        (
            "literature",
            source,
            fill(literature, Methodology="A method the writer was not asked for."),
            "section",
        ),
        (
            "sections",
            literature,
            sections.replace("Adapters \\citep", "Adapters, as shown by \\citep"),
            "section",
        ),
        (
            "sections",
            literature.replace("My Title", "Sparse Adapters"),
            sections.replace("My Title", "Dense Adapters"),
            "preamble",
        ),
        (
            "refinement",
            sections,
            sections.replace(
                "\\begin{document}", "\\usepackage{fullpage}\n\\begin{document}"
            ),
            "preamble",
        ),
        (
            "refinement",
            sections,
            sections.replace("\\bibliography{references}", "\\bibliography{missing}"),
            "bibliography",
        ),
        (
            "format",
            sections,
            sections.replace(
                "\\begin{document}", "\\linespread{0.9}\n\\begin{document}"
            ),
            "preamble",
        ),
    ]
    for stage, original, candidate, kind in cases:
        assert ("protected", kind) in found(check(original, candidate, stage=stage)), (
            stage,
            kind,
        )


@pytest.mark.parametrize(
    "body, kind",
    [
        ("Adapters help.\n\\bibliography{references}\n", "missing_document"),
        (
            "\\begin{figure*}\n\\caption{Loss.}\n\\end{figure}\n",
            "environment_mismatch",
        ),
        ("\\textbf{Adapters help.\n", "unclosed_group"),
        ("Adapters help.} More.\n", "extra_closing_brace"),
        ("\\begin{itemize}\n\\item One.\n", "unclosed_environment"),
    ],
)
def test_a_truncated_document_is_rejected(body, kind):
    original = ARTICLE % "Adapters help."
    candidate = (
        "\\documentclass{article}\n\\begin{document}\n" + body
        if kind == "missing_document"
        else ARTICLE % body
    )

    assert ("structure", kind) in found(check(original, candidate))


def test_an_end_of_document_inside_a_comment_does_not_count():
    original = ARTICLE % "Adapters help."
    candidate = "\\documentclass{article}\n\\begin{document}\nAdapters help.\n% \\end{document}\n"

    assert found(check(original, candidate)) == [("structure", "missing_document")]


def test_escaped_braces_and_percent_signs_are_not_structure():
    document = ARTICLE % "Accuracy rose by 7\\% \\{ in braces \\} \\\\% a comment {"

    assert check(document, document) == ()


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_each_writer_may_fill_what_its_prompt_asks_for(name):
    source = template(name)
    literature = fill(
        source,
        Introduction=(
            "Adapters \\citep{Hu2022Lora} are cheap.\n"
            "\\subsection{Contributions}\nWe mask weights."
        ),
        **{"Related work": "Prior work \\citet{Hu2022Lora} is related."},
    )
    sections = (
        fill(
            literature,
            **{
                key: value
                for key, value in FILLED.items()
                if key not in ("Introduction", "Related work")
            },
        )
        .replace("My Title", "Sparse Adapters")
        .replace("Ambitious AI Researcher", "Ada Baker", 1)
        .replace(
            "\\section{Conclusion}",
            "\\section{Limitations}\nSmall data.\n\n\\section{Conclusion}",
        )
        .replace(
            "\\end{document}",
            "\\appendix\n\\section{Extra}\nMore tables.\n\\end{document}",
        )
    )

    assert check(source, literature, stage="literature") == ()
    assert check(literature, sections, stage="sections") == ()


@pytest.mark.parametrize(
    "package, allowed",
    [("booktabs", True), ("multirow,booktabs", True), ("fullpage", False)],
)
def test_a_writer_may_add_a_package_for_its_tables_but_not_its_layout(package, allowed):
    literature = fill(
        template("iclr2025"),
        Introduction="Adapters are cheap.",
        **{"Related work": "Prior work is related."},
    )
    sections = fill(
        literature,
        **{**FILLED, "Experimental setup, results, and analysis": "\\toprule"},
    ).replace("\\usepackage{url}", f"\\usepackage{{url}}\n\\usepackage{{{package}}}")

    problems = check(literature, sections, stage="sections")

    assert (problems == ()) is allowed
    if not allowed:
        assert found(problems) == [("protected", "preamble")]


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_refinement_may_rewrite_the_body_but_not_the_title(name):
    paper = fill(template(name), **FILLED)
    revised = paper.replace(
        "Sparse adapters work.", "Sparse adapters work well."
    ).replace(
        "\\section{Conclusion}",
        "\\section{Discussion}\nTrade-offs.\n\n\\section{Conclusion}",
    )

    assert check(paper, revised) == ()
    assert found(check(paper, revised.replace("My Title", "A New Title"))) == [
        ("protected", "preamble")
    ]


FORMAT_PAPER = ARTICLE % (
    "Accuracy is 0.78 and the loss is -0.12, so A beats B \\citep{Good}.\n\n"
    "\\begin{figure}[t]\n\\centering\n"
    "\\includegraphics[width=\\linewidth]{figures/loss.png}\n"
    "\\caption{Training loss.}\\label{fig:loss}\n\\end{figure}\n\n"
    "Table~\\ref{tab:main} shows the results.\n\n"
    "\\begin{table}[t]\n\\centering\n\\begin{tabular}{lcc}\n"
    "Method & Acc & F1 \\\\\nBase & 0.71 & 0.65 \\\\\nOurs & 0.78 & 0.70 \\\\\n"
    "\\end{tabular}\n\\caption{Main results.}\\label{tab:main}\n\\end{table}\n"
    "Second paragraph."
)


@pytest.mark.parametrize(
    "old, new",
    [
        ("[width=\\linewidth]", "[width=0.8\\linewidth]"),
        (
            "\\begin{tabular}{lcc}",
            "\\resizebox{\\linewidth}{!}{\\begin{tabular}{l|cc}",
        ),
        ("\\begin{figure}[t]", "\\begin{figure*}[!htbp]"),
        ("Second paragraph.", "\\vspace{-2mm}\n{\\small Second paragraph.}"),
        (
            "\\centering\n\\begin{tabular}",
            "\\setlength{\\tabcolsep}{4pt}\n\\centering\n\\begin{tabular}",
        ),
        (
            "Method & Acc & F1 \\\\\n",
            "\\toprule\nMethod & Acc & F1 \\\\\n\\cmidrule(lr){2-3}\n",
        ),
    ],
    ids=["width", "resizebox", "placement", "spacing", "tabcolsep", "table_rules"],
)
def test_a_layout_change_keeps_the_content(old, new):
    candidate = FORMAT_PAPER.replace(old, new)
    if "resizebox" in new:
        candidate = candidate.replace("\\end{tabular}", "\\end{tabular}}")
    if "figure*" in new:
        candidate = candidate.replace("\\end{figure}", "\\end{figure*}")

    assert (
        check(FORMAT_PAPER, candidate, stage="format", files=["figures/loss.png"]) == ()
    )


def test_a_float_may_move_to_another_paragraph():
    start = FORMAT_PAPER.index("\\begin{figure}")
    end = FORMAT_PAPER.index("\\end{figure}") + len("\\end{figure}")
    figure = FORMAT_PAPER[start:end]
    moved = (FORMAT_PAPER[:start] + FORMAT_PAPER[end:]).replace(
        "Second paragraph.", f"Second paragraph.\n{figure}"
    )

    assert check(FORMAT_PAPER, moved, stage="format", files=["figures/loss.png"]) == ()


@pytest.mark.parametrize(
    "old, new, kind",
    [
        ("Accuracy is 0.78", "Accuracy is 0.79", "main_tokens"),
        ("loss is -0.12", "loss is 0.12", "main_tokens"),
        ("A beats B", "B beats A", "main_tokens"),
        ("\\citep{Good}", "\\citep{Hu2022Lora}", "main_tokens"),
        ("Table~\\ref{tab:main}", "Table~\\ref{tab:other}", "main_tokens"),
        ("Base & 0.71 & 0.65", "Base & 0.65 & 0.71", "float_tokens"),
        ("\\label{fig:loss}", "\\label{fig:curve}", "float_tokens"),
        ("figures/loss.png", "figures/other.png", "float_tokens"),
        ("Training loss.", "Validation loss.", "float_tokens"),
    ],
)
def test_a_format_change_that_alters_content_is_rejected(old, new, kind):
    candidate = FORMAT_PAPER.replace(old, new)

    problems = check(
        FORMAT_PAPER,
        candidate,
        stage="format",
        files=["figures/loss.png", "figures/other.png"],
        keys=KEYS,
    )

    assert ("format_content", kind) in found(problems)


def test_content_inside_a_resizebox_is_still_content():
    wrapped = FORMAT_PAPER.replace(
        "\\begin{tabular}{lcc}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lcc}"
    ).replace("\\end{tabular}", "\\end{tabular}}")

    problems = check(
        wrapped,
        wrapped.replace("Ours & 0.78", "Ours & 0.88"),
        stage="format",
        files=["figures/loss.png"],
    )

    assert set(found(problems)) == {("format_content", "float_tokens")}


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize("stage", ["literature", "sections", "refinement", "format"])
def test_any_cut_of_a_template_is_judged_without_raising(name, stage):
    source = fill(template(name), **FILLED)
    for size in range(0, len(source), max(len(source) // 200, 1)):
        check(source, source[:size], stage=stage)


def test_a_format_change_inside_math_is_content():
    paper = ARTICLE % "The error falls as $n^{12}$ and \\(x_{ij}\\)."

    for old, new in [("n^{12}", "n^12"), ("x_{ij}", "x_ij")]:
        problems = check(paper, paper.replace(old, new), stage="format")

        assert found(problems) == [("format_content", "main_tokens")], old


GRAPHICSPATH_PAPER = (
    "\\documentclass{article}\n\\usepackage{graphicx}\n\\graphicspath{{figures/}}\n"
    "\\begin{document}\nText.\n\\begin{figure}[t]\n\\includegraphics{loss}\n"
    "\\caption{Loss.}\n\\end{figure}\n\\end{document}\n"
)
BOTH_LOSS_FILES = ["figures/loss.pdf", "loss.png"]


@pytest.mark.parametrize(
    "target, same_file",
    [("figures/loss.pdf", True), ("loss.pdf", True), ("loss.png", False)],
)
def test_the_format_signature_resolves_figures_like_graphicx(target, same_file):
    candidate = GRAPHICSPATH_PAPER.replace("{loss}", f"{{{target}}}")

    problems = check(
        GRAPHICSPATH_PAPER, candidate, stage="format", files=BOTH_LOSS_FILES
    )

    assert (problems == ()) is same_file


@pytest.mark.parametrize("stage", ["sections", "refinement", "format"])
def test_a_rewrite_may_add_a_table_package_but_not_change_an_existing_one(stage):
    paper = fill(template("iclr2025"), **FILLED)

    added = paper.replace(
        "\\usepackage{url}", "\\usepackage{url}\n\\usepackage{booktabs}"
    )
    changed = paper.replace("\\usepackage{url}", "\\usepackage[hyphens]{url}")

    assert check(paper, added, stage=stage) == ()
    assert found(check(paper, changed, stage=stage)) == [("protected", "preamble")]


def test_the_literature_writer_may_not_add_packages():
    source = template("iclr2025")
    literature = fill(source, Introduction="Adapters are cheap.").replace(
        "\\usepackage{url}", "\\usepackage{url}\n\\usepackage{booktabs}"
    )

    assert ("protected", "preamble") in found(
        check(source, literature, stage="literature")
    )


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_a_writer_must_fill_the_sections_it_owns(name):
    source = template(name)
    literature = fill(source, **{"Related work": "Prior work is related."})
    sections = fill(
        fill(
            source,
            Introduction="Adapters are cheap.",
            **{"Related work": "Prior work is related."},
        ),
        **{key: value for key, value in FILLED.items() if key != "Methodology"},
    )

    assert ("completeness", "unfilled") in found(
        check(source, literature, stage="literature")
    )
    problems = check(
        literature.replace("Introduction here.", "Adapters are cheap."),
        sections,
        stage="sections",
    )
    assert found(problems) == [("completeness", "unfilled")]
    assert "Methodology" in problems[0].message


def test_an_iclr_draft_may_load_graphicx_for_its_figures_but_not_in_draft_mode():
    literature = fill(
        template("iclr2025"),
        Introduction="Adapters are cheap.",
        **{"Related work": "Prior work is related."},
    )
    figure = (
        "\\begin{figure}[t]\n\\includegraphics[width=\\linewidth]{figures/plot.png}\n"
        "\\caption{Accuracy.}\n\\end{figure}"
    )
    draft = fill(
        literature,
        **{**FILLED, "Experimental setup, results, and analysis": figure},
    ).replace("\\usepackage{url}", "\\usepackage{url}\n\\usepackage{graphicx}")

    assert check(literature, draft, stage="sections", files=["figures/plot.png"]) == ()
    draft_mode = draft.replace(
        "\\usepackage{graphicx}", "\\usepackage[draft]{graphicx}"
    )
    assert found(
        check(literature, draft_mode, stage="sections", files=["figures/plot.png"])
    ) == [("protected", "preamble")]


def literature_draft(name):
    return fill(
        template(name),
        Introduction="Adapters are cheap.",
        **{"Related work": "Prior work is related."},
    )


def section_draft(name):
    return fill(
        literature_draft(name),
        **{
            key: value
            for key, value in FILLED.items()
            if key not in ("Introduction", "Related work")
        },
    )


def without_section(source, title, until):
    start = source.index(f"\\section{{{title}}}")
    return source[:start] + source[source.index(until, start) :]


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_a_section_draft_may_not_delete_the_sections_it_had_to_fill(name):
    draft = without_section(section_draft(name), "Methodology", "\\section{Conclusion}")
    tail = "{\n    \\small" if name == "cvpr2025" else "%%%%%%%%% REFERENCES"
    draft = without_section(draft, "Conclusion", tail)

    problems = check(literature_draft(name), draft, stage="sections")

    assert found(problems) == [("completeness", "missing")] * 3
    assert {"Methodology", "Experiments", "Conclusion"} == {
        title
        for problem in problems
        for title in ("Methodology", "Experiments", "Conclusion")
        if f"'{title}'" in problem.message
    }


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_a_section_may_be_renamed_only_when_its_label_stays(name):
    renamed = section_draft(name).replace("\\section{Methodology}", "\\section{Method}")

    assert check(literature_draft(name), renamed, stage="sections") == ()
    unlabelled = renamed.replace("\\label{sec:method}\n", "")
    assert found(check(literature_draft(name), unlabelled, stage="sections")) == [
        ("completeness", "missing")
    ]


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_a_written_appendix_is_protected_but_a_new_one_is_allowed(name):
    appendix = "\\appendix\n\\section{Extra Results}\nThe mean is 2.\n\\end{document}"
    original = literature_draft(name).replace("\\end{document}", appendix)
    draft = section_draft(name).replace("\\end{document}", appendix)

    assert check(original, draft, stage="sections") == ()
    assert ("protected", "section") in found(
        check(
            original,
            draft.replace("The mean is 2.", "The mean is 3."),
            stage="sections",
        )
    )
    assert ("protected", "section") in found(
        check(
            original,
            draft.replace("\\section{Extra Results}\nThe mean is 2.\n", ""),
            stage="sections",
        )
    )
    added = draft.replace(
        "\\end{document}", "\\section{Proofs}\nA proof.\n\\end{document}"
    )
    assert check(original, added, stage="sections") == ()


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_verbatim_text_is_content(name):
    paper = section_draft(name).replace(
        "We mask most adapter weights.",
        "We use \\verb|0.1| dropout.\n\\begin{verbatim}\nlr = 0.2\n\\end{verbatim}",
    )

    for old, new in [("\\verb|0.1|", "\\verb|9.9|"), ("lr = 0.2", "lr = 0.6")]:
        changed = paper.replace(old, new)

        assert found(check(paper, changed, stage="format")) == [
            ("format_content", "main_tokens")
        ], old
        assert ("protected", "section") in found(
            check(paper, changed, stage="sections")
        ), old


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_a_percent_inside_a_url_is_part_of_the_url(name):
    paper = section_draft(name).replace(
        "We mask most adapter weights.",
        "Data is at \\url{https://example.org/ICLR%20Data} and "
        "\\href{https://example.org/a%20b}{the mirror}.",
    )

    for stage in ("sections", "refinement"):
        assert check(literature_draft(name), paper, stage=stage) == ()
    moved = paper.replace("ICLR%20Data", "ICLR%21Data")
    assert found(check(paper, moved, stage="format")) == [
        ("format_content", "main_tokens")
    ]


def test_a_comment_ends_its_line_without_a_space():
    split_key = ARTICLE % "Adapters \\citep{Good,%\n  Hu2022%\nLora} help."

    assert check(split_key, split_key) == ()
    joined = (ARTICLE % "Adapters help a lot.").replace("help a lot", "help a%\nlot")
    assert found(check(ARTICLE % "Adapters help a lot.", joined, stage="format")) == [
        ("format_content", "main_tokens")
    ]


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_a_comment_that_joins_two_written_words_changes_the_section(name):
    literature = literature_draft(name)
    joined = section_draft(name).replace("Adapters are cheap.", "Adapters are%\ncheap.")

    assert ("protected", "section") in found(
        check(literature, joined, stage="sections")
    )


def with_table(name, spec):
    table = (
        f"\\begin{{table}}[t]\n\\begin{{tabular}}{{{spec}}}\n"
        "\\multicolumn{2}{c}{Accuracy} \\\\\nBase & 71 \\\\\nOurs & 78 \\\\\n"
        "\\end{tabular}\n\\caption{Results.}\n\\end{table}"
    )
    return section_draft(name).replace("We mask most adapter weights.", table)


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "old, new",
    [("lr@{\\%}", "lr"), ("lr", "l>{-}r"), ("l!{:}r", "l|r"), ("lr<{$\\star$}", "lr")],
    ids=["suffix", "prefix", "separator", "after"],
)
def test_a_column_spec_that_prints_text_is_content(name, old, new):
    problems = check(with_table(name, old), with_table(name, new), stage="format")

    assert found(problems) == [("format_content", "float_tokens")] * 2


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "old, new",
    [
        ("lr", "l|r"),
        ("lp{2cm}", "lp{3cm}"),
        ("lr", "*{1}{l}r"),
        ("lr@{\\%}", "l|r@{\\%}"),
    ],
    ids=["rule", "width", "repeat", "rule_keeps_suffix"],
)
def test_a_presentational_column_change_keeps_the_content(name, old, new):
    assert check(with_table(name, old), with_table(name, new), stage="format") == ()


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_argument_boundaries_of_text_commands_are_content(name):
    paper = section_draft(name).replace(
        "We mask most adapter weights.", "We use 10\\textsuperscript{12} tokens."
    )

    changed = paper.replace("\\textsuperscript{12}", "\\textsuperscript12")
    assert found(check(paper, changed, stage="format")) == [
        ("format_content", "main_tokens")
    ]
    multicolumn = with_table(name, "lr").replace(
        "\\multicolumn{2}{c}", "\\multicolumn{2}{l}"
    )
    assert check(with_table(name, "lr"), multicolumn, stage="format") == ()


def three_column_table(name, spec, multicolumn="c"):
    table = (
        f"\\begin{{table}}[t]\n\\begin{{tabular}}{{{spec}}}\n"
        f"\\multicolumn{{3}}{{{multicolumn}}}{{Accuracy}} \\\\\n"
        "A & 2 & 5 \\\\\nB & 7 & 9 \\\\\n\\end{tabular}\n"
        "\\caption{Score change.}\n\\end{table}"
    )
    return section_draft(name).replace("We mask most adapter weights.", table)


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "spec, multicolumn",
    [("@{}lrr@{}", "c"), ("l@{\\hspace{2pt}}rr", "c"), ("lrr", "@{}c@{}")],
    ids=["outer_padding", "spacing_only", "multicolumn_padding"],
)
def test_a_column_operand_that_prints_nothing_is_layout(name, spec, multicolumn):
    original = three_column_table(name, "lrr")
    candidate = three_column_table(name, spec, multicolumn)

    assert check(original, candidate, stage="format") == ()


TABULAR = "\\begin{tabular}{lrr}\nA & 2 & 5 \\\\\nB & 7 & 9 \\\\\n\\end{tabular}"


def with_layout(name, layout, table=TABULAR):
    return section_draft(name).replace(
        "We mask most adapter weights.", layout.replace("TABLE", table)
    )


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "layout",
    [
        "\\begin{table}[t]\n\\caption{Score change.}\nTABLE\n\\end{table}",
        "\\paragraph{Training.}\nTABLE",
    ],
    ids=["after_caption", "after_paragraph"],
)
def test_a_scoped_size_after_a_command_argument_is_layout(name, layout):
    original = with_layout(name, layout)
    candidate = with_layout(name, layout, "{\\small\n" + TABULAR + "\n}")

    assert check(original, candidate, stage="format") == ()


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "old, new",
    [
        ("\\multirow{2}{*}{Ours}", "\\multirow{2}{*}Ours"),
        ("\\caption[Short]{Ours}", "\\caption[Short]Ours"),
        ("\\caption*{Ours}", "\\caption*Ours"),
    ],
    ids=["third_argument", "after_option", "after_star"],
)
def test_every_argument_of_a_command_keeps_its_boundary(name, old, new):
    original = with_layout(name, "\\begin{table}[t]\nTABLE\nOLD\n\\end{table}")

    problems = check(
        original.replace("OLD", old), original.replace("OLD", new), stage="format"
    )

    assert found(problems) == [("format_content", "float_tokens")] * 2


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "link",
    [
        "\\href[page=2]{paper.pdf}{our results}",
        "\\href {https://example.org/data}{our data}",
        "\\href[page=2] {https://example.org/a%20b}{the mirror}",
        "\\href%\n  {https://example.org/a%20b}{the mirror}",
    ],
    ids=["option", "space", "option_space_percent", "comment"],
)
def test_a_url_argument_is_found_after_an_option_or_a_space(name, link):
    paper = section_draft(name).replace("We mask most adapter weights.", f"See {link}.")

    for stage in ("sections", "refinement"):
        assert check(literature_draft(name), paper, stage=stage) == ()


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_a_space_before_a_url_argument_is_layout(name):
    paper = section_draft(name).replace(
        "We mask most adapter weights.",
        "See \\href{https://example.org/a%20b}{our data} "
        "and \\url{https://example.org/x%20y}.",
    )
    spaced = paper.replace("\\href{", "\\href {").replace("\\url{", "\\url {")

    assert check(paper, spaced, stage="format") == ()


def bibliography_start(name):
    return "{\n    \\small" if name == "cvpr2025" else "%%%%%%%%% REFERENCES"


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize("where", ["after_prose", "beside_own_label"])
def test_one_section_does_not_stand_in_for_two(name, where):
    draft = section_draft(name)
    if where == "after_prose":
        draft = draft.replace("\\section{Conclusion}\n", "").replace(
            "Sparse adapters work.", ""
        )
    else:
        draft = without_section(draft, "Conclusion", bibliography_start(name))
        draft = draft.replace(
            "\\label{sec:experiments}",
            "\\label{sec:experiments}\\label{sec:conclusion}",
        )

    problems = check(literature_draft(name), draft, stage="sections")

    assert found(problems) == [("completeness", "missing")]
    assert "'Conclusion'" in problems[0].message


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "heading",
    [
        "\\section{Training\\label{sec:method}}",
        "\\section[Training]{Training\\label{sec:method}}",
    ],
    ids=["in_title", "after_short_title"],
)
def test_a_label_inside_the_heading_keeps_a_renamed_section(name, heading):
    renamed = section_draft(name).replace(
        "\\section{Methodology}\n\\label{sec:method}", heading
    )

    assert check(literature_draft(name), renamed, stage="sections") == ()


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "old, new",
    [("l>{-}rr", "lr>{-}r"), ("lr<{\\%}r", "lrr<{\\%}"), ("l@{:}rr", "lr@{:}r")],
    ids=["prefix", "suffix", "separator"],
)
def test_column_material_that_moves_to_another_column_is_content(name, old, new):
    problems = check(
        three_column_table(name, old), three_column_table(name, new), stage="format"
    )

    assert found(problems) == [("format_content", "float_tokens")] * 2


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_a_repeated_column_keeps_its_material_in_place(name):
    original = three_column_table(name, "l>{-}r>{-}r")
    repeated = three_column_table(name, "l*{2}{>{-}r}")

    assert check(original, repeated, stage="format") == ()


@pytest.mark.parametrize(
    "body, problem",
    [
        ("Adapters \\nocite%\n  {Bad} help.", ("citations", "unknown_citation")),
        (
            "\\includegraphics[width=\\linewidth]%\n  {missing.png}",
            ("figures", "missing_figure"),
        ),
    ],
    ids=["citation", "figure"],
)
def test_a_comment_line_before_an_argument_still_leads_to_it(body, problem):
    document = ARTICLE % body

    assert found(check(document, document)) == [problem]


VERBATIM_AFTER_COMMENT = "\\begin%\n{verbatim}\nlr = 0.2 % rate\n\\end{verbatim}"


@pytest.mark.parametrize(
    "body",
    ["\\begin%\n  {center}\nAdapters help.\n\\end{center}", VERBATIM_AFTER_COMMENT],
    ids=["center", "verbatim"],
)
def test_a_comment_line_before_an_environment_name_still_leads_to_it(body):
    document = ARTICLE % body

    assert check(document, document) == ()


def test_verbatim_begun_after_a_comment_line_keeps_its_percent_text():
    changed = VERBATIM_AFTER_COMMENT.replace("% rate", "% gain")

    problems = check(
        ARTICLE % VERBATIM_AFTER_COMMENT, ARTICLE % changed, stage="format"
    )

    assert found(problems) == [("format_content", "main_tokens")]


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "begin, end",
    [
        ("\\begin{tabular}{>{\\centering\\arraybackslash}p{2cm}rr}", "\\end{tabular}"),
        (
            "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{2cm}rr}",
            "\\end{tabular}",
        ),
        (
            "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrr}",
            "\\end{tabular*}",
        ),
    ],
    ids=["centered_paragraph", "ragged_paragraph", "stretched"],
)
def test_a_column_operand_that_only_aligns_or_spaces_is_layout(name, begin, end):
    original = three_column_table(name, "lrr")
    candidate = original.replace("\\begin{tabular}{lrr}", begin).replace(
        "\\end{tabular}", end
    )

    assert check(original, candidate, stage="format") == ()


def siunitx_table(name, spec):
    table = (
        f"\\begin{{table}}[t]\n\\begin{{tabular}}{{{spec}}}\n"
        "A & 0.246 & 0.151 \\\\\nB & 0.732 & 0.918 \\\\\n\\end{tabular}\n"
        "\\caption{Scores.}\n\\end{table}"
    )
    return section_draft(name).replace("We mask most adapter weights.", table)


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "old, new",
    [
        (
            "lS[table-format=1.3,table-auto-round]r",
            "lS[table-format=1.1,table-auto-round]r",
        ),
        ("lS[table-format=1.3]S", "lSS[table-format=1.3]"),
        ("lSS", "lrr"),
    ],
    ids=["rounding", "moved_option", "column_type"],
)
def test_a_number_format_in_a_column_spec_is_content(name, old, new):
    problems = check(siunitx_table(name, old), siunitx_table(name, new), stage="format")

    assert found(problems) == [("format_content", "float_tokens")] * 2


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_a_rule_beside_a_number_format_is_still_layout(name):
    original = siunitx_table(name, "lS[table-format=1.3]r")
    ruled = siunitx_table(name, "l|S[table-format=1.3]|r")

    assert check(original, ruled, stage="format") == ()


BOOKTABS = (
    "\\begin{table}[t]\n\\begin{tabular}{lrr}\n\\toprule\n"
    "Model & Base & Ours \\\\\n\\cmidrule(lr){2-3}\n"
    "A & 2 & 5 \\\\\n\\midrule\nB & 7 & 9 \\\\\n\\bottomrule\n"
    "\\end{tabular}\n\\caption{Score change.}\n\\end{table}"
)


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "old, new",
    [
        ("\\toprule", "\\toprule[1pt]"),
        ("\\midrule", "\\midrule[.6pt]"),
        ("\\bottomrule", "\\bottomrule[1pt]"),
        ("\\cmidrule(lr)", "\\cmidrule[.4pt](lr)"),
        ("A & 2 & 5 \\\\\n", "A & 2 & 5 \\\\\n\\addlinespace[2pt]\n"),
        ("A & 2 & 5 \\\\\n", "A & 2 & 5 \\\\\n\\addlinespace\n"),
    ],
    ids=["top", "mid", "bottom", "cmid", "space_width", "space"],
)
def test_a_booktabs_rule_width_or_row_space_is_layout(name, old, new):
    original = with_layout(name, BOOKTABS)

    assert check(original, original.replace(old, new), stage="format") == ()


MULTIROW = (
    "\\begin{table}[t]\n\\begin{tabular}{lrr}\n"
    "\\multirow{2}{*}{Test} & 2 & 5 \\\\\n & 7 & 9 \\\\\n"
    "\\end{tabular}\n\\caption{Score change.}\n\\end{table}"
)


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "new",
    [
        "\\multirow{2}{1.5cm}{Test}",
        "\\multirow[t]{2}{*}{Test}",
        "\\multirow{2}[2]{*}[-1ex]{Test}",
    ],
    ids=["width", "position", "struts_and_shift"],
)
def test_a_multirow_width_or_position_is_layout(name, new):
    original = with_layout(name, MULTIROW)
    changed = original.replace("\\multirow{2}{*}{Test}", new)

    assert check(original, changed, stage="format") == ()


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "new",
    [
        "\\multirow{2}{*}{Other}",
        "\\multirow{3}{*}{Test}",
        "\\multirow[t]{2}{1.5cm}{Other}",
    ],
    ids=["text", "span", "text_with_layout"],
)
def test_a_multirow_row_span_and_text_are_content(name, new):
    original = with_layout(name, MULTIROW)
    changed = original.replace("\\multirow{2}{*}{Test}", new)

    problems = check(original, changed, stage="format")

    assert found(problems) == [("format_content", "float_tokens")] * 2


ADJUSTBOX_FLOAT = "\\begin{table}[t]\nWRAPPED\n\\caption{Score change.}\n\\end{table}"
ADJUSTBOX = "\\begin{adjustbox}{max width=\\linewidth}\nTABLE\n\\end{adjustbox}"


def wrapped_table(name, wrapper="TABLE", package=""):
    paper = with_layout(name, ADJUSTBOX_FLOAT.replace("WRAPPED", wrapper))
    return paper.replace("\\begin{document}", f"{package}\\begin{{document}}")


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize(
    "wrapper",
    [ADJUSTBOX, "\\adjustbox{max width=\\linewidth}{TABLE}"],
    ids=["environment", "command"],
)
def test_an_adjustbox_wrapper_with_its_package_is_layout(name, wrapper):
    candidate = wrapped_table(name, wrapper, "\\usepackage{adjustbox}\n")

    assert check(wrapped_table(name), candidate, stage="format") == ()
    assert check(literature_draft(name), candidate, stage="sections") == ()


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
def test_an_adjustbox_wrapper_keeps_its_content_and_package_options_locked(name):
    package = "\\usepackage{adjustbox}\n"
    changed = wrapped_table(name, ADJUSTBOX, package).replace("A & 2 & 5", "A & 2 & 6")
    exported = wrapped_table(name, ADJUSTBOX, "\\usepackage[export]{adjustbox}\n")

    assert (
        found(check(wrapped_table(name), changed, stage="format"))
        == [("format_content", "float_tokens")] * 2
    )
    assert found(check(wrapped_table(name), exported, stage="format")) == [
        ("protected", "preamble")
    ]


ADJUSTBOX_FORMS = {
    "environment": "\\begin{adjustbox}{KEYS}\nTABLE\n\\end{adjustbox}",
    "command": "\\adjustbox{KEYS}{TABLE}",
}


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize("form", sorted(ADJUSTBOX_FORMS))
@pytest.mark.parametrize(
    "old, new",
    [
        (
            "max width=\\linewidth,caption={Accuracy 78 percent.}",
            "max width=\\linewidth,caption={Accuracy 87 percent.}",
        ),
        ("max width=\\linewidth,label=tab:acc", "max width=\\linewidth,label=tab:loss"),
        ("max width=\\linewidth", "max width=\\linewidth,discard"),
        (
            "max width=\\linewidth,caption={Accuracy, width=78}",
            "max width=\\linewidth,caption={Accuracy, width=87}",
        ),
    ],
    ids=["caption", "label", "discard", "comma_in_value"],
)
def test_an_adjustbox_key_that_changes_what_prints_is_content(name, form, old, new):
    package = "\\usepackage{adjustbox}\n"
    original = wrapped_table(name, ADJUSTBOX_FORMS[form].replace("KEYS", old), package)
    changed = wrapped_table(name, ADJUSTBOX_FORMS[form].replace("KEYS", new), package)

    problems = check(original, changed, stage="format")

    assert found(problems) == [("format_content", "float_tokens")] * 2


@pytest.mark.parametrize("name", ["cvpr2025", "iclr2025"])
@pytest.mark.parametrize("form", sorted(ADJUSTBOX_FORMS))
def test_adjustbox_sizing_and_placement_keys_are_layout(name, form):
    keys = (
        "max width=\\linewidth, max height=5cm, max totalheight=5cm, "
        "width=\\linewidth, height=3cm, totalheight=3cm, scale = 0.9, "
        "keepaspectratio, center, left, right, valign=t, raise=1pt, "
        "margin=1pt, padding={1pt 2pt}"
    )
    wrapper = ADJUSTBOX_FORMS[form].replace("KEYS", keys)
    candidate = wrapped_table(name, wrapper, "\\usepackage{adjustbox}\n")

    assert check(wrapped_table(name), candidate, stage="format") == ()

import json
import re
import time
from pathlib import Path

import pytest

from utils import llm

pytestmark = pytest.mark.usefixtures("hermetic")


@pytest.mark.parametrize(
    "response, parsed",
    [
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('Sure.\n```json\n[{"a": 1}, {"b": 2}]\n```\nDone.', [{"a": 1}, {"b": 2}]),
        ('The answer is {"a": [1, 2]} as asked.', {"a": [1, 2]}),
        ("[1, 2, 3]", [1, 2, 3]),
        ('```json\n{"a": 1, "b": [2, 3,],}\n```', {"a": 1, "b": [2, 3]}),
        ('{"a": "x\ty"}', {"a": "x\ty"}),
        ('{"path": "C:\\data"}', {"path": "C:\\data"}),
        ('```json\nnot json\n```\n{"a": 1}', {"a": 1}),
        ("[x] then {broken", None),
        ('{"a": NaN}', None),
        ("42", None),
        ('"text"', None),
        ("no json here", None),
        ("", None),
        (None, None),
        (42, None),
    ],
)
def test_parse_json(response, parsed):
    assert llm.parse_json(response) == parsed


PROBE_REPLY = r"""Here is the outline.
```json
{
  "section_plan": [
    {"subsection_title": "3.2 Optimization Objective",
     "content_bullets": [
       "Define the loss $\mathcal{L} = \frac{1}{N}\sum_i \ell(\theta)$",
       "Explain the gradient $\nabla_\theta$ and temperature $\tau$",
       "Report tail latency $p_{99}$ and replication factor $\rho$"
     ]}
  ]
}
```"""


def test_parse_json_keeps_latex_written_with_one_backslash():
    section = llm.parse_json(PROBE_REPLY)["section_plan"][0]
    assert section["content_bullets"] == [
        r"Define the loss $\mathcal{L} = \frac{1}{N}\sum_i \ell(\theta)$",
        r"Explain the gradient $\nabla_\theta$ and temperature $\tau$",
        r"Report tail latency $p_{99}$ and replication factor $\rho$",
    ]


@pytest.mark.parametrize(
    "text",
    [
        r"Use $\frac{a}{b}$",
        r"Use $\theta$",
        r"Use $\nabla f$",
        r"Use $\tau$",
        r"Use $\rho$",
        r"Use $\beta$",
        r"Use $\text{area}$",
        r"Explain the gradient $\nabla_\theta$ and temperature $\tau$",
        r"Report tail latency $p_{99}$ and replication factor $\rho$",
        r"Cite \ref{fig:a} and \underline{this}",
        r"Use \(\nabla f\) or \[\nabla g\]",
        r"Bold \textbf{this} next to $\sum_i x_i$",
        r"A 3$\times$3 grid",
        r"Pay $5 for $\theta$ and $10.50 for $\tau$",
        r"A $2\times$ speedup",
    ],
)
def test_parse_json_reads_a_latex_command_as_latex(text):
    reply = '{"bullet": "' + text + '"}'
    assert llm.parse_json(reply) == {"bullet": text}


@pytest.mark.parametrize(
    "reply, parsed",
    [
        ('{"note": "first\\nsecond"}', {"note": "first\nsecond"}),
        ('{"note": "end.\\n\\nNext"}', {"note": "end.\n\nNext"}),
        ('{"note": "a\\t1\\r\\nb"}', {"note": "a\t1\r\nb"}),
        (
            '{"eq": "$\\\\theta$", "q": "\\"x\\" \\/ \\u00e9"}',
            {"eq": "$\\theta$", "q": '"x" / é'},
        ),
        ('{"eq": "$\\\\mathcal{L}$",}', {"eq": "$\\mathcal{L}$"}),
        ('{"reason": "Accuracy\\tHigh"}', {"reason": "Accuracy\tHigh"}),
        (
            '{"eq": "\\sigma", "table": "Name\\tAccuracy"}',
            {"eq": "\\sigma", "table": "Name\tAccuracy"},
        ),
        ('{"note": "see below\\ne.g. this"}', {"note": "see below\ne.g. this"}),
        ('{"note": "steps:\\ni) first"}', {"note": "steps:\ni) first"}),
        (
            '{"note": "We save $5 per run\\nand $10 overall"}',
            {"note": "We save $5 per run\nand $10 overall"},
        ),
        (
            '{"eq": "\\\\begin{align}\\nL &= 1\\n\\\\end{align}"}',
            {"eq": "\\begin{align}\nL &= 1\n\\end{align}"},
        ),
    ],
)
def test_parse_json_keeps_json_escapes_that_are_not_latex(reply, parsed):
    assert llm.parse_json(reply) == parsed


@pytest.mark.parametrize(
    "value",
    [
        {"note": "First line\nnext line\n\tindented"},
        {"eq": "Let\nu_i = v_i + 1"},
        {"note": "See the bound in\neq. (3)"},
        {"table": "model\taccuracy\nours\t0.91"},
        {"code": "def f(x):\n\treturn x"},
        {"eq": "\\begin{align}\nu_i &= v_i + 1 \\\\\nw_i &= 2\n\\end{align}"},
        {"note": "We save $5 per run\nat most $10 overall"},
        {"note": "Costs \\$5 per run\nat most \\$10"},
        {"table": "$a$\t$b$\n$\\alpha$\tA"},
        {"table": "ours\t$5\nbase\tan $\\alpha$ fit"},
        {"note": "Cost $5\nat $p=0.1$."},
        {"table": "Price ($)\test. ($)"},
        {"note": "Pay $5 $\\alpha$ then\nat $x$"},
        {"note": "$5 a day\nat $10"},
        {"code": "echo $USER\nat $time"},
        {"eq": "$1/x$\nat $x$"},
        {"note": "From $10.50 a\nat US$3 each"},
        {"note": "$5 per run\nat ($x$)"},
        {"code": 'echo $USER\nat "$time"'},
        {"eq": "$$x \ne y$$"},
        {"eq": "$$\nu_i = v_i$$"},
        {"eq": "$$\ne^{x}$$"},
        {"eq": "$$\nat^2+bt+c=0$$"},
        {"eq": "\\[\nu_i = v_i\\]"},
        {"eq": "$\\theta + \\nabla f$ and \\textbf{x}"},
        ["line\r\nrest", '\u00e9 "quoted" / slash'],
    ],
)
def test_parse_json_returns_what_json_dumps_wrote(value):
    assert llm.parse_json(json.dumps(value)) == value


@pytest.mark.parametrize(
    "reply, parsed",
    [
        (
            '{"b": "The gradient \\nabla f, then \\noindent"}',
            {"b": "The gradient \nabla f, then \noindent"},
        ),
        (
            '{"b": "Minimize \\norm{w} with \\nicefrac{1}{2}"}',
            {"b": "Minimize \norm{w} with \nicefrac{1}{2}"},
        ),
        (
            '{"b": "Scale with \\textwidth in \\begin{table}"}',
            {"b": "Scale with \textwidth in \\begin{table}"},
        ),
        (
            '{"b": "Tensors \\tA and \\tZ in \\mathcal{T}"}',
            {"b": "Tensors \tA and \tZ in \\mathcal{T}"},
        ),
        (
            '{"b": "\\begin{equation}\\nabla_\\theta L\\end{equation}"}',
            {"b": "\\begin{equation}\nabla_\theta L\\end{equation}"},
        ),
    ],
)
def test_outside_math_a_newline_tab_or_return_escape_keeps_its_json_meaning(
    reply, parsed
):
    assert llm.parse_json(reply) == parsed


def test_latex_in_one_field_never_changes_a_table_in_another():
    reply = '{"bullets": ["Estimate $\\sigma$.", "method\\tA\\tB"]}'
    assert llm.parse_json(reply) == {"bullets": ["Estimate $\\sigma$.", "method\tA\tB"]}


@pytest.mark.parametrize(
    "reply",
    [
        json.dumps({"eq": "$x+\nu_i$"}),
        json.dumps({"eq": "$a\ni b$"}),
        '{"eq": "$\\nu$"}',
        '{"eq": "$a \\to b$"}',
        '{"eq": "$\\rx + \\tA$"}',
        '{"eq": "$\\theta\\n+\\nu$"}',
        '{"eq": "$2\\nu$"}',
    ],
)
def test_a_tab_newline_or_return_before_one_letter_in_math_is_rejected(reply):
    assert llm.parse_json(reply) is None


def test_display_math_is_repaired_when_the_reply_shows_one_backslash_latex():
    reply = r'{"a": "$$\nabla f = 0$$", "b": "Use $\frac{1}{2}$"}'
    assert llm.parse_json(reply) == {
        "a": r"$$\nabla f = 0$$",
        "b": r"Use $\frac{1}{2}$",
    }


@pytest.mark.parametrize(
    "reply, parsed",
    [
        (r'{"a": "$$\nabla f = 0$$"}', {"a": "$$\nabla f = 0$$"}),
        (
            r'{"a": "$$\nu_i = v_i$$", "b": "$\frac{1}{2}$"}',
            {"a": "$$\nu_i = v_i$$", "b": r"$\frac{1}{2}$"},
        ),
    ],
)
def test_display_math_never_rejects_and_needs_evidence_to_repair(reply, parsed):
    assert llm.parse_json(reply) == parsed


def test_parse_json_prefers_an_object_to_a_citation_marker():
    reply = 'THOUGHT: The gains over [1] are convincing.\n{"Overall": 7}'
    assert llm.parse_json(reply) == {"Overall": 7}


def test_parse_json_reads_no_object_from_a_citation_marker_alone():
    assert llm.parse_json("See [1].") is None


def test_parse_json_never_searches_complete_json_for_fragments():
    assert llm.parse_json(json.dumps(["```json {} ```"])) == ["```json {} ```"]


@pytest.mark.parametrize(
    "reply, parsed",
    [
        ('```json\n[1]\n```\n{"Overall": 7}', {"Overall": 7}),
        ('```json\n["```"]\n```', ["```"]),
        ('A: ["```json {} ```", "\\u0007"]', None),
        ('{} {"s": "\\u0007"}', None),
        ('{} {"s": "$\\nu$"}', None),
    ],
)
def test_parse_json_weighs_every_candidate_and_reads_fences_outside_strings(
    reply, parsed
):
    assert llm.parse_json(reply) == parsed


def test_a_line_break_before_a_formula_leaves_its_dollar_unescaped():
    assert llm.parse_json(r'{"s": "a\\\\$\theta$"}') == {"s": r"a\\$\theta$"}


def test_parse_json_rejects_a_control_character_behind_a_repeated_key():
    assert llm.parse_json(json.dumps({"\b": "\x07", "\\b": 2})) is None


def test_parse_json_rejects_an_ambiguous_value_behind_a_repeated_key():
    assert llm.parse_json(r'{"x": "$\nu$", "x": 1}') is None


def test_parse_json_checks_repeated_keys_in_linear_time():
    depth = 100
    reply = '{"x": 0, "x": ' * depth + "[0" + ",0" * 100_000 + "]" + "}" * depth
    started = time.perf_counter()
    assert llm.parse_json(reply) is not None
    assert time.perf_counter() - started < 0.5


def test_a_fence_inside_a_json_string_is_never_a_candidate():
    reply = 'A: {"s": "\n```json\n{}\n```\n"}'
    assert llm.parse_json(reply) == {"s": "\n```json\n{}\n```\n"}


def test_a_deeply_nested_fragment_never_crashes_the_parser():
    assert llm.parse_json("{} " + "[" * 500 + "0" + "]" * 500) == {}


def test_parse_json_rejects_a_control_character_hidden_behind_a_math_key():
    assert llm.parse_json('{"$\\theta$": "\\u0007", "$\\\\theta$": 2}') is None


def test_backspace_and_form_feed_escapes_are_read_as_latex():
    assert llm.parse_json('{"a\\f": "x\\b"}') == {"a\\f": "x\\b"}


def template_macros():
    templates = Path(__file__).resolve().parents[1] / "templates"
    definitions = [
        r"\\(?:re)?newcommand\*?\s*\{?\s*\\([A-Za-z]+)",
        r"\\providecommand\*?\s*\{?\s*\\([A-Za-z]+)",
        r"\\[gex]?def\s*\\([A-Za-z]+)",
        r"\\DeclareMathOperator\*?\s*\{\s*\\([A-Za-z]+)\s*\}",
    ]
    names = set()
    for path in [*templates.glob("*/*.tex"), *templates.glob("*/*.sty")]:
        text = path.read_text(encoding="utf-8", errors="replace")
        for definition in definitions:
            names |= set(re.findall(definition, text))
    return sorted(names)


@pytest.mark.parametrize("prefix, lead", [("", ""), ("Price $5. Use ", ""), ("", "2")])
def test_a_template_macro_in_math_round_trips_or_is_rejected(prefix, lead):
    changed = [
        name
        for name in template_macros()
        if llm.parse_json('{"m": "' + prefix + "$" + lead + "\\" + name + '$"}')
        not in (None, {"m": prefix + "$" + lead + "\\" + name + "$"})
    ]
    assert changed == []


def test_parse_json_reads_an_unterminated_string_in_linear_time():
    reply = '{"s": "' + '\\"' * 16000
    started = time.perf_counter()
    assert llm.parse_json(reply) is None
    assert time.perf_counter() - started < 0.5


@pytest.mark.parametrize("opener", ["\\(", "\\[", "$$"])
def test_parse_json_finds_math_in_linear_time(opener):
    reply = json.dumps({"v": opener * 20000})
    started = time.perf_counter()
    assert llm.parse_json(reply) == {"v": opener * 20000}
    assert time.perf_counter() - started < 0.5


@pytest.mark.parametrize(
    "reply",
    ['{"a": "x\\u0008y"}', '{"a": ["bell\\u0007"]}', '{"a": "x\\u000cy"}'],
)
def test_parse_json_rejects_a_string_that_decodes_to_a_control_character(reply):
    assert llm.parse_json(reply) is None


@pytest.mark.parametrize(
    "reply",
    [
        '[{"winner": "paper_1"}, "bad\\u0007"]',
        '[Verdict]\n[{"winner": "paper_1"}, "bad\\u0007"]',
    ],
)
def test_parse_json_never_salvages_part_of_a_rejected_reply(reply):
    assert llm.parse_json(reply) is None


@pytest.mark.parametrize(
    "response, latex",
    [
        ("```latex\n\\section{Intro}\n```", "\\section{Intro}"),
        (
            "Here it is:\n```latex\n  \\begin{abstract}x\\end{abstract}  \n```\nThanks.",
            "\\begin{abstract}x\\end{abstract}",
        ),
        ("```latex\na\n```\n```latex\nb\n```", "a"),
        ("  \\section{Bare}  ", None),
        ("I'm sorry, but I can't help with that.", None),
        ("```latex\nunclosed", None),
        ("```latex\n\\section{partial}\n```json\n{}", None),
        ("```latex\n\\section{partial}\n```json\n{}\n```", None),
        ("```latex\n\\section{partial}\n``` json\n{}\n```", None),
        ("```latex\n  \n```", None),
        ("I can't help with that. Wrap the paper in ```latex ...```", None),
        ("```latexmk\n-pdf paper.tex\n```", None),
        (
            "```latex\n\\verb|```| marks code\n\\section{A}\n```",
            "\\verb|```| marks code\n\\section{A}",
        ),
        ("```latex\n```\n```latex\n\\section{A}\n```", "\\section{A}"),
    ],
)
def test_parse_latex(response, latex):
    assert llm.parse_latex(response) == latex


@pytest.mark.parametrize(
    "reply",
    ["```latex\n" + " " * 2048, "```latex\n```" + " " * 32768 + "`"],
)
def test_parse_latex_rejects_an_unclosed_fence_in_linear_time(reply):
    started = time.perf_counter()
    assert llm.parse_latex(reply) is None
    assert time.perf_counter() - started < 0.5


@pytest.mark.parametrize("separator", ["\u2028", "\n"])
def test_a_fence_inside_a_worklog_string_is_never_the_paper(separator):
    plan = separator.join(["example", "```latex", "DECOY", "```", "end"])
    worklog = '{"plan": "' + plan + '"}'
    reply = f"```json\n{worklog}\n```\n```latex\n\\section{{Real}}\n```"
    assert json.loads(llm.parse_json_and_latex(reply))["latex"] == "\\section{Real}"


@pytest.mark.parametrize(
    "response, result, printed",
    [
        (
            'Log:\n```json\n{"step": 1}\n```\nPaper:\n```latex\n\\section{A}\n```',
            '{"json": {"step": 1}, "latex": "\\\\section{A}"}',
            "",
        ),
        (
            "```json\n{bad}\n```\n```latex\nx\n```",
            '{"json": {"error": "Invalid JSON format returned"}, "latex": "x"}',
            " >> Error: Failed to parse JSON worklog from response.\n",
        ),
        ("```latex\nx\n```", '{"json": null, "latex": "x"}', ""),
        ("no fences", None, ""),
        ('```json\n{"step": 1}\n```\n```latex\n\\section{A}', None, ""),
        ('```json\n{"step": 1}\n```\n```latex\n\n```', None, ""),
        (
            '```json\n{"plan": "keep ```latex x```"}\n```\n```latex\n\\section{Real}\n```',
            '{"json": {"plan": "keep ```latex x```"}, "latex": "\\\\section{Real}"}',
            "",
        ),
    ],
)
def test_parse_json_and_latex_needs_a_closed_latex_fence(
    capsys, response, result, printed
):
    assert llm.parse_json_and_latex(response) == result
    assert capsys.readouterr().out == printed

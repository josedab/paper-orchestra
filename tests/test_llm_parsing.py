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
        r"Use $\theta$ in $\mathcal{L}$",
        r"Use $\nabla f$ in $\mathcal{L}$",
        r"Use $\tau$ and $\sigma$",
        r"Use $\rho$ and $\sigma$",
        r"Use $\beta$",
        r"Use $\text{area}$ and $\sigma$",
        r"Scale with \textwidth inside \begin{table}",
        r"Cite \ref{fig:a} and \underline{this}",
        r"Use \(\nabla f\) or \[\nabla g\]",
        r"The gradient \nabla f, then \noindent and \cite{x}",
        r"\begin{equation}\nabla_\theta L = 0\end{equation}",
        r"Color it with \textcolor{red}{x} after \newcommand{\R}{x}",
        r"Minimize \norm{w} with \nicefrac{1}{2} and \sum_i",
        r"Tensors \tA and \tZ in \mathcal{T}",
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
        {"eq": "$\\theta + \\nabla f$ and \\textbf{x}"},
        ["line\r\nrest", '\u00e9 "quoted" / slash'],
    ],
)
def test_parse_json_returns_what_json_dumps_wrote(value):
    assert llm.parse_json(json.dumps(value)) == value


def test_a_reply_without_one_backslash_latex_reads_as_json_says():
    reply = '{"b": "Use $\\theta$ or \\nabla f"}'
    assert llm.parse_json(reply) == {"b": "Use $\theta$ or \nabla f"}


def test_backspace_and_form_feed_escapes_are_read_as_latex():
    assert llm.parse_json('{"a\\f": "x\\b"}') == {"a\\f": "x\\b"}


def template_macros():
    templates = Path(__file__).resolve().parents[1] / "templates"
    names = set()
    for path in [*templates.glob("*/*.tex"), *templates.glob("*/*.sty")]:
        text = path.read_text(encoding="utf-8", errors="replace")
        names |= set(
            re.findall(
                r"\\(?:(?:re)?newcommand|providecommand)\*?\{?\\([A-Za-z]+)", text
            )
        )
        names |= set(re.findall(r"\\def\\([A-Za-z]+)", text))
        names |= set(re.findall(r"\\DeclareMathOperator\*?\{\\([A-Za-z]+)\}", text))
    return sorted(names)


def test_parse_json_keeps_the_template_macros_written_with_one_backslash():
    text = " ".join("\\" + name for name in template_macros())
    assert llm.parse_json('{"macros": "' + text + '"}') == {"macros": text}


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

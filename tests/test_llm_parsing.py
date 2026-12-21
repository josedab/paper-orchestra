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
        ('{"a": "x\ty"}', {"a": "xy"}),
        ('{"path": "C:\\data"}', {"path": "C:\\data"}),
        ('```json\nnot json\n```\n{"a": 1}', {"a": 1}),
        ("[x] then {broken", None),
        ("no json here", None),
        ("", None),
        (None, None),
        (42, None),
    ],
)
def test_parse_json(response, parsed):
    assert llm.parse_json(response) == parsed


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
        ("```latex\n  \n```", None),
    ],
)
def test_parse_latex(response, latex):
    assert llm.parse_latex(response) == latex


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
    ],
)
def test_parse_json_and_latex_needs_a_closed_latex_fence(
    capsys, response, result, printed
):
    assert llm.parse_json_and_latex(response) == result
    assert capsys.readouterr().out == printed

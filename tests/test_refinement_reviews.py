import json
from pathlib import Path

import pytest

from methods.agents import content_refinement_agent
from methods.agents.content_refinement_agent import ContentRefinementAgent
from utils import llm

pytestmark = pytest.mark.usefixtures("hermetic")
DRAFT = "\\documentclass{article}\\begin{document}draft\\end{document}"
GOOD = {"Overall": 5, "Soundness": 3}
UNAVAILABLE = llm.CallFailed(llm.parse_model("gemini:fake"), 5, False, "503")
NO_ISSUES = {"figure_and_tables": {}, "other_issues": []}
REPLIES = {
    "refinement": json.dumps({"json": {"plan": "revise"}, "latex": "revised tex"}),
    "formatting_review": NO_ISSUES,
    "formatting_fix": "```latex\nformatted\n```",
}


def run_refinement(tmp_path, monkeypatch, reviews, failures={}, replies={}):
    reviews = iter(reviews)
    calls = {
        llm.parse_json_and_latex: "refinement",
        llm.parse_json: "formatting_review",
        None: "formatting_fix",
    }

    def review(text, model_name):
        outcome = next(reviews)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def generate(model, parts, **kwargs):
        call = calls[kwargs.get("parse")]
        if call in failures:
            raise failures[call]
        return {**REPLIES, **replies}[call]

    for name, stub in {
        "compile_latex": lambda cwd, pdf, name: Path(pdf).write_bytes(b"%PDF"),
        "pdf_to_grid_images": lambda pdf, output_dir: [],
        "load_paper": lambda pdf_path: "paper text",
        "perform_review_agentreview": review,
    }.items():
        monkeypatch.setattr(content_refinement_agent, name, stub)
    monkeypatch.setattr(content_refinement_agent.llm, "generate", generate)
    for name in ("log.md", "citation_map.json", "guidelines.md"):
        (tmp_path / name).write_text(name)
    (tmp_path / "draft.tex").write_text(DRAFT)
    agent = ContentRefinementAgent(
        str(tmp_path / "log.md"),
        str(tmp_path / "citation_map.json"),
        str(tmp_path / "guidelines.md"),
        max_reflections=1,
        work_dir=str(tmp_path / "work"),
    )
    agent.run(str(tmp_path / "draft.tex"))
    return agent


@pytest.mark.xfail(strict=True, reason="a failed review scores zero and can win")
@pytest.mark.parametrize(
    "reviews, outcomes",
    [
        ([UNAVAILABLE, GOOD], []),
        ([{"Soundness": 3}, GOOD], []),
        ([UNAVAILABLE, UNAVAILABLE], []),
        ([GOOD, UNAVAILABLE], ["REJECTED_NO_VERDICT"]),
        ([GOOD, {"Overall": 11, "Soundness": 4}], ["REJECTED_NO_VERDICT"]),
    ],
    ids=[
        "baseline_fails",
        "baseline_has_no_overall",
        "both_fail",
        "candidate_fails",
        "candidate_overall_out_of_range",
    ],
)
def test_a_failed_review_never_accepts_a_revision(
    tmp_path, monkeypatch, reviews, outcomes
):
    agent = run_refinement(tmp_path, monkeypatch, reviews)

    assert [entry["outcome"] for entry in agent.worklogs.values()] == outcomes
    assert agent.current_tex == DRAFT
    assert agent.outcome.details == {
        "reviews_failed": 1,
        "revisions_attempted": len(outcomes),
        "revisions_accepted": 0,
    }


@pytest.mark.xfail(strict=True, reason="refinement swallows a ConfigError")
@pytest.mark.parametrize(
    "failing_call", ["review", "refinement", "formatting_review", "formatting_fix"]
)
def test_a_config_error_reaches_the_caller(tmp_path, monkeypatch, failing_call):
    misconfigured = llm.ConfigError("Missing GEMINI_API_KEY.")
    issue = {"Figure 1": {"detected_issue": "too wide", "suggested_fix": "scale"}}

    with pytest.raises(llm.ConfigError, match="GEMINI_API_KEY"):
        run_refinement(
            tmp_path,
            monkeypatch,
            [misconfigured] if failing_call == "review" else [GOOD, GOOD],
            failures={} if failing_call == "review" else {failing_call: misconfigured},
            replies={"formatting_review": {"figure_and_tables": issue}},
        )


@pytest.mark.xfail(strict=True, reason="a failed formatting review reads as no issues")
def test_a_failed_formatting_review_is_not_read_as_no_issues(
    tmp_path, monkeypatch, capsys
):
    agent = run_refinement(
        tmp_path,
        monkeypatch,
        [GOOD, GOOD],
        failures={"formatting_review": UNAVAILABLE},
    )

    assert "No critical formatting issues found" not in capsys.readouterr().out
    assert agent.outcome.details["reviews_failed"] == 1


@pytest.mark.xfail(strict=True, reason="a missing input reads as empty text")
def test_a_missing_input_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(
        content_refinement_agent, "compile_latex", lambda cwd, pdf, name: None
    )
    (tmp_path / "draft.tex").write_text(DRAFT)
    agent = ContentRefinementAgent(
        str(tmp_path / "log.md"),
        str(tmp_path / "citation_map.json"),
        str(tmp_path / "guidelines.md"),
        work_dir=str(tmp_path / "work"),
    )

    with pytest.raises(FileNotFoundError):
        agent.run(str(tmp_path / "draft.tex"))

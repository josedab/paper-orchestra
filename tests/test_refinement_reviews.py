import json

import pytest

from autoraters import agent_review
from methods.agents import content_refinement_agent
from methods.agents.content_refinement_agent import ContentRefinementAgent
from utils import llm
from utils.llm import _core

pytestmark = pytest.mark.usefixtures("hermetic", "fake_tex")
DRAFT = "\\documentclass{article}\\begin{document}draft\\end{document}"
REVISED = DRAFT.replace("draft", "revised")
FORMATTED = REVISED.replace("revised", "\\noindent revised")
GOOD = {"Overall": 5, "Soundness": 3}
UNAVAILABLE = llm.CallFailed(llm.parse_model("gemini:fake"), 5, False, "503")
NO_ISSUES = {"figure_and_tables": {}, "other_issues": []}
REPLIES = {
    "refinement": json.dumps({"json": {"plan": "revise"}, "latex": REVISED}),
    "formatting_review": NO_ISSUES,
    "formatting_fix": f"```latex\n{FORMATTED}\n```",
}


def run_refinement(
    tmp_path,
    monkeypatch,
    reviews,
    failures={},
    replies={},
    max_reflections=1,
):
    reviews = iter(reviews)
    calls = {
        llm.parse_json_and_latex: "refinement",
        llm.parse_json: "formatting_review",
        None: "formatting_fix",
        llm.parse_latex: "formatting_fix",
    }

    def review(text, model_name):
        outcome = next(reviews)
        if isinstance(outcome, Exception):
            raise outcome
        if callable(outcome):
            return outcome(text, model_name)
        return outcome

    def generate(model, parts, **kwargs):
        parse = kwargs.get("parse")
        call = calls[parse]
        if call in failures:
            raise failures[call]
        reply = {**REPLIES, **replies}[call]
        return parse(reply) if parse is llm.parse_latex else reply

    for name, stub in {
        "pdf_to_grid_images": lambda pdf, output_dir: [],
        "load_paper": lambda pdf_path: "paper text",
        "perform_review_agentreview": review,
        "compare_versions": lambda first, second, log, model_name: (
            "B" if first == DRAFT else "A"
        ),
    }.items():
        monkeypatch.setattr(content_refinement_agent, name, stub)
    monkeypatch.setattr(content_refinement_agent.llm, "generate", generate)
    for name in ("log.md", "guidelines.md"):
        (tmp_path / name).write_text(name)
    (tmp_path / "citation_map.json").write_text("{}")
    (tmp_path / "draft.tex").write_text(DRAFT)
    agent = ContentRefinementAgent(
        str(tmp_path / "log.md"),
        str(tmp_path / "citation_map.json"),
        str(tmp_path / "guidelines.md"),
        max_reflections=max_reflections,
        work_dir=str(tmp_path / "work"),
    )
    agent.run(str(tmp_path / "draft.tex"))
    return agent


def counts(agent):
    return {
        key: agent.outcome.details[key]
        for key in (
            "reviews_failed",
            "revisions_attempted",
            "revisions_rejected",
            "revisions_accepted",
        )
    }


@pytest.mark.parametrize(
    "reviews, outcomes",
    [
        ([UNAVAILABLE, GOOD], []),
        ([{"Soundness": 3}, GOOD], []),
        ([UNAVAILABLE, UNAVAILABLE], []),
        ([GOOD, UNAVAILABLE], ["REJECTED_REVIEW_FAILED"]),
        ([GOOD, {"Overall": 11, "Soundness": 4}], ["REJECTED_REVIEW_FAILED"]),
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
    assert counts(agent) == {
        "reviews_failed": 1,
        "revisions_attempted": len(outcomes),
        "revisions_rejected": len(outcomes),
        "revisions_accepted": 0,
    }


def ensemble(*replies):
    def review(text, model_name):
        queue = iter(replies)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(llm, "generate", lambda model, parts, **kwargs: next(queue))
            return agent_review.perform_review_agentreview(text, model_name)

    return review


@pytest.mark.parametrize(
    "baseline, candidate",
    [(5, 10.9), (1, True)],
    ids=["candidate_above_the_scale", "boolean_candidate"],
)
def test_an_invalid_ensemble_score_never_accepts_a_revision(
    tmp_path, monkeypatch, baseline, candidate
):
    agent = run_refinement(
        tmp_path,
        monkeypatch,
        [
            ensemble(*[{"Overall": baseline, "Soundness": 3}] * 4),
            ensemble(*[{"Overall": candidate, "Soundness": 3}] * 4),
        ],
    )

    assert [entry["outcome"] for entry in agent.worklogs.values()] == [
        "REJECTED_REVIEW_FAILED"
    ]
    assert agent.current_tex == DRAFT
    assert agent.outcome.details["reviews_failed"] == 1


def test_the_ensemble_averages_only_valid_ratings(monkeypatch):
    replies = iter(
        [
            {"Overall": True, "Soundness": 2, "Clarity": 10.9},
            {"Overall": 10.9, "Soundness": "4", "Clarity": True},
            {"Overall": 4, "Soundness": 11, "Clarity": 11},
            {"Overall": 9, "Soundness": 1, "Clarity": 3, "Quality": True},
        ]
    )
    monkeypatch.setattr(llm, "generate", lambda model, parts, **kwargs: next(replies))

    review = agent_review.perform_review_agentreview("paper text", "gemini:fake")

    assert review == {"Overall": 4, "Soundness": 3, "Clarity": 3}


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


@pytest.mark.parametrize(
    "formatting_review",
    [
        [{"detected_issue": "Figure 1 is too wide."}],
        {"Overall": 5},
        {"other_issues": [{"detected_issue": True}]},
        {"figure_and_tables": "Figure 1 is too wide."},
    ],
    ids=["list", "no_known_keys", "issue_that_is_not_text", "figures_as_text"],
)
def test_a_malformed_formatting_review_is_a_failed_review(
    tmp_path, monkeypatch, capsys, formatting_review
):
    agent = run_refinement(
        tmp_path,
        monkeypatch,
        [GOOD, GOOD],
        replies={"formatting_review": formatting_review},
    )

    assert "No critical formatting issues found" not in capsys.readouterr().out
    assert agent.current_tex == REVISED
    assert agent.outcome.details["reviews_failed"] == 1
    assert agent.outcome.degraded[0].startswith("formatting review failed")


@pytest.mark.parametrize(
    "formatting_review",
    [
        {"figure_and_tables": [{"figure": "Figure 1", "detected_issue": "too wide"}]},
        {"figure_and_tables": {"Figure 1": "too wide"}},
        {"other_issues": "The abstract runs into the margin."},
        {"other_issues": ["The abstract runs into the margin."]},
    ],
    ids=["figure_list", "figure_text", "other_text", "other_text_list"],
)
def test_formatting_issues_in_another_shape_still_get_fixed(
    tmp_path, monkeypatch, capsys, formatting_review
):
    agent = run_refinement(
        tmp_path,
        monkeypatch,
        [GOOD, GOOD],
        replies={"formatting_review": formatting_review},
    )

    assert "No critical formatting issues found" not in capsys.readouterr().out
    assert agent.current_tex == FORMATTED
    assert agent.outcome.degraded == ()


def test_a_canonical_formatting_review_comes_back_unchanged(tmp_path, monkeypatch):
    canonical = {
        "figure_and_tables": {
            "Figure 1": {"detected_issue": "too wide", "suggested_fix": "scale"},
            "Table 1": {"detected_issue": "None", "suggested_fix": "None"},
        },
        "other_issues": [
            {
                "page": 2,
                "element": "Section 3, Paragraph 1",
                "detected_issue": "overfull line",
                "suggested_fix": "rephrase",
            }
        ],
    }
    monkeypatch.setattr(
        content_refinement_agent, "pdf_to_grid_images", lambda pdf, output_dir: []
    )
    monkeypatch.setattr(
        content_refinement_agent.llm,
        "generate",
        lambda model, parts, **kwargs: json.loads(json.dumps(canonical)),
    )
    (tmp_path / "guidelines.md").write_text("Eight pages.")
    agent = ContentRefinementAgent(
        str(tmp_path / "log.md"),
        str(tmp_path / "citation_map.json"),
        str(tmp_path / "guidelines.md"),
        work_dir=str(tmp_path / "work"),
    )

    review = agent._get_formatting_review("paper.pdf", "fmt_loop_1")

    assert json.dumps(review) == json.dumps(canonical)


def test_uncompilable_revisions_and_formatting_fixes_are_degraded(
    tmp_path, monkeypatch, fake_tex
):
    issue = {"Figure 1": {"detected_issue": "too wide", "suggested_fix": "scale"}}
    fake_tex.fails = lambda name: name != "initial_draft"
    layout_only = DRAFT.replace("draft", "\\noindent draft")

    agent = run_refinement(
        tmp_path,
        monkeypatch,
        [GOOD],
        replies={
            "formatting_review": {"figure_and_tables": issue},
            "formatting_fix": f"```latex\n{layout_only}\n```",
        },
        max_reflections=3,
    )

    assert agent.outcome.degraded == (
        "revision 1 was discarded: REJECTED_GATES:compile",
        "revision 2 was discarded: REJECTED_GATES:compile",
        "revision 3 was discarded: REJECTED_GATES:compile",
        "formatting fix was discarded: REJECTED_GATES:compile",
    )
    assert counts(agent) == {
        "reviews_failed": 0,
        "revisions_attempted": 3,
        "revisions_rejected": 3,
        "revisions_accepted": 0,
    }
    assert agent.current_tex == DRAFT


def test_a_round_without_latex_is_recorded_as_degraded(tmp_path, monkeypatch):
    agent = run_refinement(
        tmp_path,
        monkeypatch,
        [GOOD],
        replies={"refinement": json.dumps({"json": {"plan": "revise"}, "latex": None})},
    )

    assert agent.outcome.degraded == (
        "refinement round 1 stopped: the reply had no LaTeX",
    )


def test_a_failed_baseline_review_still_writes_an_empty_content_worklog(
    tmp_path, monkeypatch
):
    run_refinement(tmp_path, monkeypatch, [UNAVAILABLE])

    worklog = tmp_path / "work" / "content_refinement_worklog.json"
    assert json.loads(worklog.read_text()) == {}


def test_a_format_fix_without_a_closed_fence_is_sent_again(tmp_path, monkeypatch):
    layout_only = DRAFT.replace("draft", "\\noindent draft")
    replies = [f"```latex\n{layout_only}", f"```latex\n{layout_only}\n```"]
    sent = []

    class Provider:
        def complete(self, model, request):
            sent.append(request)
            return replies[len(sent) - 1]

    entry = _core.ProviderEntry(frozenset(), lambda: Provider)
    monkeypatch.setitem(_core.PROVIDERS, "gemini", entry)
    monkeypatch.setattr(_core, "_instances", {})
    for name, stub in {
        "pdf_to_grid_images": lambda pdf, output_dir: [],
        "load_paper": lambda pdf_path: "paper text",
        "perform_review_agentreview": lambda text, model_name: GOOD,
    }.items():
        monkeypatch.setattr(content_refinement_agent, name, stub)
    for name in ("log.md", "guidelines.md"):
        (tmp_path / name).write_text(name)
    (tmp_path / "citation_map.json").write_text("{}")
    (tmp_path / "draft.tex").write_text(DRAFT)
    agent = ContentRefinementAgent(
        str(tmp_path / "log.md"),
        str(tmp_path / "citation_map.json"),
        str(tmp_path / "guidelines.md"),
        max_reflections=0,
        work_dir=str(tmp_path / "work"),
    )
    agent._get_formatting_review = lambda pdf_path, label: {
        "figure_and_tables": {
            "Figure 1": {"detected_issue": "too wide", "suggested_fix": "scale"}
        }
    }

    agent.run(str(tmp_path / "draft.tex"))

    assert len(sent) == 2
    assert agent.current_tex == layout_only


def test_a_missing_input_file_raises(tmp_path):
    (tmp_path / "draft.tex").write_text(DRAFT)
    agent = ContentRefinementAgent(
        str(tmp_path / "log.md"),
        str(tmp_path / "citation_map.json"),
        str(tmp_path / "guidelines.md"),
        work_dir=str(tmp_path / "work"),
    )

    with pytest.raises(FileNotFoundError):
        agent.run(str(tmp_path / "draft.tex"))

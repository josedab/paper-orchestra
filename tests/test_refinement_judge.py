import itertools
import json
import random
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

import paper_writing_cli
from methods import paper_writer
from methods.agents import content_refinement_agent
from methods.agents.content_refinement_agent import ContentRefinementAgent
from methods.prompts.content_refinement_agent import (
    content_refinement_agent_system_prompt,
)
from methods.run_report import attached_details
from utils import llm
from utils.llm import _core

pytestmark = pytest.mark.usefixtures("hermetic", "fake_tex")
WRITER = "gemini:writer-model"
REVIEWER = "copilot:reviewer-model"
LOG = "Accuracy on the held-out split is 0.78.\n"
DRAFT = (
    "\\documentclass{article}\n\\begin{document}\nAccuracy is 0.78.\n\\end{document}"
)
REVISED = DRAFT.replace("Accuracy is 0.78.", "Held-out accuracy is 0.78.")
SECOND = REVISED.replace("Held-out accuracy", "Held-out top-1 accuracy")
REVIEW = {"Overall": 5, "Soundness": 3}
UNAVAILABLE = llm.CallFailed(llm.parse_model(REVIEWER), 5, False, "503")
NO_ISSUES = {"figure_and_tables": {}, "other_issues": []}


def test_the_refinement_prompt_does_not_ask_to_hide_limitations():
    assert "Never explicitly state a limitation" not in (
        content_refinement_agent_system_prompt
    )


def judge(old_first, new_first):
    answers = {False: iter(old_first), True: iter(new_first)}

    def reply(new_shown_first):
        preference = next(answers[new_shown_first])
        if preference == "tie":
            winner = "tie"
        else:
            winner = "A" if (preference == "new") == new_shown_first else "B"
        return json.dumps({"reasoning": "Compared both versions.", "winner": winner})

    return reply


def prefers_new(new_shown_first):
    return json.dumps({"winner": "A" if new_shown_first else "B"})


def refine(
    tmp_path,
    monkeypatch,
    reply,
    *,
    reviews=(REVIEW, REVIEW),
    writer=WRITER,
    reviewer=REVIEWER,
    providers=("gemini", "copilot"),
    candidates=(REVISED,),
    max_reflections=1,
):
    reviews, candidates = iter(reviews), iter(candidates)
    seen = SimpleNamespace(revised_by=[], reviewed_by=[], judged=[], candidate=None)

    class Provider:
        def __init__(self, name):
            self.name = name

        def complete(self, model_id, request):
            prompt = "\n".join(part for part in request.parts if isinstance(part, str))
            if request.system == content_refinement_agent_system_prompt:
                seen.revised_by.append(f"{self.name}:{model_id}")
                seen.candidate = next(candidates)
                return f'```json\n{{"plan": "revise"}}\n```\n```latex\n{seen.candidate}\n```'
            if "Analyze the provided page images" in prompt:
                return json.dumps(NO_ISSUES)
            seen.judged.append((f"{self.name}:{model_id}", request))
            if isinstance(reply, Exception):
                raise reply
            return reply(seen.candidate in prompt.split("--- Paper B ---")[0])

    def review(text, model_name):
        seen.reviewed_by.append(model_name)
        outcome = next(reviews)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(
        _core, "_instances", {provider: Provider(provider) for provider in providers}
    )
    monkeypatch.setattr(_core, "_sleep", lambda seconds: None)
    monkeypatch.setattr(
        content_refinement_agent, "pdf_to_grid_images", lambda pdf, output_dir: []
    )
    monkeypatch.setattr(content_refinement_agent, "load_paper", lambda pdf_path: "")
    monkeypatch.setattr(content_refinement_agent, "perform_review_agentreview", review)
    (tmp_path / "log.md").write_text(LOG)
    (tmp_path / "guidelines.md").write_text("Eight pages.\n")
    (tmp_path / "citation_map.json").write_text("{}")
    (tmp_path / "draft.tex").write_text(DRAFT)
    agent = ContentRefinementAgent(
        str(tmp_path / "log.md"),
        str(tmp_path / "citation_map.json"),
        str(tmp_path / "guidelines.md"),
        model_name=writer,
        max_reflections=max_reflections,
        work_dir=str(tmp_path / "work"),
        **({} if reviewer is None else {"reviewer_model_name": reviewer}),
    )
    agent.run(str(tmp_path / "draft.tex"))
    return agent, seen


def test_the_reviewer_model_reviews_and_judges_while_the_writer_revises(
    tmp_path, monkeypatch
):
    agent, seen = refine(tmp_path, monkeypatch, prefers_new)

    assert seen.revised_by == [WRITER]
    assert seen.reviewed_by == [REVIEWER, REVIEWER]
    assert {model for model, _ in seen.judged} == {REVIEWER}
    for _, request in seen.judged:
        assert all(isinstance(part, str) for part in request.parts)
        prompt = "\n".join(request.parts)
        assert LOG in prompt and DRAFT in prompt and REVISED in prompt
    assert agent.current_tex == REVISED
    entry = agent.worklogs["v1"]
    assert entry["outcome"].startswith("ACCEPTED")
    assert entry["judge"] == {
        "writer_model": WRITER,
        "reviewer_model": REVIEWER,
        "independent": True,
        "old_first": ["new", "new", "new"],
        "new_first": ["new", "new", "new"],
    }
    details = agent.outcome.details
    assert (details["writer_model"], details["reviewer_model"]) == (WRITER, REVIEWER)
    assert details["judge_independent"] is True
    assert details["judge_verdicts"] == {
        "v1": {
            "outcome": entry["outcome"],
            "old_first": ["new", "new", "new"],
            "new_first": ["new", "new", "new"],
        }
    }
    saved = json.loads(
        (tmp_path / "work" / "content_refinement_worklog.json").read_text()
    )
    assert saved["v1"]["judge"] == entry["judge"]


@pytest.mark.parametrize(
    "reviewer",
    [
        "gemini:writer-model",
        "writer-model",
        "models/writer-model",
        "copilot:Writer-Model",
    ],
)
def test_a_reviewer_that_is_the_writer_is_recorded_as_not_independent(
    tmp_path, monkeypatch, capsys, reviewer
):
    agent, _ = refine(tmp_path, monkeypatch, prefers_new, reviewer=reviewer)

    assert agent.outcome.details["judge_independent"] is False
    assert agent.worklogs["v1"]["judge"]["independent"] is False
    assert any("not independent" in reason for reason in agent.outcome.degraded)
    assert "not independent" in capsys.readouterr().out


@pytest.mark.parametrize(
    "old_first, new_first",
    [
        (["old"], ["new"]),
        (["new"], ["old"]),
        (["tie", "tie"], ["new", "new"]),
        (["new", "new", "new"], ["new", "new", "old"]),
    ],
    ids=[
        "only_when_shown_first",
        "only_when_shown_second",
        "tied_twice_in_one_order",
        "old_preferred_once",
    ],
)
def test_a_revision_not_preferred_in_both_orders_is_rejected(
    tmp_path, monkeypatch, old_first, new_first
):
    agent, seen = refine(tmp_path, monkeypatch, judge(old_first, new_first))

    assert agent.current_tex == DRAFT
    assert agent.worklogs["v1"]["outcome"] == "REJECTED_NOT_PREFERRED"
    assert seen.reviewed_by == [REVIEWER]
    assert agent.outcome.details["revisions_accepted"] == 0
    assert agent.outcome.details["revisions_rejected"] == 1


def test_one_tie_per_order_still_accepts_a_preferred_revision(tmp_path, monkeypatch):
    agent, _ = refine(
        tmp_path,
        monkeypatch,
        judge(["new", "tie", "new"], ["tie", "new", "new"]),
    )

    assert agent.current_tex == REVISED
    assert agent.worklogs["v1"]["judge"]["old_first"] == ["new", "tie", "new"]


@pytest.mark.parametrize(
    "reply",
    [UNAVAILABLE, lambda new_shown_first: "Paper B reads better."],
    ids=["call_failed", "unparseable"],
)
def test_a_failed_judgment_rejects_the_revision(tmp_path, monkeypatch, reply):
    agent, seen = refine(tmp_path, monkeypatch, reply)

    assert agent.current_tex == DRAFT
    entry = agent.worklogs["v1"]
    assert entry["outcome"] == "REJECTED_JUDGE_FAILED"
    assert entry["judge"]["error"]
    assert seen.reviewed_by == [REVIEWER]
    assert agent.outcome.details["reviews_failed"] == 1
    assert agent.outcome.details["revisions_rejected"] == 1
    assert agent.outcome.details["judge_verdicts"]["v1"]["outcome"] == (
        "REJECTED_JUDGE_FAILED"
    )


def test_a_failed_review_of_a_preferred_revision_rejects_it(tmp_path, monkeypatch):
    agent, _ = refine(tmp_path, monkeypatch, prefers_new, reviews=[REVIEW, UNAVAILABLE])

    assert agent.current_tex == DRAFT
    assert agent.worklogs["v1"]["outcome"] == "REJECTED_REVIEW_FAILED"
    assert agent.outcome.details["revisions_accepted"] == 0
    assert agent.outcome.details["revisions_rejected"] == 1


def test_a_failed_baseline_review_lets_no_revision_through(tmp_path, monkeypatch):
    agent, seen = refine(tmp_path, monkeypatch, prefers_new, reviews=[UNAVAILABLE])

    assert agent.current_tex == DRAFT
    assert agent.worklogs == {}
    assert seen.revised_by == [] and seen.judged == []


def test_a_config_error_from_the_judge_reaches_the_caller(tmp_path, monkeypatch):
    with pytest.raises(llm.ConfigError, match="COPILOT_GITHUB_TOKEN"):
        refine(tmp_path, monkeypatch, llm.ConfigError("Missing COPILOT_GITHUB_TOKEN."))


def test_run_accepts_only_through_judge_revision(tmp_path, monkeypatch):
    decided = []

    def judge_revision(old_tex, new_tex, compare, verdicts=None):
        decided.append((old_tex, new_tex))
        return "REJECTED_NOT_PREFERRED", {"old_first": ["old"], "new_first": ["old"]}

    monkeypatch.setattr(content_refinement_agent, "judge_revision", judge_revision)

    agent, _ = refine(tmp_path, monkeypatch, prefers_new)

    assert decided == [(DRAFT, REVISED)]
    assert agent.current_tex == DRAFT


@pytest.mark.parametrize("sigma", [0.5, 1.0, 1.5])
def test_reviewer_noise_rarely_accepts_a_revision_that_changed_nothing(sigma):
    """Noise model: each judge call perceives each version's quality as its true
    Overall score plus independent Gaussian noise with standard deviation sigma,
    rounds each to a whole level from 1 to 10, and names the version with the
    higher level, or a tie when the levels match. Calls are independent of each
    other and of the presentation order. The old version's true score is 5.5 and
    the new version's is 5.5 plus the gap.
    """
    rng = random.Random(7)

    def acceptance(gap, trials=10_000):
        quality = {"old": 5.5, "new": 5.5 + gap}

        def level(version):
            return min(10, max(1, round(quality[version] + rng.gauss(0, sigma))))

        def compare(first, second):
            a, b = level(first), level(second)
            return "A" if a > b else "B" if a < b else "tie"

        accepted = sum(
            content_refinement_agent.judge_revision("old", "new", compare)[
                0
            ].startswith("ACCEPTED")
            for _ in range(trials)
        )
        return accepted / trials

    unchanged, worse, better = acceptance(0), acceptance(-0.5), acceptance(2)

    assert unchanged < 0.05
    assert worse < unchanged
    assert better > 0.3


@pytest.mark.parametrize(
    "writer, flags, reviewer",
    [
        (WRITER, ["--reviewer_model_name", REVIEWER], REVIEWER),
        (WRITER, [], "gemini-3-flash-preview"),
        ("copilot:writer-model", [], "copilot:writer-model"),
    ],
    ids=["named", "gemini_writer", "copilot_writer"],
)
def test_the_cli_hands_the_reviewer_model_to_the_refinement_stage(
    fake_agents, paper_dirs, tmp_path, monkeypatch, writer, flags, reviewer
):
    run_dir, template_dir = paper_dirs
    built = []

    class Recording(paper_writer.ContentRefinementAgent):
        def __init__(self, *args, **kwargs):
            built.append(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(paper_writer, "ContentRefinementAgent", Recording)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "paper_writing_cli.py",
            "--raw_materials_dir",
            str(run_dir / "raw_materials"),
            "--latex_template_dir",
            str(template_dir),
            "--output_dir",
            str(tmp_path / "output"),
            "--idea_filename",
            "idea_dense.md",
            "--research_cutoff",
            "2024-11",
            "--reflection_model_name",
            writer,
            *flags,
        ],
    )

    paper_writing_cli.main()

    assert [
        (kwargs["model_name"], kwargs["reviewer_model_name"]) for kwargs in built
    ] == [(writer, reviewer)]


def test_a_new_reviewer_model_reruns_only_refinement(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs

    def write(reviewer, resume):
        return paper_writer.write_single_paper(
            str(run_dir), str(template_dir), reviewer_model_name=reviewer, resume=resume
        )

    assert write("copilot:judge-a", resume=False)
    first_run = Counter(fake_agents.counts)
    assert write("copilot:judge-a", resume=True)
    assert fake_agents.counts == first_run

    assert write("copilot:judge-b", resume=True)

    assert fake_agents.counts - first_run == Counter({"ContentRefinementAgent": 1})


@pytest.mark.parametrize(
    "writer, reviewer, resolved",
    [
        ("gemini:gemini-3.1-pro-preview", None, "gemini-3-flash-preview"),
        ("gemini-3.1-pro-preview", None, "gemini-3-flash-preview"),
        ("copilot:gpt-6.3-astra", None, "copilot:gpt-6.3-astra"),
        ("openai:gpt-5", None, "openai:gpt-5"),
        ("gpt-5", None, "gpt-5"),
        (
            "copilot:gpt-6.3-astra",
            "copilot:claude-sonnet-5.5",
            "copilot:claude-sonnet-5.5",
        ),
    ],
)
def test_an_omitted_reviewer_is_flash_only_for_a_gemini_writer(
    writer, reviewer, resolved
):
    assert content_refinement_agent.resolve_reviewer_model(writer, reviewer) == resolved


def test_copilot_only_refinement_without_a_reviewer_stays_on_copilot(
    tmp_path, monkeypatch, capsys
):
    writer = "copilot:writer-model"

    agent, seen = refine(
        tmp_path,
        monkeypatch,
        prefers_new,
        writer=writer,
        reviewer=None,
        providers=("copilot",),
    )

    assert agent.current_tex == REVISED
    assert seen.reviewed_by == [writer, writer]
    assert {model for model, _ in seen.judged} == {writer}
    assert agent.outcome.details["reviewer_model"] == writer
    assert agent.outcome.details["judge_independent"] is False
    assert "not independent" in capsys.readouterr().out


def test_the_journal_records_the_resolved_reviewer(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    writer = "copilot:writer-model"

    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), reflection_model_name=writer
    )
    first_run = Counter(fake_agents.counts)
    assert paper_writer.write_single_paper(
        str(run_dir),
        str(template_dir),
        reflection_model_name=writer,
        reviewer_model_name=writer,
        resume=True,
    )

    assert fake_agents.counts == first_run


def worklog(tmp_path):
    return json.loads(
        (tmp_path / "work" / "content_refinement_worklog.json").read_text()
    )


def test_a_config_error_in_the_review_keeps_the_round_and_its_verdicts(
    tmp_path, monkeypatch
):
    missing = llm.ConfigError("Missing COPILOT_GITHUB_TOKEN.")

    with pytest.raises(llm.ConfigError) as caught:
        refine(tmp_path, monkeypatch, prefers_new, reviews=[REVIEW, missing])

    interrupted = {
        "outcome": "INTERRUPTED",
        "old_first": ["new"] * 3,
        "new_first": ["new"] * 3,
    }
    assert worklog(tmp_path)["v1"]["outcome"] == "INTERRUPTED"
    assert worklog(tmp_path)["v1"]["judge"]["new_first"] == ["new"] * 3
    details = attached_details(caught.value)
    assert (details["writer_model"], details["reviewer_model"]) == (WRITER, REVIEWER)
    assert details["judge_independent"] is True
    assert details["judge_verdicts"] == {"v1": interrupted}
    assert details["revisions_accepted"] == 0


def test_a_config_error_mid_judgment_keeps_every_verdict_so_far(tmp_path, monkeypatch):
    calls = itertools.count(1)

    def fails_on_the_eighth_judgment(new_shown_first):
        if next(calls) == 8:
            raise llm.ConfigError("Missing COPILOT_GITHUB_TOKEN.")
        return prefers_new(new_shown_first)

    with pytest.raises(llm.ConfigError) as caught:
        refine(
            tmp_path,
            monkeypatch,
            fails_on_the_eighth_judgment,
            candidates=[REVISED, SECOND],
            max_reflections=2,
        )

    assert attached_details(caught.value)["judge_verdicts"] == {
        "v1": {
            "outcome": "ACCEPTED_JUDGE_PREFERRED",
            "old_first": ["new"] * 3,
            "new_first": ["new"] * 3,
        },
        "v2": {"outcome": "INTERRUPTED", "old_first": ["new"], "new_first": []},
    }
    assert worklog(tmp_path)["v2"]["outcome"] == "INTERRUPTED"
    assert worklog(tmp_path)["v2"]["judge"]["old_first"] == ["new"]

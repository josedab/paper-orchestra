import json
import time
from collections import Counter
from pathlib import Path

import pytest

from methods.agents import literature_review_agent
from methods.agents.literature_review_agent import HybridLiteratureAgent
from methods.run_report import StageFailed
from utils import llm
from utils.llm import _core

pytestmark = pytest.mark.usefixtures("hermetic", "fake_tex")
TITLE = "LoRA: Low-Rank Adaptation of Large Language Models"


def introduced(agent):
    return agent.context_files["template.tex"].replace(
        "\\section{Introduction}",
        "\\section{Introduction}\nAdapters train few weights.",
    )


def literature_agent(paper, tmp_path):
    return HybridLiteratureAgent(
        idea_path=paper.idea,
        experimental_log_path=paper.experimental_log,
        latex_template_path=paper.template,
        conference_guidelines_path=paper.guidelines,
        output_dir=str(tmp_path / "literature"),
    )


def test_a_config_error_in_discovery_reaches_the_caller(paper, tmp_path, monkeypatch):
    def generate(model, parts, **kwargs):
        if kwargs.get("grounded_search"):
            raise llm.ConfigError("Missing GEMINI_API_KEY for gemini-3-flash-preview.")
        return "\\section{Introduction}"

    monkeypatch.setattr(literature_review_agent.llm, "generate", generate)

    with pytest.raises(llm.ConfigError, match="GEMINI_API_KEY"):
        literature_agent(paper, tmp_path).run(paper.outline, "2024-11")

    assert not (tmp_path / "literature" / "references.bib").exists()


def test_failed_search_tasks_are_counted_and_permanent_ones_are_not_retried(
    paper, tmp_path, monkeypatch, fake_s2
):
    model = llm.parse_model("gemini:fake")
    failures = {
        "the paper that introduced LoRA": llm.CallFailed(model, 1, True, "400"),
        "adapter parameter redundancy": llm.CallFailed(model, 5, False, "503"),
    }
    calls = Counter()

    def discover(agent, task, outline, cutoff_date):
        calls[task["focus"]] += 1
        if task["focus"] in failures:
            raise failures[task["focus"]]
        return [{"title": TITLE, "year": 2021, "reason": "The baseline."}]

    monkeypatch.setattr(HybridLiteratureAgent, "_discover_candidates", discover)
    monkeypatch.setattr(
        HybridLiteratureAgent,
        "_synthesize_content",
        lambda agent, outline, papers, cutoff_date: introduced(agent),
    )
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    fake_s2.replies[TITLE] = [fake_s2.answer(data=[fake_s2.record(TITLE)])]
    agent = literature_agent(paper, tmp_path)

    agent.run(paper.outline, "2024-11")

    assert calls == {
        "parameter-efficient fine-tuning": 1,
        "adapter parameter redundancy": 3,
        "the paper that introduced LoRA": 1,
    }
    assert agent.outcome.degraded == ("failed search tasks: 2 of 3",)
    assert agent.outcome.details["verified"] == 1


def run_with_candidates(paper, tmp_path, monkeypatch, candidates):
    task = {"section": "Introduction", "focus": "adapters", "context": ""}
    monkeypatch.setattr(
        HybridLiteratureAgent, "_collect_search_tasks", lambda agent, outline: [task]
    )
    monkeypatch.setattr(
        HybridLiteratureAgent,
        "_discover_candidates",
        lambda agent, task, outline, cutoff_date: candidates,
    )
    monkeypatch.setattr(
        HybridLiteratureAgent,
        "_synthesize_content",
        lambda agent, outline, papers, cutoff_date: introduced(agent),
    )
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    agent = literature_agent(paper, tmp_path)
    agent.run(paper.outline, "2024-11")
    return agent.outcome.details


def test_a_candidate_without_a_title_is_dropped_as_an_error(
    paper, tmp_path, monkeypatch, fake_s2
):
    fake_s2.replies[TITLE] = [fake_s2.answer(data=[fake_s2.record(TITLE)])]

    details = run_with_candidates(
        paper,
        tmp_path,
        monkeypatch,
        [
            {"year": 2021, "reason": "A candidate without a title."},
            {"title": TITLE, "year": 2021, "reason": "The baseline."},
        ],
    )

    assert (details["verified"], details["dropped"]["error"]) == (1, 1)


def test_a_stage_failure_exposes_its_details(paper, tmp_path, monkeypatch, fake_s2):
    fake_s2.replies[TITLE] = [fake_s2.answer(429)] * 4

    with pytest.raises(StageFailed) as failure:
        run_with_candidates(
            paper,
            tmp_path,
            monkeypatch,
            [{"title": TITLE, "year": 2021, "reason": "The baseline."}],
        )

    details = failure.value.details
    assert (details["s2_retries"], details["dropped"]["rate_limited"]) == (3, 1)
    assert fake_s2.sleeps == [1, 2, 4]


def test_an_enrichment_error_keeps_the_retries_of_its_lookup(
    paper, tmp_path, monkeypatch, fake_s2
):
    malformed = {**fake_s2.record("Malformed Paper"), "authors": None}
    fake_s2.replies = {
        "Malformed Paper": [fake_s2.answer(429), fake_s2.answer(data=[malformed])],
        TITLE: [fake_s2.answer(data=[fake_s2.record(TITLE)])],
    }

    details = run_with_candidates(
        paper,
        tmp_path,
        monkeypatch,
        [
            {"title": title, "year": 2021, "reason": "Related."}
            for title in fake_s2.replies
        ],
    )

    assert (details["dropped"]["error"], details["s2_retries"]) == (1, 1)


def test_a_discovery_reply_without_a_candidates_list_is_a_failed_search_task(
    paper, tmp_path, monkeypatch, fake_s2
):
    calls = []

    def generate(model, parts, parse, **kwargs):
        if "the paper that introduced LoRA" in parts[0]:
            calls.append(parts[0])
            return parse.model_validate(
                {"error": "Grounding with Google Search is unavailable."}
            )
        candidate = {"title": TITLE, "year": 2021, "reason": "Related."}
        return parse.model_validate(
            {"section_name": "Introduction", "candidates": [candidate]}
        )

    monkeypatch.setattr(literature_review_agent.llm, "generate", generate)
    monkeypatch.setattr(
        HybridLiteratureAgent,
        "_synthesize_content",
        lambda agent, outline, papers, cutoff_date: introduced(agent),
    )
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    fake_s2.replies[TITLE] = [fake_s2.answer(data=[fake_s2.record(TITLE)])]
    agent = literature_agent(paper, tmp_path)

    agent.run(paper.outline, "2024-11")

    assert len(calls) == 3
    assert agent.outcome.details["search_tasks_failed"] == 1
    assert agent.outcome.degraded == ("failed search tasks: 1 of 3",)


def test_a_config_error_in_discovery_cancels_the_queued_searches(
    paper, tmp_path, monkeypatch, misconfigured_calls
):
    tasks = [
        {"section": "Introduction", "focus": f"topic {index}", "context": ""}
        for index in range(30)
    ]
    monkeypatch.setattr(
        HybridLiteratureAgent, "_collect_search_tasks", lambda agent, outline: tasks
    )
    monkeypatch.setattr(
        literature_review_agent.llm, "generate", misconfigured_calls.call
    )

    with pytest.raises(llm.ConfigError):
        literature_agent(paper, tmp_path).run(paper.outline, "2024-11")

    assert misconfigured_calls.count <= misconfigured_calls.most_after_cancel(10)


def test_a_literature_draft_that_keeps_failing_the_checks_fails_its_stage(
    paper, tmp_path, monkeypatch, fake_s2, fake_tex
):
    task = {"section": "Introduction", "focus": "adapters", "context": ""}
    edited = (
        open(paper.template)
        .read()
        .replace("\\section{Introduction}", "\\section{Introduction}\nAdapters help.")
        .replace("\\section{Method}", "\\section{Method}\nA method nobody asked for.")
    )
    notes = []

    def synthesize(agent, outline, papers, cutoff_date, note=None):
        notes.append(note)
        return edited

    monkeypatch.setattr(
        HybridLiteratureAgent, "_collect_search_tasks", lambda agent, outline: [task]
    )
    monkeypatch.setattr(
        HybridLiteratureAgent,
        "_discover_candidates",
        lambda agent, task, outline, cutoff_date: [
            {"title": TITLE, "year": 2021, "reason": "The baseline."}
        ],
    )
    monkeypatch.setattr(HybridLiteratureAgent, "_synthesize_content", synthesize)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    fake_s2.replies[TITLE] = [fake_s2.answer(data=[fake_s2.record(TITLE)])]

    with pytest.raises(StageFailed) as failure:
        literature_agent(paper, tmp_path).run(paper.outline, "2024-11")

    assert notes[0] is None
    assert "section 'Method'" in notes[1]
    assert len(notes) == 2
    details = failure.value.details
    assert details["rewrite"]["failed_gates"] == ["protected"]
    assert details["verified"] == 1
    assert not (tmp_path / "literature" / "updated_template.tex").exists()


def test_discovery_sends_a_reply_that_is_not_a_discovery_result_again(
    paper, tmp_path, monkeypatch
):
    found = {
        "section_name": "Introduction",
        "candidates": [{"title": TITLE, "year": "2021", "reason": ""}],
    }
    replies = ['{"candidates": [{"name": "LoRA"}]}', json.dumps(found)]
    sent = []

    class Provider:
        def complete(self, model, request):
            sent.append(request)
            return replies[len(sent) - 1]

    ceiling = frozenset(
        {
            llm.Capability.GROUNDED_SEARCH,
            llm.Capability.TEMPERATURE,
            llm.Capability.RESPONSE_SCHEMA,
        }
    )
    entry = _core.ProviderEntry(ceiling, lambda: Provider)
    monkeypatch.setitem(_core.PROVIDERS, "gemini", entry)
    monkeypatch.setattr(_core, "_instances", {})
    task = {
        "section": "Introduction",
        "focus": "the paper that introduced LoRA",
        "context": "Must-have citation.",
        "search_type": "targeted",
    }
    outline = json.loads(Path(paper.outline).read_text())

    candidates = literature_agent(paper, tmp_path)._discover_candidates(
        task, outline, "2024-10"
    )

    assert candidates == [{"title": TITLE, "year": 2021, "reason": ""}]
    assert [(request.grounded_search, request.response_schema) for request in sent] == [
        (True, None),
        (True, None),
    ]

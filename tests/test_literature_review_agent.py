import time
from collections import Counter

import pytest

from methods.agents import literature_review_agent
from methods.agents.literature_review_agent import HybridLiteratureAgent
from utils import llm

pytestmark = pytest.mark.usefixtures("hermetic")
TITLE = "LoRA: Low-Rank Adaptation of Large Language Models"


def literature_agent(paper, tmp_path):
    return HybridLiteratureAgent(
        idea_path=paper.idea,
        experimental_log_path=paper.experimental_log,
        latex_template_path=paper.template,
        conference_guidelines_path=paper.guidelines,
        output_dir=str(tmp_path / "literature"),
    )


@pytest.mark.xfail(strict=True, reason="discovery swallows a ConfigError")
def test_a_config_error_in_discovery_reaches_the_caller(paper, tmp_path, monkeypatch):
    def generate(model, parts, **kwargs):
        if kwargs.get("grounded_search"):
            raise llm.ConfigError("Missing GEMINI_API_KEY for gemini-3-flash-preview.")
        return "\\section{Introduction}"

    monkeypatch.setattr(literature_review_agent.llm, "generate", generate)

    with pytest.raises(llm.ConfigError, match="GEMINI_API_KEY"):
        literature_agent(paper, tmp_path).run(paper.outline, "2024-11")

    assert not (tmp_path / "literature" / "references.bib").exists()


@pytest.mark.xfail(
    strict=True,
    reason="permanent failures are retried and failed tasks are not counted",
)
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
        lambda agent, outline, papers, cutoff_date: "\\section{Introduction}",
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

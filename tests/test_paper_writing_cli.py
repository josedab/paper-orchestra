import json
import sys
import time
from collections import Counter

import pytest

import paper_writing_cli
from methods import paper_writer
from methods.agents import literature_review_agent
from utils import llm


def cli_argv(run_dir, template_dir, output_dir):
    return [
        "paper_writing_cli.py",
        "--raw_materials_dir",
        str(run_dir / "raw_materials"),
        "--latex_template_dir",
        str(template_dir),
        "--output_dir",
        str(output_dir),
        "--idea_filename",
        "idea_dense.md",
        "--research_cutoff",
        "2024-11",
    ]


@pytest.mark.parametrize("use_plotting", [False, True])
def test_resume_after_a_kill_reruns_only_the_unfinished_stages(
    fake_agents, paper_dirs, tmp_path, monkeypatch, use_plotting
):
    run_dir, template_dir = paper_dirs
    output_dir = tmp_path / "output"
    argv = [
        "paper_writing_cli.py",
        "--raw_materials_dir",
        str(run_dir / "raw_materials"),
        "--latex_template_dir",
        str(template_dir),
        "--output_dir",
        str(output_dir),
        "--idea_filename",
        "idea_dense.md",
        "--research_cutoff",
        "2024-11",
        "--use_plotting",
        str(use_plotting),
    ]
    fake_agents.kill_on["SectionWritingAgent"] = 1
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(fake_agents.SimulatedKill):
        paper_writing_cli.main()
    outline = (output_dir / "outline.json").read_bytes()
    first_run = Counter(fake_agents.counts)

    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    paper_writing_cli.main()

    literature_output = output_dir / "literature_agent_output"
    writeup = output_dir / "latex_writeup"
    assert fake_agents.counts - first_run == Counter(
        SectionWritingAgent=1, ContentRefinementAgent=1
    )
    assert (output_dir / "outline.json").read_bytes() == outline
    assert (writeup / "template.tex").read_bytes() == (
        literature_output / "updated_template.tex"
    ).read_bytes()
    assert (writeup / "references.bib").read_bytes() == (
        literature_output / "references.bib"
    ).read_bytes()
    assert (output_dir / "final_paper.pdf").exists()


def test_a_failed_run_exits_non_zero(paper_dirs, tmp_path, monkeypatch):
    run_dir, template_dir = paper_dirs
    monkeypatch.setattr(paper_writer, "write_single_paper", lambda **kwargs: False)
    monkeypatch.setattr(sys, "argv", cli_argv(run_dir, template_dir, tmp_path / "out"))

    with pytest.raises(SystemExit) as exited:
        paper_writing_cli.main()

    assert exited.value.code == 1


def test_a_config_error_exits_non_zero_with_its_message(
    paper_dirs, tmp_path, monkeypatch, capsys
):
    run_dir, template_dir = paper_dirs

    def misconfigured(**kwargs):
        raise llm.ConfigError("Unknown provider 'bogus' in 'bogus:model'.")

    monkeypatch.setattr(paper_writer, "write_single_paper", misconfigured)
    monkeypatch.setattr(sys, "argv", cli_argv(run_dir, template_dir, tmp_path / "out"))

    with pytest.raises(SystemExit) as exited:
        paper_writing_cli.main()

    assert exited.value.code == 1
    assert (
        "Error: Unknown provider 'bogus' in 'bogus:model'." in capsys.readouterr().out
    )


def test_a_degraded_run_exits_zero_and_names_the_report(
    fake_agents, paper_dirs, tmp_path, monkeypatch, capsys
):
    run_dir, template_dir = paper_dirs
    output_dir = tmp_path / "out"
    run_outline = paper_writer._run_outline

    def degraded_outline(run):
        run_outline(run)
        return {"degraded": ["the outline lost a section"], "details": {}}

    monkeypatch.setattr(paper_writer, "_run_outline", degraded_outline)
    monkeypatch.setattr(sys, "argv", cli_argv(run_dir, template_dir, output_dir))

    paper_writing_cli.main()

    printed = capsys.readouterr().out
    assert "outline: the outline lost a section" in printed
    assert str(output_dir / "run_report.json") in printed
    report = json.loads((output_dir / "run_report.json").read_text())
    assert report["status"] == "degraded"


def run_real_literature_agent(monkeypatch, titles):
    agent = literature_review_agent.HybridLiteratureAgent
    task = {"section": "Introduction", "focus": "adapters", "context": ""}
    synthesized = []

    def synthesize(self, outline, papers, cutoff_date):
        synthesized.append([paper.title for paper in papers])
        return "\\section{Introduction}\n"

    monkeypatch.setattr(paper_writer, "HybridLiteratureAgent", agent)
    monkeypatch.setattr(agent, "_collect_search_tasks", lambda self, outline: [task])
    monkeypatch.setattr(
        agent,
        "_discover_candidates",
        lambda self, task, outline, cutoff_date: [
            {"title": title, "year": 2021, "reason": "Related."} for title in titles
        ],
    )
    monkeypatch.setattr(agent, "_synthesize_content", synthesize)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return synthesized


def test_semantic_scholar_drops_are_counted_in_the_run_report(
    fake_agents, fake_s2, paper_dirs, tmp_path, monkeypatch
):
    run_dir, template_dir = paper_dirs
    output_dir = tmp_path / "out"
    answer, record = fake_s2.answer, fake_s2.record
    fake_s2.replies = {
        "Verified Paper": [answer(data=[record("Verified Paper")])],
        "Recovered Paper": [answer(429, "2"), answer(data=[record("Recovered Paper")])],
        "Unknown Paper": [answer(data=[record("Quantum Error Correction Codes")])],
        "Late Paper": [answer(data=[record("Late Paper", date="2025-03-01")])],
        "Abstractless Paper": [
            answer(data=[record("Abstractless Paper", abstract=None)])
        ],
        "Throttled Paper": [answer(429)] * 4,
        "Forbidden Paper": [answer(403)],
        "Malformed Paper": [
            answer(data=[{**record("Malformed Paper"), "authors": None}])
        ],
    }
    run_real_literature_agent(monkeypatch, [*fake_s2.replies, "Verified Paper"])
    monkeypatch.setattr(sys, "argv", cli_argv(run_dir, template_dir, output_dir))

    paper_writing_cli.main()

    report = json.loads((output_dir / "run_report.json").read_text())
    assert report["status"] == "degraded"
    details = report["stages"]["literature"]["details"]
    samples = details.pop("error_samples")
    assert details == {
        "search_tasks": 1,
        "search_tasks_failed": 0,
        "candidates": 9,
        "verified": 2,
        "duplicates": 1,
        "dropped": {
            "no_match": 1,
            "rate_limited": 1,
            "missing_abstract": 1,
            "after_cutoff": 1,
            "error": 2,
        },
        "s2_retries": 4,
    }
    assert [sample.split(":")[0] for sample in samples] == [
        "SemanticScholarError",
        "SemanticScholarError",
        "TypeError",
    ]


def test_persistent_429s_fail_the_run_and_the_report_counts_them(
    fake_agents, fake_s2, paper_dirs, tmp_path, monkeypatch
):
    run_dir, template_dir = paper_dirs
    output_dir = tmp_path / "out"
    titles = ["Throttled Paper", "Another Throttled Paper"]
    fake_s2.replies = {title: [fake_s2.answer(429)] * 4 for title in titles}
    synthesized = run_real_literature_agent(monkeypatch, titles)
    monkeypatch.setattr(sys, "argv", cli_argv(run_dir, template_dir, output_dir))

    with pytest.raises(SystemExit) as exited:
        paper_writing_cli.main()

    assert exited.value.code == 1
    assert synthesized == []
    assert not (output_dir / "literature_agent_output" / "references.bib").exists()
    literature = json.loads((output_dir / "run_report.json").read_text())["stages"][
        "literature"
    ]
    assert literature["state"] == "failed"
    assert literature["details"]["dropped"]["rate_limited"] == 2
    assert literature["details"]["s2_retries"] == 6
    assert fake_s2.sleeps == [1, 2, 4] * 2


def flaky_synthesis(monkeypatch, *failures):
    agent = literature_review_agent.HybridLiteratureAgent
    synthesize = agent._synthesize_content
    failures = iter(failures)

    def synthesize_after_failures(self, outline, papers, cutoff_date):
        failure = next(failures, None)
        if failure is not None:
            raise failure
        return synthesize(self, outline, papers, cutoff_date)

    monkeypatch.setattr(agent, "_synthesize_content", synthesize_after_failures)


def literature_report(run_dir):
    report = json.loads((run_dir / "run_report.json").read_text())
    return report["stages"]["literature"]


@pytest.mark.xfail(
    strict=True, reason="a later attempt replaces the failed one and its counts"
)
def test_a_failed_literature_attempt_keeps_its_retries_in_the_report(
    fake_agents, fake_s2, paper_dirs, monkeypatch
):
    run_dir, template_dir = paper_dirs
    answer, record = fake_s2.answer, fake_s2.record
    match = answer(data=[record("Recovered Paper")])
    fake_s2.replies = {"Recovered Paper": [answer(429), match, match]}
    run_real_literature_agent(monkeypatch, ["Recovered Paper"])
    flaky_synthesis(
        monkeypatch, llm.CallFailed(llm.parse_model("gemini:fake"), 5, False, "503")
    )

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))

    literature = literature_report(run_dir)
    assert (literature["state"], literature["details"]["s2_retries"]) == ("ran", 0)
    [attempt] = literature["failed_attempts"]
    assert attempt["error"].startswith("CallFailed: ")
    assert attempt["details"]["s2_retries"] == 1
    assert fake_s2.sleeps == [1]


@pytest.mark.xfail(strict=True, reason="a failed literature record carries no tally")
def test_a_terminal_synthesis_failure_reports_the_literature_counts(
    fake_agents, fake_s2, paper_dirs, monkeypatch
):
    run_dir, template_dir = paper_dirs
    answer, record = fake_s2.answer, fake_s2.record
    fake_s2.replies = {
        "Recovered Paper": [answer(429), answer(data=[record("Recovered Paper")])]
    }
    run_real_literature_agent(monkeypatch, ["Recovered Paper"])
    flaky_synthesis(
        monkeypatch, llm.CallFailed(llm.parse_model("gemini:fake"), 1, True, "400")
    )

    assert not paper_writer.write_single_paper(str(run_dir), str(template_dir))

    literature = literature_report(run_dir)
    assert literature["state"] == "failed"
    assert (literature["details"]["verified"], literature["details"]["s2_retries"]) == (
        1,
        1,
    )

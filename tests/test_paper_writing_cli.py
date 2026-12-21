import json
import sys
from collections import Counter

import pytest

import paper_writing_cli
from methods import paper_writer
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


@pytest.mark.xfail(strict=True, reason="main ignores the driver's False")
def test_a_failed_run_exits_non_zero(paper_dirs, tmp_path, monkeypatch):
    run_dir, template_dir = paper_dirs
    monkeypatch.setattr(paper_writer, "write_single_paper", lambda **kwargs: False)
    monkeypatch.setattr(sys, "argv", cli_argv(run_dir, template_dir, tmp_path / "out"))

    with pytest.raises(SystemExit) as exited:
        paper_writing_cli.main()

    assert exited.value.code == 1


@pytest.mark.xfail(strict=True, reason="a ConfigError escapes main as a traceback")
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


@pytest.mark.xfail(strict=True, reason="there is no run report or warning")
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

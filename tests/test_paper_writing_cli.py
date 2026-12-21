import sys
from collections import Counter

import pytest

import paper_writing_cli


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

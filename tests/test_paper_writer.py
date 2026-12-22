import json
import shutil
from collections import Counter
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import PLANNED_FIGURE, VALID_OUTLINE

from methods import paper_writer, paper_writer_with_plotting
from methods.agents.outline_agent import OutlineAgent
from methods.outline import Outline
from utils import llm
from utils.llm import _core

MIS_KEYED_OUTLINE = {
    "plotting_plan": [],
    "intro_related_work": VALID_OUTLINE["intro_related_work_plan"],
    "section_plan": VALID_OUTLINE["section_plan"],
}


@pytest.mark.parametrize("use_plotting", [False, True])
def test_clean_run_publishes_the_final_paper(fake_agents, paper_dirs, use_plotting):
    run_dir, template_dir = paper_dirs

    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=use_plotting
    )

    literature_output = run_dir / "literature_agent_output"
    assert (run_dir / "final_paper.pdf").read_bytes() == b"%PDF-1.4"
    assert (run_dir / "outline.json").read_bytes() == (
        literature_output / "outline_v1.json"
    ).read_bytes()
    assert (run_dir / "latex_writeup" / "template.tex").read_bytes() == (
        literature_output / "updated_template.tex"
    ).read_bytes()
    assert (run_dir / "time_breakdown.json").exists() == use_plotting


@pytest.mark.parametrize("use_plotting", [False, True])
def test_refinement_failure_retries_only_refinement(
    fake_agents, paper_dirs, use_plotting
):
    run_dir, template_dir = paper_dirs
    fake_agents.raise_on["ContentRefinementAgent"] = 1

    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=use_plotting
    )

    assert fake_agents.counts == Counter(
        OutlineAgent=1,
        HybridLiteratureAgent=1,
        PlottingAgent=int(use_plotting),
        SectionWritingAgent=1,
        ContentRefinementAgent=2,
    )


def test_refinement_without_a_toolchain_keeps_the_draft(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    fake_agents.no_toolchain_on = 1

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert fake_agents.counts["SectionWritingAgent"] == 1
    assert fake_agents.counts["ContentRefinementAgent"] == 2


def test_a_failed_refinement_never_deletes_the_checked_draft(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    fake_agents.broken_draft_on = 1

    assert not paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert fake_agents.counts["SectionWritingAgent"] == 1
    assert fake_agents.counts["ContentRefinementAgent"] == 3
    assert (run_dir / "latex_writeup" / "raw_draft_paper.tex").exists()


SECTION_TEMPLATE = (
    "\\documentclass{article}\n\\begin{document}\n\\section{Introduction}\n"
    "Introduction here.\n\\section{Method}\nMethodology here.\n\\end{document}\n"
)


def real_section_writer(monkeypatch, template_dir, *drafts):
    from methods.agents import section_writing_agent

    (template_dir / "template.tex").write_text(SECTION_TEMPLATE)
    replies, prompts = iter(drafts), []

    def generate(model, parts, **kwargs):
        prompts.append("\n".join(part for part in parts if isinstance(part, str)))
        return next(replies)

    monkeypatch.setattr(
        paper_writer, "SectionWritingAgent", section_writing_agent.SectionWritingAgent
    )
    monkeypatch.setattr(section_writing_agent.llm, "generate", generate)
    return prompts


def section_draft(key):
    return SECTION_TEMPLATE.replace(
        "Introduction here.", "Adapters train few weights."
    ).replace("Methodology here.", f"We mask most weights \\cite{{{key}}}.")


def test_a_section_draft_that_keeps_failing_the_checks_fails_its_stage(
    fake_agents, paper_dirs, monkeypatch, fake_tex
):
    run_dir, template_dir = paper_dirs
    unknown = section_draft("Unknown2024")
    prompts = real_section_writer(monkeypatch, template_dir, unknown, unknown)

    assert not paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert len(prompts) == 2
    assert "`Unknown2024`" in prompts[1]
    journal = json.loads((run_dir / "stage_journal.json").read_text())
    assert "sections" not in journal["stages"]
    sections = run_report(run_dir)["stages"]["sections"]
    assert sections["state"] == "failed"
    assert sections["details"]["rewrite"]["failed_gates"] == ["citations"]
    assert fake_agents.counts["ContentRefinementAgent"] == 0
    assert not (run_dir / "latex_writeup" / "raw_draft_paper.tex").exists()


def test_a_repaired_section_draft_is_published(
    fake_agents, paper_dirs, monkeypatch, fake_tex
):
    run_dir, template_dir = paper_dirs
    repaired = section_draft("fake2024")
    prompts = real_section_writer(
        monkeypatch, template_dir, section_draft("Unknown2024"), repaired
    )

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert len(prompts) == 2
    assert (run_dir / "latex_writeup" / "raw_draft_paper.tex").read_text() == repaired
    assert not [
        path.name
        for path in (run_dir / "latex_writeup").iterdir()
        if path.suffix in (".aux", ".log", ".pdf", ".bbl", ".blg")
    ]


@pytest.mark.parametrize("path_type", [str, Path])
def test_template_draft_never_replaces_the_section_draft(
    fake_agents, paper_dirs, path_type
):
    run_dir, template_dir = paper_dirs
    (template_dir / "raw_draft_paper.tex").write_text("A template draft.\n")
    fake_agents.raise_on["ContentRefinementAgent"] = 1

    assert paper_writer.write_single_paper(path_type(run_dir), path_type(template_dir))

    assert fake_agents.counts["SectionWritingAgent"] == 1
    assert fake_agents.counts["ContentRefinementAgent"] == 2
    updated_template = run_dir / "literature_agent_output" / "updated_template.tex"
    assert (run_dir / "latex_writeup" / "raw_draft_paper.tex").read_text() == (
        updated_template.read_text() + "Sections.\n"
    )


@pytest.mark.parametrize("use_plotting", [False, True])
def test_changed_idea_reruns_every_stage(fake_agents, paper_dirs, use_plotting):
    run_dir, template_dir = paper_dirs
    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=use_plotting
    )
    first_run = Counter(fake_agents.counts)
    (run_dir / "raw_materials" / "idea_dense.md").write_text("A sharper idea.\n")

    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=use_plotting, resume=True
    )

    assert fake_agents.counts == first_run + first_run


@pytest.mark.parametrize(
    "invalid_outline",
    [
        [],
        {"intro_related_work_plan": {"introduction_strategy": []}},
        {"section_plan": [{"subsections": [None]}]},
        {"section_plan": [{"subsections": [{"content_bullets": [1]}]}]},
        {"intro_related_work_plan": {"related_work_strategy": {"subsections": [[]]}}},
        {},
        MIS_KEYED_OUTLINE,
        {
            **VALID_OUTLINE,
            "plotting_plan": [
                {**PLANNED_FIGURE, "figure_id": "Fig A"},
                {**PLANNED_FIGURE, "figure_id": "fig_a"},
            ],
        },
    ],
)
def test_invalid_outline_is_written_again(fake_agents, paper_dirs, invalid_outline):
    run_dir, template_dir = paper_dirs
    fake_agents.invalid_outline_on = 1
    fake_agents.invalid_outline = invalid_outline

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert fake_agents.counts["OutlineAgent"] == 2
    assert fake_agents.counts["HybridLiteratureAgent"] == 1


def test_an_empty_outline_is_invalid(tmp_path):
    outline = tmp_path / "outline_v0.json"
    outline.write_text("{}")

    with pytest.raises(ValueError):
        paper_writer._check_outline(str(outline))


def test_a_mis_keyed_outline_fails_at_step_1_and_is_never_journaled(
    fake_agents, paper_dirs, monkeypatch
):
    run_dir, template_dir = paper_dirs

    def write_mis_keyed(agent, output_filepath=None, **inputs):
        Path(output_filepath).write_text(json.dumps(MIS_KEYED_OUTLINE))
        return MIS_KEYED_OUTLINE

    monkeypatch.setattr(paper_writer.OutlineAgent, "run", write_mis_keyed)

    assert not paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert not (run_dir / "stage_journal.json").exists()
    assert fake_agents.counts["HybridLiteratureAgent"] == 0
    report = run_report(run_dir)
    assert report["status"] == "failed"
    assert list(report["stages"]) == ["outline"]
    assert report["stages"]["outline"]["state"] == "failed"
    assert "intro_related_work_plan" in report["stages"]["outline"]["error"]


def test_an_outline_reply_that_never_validates_fails_step_1_after_every_send(
    fake_agents, paper_dirs, monkeypatch
):
    run_dir, template_dir = paper_dirs
    sent = []

    class Provider:
        def complete(self, model, request):
            sent.append(request.response_schema)
            return json.dumps(MIS_KEYED_OUTLINE)

    entry = _core.ProviderEntry(
        frozenset({llm.Capability.RESPONSE_SCHEMA}), lambda: Provider
    )
    monkeypatch.setitem(_core.PROVIDERS, "gemini", entry)
    monkeypatch.setattr(_core, "_instances", {})
    monkeypatch.setattr(_core, "_sleep", lambda seconds: None)
    monkeypatch.setattr(paper_writer, "OutlineAgent", OutlineAgent)

    assert not paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert sent == [Outline] * (3 * _core.ATTEMPTS)
    assert not (run_dir / "outline_v0.json").exists()
    assert not (run_dir / "stage_journal.json").exists()
    assert fake_agents.counts["HybridLiteratureAgent"] == 0
    outline = run_report(run_dir)["stages"]["outline"]
    assert outline["state"] == "failed"
    assert "intro_related_work_plan" in outline["error"]


def test_an_undivided_section_passes_step_1_on_the_first_send(
    fake_agents, paper_dirs, monkeypatch
):
    run_dir, template_dir = paper_dirs
    undivided = {"section_title": "5. Conclusion", "content_bullets": ["Restate it."]}
    reply = {
        **VALID_OUTLINE,
        "section_plan": [*VALID_OUTLINE["section_plan"], undivided],
    }
    sent = []

    class Provider:
        def complete(self, model, request):
            sent.append(request.response_schema)
            return json.dumps(reply)

    entry = _core.ProviderEntry(
        frozenset({llm.Capability.RESPONSE_SCHEMA}), lambda: Provider
    )
    monkeypatch.setitem(_core.PROVIDERS, "gemini", entry)
    monkeypatch.setattr(_core, "_instances", {})
    monkeypatch.setattr(_core, "_sleep", lambda seconds: None)
    monkeypatch.setattr(paper_writer, "OutlineAgent", OutlineAgent)

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert sent == [Outline]
    sections = json.loads((run_dir / "outline_v0.json").read_text())["section_plan"]
    assert sections[-1]["subsections"] == [
        {
            "subsection_title": "5. Conclusion",
            "content_bullets": ["Restate it."],
            "citation_hints": [],
        }
    ]


def test_resume_writes_again_an_invalid_outline_an_earlier_run_kept(
    fake_agents, paper_dirs, monkeypatch
):
    run_dir, template_dir = paper_dirs
    fake_agents.invalid_outline_on = 1
    with monkeypatch.context() as patch:
        patch.setattr(paper_writer, "_check_outline", lambda path: None)
        assert not paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir), resume=True)

    assert fake_agents.counts["OutlineAgent"] == 2


def test_fresh_run_ignores_a_complete_journal(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))
    first_run = Counter(fake_agents.counts)
    marker = run_dir / "latex_writeup" / "marker.txt"
    marker.write_text("left by the previous run\n")

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert fake_agents.counts == first_run + first_run
    assert not marker.exists()


def test_literature_failure_keeps_the_plotting_work(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    fake_agents.raise_on["HybridLiteratureAgent"] = 1

    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=True
    )

    assert fake_agents.counts["PlottingAgent"] == 1
    assert fake_agents.counts["HybridLiteratureAgent"] == 2


@pytest.mark.parametrize(
    "resumed_at, cutoffs",
    [
        (datetime(2026, 12, 31), ["2026-12"]),
        (datetime(2027, 1, 1), ["2026-12", "2027-01"]),
    ],
)
def test_empty_cutoff_means_the_current_month(
    fake_agents, paper_dirs, monkeypatch, resumed_at, cutoffs
):
    run_dir, template_dir = paper_dirs
    clock = SimpleNamespace(now=lambda: datetime(2026, 12, 1))
    monkeypatch.setattr(paper_writer, "datetime", clock)
    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), research_cutoff=""
    )
    clock.now = lambda: resumed_at

    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), research_cutoff="", resume=True
    )

    assert fake_agents.outline_cutoffs == cutoffs
    assert fake_agents.counts["HybridLiteratureAgent"] == len(cutoffs)


def test_failed_resume_leaves_no_final_paper(fake_agents, paper_dirs, monkeypatch):
    run_dir, template_dir = paper_dirs
    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))
    (run_dir / "raw_materials" / "idea_dense.md").write_text("A sharper idea.\n")

    def search_is_down(*args, **kwargs):
        raise RuntimeError("literature search is down")

    monkeypatch.setattr(paper_writer.HybridLiteratureAgent, "run", search_is_down)

    assert not paper_writer.write_single_paper(
        str(run_dir), str(template_dir), resume=True
    )
    assert not (run_dir / "final_paper.pdf").exists()


@pytest.mark.parametrize("use_plotting", [False, True])
def test_kill_after_the_literature_commit_keeps_outline_json(
    fake_agents, paper_dirs, monkeypatch, use_plotting
):
    run_dir, template_dir = paper_dirs

    def kill(run):
        raise fake_agents.SimulatedKill("killed after the literature commit")

    with monkeypatch.context() as patch:
        patch.setattr(paper_writer, "_publish_literature", kill)
        with pytest.raises(fake_agents.SimulatedKill):
            paper_writer.write_single_paper(
                str(run_dir), str(template_dir), use_plotting=use_plotting
            )
    outline = (run_dir / "outline.json").read_bytes()
    first_run = Counter(fake_agents.counts)

    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=use_plotting, resume=True
    )

    assert fake_agents.counts - first_run == Counter(
        SectionWritingAgent=1, ContentRefinementAgent=1
    )
    assert (run_dir / "outline.json").read_bytes() == outline


def test_resume_never_commits_a_draft_left_by_a_kill(
    fake_agents, paper_dirs, monkeypatch
):
    run_dir, template_dir = paper_dirs

    def write_then_die(agent, output_path):
        Path(output_path).write_text("Draft of the first idea.\n")
        raise fake_agents.SimulatedKill("killed before the sections commit")

    monkeypatch.setattr(paper_writer.SectionWritingAgent, "run", write_then_die)
    with pytest.raises(fake_agents.SimulatedKill):
        paper_writer.write_single_paper(str(run_dir), str(template_dir))
    (run_dir / "raw_materials" / "idea_dense.md").write_text("A sharper idea.\n")
    resumed_calls = []

    def fail_silently_then_write(agent, output_path):
        resumed_calls.append(output_path)
        if len(resumed_calls) > 1:
            Path(output_path).write_text("Draft of the sharper idea.\n")

    monkeypatch.setattr(
        paper_writer.SectionWritingAgent, "run", fail_silently_then_write
    )

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir), resume=True)

    assert len(resumed_calls) == 2
    assert (run_dir / "latex_writeup" / "raw_draft_paper.tex").read_text() == (
        "Draft of the sharper idea.\n"
    )


@pytest.mark.parametrize("use_plotting", [False, True])
@pytest.mark.parametrize("deleted", ["outline.json", "outline_v0.json"])
def test_resume_publishes_the_literature_outline(
    fake_agents, paper_dirs, use_plotting, deleted
):
    run_dir, template_dir = paper_dirs
    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=use_plotting
    )
    (run_dir / deleted).unlink()

    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=use_plotting, resume=True
    )

    assert fake_agents.counts["HybridLiteratureAgent"] == 1
    assert (run_dir / "outline.json").read_bytes() == (
        run_dir / "literature_agent_output" / "outline_v1.json"
    ).read_bytes()


def files(directory):
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_new_figure_plan_replaces_the_published_figures(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=True
    )
    (run_dir / "raw_materials" / "idea_dense.md").write_text("A sharper idea.\n")
    fake_agents.plotting_plan = [{"figure_id": "Figure 2", "title": "Latency"}]

    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=True, resume=True
    )

    published = run_dir / "latex_writeup" / "figures"
    assert sorted(files(published)) == ["figure_2.jpg", "info.json"]
    assert json.loads((published / "info.json").read_text()) == [
        {"name": "figure_2.jpg", "caption": "Latency"}
    ]


def test_resume_drops_a_stale_published_figure(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    published = run_dir / "latex_writeup" / "figures"
    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=True
    )
    first_run = Counter(fake_agents.counts)
    (published / "stale.jpg").write_bytes(b"jpg")

    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=True, resume=True
    )

    assert fake_agents.counts == first_run
    assert sorted(files(published)) == ["figure_1.jpg", "info.json"]


def test_plotting_keeps_unrelated_files_in_the_run_directory(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    original = run_dir / "figures" / "my-original.svg"
    original.parent.mkdir()
    original.write_bytes(b"<svg/>")

    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=True
    )
    assert original.exists()

    (run_dir / "raw_materials" / "idea_dense.md").write_text("A sharper idea.\n")
    assert paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=True, resume=True
    )

    assert fake_agents.counts["PlottingAgent"] == 2
    assert original.read_bytes() == b"<svg/>"
    gallery = json.loads((run_dir / "plotting_results.json").read_text())
    assert [figure["image_path"] for figure in gallery] == ["figures/figure_1.jpg"]
    assert (run_dir / "figures" / "figure_1.jpg").read_bytes() == b"jpg"


@pytest.mark.parametrize("use_plotting", [False, True])
def test_journal_clears_only_pipeline_owned_roots(tmp_path, use_plotting):
    owned_roots = {
        "outline_v0.json",
        "literature_agent_output",
        "plotting_agent_output",
        "latex_writeup",
        "content_refinement_workdir",
    }
    placeholders = {
        field.name: str(tmp_path) for field in fields(paper_writer._PaperRun)
    }
    run = paper_writer._PaperRun(**{**placeholders, "use_plotting": use_plotting})

    roots = {
        Path(output).parts[0]
        for stage in paper_writer._stages(run).values()
        for output in stage.outputs
    }

    assert roots - owned_roots == set()


def test_published_user_figures_match_raw_materials(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    user_figures = run_dir / "raw_materials" / "figures"
    published = run_dir / "latex_writeup" / "figures"
    (user_figures / "dropped_plot.png").write_bytes(b"png")
    fake_agents.raise_on["SectionWritingAgent"] = 1

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))
    assert files(published) == files(user_figures)

    (user_figures / "dropped_plot.png").unlink()
    assert paper_writer.write_single_paper(str(run_dir), str(template_dir), resume=True)

    assert files(published) == files(user_figures)


def test_resume_with_another_template_drops_the_old_template_files(
    fake_agents, paper_dirs, tmp_path
):
    run_dir, template_dir = paper_dirs
    other_template = tmp_path / "other_template"
    shutil.copytree(template_dir, other_template)
    (other_template / "conference.sty").unlink()
    (other_template / "other.sty").write_text("% other style\n")
    writeup = run_dir / "latex_writeup"
    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))
    draft = (writeup / "raw_draft_paper.tex").read_bytes()
    first_run = Counter(fake_agents.counts)

    assert paper_writer.write_single_paper(
        str(run_dir), str(other_template), resume=True
    )

    assert fake_agents.counts - first_run == Counter(ContentRefinementAgent=1)
    assert sorted(files(writeup)) == [
        "figures/info.json",
        "figures/user_plot.png",
        "guidelines.md",
        "other.sty",
        "raw_draft_paper.tex",
        "references.bib",
        "template.tex",
    ]
    assert (writeup / "raw_draft_paper.tex").read_bytes() == draft


def test_template_figure_caption_change_reruns_sections(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    shutil.rmtree(run_dir / "raw_materials" / "figures")
    info = template_dir / "figures" / "info.json"
    info.parent.mkdir()
    info.write_text(json.dumps([{"name": "diagram.png", "caption": "Old"}]))
    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))
    first_run = Counter(fake_agents.counts)
    info.write_text(json.dumps([{"name": "diagram.png", "caption": "New"}]))

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir), resume=True)

    assert fake_agents.counts - first_run == Counter(
        SectionWritingAgent=1, ContentRefinementAgent=1
    )


def test_replaced_dotfile_figure_reruns_sections(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    plot = run_dir / "raw_materials" / "figures" / ".loss.png"
    plot.write_bytes(b"png")
    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))
    first_run = Counter(fake_agents.counts)
    plot.write_bytes(b"another png")

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir), resume=True)

    assert fake_agents.counts - first_run == Counter(
        SectionWritingAgent=1, ContentRefinementAgent=1
    )


@pytest.mark.parametrize(
    "edited, reruns",
    [
        (
            "run/raw_materials/figures/info.json",
            Counter(SectionWritingAgent=1, ContentRefinementAgent=1),
        ),
        ("template/conference.sty", Counter(ContentRefinementAgent=1)),
    ],
)
def test_source_edited_while_literature_runs_reruns_its_readers(
    fake_agents, paper_dirs, monkeypatch, edited, reruns
):
    run_dir, template_dir = paper_dirs
    source = run_dir.parent / edited
    literature_run = paper_writer.HybridLiteratureAgent.run

    def run_while_the_source_changes(agent, *args, **kwargs):
        literature_run(agent, *args, **kwargs)
        source.write_text(source.read_text() + "\n")

    with monkeypatch.context() as patch:
        patch.setattr(
            paper_writer.HybridLiteratureAgent, "run", run_while_the_source_changes
        )
        assert paper_writer.write_single_paper(str(run_dir), str(template_dir))
    first_run = Counter(fake_agents.counts)

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir), resume=True)

    assert fake_agents.counts - first_run == reruns


def test_finder_metadata_reruns_nothing(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))
    first_run = Counter(fake_agents.counts)
    for directory in (template_dir, run_dir / "raw_materials" / "figures"):
        (directory / ".DS_Store").write_bytes(b"finder")

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir), resume=True)

    assert fake_agents.counts == first_run


def run_report(run_dir):
    return json.loads((run_dir / "run_report.json").read_text())


def test_clean_and_resumed_runs_report_ran_then_reused(fake_agents, paper_dirs):
    run_dir, template_dir = paper_dirs
    stages = ("outline", "literature", "sections", "refinement")
    assert paper_writer.write_single_paper(str(run_dir), str(template_dir))
    first_run = run_report(run_dir)

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir), resume=True)

    assert first_run == {
        "status": "succeeded",
        "final_pdf": "final_paper.pdf",
        "tries": 1,
        "error": None,
        "stages": {
            name: {"state": "ran", "degraded": [], "details": {}} for name in stages
        },
    }
    assert run_report(run_dir)["stages"] == {
        name: {"state": "reused", "degraded": [], "details": {}} for name in stages
    }


def test_a_resumed_run_that_reuses_literature_adds_no_failed_attempt(
    fake_agents, paper_dirs
):
    run_dir, template_dir = paper_dirs
    fake_agents.kill_on["SectionWritingAgent"] = 1
    with pytest.raises(fake_agents.SimulatedKill):
        paper_writer.write_single_paper(str(run_dir), str(template_dir))
    fake_agents.raise_on["ContentRefinementAgent"] = 1

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir), resume=True)

    report = run_report(run_dir)
    assert report["tries"] == 2
    assert report["stages"]["literature"] == {
        "state": "reused",
        "degraded": [],
        "details": {},
    }


def test_a_degraded_stage_stays_degraded_when_reused(
    fake_agents, paper_dirs, monkeypatch
):
    run_dir, template_dir = paper_dirs
    run_outline = paper_writer._run_outline

    def degraded_outline(run):
        run_outline(run)
        return {"degraded": ["the outline lost a section"], "details": {"lost": 1}}

    with monkeypatch.context() as patch:
        patch.setattr(paper_writer, "_run_outline", degraded_outline)
        assert paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert paper_writer.write_single_paper(str(run_dir), str(template_dir), resume=True)

    report = run_report(run_dir)
    assert report["status"] == "degraded"
    assert report["stages"]["outline"] == {
        "state": "reused",
        "degraded": ["the outline lost a section"],
        "details": {"lost": 1},
    }


@pytest.mark.parametrize("failing_stage", ["outline", "plotting"])
def test_a_config_error_stops_the_run_after_one_try(
    fake_agents, paper_dirs, monkeypatch, failing_stage
):
    run_dir, template_dir = paper_dirs

    def misconfigured(*args, **kwargs):
        raise llm.ConfigError("Missing GEMINI_API_KEY.")

    if failing_stage == "outline":
        monkeypatch.setattr(paper_writer.OutlineAgent, "run", misconfigured)
    else:
        fake_agents.raise_on["HybridLiteratureAgent"] = 1
        monkeypatch.setattr(paper_writer.PlottingAgent, "run", misconfigured)

    with pytest.raises(llm.ConfigError, match="GEMINI_API_KEY"):
        paper_writer.write_single_paper(
            str(run_dir), str(template_dir), use_plotting=failing_stage == "plotting"
        )

    report = run_report(run_dir)
    assert report["status"] == "failed"
    assert report["tries"] == 1
    assert report["error"] == "ConfigError: Missing GEMINI_API_KEY."
    assert report["stages"][failing_stage]["state"] == "failed"


def test_a_failed_literature_stage_is_not_journaled_or_retried(
    fake_agents, paper_dirs, monkeypatch
):
    from methods.run_report import StageFailed

    run_dir, template_dir = paper_dirs
    calls = []

    def no_verified_papers(agent, outline_path, cutoff_date=None):
        calls.append(outline_path)
        raise StageFailed("no candidate paper was verified", {"verified": 0})

    monkeypatch.setattr(paper_writer.HybridLiteratureAgent, "run", no_verified_papers)

    assert not paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert len(calls) == 1
    journal = json.loads((run_dir / "stage_journal.json").read_text())
    assert "literature" not in journal["stages"]
    assert run_report(run_dir)["stages"]["literature"] == {
        "state": "failed",
        "error": "StageFailed: no candidate paper was verified",
        "details": {"verified": 0},
    }


@pytest.mark.parametrize(
    "agent, stage, use_plotting",
    [
        ("OutlineAgent", "outline", False),
        ("HybridLiteratureAgent", "literature", False),
        ("SectionWritingAgent", "sections", False),
        ("PlottingAgent", "plotting", True),
    ],
)
def test_a_permanent_model_failure_stops_the_run_after_one_try(
    fake_agents, paper_dirs, monkeypatch, agent, stage, use_plotting
):
    run_dir, template_dir = paper_dirs
    calls = []

    def rejected(*args, **kwargs):
        calls.append(stage)
        raise llm.CallFailed(llm.parse_model("gemini:fake"), 1, True, "400")

    monkeypatch.setattr(getattr(paper_writer, agent), "run", rejected)
    if use_plotting:
        fake_agents.raise_on["HybridLiteratureAgent"] = 1

    assert not paper_writer.write_single_paper(
        str(run_dir), str(template_dir), use_plotting=use_plotting
    )

    assert calls == [stage]
    report = run_report(run_dir)
    assert (report["status"], report["tries"]) == ("failed", 1)
    assert report["stages"][stage]["state"] == "failed"


def test_a_transient_model_failure_is_still_retried(
    fake_agents, paper_dirs, monkeypatch
):
    run_dir, template_dir = paper_dirs
    calls = []

    def unavailable(*args, **kwargs):
        calls.append("sections")
        raise llm.CallFailed(llm.parse_model("gemini:fake"), 5, False, "503")

    monkeypatch.setattr(paper_writer.SectionWritingAgent, "run", unavailable)

    assert not paper_writer.write_single_paper(str(run_dir), str(template_dir))

    assert len(calls) == 3
    assert run_report(run_dir)["tries"] == 3


def test_plotting_shim_keeps_the_old_positional_order(monkeypatch):
    forwarded = {}
    monkeypatch.setattr(
        paper_writer, "write_single_paper", lambda **kwargs: forwarded.update(kwargs)
    )

    paper_writer_with_plotting.write_single_paper(
        "run",
        "template",
        "idea.md",
        "log.md",
        "writer",
        "reflection",
        "plotter",
        "imager",
        "2024-05",
        1,
    )

    assert forwarded == {
        "base_dir": "run",
        "latex_template_dir": "template",
        "idea_filename": "idea.md",
        "experimental_log_filename": "log.md",
        "writer_model_name": "writer",
        "reflection_model_name": "reflection",
        "research_cutoff": "2024-05",
        "use_plotting": True,
        "plotting_model_name": "plotter",
        "image_model_name": "imager",
        "plotting_max_critic_rounds": 1,
        "reviewer_model_name": None,
    }


def test_plotting_shim_batch_functions_keep_the_old_positional_order(monkeypatch):
    forwarded = {}
    for name in ("process_paper_task", "run_batch_writeup"):
        monkeypatch.setattr(
            paper_writer,
            name,
            lambda name=name, **kwargs: forwarded.update({name: kwargs}),
        )

    paper_writer_with_plotting.process_paper_task(
        {"paper_id": "p"},
        "out",
        "template",
        "idea.md",
        "log.md",
        "writer",
        "plotter",
        "imager",
        1,
        "2024-05",
    )
    paper_writer_with_plotting.run_batch_writeup(
        "template",
        False,
        "",
        "papers.json",
        "out",
        "prefix",
        "date",
        "idea.md",
        "log.md",
        "writer",
        "plotter",
        "imager",
        1,
        "2024-05",
        2,
        1,
    )

    plotting = {
        "use_plotting": True,
        "plotting_model_name": "plotter",
        "image_model_name": "imager",
        "plotting_max_critic_rounds": 1,
        "reviewer_model_name": None,
    }
    assert forwarded["process_paper_task"] == {
        "paper": {"paper_id": "p"},
        "output_dir": "out",
        "latex_template_dir": "template",
        "idea_filename": "idea.md",
        "experimental_log_filename": "log.md",
        "writer_model_name": "writer",
        "research_cutoff": "2024-05",
        **plotting,
    }
    assert forwarded["run_batch_writeup"] == {
        "latex_template_dir": "template",
        "process_root_folder": False,
        "root_input_folder": "",
        "paper_info_path": "papers.json",
        "output_dir": "out",
        "output_dir_prefix": "prefix",
        "date_str": "date",
        "idea_filename": "idea.md",
        "experimental_log_filename": "log.md",
        "writer_model_name": "writer",
        "research_cutoff": "2024-05",
        "n_papers": 2,
        "max_workers": 1,
        **plotting,
    }

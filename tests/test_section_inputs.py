import json
import os
from pathlib import Path

import pytest

from methods.agents import section_writing_agent
from methods.agents.section_writing_agent import SectionWritingAgent

pytestmark = pytest.mark.usefixtures("hermetic", "fake_tex")


@pytest.fixture
def prompts(monkeypatch, paper):
    sent = []

    def generate(model, parts, **kwargs):
        sent.append(parts)
        return (
            Path(paper.template)
            .read_text()
            .replace("\\section{Method}", "\\section{Method}\nWe mask weights.")
            .replace("\\section{Introduction}", "\\section{Introduction}\nAdapters.")
        )

    monkeypatch.setattr(section_writing_agent.llm, "generate", generate)
    return sent


def write_sections(paper, draft):
    SectionWritingAgent(
        outline_path=paper.outline,
        template_path=paper.template,
        idea_path=paper.idea,
        experimental_log_path=paper.experimental_log,
        citation_map_path=paper.citation_map,
        figures_info_path=paper.figures_info,
        guidelines_path=paper.guidelines,
    ).run(str(draft))


@pytest.mark.parametrize(
    "missing",
    ["outline", "template", "idea", "experimental_log", "guidelines", "citation_map"],
)
def test_a_missing_required_input_raises_before_any_model_call(
    paper, tmp_path, prompts, missing
):
    os.remove(getattr(paper, missing))

    with pytest.raises(FileNotFoundError):
        write_sections(paper, tmp_path / "draft.tex")

    assert prompts == []
    assert not (tmp_path / "draft.tex").exists()


@pytest.mark.parametrize("corrupt", ["citation_map", "figures_info"])
def test_a_corrupt_json_input_raises_before_any_model_call(
    paper, tmp_path, prompts, corrupt
):
    Path(getattr(paper, corrupt)).write_text("{not json")

    with pytest.raises(json.JSONDecodeError):
        write_sections(paper, tmp_path / "draft.tex")

    assert prompts == []


def test_absent_figures_info_means_no_figures(paper, tmp_path, prompts):
    os.remove(paper.figures_info)

    write_sections(paper, tmp_path / "draft.tex")

    [parts] = prompts
    assert "No figures provided." in parts[0]
    assert len(parts) == 1


@pytest.mark.parametrize(
    "corrupt, text",
    [
        ("outline", "{not json"),
        ("outline", "[]"),
        ("citation_map", "null"),
        ("citation_map", "[]"),
        ("figures_info", "null"),
        ("figures_info", "{}"),
    ],
)
def test_an_input_of_the_wrong_shape_raises_before_any_model_call(
    paper, tmp_path, prompts, corrupt, text
):
    Path(getattr(paper, corrupt)).write_text(text)

    with pytest.raises(ValueError):
        write_sections(paper, tmp_path / "draft.tex")

    assert prompts == []

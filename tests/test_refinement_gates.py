import json

import pytest

from methods.agents import content_refinement_agent
from methods.agents.content_refinement_agent import ContentRefinementAgent
from utils import llm

pytestmark = pytest.mark.usefixtures("hermetic")
CITATION_MAP = {"Hu2022Lora": {"title": "LoRA", "abstract": "Low-rank updates."}}
GOOD = {"Overall": 5, "Soundness": 3}
BETTER = {"Overall": 6, "Soundness": 4}
NO_ISSUES = {"figure_and_tables": {}, "other_issues": []}


def document(body, bibliography="references"):
    return (
        "\\documentclass{article}\n\\usepackage{natbib}\n\\begin{document}\n"
        f"\\section{{Introduction}}\n{body}\n"
        f"\\bibliographystyle{{plainnat}}\n\\bibliography{{{bibliography}}}\n"
        "\\end{document}\n"
    )


DRAFT = document("Low-rank adapters \\citep{Hu2022Lora} train few weights.")


def refine(tmp_path, monkeypatch, candidates, reviews):
    candidates, reviews, prompts = iter(candidates), iter(reviews), []

    def generate(model, parts, **kwargs):
        prompts.append("\n".join(part for part in parts if isinstance(part, str)))
        if kwargs.get("parse") is llm.parse_json_and_latex:
            return json.dumps({"json": {"plan": "revise"}, "latex": next(candidates)})
        return NO_ISSUES

    monkeypatch.setattr(content_refinement_agent.llm, "generate", generate)
    monkeypatch.setattr(
        content_refinement_agent, "pdf_to_grid_images", lambda pdf, output_dir: []
    )
    monkeypatch.setattr(
        content_refinement_agent, "load_paper", lambda pdf_path: "paper text"
    )
    monkeypatch.setattr(
        content_refinement_agent,
        "perform_review_agentreview",
        lambda text, model_name: next(reviews),
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "references.bib").write_text("@article{Hu2022Lora, title={LoRA}}\n")
    (tmp_path / "citation_map.json").write_text(json.dumps(CITATION_MAP))
    (tmp_path / "log.md").write_text("Accuracy is 0.78.\n")
    (tmp_path / "guidelines.md").write_text("Eight pages.\n")
    (tmp_path / "draft.tex").write_text(DRAFT)
    agent = ContentRefinementAgent(
        str(tmp_path / "log.md"),
        str(tmp_path / "citation_map.json"),
        str(tmp_path / "guidelines.md"),
        max_reflections=1,
        work_dir=str(work_dir),
    )
    agent.run(str(tmp_path / "draft.tex"))
    return agent, prompts


def test_a_candidate_whose_bibtex_run_fails_is_not_accepted(
    tmp_path, monkeypatch, fake_tex
):
    broken = document("Adapters \\citep{Hu2022Lora} help.", bibliography="missing")

    agent, prompts = refine(
        tmp_path, monkeypatch, [broken, broken], [GOOD, BETTER, BETTER]
    )

    assert agent.current_tex == DRAFT
    assert "I couldn't open database file missing.bib" in prompts[1]

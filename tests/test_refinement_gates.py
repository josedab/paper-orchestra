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
TOO_WIDE = {
    "figure_and_tables": {
        "Table 1": {"detected_issue": "too wide", "suggested_fix": "resize it"}
    }
}


def document(body, bibliography="references"):
    return (
        "\\documentclass{article}\n\\usepackage{natbib}\n\\begin{document}\n"
        f"\\section{{Introduction}}\n{body}\n"
        f"\\bibliographystyle{{plainnat}}\n\\bibliography{{{bibliography}}}\n"
        "\\end{document}\n"
    )


DRAFT = document("Low-rank adapters \\citep{Hu2022Lora} train few weights.")
UNKNOWN_KEY = document("Adapters \\citep{Unknown2024} help.")
REVISED = document("Low-rank adapters \\citep{Hu2022Lora} train 1% of the weights.")


def refine(
    tmp_path,
    monkeypatch,
    candidates,
    reviews,
    formatting_review=NO_ISSUES,
    format_replies=(),
    max_reflections=1,
    draft=DRAFT,
):
    candidates, reviews, format_replies = (
        iter(candidates),
        iter(reviews),
        iter(format_replies),
    )
    prompts, reviewed = [], []

    def generate(model, parts, **kwargs):
        prompts.append("\n".join(part for part in parts if isinstance(part, str)))
        parse = kwargs.get("parse")
        if parse is llm.parse_json_and_latex:
            candidate = next(candidates)
            if isinstance(candidate, str):
                candidate = {"json": {"plan": "revise"}, "latex": candidate}
            return json.dumps(candidate)
        if parse is llm.parse_json:
            return formatting_review
        reply = next(format_replies)
        return reply if parse is None else llm.parse_latex(reply)

    def review(text, model_name):
        reviewed.append(text)
        return next(reviews)

    monkeypatch.setattr(content_refinement_agent.llm, "generate", generate)
    monkeypatch.setattr(
        content_refinement_agent, "pdf_to_grid_images", lambda pdf, output_dir: []
    )
    monkeypatch.setattr(
        content_refinement_agent,
        "load_paper",
        lambda pdf_path: pdf_path.rsplit("/", 1)[-1],
    )
    monkeypatch.setattr(content_refinement_agent, "perform_review_agentreview", review)
    monkeypatch.setattr(
        content_refinement_agent,
        "compare_versions",
        lambda first, second, log, model_name: "B" if first == draft else "A",
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "references.bib").write_text("@article{Hu2022Lora, title={LoRA}}\n")
    (tmp_path / "citation_map.json").write_text(json.dumps(CITATION_MAP))
    (tmp_path / "log.md").write_text("Accuracy is 0.78.\n")
    (tmp_path / "guidelines.md").write_text("Eight pages.\n")
    (tmp_path / "draft.tex").write_text(draft)
    agent = ContentRefinementAgent(
        str(tmp_path / "log.md"),
        str(tmp_path / "citation_map.json"),
        str(tmp_path / "guidelines.md"),
        max_reflections=max_reflections,
        work_dir=str(work_dir),
    )
    agent.run(str(tmp_path / "draft.tex"))
    return agent, prompts, reviewed


def test_a_candidate_whose_bibtex_run_fails_is_not_accepted(
    tmp_path, monkeypatch, fake_tex
):
    broken = document("Adapters \\citep{Hu2022Lora} help.", bibliography="missing")

    agent, prompts, _ = refine(
        tmp_path, monkeypatch, [broken, broken], [GOOD, BETTER, BETTER]
    )

    assert agent.current_tex == DRAFT
    assert "I couldn't open database file missing.bib" in prompts[1]


def test_a_candidate_that_fails_a_gate_gets_one_repair_turn_naming_the_problems(
    tmp_path, monkeypatch, fake_tex
):
    agent, prompts, reviewed = refine(
        tmp_path, monkeypatch, [UNKNOWN_KEY, REVISED], [GOOD, BETTER]
    )

    revisions = [prompt for prompt in prompts if "REFLECTION ITERATION 1" in prompt]
    assert len(revisions) == 2
    assert "`Unknown2024`" in revisions[1]
    assert UNKNOWN_KEY in revisions[1]
    assert reviewed == ["initial_draft.pdf", "refined_paper_v1.pdf"]
    assert agent.current_tex == REVISED
    assert agent.worklogs["v1"]["outcome"] == "ACCEPTED_JUDGE_PREFERRED"


def test_a_candidate_that_fails_again_is_discarded_with_a_worklog_outcome(
    tmp_path, monkeypatch, fake_tex
):
    agent, prompts, reviewed = refine(
        tmp_path, monkeypatch, [UNKNOWN_KEY, UNKNOWN_KEY], [GOOD]
    )

    assert sum("REFLECTION ITERATION 1" in prompt for prompt in prompts) == 2
    assert reviewed == ["initial_draft.pdf"]
    assert agent.current_tex == DRAFT
    entry = agent.worklogs["v1"]
    assert entry["outcome"] == "REJECTED_GATES:citations"
    assert entry["failed_gates"] == ["citations"]
    assert entry["repair_attempted"] is True
    saved = json.loads(
        (tmp_path / "work" / "content_refinement_worklog.json").read_text()
    )
    assert saved["v1"]["outcome"] == "REJECTED_GATES:citations"
    assert agent.outcome.details["revisions_accepted"] == 0
    assert agent.outcome.details["revisions_rejected"] == 1
    assert (tmp_path / "work" / "final_refined_paper.tex").read_text() == DRAFT


def test_a_format_candidate_that_compiles_but_changes_content_is_rejected(
    tmp_path, monkeypatch, fake_tex
):
    changed = (
        "```latex\n" + DRAFT.replace("train few weights", "train no weights") + "\n```"
    )

    agent, prompts, _ = refine(
        tmp_path,
        monkeypatch,
        [],
        [GOOD],
        formatting_review=TOO_WIDE,
        format_replies=[changed, changed],
        max_reflections=0,
    )

    assert sum("LaTeX formatting expert" in prompt for prompt in prompts) == 2
    assert agent.current_tex == DRAFT
    assert agent.format_worklogs["v1"]["outcome"] == "REJECTED_GATES:format_content"
    assert (tmp_path / "work" / "final_refined_paper.tex").read_text() == DRAFT


def test_a_format_candidate_that_only_changes_layout_is_accepted(
    tmp_path, monkeypatch, fake_tex
):
    tightened = DRAFT.replace(
        "\\section{Introduction}", "\\section{Introduction}\\vspace{-2mm}"
    )

    agent, prompts, _ = refine(
        tmp_path,
        monkeypatch,
        [],
        [GOOD],
        formatting_review=TOO_WIDE,
        format_replies=["```latex\n" + tightened + "\n```"],
        max_reflections=0,
    )

    assert agent.current_tex.strip() == tightened.strip()
    assert agent.format_worklogs["v1"]["outcome"] == "ACCEPTED_COMPILE_SUCCESS"


def test_an_accepted_repair_logs_the_plan_that_came_with_it(
    tmp_path, monkeypatch, fake_tex
):
    agent, _, _ = refine(
        tmp_path,
        monkeypatch,
        [
            {"json": {"plan": "first"}, "latex": UNKNOWN_KEY},
            {"json": {"plan": "repaired"}, "latex": REVISED},
        ],
        [GOOD, BETTER],
    )

    assert agent.current_tex == REVISED
    assert agent.worklogs["v1"]["agent_plan"] == {"plan": "repaired"}


def test_a_format_pass_that_pads_a_table_with_empty_column_operands_is_accepted(
    tmp_path, monkeypatch, fake_tex
):
    table = "\\begin{tabular}{lrr}\nA & 2 & 5 \\\\\n\\end{tabular}"
    draft = document(f"Results \\citep{{Hu2022Lora}}.\n{table}")
    padded = draft.replace("{lrr}", "{@{}lrr@{}}")

    agent, _, _ = refine(
        tmp_path,
        monkeypatch,
        [],
        [GOOD],
        formatting_review=TOO_WIDE,
        format_replies=["```latex\n" + padded + "\n```"],
        max_reflections=0,
        draft=draft,
    )

    assert agent.current_tex.strip() == padded.strip()
    assert agent.format_worklogs["v1"]["outcome"] == "ACCEPTED_COMPILE_SUCCESS"


def test_a_format_pass_that_rounds_an_siunitx_column_is_rejected(
    tmp_path, monkeypatch, fake_tex
):
    table = (
        "\\begin{tabular}{lS[table-format=1.3,table-auto-round]}\n"
        "A & 0.246 \\\\\nB & 0.151 \\\\\n\\end{tabular}"
    )
    draft = document(f"Results \\citep{{Hu2022Lora}}.\n{table}")
    rounded = draft.replace("table-format=1.3", "table-format=1.1")

    agent, _, _ = refine(
        tmp_path,
        monkeypatch,
        [],
        [GOOD],
        formatting_review=TOO_WIDE,
        format_replies=["```latex\n" + rounded + "\n```"] * 2,
        max_reflections=0,
        draft=draft,
    )

    assert agent.current_tex == draft
    assert agent.format_worklogs["v1"]["outcome"] == "REJECTED_GATES:format_content"
    assert (tmp_path / "work" / "final_refined_paper.tex").read_text() == draft


def test_a_format_pass_that_wraps_a_table_in_adjustbox_is_accepted(
    tmp_path, monkeypatch, fake_tex
):
    table = "\\begin{tabular}{lrr}\nA & 2 & 5 \\\\\n\\end{tabular}"
    draft = document(f"Results \\citep{{Hu2022Lora}}.\n{table}")
    wrapped = draft.replace(
        "\\begin{document}", "\\usepackage{adjustbox}\n\\begin{document}"
    ).replace(
        table,
        "\\begin{adjustbox}{max width=\\linewidth}\n" + table + "\n\\end{adjustbox}",
    )

    agent, _, _ = refine(
        tmp_path,
        monkeypatch,
        [],
        [GOOD],
        formatting_review=TOO_WIDE,
        format_replies=["```latex\n" + wrapped + "\n```"],
        max_reflections=0,
        draft=draft,
    )

    assert agent.current_tex.strip() == wrapped.strip()
    assert agent.format_worklogs["v1"]["outcome"] == "ACCEPTED_COMPILE_SUCCESS"


def test_a_format_pass_that_discards_an_adjustbox_table_is_rejected(
    tmp_path, monkeypatch, fake_tex
):
    table = "\\begin{tabular}{lrr}\nA & 2 & 5 \\\\\n\\end{tabular}"
    fitted = (
        "\\begin{adjustbox}{max width=\\linewidth}\n" + table + "\n\\end{adjustbox}"
    )
    draft = document(f"Results \\citep{{Hu2022Lora}}.\n{fitted}").replace(
        "\\begin{document}", "\\usepackage{adjustbox}\n\\begin{document}"
    )
    discarded = draft.replace("max width=\\linewidth", "max width=\\linewidth,discard")

    agent, _, _ = refine(
        tmp_path,
        monkeypatch,
        [],
        [GOOD],
        formatting_review=TOO_WIDE,
        format_replies=["```latex\n" + discarded + "\n```"] * 2,
        max_reflections=0,
        draft=draft,
    )

    assert agent.current_tex == draft
    assert agent.format_worklogs["v1"]["outcome"] == "REJECTED_GATES:format_content"
    assert (tmp_path / "work" / "final_refined_paper.tex").read_text() == draft

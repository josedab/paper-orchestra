import ast
import base64
import collections
import json
from pathlib import Path

import pytest
from conftest import VALID_OUTLINE

from autoraters import (
    agent_review,
    lit_review_quality,
    sxs_lit_review_quality,
    sxs_paper_quality,
)
from autoraters.citation_f1 import ReferenceF1V1Evaluator
from methods.agents import content_refinement_agent
from methods.agents.literature_review_agent import HybridLiteratureAgent, PaperData
from methods.agents.outline_agent import OutlineAgent
from methods.agents.section_writing_agent import SectionWritingAgent
from test_llm_boundary import ROOT, production_files
from utils import content_parsing_utils, paper_banana_utils, pdf_utils
from utils.plot_sandbox import RenderResult

pytestmark = pytest.mark.usefixtures("hermetic")

MODEL = "gemini-3.1-pro-preview"
CUTOFF = "2024-10"
PRIORITIES = '{"1": "P0", "2": "P1"}'
VERDICT = '{"comparison_justification": "Paper 1 is clearer.", "winner": "paper_1"}'
LIT_REVIEW = json.dumps(
    {
        "axis_scores": {
            axis: {"score": 50} for axis in lit_review_quality.AxisScores.model_fields
        },
        "overall_score": 50,
    }
)
# Fixed bytes instead of PIL output, because the goldens hash image bytes and
# Pillow's PNG encoder output changed in Pillow 11.1 (zlib-ng).
GRID_PAGES = [
    base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGM8ISfHwMDAxAAGAA0EAQijE05aAAAAAElFTkSuQmCC"
    ),
    base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGOUkzvBwMDAxAAGAAuwAQhFr5DSAAAAAElFTkSuQmCC"
    ),
]
JPEG_BASE64 = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwg"
    "JC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAAIAAgBAREA/8QAFAABAAAAAAAAAAAAAAAA"
    "AAAAAP/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AP//Z"
)
PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj <</Type /Catalog /Pages 2 0 R>> endobj\n"
    b"2 0 obj <</Type /Pages /Kids [3 0 R] /Count 1>> endobj\n"
    b"3 0 obj <</Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]>> endobj\n"
    b"trailer <</Root 1 0 R>>\n"
    b"%%EOF\n"
)
PAPER_TEXT = (
    "Sparse Adapters for Fast Fine-Tuning\n"
    "Abstract. We train a sparse adapter per task and keep the backbone frozen.\n"
    "References\n"
    "[1] E. Hu and Y. Shen. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.\n"
)
RAW_DATA = "method,accuracy\nbase,0.71\nours,0.78"
INTENT = "Title: Accuracy per method\nObjective: Show that sparse adapters beat the base model."
FIGURE_DESC = "A bar chart with two bars: base at 0.71 and ours at 0.78."
RENDER_ERROR = "Plot code timed out after 60 s and was stopped."
BANANA_REFS = [
    {
        "id": "ref_0",
        "visual_intent": "Bar chart of accuracy per method.",
        "content": {"method": ["A", "B"], "accuracy": [0.8, 0.9]},
        "path_to_gt_image": "ref_0.jpg",
    },
    {
        "id": "ref_1",
        "visual_intent": "Line chart of training loss over steps.",
        "content": "step,loss\n1,0.9\n2,0.5",
        "path_to_gt_image": "ref_1.jpg",
    },
]


@pytest.fixture
def paper_banana(tmp_path, monkeypatch):
    plot_dir = tmp_path / "PaperBanana" / "data" / "PaperBananaBench" / "plot"
    plot_dir.mkdir(parents=True)
    (plot_dir / "ref.json").write_text(json.dumps(BANANA_REFS))
    (plot_dir / "ref_0.jpg").write_bytes(base64.b64decode(JPEG_BASE64))
    monkeypatch.setattr(paper_banana_utils, "PB_DIR", str(tmp_path / "PaperBanana"))


def _literature_agent(paper, tmp_path):
    return HybridLiteratureAgent(
        idea_path=paper.idea,
        experimental_log_path=paper.experimental_log,
        latex_template_path=paper.template,
        conference_guidelines_path=paper.guidelines,
        output_dir=str(tmp_path / "literature"),
        model_name=MODEL,
    )


def _refinement_agent(paper, tmp_path):
    return content_refinement_agent.ContentRefinementAgent(
        experimental_log_path=paper.experimental_log,
        citation_map_path=paper.citation_map,
        guidelines_path=paper.guidelines,
        model_name=MODEL,
        max_reflections=1,
        work_dir=str(tmp_path / "refinement"),
    )


def test_outline(gemini_wire, golden, paper):
    gemini_wire.reply_text = json.dumps(VALID_OUTLINE)
    OutlineAgent(model_name=MODEL, cutoff_date=CUTOFF).run(
        paper.idea, paper.experimental_log, paper.template, paper.guidelines
    )
    assert len(gemini_wire.requests) == 1
    config = gemini_wire.requests[0]["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"]["title"] == "Outline"
    golden("gemini/outline", gemini_wire.requests)


@pytest.mark.parametrize("search_type", ["targeted", "exploration"])
def test_literature_discover(gemini_wire, golden, paper, tmp_path, search_type):
    gemini_wire.reply_text = json.dumps(
        {"section_name": "Introduction", "candidates": []}
    )
    task = {
        "section": "Introduction",
        "focus": "parameter-efficient fine-tuning",
        "context": "Hook: fine-tuning is expensive. Gap: dense adapters waste parameters.",
        "search_type": search_type,
    }
    outline = json.loads(Path(paper.outline).read_text())
    _literature_agent(paper, tmp_path)._discover_candidates(task, outline, CUTOFF)
    assert len(gemini_wire.requests) == 1
    golden(f"gemini/literature_discover_{search_type}", gemini_wire.requests)


def test_literature_synthesize(gemini_wire, golden, paper, tmp_path):
    cited = PaperData(
        citation_key="Hu2022Lora",
        title="LoRA: Low-Rank Adaptation of Large Language Models",
        authors=["Edward Hu", "Yelong Shen"],
        venue="ICLR",
        year=2022,
        abstract="We freeze the pretrained weights and train low-rank updates.",
        citation_count=12000,
        found_in_section="Introduction",
        reason="The adapter baseline we compare against.",
    )
    outline = json.loads(Path(paper.outline).read_text())
    _literature_agent(paper, tmp_path)._synthesize_content(outline, [cited], CUTOFF)
    assert len(gemini_wire.requests) == 1
    golden("gemini/literature_synthesize", gemini_wire.requests)


def test_refinement_format_review(gemini_wire, golden, paper, tmp_path, monkeypatch):
    gemini_wire.reply_text = json.dumps({"figure_and_tables": {}, "other_issues": []})
    grids = [tmp_path / "grid_1.png", tmp_path / "grid_2.png"]
    for grid, data in zip(grids, GRID_PAGES):
        grid.write_bytes(data)
    monkeypatch.setattr(
        content_refinement_agent,
        "pdf_to_grid_images",
        lambda pdf_path, output_dir: [str(grid) for grid in grids],
    )
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(PDF)
    _refinement_agent(paper, tmp_path)._get_formatting_review(str(pdf), "fmt_loop_1")
    assert len(gemini_wire.requests) == 1
    golden("gemini/refinement_format_review", gemini_wire.requests)


def test_refinement_run(gemini_wire, golden, paper, tmp_path, monkeypatch, fake_tex):
    fake_tex.pdf_bytes = PDF
    monkeypatch.setattr(
        content_refinement_agent, "pdf_to_grid_images", lambda pdf_path, output_dir: []
    )
    draft = Path(paper.template).read_text()
    monkeypatch.setattr(
        content_refinement_agent,
        "compare_versions",
        lambda first, second, log, model_name: "B" if first == draft else "A",
    )
    agent = _refinement_agent(paper, tmp_path)
    agent._get_peer_review = lambda pdf_path, label: ({"Overall": 5}, 5.0)
    agent._get_formatting_review = lambda pdf_path, label: {
        "figure_and_tables": {
            "Figure 1": {"detected_issue": "too wide", "suggested_fix": "scale"}
        }
    }
    agent.run(paper.template)
    assert len(gemini_wire.requests) == 2, "refinement call and format-fix call"
    golden("gemini/refinement_run", gemini_wire.requests)


def test_refinement_judge(gemini_wire, golden, paper):
    gemini_wire.reply_text = json.dumps(
        {"reasoning": "B names the logged accuracy.", "winner": "B"}
    )
    draft = Path(paper.template).read_text()

    winner = content_refinement_agent.compare_versions(
        draft,
        draft.replace("Method}", "Methods}"),
        Path(paper.experimental_log).read_text(),
        MODEL,
    )

    assert winner == "B"
    assert len(gemini_wire.requests) == 1
    golden("gemini/refinement_judge", gemini_wire.requests)


def test_format_repair(gemini_wire, paper, tmp_path, monkeypatch, fake_tex):
    changed = Path(paper.template).read_text().replace("Method}", "Methods}")
    gemini_wire.reply_text = f"```latex\n{changed}```"
    monkeypatch.setattr(
        content_refinement_agent, "pdf_to_grid_images", lambda pdf_path, output_dir: []
    )
    agent = _refinement_agent(paper, tmp_path)
    agent.max_reflections = 0
    agent._get_peer_review = lambda pdf_path, label: ({"Overall": 5}, 5.0)
    agent._get_formatting_review = lambda pdf_path, label: {
        "figure_and_tables": {
            "Table 1": {"detected_issue": "too wide", "suggested_fix": "resize"}
        }
    }
    agent.run(paper.template)
    assert len(gemini_wire.requests) == 2, "format-fix call and its repair turn"
    assert "format rewrite failed" in json.dumps(gemini_wire.requests[1])
    assert agent.format_worklogs["v1"]["outcome"] == "REJECTED_GATES:format_content"


def test_banana_retrieve(gemini_wire, golden, paper_banana):
    paper_banana_utils.retrieve_few_shot_examples(
        task_name="plot", raw_content=RAW_DATA, description=INTENT, model_name=MODEL
    )
    assert len(gemini_wire.requests) == 1
    golden("gemini/banana_retrieve", gemini_wire.requests)


@pytest.mark.parametrize("case", ["with_image", "text_only"])
def test_banana_caption(gemini_wire, golden, paper_banana, case):
    paper_banana_utils.generate_figure_caption(
        task_name="plot",
        raw_content=RAW_DATA,
        description=INTENT,
        figure_desc=FIGURE_DESC,
        base64_image=JPEG_BASE64 if case == "with_image" else None,
        model_name=MODEL,
    )
    assert len(gemini_wire.requests) == 1
    golden(f"gemini/banana_caption_{case}", gemini_wire.requests)


def test_banana_predict(gemini_wire, golden, paper_banana):
    paper_banana_utils.predict_figure_content(
        task_name="plot",
        raw_content=RAW_DATA,
        description=INTENT,
        examples=BANANA_REFS[:1],
        model_name=MODEL,
    )
    assert len(gemini_wire.requests) == 1
    golden("gemini/banana_predict", gemini_wire.requests)


def test_banana_style(gemini_wire, golden, paper_banana):
    paper_banana_utils.style_figure_content(
        task_name="plot",
        raw_content=RAW_DATA,
        description=INTENT,
        figure_desc=FIGURE_DESC,
        model_name=MODEL,
    )
    assert len(gemini_wire.requests) == 1
    golden("gemini/banana_style", gemini_wire.requests)


@pytest.mark.parametrize("case", ["with_image", "with_notice"])
def test_banana_critique(gemini_wire, golden, paper_banana, case):
    gemini_wire.reply_text = json.dumps({"critic_suggestions": "No changes needed."})
    paper_banana_utils.critique_and_revise_figure(
        task_name="plot",
        raw_content=RAW_DATA,
        description=INTENT,
        figure_desc=FIGURE_DESC,
        render=(
            RenderResult(base64_image=JPEG_BASE64)
            if case == "with_image"
            else RenderResult(error=RENDER_ERROR)
        ),
        round_idx=0,
        model_name=MODEL,
    )
    assert len(gemini_wire.requests) == 1
    golden(f"gemini/banana_critique_{case}", gemini_wire.requests)


def test_banana_plot_code(gemini_wire, golden, paper_banana, monkeypatch):
    monkeypatch.setattr(
        paper_banana_utils, "execute_plot_code_worker", lambda code_text: None
    )
    paper_banana_utils.generate_figure_visuals(
        task_name="plot", figure_description=FIGURE_DESC, model_name=MODEL
    )
    assert len(gemini_wire.requests) == 1
    golden("gemini/banana_plot_code", gemini_wire.requests)


def test_banana_diagram(gemini_wire, golden, paper_banana):
    paper_banana_utils.generate_figure_visuals(
        task_name="diagram",
        figure_description=FIGURE_DESC,
        model_name=MODEL,
        image_model_name="gemini-3-pro-image-preview",
        aspect_ratio="16:9",
    )
    assert len(gemini_wire.requests) == 1, "an image reply ends the retry loop"
    golden("gemini/banana_diagram", gemini_wire.requests)


def test_title_from_citation(gemini_wire, golden):
    content_parsing_utils.extract_paper_title_from_citation(
        "[1] E. Hu and Y. Shen. LoRA: Low-Rank Adap- tation of Large Language Models. ICLR, 2022."
    )
    assert len(gemini_wire.requests) == 1
    golden("gemini/title_from_citation", gemini_wire.requests)


@pytest.mark.parametrize(
    "case, reviewers, calls", [("ensemble", 3, 4), ("single", 1, 1)]
)
def test_review(gemini_wire, golden, case, reviewers, calls):
    agent_review.perform_review_agentreview(
        PAPER_TEXT, MODEL, num_review_ensemble=reviewers
    )
    assert len(gemini_wire.requests) == calls
    golden(f"gemini/review_{case}", gemini_wire.requests)


def test_sxs_paper(gemini_wire, golden, tmp_path):
    gemini_wire.reply_text = VERDICT
    first, second = tmp_path / "first.pdf", tmp_path / "second.pdf"
    first.write_bytes(PDF)
    second.write_bytes(PDF.replace(b"612 792", b"595 842"))
    sxs_paper_quality.rate_sxs_paper_quality(str(first), str(second), model_name=MODEL)
    assert len(gemini_wire.requests) == 1
    golden("gemini/sxs_paper", gemini_wire.requests)


def test_section_writing(gemini_wire, golden, paper, tmp_path, fake_tex):
    filled = (
        Path(paper.template)
        .read_text()
        .replace("\\section{Method}", "\\section{Method}\nWe mask weights.")
        .replace("\\section{Introduction}", "\\section{Introduction}\nAdapters.")
    )
    gemini_wire.reply_text = f"```latex\n{filled}```"
    SectionWritingAgent(
        outline_path=paper.outline,
        template_path=paper.template,
        idea_path=paper.idea,
        experimental_log_path=paper.experimental_log,
        citation_map_path=paper.citation_map,
        figures_info_path=paper.figures_info,
        guidelines_path=paper.guidelines,
        model_name=MODEL,
    ).run(str(tmp_path / "paper.tex"))
    assert len(gemini_wire.requests) == 1
    golden("gemini/section_writing", gemini_wire.requests)


def test_reference_extraction(gemini_wire, golden):
    pdf_utils.extract_reference_from_pdf_text(PAPER_TEXT, model_name=MODEL)
    assert len(gemini_wire.requests) == 1
    golden("gemini/reference_extraction", gemini_wire.requests)


def test_citation_priorities(gemini_wire, golden, tmp_path):
    gemini_wire.reply_text = PRIORITIES
    evaluator = ReferenceF1V1Evaluator(
        api_key=None, log_folder=str(tmp_path), model_name=MODEL
    )
    evaluator._get_citation_priorities("paper", ["ref a", "ref b"])
    assert len(gemini_wire.requests) == 1
    golden("gemini/citation_priorities", gemini_wire.requests)


def test_lit_review_rating(gemini_wire, golden, tmp_path):
    gemini_wire.reply_text = LIT_REVIEW
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(PDF)
    lit_review_quality.rate_single_paper(str(pdf), model_name=MODEL)
    assert len(gemini_wire.requests) == 1
    golden("gemini/lit_review_rating", gemini_wire.requests)


def test_sxs_lit_review(gemini_wire, golden):
    gemini_wire.reply_text = VERDICT
    sxs_lit_review_quality.rate_sxs_lit_review("text one", "text two", model_name=MODEL)
    assert len(gemini_wire.requests) == 1
    golden("gemini/sxs_lit_review", gemini_wire.requests)


TEST_FOR_EACH_CALL = {
    ("methods/agents/outline_agent.py", "OutlineAgent.run"): ("test_outline",),
    (
        "methods/agents/literature_review_agent.py",
        "HybridLiteratureAgent._discover_candidates",
    ): ("test_literature_discover",),
    (
        "methods/agents/literature_review_agent.py",
        "HybridLiteratureAgent._synthesize_content",
    ): ("test_literature_synthesize",),
    (
        "methods/agents/content_refinement_agent.py",
        "ContentRefinementAgent._get_formatting_review",
    ): ("test_refinement_format_review",),
    (
        "methods/agents/content_refinement_agent.py",
        "ContentRefinementAgent._revise",
    ): ("test_refinement_run",),
    (
        "methods/agents/content_refinement_agent.py",
        "ContentRefinementAgent._refine",
    ): ("test_refinement_run", "test_format_repair"),
    ("methods/agents/content_refinement_agent.py", "compare_versions"): (
        "test_refinement_judge",
    ),
    (
        "utils/paper_banana_utils.py",
        "retrieve_few_shot_examples",
    ): ("test_banana_retrieve",),
    ("utils/paper_banana_utils.py", "generate_figure_caption"): (
        "test_banana_caption",
    ),
    ("utils/paper_banana_utils.py", "predict_figure_content"): (
        "test_banana_predict",
    ),
    ("utils/paper_banana_utils.py", "style_figure_content"): ("test_banana_style",),
    (
        "utils/paper_banana_utils.py",
        "critique_and_revise_figure",
    ): ("test_banana_critique",),
    (
        "utils/paper_banana_utils.py",
        "generate_figure_visuals",
    ): ("test_banana_plot_code", "test_banana_diagram"),
    (
        "utils/content_parsing_utils.py",
        "extract_paper_title_from_citation",
    ): ("test_title_from_citation",),
    ("autoraters/agent_review.py", "perform_review_agentreview"): (
        "test_review",
        "test_review",
    ),
    ("autoraters/agent_review.py", "get_meta_review"): ("test_review",),
    ("autoraters/sxs_paper_quality.py", "rate_sxs_paper_quality"): (
        "test_sxs_paper",
    ),
    (
        "methods/agents/section_writing_agent.py",
        "SectionWritingAgent._write",
    ): ("test_section_writing",),
    (
        "utils/pdf_utils.py",
        "extract_reference_from_pdf_text",
    ): ("test_reference_extraction",),
    (
        "autoraters/citation_f1.py",
        "ReferenceF1V1Evaluator._get_citation_priorities",
    ): ("test_citation_priorities",),
    ("autoraters/lit_review_quality.py", "rate_single_paper"): (
        "test_lit_review_rating",
    ),
    (
        "autoraters/sxs_lit_review_quality.py",
        "rate_sxs_lit_review",
    ): ("test_sxs_lit_review",),
}


def _model_calls(path):
    calls = collections.Counter()

    def visit(node, scope):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, (*scope, child.name))
                continue
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and isinstance(child.func.value, ast.Name)
                and child.func.value.id == "llm"
                and child.func.attr in ("generate", "generate_image")
            ):
                calls[".".join(scope)] += 1
            visit(child, scope)

    visit(ast.parse(path.read_text(encoding="utf-8")), ())
    return calls


def test_every_model_call_site_has_a_recorded_request():
    calls = collections.Counter(
        {
            (path.relative_to(ROOT).as_posix(), scope): count
            for path in production_files()
            for scope, count in _model_calls(path).items()
        }
    )
    recorded = collections.Counter(
        {site: len(tests) for site, tests in TEST_FOR_EACH_CALL.items()}
    )
    unrecorded = sorted((calls - recorded).items())
    stale = sorted((recorded - calls).items())
    assert calls == recorded, (
        f"Model calls with no recorded test: {unrecorded}. "
        f"TEST_FOR_EACH_CALL entries with no model call: {stale}."
    )
    named = {test for tests in TEST_FOR_EACH_CALL.values() for test in tests}
    unknown = named - globals().keys()
    assert not unknown, f"TEST_FOR_EACH_CALL names unknown tests: {sorted(unknown)}"

from pathlib import Path

import pytest

from autoraters import sxs_lit_review_quality
from autoraters.citation_f1 import ReferenceF1V1Evaluator
from methods.agents.section_writing_agent import SectionWritingAgent
from utils import pdf_utils

pytestmark = pytest.mark.usefixtures("hermetic")

MODEL = "gpt-4o"
PRIORITIES = '{"1": "P0", "2": "P1"}'
VERDICT = '{"comparison_justification": "Paper 1 is clearer.", "winner": "paper_1"}'
PAPER_TEXT = (
    "Sparse Adapters for Fast Fine-Tuning\n"
    "Abstract. We train a sparse adapter per task and keep the backbone frozen.\n"
    "References\n"
    "[1] E. Hu and Y. Shen. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.\n"
)


def test_section_writing(openai_wire, golden, paper, tmp_path, fake_tex):
    filled = (
        Path(paper.template)
        .read_text()
        .replace("\\section{Method}", "\\section{Method}\nWe mask weights.")
        .replace("\\section{Introduction}", "\\section{Introduction}\nAdapters.")
    )
    openai_wire.reply_text = f"```latex\n{filled}```"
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
    assert len(openai_wire.requests) == 1
    golden("openai/section_writing", openai_wire.requests)


def test_reference_extraction(openai_wire, golden):
    pdf_utils.extract_reference_from_pdf_text(PAPER_TEXT, model_name=MODEL)
    assert len(openai_wire.requests) == 1
    golden("openai/reference_extraction", openai_wire.requests)


def test_citation_priorities(openai_wire, golden, tmp_path):
    openai_wire.reply_text = PRIORITIES
    evaluator = ReferenceF1V1Evaluator(
        api_key=None, log_folder=str(tmp_path), model_name=MODEL
    )
    evaluator._get_citation_priorities("paper", ["ref a", "ref b"])
    assert len(openai_wire.requests) == 1
    golden("openai/citation_priorities", openai_wire.requests)


def test_sxs_lit_review(openai_wire, golden):
    openai_wire.reply_text = VERDICT
    sxs_lit_review_quality.rate_sxs_lit_review("text one", "text two", model_name=MODEL)
    assert len(openai_wire.requests) == 1
    golden("openai/sxs_lit_review", openai_wire.requests)

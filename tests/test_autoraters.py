import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoraters import (
    citation_f1,
    lit_review_quality,
    sxs_lit_review_quality,
    sxs_paper_quality,
)
from utils import llm, pdf_utils

pytestmark = pytest.mark.usefixtures("hermetic")
MODEL = llm.parse_model("gemini:fake")
RATERS = {
    "sxs_paper": lambda pdf: sxs_paper_quality.rate_sxs_paper_quality(pdf, pdf),
    "lit_review": lambda pdf: lit_review_quality.rate_single_paper(pdf),
    "sxs_lit_review": lambda pdf: sxs_lit_review_quality.rate_sxs_lit_review("a", "b"),
}
BATCHES = {
    "lit_review": lambda papers: lit_review_quality.perform_batch_rating(
        {"paper1": str(papers / "paper1" / "latex_writeup" / "final_paper.pdf")},
        str(papers.parent / "ratings.json"),
        max_workers=1,
    ),
    "gt_citations": lambda papers: citation_f1.generate_gt_citations_batch(
        str(papers),
        "raw_materials",
        max_workers=1,
        evaluator_log_folder=str(papers.parent),
    ),
    "citation_f1": lambda papers: citation_f1.review_citation_f1_batch(
        str(papers), max_workers=1
    ),
}


@pytest.fixture
def failing_model(monkeypatch):
    model = SimpleNamespace(calls=0, error=None)

    def generate(name, parts, **kwargs):
        model.calls += 1
        raise model.error

    monkeypatch.setattr(llm, "generate", generate)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return model


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.4")
    return str(path)


@pytest.fixture
def stubbed_citation_steps(monkeypatch):
    monkeypatch.setattr(citation_f1, "load_paper", lambda pdf, num_pages: "paper text")
    monkeypatch.setattr(
        citation_f1.ReferenceF1V1Evaluator,
        "_clean_text_to_list",
        lambda evaluator, raw_text: ([], []),
    )
    monkeypatch.setattr(
        citation_f1.ReferenceF1V1Evaluator,
        "_get_ids_for_ref_list",
        lambda evaluator, titles, filler: (set(), [], []),
    )


@pytest.mark.parametrize("rater", RATERS)
@pytest.mark.parametrize(
    "error",
    [llm.ConfigError("Missing GEMINI_API_KEY."), llm.CallFailed(MODEL, 1, True, "400")],
    ids=["config_error", "permanent"],
)
def test_a_rating_loop_stops_on_an_error_no_retry_can_fix(
    failing_model, pdf, rater, error
):
    failing_model.error = error

    with pytest.raises(type(error)):
        RATERS[rater](pdf)

    assert failing_model.calls == 1


@pytest.mark.parametrize("rater", RATERS)
def test_a_rating_loop_still_retries_a_transient_failure(failing_model, pdf, rater):
    failing_model.error = llm.CallFailed(MODEL, 5, False, "503")

    assert not RATERS[rater](pdf)

    assert failing_model.calls == 5


def test_reference_extraction_raises_a_config_error(failing_model, monkeypatch):
    failing_model.error = llm.ConfigError("Unknown provider 'bogus' in 'bogus:model'.")
    monkeypatch.setattr(pdf_utils, "load_paper", lambda pdf_path: "paper text")

    with pytest.raises(llm.ConfigError, match="bogus"):
        pdf_utils.get_paper_references_from_pdf("paper.pdf", "bogus:model")


@pytest.mark.parametrize(
    "error",
    [
        llm.ConfigError("Missing GEMINI_API_KEY."),
        llm.CallFailed(MODEL, 5, False, "503"),
    ],
    ids=["config_error", "call_failed"],
)
def test_citation_f1_writes_no_ground_truth_cache_after_failed_priorities(
    failing_model, stubbed_citation_steps, monkeypatch, tmp_path, error
):
    failing_model.error = error
    monkeypatch.setattr(
        citation_f1, "get_paper_references_from_pdf", lambda pdf, model_name: ""
    )
    cache = tmp_path / "ground_truth.json"

    with pytest.raises(type(error)):
        citation_f1.get_citation_f1_metrics(
            "original.pdf",
            "generated.pdf",
            log_folder=str(tmp_path),
            gt_cache_path=str(cache),
        )

    assert not cache.exists()


@pytest.mark.parametrize(
    "error",
    [llm.CallFailed(MODEL, 1, True, "400"), llm.CallFailed(MODEL, 5, False, "503")],
    ids=["permanent", "transient"],
)
def test_citation_f1_writes_no_ground_truth_cache_after_a_failed_extraction(
    failing_model, stubbed_citation_steps, monkeypatch, tmp_path, error
):
    failing_model.error = error
    monkeypatch.setattr(pdf_utils, "load_paper", lambda pdf_path: "paper text")
    cache = tmp_path / "ground_truth.json"

    with pytest.raises(llm.CallFailed):
        citation_f1.get_citation_f1_metrics(
            "original.pdf",
            "generated.pdf",
            log_folder=str(tmp_path),
            gt_cache_path=str(cache),
        )

    assert not cache.exists()


def test_citation_f1_raises_when_the_ground_truth_pdf_yields_no_references(
    stubbed_citation_steps, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        citation_f1, "get_paper_references_from_pdf", lambda pdf, model_name: None
    )
    monkeypatch.setattr(llm, "generate", lambda model, parts, **kwargs: {})
    cache = tmp_path / "ground_truth.json"

    with pytest.raises(RuntimeError, match="original.pdf"):
        citation_f1.get_citation_f1_metrics(
            "original.pdf",
            "generated.pdf",
            log_folder=str(tmp_path),
            gt_cache_path=str(cache),
        )

    assert not cache.exists()


@pytest.mark.parametrize("batch", BATCHES)
def test_a_batch_stops_on_a_config_error(failing_model, monkeypatch, tmp_path, batch):
    failing_model.error = llm.ConfigError("Missing GEMINI_API_KEY.")
    monkeypatch.setattr(pdf_utils, "load_paper", lambda pdf_path: "paper text")
    monkeypatch.setattr(citation_f1, "tqdm", lambda iterable, **kwargs: iterable)
    monkeypatch.setattr(
        lit_review_quality,
        "tqdm",
        SimpleNamespace(tqdm=lambda iterable, **kwargs: iterable),
    )
    papers = tmp_path / "papers"
    for name in (
        "paper1.pdf",
        "raw_materials/original_paper.pdf",
        "latex_writeup/final_paper.pdf",
    ):
        (papers / "paper1" / name).parent.mkdir(parents=True, exist_ok=True)
        (papers / "paper1" / name).write_bytes(b"%PDF-1.4")

    with pytest.raises(llm.ConfigError, match="GEMINI_API_KEY"):
        BATCHES[batch](papers)


SXS_BATCHES = {
    "sxs_paper": sxs_paper_quality.perform_sxs_paper_quality_batch,
    "sxs_lit_review": sxs_lit_review_quality.perform_sxs_lit_review_batch,
}


@pytest.mark.parametrize("batch", SXS_BATCHES)
def test_a_failed_sxs_pair_leaves_the_rest_of_the_batch(monkeypatch, tmp_path, batch):
    def generate(model, parts, **kwargs):
        texts = [
            part if isinstance(part, str) else part.data.decode() for part in parts
        ]
        if any("rejected" in text for text in texts):
            raise llm.CallFailed(MODEL, 1, True, "400 request too large")
        return {"winner": "paper_1"}

    monkeypatch.setattr(llm, "generate", generate)
    monkeypatch.setattr(
        sxs_lit_review_quality,
        "load_paper",
        lambda path, min_size: Path(path).read_text(),
    )
    for project in ("ours", "theirs"):
        for pair in ("good", "rejected"):
            (tmp_path / project / pair).mkdir(parents=True)
            (tmp_path / project / pair / "paper.pdf").write_text(f"%PDF {pair}")

    SXS_BATCHES[batch](
        str(tmp_path / "ours"),
        str(tmp_path / "theirs"),
        "paper.pdf",
        "paper.pdf",
        "ours",
        "theirs",
        output_folder=str(tmp_path / "ratings"),
    )

    [ratings] = (tmp_path / "ratings").iterdir()
    results = json.loads(ratings.read_text())
    assert sorted(results) == ["_summary_stats", "good"]
    assert results["_summary_stats"]["total_valid_evals"] == 1


QUEUED_BATCHES = {
    "lit_review": (
        1,
        lambda papers: lit_review_quality.perform_batch_rating(
            {
                folder.name: str(folder / "latex_writeup" / "final_paper.pdf")
                for folder in papers.iterdir()
            },
            str(papers.parent / "ratings.json"),
            max_workers=1,
        ),
    ),
    "gt_citations": (
        1,
        lambda papers: citation_f1.generate_gt_citations_batch(
            str(papers),
            "raw_materials",
            max_workers=1,
            evaluator_log_folder=str(papers.parent),
        ),
    ),
    "citation_f1": (
        1,
        lambda papers: citation_f1.review_citation_f1_batch(str(papers), max_workers=1),
    ),
    "sxs_paper": (
        3,
        lambda papers: sxs_paper_quality.perform_sxs_paper_quality_batch(
            str(papers),
            str(papers),
            "latex_writeup/final_paper.pdf",
            "latex_writeup/final_paper.pdf",
            "ours",
            "theirs",
            output_folder=str(papers.parent / "sxs"),
        ),
    ),
    "sxs_lit_review": (
        3,
        lambda papers: sxs_lit_review_quality.perform_sxs_lit_review_batch(
            str(papers),
            str(papers),
            "latex_writeup/final_paper.pdf",
            "latex_writeup/final_paper.pdf",
            "ours",
            "theirs",
            output_folder=str(papers.parent / "sxs"),
        ),
    ),
}


RUNS_THE_QUEUE = pytest.mark.xfail(
    strict=True, reason="a ConfigError leaves the queued papers running"
)


@pytest.mark.parametrize(
    "batch",
    [
        pytest.param("lit_review", marks=RUNS_THE_QUEUE),
        "gt_citations",
        "citation_f1",
        pytest.param("sxs_paper", marks=RUNS_THE_QUEUE),
        pytest.param("sxs_lit_review", marks=RUNS_THE_QUEUE),
    ],
)
def test_a_config_error_cancels_the_queued_papers(
    monkeypatch, tmp_path, misconfigured_calls, batch
):
    monkeypatch.setattr(llm, "generate", misconfigured_calls.call)
    monkeypatch.setattr(
        citation_f1, "get_paper_references_from_pdf", misconfigured_calls.call
    )
    monkeypatch.setattr(
        sxs_lit_review_quality, "load_paper", lambda path, min_size: "paper text"
    )
    monkeypatch.setattr(citation_f1, "tqdm", lambda iterable, **kwargs: iterable)
    monkeypatch.setattr(
        lit_review_quality,
        "tqdm",
        SimpleNamespace(tqdm=lambda iterable, **kwargs: iterable),
    )
    papers = tmp_path / "papers"
    for index in range(12):
        for name in (
            f"paper{index}.pdf",
            "raw_materials/original_paper.pdf",
            "latex_writeup/final_paper.pdf",
        ):
            (papers / f"paper{index}" / name).parent.mkdir(parents=True, exist_ok=True)
            (papers / f"paper{index}" / name).write_bytes(b"%PDF-1.4")
    workers, run_batch = QUEUED_BATCHES[batch]

    with pytest.raises(llm.ConfigError):
        run_batch(papers)

    assert misconfigured_calls.count <= workers + 1

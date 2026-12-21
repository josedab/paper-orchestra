import json
import time
from types import SimpleNamespace

import pytest
import requests

from autoraters import citation_f1
from utils import llm, pdf_utils, scholar_utils
from utils.scholar_utils import SemanticScholarError

pytestmark = pytest.mark.usefixtures("hermetic")
TITLE = "Attention Is All You Need"
REFERENCE = f"A. Vaswani et al. {TITLE}. NeurIPS 2017."
FOUND = 200


def repeat_last(replies):
    return replies.pop(0) if len(replies) > 1 else replies[0]


@pytest.fixture
def scholar(monkeypatch):
    s2 = SimpleNamespace(replies=[FOUND], requests=0, sleeps=[])

    def get(url, headers=None, params=None, timeout=None):
        s2.requests += 1
        reply = repeat_last(s2.replies)
        if isinstance(reply, dict):
            return SimpleNamespace(status_code=200, headers={}, json=lambda: reply)
        status, retry_after = reply if isinstance(reply, tuple) else (reply, None)
        return SimpleNamespace(
            status_code=status,
            headers={} if retry_after is None else {"Retry-After": retry_after},
            json=lambda: {
                "total": 1,
                "offset": 0,
                "data": [{"paperId": "idA", "title": TITLE}],
            },
        )

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(scholar_utils, "_sleep", s2.sleeps.append)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return s2


@pytest.fixture
def citation_steps(monkeypatch):
    monkeypatch.setattr(
        citation_f1,
        "get_paper_references_from_pdf",
        lambda pdf, model_name: f"[1] {REFERENCE}",
    )
    monkeypatch.setattr(citation_f1, "load_paper", lambda pdf, num_pages: "paper text")
    monkeypatch.setattr(
        citation_f1.ReferenceF1V1Evaluator,
        "_clean_text_to_list",
        lambda evaluator, raw_text: ([REFERENCE], [TITLE]) if raw_text else ([], []),
    )
    monkeypatch.setattr(
        citation_f1.ReferenceF1V1Evaluator,
        "_get_citation_priorities",
        lambda evaluator, paper_text, refs: {"1": "P0"},
    )


def evaluate(tmp_path):
    return citation_f1.get_citation_f1_metrics(
        "original.pdf",
        "generated.pdf",
        log_folder=str(tmp_path),
        gt_cache_path=str(tmp_path / "ground_truth.json"),
    )


def cached_ids(tmp_path):
    return json.loads((tmp_path / "ground_truth.json").read_text())["all_ids"]


def test_identical_references_found_on_both_sides_score_a_full_match(
    scholar, citation_steps, tmp_path
):
    metrics = evaluate(tmp_path)

    assert (metrics["overall_f1"], metrics["p0_recall"]) == (1.0, 1.0)
    assert cached_ids(tmp_path) == ["idA"]


@pytest.mark.parametrize(
    "replies, cache",
    [([503], None), ([FOUND, 503], ["idA"])],
    ids=["ground_truth", "generated"],
)
def test_a_semantic_scholar_outage_fails_the_evaluation(
    scholar, citation_steps, tmp_path, replies, cache
):
    scholar.replies = replies

    with pytest.raises(SemanticScholarError, match="HTTP 503"):
        evaluate(tmp_path)

    assert not (tmp_path / "metrics.json").exists()
    if cache is None:
        assert not (tmp_path / "ground_truth.json").exists()
    else:
        assert cached_ids(tmp_path) == cache


def test_a_semantic_scholar_error_object_fails_the_evaluation(
    scholar, citation_steps, tmp_path
):
    scholar.replies = [(429, None), {"error": "Internal Server Error"}]

    with pytest.raises(SemanticScholarError, match="unexpected response") as raised:
        evaluate(tmp_path)

    assert (raised.value.kind, raised.value.retries) == ("error", 1)
    assert not (tmp_path / "ground_truth.json").exists()


def test_a_429_storm_that_asks_for_minutes_stops_at_once(
    scholar, citation_steps, tmp_path
):
    scholar.replies = [(429, "120")] * 5 + [FOUND]

    with pytest.raises(SemanticScholarError, match="rate_limited"):
        evaluate(tmp_path)

    assert scholar.requests == 1
    assert not (tmp_path / "ground_truth.json").exists()


def test_429s_recover_after_the_wait_semantic_scholar_asks_for(
    scholar, citation_steps, tmp_path
):
    scholar.replies = [(429, "3"), (429, "3"), FOUND]

    metrics = evaluate(tmp_path)

    assert metrics["overall_f1"] == 1.0
    assert scholar.sleeps == [3.0, 3.0]


@pytest.fixture
def real_reference_extraction(monkeypatch):
    def load_paper(pdf_path):
        if pdf_path == "generated.pdf":
            raise OSError("cannot read PDF")
        return "paper text"

    monkeypatch.setattr(
        citation_f1,
        "get_paper_references_from_pdf",
        pdf_utils.get_paper_references_from_pdf,
    )
    monkeypatch.setattr(pdf_utils, "load_paper", load_paper)
    monkeypatch.setattr(
        pdf_utils,
        "extract_reference_from_pdf_text",
        lambda paper_text, model_name: f"[1] {REFERENCE}",
    )


@pytest.mark.xfail(strict=True, reason="an unreadable generated PDF scores F1 0.0")
def test_an_unreadable_generated_pdf_fails_the_evaluation(
    scholar, citation_steps, real_reference_extraction, tmp_path
):
    with pytest.raises(OSError, match="cannot read PDF"):
        evaluate(tmp_path)

    assert not (tmp_path / "metrics.json").exists()
    assert cached_ids(tmp_path) == ["idA"]


def test_a_generated_pdf_without_references_scores_zero(
    scholar, citation_steps, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        citation_f1,
        "get_paper_references_from_pdf",
        lambda pdf, model_name: "" if pdf == "generated.pdf" else f"[1] {REFERENCE}",
    )

    metrics = evaluate(tmp_path)

    assert metrics["counts"]["generated_ids_all"] == 0
    assert metrics["overall_f1"] == 0.0


@pytest.mark.xfail(
    strict=True, reason="reference extraction returns None for a PDF without references"
)
def test_a_readable_pdf_without_references_gives_an_empty_bibliography(monkeypatch):
    monkeypatch.setattr(pdf_utils, "load_paper", lambda pdf_path: "paper text")
    monkeypatch.setattr(llm, "generate", lambda model, parts, **kwargs: " \n")

    assert pdf_utils.get_paper_references_from_pdf("paper.pdf") == ""

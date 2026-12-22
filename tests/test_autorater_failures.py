import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from autoraters import (
    citation_f1,
    lit_review_quality,
    sxs_lit_review_quality,
    sxs_paper_quality,
)
from utils import llm, pdf_utils, scholar_utils
from utils.llm import _core
from utils.scholar_utils import SemanticScholarError

pytestmark = pytest.mark.usefixtures("hermetic")
TITLE = "Attention Is All You Need"
REFERENCE = f"A. Vaswani et al. {TITLE}. NeurIPS 2017."
FOUND = 200
PRIORITIES = '{"1": "P0"}'
AXES = (
    "coverage_and_completeness",
    "relevance_and_focus",
    "critical_analysis_and_synthesis",
    "positioning_and_novelty",
    "organization_and_writing",
    "citation_practices_and_rigor",
)
ERROR_REPLY = '{"error": "no verdict"}'
VERDICT = '{"comparison_justification": "Paper 1 is clearer.", "winner": "paper_1"}'
SXS_RATERS = {
    "sxs_paper": lambda pdf: sxs_paper_quality.rate_sxs_paper_quality(pdf, pdf),
    "sxs_lit_review": lambda pdf: sxs_lit_review_quality.rate_sxs_lit_review("a", "b"),
}


def lit_review(overall=90, **axis_scores):
    scores = {axis: {"score": 70, "justification": "Cited."} for axis in AXES}
    for axis, score in axis_scores.items():
        scores[axis] = {"score": score, "justification": "Cited."}
    return json.dumps({"axis_scores": scores, "overall_score": overall})


METRICS = {
    "overall_precision": 1.0,
    "overall_recall": 1.0,
    "overall_f1": 1.0,
    "p0_recall": 1.0,
    "p1_recall": 0.0,
    "counts": {
        "ground_truth_ids_all": 1,
        "ground_truth_ids_p0": 1,
        "ground_truth_ids_p1": 0,
        "generated_ids_all": 1,
        "matches_overall": 1,
        "matches_p0": 1,
        "matches_p1": 0,
    },
}
FAILED_REVIEW = json.dumps(
    {
        **json.loads(lit_review(overall=0, **dict.fromkeys(AXES, 0))),
        "failed": "Could not read the PDF",
    }
)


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
def model(monkeypatch):
    fake = SimpleNamespace(replies=[], requests=[])

    class Provider:
        def complete(self, model_id, request):
            fake.requests.append(request)
            reply = repeat_last(fake.replies)
            return reply(request) if callable(reply) else reply

    monkeypatch.setitem(
        _core.PROVIDERS,
        "gemini",
        _core.ProviderEntry(frozenset(llm.Capability), lambda: Provider),
    )
    monkeypatch.setattr(_core, "_instances", {})
    monkeypatch.setattr(_core, "_sleep", lambda seconds: None)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return fake


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.4")
    return str(path)


@pytest.fixture
def citation_steps(monkeypatch, model):
    model.replies = [PRIORITIES]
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


@pytest.mark.parametrize(
    "record",
    [{"paperId": None, "title": TITLE}, None],
    ids=["null_paper_id", "not_an_object"],
)
def test_a_semantic_scholar_record_without_a_paper_id_fails_the_evaluation(
    scholar, citation_steps, tmp_path, record
):
    scholar.replies = [{"total": 1, "offset": 0, "data": [record]}]

    with pytest.raises(SemanticScholarError, match="paper id"):
        evaluate(tmp_path)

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


def test_a_readable_pdf_without_references_gives_an_empty_bibliography(monkeypatch):
    monkeypatch.setattr(pdf_utils, "load_paper", lambda pdf_path: "paper text")
    monkeypatch.setattr(llm, "generate", lambda model, parts, **kwargs: " \n")

    assert pdf_utils.get_paper_references_from_pdf("paper.pdf") == ""


@pytest.mark.parametrize(
    "bad_reply",
    [
        "{}",
        ERROR_REPLY,
        '{"1": "P2"}',
        "[]",
        '{"1": "P1", "error": "No verdict: PDF extraction failed"}',
    ],
    ids=["empty", "error", "unknown_priority", "list", "reports_a_failure"],
)
def test_an_incomplete_priority_reply_is_resent(
    scholar, citation_steps, model, tmp_path, bad_reply
):
    model.replies = [bad_reply, PRIORITIES]

    metrics = evaluate(tmp_path)

    assert (metrics["p0_recall"], len(model.requests)) == (1.0, 2)


def test_priorities_that_stay_incomplete_fail_without_a_cache(
    scholar, citation_steps, model, tmp_path
):
    model.replies = ["{}"]

    with pytest.raises(llm.CallFailed):
        evaluate(tmp_path)

    assert len(model.requests) == _core.ATTEMPTS
    assert not (tmp_path / "ground_truth.json").exists()


@pytest.mark.parametrize(
    "bad_reply",
    [
        ERROR_REPLY,
        lit_review(overall=140),
        lit_review(overall=True),
        lit_review(relevance_and_focus="high"),
        json.dumps({"overall_score": 90}),
        FAILED_REVIEW,
    ],
    ids=[
        "error",
        "out_of_range",
        "boolean",
        "axis_not_a_number",
        "no_axes",
        "reports_a_failure",
    ],
)
def test_a_lit_review_reply_without_valid_scores_is_resent(model, pdf, bad_reply):
    model.replies = [bad_reply, lit_review(overall=90)]

    rating = lit_review_quality.rate_single_paper(pdf)

    assert (rating.get("overall_score"), len(model.requests)) == (90, 2)


@pytest.mark.parametrize("rater", SXS_RATERS)
@pytest.mark.parametrize(
    "bad_reply",
    [
        ERROR_REPLY,
        '{"winner": "paper_3"}',
        '{"winner": ""}',
        '{"winner": null}',
        json.dumps({"winner": "No verdict due to technical difficulties"}),
        json.dumps({"winner": "paper_2 over paper_1"}),
        json.dumps({"winner": "paper_10"}),
        json.dumps({"winner": "tie", "error": "No verdict: PDF extraction failed"}),
    ],
    ids=[
        "error",
        "unknown_paper",
        "empty",
        "null",
        "tie_inside_a_word",
        "both_papers",
        "paper_10",
        "reports_a_failure",
    ],
)
def test_an_sxs_reply_without_a_valid_winner_is_resent(model, pdf, rater, bad_reply):
    model.replies = [bad_reply, VERDICT]

    verdict = SXS_RATERS[rater](pdf)

    assert (verdict.get("winner"), len(model.requests)) == ("paper_1", 2)


@pytest.mark.parametrize("rater", SXS_RATERS)
@pytest.mark.parametrize("winner", ["Paper 1", " TIE ", "PAPER_2"])
def test_an_sxs_winner_is_read_without_case_or_spacing_noise(model, pdf, rater, winner):
    model.replies = [json.dumps({"winner": winner})]

    verdict = SXS_RATERS[rater](pdf)

    assert (verdict["winner"], len(model.requests)) == (winner, 1)


@pytest.mark.parametrize(
    "module", [sxs_paper_quality, sxs_lit_review_quality], ids=["paper", "lit_review"]
)
def test_two_error_shaped_sxs_verdicts_are_never_scored_as_a_tie(
    model, pdf, tmp_path, monkeypatch, module
):
    model.replies = [ERROR_REPLY]
    monkeypatch.setattr(
        sxs_lit_review_quality, "load_paper", lambda path, min_size: "paper text"
    )
    results = {}

    module._process_and_save_single_sxs(
        "pair",
        pdf,
        pdf,
        str(tmp_path / "sxs.json"),
        results,
        "gemini-3.1-pro-preview",
        "exp1",
        "exp2",
    )

    assert "category_5pt" not in results.get("pair", {})
    assert len(model.requests) > 2


def write_pdfs(root, *paths):
    for path in paths:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(f"%PDF {path}".encode())


def test_lit_review_stats_leave_an_unscored_entry_out_of_the_average(tmp_path):
    ratings = tmp_path / "ratings.json"
    ratings.write_text(
        json.dumps(
            {"good": json.loads(lit_review(overall=90)), "bad": json.loads(ERROR_REPLY)}
        )
    )

    lit_review_quality.print_literature_review_stats(str(ratings))

    summary = json.loads(ratings.read_text())["overall_metrics"]
    assert (summary["overall_score"], summary.get("failed_evaluations")) == (90.0, 1)


def test_a_lit_review_batch_records_a_failed_rating_and_retries_it(model, tmp_path):
    write_pdfs(tmp_path, "good.pdf", "bad.pdf")
    papers = {name: str(tmp_path / f"{name}.pdf") for name in ("good", "bad")}
    ratings = tmp_path / "ratings.json"
    model.replies = [
        lambda request: (
            lit_review(overall=90)
            if llm.Pdf(b"%PDF good.pdf") in request.parts
            else ERROR_REPLY
        )
    ]

    lit_review_quality.perform_batch_rating(papers, str(ratings), max_workers=1)
    lit_review_quality.print_literature_review_stats(str(ratings))

    results = json.loads(ratings.read_text())
    assert "failed" in results.get("bad", {})
    assert (
        results["overall_metrics"]["overall_score"],
        results["overall_metrics"]["failed_evaluations"],
    ) == (90.0, 1)

    model.replies = [lit_review(overall=60)]
    lit_review_quality.perform_batch_rating(papers, str(ratings), max_workers=1)
    lit_review_quality.print_literature_review_stats(str(ratings))

    summary = json.loads(ratings.read_text())["overall_metrics"]
    assert (summary["overall_score"], summary["failed_evaluations"]) == (75.0, 0)


def test_a_citation_f1_batch_records_a_failed_evaluation_and_retries_it(
    scholar, citation_steps, monkeypatch, tmp_path
):
    for paper in ("paper1", "paper2"):
        write_pdfs(
            tmp_path,
            f"{paper}/raw_materials/original_paper.pdf",
            f"{paper}/latex_writeup/final_paper.pdf",
        )
    unreadable = {str(tmp_path / "paper2/latex_writeup/final_paper.pdf")}

    def references(pdf, model_name):
        if pdf in unreadable:
            raise OSError("cannot read PDF")
        return f"[1] {REFERENCE}"

    monkeypatch.setattr(citation_f1, "get_paper_references_from_pdf", references)
    results_path = tmp_path / "citation_f1_results_gemini-3.1-pro-preview.json"

    citation_f1.review_citation_f1_batch(str(tmp_path), max_workers=1)

    results = json.loads(results_path.read_text())
    assert "cannot read PDF" in results.get("paper2", {}).get("failed", "")
    assert (
        results["overall_metrics"]["overall_f1"],
        results["overall_metrics"]["failed_evaluations"],
    ) == (1.0, 1)

    unreadable.clear()
    citation_f1.review_citation_f1_batch(str(tmp_path), max_workers=1)

    summary = json.loads(results_path.read_text())["overall_metrics"]
    assert (summary["scored_papers"], summary["failed_evaluations"]) == (2, 0)


def stats(ratings, tmp_path):
    path = tmp_path / "ratings.json"
    path.write_text(json.dumps(ratings))
    lit_review_quality.print_literature_review_stats(str(path))
    return json.loads(path.read_text())["overall_metrics"]


@pytest.mark.parametrize(
    "extra_axis",
    [{"overall_score": {"score": -1}}, {"notes": "none"}],
    ids=["named_like_the_overall_score", "not_a_score"],
)
def test_lit_review_stats_average_only_the_validated_axes(tmp_path, extra_axis):
    rating = json.loads(lit_review(overall=90))
    rating["axis_scores"].update(extra_axis)

    summary = stats({"good": rating}, tmp_path)

    assert summary["overall_score"] == 90.0
    assert set(summary) == {
        "scored_papers",
        "failed_evaluations",
        "overall_score",
        *AXES,
    }


@pytest.mark.parametrize(
    "bad_rating",
    [
        lit_review(overall=10, relevance_and_focus=True),
        lit_review(overall=10, relevance_and_focus="high"),
        lit_review(overall=10, relevance_and_focus=140),
        FAILED_REVIEW,
    ],
    ids=["bool", "text", "140", "reports_a_failure"],
)
def test_an_invalid_stored_lit_review_is_a_failed_evaluation(
    model, tmp_path, bad_rating
):
    write_pdfs(tmp_path, "good.pdf", "bad.pdf")
    ratings = {
        "good": json.loads(lit_review(overall=90)),
        "bad": json.loads(bad_rating),
    }

    summary = stats(ratings, tmp_path)

    assert (summary["overall_score"], summary["failed_evaluations"]) == (90.0, 1)

    model.replies = [lit_review(overall=60)]
    lit_review_quality.perform_batch_rating(
        {name: str(tmp_path / f"{name}.pdf") for name in ratings},
        str(tmp_path / "ratings.json"),
        max_workers=1,
    )

    assert len(model.requests) == 1


def test_lit_review_stats_still_score_ratings_in_the_legacy_format(tmp_path):
    legacy = {
        "paper_title": "Sparse Adapters",
        "summary": "Thin related work.",
        "overall_quality_score": 80,
        **{
            axis: {"score": 60, "justification": "Cited."}
            for axis in ("clarity", "technical_depth", "connectivity", "presentation")
        },
    }

    summary = stats({"old": legacy}, tmp_path)

    assert (
        summary["overall_score"],
        summary["clarity"],
        summary["failed_evaluations"],
    ) == (
        80.0,
        60.0,
        0,
    )


def test_a_lit_review_batch_records_a_pdf_it_cannot_read(model, tmp_path):
    write_pdfs(tmp_path, "good.pdf")
    (tmp_path / "unreadable.pdf").mkdir()
    papers = {name: str(tmp_path / f"{name}.pdf") for name in ("good", "unreadable")}
    model.replies = [lit_review(overall=90)]

    lit_review_quality.perform_batch_rating(
        papers, str(tmp_path / "ratings.json"), max_workers=1
    )
    summary = stats(json.loads((tmp_path / "ratings.json").read_text()), tmp_path)

    assert (summary["overall_score"], summary["failed_evaluations"]) == (90.0, 1)


@pytest.mark.parametrize(
    "summarize, entry, stale",
    [
        (
            lit_review_quality.print_literature_review_stats,
            {"failed": "CallFailed: no valid reply"},
            {"overall_score": 0},
        ),
        (
            citation_f1.analyze_citation_metrics,
            {"paper_id": "paper1", "failed": "OSError: cannot read PDF"},
            {"overall_f1": 0.0},
        ),
    ],
    ids=["lit_review", "citation_f1"],
)
def test_a_batch_where_every_evaluation_failed_still_writes_its_summary(
    tmp_path, summarize, entry, stale
):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"paper1": entry, "overall_metrics": stale}))

    summarize(str(path))

    assert json.loads(path.read_text())["overall_metrics"] == {
        "scored_papers": 0,
        "failed_evaluations": 1,
    }


@pytest.mark.parametrize(
    "stored_metrics",
    [None, {"error": "no verdict"}],
    ids=["empty", "not_metrics"],
)
def test_a_citation_f1_rerun_retries_a_paper_without_valid_metrics(
    scholar, citation_steps, tmp_path, stored_metrics
):
    write_pdfs(
        tmp_path,
        "paper1/raw_materials/original_paper.pdf",
        "paper1/latex_writeup/final_paper.pdf",
    )
    results_path = tmp_path / "citation_f1_results_gemini-3.1-pro-preview.json"
    results_path.write_text(
        json.dumps({"paper1": {"paper_id": "paper1", "metrics": stored_metrics}})
    )

    citation_f1.review_citation_f1_batch(str(tmp_path), max_workers=1)

    summary = json.loads(results_path.read_text())["overall_metrics"]
    assert (
        summary["overall_f1"],
        summary["scored_papers"],
        summary["failed_evaluations"],
    ) == (1.0, 1, 0)


@pytest.mark.parametrize(
    "bad_metrics",
    [{"error": "no verdict"}, {**METRICS, "overall_f1": "1.0"}],
    ids=["not_metrics", "text_f1"],
)
def test_citation_stats_leave_invalid_stored_metrics_out_of_the_average(
    tmp_path, bad_metrics
):
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps({"paper1": {"metrics": METRICS}, "paper2": {"metrics": bad_metrics}})
    )

    citation_f1.analyze_citation_metrics(str(path))

    summary = json.loads(path.read_text())["overall_metrics"]
    assert (
        summary["overall_f1"],
        summary["scored_papers"],
        summary["failed_evaluations"],
    ) == (1.0, 1, 1)


def test_priorities_follow_the_reference_numbers_not_the_reply_order(
    scholar, citation_steps, model, monkeypatch, tmp_path
):
    other = "LoRA: Low-Rank Adaptation of Large Language Models"
    monkeypatch.setattr(
        citation_f1.ReferenceF1V1Evaluator,
        "_clean_text_to_list",
        lambda evaluator, raw_text: ([REFERENCE, other], [TITLE, other]),
    )
    monkeypatch.setattr(
        citation_f1.ReferenceF1V1Evaluator,
        "_fetch_paper_id",
        lambda evaluator, title: {
            "fetched_paper_id": "idA" if title == TITLE else "idB",
            "fetched_paper_title": title,
        },
    )
    model.replies = ['{"2": "P1", "1": "P0"}']

    evaluate(tmp_path)

    cache = json.loads((tmp_path / "ground_truth.json").read_text())
    assert (cache["p0_ids"], cache["p1_ids"]) == (["idA"], ["idB"])


def mentions(request, word):
    return any(
        word.encode() in (part.data if isinstance(part, llm.Pdf) else part.encode())
        for part in request.parts
    )


@pytest.mark.parametrize(
    "batch",
    [
        sxs_paper_quality.perform_sxs_paper_quality_batch,
        sxs_lit_review_quality.perform_sxs_lit_review_batch,
    ],
    ids=["paper", "lit_review"],
)
def test_an_sxs_batch_summary_counts_its_failed_pairs(
    model, monkeypatch, tmp_path, batch
):
    monkeypatch.setattr(
        sxs_lit_review_quality,
        "load_paper",
        lambda path, min_size: Path(path).read_text(),
    )
    write_pdfs(
        tmp_path,
        *(
            f"{project}/{pair}/paper.pdf"
            for project in ("ours", "theirs")
            for pair in ("good", "broken")
        ),
    )
    model.replies = [
        lambda request: ERROR_REPLY if mentions(request, "broken") else VERDICT
    ]

    batch(
        str(tmp_path / "ours"),
        str(tmp_path / "theirs"),
        "paper.pdf",
        "paper.pdf",
        "ours",
        "theirs",
        output_folder=str(tmp_path / "sxs"),
    )

    [results] = (tmp_path / "sxs").iterdir()
    stats = json.loads(results.read_text())["_summary_stats"]
    assert (stats["total_valid_evals"], stats.get("failed_evals")) == (1, 1)


@pytest.mark.xfail(strict=True, reason="a resumed SxS batch trusts stored verdicts")
@pytest.mark.parametrize(
    "batch",
    [
        sxs_paper_quality.perform_sxs_paper_quality_batch,
        sxs_lit_review_quality.perform_sxs_lit_review_batch,
    ],
    ids=["paper", "lit_review"],
)
@pytest.mark.parametrize(
    "stored_round",
    [
        ERROR_REPLY,
        json.dumps({"winner": "tie", "error": "No verdict: PDF extraction failed"}),
    ],
    ids=["error_object", "tie_with_an_error"],
)
@pytest.mark.parametrize(
    "retry_reply, counts",
    [(VERDICT, (1, 0)), (ERROR_REPLY, (0, 1))],
    ids=["rated_again", "fails_again"],
)
def test_a_resumed_sxs_batch_retries_a_stored_pair_that_failed(
    model, monkeypatch, tmp_path, batch, stored_round, retry_reply, counts
):
    monkeypatch.setattr(
        sxs_lit_review_quality,
        "load_paper",
        lambda path, min_size: Path(path).read_text(),
    )
    write_pdfs(tmp_path, "ours/pair/paper.pdf", "theirs/pair/paper.pdf")

    def run_batch():
        batch(
            str(tmp_path / "ours"),
            str(tmp_path / "theirs"),
            "paper.pdf",
            "paper.pdf",
            "ours",
            "theirs",
            output_folder=str(tmp_path / "sxs"),
        )

    model.replies = [VERDICT]
    run_batch()
    [results_path] = (tmp_path / "sxs").iterdir()
    results = json.loads(results_path.read_text())
    results["pair"]["run2"] = json.loads(stored_round)
    results_path.write_text(json.dumps(results))
    model.requests.clear()
    model.replies = [retry_reply]

    run_batch()

    stats = json.loads(results_path.read_text())["_summary_stats"]
    assert (
        bool(model.requests),
        stats["total_valid_evals"],
        stats["failed_evals"],
    ) == (True, *counts)

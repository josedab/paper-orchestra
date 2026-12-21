import json
import time
from types import SimpleNamespace

import pytest
import requests

from autoraters import citation_f1
from utils import scholar_utils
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


@pytest.mark.xfail(
    strict=True, reason="citation F1 reads a Scholar 503 as a missing paper"
)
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


@pytest.mark.xfail(
    strict=True, reason="citation F1 reads a Scholar error object as a missing paper"
)
def test_a_semantic_scholar_error_object_fails_the_evaluation(
    scholar, citation_steps, tmp_path
):
    scholar.replies = [(429, None), {"error": "Internal Server Error"}]

    with pytest.raises(SemanticScholarError, match="unexpected response") as raised:
        evaluate(tmp_path)

    assert (raised.value.kind, raised.value.retries) == ("error", 1)
    assert not (tmp_path / "ground_truth.json").exists()


@pytest.mark.xfail(
    strict=True, reason="citation F1 retries a 429 every 2 s without a bound"
)
def test_a_429_storm_that_asks_for_minutes_stops_at_once(
    scholar, citation_steps, tmp_path
):
    scholar.replies = [(429, "120")] * 5 + [FOUND]

    with pytest.raises(SemanticScholarError, match="rate_limited"):
        evaluate(tmp_path)

    assert scholar.requests == 1
    assert not (tmp_path / "ground_truth.json").exists()


@pytest.mark.xfail(strict=True, reason="citation F1 ignores Retry-After and sleeps 2 s")
def test_429s_recover_after_the_wait_semantic_scholar_asks_for(
    scholar, citation_steps, tmp_path
):
    scholar.replies = [(429, "3"), (429, "3"), FOUND]

    metrics = evaluate(tmp_path)

    assert metrics["overall_f1"] == 1.0
    assert scholar.sleeps == [3.0, 3.0]

import datetime
import time
from types import SimpleNamespace

import pytest
import requests

from utils.scholar_utils import s2_title_search

TITLE = "LoRA: Low-Rank Adaptation of Large Language Models"


@pytest.fixture
def local_time_east_of_utc(monkeypatch):
    with monkeypatch.context() as patched:
        patched.setenv("TZ", "JST-9")
        time.tzset()
        yield
    time.tzset()


def test_429s_recover_with_counted_retries(fake_s2):
    fake_s2.replies[TITLE] = [
        fake_s2.answer(429, retry_after="3"),
        fake_s2.answer(429, retry_after="3"),
        fake_s2.answer(data=[fake_s2.record(TITLE)]),
    ]

    lookup = s2_title_search(TITLE, 2021, "2024-11")

    assert fake_s2.sleeps == [3.0, 3.0]
    assert (lookup.paper, lookup.retries) == (fake_s2.record(TITLE), 2)


@pytest.mark.parametrize(
    "replies, kind, sleeps",
    [
        ([(429, None)] * 4, "rate_limited", [1, 2, 4]),
        ([(429, "120")], "rate_limited", []),
        ([(503, None)] * 4, "error", [1, 2, 4]),
        ([requests.Timeout("read timed out")] * 4, "error", [1, 2, 4]),
        (
            [requests.exceptions.ChunkedEncodingError("connection broken")] * 4,
            "error",
            [1, 2, 4],
        ),
        ([(403, None)], "error", []),
    ],
    ids=[
        "429",
        "retry_after_over_the_cap",
        "503",
        "timeout",
        "chunked_encoding",
        "403",
    ],
)
def test_a_lookup_without_an_answer_raises_after_bounded_retries(
    fake_s2, replies, kind, sleeps
):
    fake_s2.replies[TITLE] = [
        reply if isinstance(reply, Exception) else fake_s2.answer(*reply)
        for reply in replies
    ]

    with pytest.raises(RuntimeError, match=kind) as raised:
        s2_title_search(TITLE, 2021, "2024-11")

    assert (raised.value.kind, raised.value.retries) == (kind, len(sleeps))
    assert fake_s2.sleeps == sleeps
    assert fake_s2.requests == [TITLE] * len(replies)


@pytest.mark.parametrize(
    "found, reason",
    [
        ([], "no_match"),
        (["Quantum Error Correction With Surface Codes"], "no_match"),
        ([TITLE], "after_cutoff"),
    ],
)
def test_a_miss_says_whether_the_cutoff_dropped_the_title(fake_s2, found, reason):
    late = [fake_s2.record(title, date="2025-03-01") for title in found]
    fake_s2.replies[TITLE] = [fake_s2.answer(data=late)]

    lookup = s2_title_search(TITLE, 2021, "2024-11")

    assert lookup is not None and (lookup.reason, lookup.retries) == (reason, 0)


@pytest.mark.parametrize(
    "retry_at",
    ["Thu Jan  1 12:00:10 2026", "Thu, 01 Jan 2026 12:00:10 -0000"],
    ids=["asctime", "minus_zero_zone"],
)
def test_a_retry_after_date_without_a_zone_is_read_as_gmt(
    fake_s2, local_time_east_of_utc, monkeypatch, retry_at
):
    noon = datetime.datetime(2026, 1, 1, 12, tzinfo=datetime.timezone.utc)
    monkeypatch.setattr(time, "time", noon.timestamp)
    fake_s2.replies[TITLE] = [
        fake_s2.answer(429, retry_after=retry_at),
        fake_s2.answer(data=[fake_s2.record(TITLE)]),
    ]

    s2_title_search(TITLE, 2021, "2024-11")

    assert fake_s2.sleeps == [10.0]


def test_a_null_data_list_is_no_match(fake_s2):
    fake_s2.replies[TITLE] = [
        SimpleNamespace(status_code=200, headers={}, json=lambda: {"data": None})
    ]

    lookup = s2_title_search(TITLE, 2021, "2024-11")

    assert (lookup.reason, lookup.retries) == ("no_match", 0)


ERROR_OBJECT_IS_NO_MATCH = pytest.mark.xfail(
    strict=True, reason="a 200 error object reads as no match"
)


def ok(body):
    return SimpleNamespace(status_code=200, headers={}, json=lambda: body)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            {"error": "Internal Server Error"}, marks=ERROR_OBJECT_IS_NO_MATCH
        ),
        pytest.param({"message": "Too Many Requests"}, marks=ERROR_OBJECT_IS_NO_MATCH),
        [],
    ],
    ids=["error", "message", "list"],
)
def test_an_error_object_in_a_200_is_an_error(fake_s2, body):
    fake_s2.replies[TITLE] = [fake_s2.answer(429), ok(body)]

    with pytest.raises(RuntimeError, match="error") as raised:
        s2_title_search(TITLE, 2021, "2024-11")

    assert (raised.value.kind, raised.value.retries) == ("error", 1)


@pytest.mark.xfail(
    strict=True, reason="a null record raises AttributeError and loses the retries"
)
def test_a_record_that_is_not_an_object_is_skipped(fake_s2):
    fake_s2.replies[TITLE] = [fake_s2.answer(429), ok({"data": [None]})]

    lookup = s2_title_search(TITLE, 2021, "2024-11")

    assert (lookup.reason, lookup.retries) == ("no_match", 1)


@pytest.mark.xfail(
    strict=True, reason="a non-string title raises before the cutoff check"
)
def test_a_malformed_late_record_keeps_the_valid_match(fake_s2):
    malformed = {"title": 42, "year": 2025, "publicationDate": "2025-03-01"}
    fake_s2.replies[TITLE] = [ok({"data": [fake_s2.record(TITLE), malformed]})]

    lookup = s2_title_search(TITLE, 2021, "2024-11")

    assert (lookup.paper, lookup.retries) == (fake_s2.record(TITLE), 0)


def test_a_zero_result_page_is_no_match(fake_s2):
    fake_s2.replies[TITLE] = [ok({"total": 0, "offset": 0})]

    lookup = s2_title_search(TITLE, 2021, "2024-11")

    assert (lookup.reason, lookup.retries) == ("no_match", 0)

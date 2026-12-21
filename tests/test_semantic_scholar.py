import pytest
import requests

from utils.scholar_utils import s2_title_search

TITLE = "LoRA: Low-Rank Adaptation of Large Language Models"


@pytest.mark.xfail(strict=True, reason="a 429 ends the lookup as no match")
def test_429s_recover_with_counted_retries(fake_s2):
    fake_s2.replies[TITLE] = [
        fake_s2.answer(429, retry_after="3"),
        fake_s2.answer(429, retry_after="3"),
        fake_s2.answer(data=[fake_s2.record(TITLE)]),
    ]

    lookup = s2_title_search(TITLE, 2021, "2024-11")

    assert fake_s2.sleeps == [3.0, 3.0]
    assert (lookup.paper, lookup.retries) == (fake_s2.record(TITLE), 2)


@pytest.mark.xfail(strict=True, reason="a failed lookup returns None")
@pytest.mark.parametrize(
    "replies, kind, sleeps",
    [
        ([(429, None)] * 4, "rate_limited", [1, 2, 4]),
        ([(429, "120")], "rate_limited", []),
        ([(503, None)] * 4, "error", [1, 2, 4]),
        ([requests.Timeout("read timed out")] * 4, "error", [1, 2, 4]),
        ([(403, None)], "error", []),
    ],
    ids=["429", "retry_after_over_the_cap", "503", "timeout", "403"],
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


@pytest.mark.xfail(strict=True, reason="a miss returns None")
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

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings
import os
import requests
import time
from typing import List, Dict, Union, Optional
from thefuzz import fuzz  # type: ignore
import datetime
import email.utils
from dataclasses import dataclass

from dotenv import load_dotenv  # type: ignore

cur_dir = os.path.dirname(os.path.realpath(__file__))
load_dotenv(os.path.join(cur_dir, "../.env"))
S2_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
print(f"Semantic Scholar API key: {'Set' if S2_API_KEY else 'Not Set'}")

BACKOFF_S = (1, 2, 4)
MAX_WAIT_S = 30
_sleep = time.sleep


# --- SEMANTIC SCHOLAR UTILS ---


@dataclass(frozen=True)
class S2Match:
    paper: dict
    retries: int


@dataclass(frozen=True)
class S2Miss:
    reason: str
    retries: int


class SemanticScholarError(RuntimeError):
    def __init__(self, kind: str, retries: int, detail: str):
        self.kind = kind
        self.retries = retries
        super().__init__(f"Semantic Scholar {kind} after {retries} retries: {detail}")


def _retry_after_s(rsp) -> float:
    value = rsp.headers.get("Retry-After")
    if value is None:
        return 0.0
    try:
        return max(float(value), 0.0)
    except ValueError:
        pass
    try:
        retry_at = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return 0.0
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=datetime.timezone.utc)
    return max(retry_at.timestamp() - time.time(), 0.0)


def _search_results(body) -> list | None:
    if not isinstance(body, dict):
        return None
    if "data" in body:
        data = body["data"]
        if data is None:
            return []
        return data if isinstance(data, list) else None
    total = body.get("total")
    if isinstance(total, (int, float)) and not isinstance(total, bool):
        return []
    return None


def s2_search(params: dict, headers: dict, timeout: float) -> tuple[list, int]:
    for retries in range(len(BACKOFF_S) + 1):
        try:
            rsp = requests.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                headers=headers,
                params=params,
                timeout=timeout,
            )
        except requests.RequestException as error:
            kind, detail, retry_after = "error", f"{type(error).__name__}: {error}", 0.0
        else:
            if rsp.status_code == 200:
                try:
                    body = rsp.json()
                except ValueError as error:
                    raise SemanticScholarError(
                        "error", retries, f"unreadable response: {error}"
                    ) from error
                results = _search_results(body)
                if results is None:
                    raise SemanticScholarError(
                        "error", retries, f"unexpected response: {body!r:.200}"
                    )
                return results, retries
            if rsp.status_code != 429 and rsp.status_code < 500:
                raise SemanticScholarError("error", retries, f"HTTP {rsp.status_code}")
            kind = "rate_limited" if rsp.status_code == 429 else "error"
            detail, retry_after = f"HTTP {rsp.status_code}", _retry_after_s(rsp)
        if retries == len(BACKOFF_S) or retry_after > MAX_WAIT_S:
            raise SemanticScholarError(kind, retries, detail)
        _sleep(max(BACKOFF_S[retries], retry_after))


def s2_title_search(
    title_query: str, year_hint: int = None, cutoff_date: str = None
) -> S2Match | S2Miss:
    def is_date_valid(p_date, p_year, cutoff_str):
        if not cutoff_str:
            return True
        try:
            c_year, c_month = map(int, cutoff_str.split("-"))
            cutoff_dt = datetime.datetime(c_year, c_month, 1)
            if p_date:
                try:
                    p_dt = datetime.datetime.strptime(p_date, "%Y-%m-%d")
                    return p_dt < cutoff_dt
                except ValueError:
                    pass
            if p_year:
                if p_year < c_year:
                    return True
                if p_year == c_year and c_month > 1:
                    return True
                return False
            return True
        except Exception:
            return True

    results, retries = s2_search(
        {
            "query": title_query,
            "limit": 3,
            "fields": "title,authors,venue,year,abstract,citationCount,journal,publicationDate",
        },
        headers={"X-API-KEY": S2_API_KEY} if S2_API_KEY else {},
        timeout=5,
    )

    best_match = None
    highest_ratio = 0
    filtered_by_cutoff = False

    for r in results:
        title = r.get("title") if isinstance(r, dict) else None
        if not isinstance(title, str) or not title:
            continue

        ratio = fuzz.ratio(title_query.lower(), title.lower())
        if year_hint and r.get("year") == year_hint:
            ratio += 10

        if not is_date_valid(r.get("publicationDate"), r.get("year"), cutoff_date):
            filtered_by_cutoff = filtered_by_cutoff or ratio > 70
            continue

        if ratio > highest_ratio:
            highest_ratio = ratio
            best_match = r

    if highest_ratio > 70:
        return S2Match(best_match, retries)
    return S2Miss("after_cutoff" if filtered_by_cutoff else "no_match", retries)

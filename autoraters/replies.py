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

from utils import llm

FAILURE_KEYS = ("error", "failed")
WINNERS = ("paper_1", "paper_2", "tie")


def reports_failure(reply: dict) -> bool:
    return any(reply.get(key) for key in FAILURE_KEYS)


def parse_reply(text: str) -> dict | None:
    reply = llm.parse_json(text)
    if not isinstance(reply, dict) or reports_failure(reply):
        return None
    return reply


def is_verdict(reply) -> bool:
    if not isinstance(reply, dict) or reports_failure(reply):
        return False
    winner = reply.get("winner")
    return (
        isinstance(winner, str) and winner.strip().lower().replace(" ", "_") in WINNERS
    )


def parse_verdict(text: str) -> dict | None:
    verdict = llm.parse_json(text)
    return verdict if is_verdict(verdict) else None


def is_rated_pair(result) -> bool:
    return (
        isinstance(result, dict)
        and "category_5pt" in result
        and is_verdict(result.get("run1"))
        and is_verdict(result.get("run2"))
    )

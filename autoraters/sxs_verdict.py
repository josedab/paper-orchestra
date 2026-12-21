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

WINNERS = ("paper_1", "paper 1", "paper_2", "paper 2", "tie")


def parse_verdict(text: str) -> dict | None:
    verdict = llm.parse_json(text)
    if not isinstance(verdict, dict) or not isinstance(verdict.get("winner"), str):
        return None
    winner = verdict["winner"].lower()
    return verdict if any(name in winner for name in WINNERS) else None

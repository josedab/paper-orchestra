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

import re
from dataclasses import dataclass
from typing import Literal

Gate = Literal[
    "compile",
    "structure",
    "citations",
    "figures",
    "protected",
    "format_content",
    "repair",
]


@dataclass(frozen=True)
class Problem:
    gate: Gate
    kind: str
    message: str

    def __str__(self) -> str:
        return f"[{self.gate}/{self.kind}] {self.message}"


_QUOTED = r"[`'\"‘]([^`'\"’]+)['\"’]"
_PACKAGE_CONTINUATION = re.compile(r"\n\([\w.@-]+\)\s+")
_MISSING_FILE = (
    re.compile(
        rf"^(?:!\s*)?(?:LaTeX|Package \S+) (?:Error|Warning):\s*File\s+{_QUOTED}\s+not found",
        re.IGNORECASE,
    ),
    re.compile(rf"^!\s*I can't find file\s+{_QUOTED}", re.IGNORECASE),
    re.compile(
        r"^!\s*pdfTeX error:.*\b(?:cannot find|cannot open) (?:image )?file\b",
        re.IGNORECASE,
    ),
)
_UNDEFINED_CITATION = re.compile(
    rf"^(?:LaTeX|Package \S+) Warning:\s*Citation\s+{_QUOTED}.*\bundefined\b",
    re.IGNORECASE,
)
_UNDEFINED_REFERENCE = re.compile(
    rf"^(?:LaTeX|Package \S+) Warning:\s*(?:Hyper )?Reference\s+{_QUOTED}.*\bundefined\b",
    re.IGNORECASE,
)
_UNDEFINED_CITATIONS_SUMMARY = re.compile(
    r"^(?:LaTeX|Package \S+) Warning:\s*There were undefined citations\b",
    re.IGNORECASE,
)
_UNDEFINED_REFERENCES_SUMMARY = re.compile(
    r"^(?:LaTeX|Package \S+) Warning:\s*There were undefined references\b",
    re.IGNORECASE,
)
_NO_FILE = re.compile(r"^No file (.+)\.$")
_TRANSIENT_FILES = (".aux", ".out", ".brf", ".toc", ".lof", ".lot")
_SOURCE_LINE = re.compile(r"^l\.\d+ ")

_MISSING_ENTRY = re.compile(
    r"^(?:Warning--)?I didn't find a database entry for\s+[\"`']([^\"'`]+)[\"']"
)
_BIBTEX_ERRORS = (
    re.compile(r"^I couldn't open (?:(?:database|style|auxiliary) file|file name)\b"),
    re.compile(
        r"^I found no (?:\\citation commands|cite keys|\\bibdata command|database files|\\bibstyle command|style file)\b"
    ),
    re.compile(r"^(?:Repeated entry|I was expecting|Illegal,|Case mismatch error)\b"),
    re.compile(r"^(?!Warning--).+---(?:line \d+ of file|while reading file)\b"),
)
_BIBTEX_SUMMARY = re.compile(
    r"^\(?(?:There (?:was|were) [1-9]\d* error messages?|That was a fatal error)\b"
)


def pdflatex_problems(log: str, *, final: bool) -> tuple[Problem, ...]:
    """Blocking problems in one pdflatex pass. Undefined citations and
    references only block on the final pass, after bibtex and a rerun."""
    lines = [line.rstrip() for line in _PACKAGE_CONTINUATION.sub(" ", log).splitlines()]
    problems = []
    for index, line in enumerate(lines):
        if any(pattern.search(line) for pattern in _MISSING_FILE):
            problems.append(Problem("compile", "missing_file", line.lstrip("! ")))
        elif line.startswith("!"):
            source = next(
                (
                    following
                    for following in lines[index + 1 : index + 5]
                    if _SOURCE_LINE.match(following)
                ),
                None,
            )
            message = line if source is None else f"{line} ({source.strip()})"
            problems.append(Problem("compile", "latex_error", message))
        elif not final:
            continue
        elif _UNDEFINED_CITATION.search(line):
            problems.append(Problem("compile", "undefined_citation", line))
        elif _UNDEFINED_REFERENCE.search(line):
            problems.append(Problem("compile", "undefined_reference", line))
        elif line.startswith("No pages of output"):
            problems.append(Problem("compile", "no_pages", line))
        elif (match := _NO_FILE.match(line)) and not match.group(1).endswith(
            _TRANSIENT_FILES
        ):
            problems.append(Problem("compile", "missing_file", line))
    kinds = {problem.kind for problem in problems}
    if final:
        for summary, kind in (
            (_UNDEFINED_CITATIONS_SUMMARY, "undefined_citation"),
            (_UNDEFINED_REFERENCES_SUMMARY, "undefined_reference"),
        ):
            line = next((line for line in lines if summary.search(line)), None)
            if line is not None and kind not in kinds:
                problems.append(Problem("compile", kind, line))
    return _distinct(problems)


def bibtex_problems(blg: str) -> tuple[Problem, ...]:
    """Blocking problems in a bibtex log, whatever its exit status. A missing
    database entry is only a bibtex warning, but it prints [?] in the paper."""
    problems = []
    for line in (line.rstrip() for line in blg.splitlines()):
        if _MISSING_ENTRY.search(line):
            problems.append(Problem("compile", "undefined_citation", line))
        elif any(pattern.search(line) for pattern in _BIBTEX_ERRORS):
            problems.append(Problem("compile", "bibtex_error", line))
    if not problems:
        summary = next(
            (line for line in blg.splitlines() if _BIBTEX_SUMMARY.search(line)), None
        )
        if summary is not None:
            problems.append(Problem("compile", "bibtex_error", summary.strip("()")))
    return _distinct(problems)


def _distinct(problems: list[Problem]) -> tuple[Problem, ...]:
    return tuple(dict.fromkeys(problems))

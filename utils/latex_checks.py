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

import posixpath
import re
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal, NamedTuple

Gate = Literal[
    "compile",
    "structure",
    "citations",
    "figures",
    "protected",
    "completeness",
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
    lines = [line.rstrip() for line in _PACKAGE_CONTINUATION.sub(" ", log).splitlines()]
    return _distinct(
        _every_pass_problems(lines) + (_final_pass_problems(lines) if final else [])
    )


def _every_pass_problems(lines: list[str]) -> list[Problem]:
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
    return problems


def _final_pass_problems(lines: list[str]) -> list[Problem]:
    problems = []
    for line in lines:
        if _UNDEFINED_CITATION.search(line):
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
    for summary, kind in (
        (_UNDEFINED_CITATIONS_SUMMARY, "undefined_citation"),
        (_UNDEFINED_REFERENCES_SUMMARY, "undefined_reference"),
    ):
        line = next((line for line in lines if summary.search(line)), None)
        if line is not None and kind not in kinds:
            problems.append(Problem("compile", kind, line))
    return problems


def bibtex_problems(blg: str) -> tuple[Problem, ...]:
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


Stage = Literal["literature", "sections", "refinement", "format"]

_CONTROL_WORD = re.compile(r"\\([A-Za-z@]+)")
_OPAQUE_ENVIRONMENTS = ("verbatim", "verbatim*", "lstlisting", "minted", "comment")
_PLACEHOLDERS = {
    "Abstract here.",
    "Introduction here.",
    "Related work here.",
    "Methodology here.",
    "Experimental setup, results, and analysis here.",
    "Conclusion here.",
}
_TITLE_PLACEHOLDERS = {"", "My Title"}
_AUTHOR_PLACEHOLDERS = {
    "",
    r"Ambitious AI Researcher\\ AI Research Institute\\ 123 AI Avenue, ML City\\ {\tt\small researcher@institute.ai}",
    r"Ambitious AI Researcher\\ AI Research Institute\\ 123 AI Avenue, ML City\\ \texttt{researcher@institute.ai}",
}
_LITERATURE_SECTIONS = {"introduction", "related work", "related works"}
_UNLOCKED_PACKAGES = set(
    "booktabs multirow makecell tabularx threeparttable siunitx array amsmath "
    "amssymb amsthm amsfonts mathtools bm nicefrac algorithm algorithmic "
    "algpseudocode algorithm2e subcaption xcolor".split()
)
_OPTIONLESS_PACKAGES = {"adjustbox", "graphicx"}
_JOIN = "\ue000"
# TeX skips spaces and joined comment lines between a command and its argument.
_BLANKS = " \t\n" + _JOIN
_GAP = f"[\\s{_JOIN}]*"
_ENVIRONMENT_NAME = re.compile(_GAP + r"\{([^{}]*)\}")
_USEPACKAGE = re.compile(
    r"\\usepackage" + _GAP + r"(\[[^\]]*\])?" + _GAP + r"\{([^{}]*)\}"
)
_LABEL = re.compile(r"\\label\s*\{([^{}]*)\}")
_LEADING_LABELS = re.compile(r"^(?:\s*\\label\s*\{[^{}]*\})+")
_CITE_COMMAND = re.compile(
    r"cite[a-z]*|nocite|shortcites?|(?:text|paren|auto|foot|smart|super)cite",
    re.IGNORECASE,
)
_NOT_CITE_COMMANDS = {
    "citetext",
    "citestyle",
    "citeindextrue",
    "citeindexfalse",
    "citeindextype",
    "citenumfont",
    "citeauthoryear",
}
_GRAPHICS_EXTENSIONS = (
    ".pdf .png .jpg .mps .jpeg .jbig2 .jb2 .PDF .PNG .JPG .JPEG .JBIG2 .JB2".split()
)
_TAIL_COMMANDS = {"bibliography", "bibliographystyle", "printbibliography", "appendix"}
_BIBLIOGRAPHY_COMMAND = re.compile(
    r"\\(bibliographystyle|bibliography)" + _GAP + r"\{([^{}]*)\}|\\printbibliography\b"
)


def check_rewrite(
    original: str,
    candidate: str,
    *,
    stage: Stage,
    citation_keys: frozenset[str],
    files: frozenset[PurePosixPath],
) -> tuple[Problem, ...]:
    after = _Document(candidate)
    problems = [
        *after.structure,
        *_citation_problems(after, citation_keys),
        *_figure_problems(after, files),
    ]
    before = _Document(original)
    if not after.structure and not before.structure:
        problems += _PROTECTED[stage](before, after)
        if stage == "format":
            problems += _content_problems(before, after, files)
    return _distinct(problems)


class _Document:
    def __init__(self, text: str):
        self.text = text
        self.live = _mask_comments_and_verbatim(text)
        begin = re.search(r"\\begin" + _GAP + r"\{document\}", self.live)
        self.begin = begin.start() if begin else len(self.live)
        self.body_start = begin.end() if begin else len(self.live)
        end = re.compile(r"\\end" + _GAP + r"\{document\}").search(
            self.live, self.body_start
        )
        self.end = end.start() if end else len(self.live)
        self.live = self.live[: self.end]
        self.structure = _structure_problems(self, begin is not None, end is not None)
        self.sections, self.abstract, self.tail, self.appendix = _top_level_regions(
            self
        )

    def line(self, position: int) -> int:
        return self.text.count("\n", 0, position) + 1

    def fixed(self, start: int, end: int) -> str:
        return _normal(self.live[start:end])

    @property
    def first_slot(self) -> int:
        return min([self.tail] + [section.start for section in self.sections])


@dataclass(frozen=True)
class _Span:
    start: int
    end: int


@dataclass(frozen=True)
class _Section:
    start: int
    header_end: int
    end: int
    title: str


_INERT = str.maketrans({char: chr(0xE001 + i) for i, char in enumerate("\\{}%$&#^_~")})
_URL_COMMANDS = {"url", "path", "nolinkurl", "href"}


def _unjoined(text: str) -> str:
    return text.replace(_JOIN, "")


def _normal(text: str) -> str:
    return " ".join(_unjoined(text).split())


def _mask_comments_and_verbatim(text: str) -> str:
    """A comment, its line ending and the next line's indentation become _JOIN,
    because TeX reads nothing there. Verbatim and URL text keeps its characters
    with TeX's special ones made inert, so it is still compared as content."""
    characters, length = list(text), len(text)

    def inert(start: int, end: int) -> None:
        for position in range(start, end):
            characters[position] = characters[position].translate(_INERT)

    def comment(start: int) -> int:
        end = text.find("\n", start)
        end = length if end == -1 else end + 1
        while end < length and text[end] in " \t":
            end += 1
        characters[start:end] = _JOIN * (end - start)
        return end

    def blank(start: int) -> int:
        """Past the spaces and comments TeX skips before an argument."""
        while start < length and text[start] in " \t\n%":
            start = comment(start) if text[start] == "%" else start + 1
        return start

    def delimited(start: int) -> int:
        if start >= length:
            return start
        end = text.find(text[start], start + 1)
        end = length if end == -1 else end
        inert(start + 1, end)
        return end + 1

    def url(name: str, start: int) -> int:
        """\\href reads an option and a braced URL; url.sty's commands read a
        braced URL or one between two copies of any other character."""
        if name == "href":
            start = blank(start)
            option = _bracketed_option(text, start)
            start = start if option is None else blank(option.after)
        else:
            while start < length and text[start] in " \t\n":
                start += 1
        if text[start : start + 1] != "{":
            return start if name == "href" else delimited(start)
        group = _braced_group(text, start)
        end = length if group is None else group.inner_end
        inert(start + 1, end)
        return end + 1

    index = 0
    while index < length:
        character = text[index]
        if character == "%":
            index = comment(index)
        elif character == "\\":
            word = _CONTROL_WORD.match(text, index)
            if word is None:
                index += 2
                continue
            name, index = word.group(1), word.end()
            if name == "verb":
                index = delimited(index + (text[index : index + 1] == "*"))
            elif name in _URL_COMMANDS:
                index = url(name, index)
            elif name == "begin":
                environment = _ENVIRONMENT_NAME.match(text, blank(index))
                if environment and environment.group(1) in _OPAQUE_ENVIRONMENTS:
                    end = text.find(
                        f"\\end{{{environment.group(1)}}}", environment.end()
                    )
                    end = length if end == -1 else end
                    inert(environment.end(), end)
                    index = end
        else:
            index += 1
    return "".join(characters)


class _Bounds(NamedTuple):
    inner_start: int
    inner_end: int
    after: int


def _inner(text: str, bounds: _Bounds) -> str:
    return text[bounds.inner_start : bounds.inner_end]


def _braced_group(text: str, index: int) -> _Bounds | None:
    while index < len(text) and text[index] in _BLANKS:
        index += 1
    if index >= len(text) or text[index] != "{":
        return None
    depth, position = 0, index
    while position < len(text):
        character = text[position]
        if character == "\\":
            position += 2
            continue
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return _Bounds(index + 1, position, position + 1)
        position += 1
    return None


def _bracketed_option(text: str, index: int) -> _Bounds | None:
    while index < len(text) and text[index] in _BLANKS:
        index += 1
    if index >= len(text) or text[index] != "[":
        return None
    depth, position = 0, index + 1
    while position < len(text):
        character = text[position]
        if character == "\\":
            position += 2
            continue
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
        elif character == "]" and depth == 0:
            return _Bounds(index + 1, position, position + 1)
        position += 1
    return None


def _mandatory_argument(text: str, index: int) -> _Bounds | None:
    group = _braced_group(text, index)
    if group is not None:
        return group
    while index < len(text) and text[index] in _BLANKS:
        index += 1
    if index >= len(text):
        return None
    word = _CONTROL_WORD.match(text, index)
    end = word.end() if word else index + (2 if text[index] == "\\" else 1)
    return _Bounds(index, end, end)


def _skip_options(text: str, index: int, most: int) -> int:
    for _ in range(most):
        option = _bracketed_option(text, index)
        if option is None:
            break
        index = option.after
    return index


def _structure_problems(
    document: "_Document", has_begin: bool, has_end: bool
) -> list[Problem]:
    if not has_begin or not has_end:
        missing = "\\begin{document}" if not has_begin else "\\end{document}"
        return [
            Problem(
                "structure",
                "missing_document",
                f"the document has no {missing}; it looks cut off, so return the complete document",
            )
        ]
    live, problems, environments, braces = document.live, [], [], []
    index = 0
    while index < len(live):
        character = live[index]
        if character == "\\":
            word = _CONTROL_WORD.match(live, index)
            if word is None:
                index += 2
                continue
            name = _ENVIRONMENT_NAME.match(live, word.end())
            if word.group(1) in ("begin", "end") and name and index > document.begin:
                environment = name.group(1)
                if environment == "document":
                    pass
                elif word.group(1) == "begin":
                    environments.append((environment, index))
                elif not environments:
                    problems.append(
                        Problem(
                            "structure",
                            "environment_mismatch",
                            f"\\end{{{environment}}} on line {document.line(index)} has no matching \\begin",
                        )
                    )
                else:
                    opened, at = environments.pop()
                    if opened != environment:
                        problems.append(
                            Problem(
                                "structure",
                                "environment_mismatch",
                                f"\\begin{{{opened}}} on line {document.line(at)} is ended by \\end{{{environment}}} on line {document.line(index)}",
                            )
                        )
                index = name.end()
                continue
            index = word.end()
            continue
        if character == "{":
            braces.append(index)
        elif character == "}":
            if braces:
                braces.pop()
            else:
                problems.append(
                    Problem(
                        "structure",
                        "extra_closing_brace",
                        f"the }} on line {document.line(index)} closes no group",
                    )
                )
        index += 1
    for environment, at in environments:
        problems.append(
            Problem(
                "structure",
                "unclosed_environment",
                f"\\begin{{{environment}}} on line {document.line(at)} is never ended",
            )
        )
    if braces:
        problems.append(
            Problem(
                "structure",
                "unclosed_group",
                f"{len(braces)} {{ group(s) are still open at \\end{{document}}, the first on line {document.line(braces[0])}",
            )
        )
    return problems


def _top_level_regions(
    document: "_Document",
) -> tuple[list["_Section"], "_Span | None", int, list["_Section"]]:
    live, sections, abstract, tails = document.live, [], None, []
    braces, depth, index = [], 0, document.body_start
    abstract_start = None
    while index < len(live):
        character = live[index]
        if character == "\\":
            word = _CONTROL_WORD.match(live, index)
            if word is None:
                index += 2
                continue
            name, after = word.group(1), word.end()
            if name in ("begin", "end"):
                environment = _ENVIRONMENT_NAME.match(live, after)
                if environment is not None:
                    label = environment.group(1)
                    if name == "begin":
                        if depth == 0 and not braces and label == "abstract":
                            abstract_start = environment.end()
                        if depth == 0 and label == "thebibliography":
                            tails.append(braces[0] if braces else index)
                        depth += 1
                    else:
                        depth = max(depth - 1, 0)
                        if (
                            depth == 0
                            and label == "abstract"
                            and abstract_start is not None
                        ):
                            abstract = _Span(abstract_start, index)
                            abstract_start = None
                    index = environment.end()
                    continue
            elif depth == 0 and name in _TAIL_COMMANDS:
                tails.append(braces[0] if braces else index)
            elif depth == 0 and not braces and name == "section":
                header = _skip_options(
                    live, after + (live[after : after + 1] == "*"), 1
                )
                title = _braced_group(live, header)
                if title is not None:
                    printed = _LABEL.sub("", _unjoined(_inner(live, title)))
                    sections.append((index, title.after, _normal(printed)))
                    index = title.after
                    continue
            index = after
            continue
        if character == "{":
            braces.append(index)
        elif character == "}" and braces:
            braces.pop()
        index += 1
    tail = min(tails, default=len(live))
    return (
        _slots([section for section in sections if section[0] < tail], tail),
        abstract,
        tail,
        _slots([section for section in sections if section[0] >= tail], len(live)),
    )


def _slots(found: list, end: int) -> list["_Section"]:
    ends = [start for start, _, _ in found[1:]] + [end]
    return [
        _Section(start, header_end, stop, title)
        for (start, header_end, title), stop in zip(found, ends)
    ]


def _citations(live: str):
    for word in _CONTROL_WORD.finditer(live):
        name = word.group(1)
        if not _CITE_COMMAND.fullmatch(name) or name.lower() in _NOT_CITE_COMMANDS:
            continue
        index = word.end() + (live[word.end() : word.end() + 1] == "*")
        keys = _braced_group(live, _skip_options(live, index, 2))
        if keys is None:
            continue
        for key in _inner(live, keys).split(","):
            if _normal(key):
                yield name, _normal(key)


def _citation_problems(document: _Document, citation_keys: frozenset[str]):
    unknown = {}
    for name, key in _citations(document.live):
        if key not in citation_keys and not (name == "nocite" and key == "*"):
            unknown.setdefault(key, name)
    return [
        Problem(
            "citations",
            "unknown_citation",
            f"\\{name} cites `{key}`, which is not a key in citation_map.json",
        )
        for key, name in unknown.items()
    ]


def _command_arguments(live: str, command: str):
    for word in _CONTROL_WORD.finditer(live):
        if word.group(1) == command:
            argument = _braced_group(live, word.end())
            if argument is not None:
                yield word.start(), _inner(live, argument)


class _Graphic(NamedTuple):
    position: int
    target: str
    prefixes: list[str]
    extensions: list[str]


def _includegraphics(live: str) -> Iterator[_Graphic]:
    paths = list(_command_arguments(live, "graphicspath"))
    extensions = list(_command_arguments(live, "DeclareGraphicsExtensions"))
    for word in _CONTROL_WORD.finditer(live):
        if word.group(1) != "includegraphics":
            continue
        index = word.end() + (live[word.end() : word.end() + 1] == "*")
        target = _braced_group(live, _skip_options(live, index, 1))
        if target is None:
            continue
        declared = [argument for at, argument in paths if at < word.start()]
        prefixes = (
            re.findall(r"\{([^{}]*)\}", _unjoined(declared[-1])) if declared else []
        )
        chosen = [argument for at, argument in extensions if at < word.start()]
        yield _Graphic(
            word.start(),
            _normal(_inner(live, target)).strip('"'),
            prefixes,
            (
                [ext.strip() for ext in chosen[-1].split(",") if ext.strip()]
                if chosen
                else _GRAPHICS_EXTENSIONS
            ),
        )


def _find_graphic(target, prefixes, extensions, files) -> tuple[str | None, str]:
    if "\\" in target or "#" in target:
        return None, "its file name is built from a macro"
    if target.startswith("/"):
        return None, "it is an absolute path"
    names = {path.as_posix() for path in files}
    for name in [target, *(target + extension for extension in extensions)]:
        for prefix in ["", *prefixes]:
            joined = posixpath.normpath(posixpath.join(prefix, name))
            if joined == ".." or joined.startswith("../"):
                return None, "it points outside the paper directory"
            if joined in names:
                return joined, ""
    searched = ", ".join(repr(prefix) for prefix in ["", *prefixes])
    return None, f"no such file in {searched}"


def _figure_problems(document: _Document, files: frozenset[PurePosixPath]):
    problems = []
    for position, target, prefixes, extensions in _includegraphics(document.live):
        found, why = _find_graphic(target, prefixes, extensions, files)
        if found is None:
            problems.append(
                Problem(
                    "figures",
                    "missing_figure",
                    f"\\includegraphics{{{target}}} on line {document.line(position)} names no existing file: {why}",
                )
            )
    return problems


def _bibliography(document: _Document) -> list[str]:
    return [
        _normal(match.group(0))
        for match in _BIBLIOGRAPHY_COMMAND.finditer(document.live, document.body_start)
    ]


def _is_empty(document: _Document, start: int, end: int) -> bool:
    body = _LEADING_LABELS.sub("", _unjoined(document.live[start:end]))
    return _normal(body) in _PLACEHOLDERS | {""}


class _PreambleCommand(NamedTuple):
    start: int
    value_start: int
    value_end: int
    end: int


def _preamble_command(document: _Document, command: str) -> _PreambleCommand | None:
    preamble, depth = document.live[: document.begin], 0
    for word in _CONTROL_WORD.finditer(preamble):
        depth = preamble.count("{", 0, word.start()) - preamble.count(
            "}", 0, word.start()
        )
        if word.group(1) == command and depth == 0:
            value = _braced_group(preamble, _skip_options(preamble, word.end(), 1))
            if value is not None:
                return _PreambleCommand(
                    word.start(), value.inner_start, value.inner_end, value.after
                )
    return None


def _comparable_preamble(
    document: _Document, free: dict[str, Literal["drop", "value"]]
) -> str:
    spans = []
    for command, how in free.items():
        found = _preamble_command(document, command)
        if found is not None:
            spans.append(
                (found.start, found.end, "")
                if how == "drop"
                else (found.value_start, found.value_end, f"<{command}>")
            )
    text, cursor, parts = document.live[: document.begin], 0, []
    for start, end, replacement in sorted(spans):
        parts += [text[cursor:start], replacement]
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def _addable(usepackage: re.Match) -> bool:
    packages = {name.strip() for name in usepackage.group(2).split(",")}
    if usepackage.group(1):
        return packages <= _UNLOCKED_PACKAGES
    return packages <= _UNLOCKED_PACKAGES | _OPTIONLESS_PACKAGES


def _locked_preamble(
    before: _Document, after: _Document, free=None, new_packages: bool = True
) -> list[Problem]:
    free = free or {}
    original = _comparable_preamble(before, free)
    candidate = _comparable_preamble(after, free)
    if new_packages:
        loaded = {_normal(match.group(0)) for match in _USEPACKAGE.finditer(original)}
        candidate = _USEPACKAGE.sub(
            lambda match: (
                ""
                if _normal(match.group(0)) not in loaded and _addable(match)
                else match.group(0)
            ),
            candidate,
        )
    if _normal(original) == _normal(candidate):
        return []
    allowed = (
        ", except that new \\usepackage lines may load "
        + ", ".join(sorted(_UNLOCKED_PACKAGES))
        + " with or without options, and "
        + " or ".join(sorted(_OPTIONLESS_PACKAGES))
        + " only without options"
        if new_packages
        else ""
    )
    return [
        Problem(
            "protected",
            "preamble",
            f"the preamble (everything before \\begin{{document}}) must stay exactly as in the input{allowed}",
        )
    ]


def _locked_bibliography(before: _Document, after: _Document) -> list[Problem]:
    if _bibliography(before) == _bibliography(after):
        return []
    return [
        Problem(
            "protected",
            "bibliography",
            f"the bibliography commands must stay {' '.join(_bibliography(before)) or 'absent'}, not {' '.join(_bibliography(after)) or 'removed'}",
        )
    ]


def _unfilled(document: _Document, sections) -> list[Problem]:
    return [
        Problem(
            "completeness",
            "unfilled",
            f"section '{section.title}' still holds no text or only its template placeholder; write it",
        )
        for section in sections
        if _is_empty(document, section.header_end, section.end)
    ]


def _literature_problems(before: _Document, after: _Document) -> list[Problem]:
    problems = _locked_preamble(before, after, new_packages=False) + _unfilled(
        after,
        [
            section
            for section in after.sections
            if section.title.lower() in _LITERATURE_SECTIONS
        ],
    )
    if before.fixed(before.body_start, before.first_slot) != after.fixed(
        after.body_start, after.first_slot
    ):
        problems.append(
            Problem(
                "protected",
                "front",
                "the text between \\begin{document} and the first section, including the abstract, must stay exactly as in the input",
            )
        )
    titles = [section.title for section in before.sections]
    if titles != [section.title for section in after.sections]:
        problems.append(
            Problem(
                "protected",
                "skeleton",
                f"the sections must stay {titles} in this order, not {[section.title for section in after.sections]}",
            )
        )
    else:
        for old, new in zip(before.sections, after.sections):
            if old.title.lower() in _LITERATURE_SECTIONS:
                labels = _LEADING_LABELS.match(
                    _unjoined(before.live[old.header_end : old.end])
                )
                kept = labels is None or _normal(
                    after.live[new.header_end : new.end]
                ).startswith(_normal(labels.group(0)))
                same = kept and before.fixed(old.start, old.header_end) == after.fixed(
                    new.start, new.header_end
                )
            else:
                same = before.fixed(old.start, old.end) == after.fixed(
                    new.start, new.end
                )
            if not same:
                problems.append(
                    Problem(
                        "protected",
                        "section",
                        f"section '{old.title}' must stay exactly as in the input",
                    )
                )
    if before.fixed(before.tail, before.end) != after.fixed(after.tail, after.end):
        problems.append(
            Problem(
                "protected",
                "tail",
                "the bibliography and everything after it must stay exactly as in the input",
            )
        )
    return problems


def _sections_problems(before: _Document, after: _Document) -> list[Problem]:
    free = {}
    for command, placeholders in (
        ("title", _TITLE_PLACEHOLDERS),
        ("author", _AUTHOR_PLACEHOLDERS),
    ):
        found = _preamble_command(before, command)
        if found is None:
            free[command] = "drop"
        elif _normal(before.live[found.value_start : found.value_end]) in placeholders:
            free[command] = "value"
    slots, candidates = (
        before.sections + before.appendix,
        after.sections + after.appendix,
    )
    problems = _locked_preamble(before, after, free) + _unfilled(after, candidates)
    if before.abstract is not None and after.abstract is None:
        problems.append(
            Problem(
                "completeness",
                "missing",
                "the abstract from the input is missing; keep it and write it",
            )
        )
    if after.abstract is not None and _is_empty(
        after, after.abstract.start, after.abstract.end
    ):
        problems.append(
            Problem(
                "completeness",
                "unfilled",
                "the abstract still holds no text or only its template placeholder; write it",
            )
        )
    if before.abstract is not None and not _is_empty(
        before, before.abstract.start, before.abstract.end
    ):
        abstract = after.abstract and after.fixed(
            after.abstract.start, after.abstract.end
        )
        if abstract != before.fixed(before.abstract.start, before.abstract.end):
            problems.append(
                Problem(
                    "protected",
                    "abstract",
                    "the abstract was already written, so it must stay exactly as in the input",
                )
            )
    if _front(before) != _front(after):
        problems.append(
            Problem(
                "protected",
                "front",
                "the text between \\begin{document} and the first section, such as \\maketitle, must stay as in the input",
            )
        )
    written = [after.fixed(section.start, section.end) for section in candidates]
    unused, required, cursor = list(candidates), [], 0
    for section in slots:
        if _is_empty(before, section.header_end, section.end):
            required.append(section)
            continue
        text = before.fixed(section.start, section.end)
        if text in written[cursor:]:
            cursor = written.index(text, cursor) + 1
            unused.remove(candidates[cursor - 1])
        else:
            problems.append(
                Problem(
                    "protected",
                    "section",
                    f"section '{section.title}' was already written, so it must stay exactly as in the input and in the same order",
                )
            )
    for section in _unpaired(before, required, after, unused):
        labels = "".join(
            f" or its \\label{{{label}}}" for label in sorted(_labels(before, section))
        )
        problems.append(
            Problem(
                "completeness",
                "missing",
                f"section '{section.title}' from the input is missing; keep a section with that title{labels} and write it",
            )
        )
    return problems + _locked_bibliography(before, after)


def _labels(document: _Document, section: _Section) -> set[str]:
    """The labels that name the section itself, in its heading or right after
    it."""
    heading = _unjoined(document.live[section.start : section.header_end])
    leading = _LEADING_LABELS.match(
        _unjoined(document.live[section.header_end : section.end])
    )
    own = heading + (leading.group(0) if leading else "")
    return {_normal(label) for label in _LABEL.findall(own)}


def _unpaired(
    before: _Document,
    required: list[_Section],
    after: _Document,
    candidates: list[_Section],
) -> list[_Section]:
    """The required sections left once each is paired with a different
    candidate. A candidate with the same title and label pairs first, then one
    with the same label, then one with the same title."""

    def titled(old: _Section, new: _Section) -> bool:
        return old.title.lower() == new.title.lower()

    def labelled(old: _Section, new: _Section) -> bool:
        return bool(_labels(before, old) & _labels(after, new))

    left, unused = list(required), list(candidates)
    for same in (
        lambda old, new: titled(old, new) and labelled(old, new),
        labelled,
        titled,
    ):
        for old in list(left):
            new = next((new for new in unused if same(old, new)), None)
            if new is not None:
                left.remove(old)
                unused.remove(new)
    return left


def _front(document: _Document) -> str:
    end, abstract = document.first_slot, document.abstract
    if abstract is None or abstract.start >= end:
        return document.fixed(document.body_start, end)
    return " ".join(
        [
            document.fixed(document.body_start, abstract.start),
            "<abstract>",
            document.fixed(abstract.end, end),
        ]
    )


def _refinement_problems(before: _Document, after: _Document) -> list[Problem]:
    return _locked_preamble(before, after) + _locked_bibliography(before, after)


def _format_problems(before: _Document, after: _Document) -> list[Problem]:
    return _locked_preamble(before, after)


_PROTECTED = {
    "literature": _literature_problems,
    "sections": _sections_problems,
    "refinement": _refinement_problems,
    "format": _format_problems,
}


_TOKEN = re.compile(
    r"(?P<num>(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)|(?P<word>[^\W\d_]\w*)|(?P<sym>\S)"
)
_FLOATS = {"figure", "figure*", "table", "table*"}
_WRAPPER_ENVIRONMENTS = {"center", "flushleft", "flushright", "adjustbox"}
# adjustbox keys that only size or place the box. Any other key, such as
# caption, label or discard, can change what prints.
_ADJUSTBOX_LAYOUT_KEYS = set(
    "max width,max height,max totalheight,width,height,totalheight,scale,"
    "keepaspectratio,center,left,right,valign,raise,margin,padding".split(",")
)
_TABLE_OPERANDS = {
    "tabular": "om",
    "tabular*": "mom",
    "tabularx": "mm",
    "tabulary": "mm",
    "longtable": "om",
    "array": "om",
}
# siunitx's S and s columns parse and reformat the numbers in their cells.
_SIUNITX_COLUMNS = "Ss"
# The checks run before TeX does, so a model's *{n} count is written out only
# up to this many characters.
_LONGEST_SPEC = 10_000
_BOX_OPERANDS = {"minipage": "ooom", "subfigure": "om", "subtable": "om"}
_MATH_ENVIRONMENTS = {
    f"{name}{star}"
    for name in ("equation", "align", "gather", "multline", "eqnarray", "flalign")
    for star in ("", "*")
} | {"math", "displaymath", "alignat", "alignat*"}
_ROW_ENVIRONMENTS = (
    set(_TABLE_OPERANDS)
    | {
        f"{name}{star}"
        for name in ("align", "eqnarray", "gather", "multline", "alignat", "flalign")
        for star in ("", "*")
    }
    | {"split", "cases", "matrix", "pmatrix", "bmatrix", "vmatrix", "Bmatrix"}
)
_LAYOUT_COMMANDS = set(
    "centering raggedright raggedleft noindent newpage clearpage smallskip medskip "
    "bigskip hfill vfill quad qquad tiny scriptsize footnotesize small normalsize "
    "large Large LARGE huge Huge FloatBarrier hline arraybackslash".split()
)
_LAYOUT_SYMBOLS = {"\\,", "\\!", "\\:", "\\;"}
_WRAPPERS = set(
    "textbf textit emph textrm textsf texttt textsc underline mbox hbox".split()
)
_LAYOUT_OPERANDS = {
    "vspace": "*m",
    "hspace": "*m",
    "addvspace": "m",
    "enlargethispage": "*m",
    "linespread": "m",
    "resizebox": "*mm",
    "scalebox": "mo",
    "rotatebox": "om",
    "raisebox": "moo",
    "makebox": "oo",
    "pagebreak": "o",
    "nopagebreak": "o",
    "linebreak": "o",
    "nolinebreak": "o",
    "cline": "m",
    "extracolsep": "m",
    "toprule": "o",
    "midrule": "o",
    "bottomrule": "o",
    "addlinespace": "o",
}
_LAYOUT_LENGTHS = set(
    "tabcolsep arraycolsep textfloatsep dbltextfloatsep floatsep dblfloatsep "
    "intextsep abovecaptionskip belowcaptionskip parskip itemsep topsep".split()
)
_DIMENSION = re.compile(
    r"\s*(?:-?(?:\d+\.?\d*|\.\d+)\s*(?:pt|mm|cm|in|ex|em|bp|pc|dd|cc|sp|mu)|\\[A-Za-z@]+)"
    r"(?:\s*(?:plus|minus)\s*-?(?:\d+\.?\d*|\.\d+)\s*(?:fill+|pt|mm|cm|in|ex|em))*"
)
_SIZING_KEYS = {
    "width",
    "height",
    "totalheight",
    "scale",
    "keepaspectratio",
    "angle",
    "origin",
}
_REFERENCE_COMMANDS = {
    "label",
    "ref",
    "eqref",
    "pageref",
    "autoref",
    "cref",
    "Cref",
    "nameref",
    "vref",
}
# Commands outside this table read one mandatory argument.
_ARGUMENT_COUNTS = {
    **dict.fromkeys(
        "item par newline maketitle appendix LaTeX TeX today ldots dots".split(), 0
    ),
    **dict.fromkeys(
        "href textcolor colorbox parbox texorpdfstring setcounter addtocounter".split(),
        2,
    ),
    "fcolorbox": 3,
}


def _skip(text: str, index: int, operands: str) -> int:
    for operand in operands:
        if operand == "*":
            index += text[index : index + 1] == "*"
        elif operand == "o":
            index = _skip_options(text, index, 1)
        else:
            argument = _mandatory_argument(text, index)
            index = index if argument is None else argument.after
    return index


def _matching_end(text: str, name: str, index: int) -> _Span:
    pattern = re.compile(r"\\(begin|end)\s*\{" + re.escape(name) + r"\}")
    depth = 1
    for match in pattern.finditer(text, index):
        depth += 1 if match.group(1) == "begin" else -1
        if depth == 0:
            return _Span(match.start(), match.end())
    return _Span(len(text), len(text))


_Token = tuple[str, str]
_Float = tuple[str, tuple[_Token, ...]]


def _content_tokens(
    text: str, figure: Callable[[str], str], detach_floats: bool
) -> tuple[list[_Token], Counter[_Float]]:
    tokens, floats, rows, groups, index = [], Counter(), [], [], 0
    inline_math, display_math, math_environments = False, False, 0
    pending = 0
    while index < len(text):
        character = text[index]
        in_math = inline_math or display_math or math_environments > 0
        if character in "{}" and in_math:
            tokens.append(("sym", character))
            index += 1
            continue
        if character == "{":
            groups.append(pending - 1 if pending else None)
            if pending:
                tokens.append(("sym", "{"))
            pending = 0
            index += 1
            continue
        if character == "}":
            remaining = groups.pop() if groups else None
            if remaining is not None:
                tokens.append(("sym", "}"))
            pending = remaining or 0
            index += 1
            continue
        if character.isspace() or character == "~":
            index += 1
            continue
        option = _bracketed_option(text, index) if pending and not in_math else None
        if option is not None:
            inner, _ = _content_tokens(_inner(text, option), figure, False)
            tokens += [("sym", "["), *inner, ("sym", "]")]
            index = option.after
            continue
        pending = 0
        if character == "$":
            display = text[index : index + 2] == "$$"
            if display:
                display_math = not display_math
            else:
                inline_math = not inline_math
            tokens.append(("sym", "$$" if display else "$"))
            index += 2 if display else 1
            continue
        if character != "\\":
            match = _TOKEN.match(text, index)
            tokens.append((match.lastgroup, match.group(0)))
            index = match.end()
            continue
        word = _CONTROL_WORD.match(text, index)
        if word is None:
            symbol, index = text[index : index + 2], index + 2
            if symbol in ("\\(", "\\)"):
                inline_math = symbol == "\\("
            elif symbol in ("\\[", "\\]"):
                display_math = symbol == "\\["
            if symbol == "\\\\":
                index = _skip_options(text, index + (text[index : index + 1] == "*"), 1)
                if rows:
                    tokens.append(("sym", symbol))
            elif symbol not in _LAYOUT_SYMBOLS:
                tokens.append(("sym", symbol))
            continue
        name, index = word.group(1), word.end()
        if name in ("begin", "end"):
            environment = _ENVIRONMENT_NAME.match(text, index)
            if environment is None:
                tokens.append(("cmd", name))
                continue
            label, index = environment.group(1), environment.end()
            if name == "begin" and detach_floats and label in _FLOATS:
                start = _skip_options(text, index, 1)
                closing = _matching_end(text, label, start)
                end, index = closing.start, closing.end
                inner, _ = _content_tokens(text[start:end], figure, detach_floats=False)
                floats[(label.rstrip("*"), tuple(inner))] += 1
            elif label in _WRAPPER_ENVIRONMENTS or label in _FLOATS:
                if name == "begin" and label == "adjustbox":
                    kept, index = _adjustbox_keys(text, index)
                    tokens += kept
                continue
            elif label in _TABLE_OPERANDS:
                if name == "begin":
                    index = _skip(text, index, _TABLE_OPERANDS[label][:-1])
                    spec = _mandatory_argument(text, index)
                    if spec is not None:
                        tokens += _column_material(_inner(text, spec), figure)
                        index = spec.after
                    rows.append(label)
                elif rows:
                    rows.pop()
            else:
                tokens.append((name, label))
                if label in _MATH_ENVIRONMENTS:
                    math_environments += 1 if name == "begin" else -1
                if name == "begin":
                    index = _skip(text, index, _BOX_OPERANDS.get(label, ""))
                    if label in _ROW_ENVIRONMENTS:
                        rows.append(label)
                elif label in _ROW_ENVIRONMENTS and rows:
                    rows.pop()
        elif name in _LAYOUT_COMMANDS or name in _WRAPPERS:
            continue
        elif name in _LAYOUT_OPERANDS:
            index = _skip(text, index, _LAYOUT_OPERANDS[name])
        elif name == "cmidrule":
            index = _skip_options(text, index, 1)
            trim = re.compile(r"\s*\([^)]*\)").match(text, index)
            index = _skip(text, trim.end() if trim else index, "m")
        elif name in ("vskip", "hskip", "kern"):
            dimension = _DIMENSION.match(text, index)
            index = dimension.end() if dimension else index
        elif name in ("setlength", "addtolength", "renewcommand"):
            first = _mandatory_argument(text, index)
            length = first and _inner(text, first).strip().lstrip("\\")
            if first and (
                length in _LAYOUT_LENGTHS
                if name != "renewcommand"
                else length == "arraystretch"
            ):
                index = _skip(text, first.after, "m")
            else:
                tokens.append(("cmd", name))
                pending = 2
        elif name == "includegraphics":
            index += text[index : index + 1] == "*"
            options = _bracketed_option(text, index)
            if options is not None:
                for option in _inner(text, options).split(","):
                    if option.split("=")[0].strip() not in _SIZING_KEYS | {""}:
                        tokens.append(("option", " ".join(option.split())))
                index = options.after
            target = _braced_group(text, index)
            if target is not None:
                tokens.append(("file", figure(_inner(text, target).strip().strip('"'))))
                index = target.after
        elif _CITE_COMMAND.fullmatch(name) and name.lower() not in _NOT_CITE_COMMANDS:
            tokens.append(("cmd", name))
            if text[index : index + 1] == "*":
                tokens.append(("sym", "*"))
                index += 1
            for _ in range(2):
                option = _bracketed_option(text, index)
                if option is None:
                    break
                tokens += _content_tokens(
                    _inner(text, option), figure, detach_floats=False
                )[0]
                index = option.after
            keys = _braced_group(text, index)
            if keys is not None:
                tokens += [
                    ("key", key.strip())
                    for key in _inner(text, keys).split(",")
                    if key.strip()
                ]
                index = keys.after
        elif name in _REFERENCE_COMMANDS:
            tokens.append(("cmd", name))
            if text[index : index + 1] == "*":
                tokens.append(("sym", "*"))
                index += 1
            key = _braced_group(text, index)
            if key is not None:
                tokens.append(("key", " ".join(_inner(text, key).split())))
                index = key.after
        elif name == "multicolumn":
            tokens.append(("cmd", name))
            count = _mandatory_argument(text, index)
            spec = count and _mandatory_argument(text, count.after)
            if spec is not None:
                tokens.append(("num", _normal(_inner(text, count))))
                tokens += _column_material(_inner(text, spec), figure)
                index = spec.after
            pending = 1
        elif name == "adjustbox":
            kept, index = _adjustbox_keys(text, index)
            tokens += kept
        elif name == "multirow":
            # \multirow[pos]{rows}[struts]{width}[shift]{text} keeps its row
            # span and text; the rest places the cell.
            tokens.append(("cmd", name))
            span = _mandatory_argument(text, _skip_options(text, index, 1))
            if span is not None:
                tokens.append(("num", _normal(_inner(text, span))))
                index = _skip(text, span.after, "omo")
            pending = 1
        else:
            tokens.append(("cmd", name))
            if text[index : index + 1] == "*":
                tokens.append(("sym", "*"))
                index += 1
            pending = _ARGUMENT_COUNTS.get(name, 1)
    return tokens, floats


def _adjustbox_keys(text: str, index: int) -> tuple[list[_Token], int]:
    """The tokens of an adjustbox key list. Sizing and placement keys are
    layout, and every other key counts with its value."""
    keys = _mandatory_argument(text, index)
    if keys is None:
        return [], index
    kept = [
        ("option", _normal(item))
        for item in _top_level_items(_inner(text, keys))
        if _normal(item.split("=", 1)[0]) not in _ADJUSTBOX_LAYOUT_KEYS
    ]
    return kept, keys.after


def _top_level_items(text: str) -> list[str]:
    """The comma-separated items of a key list, with braced values kept whole."""
    items, depth, start = [], 0, 0
    for position, character in enumerate(text):
        depth += {"{": 1, "}": -1}.get(character, 0)
        if character == "," and depth == 0:
            items.append(text[start:position])
            start = position + 1
    return [item for item in [*items, text[start:]] if item.strip()]


def _column_material(spec: str, figure: Callable[[str], str]) -> list[_Token]:
    """What a column spec prints, each piece tagged with its place. > material
    starts column k, < material ends it, and @ or ! material fills gap k. An
    siunitx column and any column's option count too, because they decide how
    the column's numbers print. Other alignment letters, rules and widths are
    layout."""
    spec, tokens, columns, index = _repeats_written_out(spec), [], 0, 0
    while index < len(spec):
        character = spec[index]
        group = _braced_group(spec, index + 1) if character in "@!<>" else None
        if group is not None:
            printed = _content_tokens(_inner(spec, group), figure, False)[0]
            if printed:
                place = columns + (character == ">")
                tokens += [("column", f"{character}{place}"), *printed]
            index = group.after
        elif character.isalpha():
            columns += 1
            option = _bracketed_option(spec, index + 1)
            if character in _SIUNITX_COLUMNS or option is not None:
                tokens.append(("column", f"{character}{columns}"))
            if option is None:
                index += 1
                continue
            tokens += [
                ("option", _normal(item))
                for item in _inner(spec, option).split(",")
                if item.strip()
            ]
            index = option.after
        elif character in "{[":
            bounds = (_braced_group if character == "{" else _bracketed_option)(
                spec, index
            )
            index = bounds.after if bounds is not None else index + 1
        else:
            index += 1
    return tokens


def _repeats_written_out(spec: str) -> str:
    """The spec with each *{n}{columns} replaced by n copies of its columns."""
    index = spec.find("*")
    while index != -1:
        count = _braced_group(spec, index + 1)
        body = count and _braced_group(spec, count.after)
        times = count and _normal(_inner(spec, count))
        if body is None or not times.isdigit():
            index = spec.find("*", index + 1)
            continue
        columns = _inner(spec, body)
        room = max(_LONGEST_SPEC - len(spec), 0) // max(len(columns), 1)
        spec = spec[:index] + columns * min(int(times), room) + spec[body.after :]
        index = spec.find("*", index)
    return spec


def _float_name(kind: str, tokens: tuple) -> str:
    for current, following in zip(tokens, tokens[1:]):
        if current == ("cmd", "label") and following[0] == "key":
            return f"the {kind} labelled {following[1]}"
    return f"a {kind} without a label"


def _figure_paths(document: _Document, files) -> Callable[[str], str]:
    paths = list(_command_arguments(document.live, "graphicspath"))
    extensions = list(_command_arguments(document.live, "DeclareGraphicsExtensions"))
    prefixes = re.findall(r"\{([^{}]*)\}", _unjoined(paths[-1][1])) if paths else []
    search = (
        [ext.strip() for ext in extensions[-1][1].split(",") if ext.strip()]
        if extensions
        else _GRAPHICS_EXTENSIONS
    )
    return lambda target: _find_graphic(target, prefixes, search, files)[0] or target


def _content_problems(before: _Document, after: _Document, files) -> list[Problem]:
    old, old_floats = _content_tokens(
        _unjoined(before.live[before.body_start :]), _figure_paths(before, files), True
    )
    new, new_floats = _content_tokens(
        _unjoined(after.live[after.body_start :]), _figure_paths(after, files), True
    )
    problems = []
    if old != new:
        at = next(
            (index for index, pair in enumerate(zip(old, new)) if pair[0] != pair[1]),
            min(len(old), len(new)),
        )
        context = " ".join(token for _, token in old[max(at - 6, 0) : at])
        expected = old[at][1] if at < len(old) else "the end of the text"
        found = new[at][1] if at < len(new) else "the end of the text"
        problems.append(
            Problem(
                "format_content",
                "main_tokens",
                f"the text after '{context}' must read '{expected}' as in the input, not '{found}'; a formatting fix may change only layout",
            )
        )
    for kind, tokens in (old_floats - new_floats).elements():
        problems.append(
            Problem(
                "format_content",
                "float_tokens",
                f"{_float_name(kind, tokens)} changed or is missing; a formatting fix may move or resize a float but not change its content",
            )
        )
    for kind, tokens in (new_floats - old_floats).elements():
        problems.append(
            Problem(
                "format_content",
                "float_tokens",
                f"{_float_name(kind, tokens)} does not match any {kind} in the input",
            )
        )
    return problems

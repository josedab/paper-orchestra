import json
import re

_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|,(?=\s*[\]}])', re.DOTALL)
_ESCAPE = re.compile(r"\\(u[0-9a-fA-F]{4}|[A-Za-z]+|.)", re.DOTALL)
_UNICODE = re.compile(r"u[0-9a-fA-F]{4}")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NEWLINE_MACROS = frozenset("""
    nabla nat natexlab natural ncong nearrow neg neq new newblock newcommand
    newenvironment newlength newline newpage newterm newtheorem nexists ngeq
    ngeqslant ngtr nicefrac nleftarrow nleftrightarrow nleq nleqslant nless nmid
    nobreak nocite noindent nolimits nolinebreak nonumber nopagebreak norm
    normalfont normalsize normlone normlp normltwo normlzero normmax not notag
    notin nouppercase nparallel nprec npreceq nrightarrow nsim nsubseteq nsucc
    nsucceq nsupseteq ntriangleleft ntriangleright nu null numberwithin nvdash
    nwarrow nLeftarrow nLeftrightarrow nRightarrow nVdash nvDash nVDash
    """.split())


def _never_text(escape: str) -> bool:
    if escape in ('"', "\\", "/") or _UNICODE.fullmatch(escape):
        return False
    return escape[0] not in "nrt"


_TAB_MACROS = frozenset("""
    tA tB tC tD tE tF tG tH tI tJ tK tL tM tN tO tP tQ tR tS tT tU tV tW tX tY tZ
    tableofcontents tag tan tanh tau tbinom temp tens test text textasciitilde
    textbackslash textbf textcolor textemdash textendash textfraction textheight
    textit textmd textnormal textrm textsc textsf textsl textstyle textsubscript
    textsuperscript texttt textup textwidth tfrac thanks thefootnote thelinenumber
    therefore theta thetitle thickapprox thicksim thinspace thispagestyle tilde
    times tiny title to today todo top topfraction toptitlebar tr train triangle
    triangledown triangleleft trianglelefteq triangleq triangleright
    trianglerighteq tt ttfamily twoalgref twofigref twoheadleftarrow
    twoheadrightarrow twopartref twosecrefs
    """.split())


def _macro_after_one_backslash(escape: str) -> bool:
    if len(escape) == 1:
        return False
    if escape[0] == "r":
        return True
    return escape in (_NEWLINE_MACROS if escape[0] == "n" else _TAB_MACROS)


def _keep_latex(text: str) -> str:
    strings = [token for token in _TOKEN.findall(text) if token.startswith('"')]
    one_backslash = any(
        _never_text(escape) for string in strings for escape in _ESCAPE.findall(string)
    )

    def escape(match: re.Match) -> str:
        name = match.group(1)
        if _never_text(name) or (one_backslash and _macro_after_one_backslash(name)):
            return "\\" + match.group(0)
        return match.group(0)

    def token(match: re.Match) -> str:
        if not match.group(0).startswith('"'):
            return ""
        return _ESCAPE.sub(escape, match.group(0))

    return _TOKEN.sub(token, text)


def _holds_control(value) -> bool:
    if isinstance(value, str):
        return bool(_CONTROL.search(value))
    if isinstance(value, dict):
        return any(_holds_control(k) or _holds_control(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_holds_control(item) for item in value)
    return False


_INVALID = object()
_REJECTED = object()


def _not_json(constant: str):
    raise ValueError(f"{constant} is not JSON.")


def _decode(text: str):
    try:
        value = json.loads(_keep_latex(text), strict=False, parse_constant=_not_json)
    except ValueError:
        return _INVALID
    return _REJECTED if _holds_control(value) else value


def _closing(text: str, start: int) -> int | None:
    depth, in_string, escaped = 0, False, False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                return index
    return None


def _bracketed(text: str):
    index = 0
    while index < len(text):
        if text[index] not in "{[":
            index += 1
            continue
        end = _closing(text, index)
        if end is None:
            return
        yield text[index : end + 1]
        index = end + 1


def _json_reply(response: str):
    if not response or not isinstance(response, str):
        raise ValueError("The reply holds no JSON.")
    fenced = re.findall(r"```json(.*?)```", response, re.DOTALL)
    for candidate in [response, *fenced, *_bracketed(response)]:
        value = _decode(candidate.strip())
        if value is _REJECTED:
            raise ValueError("The reply's JSON holds a control character.")
        if value is not _INVALID:
            return value
    raise ValueError("The reply holds no JSON.")


def parse_json(response: str):
    try:
        value = _json_reply(response)
    except ValueError:
        return None
    return value if isinstance(value, (dict, list)) else None


def _fence(line: str) -> tuple[int, str] | None:
    stripped = line.strip()
    label = stripped.lstrip("`")
    ticks = len(stripped) - len(label)
    label = label.strip()
    if ticks < 3 or "`" in label or any(char.isspace() for char in label):
        return None
    return ticks, label


def _fenced_blocks(text: str) -> list[tuple[str, str]]:
    blocks, label, ticks, lines = [], None, 0, []
    for line in text.split("\n"):
        fence = _fence(line)
        if fence and fence[1] and label in (None, "latex"):
            (ticks, label), lines = fence, []
        elif fence and not fence[1] and label is not None and fence[0] >= ticks:
            blocks.append((label, "\n".join(lines).strip()))
            label = None
        elif label is not None:
            lines.append(line)
    return blocks


def _paper(blocks: list[tuple[str, str]]) -> str | None:
    return next((body for label, body in blocks if label == "latex" and body), None)


def parse_latex(response: str):
    return _paper(_fenced_blocks(response))


def parse_json_and_latex(response_text: str) -> str | None:
    blocks = _fenced_blocks(response_text)
    latex = _paper(blocks)
    if latex is None:
        return None

    worklog = None
    logs = [body for label, body in blocks if label == "json"]
    if logs:
        worklog = _decode(logs[0])
        if worklog is _INVALID or worklog is _REJECTED:
            print(" >> Error: Failed to parse JSON worklog from response.")
            worklog = {"error": "Invalid JSON format returned"}

    return json.dumps({"json": worklog, "latex": latex})

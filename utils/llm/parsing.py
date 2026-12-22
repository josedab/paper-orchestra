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


def _macro_after_one_backslash(escape: str) -> bool:
    return len(escape) > 1 and (escape[0] in "rt" or escape in _NEWLINE_MACROS)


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


def _decode(text: str):
    try:
        value = json.loads(_keep_latex(text), strict=False)
    except json.JSONDecodeError:
        return _INVALID
    return _REJECTED if _holds_control(value) else value


def _json_reply(response: str):
    if not response or not isinstance(response, str):
        raise ValueError("The reply holds no JSON.")
    candidates = re.findall(r"```json(.*?)```", response, re.DOTALL) or re.findall(
        r"(\{.*\}|\[.*\])", response, re.DOTALL
    )
    start, end = response.find("{"), response.rfind("}")
    if start != -1 and end > start:
        candidates.append(response[start : end + 1])
    for candidate in [response, *candidates]:
        value = _decode(candidate.strip())
        if value is _REJECTED:
            raise ValueError("The reply's JSON holds a control character.")
        if value is not _INVALID:
            return value
    raise ValueError("The reply holds no JSON.")


def parse_json(response: str):
    try:
        return _json_reply(response)
    except ValueError:
        return None


_FENCE = re.compile(r"(`{3,})[ \t]*([^`\s]*)[ \t]*")


def _fenced_blocks(text: str) -> list[tuple[str, str]]:
    blocks, label, ticks, lines = [], None, 0, []
    for line in text.splitlines():
        fence = _FENCE.fullmatch(line.strip())
        if fence and fence.group(2):
            label, ticks, lines = fence.group(2), len(fence.group(1)), []
        elif fence and label is not None and len(fence.group(1)) >= ticks:
            blocks.append((label, "\n".join(lines).strip()))
            label = None
        elif label is not None:
            lines.append(line)
    return blocks


def parse_latex(response: str):
    return next(
        (body for label, body in _fenced_blocks(response) if label == "latex" and body),
        None,
    )


def parse_json_and_latex(response_text: str) -> str | None:
    latex = parse_latex(response_text)
    if latex is None:
        return None

    worklog = None
    logs = [body for label, body in _fenced_blocks(response_text) if label == "json"]
    if logs:
        worklog = _decode(logs[0])
        if worklog is _INVALID or worklog is _REJECTED:
            print(" >> Error: Failed to parse JSON worklog from response.")
            worklog = {"error": "Invalid JSON format returned"}

    return json.dumps({"json": worklog, "latex": latex})

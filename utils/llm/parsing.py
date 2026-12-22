import json
import re

_STRING_OR_TRAILING_COMMA = re.compile(r'"(?:[^"\\]|\\.)*"|,(?=\s*[\]}])', re.DOTALL)
_MATH = re.compile(
    r"\$\$.+?\$\$|\$.+?\$|\\\(.+?\\\)|\\\[.+?\\\]|\\begin\{([a-z]+\*?)\}.+?\\end\{\1\}",
    re.DOTALL,
)
_WORD = re.compile(r"[A-Za-z]+")
_LATEX_WORDS = frozenset(
    "nabla neg neq newline newpage noindent nonumber not notin nu tan tanh tau "
    "text textbf textit textrm texttt textwidth tfrac theta tilde times to top".split()
)
_ESCAPE = re.compile(r"\\(u[0-9a-fA-F]{4}|.)", re.DOTALL)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _keep_latex(match: re.Match) -> str:
    token = match.group(0)
    if not token.startswith('"'):
        return ""
    math = [span.span() for span in _MATH.finditer(token)]

    # Models write LaTeX inside JSON strings with one backslash, and \frac,
    # \rho and \beta begin with a JSON escape letter. A backspace, form feed or
    # carriage return before a letter is never prose, so those are LaTeX. A
    # newline or tab before a letter is prose unless it sits in math or the
    # letters spell a LaTeX word. \ne and \ni stay off the word list, because a
    # line can start with "e.g." or "i)".
    def escape(pair: re.Match) -> str:
        char = pair.group(1)
        if len(char) > 1 or char in '"\\/':
            return pair.group(0)
        if char in "bfnrt":
            word = _WORD.match(token, pair.start() + 1).group(0)
            in_math = any(start < pair.start() < end for start, end in math)
            if len(word) == 1 or (
                char in "nt" and not in_math and word not in _LATEX_WORDS
            ):
                return pair.group(0)
        return "\\" + pair.group(0)

    return _ESCAPE.sub(escape, token)


def _holds_control(value) -> bool:
    if isinstance(value, str):
        return bool(_CONTROL.search(value))
    if isinstance(value, dict):
        return any(_holds_control(k) or _holds_control(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_holds_control(item) for item in value)
    return False


def _decode(text: str):
    try:
        value = json.loads(
            _STRING_OR_TRAILING_COMMA.sub(_keep_latex, text), strict=False
        )
    except json.JSONDecodeError:
        return None
    return None if _holds_control(value) else value


def parse_json(response: str):
    if not response or not isinstance(response, str):
        return None

    matches = re.findall(r"```json(.*?)```", response, re.DOTALL) or re.findall(
        r"(\{.*\}|\[.*\])", response, re.DOTALL
    )
    for json_string in matches:
        value = _decode(json_string.strip())
        if value is not None:
            return value

    start_idx = response.find("{")
    end_idx = response.rfind("}")
    if start_idx != -1 and end_idx > start_idx:
        return _decode(response[start_idx : end_idx + 1])
    return None


def parse_latex(response: str):
    match = re.search(r"```latex\s*(.*?)\s*```(?!\w)", response, re.DOTALL)
    return match.group(1) if match and match.group(1) else None


def parse_json_and_latex(response_text: str) -> str | None:
    latex = parse_latex(response_text)
    if latex is None:
        return None

    worklog = None
    json_match = re.search(r"```json\s*(.*?)\s*```", response_text, re.DOTALL)
    if json_match:
        worklog = _decode(json_match.group(1))
        if worklog is None:
            print(" >> Error: Failed to parse JSON worklog from response.")
            worklog = {"error": "Invalid JSON format returned"}

    return json.dumps({"json": worklog, "latex": latex})

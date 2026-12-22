import json
import re

_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|,(?=\s*[\]}])', re.DOTALL)
_ESCAPE = re.compile(r"\\(u[0-9a-fA-F]{4}|[A-Za-z]+|.)", re.DOTALL)
_UNICODE = re.compile(r"u[0-9a-fA-F]{4}")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_DELIMITER = re.compile(r"(?<!\\)(?:\$\$|\$|\\[()\[\]])")
_CLOSER = {"$$": "$$", "$": "$", "\\(": "\\)", "\\[": "\\]"}
_PRICE = re.compile(
    r"\$\d[\d,]*(?:\.\d+)?(?:[kKmMbB]n?)?"
    r"(?:\Z|[\t\n\r]|[.,;:!?)\]](?=\s|\Z)| +(?:[A-Za-z]{2}|\$)|/[A-Za-z])"
)
_EATEN = re.compile(r"([\t\n\r])([A-Za-z]+)")
_ESCAPE_LETTER = {"\t": "t", "\n": "n", "\r": "r"}
_TEXT_COMMANDS = frozenset("""
    newterm nocite ref text textbf textcolor textit textmd textnormal textrm textsc
    textsf textsl textsubscript textsuperscript texttt textup todo
    """.split())
_MACROS = frozenset("""
    nabla nat natexlab natural ncong ne nearrow neg neq new newblock newcommand
    newenvironment newlength newline newpage newterm newtheorem nexists ngeq
    ngeqq ngeqslant ngtr ni nicefrac nleftarrow nleftrightarrow nleq nleqq
    nleqslant nless nmid nobreak nocite noexpand noindent nolimits nolinebreak
    nonscript nonumber nopagebreak norm normalfont normalsize normlone normlp
    normltwo normlzero normmax not notag notin nouppercase nparallel nprec
    npreceq nrightarrow nshortmid nshortparallel nsim nsubseteq nsubseteqq nsucc
    nsucceq nsupseteq nsupseteqq ntriangleleft ntrianglelefteq ntriangleright
    ntrianglerighteq nu null numberwithin nvdash nwarrow nLeftarrow
    nLeftrightarrow nRightarrow nVdash nvDash nVDash
    ra raggedleft raggedright raise raisebox rangechapref rangle rb rbrace
    rbrack rc rceil rd re rect red ref refname reg relax renewcommand reserved
    reset restriction reta rf rfloor rfoot rg rgroup rh rhd rhead rho ri right
    rightarrow rightarrowtail rightharpoondown rightharpoonup rightleftarrows
    rightleftharpoons rightrightarrows rightsquigarrow rightthreetimes
    risingdotseq rj rk rl rlap rm rmA rmB rmC rmD rmE
    rmF rmG rmH rmI rmJ rmK rmL rmM rmN rmO rmP rmQ rmR rmS rmT rmU rmV rmW rmX
    rmY rmZ rmfamily rmoustache rn ro rp rq rr rs rt ru rule rv rva rvb rvc rvd
    rve rvepsilon rvf rvg rvh rvj rvk rvl rvm rvn rvo rvp rvq rvr rvs rvt
    rtimes rvtheta rvu rvv rvw rvx rvy rvz rVert rvert rw rx ry rz
    tA tB tC tD tE tF tG tH tI tJ tK tL tM tN tO tP tQ tR tS tT tU tV tW tX tY tZ
    tableofcontents tag tan tanh tau tbinom temp tens test text textasciitilde
    textbackslash textbf textcolor textdegree textemdash textendash
    textfraction textheight
    textit textmd textnormal textrm textsc textsf textsl textstyle textsubscript
    textsuperscript texttt textup textwidth tfrac thanks thefootnote
    thelinenumber therefore theta thetitle thickapprox thicksim thickspace
    thinspace
    thispagestyle tilde times tiny title to today todo top topfraction
    toptitlebar tr train triangle triangledown triangleleft trianglelefteq
    triangleq triangleright trianglerighteq tt ttfamily twoalgref twofigref
    twoheadleftarrow twoheadrightarrow twopartref twosecrefs
    """.split())


def _never_text(escape: str) -> bool:
    if escape in ('"', "\\", "/") or _UNICODE.fullmatch(escape):
        return False
    return escape[0] not in "nrt"


def _keep_latex(text: str) -> str:
    strings = [token for token in _TOKEN.findall(text) if token.startswith('"')]
    one_backslash = any(
        _never_text(escape) for string in strings for escape in _ESCAPE.findall(string)
    )

    def escape(match: re.Match) -> str:
        name = match.group(1)
        braced = match.string[match.end() : match.end() + 1] == "{"
        if _never_text(name) or (one_backslash and braced and name in _TEXT_COMMANDS):
            return "\\" + match.group(0)
        return match.group(0)

    def token(match: re.Match) -> str:
        if not match.group(0).startswith('"'):
            return ""
        return _ESCAPE.sub(escape, match.group(0))

    return _TOKEN.sub(token, text)


class _Ambiguous(ValueError):
    pass


def _restore_macro(match: re.Match) -> str:
    control, rest = match.groups()
    name = _ESCAPE_LETTER[control] + rest
    if name not in _MACROS:
        return match.group(0)
    if len(rest) == 1:
        raise _Ambiguous(f"{match.group(0)!r} in math could be \\{name}")
    return "\\" + name


def _opens_math(text: str, token: re.Match) -> bool:
    if token.group(0) != "$":
        return token.group(0) in _CLOSER
    after = text[token.end() : token.end() + 1]
    if not after or after in ")]},.;:!?":
        return False
    return not _PRICE.match(text, token.start())


def _math_spans(text: str):
    tokens = list(_DELIMITER.finditer(text))
    unclosed, index = set(), 0
    while index < len(tokens):
        opener, index = tokens[index], index + 1
        kind = opener.group(0)
        if kind in unclosed or not _opens_math(text, opener):
            continue
        closer = next(
            (
                at
                for at in range(index, len(tokens))
                if tokens[at].group(0) == _CLOSER[kind]
            ),
            None,
        )
        if closer is None:
            unclosed.add(kind)
            continue
        yield opener.start(), tokens[closer].end()
        index = closer + 1


def _restore_math(text: str) -> str:
    pieces, last = [], 0
    for start, end in _math_spans(text):
        pieces += [text[last:start], _EATEN.sub(_restore_macro, text[start:end])]
        last = end
    return "".join(pieces) + text[last:]


def _map_strings(value, change):
    if isinstance(value, str):
        return change(value)
    if isinstance(value, dict):
        return {key: _map_strings(item, change) for key, item in value.items()}
    if isinstance(value, list):
        return [_map_strings(item, change) for item in value]
    return value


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
    if _holds_control(value):
        return _REJECTED
    try:
        return _map_strings(value, _restore_math)
    except _Ambiguous:
        return _REJECTED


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


class _Rejected(ValueError):
    pass


def _decoded(candidate: str):
    value = _decode(candidate.strip())
    if value is _REJECTED:
        raise _Rejected(
            "The reply's JSON holds a control character or an ambiguous escape."
        )
    return value


def _json_candidates(response: str):
    if not response or not isinstance(response, str):
        return
    whole = _decoded(response)
    if whole is not _INVALID:
        yield whole, True
        return
    for block in re.findall(r"```json(.*?)```", response, re.DOTALL):
        if (value := _decoded(block)) is not _INVALID:
            yield value, True
    for span in _bracketed(response):
        if (value := _decoded(span)) is not _INVALID:
            yield value, False


def _json_reply(response: str, read):
    errors = []
    for value, _complete in _json_candidates(response):
        try:
            return read(value)
        except ValueError as error:
            errors.append(error)
    raise errors[0] if errors else ValueError("The reply holds no JSON.")


def parse_json(response: str):
    try:
        for value, complete in _json_candidates(response):
            if isinstance(value, dict) or (complete and isinstance(value, list)):
                return value
    except _Rejected:
        return None
    return None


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

import bisect
import json
import re

_QUOTE_OR_ESCAPE = re.compile(r'["\\]')
_TRAILING_COMMA = re.compile(r",(?=\s*[\]}])")
_ESCAPE = re.compile(r"\\(u[0-9a-fA-F]{4}|[A-Za-z]+|.)", re.DOTALL)
_UNICODE = re.compile(r"u[0-9a-fA-F]{4}")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_DELIMITER = re.compile(r"(?<!\\)(?:\\\\)*(\$\$|\$|\\[()\[\]])")
_CLOSER = {"$$": "$$", "\\(": "\\)", "\\[": "\\]"}
_INLINE = frozenset({"$", "\\("})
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


def _json_strings(text: str):
    index = 0
    while (start := text.find('"', index)) != -1:
        at = start + 1
        while (stop := _QUOTE_OR_ESCAPE.search(text, at)) and stop.group() == "\\":
            at = stop.end() + 1
        if not stop:
            return
        yield start, stop.end()
        index = stop.end()


def _keep_latex(text: str, strings: list, one_backslash: bool) -> str:
    def escape(match: re.Match) -> str:
        name = match.group(1)
        braced = match.string[match.end() : match.end() + 1] == "{"
        if _never_text(name) or (one_backslash and braced and name in _TEXT_COMMANDS):
            return "\\" + match.group(0)
        return match.group(0)

    pieces, last = [], 0
    for start, end in strings:
        pieces.append(_TRAILING_COMMA.sub("", text[last:start]))
        pieces.append(_ESCAPE.sub(escape, text[start:end]))
        last = end
    pieces.append(_TRAILING_COMMA.sub("", text[last:]))
    return "".join(pieces)


class _Ambiguous(ValueError):
    pass


def _eaten_macro(match: re.Match) -> str | None:
    control, rest = match.groups()
    name = _ESCAPE_LETTER[control] + rest
    return name if name in _MACROS else None


def _restore_inline(match: re.Match) -> str:
    name = _eaten_macro(match)
    if name is None:
        return match.group(0)
    if len(name) == 2:
        raise _Ambiguous(f"{match.group(0)!r} in math could be \\{name}")
    return "\\" + name


def _restore_display(match: re.Match) -> str:
    name = _eaten_macro(match)
    return "\\" + name if name and len(name) > 2 else match.group(0)


def _eats_macro(text: str, at: int) -> bool:
    match = _EATEN.match(text, at)
    return bool(match) and _eaten_macro(match) is not None


def _inline_closer(text: str, tokens: list, index: int, end: int) -> int | None:
    after = text[end : end + 1]
    if not after or after in ")]},.;:!?":
        return None
    if after.isspace() and not _eats_macro(text, end):
        return None
    if index == len(tokens) or tokens[index][0] != "$":
        return None
    _, close_start, close_end = tokens[index]
    before = text[close_start - 1]
    prices = after.isdigit() and text[close_end : close_end + 1].isdigit()
    return None if before.isspace() or before in '([{"' or prices else index


def _math_spans(text: str):
    tokens = [(m.group(1), m.start(1), m.end(1)) for m in _DELIMITER.finditer(text)]
    unclosed, index = set(), 0
    while index < len(tokens):
        kind, start, end = tokens[index]
        index += 1
        if kind == "$":
            closer = _inline_closer(text, tokens, index, end)
        elif kind in _CLOSER and kind not in unclosed:
            closer = next(
                (
                    at
                    for at in range(index, len(tokens))
                    if tokens[at][0] == _CLOSER[kind]
                ),
                None,
            )
            if closer is None:
                unclosed.add(kind)
        else:
            continue
        if closer is not None:
            yield kind, start, tokens[closer][2]
            index = closer + 1


def _restore_math(text: str, repair_display: bool) -> str:
    pieces, last = [], 0
    for kind, start, end in _math_spans(text):
        span = text[start:end]
        if kind in _INLINE:
            span = _EATEN.sub(_restore_inline, span)
        elif repair_display:
            span = _EATEN.sub(_restore_display, span)
        pieces += [text[last:start], span]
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
    if isinstance(value, (list, tuple)):
        return any(_holds_control(item) for item in value)
    return False


class _Corrupt(Exception):
    pass


def _object(pairs: list, restore) -> dict:
    value = dict(pairs)
    if len(value) < len(pairs):
        last = {key: index for index, (key, _item) in enumerate(pairs)}
        dropped = [
            item for index, (key, item) in enumerate(pairs) if last[key] != index
        ]
        if _holds_control(dropped):
            raise _Corrupt
        _map_strings(dropped, restore)
    return value


_INVALID = object()
_REJECTED = object()


def _not_json(constant: str):
    raise ValueError(f"{constant} is not JSON.")


def _decode(text: str):
    strings = list(_json_strings(text))
    one_backslash = any(
        _never_text(escape)
        for start, end in strings
        for escape in _ESCAPE.findall(text, start, end)
    )

    def restore(string: str) -> str:
        return _restore_math(string, repair_display=one_backslash)

    try:
        value = json.loads(
            _keep_latex(text, strings, one_backslash),
            strict=False,
            parse_constant=_not_json,
            object_pairs_hook=lambda pairs: _object(pairs, restore),
        )
        return _REJECTED if _holds_control(value) else _map_strings(value, restore)
    except (_Corrupt, _Ambiguous):
        return _REJECTED
    except (ValueError, RecursionError):
        return _INVALID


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
        yield index, end + 1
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


def _json_candidates(response: str) -> list:
    if not response or not isinstance(response, str):
        return []
    whole = _decoded(response)
    if whole is not _INVALID:
        return [(whole, True)]
    spans = list(_bracketed(response))
    starts = [start for start, _end in spans]

    def inside_a_span(offset: int) -> bool:
        at = bisect.bisect_right(starts, offset) - 1
        return at >= 0 and offset < spans[at][1]

    blocks = [
        body
        for label, body, opened in _fenced_blocks(response)
        if label == "json" and not inside_a_span(opened)
    ]
    candidates = [(_decoded(block), True) for block in blocks]
    candidates += [(_decoded(response[start:end]), False) for start, end in spans]
    return [
        (value, complete) for value, complete in candidates if value is not _INVALID
    ]


def _fragment(candidate: tuple) -> bool:
    value, complete = candidate
    return not complete and not isinstance(value, dict)


def _json_reply(response: str, read):
    errors = []
    for value, _complete in sorted(_json_candidates(response), key=_fragment):
        try:
            return read(value)
        except ValueError as error:
            errors.append(error)
    raise errors[0] if errors else ValueError("The reply holds no JSON.")


def parse_json(response: str):
    try:
        candidates = _json_candidates(response)
    except _Rejected:
        return None
    objects = [value for value, _complete in candidates if isinstance(value, dict)]
    arrays = [
        value for value, complete in candidates if complete and isinstance(value, list)
    ]
    return next(iter(objects + arrays), None)


def _fence(line: str) -> tuple[int, str] | None:
    stripped = line.strip()
    label = stripped.lstrip("`")
    ticks = len(stripped) - len(label)
    label = label.strip()
    if ticks < 3 or "`" in label or any(char.isspace() for char in label):
        return None
    return ticks, label


def _fenced_blocks(text: str) -> list[tuple[str, str, int]]:
    blocks, label, ticks, lines, opened, offset = [], None, 0, [], 0, 0
    for line in text.split("\n"):
        fence = _fence(line)
        if fence and fence[1] and label in (None, "latex"):
            (ticks, label), lines, opened = fence, [], offset
        elif fence and not fence[1] and label is not None and fence[0] >= ticks:
            blocks.append((label, "\n".join(lines).strip(), opened))
            label = None
        elif label is not None:
            lines.append(line)
        offset += len(line) + 1
    return blocks


def _paper(blocks: list[tuple[str, str, int]]) -> str | None:
    return next(
        (body for label, body, _opened in blocks if label == "latex" and body), None
    )


def parse_latex(response: str):
    return _paper(_fenced_blocks(response))


def parse_json_and_latex(response_text: str) -> str | None:
    blocks = _fenced_blocks(response_text)
    latex = _paper(blocks)
    if latex is None:
        return None

    worklog = None
    logs = [body for label, body, _opened in blocks if label == "json"]
    if logs:
        worklog = _decode(logs[0])
        if worklog is _INVALID or worklog is _REJECTED:
            print(" >> Error: Failed to parse JSON worklog from response.")
            worklog = {"error": "Invalid JSON format returned"}

    return json.dumps({"json": worklog, "latex": latex})

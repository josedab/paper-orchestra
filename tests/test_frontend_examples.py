import json
import re
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "frontend" / "examples"


def strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, str):
        yield value


def test_the_cvpr_example_keeps_its_latex():
    example = json.loads((EXAMPLES / "cvpr_example.json").read_text(encoding="utf-8"))
    text = "\n".join(strings(example))

    assert not re.search(r"[\x00-\x09\x0b-\x1f\x7f]", text)
    assert "$_mathcal{" not in text
    assert text.count("$\\mathcal{") == 7
    assert text.count("\\text{") == 2

import base64
import hashlib
import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

GOLDENS = Path(__file__).parent / "goldens"
PROVIDER_ENV = (
    "GEMINI_API_KEY",
    "VERTEX_AI_PROJECT",
    "VERTEX_AI_LOCATION",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "OPENAI_API_KEY",
    "COPILOT_GITHUB_TOKEN",
    "GH_TOKEN",
    "GITHUB_TOKEN",
)
GEMINI_BODY_KEYS = {"contents", "systemInstruction", "tools", "generationConfig"}
# Fixed bytes instead of PIL output, because the goldens hash image bytes and
# Pillow's PNG encoder output changed in Pillow 11.1 (zlib-ng).
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGOUW2DDwMDAxAAGAAvEAP6oeSZeAAAAAElFTkSuQmCC"
)
REPLY_TEXT = (
    "```json\n"
    '{"candidates": [], "top10_plots": [], "top10_diagrams": [], "Overall": 5}\n'
    "```\n"
    "```latex\n"
    "\\documentclass{article}\\begin{document}x\\end{document}\n"
    "```\n"
)
OUTLINE = {
    "intro_related_work_plan": {
        "introduction_strategy": {
            "hook_hypothesis": "Fine-tuning a large model per task is expensive.",
            "problem_gap_hypothesis": "Dense adapters waste most of their parameters.",
            "search_directions": ["parameter-efficient fine-tuning"],
        },
        "related_work_strategy": {
            "subsections": [
                {
                    "subsection_title": "Adapters",
                    "limitation_search_queries": ["adapter parameter redundancy"],
                }
            ]
        },
    },
    "section_plan": [
        {
            "section_title": "Method",
            "subsections": [
                {
                    "subsection_title": "Sparse adapters",
                    "content_bullets": ["Mask most adapter weights."],
                    "citation_hints": ["the paper that introduced LoRA"],
                }
            ],
        }
    ],
}
CITATION_MAP = {
    "Hu2022Lora": {
        "title": "LoRA: Low-Rank Adaptation of Large Language Models",
        "authors": ["Edward Hu", "Yelong Shen"],
        "year": 2022,
        "abstract": "We freeze the pretrained weights and train low-rank updates.",
    }
}
PAPER_FILES = {
    "idea": (
        "idea.md",
        "# Sparse adapters\nTrain a sparse adapter per task and keep the backbone frozen.\n",
    ),
    "experimental_log": (
        "experimental_log.md",
        "| method | accuracy |\n| base | 0.71 |\n| ours | 0.78 |\n",
    ),
    "template": (
        "template.tex",
        "\\documentclass{article}\n\\begin{document}\n\\section{Introduction}\n"
        "\\section{Method}\n\\end{document}\n",
    ),
    "guidelines": (
        "guidelines.md",
        "Eight pages, two columns, anonymous submission.\n",
    ),
    "outline": ("outline.json", json.dumps(OUTLINE)),
    "citation_map": ("citation_map.json", json.dumps(CITATION_MAP)),
    "figures_info": (
        "figures/info.json",
        json.dumps([{"name": "accuracy.png", "caption": "Accuracy per method."}]),
    ),
}


@pytest.fixture
def hermetic(monkeypatch):
    for name in PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)

    def refuse(sock, address):
        raise RuntimeError(f"Hermetic test tried to connect to {address!r}.")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def gemini_wire(hermetic, monkeypatch):
    import httpx2
    from google import genai
    from google.genai import types

    recorder = SimpleNamespace(requests=[], unexpected_keys=set())
    transport = httpx2.MockTransport(lambda request: _gemini_reply(recorder, request))
    make_client = genai.Client

    def client(**kwargs):
        http_client = httpx2.Client(transport=transport)
        return make_client(
            **kwargs, http_options=types.HttpOptions(httpx_client=http_client)
        )

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(genai, "Client", client)
    _patch_if_loaded(monkeypatch, "utils.gemini_utils", _genai_client=None)
    _patch_if_loaded(monkeypatch, "utils.llm._core", _instances={})
    yield recorder
    assert not recorder.unexpected_keys, (
        f"Gemini requests carried top-level keys outside {sorted(GEMINI_BODY_KEYS)}: "
        f"{sorted(recorder.unexpected_keys)}"
    )


@pytest.fixture
def openai_wire(hermetic, monkeypatch):
    import httpx2
    import openai

    recorder = SimpleNamespace(requests=[])
    transport = httpx2.MockTransport(lambda request: _openai_reply(recorder, request))
    make_client = openai.OpenAI

    def client(**kwargs):
        return make_client(**kwargs, http_client=httpx2.Client(transport=transport))

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(openai, "OpenAI", client)
    _patch_if_loaded(
        monkeypatch, "utils.openai_utils", OpenAI=client, _openai_client=None
    )
    _patch_if_loaded(monkeypatch, "utils.llm._core", _instances={})
    return recorder


@pytest.fixture
def golden():
    def check(name, records):
        path = GOLDENS / f"{name}.json"
        if not path.exists():
            recorded = GOLDENS / "_recorded" / f"{name}.json"
            recorded.parent.mkdir(parents=True, exist_ok=True)
            recorded.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
            pytest.fail(f"No golden at {path}. Recorded the requests to {recorded}.")
        assert records == json.loads(path.read_text()), f"Requests differ from {path}."

    return check


@pytest.fixture
def paper(tmp_path):
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "accuracy.png").write_bytes(PNG)
    for name, text in PAPER_FILES.values():
        (tmp_path / name).write_text(text)
    return SimpleNamespace(
        **{field: str(tmp_path / name) for field, (name, _) in PAPER_FILES.items()}
    )


def _patch_if_loaded(monkeypatch, module_name, **attributes):
    module = sys.modules.get(module_name)
    if module is not None:
        for attribute, value in attributes.items():
            monkeypatch.setattr(module, attribute, value, raising=False)


def _gemini_reply(recorder, request):
    import httpx2

    model, _, method = request.url.path.split("/models/", 1)[1].partition(":")
    body = json.loads(request.content)
    recorder.unexpected_keys.update(body.keys() - GEMINI_BODY_KEYS)
    sent = {key: body[key] for key in GEMINI_BODY_KEYS & body.keys()}
    recorder.requests.append({"model": model, "method": method, **_shrink(sent)})
    if "IMAGE" in body.get("generationConfig", {}).get("responseModalities", []):
        image = base64.b64encode(PNG).decode()
        part = {"inlineData": {"mimeType": "image/png", "data": image}}
    else:
        part = {"text": REPLY_TEXT}
    candidate = {"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}
    return httpx2.Response(200, json={"candidates": [candidate]})


def _openai_reply(recorder, request):
    import httpx2

    body = json.loads(request.content)
    recorder.requests.append(_shrink(body))
    message = {"role": "assistant", "content": REPLY_TEXT}
    completion = {
        "id": "chatcmpl-wire",
        "object": "chat.completion",
        "created": 0,
        "model": body["model"],
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    }
    return httpx2.Response(200, json=completion)


def _shrink(value):
    if isinstance(value, list):
        return [_shrink(item) for item in value]
    if not isinstance(value, dict):
        return value
    shrunk = {}
    for key, item in value.items():
        if key in ("text", "content") and isinstance(item, str) and len(item) > 160:
            shrunk[key] = {**_fingerprint(item.encode()), "head": item[:80]}
        elif key == "inlineData":
            data = base64.urlsafe_b64decode(item["data"])
            shrunk[key] = {**item, "data": _fingerprint(data)}
        elif key == "url" and isinstance(item, str) and item.startswith("data:"):
            mime, _, data = item[len("data:") :].partition(";base64,")
            shrunk[key] = {"mime": mime, **_fingerprint(base64.urlsafe_b64decode(data))}
        else:
            shrunk[key] = _shrink(item)
    return shrunk


def _fingerprint(data):
    return {"len": len(data), "sha256": hashlib.sha256(data).hexdigest()}

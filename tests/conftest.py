import base64
import hashlib
import json
import os
import shutil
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
VALID_OUTLINE = {
    "plotting_plan": [],
    "intro_related_work_plan": {
        "introduction_strategy": {
            "hook_hypothesis": "Fine-tuning a large model per task is expensive.",
            "problem_gap_hypothesis": "Dense adapters waste most of their parameters.",
            "search_directions": ["parameter-efficient fine-tuning"],
        },
        "related_work_strategy": {
            "overview": "Compare adapter methods.",
            "subsections": [
                {
                    "subsection_title": "2.1 Adapters",
                    "methodology_cluster": "Adapter tuning",
                    "sota_investigation_mission": "Find recent adapter methods.",
                    "limitation_hypothesis": "Adapters keep redundant weights.",
                    "limitation_search_queries": ["adapter parameter redundancy"],
                    "bridge_to_our_method": "Sparse adapters drop them.",
                }
            ],
        },
    },
    "section_plan": [
        {
            "section_title": "3. Method",
            "subsections": [
                {
                    "subsection_title": "3.1 Sparse adapters",
                    "content_bullets": ["Mask most adapter weights."],
                    "citation_hints": ["the paper that introduced LoRA"],
                }
            ],
        }
    ],
}
PLANNED_FIGURE = {
    "figure_id": "fig_accuracy",
    "title": "Accuracy",
    "plot_type": "plot",
    "data_source": "experimental_log.md",
    "objective": "Show accuracy per method.",
    "aspect_ratio": "16:9",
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


TEX_REQUIRED = "PAPER_ORCHESTRA_REQUIRE_TEX"


def pytest_runtest_setup(item):
    if item.get_closest_marker("tex") is None:
        return
    missing = [tool for tool in ("pdflatex", "bibtex") if shutil.which(tool) is None]
    if not missing:
        return
    reason = f"{' and '.join(missing)} not on PATH"
    if os.environ.get(TEX_REQUIRED):
        pytest.fail(f"{reason}, and {TEX_REQUIRED} forbids skipping", pytrace=False)
    pytest.skip(reason)


def pytest_collection_finish(session):
    if os.environ.get(TEX_REQUIRED) and not any(
        item.get_closest_marker("tex") for item in session.items
    ):
        raise pytest.UsageError(
            f"{TEX_REQUIRED} is set, but no collected test is marked tex"
        )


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

    recorder = SimpleNamespace(
        requests=[], unexpected_keys=set(), reply_text=REPLY_TEXT
    )
    transport = httpx2.MockTransport(lambda request: _gemini_reply(recorder, request))
    make_client = genai.Client

    def client(**kwargs):
        http_client = httpx2.Client(transport=transport)
        return make_client(
            **kwargs, http_options=types.HttpOptions(httpx_client=http_client)
        )

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(genai, "Client", client)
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

    recorder = SimpleNamespace(requests=[], reply_text=REPLY_TEXT)
    transport = httpx2.MockTransport(lambda request: _openai_reply(recorder, request))
    make_client = openai.OpenAI

    def client(**kwargs):
        return make_client(**kwargs, http_client=httpx2.Client(transport=transport))

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(openai, "OpenAI", client)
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
        part = {"text": recorder.reply_text}
    candidate = {"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}
    return httpx2.Response(200, json={"candidates": [candidate]})


def _openai_reply(recorder, request):
    import httpx2

    body = json.loads(request.content)
    recorder.requests.append(_shrink(body))
    message = {"role": "assistant", "content": recorder.reply_text}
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


import json
import re
import subprocess
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from methods import paper_writer
from methods.run_report import StageOutcome


class SimulatedKill(BaseException):
    pass


@pytest.fixture
def fake_agents(monkeypatch):
    agents = SimpleNamespace(
        counts=Counter(),
        raise_on={},
        kill_on={},
        broken_draft_on=None,
        no_toolchain_on=None,
        invalid_outline_on=None,
        invalid_outline=[],
        outline_cutoffs=[],
        plotting_plan=[{"figure_id": "Figure 1", "title": "Accuracy"}],
        SimulatedKill=SimulatedKill,
    )
    lock = threading.Lock()

    def record(name):
        with lock:
            agents.counts[name] += 1
            call_number = agents.counts[name]
        if agents.raise_on.get(name) == call_number:
            raise RuntimeError(f"{name} failed on call {call_number}")
        if agents.kill_on.get(name) == call_number:
            raise SimulatedKill(f"{name} killed on call {call_number}")
        return call_number

    class OutlineAgent:
        def __init__(self, model_name="gemini-3.1-pro-preview", cutoff_date="2024-10"):
            agents.outline_cutoffs.append(cutoff_date)

        def run(
            self,
            idea_file,
            experimental_log_file,
            latex_template_file,
            conference_guidelines_file,
            output_filepath=None,
        ):
            call_number = record("OutlineAgent")
            outline = {
                **VALID_OUTLINE,
                "plotting_plan": [
                    {**PLANNED_FIGURE, **figure} for figure in agents.plotting_plan
                ],
            }
            if call_number == agents.invalid_outline_on:
                outline = agents.invalid_outline
            Path(output_filepath).write_text(json.dumps(outline))
            return outline

    class HybridLiteratureAgent:
        outcome = StageOutcome()

        def __init__(
            self,
            idea_path,
            experimental_log_path,
            latex_template_path,
            conference_guidelines_path,
            output_dir,
            model_name="gemini-3.1-pro-preview",
            max_workers=5,
        ):
            self.output_dir = Path(output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.template = Path(latex_template_path).read_text()

        def run(self, outline_path, cutoff_date=None):
            record("HybridLiteratureAgent")
            outline = json.loads(Path(outline_path).read_text())
            outline["related_work"] = ["fake2024"]
            (self.output_dir / "outline_v1.json").write_text(json.dumps(outline))
            (self.output_dir / "updated_template.tex").write_text(
                self.template + "\\cite{fake2024}\n"
            )
            (self.output_dir / "references.bib").write_text("@article{fake2024}\n")
            (self.output_dir / "citation_map.json").write_text(
                json.dumps({"fake2024": {"title": "A fake paper"}})
            )

    class PlottingAgent:
        outcome = StageOutcome()

        def __init__(
            self,
            model_name="gemini-3.1-pro-preview",
            image_model_name="gemini-3-pro-image-preview",
            max_critic_rounds=3,
        ):
            pass

        def run(self, outline_json_path, raw_materials_dir, output_filepath=None):
            record("PlottingAgent")
            plan = json.loads(Path(outline_json_path).read_text())["plotting_plan"]
            figures_dir = Path(output_filepath).parent / "figures"
            figures_dir.mkdir(parents=True, exist_ok=True)
            results = []
            for figure in plan:
                figure_id = figure["figure_id"].replace(" ", "_").lower()
                (figures_dir / f"{figure_id}.jpg").write_bytes(b"jpg")
                results.append(
                    {
                        "figure_id": figure["figure_id"],
                        "caption": figure["title"],
                        "image_path": f"figures/{figure_id}.jpg",
                    }
                )
            Path(output_filepath).write_text(json.dumps(results))
            return results

    class SectionWritingAgent:
        def __init__(
            self,
            outline_path,
            template_path,
            idea_path,
            experimental_log_path,
            citation_map_path,
            figures_info_path,
            guidelines_path,
            model_name="gemini-3.1-pro-preview",
        ):
            self.template_path = Path(template_path)

        def run(self, output_path):
            call_number = record("SectionWritingAgent")
            draft = self.template_path.read_text() + "Sections.\n"
            if call_number == agents.broken_draft_on:
                draft += "\\undefined\n"
            Path(output_path).write_text(draft)
            return draft

    class ContentRefinementAgent:
        outcome = StageOutcome()

        def __init__(
            self,
            experimental_log_path,
            citation_map_path,
            guidelines_path,
            model_name="gemini-3.1-pro-preview",
            max_reflections=3,
            work_dir="./paper_workspace",
            reviewer_model_name=None,
        ):
            self.work_dir = Path(work_dir)

        def run(self, texfile_path):
            call_number = record("ContentRefinementAgent")
            draft = Path(texfile_path).read_text()
            initial_pdf = self.work_dir / "initial_draft.pdf"
            failure = f" >> Error: Initial PDF '{initial_pdf}' failed to compile. Cannot review."
            if call_number == agents.no_toolchain_on:
                return failure
            if "\\undefined" in draft:
                (self.work_dir / "initial_draft.log").write_text(
                    "! Undefined control sequence.\n"
                    "! Emergency stop.\n"
                    "!  ==> Fatal error occurred, no output PDF file produced!\n"
                )
                return failure
            (self.work_dir / "final_refined_paper.tex").write_text(draft)
            pdf_path = self.work_dir / "final_refined_paper.pdf"
            pdf_path.write_bytes(b"%PDF-1.4")
            return str(pdf_path)

    for fake in (
        OutlineAgent,
        HybridLiteratureAgent,
        PlottingAgent,
        SectionWritingAgent,
        ContentRefinementAgent,
    ):
        monkeypatch.setattr(paper_writer, fake.__name__, fake)
    return agents


@pytest.fixture
def paper_dirs(tmp_path):
    template_dir = tmp_path / "template"
    template_dir.mkdir()
    (template_dir / "template.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\n\\section{Introduction}\n"
        "Introduction here.\n\\end{document}\n"
    )
    (template_dir / "guidelines.md").write_text("Eight pages.\n")
    (template_dir / "references.bib").write_text("@article{template2024}\n")
    (template_dir / "conference.sty").write_text("% style\n")

    run_dir = tmp_path / "run"
    raw_materials = run_dir / "raw_materials"
    (raw_materials / "figures").mkdir(parents=True)
    (raw_materials / "idea_dense.md").write_text("An idea.\n")
    (raw_materials / "experimental_log.md").write_text("Accuracy is 91%.\n")
    (raw_materials / "figures" / "user_plot.png").write_bytes(b"png")
    (raw_materials / "figures" / "info.json").write_text(
        json.dumps([{"name": "user_plot.png", "caption": "A user plot"}])
    )
    return run_dir, template_dir


@pytest.fixture
def fake_s2(hermetic, monkeypatch):
    from utils import scholar_utils

    s2 = SimpleNamespace(replies={}, requests=[], sleeps=[])

    def get(url, headers=None, params=None, timeout=None):
        s2.requests.append(params["query"])
        reply = s2.replies[params["query"]].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def answer(status=200, retry_after=None, data=()):
        return SimpleNamespace(
            status_code=status,
            headers={} if retry_after is None else {"Retry-After": retry_after},
            json=lambda: {"data": list(data)},
        )

    def record(title, date="2021-06-17", abstract="We train low-rank updates."):
        return {
            "title": title,
            "year": int(date[:4]),
            "publicationDate": date,
            "abstract": abstract,
            "authors": [{"name": "Edward Hu"}],
            "venue": "ICLR",
            "citationCount": 10,
        }

    s2.answer = answer
    s2.record = record
    monkeypatch.setattr(scholar_utils.requests, "get", get)
    monkeypatch.setattr(scholar_utils, "_sleep", s2.sleeps.append)
    return s2


@pytest.fixture
def misconfigured_calls():
    from utils import llm

    calls = SimpleNamespace(count=0)
    lock = threading.Lock()
    release = threading.Event()
    timer = threading.Timer(1.0, release.set)

    def call(*args, **kwargs):
        with lock:
            calls.count += 1
            first = calls.count == 1
        if first:
            timer.start()
        else:
            release.wait(timeout=10)
        raise llm.ConfigError("Missing GEMINI_API_KEY.")

    def most_after_cancel(workers):
        # Held calls keep the other workers busy, so only the first worker can start a queued task before the cancel.
        return workers + 1

    calls.call = call
    calls.most_after_cancel = most_after_cancel
    yield calls
    release.set()
    timer.cancel()
    if timer.is_alive():
        timer.join()


@pytest.fixture
def fake_tex(monkeypatch):
    tex = SimpleNamespace(
        commands=[],
        listings=[],
        environments=[],
        pdf_bytes=b"%PDF-1.4\n",
        first_pass_only=False,
        log_lines=[],
        pdflatex_status=0,
        blg_lines=[],
        timeout_on=None,
        missing_program=None,
        fails=lambda name: False,
    )

    def run(command, cwd=None, timeout=None, env=None, **kwargs):
        program, name = command[0], Path(command[-1]).stem
        directory = Path(cwd)
        tex.commands.append((program, name))
        tex.listings.append(sorted(path.name for path in directory.iterdir()))
        tex.environments.append(env)
        if program == tex.missing_program:
            raise FileNotFoundError(2, "No such file or directory", program)
        if program == tex.timeout_on:
            raise subprocess.TimeoutExpired(command, timeout)
        if program == "pdflatex":
            aux = directory / f"{name}.aux"
            first_pass = not aux.exists()
            aux.write_text("\\relax\n")
            if tex.pdf_bytes is not None and (first_pass or not tex.first_pass_only):
                (directory / f"{name}.pdf").write_bytes(tex.pdf_bytes)
            error = ["! Undefined control sequence."] if tex.fails(name) else []
            (directory / f"{name}.log").write_text(
                "".join(f"{line}\n" for line in [*error, *tex.log_lines])
                + f"Output written on {name}.pdf (1 page).\n"
            )
            status = 1 if error else tex.pdflatex_status
            return subprocess.CompletedProcess(command, status, "", "")
        source = (directory / f"{name}.tex").read_text()
        missing = [
            f"{database.strip()}.bib"
            for databases in re.findall(r"\\bibliography\{([^}]*)\}", source)
            for database in databases.split(",")
            if not (directory / f"{database.strip()}.bib").exists()
        ]
        (directory / f"{name}.bbl").write_text(
            "\\begin{thebibliography}{1}\n\\end{thebibliography}\n"
        )
        (directory / f"{name}.blg").write_text(
            "".join(f"I couldn't open database file {bib}\n" for bib in missing)
            + "".join(f"{line}\n" for line in tex.blg_lines)
        )
        return subprocess.CompletedProcess(command, 2 if missing else 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    return tex

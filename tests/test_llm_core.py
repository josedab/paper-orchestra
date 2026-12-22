import json
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel, RootModel

from utils import llm
from utils.llm import _core
from utils.llm._types import ImageRequest, ModelRef, ProviderError, TextRequest

pytestmark = pytest.mark.usefixtures("hermetic")
Capability = llm.Capability
REF = ModelRef("gemini", "m")
LEGACY_PERMANENT_MARKERS = (
    "maximum number of tokens allowed",
    "400 bad request",
    "code: 400",
    "400 invalid_argument",
)
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    monkeypatch.setattr(_core, "_instances", {})
    monkeypatch.setattr(_core, "_warned", set())
    recorded = []
    monkeypatch.setattr(_core, "_sleep", recorded.append)
    return recorded


def fake_provider(monkeypatch, *, name="gemini", ceiling=(), replies=()):
    pending = list(replies)

    class FakeProvider:
        constructed = 0
        requests = []

        def __init__(self):
            type(self).constructed += 1

        def complete(self, model, request):
            self.requests.append((model, request))
            reply = pending.pop(0)
            if isinstance(reply, BaseException):
                raise reply
            return reply

        def generate_image(self, model, request):
            return self.complete(model, request)

    entry = _core.ProviderEntry(frozenset(ceiling), lambda: FakeProvider)
    monkeypatch.setitem(_core.PROVIDERS, name, entry)
    return FakeProvider


@pytest.mark.parametrize(
    "text_request, needs",
    [
        (TextRequest(("x",), system="s"), set()),
        (TextRequest(("x",), temperature=0.0), {Capability.TEMPERATURE}),
        (
            TextRequest(("x", llm.Image(b"i", "image/png"))),
            {Capability.IMAGE_INPUT},
        ),
        (TextRequest((llm.Pdf(b"%PDF"),)), {Capability.PDF_INPUT}),
        (TextRequest(("x",), grounded_search=True), {Capability.GROUNDED_SEARCH}),
        (TextRequest(("x",), response_schema=dict), {Capability.RESPONSE_SCHEMA}),
    ],
)
def test_request_needs_follow_its_fields(text_request, needs):
    assert text_request.needs() == needs


def test_only_temperature_and_pdf_input_are_served_without_support():
    assert _core.SERVED_WITHOUT == {Capability.TEMPERATURE, Capability.PDF_INPUT}
    assert set(_core.HINTS) == set(Capability) - _core.SERVED_WITHOUT


@pytest.mark.parametrize(
    "kwargs, capability",
    [
        (
            {"parts": ["Describe.", llm.Image(b"i", "image/png")]},
            Capability.IMAGE_INPUT,
        ),
        ({"parts": "Search.", "grounded_search": True}, Capability.GROUNDED_SEARCH),
    ],
)
def test_missing_fail_capability_raises_before_the_provider_is_built(
    monkeypatch, kwargs, capability
):
    provider = fake_provider(monkeypatch)
    with pytest.raises(llm.CapabilityError) as excinfo:
        llm.generate("gemini:m", **kwargs)
    assert (excinfo.value.model, excinfo.value.capability) == (REF, capability)
    assert (
        str(excinfo.value)
        == f"gemini:m has no {capability.value}. {_core.HINTS[capability]}"
    )
    assert provider.constructed == 0


def test_generate_image_needs_image_output(monkeypatch):
    provider = fake_provider(monkeypatch, name="openai")
    with pytest.raises(llm.CapabilityError) as excinfo:
        llm.generate_image("openai:gpt-4o", "A cat.")
    assert excinfo.value.capability == Capability.IMAGE_OUTPUT
    assert provider.constructed == 0


def test_missing_temperature_is_dropped_with_one_warning_per_provider(
    monkeypatch, capsys
):
    gemini = fake_provider(monkeypatch, name="gemini", replies=["a", "b"])
    openai = fake_provider(monkeypatch, name="openai", replies=["c"])
    llm.generate("gemini:m", "x", temperature=0.2)
    llm.generate("gemini:m", "x", temperature=0.4)
    llm.generate("openai:m", "x", temperature=0.5)
    assert capsys.readouterr().out.splitlines() == [
        "Warning: gemini models ignore temperature; dropping temperature=0.2.",
        "Warning: openai models ignore temperature; dropping temperature=0.5.",
    ]
    requests = gemini.requests + openai.requests
    assert [request.temperature for _, request in requests] == [None, None, None]


def test_supported_needs_reach_the_provider_unchanged(monkeypatch, capsys):
    provider = fake_provider(
        monkeypatch, ceiling={Capability.TEMPERATURE}, replies=["ok"]
    )
    assert llm.generate("gemini:m", "x", system="s", temperature=0.2) == "ok"
    assert provider.requests == [
        ("m", TextRequest(("x",), system="s", temperature=0.2))
    ]
    assert capsys.readouterr().out == ""


def test_missing_pdf_input_is_left_for_the_provider_to_adapt(monkeypatch):
    provider = fake_provider(monkeypatch, replies=["ok"])
    pdf = llm.Pdf(b"%PDF-1.4")
    llm.generate("gemini:m", [pdf, "Summarize."])
    assert provider.requests == [("m", TextRequest((pdf, "Summarize.")))]


def without_the_openai_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.delitem(sys.modules, "utils.llm._openai", raising=False)


def test_capabilities_are_known_without_the_providers_sdk(monkeypatch):
    without_the_openai_sdk(monkeypatch)
    llm.require("openai:gpt-4o", Capability.IMAGE_INPUT, Capability.PDF_INPUT)
    with pytest.raises(llm.CapabilityError) as caught:
        llm.require("openai:gpt-4o", Capability.IMAGE_OUTPUT)
    assert caught.value.capability is Capability.IMAGE_OUTPUT


def test_a_missing_provider_sdk_is_a_config_error_when_the_provider_is_built(
    monkeypatch, sleeps
):
    without_the_openai_sdk(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(llm.ConfigError, match="openai: models need a package"):
        llm.generate("openai:gpt-4o", "Hi.")
    assert sleeps == []
    assert _core._instances == {}


def test_require_reads_the_registered_ceiling_without_loading_a_provider(
    monkeypatch,
):
    def unloadable():
        raise AssertionError("require must not load a provider")

    entry = _core.ProviderEntry(frozenset({Capability.IMAGE_INPUT}), unloadable)
    monkeypatch.setitem(_core.PROVIDERS, "copilot", entry)
    llm.require(
        "copilot:m",
        Capability.IMAGE_INPUT,
        Capability.TEMPERATURE,
        Capability.PDF_INPUT,
    )
    for capability in (
        Capability.GROUNDED_SEARCH,
        Capability.IMAGE_OUTPUT,
        Capability.RESPONSE_SCHEMA,
    ):
        with pytest.raises(llm.CapabilityError) as excinfo:
            llm.require("copilot:m", capability)
        assert excinfo.value.capability == capability
    assert _core._instances == {}


def test_credentials_error_comes_before_any_attempt_and_is_not_cached(
    monkeypatch, capsys, sleeps
):
    builds = []

    class NeedsKey:
        def __init__(self):
            builds.append(self)
            if len(builds) == 1:
                raise llm.ConfigError("GEMINI_API_KEY must be set.")

        def complete(self, model, request):
            return "ok"

    monkeypatch.setitem(
        _core.PROVIDERS, "gemini", _core.ProviderEntry(frozenset(), lambda: NeedsKey)
    )
    with pytest.raises(llm.ConfigError, match="GEMINI_API_KEY must be set."):
        llm.generate("gemini:m", "x")
    assert capsys.readouterr().out == ""
    assert sleeps == []
    assert _core._instances == {}
    assert llm.generate("gemini:m", "x") == "ok"
    assert _core._instances == {"gemini": builds[1]}


def test_transient_errors_back_off_0_5_10_20_then_fail(monkeypatch, capsys, sleeps):
    errors = [RuntimeError(f"boom {n}") for n in range(1, 6)]
    provider = fake_provider(monkeypatch, replies=errors)
    with pytest.raises(llm.CallFailed) as excinfo:
        llm.generate("gemini:m", "x")
    out = capsys.readouterr().out
    assert out.splitlines()[0] == (
        "Warning: gemini:m call failed on attempt 1 of 5. Error: boom 1"
    )
    assert re.findall(r"Retrying in (\S+) seconds", out) == ["0", "5", "10", "20"]
    assert sleeps == [5, 10, 20]
    assert out.splitlines()[-1] == "Error: All 5 retry attempts failed."
    assert len(provider.requests) == 5
    failure = excinfo.value
    assert (failure.model, failure.attempts, failure.permanent) == (REF, 5, False)
    assert failure.__cause__ is errors[-1]
    assert str(failure) == "gemini:m failed after 5 attempts: boom 5"


@pytest.mark.parametrize("marker", LEGACY_PERMANENT_MARKERS)
def test_permanent_marker_stops_after_one_attempt(monkeypatch, capsys, sleeps, marker):
    error = RuntimeError(f"Upstream said: {marker.upper()}")
    provider = fake_provider(monkeypatch, replies=[error])
    with pytest.raises(llm.CallFailed) as excinfo:
        llm.generate("gemini:m", "x")
    assert (excinfo.value.attempts, excinfo.value.permanent) == (1, True)
    assert excinfo.value.__cause__ is error
    assert str(excinfo.value) == f"gemini:m failed after 1 attempt: {error}"
    assert capsys.readouterr().out.splitlines()[-1] == (
        "Detected a permanent error. Not retrying."
    )
    assert len(provider.requests) == 1
    assert sleeps == []


def test_permanent_provider_error_stops_after_one_attempt(monkeypatch, sleeps):
    error = ProviderError("quota exhausted", permanent=True)
    provider = fake_provider(monkeypatch, replies=[error])
    with pytest.raises(llm.CallFailed) as excinfo:
        llm.generate("gemini:m", "x")
    assert (excinfo.value.attempts, excinfo.value.permanent) == (1, True)
    assert excinfo.value.__cause__ is error
    assert len(provider.requests) == 1
    assert sleeps == []


def test_config_error_from_an_attempt_propagates_unchanged(monkeypatch, capsys, sleeps):
    error = llm.CapabilityError(REF, Capability.IMAGE_INPUT, "No vision.")
    provider = fake_provider(monkeypatch, replies=[error])
    with pytest.raises(llm.CapabilityError) as excinfo:
        llm.generate("gemini:m", "x")
    assert excinfo.value is error
    assert capsys.readouterr().out == ""
    assert len(provider.requests) == 1
    assert sleeps == []


def test_unparseable_reply_is_resent_even_when_it_contains_a_permanent_marker(
    monkeypatch, capsys, sleeps
):
    provider = fake_provider(
        monkeypatch, replies=["400 Bad Request, and no JSON", '{"ok": true}']
    )
    assert llm.generate("gemini:m", "x", parse=llm.parse_json) == {"ok": True}
    assert len(provider.requests) == 2
    assert (
        "Error: Parsed response is None, Here is the raw response:\n"
        "400 Bad Request, and no JSON"
    ) in capsys.readouterr().out
    assert sleeps == []


@pytest.mark.parametrize(
    "reply",
    [
        "I'm sorry, but I can't help with that request.",
        "```latex\n\\section{Intro}\nThe method keeps",
        "```latex\n```",
    ],
    ids=["refusal", "unclosed_fence", "empty_fence"],
)
def test_a_latex_reply_without_a_closed_fence_is_sent_again(monkeypatch, reply):
    provider = fake_provider(
        monkeypatch, replies=[reply, "```latex\n\\section{Intro}\n```"]
    )
    assert (
        llm.generate("gemini:m", "Write the introduction.", parse=llm.parse_latex)
        == "\\section{Intro}"
    )
    assert len(provider.requests) == 2


class Paper(BaseModel):
    title: str
    year: int


def test_a_reply_that_does_not_match_the_model_is_sent_again(monkeypatch):
    provider = fake_provider(
        monkeypatch,
        replies=['{"name": "LoRA"}', '```json\n{"title": "LoRA", "year": "2021"}\n```'],
    )
    assert llm.generate("gemini:m", "Find it.", parse=Paper) == Paper(
        title="LoRA", year=2021
    )
    assert len(provider.requests) == 2


def test_a_typed_parse_skips_a_citation_marker_before_the_object(monkeypatch):
    provider = fake_provider(
        monkeypatch, replies=['See [1].\n{"title": "LoRA", "year": 2021}']
    )
    assert llm.generate("gemini:m", "Find it.", parse=Paper) == Paper(
        title="LoRA", year=2021
    )
    assert len(provider.requests) == 1


def test_a_typed_parse_picks_the_candidate_its_schema_accepts(monkeypatch):
    provider = fake_provider(monkeypatch, replies=['See [1].\n{"title": "LoRA"}'])
    assert llm.generate("gemini:m", "Find it.", parse=RootModel[dict]).root == {
        "title": "LoRA"
    }
    assert len(provider.requests) == 1


def test_a_typed_parse_rejects_a_reply_with_a_corrupt_candidate(monkeypatch):
    fake_provider(monkeypatch, replies=['{} {"s": "\\u0007"}'] * 5)
    with pytest.raises(llm.CallFailed):
        llm.generate("gemini:m", "Find it.", parse=RootModel[dict])


def test_a_typed_parse_tries_objects_before_citation_markers(monkeypatch):
    fake_provider(monkeypatch, replies=['See [1]. {"Overall": 7}'])
    parsed = llm.generate("gemini:m", "Review it.", parse=RootModel[dict | list])
    assert parsed.root == {"Overall": 7}


def test_display_math_from_json_dumps_is_read_on_the_first_send(monkeypatch):
    equation = {"eq": "$$\nu_i = v_i$$"}
    provider = fake_provider(monkeypatch, replies=[json.dumps(equation)])
    assert llm.generate("gemini:m", "Solve it.", parse=llm.parse_json) == equation
    assert len(provider.requests) == 1


def test_a_typed_parse_tells_a_reply_without_json_from_json_null(monkeypatch):
    provider = fake_provider(monkeypatch, replies=["I can't help with that.", "null"])
    assert (
        llm.generate("gemini:m", "Find it.", parse=RootModel[dict | None]).root is None
    )
    assert len(provider.requests) == 2


def test_a_typed_parse_reads_a_bare_json_value(monkeypatch):
    provider = fake_provider(monkeypatch, replies=["42"])
    assert llm.generate("gemini:m", "Count them.", parse=RootModel[int]).root == 42
    assert len(provider.requests) == 1


def test_a_schema_goes_only_to_a_provider_that_can_constrain_the_reply(monkeypatch):
    reply = '{"title": "LoRA", "year": 2021}'
    gemini = fake_provider(
        monkeypatch,
        name="gemini",
        ceiling={Capability.RESPONSE_SCHEMA, Capability.GROUNDED_SEARCH},
        replies=[reply, reply],
    )
    copilot = fake_provider(monkeypatch, name="copilot", replies=[reply])
    llm.generate("gemini:m", "Find it.", parse=Paper)
    llm.generate("gemini:m", "Find it.", grounded_search=True, parse=Paper)
    llm.generate("copilot:m", "Find it.", parse=Paper)
    assert [request.response_schema for _, request in gemini.requests] == [
        Paper,
        None,
    ]
    assert [request.response_schema for _, request in copilot.requests] == [None]


def test_retry_after_raises_the_delay_floor(monkeypatch, sleeps):
    fake_provider(
        monkeypatch,
        replies=[
            ProviderError("rate limited", permanent=False, retry_after=30),
            ProviderError("rate limited", permanent=False, retry_after=1),
            "ok",
        ],
    )
    assert llm.generate("gemini:m", "x") == "ok"
    assert sleeps == [30, 5]


def test_retry_after_beyond_the_cap_stops_instead_of_sleeping(
    monkeypatch, capsys, sleeps
):
    error = ProviderError(
        "rate limited", permanent=False, retry_after=_core.MAX_RETRY_AFTER_S + 1
    )
    provider = fake_provider(monkeypatch, replies=[error])
    with pytest.raises(llm.CallFailed) as excinfo:
        llm.generate("gemini:m", "x")
    assert (excinfo.value.attempts, excinfo.value.permanent) == (1, True)
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"The service asked to wait {_core.MAX_RETRY_AFTER_S + 1} seconds. "
        "Not retrying."
    )
    assert len(provider.requests) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "error",
    [
        llm.CapabilityError(REF, Capability.IMAGE_OUTPUT, "Use a gemini: model."),
        llm.CallFailed(REF, 5, False, RuntimeError("boom")),
    ],
    ids=["capability_error", "call_failed"],
)
def test_public_errors_survive_a_process_boundary(error):
    copy = pickle.loads(pickle.dumps(error))
    assert (type(copy), str(copy), vars(copy)) == (type(error), str(error), vars(error))


def test_generate_image_retries_a_missing_image(monkeypatch, sleeps):
    image = llm.Image(b"png", "image/png")
    provider = fake_provider(
        monkeypatch, ceiling={Capability.IMAGE_OUTPUT}, replies=[None, image]
    )
    result = llm.generate_image("gemini:m", "A cat.", system="s", aspect_ratio="4:3")
    assert result == image
    request = ImageRequest("A cat.", system="s", aspect_ratio="4:3")
    assert provider.requests == [("m", request), ("m", request)]
    assert sleeps == []


def test_generate_image_fails_after_five_missing_images(monkeypatch, sleeps):
    fake_provider(monkeypatch, ceiling={Capability.IMAGE_OUTPUT}, replies=[None] * 5)
    with pytest.raises(llm.CallFailed) as excinfo:
        llm.generate_image("gemini:m", "A cat.")
    assert (excinfo.value.attempts, excinfo.value.permanent) == (5, False)
    assert str(excinfo.value.__cause__) == "The image model returned no image."
    assert sleeps == [5, 10, 20]


def test_utils_llm_imports_where_os_has_no_fork_hooks():
    code = "import os; del os.fork, os.register_at_fork; import utils.llm"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_forked_child_starts_with_no_providers_and_fresh_locks(monkeypatch):
    monkeypatch.setitem(_core._instances, "gemini", object())
    read_fd, write_fd = os.pipe()
    with _core._instances_lock, _core._warned_lock:
        pid = os.fork()
        if pid == 0:
            try:
                os.close(read_fd)
                state = (
                    dict(_core._instances),
                    _core._instances_lock.locked(),
                    _core._warned_lock.locked(),
                )
                os.write(write_fd, repr(state).encode())
            finally:
                os._exit(0)
    os.close(write_fd)
    with os.fdopen(read_fd) as reader:
        child_state = reader.read()
    os.waitpid(pid, 0)
    assert child_state == repr(({}, False, False))
    assert list(_core._instances) == ["gemini"]

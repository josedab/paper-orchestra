import base64
from types import SimpleNamespace

import openai
import pytest

from utils import llm
from utils.llm import _core, _pdf
from utils.llm._openai import OpenAIProvider
from utils.llm._types import ModelRef, ProviderError, TextRequest

pytestmark = pytest.mark.usefixtures("hermetic")
PNG = b"\x89PNG\r\n\x1a\nfake-png"
JPEG = b"\xff\xd8\xff\xe0fake-jpeg"


class FakeOpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = []
        self.content = "reply"
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.content)
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice])


class UnexpectedClient:
    def __init__(self, **kwargs):
        raise AssertionError("no OpenAI client should be built")


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(_core, "_instances", {})
    monkeypatch.setattr(_core, "_warned", set())
    return OpenAIProvider()


def test_client_is_built_from_openai_api_key(provider):
    assert provider._client.kwargs == {"api_key": "test-key"}


def test_missing_key_fails_before_any_attempt(monkeypatch, capsys):
    monkeypatch.setattr(openai, "OpenAI", UnexpectedClient)
    monkeypatch.setattr(_core, "_instances", {})
    with pytest.raises(llm.ConfigError) as excinfo:
        llm.generate("gpt-4o", "hi")
    assert str(excinfo.value) == "OPENAI_API_KEY must be set to use OpenAI models."
    assert capsys.readouterr().out == ""


def test_require_reads_the_ceiling_without_credentials(monkeypatch):
    monkeypatch.setattr(openai, "OpenAI", UnexpectedClient)
    llm.require(
        "gpt-4o",
        llm.Capability.IMAGE_INPUT,
        llm.Capability.TEMPERATURE,
        llm.Capability.PDF_INPUT,
    )
    for capability in (llm.Capability.GROUNDED_SEARCH, llm.Capability.IMAGE_OUTPUT):
        with pytest.raises(llm.CapabilityError) as excinfo:
            llm.require("gpt-4o", capability)
        assert excinfo.value.capability == capability


@pytest.mark.parametrize(
    "model, role",
    [("gpt-4o", "system"), ("o1-mini", "developer"), ("o3", "developer")],
)
def test_system_prompt_role_follows_the_model_family(provider, model, role):
    provider.complete(model, TextRequest(("hi",), system="Be terse."))
    assert provider._client.calls[0]["messages"] == [
        {"role": role, "content": "Be terse."},
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
    ]


@pytest.mark.parametrize("system", [None, ""])
def test_no_system_message_without_a_system_prompt(provider, system):
    provider.complete("gpt-4o", TextRequest(("hi",), system=system))
    assert provider._client.calls[0]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]}
    ]


def test_images_become_base64_data_urls_in_part_order(provider):
    request = TextRequest(
        ("Compare.", llm.Image(PNG, "image/png"), "with", llm.Image(JPEG, "image/jpeg"))
    )
    assert provider.complete("gpt-4o", request) == "reply"
    png_url = "data:image/png;base64," + base64.b64encode(PNG).decode()
    jpeg_url = "data:image/jpeg;base64," + base64.b64encode(JPEG).decode()
    assert provider._client.calls[0]["messages"][0]["content"] == [
        {"type": "text", "text": "Compare."},
        {"type": "image_url", "image_url": {"url": png_url}},
        {"type": "text", "text": "with"},
        {"type": "image_url", "image_url": {"url": jpeg_url}},
    ]


def test_create_gets_only_model_and_messages(provider, monkeypatch, capsys):
    monkeypatch.setitem(_core._instances, "openai", provider)
    assert llm.generate("gpt-4o", "hi", system="s", temperature=0.7) == "reply"
    assert provider._client.calls == [
        {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            ],
        }
    ]
    assert capsys.readouterr().out == (
        "Warning: openai models ignore temperature; dropping temperature=0.7.\n"
    )


def test_empty_content_is_a_retryable_provider_error(provider):
    provider._client.content = None
    with pytest.raises(ProviderError) as excinfo:
        provider.complete("gpt-4o", TextRequest(("hi",)))
    assert str(excinfo.value) == "Empty response from OpenAI."
    assert excinfo.value.permanent is False


@pytest.mark.parametrize("reason", ["length", "content_filter"])
def test_a_reply_openai_stopped_early_is_sent_again(provider, monkeypatch, reason):
    monkeypatch.setitem(_core._instances, "openai", provider)
    replies = iter(
        [("The method trains", reason), ("The method trains adapters.", "stop")]
    )

    def create(**kwargs):
        content, finish_reason = next(replies)
        message = SimpleNamespace(content=content)
        choice = SimpleNamespace(message=message, finish_reason=finish_reason)
        return SimpleNamespace(choices=[choice])

    provider._client.chat.completions.create = create

    assert llm.generate("gpt-4o", "Summarize.") == "The method trains adapters."


def test_pdfs_go_as_their_text_and_page_images(provider, monkeypatch):
    pdf = llm.Pdf(b"%PDF-1.4")
    calls = []

    def fake_adapt(ref, parts, **kwargs):
        calls.append((ref, parts, kwargs))
        return ["Rate it.", "PDF text:\nhello", llm.Image(JPEG, "image/jpeg")]

    monkeypatch.setattr(_pdf, "adapt", fake_adapt)
    provider.complete("gpt-4o", TextRequest(("Rate it.", pdf)))
    assert calls == [
        (ModelRef("openai", "gpt-4o"), ("Rate it.", pdf), {"with_pages": True})
    ]
    jpeg_url = "data:image/jpeg;base64," + base64.b64encode(JPEG).decode()
    assert provider._client.calls[0]["messages"][0]["content"] == [
        {"type": "text", "text": "Rate it."},
        {"type": "text", "text": "PDF text:\nhello"},
        {"type": "image_url", "image_url": {"url": jpeg_url}},
    ]

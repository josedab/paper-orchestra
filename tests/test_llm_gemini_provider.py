from types import SimpleNamespace

import pytest
from pydantic import BaseModel

genai = pytest.importorskip("google.genai")
from google.genai import types

from utils import llm
from utils.llm import _core
from utils.llm._gemini import GeminiProvider, _config, _contents
from utils.llm._types import ImageRequest, ProviderError, TextRequest

pytestmark = pytest.mark.usefixtures("hermetic")
PNG = b"\x89PNG\r\n\x1a\nfake-png"
JPEG = b"\xff\xd8\xff\xe0fake-jpeg"
PDF = b"%PDF-1.4 first paper"
PDF2 = b"%PDF-1.4 second paper"


class FakeClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = []
        self.response = None
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class UnexpectedClient:
    def __init__(self, **kwargs):
        raise AssertionError("no Gemini client should be built")


def candidate(*parts):
    return types.Candidate(content=types.Content(role="model", parts=list(parts)))


def response_with(*candidates):
    return types.GenerateContentResponse(candidates=list(candidates))


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(genai, "Client", FakeClient)
    return GeminiProvider()


@pytest.mark.parametrize(
    "env, client_kwargs, banner",
    [
        (
            {
                "VERTEX_AI_PROJECT": "proj",
                "VERTEX_AI_LOCATION": "us-central1",
                "GEMINI_API_KEY": "key",
            },
            {"vertexai": True, "project": "proj", "location": "us-central1"},
            "Using Vertex AI configuration. Project: proj, Location: us-central1",
        ),
        (
            {"VERTEX_AI_PROJECT": "proj", "GEMINI_API_KEY": "key"},
            {"api_key": "key"},
            "Using Gemini API Key configuration.",
        ),
        (
            {"VERTEX_AI_LOCATION": "us-central1", "GEMINI_API_KEY": "key"},
            {"api_key": "key"},
            "Using Gemini API Key configuration.",
        ),
    ],
)
def test_vertex_wins_over_the_api_key_only_when_fully_configured(
    monkeypatch, capsys, env, client_kwargs, banner
):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(genai, "Client", FakeClient)
    assert GeminiProvider()._client.kwargs == client_kwargs
    assert capsys.readouterr().out == banner + "\n"


def test_missing_credentials_is_a_config_error(monkeypatch):
    monkeypatch.setattr(genai, "Client", UnexpectedClient)
    with pytest.raises(llm.ConfigError) as excinfo:
        GeminiProvider()
    assert str(excinfo.value) == (
        "Either VERTEX_AI_PROJECT/VERTEX_AI_LOCATION or GEMINI_API_KEY"
        " must be set to use Gemini models."
    )


def test_require_reads_the_gemini_ceiling_without_credentials(monkeypatch):
    monkeypatch.setattr(genai, "Client", UnexpectedClient)
    llm.require("gemini-3-pro-image-preview", *_core.PROVIDERS["gemini"].ceiling)
    with pytest.raises(llm.CapabilityError) as excinfo:
        llm.require("gemini-3.1-pro-preview", llm.Capability.RESPONSE_SCHEMA)
    assert excinfo.value.capability == llm.Capability.RESPONSE_SCHEMA


@pytest.mark.parametrize(
    "text_request, legacy_contents, legacy_config",
    [
        pytest.param(
            TextRequest(
                ("Review this paper.",), system="You are a reviewer.", temperature=0.75
            ),
            [types.Part(text="Review this paper.")],
            {"temperature": 0.75, "system_instruction": "You are a reviewer."},
            id="text_prompt_with_system_and_temperature",
        ),
        pytest.param(
            TextRequest(("System.", "'idea.md':\nIdea", "'template.tex':\nTpl")),
            [
                types.Part.from_text(text="System."),
                types.Part.from_text(text="'idea.md':\nIdea"),
                types.Part.from_text(text="'template.tex':\nTpl"),
            ],
            {},
            id="outline_text_parts",
        ),
        pytest.param(
            TextRequest(
                (
                    "Check the layout.",
                    llm.Image(PNG, "image/png"),
                    llm.Image(JPEG, "image/jpeg"),
                )
            ),
            [
                types.Part.from_text(text="Check the layout."),
                types.Part.from_bytes(data=PNG, mime_type="image/png"),
                types.Part.from_bytes(data=JPEG, mime_type="image/jpeg"),
            ],
            {},
            id="images_after_prompt",
        ),
        pytest.param(
            TextRequest(
                (llm.Pdf(PDF), "Rate this paper."),
                system="Rate strictly.",
                temperature=0.0,
            ),
            [
                types.Part.from_bytes(data=PDF, mime_type="application/pdf"),
                types.Part.from_text(text="Rate this paper."),
            ],
            {"temperature": 0.0, "system_instruction": "Rate strictly."},
            id="pdf_then_prompt_at_temperature_zero",
        ),
        pytest.param(
            TextRequest(
                (
                    "Paper 1:",
                    llm.Pdf(PDF),
                    "\n\nPaper 2:",
                    llm.Pdf(PDF2),
                    "\n\nCompare.",
                ),
                system="Judge.",
                temperature=0.0,
            ),
            [
                types.Part.from_text(text="Paper 1:"),
                types.Part.from_bytes(data=PDF, mime_type="application/pdf"),
                types.Part.from_text(text="\n\nPaper 2:"),
                types.Part.from_bytes(data=PDF2, mime_type="application/pdf"),
                types.Part.from_text(text="\n\nCompare."),
            ],
            {"temperature": 0.0, "system_instruction": "Judge."},
            id="two_pdfs_interleaved",
        ),
        pytest.param(
            TextRequest(
                ("Caption this.", llm.Image(JPEG, "image/jpeg")), temperature=0.5
            ),
            [
                types.Part(text="Caption this."),
                types.Part.from_bytes(data=JPEG, mime_type="image/jpeg"),
            ],
            {"temperature": 0.5},
            id="image_at_temperature_half",
        ),
        pytest.param(
            TextRequest(("Find papers.",), temperature=0.1, grounded_search=True),
            [types.Part(text="Find papers.")],
            {
                "tools": [types.Tool(google_search=types.GoogleSearch())],
                "temperature": 0.1,
            },
            id="grounded_search",
        ),
    ],
)
def test_request_maps_to_the_legacy_parts_and_config(
    text_request, legacy_contents, legacy_config
):
    assert _contents(text_request.parts) == legacy_contents
    assert types.GenerateContentConfig(
        **_config(text_request)
    ) == types.GenerateContentConfig(**legacy_config)


def test_config_holds_only_the_fields_the_request_sets():
    assert _config(TextRequest(("x",))) == {}


def test_config_constrains_the_reply_to_the_response_schema():
    class Paper(BaseModel):
        title: str

    assert _config(TextRequest(("x",), response_schema=Paper)) == {
        "response_mime_type": "application/json",
        "response_json_schema": Paper.model_json_schema(),
    }


def test_generate_sends_the_legacy_request_through_the_core(provider, monkeypatch):
    monkeypatch.setattr(_core, "_instances", {"gemini": provider})
    provider._client.response = response_with(
        candidate(types.Part(text='```json\n{"Overall": 5}\n```'))
    )
    assert llm.generate(
        "gemini-3.1-pro-preview",
        [llm.Pdf(PDF), "Rate this paper."],
        system="Rate strictly.",
        temperature=0.0,
        parse=llm.parse_json,
    ) == {"Overall": 5}
    assert provider._client.calls == [
        {
            "model": "gemini-3.1-pro-preview",
            "contents": [
                types.Part.from_bytes(data=PDF, mime_type="application/pdf"),
                types.Part.from_text(text="Rate this paper."),
            ],
            "config": types.GenerateContentConfig(
                temperature=0.0, system_instruction="Rate strictly."
            ),
        }
    ]


@pytest.mark.parametrize(
    "response",
    [types.GenerateContentResponse(), SimpleNamespace(text=None), object()],
    ids=["no_candidates", "text_none", "no_text_attribute"],
)
def test_missing_text_is_a_retryable_provider_error(provider, response):
    provider._client.response = response
    with pytest.raises(ProviderError) as excinfo:
        provider.complete("gemini-3.1-pro-preview", TextRequest(("x",)))
    assert str(excinfo.value) == "Incomplete response from Gemini API or empty text"
    assert excinfo.value.permanent is False


@pytest.mark.parametrize("reason", ["MAX_TOKENS", "SAFETY", "RECITATION", "OTHER"])
def test_a_reply_gemini_stopped_early_is_sent_again(provider, monkeypatch, reason):
    monkeypatch.setattr(_core, "_instances", {"gemini": provider})
    replies = iter(
        [
            response_with(
                types.Candidate(
                    content=types.Content(
                        role="model", parts=[types.Part(text="The method trains")]
                    ),
                    finish_reason=reason,
                )
            ),
            response_with(
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text="The method trains adapters.")],
                    ),
                    finish_reason="STOP",
                )
            ),
        ]
    )
    provider._client.models.generate_content = lambda **kwargs: next(replies)

    assert (
        llm.generate("gemini-3.1-pro-preview", "Summarize.")
        == "The method trains adapters."
    )


@pytest.mark.parametrize(
    "system, legacy_overrides",
    [
        (None, {}),
        ("Draw clean diagrams.", {"system_instruction": "Draw clean diagrams."}),
    ],
)
def test_generate_image_sends_the_legacy_image_config(
    provider, system, legacy_overrides
):
    provider._client.response = response_with(
        candidate(types.Part.from_bytes(data=PNG, mime_type="image/png"))
    )
    image = provider.generate_image(
        "gemini-3-pro-image-preview",
        ImageRequest("A pipeline diagram.", system=system, aspect_ratio="4:3"),
    )
    assert image == llm.Image(PNG, "image/png")
    legacy_config = {
        "temperature": 0.7,
        "candidate_count": 1,
        "response_modalities": ["IMAGE"],
        "image_config": types.ImageConfig(aspect_ratio="4:3", image_size="1k"),
    }
    legacy_config.update(legacy_overrides)
    assert provider._client.calls == [
        {
            "model": "gemini-3-pro-image-preview",
            "contents": [types.Part.from_text(text="A pipeline diagram.")],
            "config": types.GenerateContentConfig(**legacy_config),
        }
    ]


@pytest.mark.parametrize(
    "response, image",
    [
        pytest.param(
            response_with(
                candidate(
                    types.Part(text="Here you go."),
                    types.Part.from_bytes(data=JPEG, mime_type="image/jpeg"),
                    types.Part.from_bytes(data=PNG, mime_type="image/png"),
                )
            ),
            llm.Image(JPEG, "image/jpeg"),
            id="first_inline_part",
        ),
        pytest.param(
            response_with(candidate(types.Part(inline_data=types.Blob(data=PNG)))),
            llm.Image(PNG, "image/png"),
            id="mime_type_defaults_to_png",
        ),
        pytest.param(
            response_with(candidate(types.Part(text="I cannot draw that."))),
            None,
            id="text_only",
        ),
        pytest.param(
            response_with(
                candidate(types.Part(text="no")),
                candidate(types.Part.from_bytes(data=PNG, mime_type="image/png")),
            ),
            None,
            id="image_only_in_second_candidate",
        ),
        pytest.param(
            response_with(types.Candidate(content=types.Content(role="model"))),
            None,
            id="content_without_parts",
        ),
        pytest.param(response_with(types.Candidate()), None, id="no_content"),
        pytest.param(types.GenerateContentResponse(), None, id="no_candidates"),
        pytest.param(object(), None, id="no_candidates_attribute"),
        pytest.param(
            response_with(
                candidate(types.Part(inline_data=types.Blob(mime_type="image/png")))
            ),
            None,
            id="inline_part_without_data",
        ),
        pytest.param(
            response_with(
                candidate(
                    types.Part(inline_data=types.Blob(data=b"", mime_type="image/png"))
                )
            ),
            None,
            id="inline_part_with_empty_data",
        ),
        pytest.param(
            response_with(
                candidate(
                    types.Part(inline_data=types.Blob(mime_type="image/png")),
                    types.Part.from_bytes(data=PNG, mime_type="image/png"),
                )
            ),
            llm.Image(PNG, "image/png"),
            id="skips_an_inline_part_without_data",
        ),
    ],
)
def test_generate_image_returns_the_first_inline_image_of_the_first_candidate(
    provider, response, image
):
    provider._client.response = response
    assert provider.generate_image("m", ImageRequest("x")) == image

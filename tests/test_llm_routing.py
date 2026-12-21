import sys

import pytest

from utils import llm
from utils.llm import _core
from utils.llm._types import ModelRef

pytestmark = pytest.mark.usefixtures("hermetic")


@pytest.mark.parametrize(
    "spec, provider, model",
    [
        ("gemini-3.1-pro-preview", "gemini", "gemini-3.1-pro-preview"),
        ("gemini-3-pro-image-preview", "gemini", "gemini-3-pro-image-preview"),
        ("gemini-3-flash-preview", "gemini", "gemini-3-flash-preview"),
        ("gpt-4o", "openai", "gpt-4o"),
        ("GPT-4o", "openai", "GPT-4o"),
        ("o1-mini", "openai", "o1-mini"),
        ("o3", "openai", "o3"),
        ("  gpt-4o\n", "openai", "gpt-4o"),
        ("copilot:gpt-5", "copilot", "gpt-5"),
        ("Copilot:claude-sonnet-4.5", "copilot", "claude-sonnet-4.5"),
        ("copilot:  gpt-5  ", "copilot", "gpt-5"),
        ("copilot:vendor:model", "copilot", "vendor:model"),
        ("GEMINI:gemini-3-flash-preview", "gemini", "gemini-3-flash-preview"),
        ("gemini:gpt-oss-120b", "gemini", "gpt-oss-120b"),
        ("openai:gemma-3", "openai", "gemma-3"),
        ("ft:gpt-4o-mini:org::abc123", "openai", "ft:gpt-4o-mini:org::abc123"),
        ("FT:gpt-4o-mini:org::abc123", "openai", "FT:gpt-4o-mini:org::abc123"),
    ],
)
def test_parse_model_routes_the_spec(spec, provider, model):
    assert llm.parse_model(spec) == ModelRef(provider, model)


@pytest.mark.parametrize(
    "spec, message",
    [
        ("", "Empty model name."),
        ("  \t", "Empty model name."),
        ("copilot:", "Missing model id in 'copilot:'. Use copilot:<model>."),
        ("Gemini:   ", "Missing model id in 'Gemini:'. Use gemini:<model>."),
        (
            "azure:gpt-4o",
            "Unknown provider 'azure' in 'azure:gpt-4o'."
            " Use one of: copilot:, gemini:, openai:.",
        ),
        (
            ":gpt-4o",
            "Unknown provider '' in ':gpt-4o'. Use one of: copilot:, gemini:, openai:.",
        ),
    ],
)
def test_parse_model_rejects_the_spec(spec, message):
    with pytest.raises(llm.ConfigError) as excinfo:
        llm.parse_model(spec)
    assert str(excinfo.value) == message


def test_unknown_provider_message_lists_the_registered_providers(monkeypatch):
    monkeypatch.setitem(
        _core.PROVIDERS, "anthropic", _core.ProviderEntry(frozenset(), lambda: None)
    )
    with pytest.raises(llm.ConfigError, match="anthropic:, copilot:, gemini:, openai:"):
        llm.parse_model("azure:gpt-4o")


def test_parse_model_imports_no_provider_module(monkeypatch):
    for module in ("utils.llm._gemini", "utils.llm._openai", "utils.llm._copilot"):
        monkeypatch.setitem(sys.modules, module, None)
    assert [
        llm.parse_model(spec).provider
        for spec in ("gemini-3.1-pro-preview", "gpt-4o", "copilot:gpt-5")
    ] == ["gemini", "openai", "copilot"]

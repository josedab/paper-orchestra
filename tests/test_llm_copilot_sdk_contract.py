import dataclasses
import inspect
import typing

import pytest

import llm_fakes
from utils.llm import _copilot
from utils.llm._types import (
    Capability,
    CapabilityError,
    ConfigError,
    Image,
    TextRequest,
)

pytestmark = pytest.mark.usefixtures("hermetic")

copilot = pytest.importorskip("copilot")
sdk_session = pytest.importorskip("copilot.session")
sdk_events = pytest.importorskip("copilot.session_events")


def fields(cls):
    return {field.name for field in dataclasses.fields(cls)}


def keys(typed_dict):
    return typed_dict.__required_keys__ | typed_dict.__optional_keys__


@pytest.mark.parametrize(
    "fake, real",
    [
        (llm_fakes.FakeCopilotClient, copilot.CopilotClient),
        (llm_fakes.FakeSession, copilot.CopilotSession),
    ],
)
def test_every_fake_coroutine_is_an_sdk_coroutine_with_the_same_parameters(fake, real):
    methods = [
        name
        for name, member in vars(fake).items()
        if inspect.iscoroutinefunction(member) and not name.startswith("_")
    ]
    assert methods
    for name in methods:
        real_method = getattr(real, name, None)
        assert inspect.iscoroutinefunction(real_method), f"{real.__name__}.{name}"
        real_parameters = inspect.signature(real_method).parameters
        for parameter in inspect.signature(getattr(fake, name)).parameters.values():
            assert parameter.name in real_parameters, f"{name}({parameter.name})"
            assert real_parameters[parameter.name].kind == parameter.kind, name


def test_sessions_expose_their_id():
    assert copilot.CopilotSession("session-1", client=None).session_id == "session-1"


def test_clients_expose_their_connection_as_the_rpc_property():
    assert isinstance(inspect.getattr_static(copilot.CopilotClient, "rpc"), property)
    assert isinstance(
        inspect.getattr_static(llm_fakes.FakeCopilotClient, "rpc"), property
    )
    unstarted = copilot.CopilotClient(
        mode="empty", runtime=copilot.RuntimeConnection.for_tcp("127.0.0.1", 1)
    )
    with pytest.raises(RuntimeError, match="not connected"):
        unstarted.rpc


@pytest.mark.parametrize("token", [None, "gho_token"], ids=["no-token", "token"])
def test_the_sdk_factory_builds_an_empty_mode_client_on_a_spawned_runtime(
    monkeypatch, tmp_path, token
):
    built = {}
    signature = inspect.signature(copilot.CopilotClient)

    def client(**kwargs):
        signature.bind(**kwargs)
        built.update(kwargs)
        return "client"

    monkeypatch.setattr(copilot, "CopilotClient", client)
    if token:
        monkeypatch.setenv("COPILOT_GITHUB_TOKEN", token)

    assert _copilot.sdk_client_factory(str(tmp_path)) == "client"
    assert built["mode"] == "empty"
    assert "empty" in typing.get_args(copilot.CopilotClientMode)
    assert type(built["runtime"]).__name__ == "SpawnedStdioRuntimeConnection"
    assert built["runtime"].base_directory == str(tmp_path)
    assert built["github"] == ({"token": token} if token else None)
    if token:
        assert "token" in keys(copilot.ClientGitHubOptions)


def test_the_payloads_the_provider_sends_match_the_sdk_shapes():
    _, attachments = _copilot._to_turn(["Look.", Image(b"png-bytes", "image/png")])

    assert set(attachments[0]) == keys(sdk_session.BlobAttachment)
    assert keys(sdk_session.SystemMessageReplaceConfig) == {"mode", "content"}
    assert "available_tools" in keys(copilot.SessionToolOptions)
    assert "infinite_sessions" in keys(copilot.SessionStateOptions)
    assert "enabled" in keys(copilot.InfiniteSessionConfig)


def test_the_generated_types_carry_every_attribute_the_provider_reads():
    assert {"id", "capabilities", "policy"} <= fields(copilot.Model)
    assert "supports" in fields(copilot.ModelCapabilities)
    assert "vision" in fields(copilot.ModelCapabilitiesSupports)
    assert "state" in fields(copilot.ModelPolicy)
    assert copilot.ModelPolicyState.DISABLED.value == "disabled"
    assert {"is_authenticated", "login", "auth_type"} <= fields(
        copilot.GetAuthStatusResponse
    )
    assert "data" in fields(sdk_events.SessionEvent)
    assert "content" in fields(sdk_events.AssistantMessageData)


def catalog_model(model_id, capabilities, policy=None):
    entry = {"id": model_id, "name": model_id, "capabilities": capabilities}
    if policy:
        entry["policy"] = {"state": policy}
    return copilot.Model.from_dict(entry)


def ask_with_images(model_id, models, images):
    fake = llm_fakes.FakeCopilotClient(models)
    provider = _copilot.CopilotProvider(client_factory=fake.factory)
    try:
        return provider.complete(model_id, TextRequest(("Look.", *images)))
    finally:
        provider.close()


def test_catalog_image_count_and_size_limits_do_not_block_images():
    one_small_image = {
        "supports": {"vision": True},
        "limits": {"vision": {"max_prompt_images": 1, "max_prompt_image_size": 8}},
    }
    png = Image(b"png-bytes", "image/png")
    models = [catalog_model("one-image", one_small_image)]
    assert ask_with_images("one-image", models, [png, png]) == "ok"


def test_the_provider_reads_vision_and_policy_from_real_catalog_models():
    vision = {"supports": {"vision": True}}
    models = [
        catalog_model("vision", vision, policy="enabled"),
        catalog_model("text-only", {}),
        catalog_model("disabled", vision, policy="disabled"),
    ]
    png = Image(b"png-bytes", "image/png")

    assert ask_with_images("vision", models, [png]) == "ok"
    with pytest.raises(CapabilityError, match="does not accept images") as caught:
        ask_with_images("text-only", models, [png])
    assert caught.value.capability is Capability.IMAGE_INPUT
    with pytest.raises(ConfigError, match="copilot:disabled is not available"):
        ask_with_images("disabled", models, [])


def test_the_fake_errors_mirror_the_sdk_errors():
    assert str(llm_fakes.JsonRpcError(-32603, "boom", {})) == str(
        copilot.JsonRpcError(-32603, "boom", {})
    )
    assert list(inspect.signature(llm_fakes.JsonRpcError).parameters) == list(
        inspect.signature(copilot.JsonRpcError).parameters
    )


def test_real_sdk_errors_classify_for_the_retry_loop():
    rate_limited = _copilot._classify(
        copilot.JsonRpcError(
            -32603, "Too many requests", {"statusCode": 429, "retryAfterSeconds": 7}
        )
    )
    unauthorized = _copilot._classify(
        copilot.JsonRpcError(-32603, "Unauthorized", {"statusCode": 401})
    )

    assert (rate_limited.permanent, rate_limited.retry_after) == (False, 7)
    assert unauthorized.permanent is True

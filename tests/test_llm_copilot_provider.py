import asyncio
import base64
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import PIL.Image
import pytest

from llm_fakes import (
    FakeCopilot,
    FakeCopilotClient,
    JsonRpcError,
    RuntimeCrash,
    copilot_model,
)
from utils import llm
from utils.llm import _copilot, _core
from utils.llm._copilot import (
    NEUTRAL_SYSTEM_MESSAGE,
    CopilotProvider,
    sdk_client_factory,
)
from utils.llm._types import (
    Capability,
    CapabilityError,
    ConfigError,
    Image,
    ModelRef,
    Pdf,
    ProviderError,
    TextRequest,
)

pytestmark = pytest.mark.usefixtures("hermetic")

ROOT = Path(__file__).resolve().parents[1]
PNG = Image(b"\x89PNG\r\n\x1a\nfixture", "image/png")
JPEG = Image(b"\xff\xd8\xff\xe0fixture", "image/jpeg")
WEBP = Image(b"RIFF\x0f\x00\x00\x00WEBPVP8 fixture", "image/webp")
GIF = Image(b"GIF89afixture", "image/gif")
PDF = Pdf(b"%PDF-1.4 fixture")


@pytest.fixture
def make_provider():
    providers = []

    def make(fake):
        providers.append(CopilotProvider(client_factory=fake.factory))
        return providers[-1]

    yield make
    for provider in providers:
        provider.close()


def ask(*parts, system=None, temperature=None):
    return TextRequest(parts, system=system, temperature=temperature)


def blob(image, n, ext):
    return {
        "type": "blob",
        "data": base64.b64encode(image.data).decode(),
        "mimeType": image.mime_type,
        "displayName": f"image-{n}.{ext}",
    }


def eventually(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


def in_background(call, *args):
    result = []

    def run():
        try:
            result.append(call(*args))
        except Exception as error:
            result.append(error)

    threading.Thread(target=run, daemon=True).start()
    return result


def test_each_turn_gets_a_fresh_session_with_only_the_callers_instructions(
    make_provider,
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    terse = ask("Hi.", system="Be terse.", temperature=0.3)

    assert provider.complete("gpt-5", terse) == "ok"
    assert provider.complete("gpt-5", ask("Hi.")) == "ok"

    runtime_directory = Path(fake.base_directories[0])
    assert runtime_directory.name.startswith("runtime-")
    assert runtime_directory.parent.name.startswith("paper-orchestra-copilot-")
    assert runtime_directory.parent.parent == Path(tempfile.gettempdir())
    isolated = {
        "model": "gpt-5",
        "tools": {"available_tools": []},
        "state": {"infinite_sessions": {"enabled": False}},
        "working_directory": str(runtime_directory),
    }
    assert fake.created == [
        {**isolated, "system_message": {"mode": "replace", "content": "Be terse."}},
        {
            **isolated,
            "system_message": {"mode": "replace", "content": NEUTRAL_SYSTEM_MESSAGE},
        },
    ]
    assert fake.sends == [{"prompt": "Hi.", "attachments": None}] * 2
    assert fake.deleted == ["session-1", "session-2"]
    assert {thread.name for _, thread in fake.calls} == {"copilot-loop"}


def test_images_become_ordered_markers_with_blob_attachments(make_provider):
    fake = FakeCopilot([copilot_model("gpt-5", vision=True)])
    provider = make_provider(fake)

    provider.complete("gpt-5", ask("Compare", PNG, "with", JPEG))

    assert fake.sends == [
        {
            "prompt": "Compare\n\n[image 1]\n\nwith\n\n[image 2]",
            "attachments": [blob(PNG, 1, "png"), blob(JPEG, 2, "jpg")],
        }
    ]


def test_pdfs_come_with_page_images_only_for_vision_models(monkeypatch, make_provider):
    calls = []

    def adapt(ref, parts, *, with_pages):
        calls.append((str(ref), with_pages))
        pages = [JPEG] if with_pages else []
        return [
            item
            for part in parts
            for item in (
                ["PDF text:\nBody.", *pages] if isinstance(part, Pdf) else [part]
            )
        ]

    monkeypatch.setattr(_copilot._pdf, "adapt", adapt)
    fake = FakeCopilot(
        [copilot_model("vision", vision=True), copilot_model("text-only")]
    )
    provider = make_provider(fake)

    provider.complete("vision", ask("Review", PDF, PNG))
    provider.complete("text-only", ask("Review", PDF))

    assert calls == [("copilot:vision", True), ("copilot:text-only", False)]
    assert fake.sends == [
        {
            "prompt": "Review\n\nPDF text:\nBody.\n\n[image 1]\n\n[image 2]",
            "attachments": [blob(JPEG, 1, "jpg"), blob(PNG, 2, "png")],
        },
        {"prompt": "Review\n\nPDF text:\nBody.", "attachments": None},
    ]


def test_a_pdf_the_model_cannot_take_fails_before_any_session(
    monkeypatch, make_provider
):
    error = CapabilityError(
        ModelRef("copilot", "text-only"), Capability.PDF_INPUT, "No text."
    )

    def adapt(ref, parts, *, with_pages):
        raise error

    monkeypatch.setattr(_copilot._pdf, "adapt", adapt)
    fake = FakeCopilot([copilot_model("text-only")])
    provider = make_provider(fake)

    with pytest.raises(CapabilityError) as caught:
        provider.complete("text-only", ask("Review", PDF))

    assert caught.value is error
    assert fake.created == []


@pytest.mark.parametrize("vision", [False, None])
def test_a_model_without_vision_rejects_images_before_any_session(
    make_provider, vision
):
    fake = FakeCopilot([copilot_model("text-only", vision=vision)])
    provider = make_provider(fake)

    with pytest.raises(CapabilityError, match="does not accept images") as caught:
        provider.complete("text-only", ask("Describe", PNG))

    assert caught.value.capability is Capability.IMAGE_INPUT
    assert fake.created == []


@pytest.mark.parametrize(
    "name, file_format, kind",
    [("figure.bmp", "BMP", "image/bmp"), ("figure.tiff", "TIFF", "image/tiff")],
)
def test_image_files_the_runtime_would_drop_fail_before_any_session(
    tmp_path, make_provider, name, file_format, kind
):
    path = tmp_path / name
    PIL.Image.new("RGB", (4, 4), "red").save(path, format=file_format)
    image = Image.from_path(str(path))
    fake = FakeCopilot([copilot_model("vision", vision=True)])
    provider = make_provider(fake)

    expected = f"Copilot takes PNG, JPEG, WebP and GIF images, not {kind}."
    with pytest.raises(CapabilityError, match=re.escape(expected)) as caught:
        provider.complete("vision", ask("Look.", PNG, image))

    assert image.mime_type == "image/png", "Gemini keeps the extension fallback"
    assert caught.value.capability is Capability.IMAGE_INPUT
    assert fake.created == []


@pytest.mark.parametrize(
    "data",
    [b'<svg xmlns="http://www.w3.org/2000/svg"/>', b"", b"not an image"],
    ids=["svg", "empty", "text"],
)
def test_images_in_an_unrecognized_format_fail_before_any_session(
    make_provider, data
):
    fake = FakeCopilot([copilot_model("vision", vision=True)])
    provider = make_provider(fake)

    expected = (
        "Copilot takes PNG, JPEG, WebP and GIF images, "
        "not images in an unrecognized format."
    )
    with pytest.raises(CapabilityError, match=re.escape(expected)):
        provider.complete("vision", ask("Look.", Image(data, "image/png")))

    assert fake.created == []


def test_png_jpeg_webp_and_gif_images_reach_the_session(make_provider):
    fake = FakeCopilot([copilot_model("vision", vision=True)])
    provider = make_provider(fake)

    provider.complete("vision", ask("Look.", PNG, JPEG, WEBP, GIF))

    assert [blob["mimeType"] for blob in fake.sends[0]["attachments"]] == [
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
    ]


def test_images_go_out_with_the_type_their_bytes_show(tmp_path, make_provider):
    path = tmp_path / "photo.dat"
    PIL.Image.new("RGB", (4, 4), "red").save(path, format="JPEG")
    image = Image.from_path(str(path))
    fake = FakeCopilot([copilot_model("vision", vision=True)])
    provider = make_provider(fake)

    provider.complete("vision", ask("Look.", image))

    assert fake.sends[0]["attachments"] == [
        blob(Image(image.data, "image/jpeg"), 1, "jpg")
    ]


def test_an_unknown_model_lists_the_models_the_account_can_use(make_provider):
    fake = FakeCopilot(
        [copilot_model("gpt-5"), copilot_model("claude-sonnet-4.5")]
    )
    provider = make_provider(fake)

    with pytest.raises(
        ConfigError,
        match=re.escape(
            "copilot:gemini-3-pro is not available to this Copilot account. "
            "Available: claude-sonnet-4.5, gpt-5."
        ),
    ):
        provider.complete("gemini-3-pro", ask("Hi."))


def test_models_disabled_by_policy_are_not_available(make_provider):
    fake = FakeCopilot(
        [
            copilot_model("gpt-5", policy="enabled"),
            copilot_model("claude-opus-5.5", policy="disabled"),
            copilot_model("grok-4.7"),
        ]
    )
    provider = make_provider(fake)

    with pytest.raises(
        ConfigError,
        match=re.escape(
            "copilot:claude-opus-5.5 is not available to this Copilot account. "
            "Available: gpt-5, grok-4.7."
        ),
    ):
        provider.complete("claude-opus-5.5", ask("Hi."))


def test_an_unauthenticated_runtime_is_stopped_and_the_error_names_the_token(
    make_provider, capsys
):
    fake = FakeCopilot([copilot_model("gpt-5")], authenticated=False)
    provider = make_provider(fake)

    with pytest.raises(ConfigError) as caught:
        provider.complete("gpt-5", ask("Hi."))

    assert "Set COPILOT_GITHUB_TOKEN" in str(caught.value)
    assert '"$(env -u GH_TOKEN -u GITHUB_TOKEN gh auth token)"' in str(caught.value)
    assert fake.count("stop") == 1
    assert fake.created == []
    assert capsys.readouterr().out == ""


def test_documented_gh_auth_token_commands_ignore_both_token_variables():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    commands = re.findall(r"\$\(([^)]*gh auth token)\)", readme)
    commands += re.findall(r"\$\(([^)]*gh auth token)\)", _copilot.NOT_AUTHENTICATED)
    assert len(commands) >= 2
    assert set(commands) == {"env -u GH_TOKEN -u GITHUB_TOKEN gh auth token"}


def test_the_login_line_prints_once(make_provider, capsys):
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)

    provider.complete("gpt-5", ask("One."))
    provider.complete("gpt-5", ask("Two."))

    assert capsys.readouterr().out == "Using GitHub Copilot as octocat (token).\n"


def test_a_failed_start_leaves_no_client_and_the_next_call_starts_again(
    make_provider,
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    fake.start_errors = [RuntimeError("runtime failed to spawn")]
    provider = make_provider(fake)

    with pytest.raises(ProviderError, match="runtime failed to spawn") as caught:
        provider.complete("gpt-5", ask("Hi."))

    assert caught.value.permanent is None
    assert fake.count("stop") == 1
    assert provider.complete("gpt-5", ask("Again.")) == "ok"
    assert len(fake.base_directories) == 2


def test_a_status_code_from_the_start_decides_whether_a_retry_can_help(
    make_provider,
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    fake.start_errors = [JsonRpcError(-32603, "Unauthorized", {"statusCode": 401})]
    provider = make_provider(fake)

    with pytest.raises(ProviderError, match="Unauthorized") as caught:
        provider.complete("gpt-5", ask("Hi."))

    assert caught.value.permanent is True


@pytest.mark.parametrize("phase", ["start", "get_auth_status", "list_models"])
def test_a_startup_error_without_a_status_stops_on_a_permanent_text(
    monkeypatch, make_provider, phase
):
    async def reject(self):
        raise JsonRpcError(-32603, "400 BAD REQUEST", {})

    monkeypatch.setattr(FakeCopilotClient, phase, reject)
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    sleeps = []
    monkeypatch.setitem(_core._instances, "copilot", provider)
    monkeypatch.setattr(_core, "_sleep", sleeps.append)

    with pytest.raises(llm.CallFailed) as caught:
        llm.generate("copilot:gpt-5", "Hi.")

    assert (caught.value.attempts, caught.value.permanent) == (1, True)
    assert sleeps == []


def test_a_runtime_that_cannot_be_set_up_is_a_config_error():
    def factory(base_directory):
        raise RuntimeError("No runtime version is pinned.")

    provider = CopilotProvider(client_factory=factory)
    try:
        with pytest.raises(
            ConfigError,
            match="Could not set up the Copilot runtime: No runtime version is pinned.",
        ):
            provider.complete("gpt-5", ask("Hi."))
    finally:
        provider.close()


def test_a_hung_turn_is_aborted_and_deleted_and_frees_its_slot(
    monkeypatch, make_provider
):
    monkeypatch.setattr(_copilot, "TURN_TIMEOUT_S", 0.05)
    monkeypatch.setattr(_copilot, "MAX_CONCURRENT_TURNS", 1)
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    fake.gate.clear()

    with pytest.raises(ProviderError, match="Timeout after 0.05s") as caught:
        provider.complete("gpt-5", ask("Hi."))

    assert caught.value.permanent is False
    cleanup = [name for name, _ in fake.calls if name in ("abort", "delete_session")]
    assert cleanup == ["abort", "delete_session"]
    assert fake.aborted == fake.deleted == ["session-1"]
    fake.gate.set()
    again = in_background(provider.complete, "gpt-5", ask("Again."))
    assert eventually(lambda: again), "the timed-out turn kept its slot"
    assert again == ["ok"]
    assert fake.spawns == 1, "a slow turn must not restart the runtime"
    assert fake.count("force_stop") == 0


def test_a_hung_turn_that_cannot_be_aborted_restarts_the_runtime(
    monkeypatch, make_provider
):
    monkeypatch.setattr(_copilot, "TURN_TIMEOUT_S", 0.05)
    fake = FakeCopilot([copilot_model("gpt-5")])
    fake.abort_error = RuntimeError("the runtime is not answering")
    provider = make_provider(fake)
    fake.gate.clear()

    with pytest.raises(ProviderError, match="Timeout after 0.05s"):
        provider.complete("gpt-5", ask("Hi."))

    assert eventually(lambda: fake.count("force_stop") == 1)
    assert fake.deleted == []
    fake.gate.set()
    assert provider.complete("gpt-5", ask("Again.")) == "ok"
    assert fake.spawns == 2


def test_a_runtime_that_cannot_open_a_session_is_restarted(
    monkeypatch, make_provider
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    assert provider.complete("gpt-5", ask("Warm up.")) == "ok"

    fake.session_gate.clear()
    with monkeypatch.context() as short:
        short.setattr(_copilot, "START_TIMEOUT_S", 0.05)
        with pytest.raises(ProviderError, match="did not open a session") as caught:
            provider.complete("gpt-5", ask("Hi."))

    assert caught.value.permanent is False
    assert eventually(lambda: fake.count("force_stop") == 1)
    fake.session_gate.set()
    assert provider.complete("gpt-5", ask("Again.")) == "ok"
    assert fake.spawns == 2


def test_a_turn_that_fails_after_its_runtime_was_retired_leaves_it_stopped(
    monkeypatch, make_provider
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    fake.replies = [RuntimeError("the connection dropped")]
    provider = make_provider(fake)
    fake.gate.clear()
    held = in_background(provider.complete, "gpt-5", ask("Held."))
    assert eventually(lambda: fake.in_flight == 1)

    fake.session_gate.clear()
    with monkeypatch.context() as short:
        short.setattr(_copilot, "START_TIMEOUT_S", 0.05)
        with pytest.raises(ProviderError, match="did not open a session"):
            provider.complete("gpt-5", ask("Retires the runtime."))
    assert eventually(lambda: fake.finished == ["force_stop"])
    fake.session_gate.set()
    fake.gate.set()

    assert eventually(lambda: held), "the held call never returned"
    assert str(held[0]) == "the connection dropped"
    assert fake.spawns == 1
    assert not fake.clients[0].connected


def test_concurrent_callers_share_one_start_and_cap_turns_in_flight(make_provider):
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    fake.gate.clear()

    try:
        calls = [
            in_background(provider.complete, "gpt-5", ask(f"Call {n}."))
            for n in range(20)
        ]
        assert eventually(lambda: fake.in_flight == _copilot.MAX_CONCURRENT_TURNS)
        time.sleep(0.05)
    finally:
        fake.gate.set()

    assert eventually(lambda: all(calls))
    assert [reply for call in calls for reply in call] == ["ok"] * 20
    assert fake.max_in_flight == _copilot.MAX_CONCURRENT_TURNS
    assert fake.spawns == 1
    assert len(fake.base_directories) == 1


@pytest.mark.parametrize(
    "data, permanent, retry_after",
    [
        ({"statusCode": 429, "retryAfterSeconds": 7}, False, 7),
        ({"statusCode": 503}, False, None),
        ({"statusCode": 401}, True, None),
        ({"retryAfterSeconds": 12}, None, 12),
    ],
    ids=["429", "503", "401", "retry-after-without-status"],
)
def test_sdk_status_codes_decide_whether_a_retry_can_help(
    make_provider, data, permanent, retry_after
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    error = JsonRpcError(-32603, "Request failed", data)
    fake.replies = [error]
    provider = make_provider(fake)

    with pytest.raises(ProviderError, match="JSON-RPC Error -32603") as caught:
        provider.complete("gpt-5", ask("Hi."))

    assert caught.value.permanent is permanent
    assert caught.value.retry_after == retry_after
    assert caught.value.__cause__ is error


def test_unrecognized_errors_reach_the_retry_loop_unchanged(make_provider):
    fake = FakeCopilot([copilot_model("gpt-5")])
    error = ValueError("400 Bad Request: prompt is too long")
    fake.replies = [error]
    provider = make_provider(fake)

    with pytest.raises(ValueError) as caught:
        provider.complete("gpt-5", ask("Hi."))

    assert caught.value is error


@pytest.mark.parametrize("reply", [None, ""], ids=["no-event", "empty-content"])
def test_a_turn_without_an_assistant_message_is_retryable(make_provider, reply):
    fake = FakeCopilot([copilot_model("gpt-5")], reply=reply)
    provider = make_provider(fake)

    with pytest.raises(ProviderError, match="no assistant message") as caught:
        provider.complete("gpt-5", ask("Hi."))

    assert caught.value.permanent is False
    assert fake.deleted == ["session-1"]


def test_a_runtime_that_crashed_mid_turn_is_restarted_by_the_next_turn(
    make_provider,
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    crash = RuntimeCrash()
    fake.replies = [crash]
    provider = make_provider(fake)

    with pytest.raises(RuntimeCrash) as caught:
        provider.complete("gpt-5", ask("Hi."))

    assert caught.value is crash
    assert provider.complete("gpt-5", ask("Again.")) == "ok"
    assert fake.spawns == 2
    assert len(fake.base_directories) == 2


def test_a_runtime_that_exited_while_idle_costs_one_immediate_retry(
    monkeypatch, make_provider
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    sleeps = []
    monkeypatch.setitem(_core._instances, "copilot", provider)
    monkeypatch.setattr(_core, "_sleep", sleeps.append)
    assert llm.generate("copilot:gpt-5", "Hi.") == "ok"

    fake.crash()

    assert llm.generate("copilot:gpt-5", "Again.") == "ok"
    assert sleeps == []
    assert fake.spawns == fake.count("get_auth_status") == 2


def test_a_replacement_runtime_refreshes_the_login_check_and_the_model_list(
    make_provider,
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    assert provider.complete("gpt-5", ask("Hi.")) == "ok"
    assert provider.complete("gpt-5", ask("Again.")) == "ok"

    fake.models = [copilot_model("claude-sonnet-5.5")]
    fake.crash()

    assert provider.complete("claude-sonnet-5.5", ask("New model.")) == "ok"
    with pytest.raises(ConfigError, match="copilot:gpt-5 is not available"):
        provider.complete("gpt-5", ask("Old model."))
    assert fake.spawns == 2
    assert fake.count("get_auth_status") == 2
    assert fake.count("list_models") == 2


def test_a_start_that_times_out_finishes_its_cleanup_before_the_error_returns(
    monkeypatch, make_provider
):
    monkeypatch.setattr(_copilot, "START_TIMEOUT_S", 0.05)
    fake = FakeCopilot([copilot_model("gpt-5")])
    fake.hanging.add("start")
    fake.stop_delay = 0.2
    provider = make_provider(fake)

    with pytest.raises(ProviderError, match="did not start in time"):
        provider.complete("gpt-5", ask("Hi."))

    assert fake.finished == ["stop"]
    fake.hanging.clear()
    assert provider.complete("gpt-5", ask("Again.")) == "ok"


def test_a_session_that_cannot_be_deleted_retires_the_runtime(make_provider):
    fake = FakeCopilot([copilot_model("gpt-5")])
    fake.delete_error = RuntimeError("the runtime did not delete the session")
    provider = make_provider(fake)

    for n in range(6):
        assert provider.complete("gpt-5", ask(f"Call {n}.")) == "ok"

    assert eventually(lambda: fake.finished.count("force_stop") == 6)
    assert fake.sessions == {}


def test_close_lets_a_turn_in_flight_delete_its_session_before_stopping(
    make_provider,
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    fake.gate.clear()
    call = in_background(provider.complete, "gpt-5", ask("Hi."))
    assert eventually(lambda: fake.in_flight == 1)

    provider.close()

    cleanup = [name for name, _ in fake.calls if name in ("delete_session", "stop")]
    assert cleanup == ["delete_session", "stop"]
    assert eventually(lambda: call), "the call in flight never returned"
    assert isinstance(call[0], ProviderError) and call[0].permanent is True


@pytest.mark.parametrize(
    "hanging, stops",
    [
        ({"stop"}, ["stop", "force_stop"]),
        (
            {"stop", "force_stop"},
            ["stop"] + ["force_stop"] * (1 + _copilot.FORCE_STOP_ATTEMPTS),
        ),
    ],
    ids=["stop-hangs", "both-hang"],
)
def test_close_gives_stop_and_force_stop_their_own_deadlines(
    monkeypatch, make_provider, hanging, stops
):
    monkeypatch.setattr(_copilot, "STOP_TIMEOUT_S", 0.05)
    monkeypatch.setattr(_copilot, "FORCE_STOP_TIMEOUT_S", 0.05, raising=False)
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    provider.complete("gpt-5", ask("Hi."))
    loop_thread = fake.calls[0][1]
    fake.hanging |= hanging

    provider.close()

    assert [name for name, _ in fake.calls if name in ("stop", "force_stop")] == stops
    assert not loop_thread.is_alive()


def test_close_during_a_failed_start_still_stops_that_runtime(make_provider):
    fake = FakeCopilot([copilot_model("gpt-5")], authenticated=False)
    fake.stop_delay = 0.2
    provider = make_provider(fake)
    call = in_background(provider.complete, "gpt-5", ask("Hi."))
    assert eventually(lambda: fake.count("stop") == 1)

    provider.close()

    assert fake.finished == ["stop"]
    assert not fake.clients[0].connected
    assert eventually(lambda: call), "the call never returned"


def test_close_during_a_slow_delete_lets_the_delete_finish(make_provider):
    fake = FakeCopilot([copilot_model("gpt-5")])
    fake.delete_delay = 0.2
    provider = make_provider(fake)
    call = in_background(provider.complete, "gpt-5", ask("Hi."))
    assert eventually(lambda: fake.count("delete_session") == 1)

    provider.close()

    assert fake.deleted == ["session-1"]
    cleanup = [name for name, _ in fake.calls if name in ("delete_session", "stop")]
    assert cleanup == ["delete_session", "stop"]
    assert eventually(lambda: call), "the call never returned"


def test_a_call_submitted_while_close_runs_cannot_start_a_runtime(
    monkeypatch, make_provider
):
    monkeypatch.setattr(_copilot, "STUCK_LOOP_TIMEOUT_S", 5.0)
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    assert provider.complete("gpt-5", ask("Warm up.")) == "ok"
    fake.stop_delay = 0.5
    submit = asyncio.run_coroutine_threadsafe
    submitting, release = threading.Event(), threading.Event()

    def submit_late(coroutine, loop):
        if threading.current_thread().name == "late-caller":
            submitting.set()
            release.wait(5)
        return submit(coroutine, loop)

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", submit_late)
    late = []

    def call():
        try:
            late.append(provider.complete("gpt-5", ask("Late.")))
        except Exception as error:
            late.append(error)

    caller = threading.Thread(target=call, name="late-caller", daemon=True)
    caller.start()
    assert submitting.wait(5)
    closer = threading.Thread(target=provider.close, daemon=True)
    closer.start()
    eventually(lambda: fake.count("stop") == 1, timeout=0.3)
    release.set()
    closer.join(10)
    caller.join(10)

    assert isinstance(late[0], ProviderError) and late[0].permanent is True
    assert len(fake.clients) == 1
    assert not fake.clients[0].connected


@pytest.mark.parametrize("first_stop", ["slow", "finished"])
def test_a_session_opened_as_its_runtime_was_retired_is_not_used(
    monkeypatch, make_provider, first_stop
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    fake.session_gate.clear()
    held = in_background(provider.complete, "gpt-5", ask("Held."))
    assert eventually(lambda: fake.count("create_session") == 1)
    if first_stop == "slow":
        fake.hanging.add("force_stop")
    with monkeypatch.context() as short:
        short.setattr(_copilot, "START_TIMEOUT_S", 0.05)
        with pytest.raises(ProviderError, match="did not open a session"):
            provider.complete("gpt-5", ask("Retires the runtime."))
    if first_stop == "finished":
        assert eventually(lambda: fake.finished == ["force_stop"])
    fake.session_gate.set()

    assert eventually(lambda: held), "the held call never returned"
    assert isinstance(held[0], ProviderError) and held[0].permanent is False
    assert fake.sends == []
    fake.hanging.clear()
    assert eventually(lambda: not any(client.connected for client in fake.clients))


@pytest.mark.parametrize("failure", ["raises", "times out"])
def test_close_stops_a_retired_runtime_whose_force_stop_failed(
    monkeypatch, make_provider, failure
):
    monkeypatch.setattr(_copilot, "FORCE_STOP_TIMEOUT_S", 0.05)
    failed = threading.Event()

    class Client(FakeCopilotClient):
        async def force_stop(self):
            if failed.is_set():
                return await super().force_stop()
            self.service.record("force_stop")
            try:
                if failure == "times out":
                    await asyncio.sleep(5)
                raise OSError("the runtime did not exit")
            finally:
                failed.set()

    fake = FakeCopilot([copilot_model("gpt-5")], client_class=Client)
    fake.delete_error = RuntimeError("the runtime did not delete the session")
    provider = make_provider(fake)
    assert provider.complete("gpt-5", ask("Retires its runtime.")) == "ok"
    assert failed.wait(5)
    fake.delete_error = None
    assert provider.complete("gpt-5", ask("Runs on a new one.")) == "ok"

    provider.close()

    assert [client.connected for client in fake.clients] == [False, False]
    assert fake.sessions == {}


def test_close_names_the_runtimes_it_could_not_stop(make_provider, capsys):
    class Client(FakeCopilotClient):
        async def force_stop(self):
            self.service.record("force_stop")
            raise OSError("the runtime did not exit")

    fake = FakeCopilot([copilot_model("gpt-5")], client_class=Client)
    fake.delete_error = RuntimeError("the runtime did not delete the session")
    provider = make_provider(fake)
    assert provider.complete("gpt-5", ask("Retires its runtime.")) == "ok"
    capsys.readouterr()

    provider.close()

    warning = capsys.readouterr().out
    assert "1 Copilot runtime(s) did not stop" in warning
    assert fake.base_directories[0] in warning


def test_close_during_a_cold_start_keeps_runtime_directories_inside_its_own(
    monkeypatch, tmp_path, make_provider
):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    entered, release = threading.Event(), threading.Event()
    start = CopilotProvider._start

    def start_after_release(self, *args):
        entered.set()
        release.wait(5)
        return start(self, *args)

    monkeypatch.setattr(CopilotProvider, "_start", start_after_release)
    call = in_background(provider.complete, "gpt-5", ask("Hi."))
    assert entered.wait(5)
    closer = threading.Thread(target=provider.close, daemon=True)
    closer.start()
    assert eventually(lambda: provider._closed)
    release.set()
    closer.join(10)

    assert eventually(lambda: call), "the call never returned"
    # A build that was already queued gets a moment to create its directory.
    eventually(lambda: fake.base_directories, timeout=1)
    assert [path.name for path in tmp_path.glob("runtime-*")] == []


def test_a_call_bound_to_a_retired_runtime_is_checked_again_before_any_session(
    monkeypatch, make_provider
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    monkeypatch.setitem(_core._instances, "copilot", provider)
    monkeypatch.setattr(_core, "_sleep", lambda delay: None)
    adapt = _copilot._pdf.adapt

    def retire_the_runtime_and_drop_the_model(ref, parts, *, with_pages):
        monkeypatch.setattr(_copilot._pdf, "adapt", adapt)
        fake.delete_error = RuntimeError("the runtime did not delete the session")
        assert provider.complete("gpt-5", ask("Meanwhile.")) == "ok"
        fake.delete_error = None
        fake.models = [copilot_model("claude-sonnet-5.5")]
        return adapt(ref, parts, with_pages=with_pages)

    monkeypatch.setattr(_copilot._pdf, "adapt", retire_the_runtime_and_drop_the_model)

    with pytest.raises(ConfigError, match="copilot:gpt-5 is not available"):
        llm.generate("copilot:gpt-5", "Validated before the runtime was retired.")

    assert [created["model"] for created in fake.created] == ["gpt-5"]
    assert fake.spawns == fake.count("get_auth_status") == 2


def test_building_the_client_counts_against_the_start_deadline_and_runs_off_the_loop(
    monkeypatch, make_provider
):
    monkeypatch.setattr(_copilot, "START_TIMEOUT_S", 0.03)
    fake = FakeCopilot([copilot_model("gpt-5")])
    fake.factory_delay = 0.15
    provider = make_provider(fake)

    with pytest.raises(ProviderError, match="did not start in time"):
        provider.complete("gpt-5", ask("Hi."))

    assert fake.factory_threads
    assert "copilot-loop" not in fake.factory_threads


def test_start_retries_wait_for_the_runtime_build_already_running(
    monkeypatch, make_provider
):
    monkeypatch.setattr(_copilot, "START_TIMEOUT_S", 0.05)
    fake = FakeCopilot([copilot_model("gpt-5")])
    fake.factory_delay = 0.5
    provider = make_provider(fake)
    monkeypatch.setitem(_core._instances, "copilot", provider)
    monkeypatch.setattr(_core, "_sleep", lambda delay: None)

    with pytest.raises(llm.CallFailed, match="did not start in time"):
        llm.generate("copilot:gpt-5", "Hi.")

    assert len(fake.factory_threads) == 1
    assert eventually(lambda: fake.clients)
    assert llm.generate("copilot:gpt-5", "Again.") == "ok"
    assert len(fake.clients) == 1


def test_a_build_thread_that_cannot_start_does_not_block_later_starts(
    monkeypatch, make_provider
):
    monkeypatch.setattr(_copilot, "START_TIMEOUT_S", 1.0)
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    start = threading.Thread.start
    refused = []

    def refuse_the_first_build(thread):
        if thread.name.startswith("copilot-provision") and not refused:
            refused.append(thread.name)
            raise RuntimeError("can't start new thread")
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", refuse_the_first_build)

    with pytest.raises(ProviderError, match="can't start new thread"):
        provider.complete("gpt-5", ask("Hi."))

    assert provider.complete("gpt-5", ask("Again.")) == "ok"


def test_a_runtime_build_still_running_does_not_hold_up_exit():
    script = (
        "from llm_fakes import FakeCopilot, copilot_model\n"
        "from utils.llm import _copilot\n"
        "from utils.llm._types import TextRequest\n"
        "_copilot.START_TIMEOUT_S = 0.2\n"
        "fake = FakeCopilot([copilot_model('gpt-5')])\n"
        "fake.factory_delay = 10\n"
        "provider = _copilot.CopilotProvider(client_factory=fake.factory)\n"
        "try:\n"
        "    provider.complete('gpt-5', TextRequest(('Hi.',)))\n"
        "except Exception as error:\n"
        "    print(error)\n"
    )
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "tests")])},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.stdout.strip() == "Copilot did not start in time."
    assert time.monotonic() - started < 5


def test_waiting_callers_share_one_start_and_its_failure(monkeypatch, make_provider):
    monkeypatch.setattr(_copilot, "START_TIMEOUT_S", 0.25)
    fake = FakeCopilot([copilot_model("gpt-5")])
    fake.hanging.add("start")
    provider = make_provider(fake)

    calls = [
        in_background(provider.complete, "gpt-5", ask(f"Call {n}.")) for n in range(6)
    ]

    assert eventually(lambda: all(calls))
    assert all(isinstance(call[0], ProviderError) for call in calls)
    assert fake.count("start") == 1
    assert len(fake.base_directories) == 1


def test_close_is_idempotent_and_only_the_creating_process_may_close(
    monkeypatch, make_provider
):
    fake = FakeCopilot([copilot_model("gpt-5")])
    provider = make_provider(fake)
    provider.complete("gpt-5", ask("Hi."))
    loop_thread = fake.calls[0][1]
    base_directory = fake.base_directories[0]

    with monkeypatch.context() as forked:
        forked.setattr(_copilot.os, "getpid", lambda: -1)
        provider.close()
    assert loop_thread.is_alive() and os.path.isdir(base_directory)
    assert fake.count("stop") == 0

    provider.close()
    provider.close()

    assert fake.count("stop") == 1
    assert not loop_thread.is_alive()
    assert not os.path.exists(base_directory)


def test_exit_stops_the_runtime_while_the_default_executor_still_runs(tmp_path):
    script = (
        "import asyncio\n"
        "from llm_fakes import FakeCopilot, FakeCopilotClient, copilot_model\n"
        "from utils.llm._copilot import CopilotProvider\n"
        "from utils.llm._types import TextRequest\n"
        "class Client(FakeCopilotClient):\n"
        "    async def stop(self):\n"
        "        await asyncio.to_thread(print, 'runtime stopped')\n"
        "fake = FakeCopilot([copilot_model('gpt-5')], client_class=Client)\n"
        "provider = CopilotProvider(client_factory=fake.factory)\n"
        "provider.complete('gpt-5', TextRequest(('Hi.',)))\n"
        "print(fake.base_directories[0])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "tests")])},
        capture_output=True,
        text=True,
        check=True,
    )

    lines = result.stdout.splitlines()
    assert lines[-1] == "runtime stopped"
    assert not os.path.exists(lines[-2])
    assert "Traceback" not in result.stderr


def test_importing_the_provider_does_not_import_the_sdk():
    spy = (
        "import sys\n"
        "attempts = []\n"
        "class Spy:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.partition('.')[0] == 'copilot':\n"
        "            attempts.append(name)\n"
        "sys.meta_path.insert(0, Spy())\n"
        "import utils.llm._copilot\n"
        "print(attempts)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", spy],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "[]"


def test_a_missing_sdk_raises_the_install_hint(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "copilot", None)
    hint = re.escape("Install it with: pip install microsoft-copilot-sdk==2.0.16")

    with pytest.raises(ConfigError, match=hint):
        sdk_client_factory(str(tmp_path))
    with pytest.raises(ConfigError, match=hint):
        CopilotProvider()


def test_generate_reaches_copilot_through_the_shared_retry_loop(
    monkeypatch, make_provider
):
    fake = FakeCopilot([copilot_model("fake-model")], reply="routed")
    fake.replies = [
        JsonRpcError(
            -32603, "Too many requests", {"statusCode": 429, "retryAfterSeconds": 7}
        )
    ]
    provider = make_provider(fake)
    sleeps = []
    monkeypatch.setitem(_core._instances, "copilot", provider)
    monkeypatch.setattr(_core, "_warned", set())
    monkeypatch.setattr(_core, "_sleep", sleeps.append)

    reply = llm.generate(
        "copilot:fake-model", "Hello.", system="Be brief.", temperature=0.2
    )

    assert reply == "routed"
    assert sleeps == [7]
    assert [created["system_message"]["content"] for created in fake.created] == [
        "Be brief.",
        "Be brief.",
    ]


def test_a_long_retry_after_without_a_status_code_stops_the_call(
    monkeypatch, make_provider
):
    fake = FakeCopilot([copilot_model("fake-model")])
    fake.replies = [
        JsonRpcError(-32603, "Too many requests", {"retryAfterSeconds": 301})
    ]
    provider = make_provider(fake)
    sleeps = []
    monkeypatch.setitem(_core._instances, "copilot", provider)
    monkeypatch.setattr(_core, "_sleep", sleeps.append)

    with pytest.raises(llm.CallFailed) as caught:
        llm.generate("copilot:fake-model", "Hello.")

    assert (caught.value.attempts, caught.value.permanent) == (1, True)
    assert sleeps == []
    assert len(fake.sends) == 1


@pytest.mark.parametrize("retry_after", [None, 0, 2])
def test_a_retry_after_does_not_make_a_token_limit_error_retryable(
    monkeypatch, make_provider, retry_after
):
    data = None if retry_after is None else {"retryAfterSeconds": retry_after}
    fake = FakeCopilot([copilot_model("fake-model")])
    fake.replies = [
        JsonRpcError(
            -32603, "Prompt exceeds the maximum number of tokens allowed.", data
        )
        for _ in range(5)
    ]
    provider = make_provider(fake)
    sleeps = []
    monkeypatch.setitem(_core._instances, "copilot", provider)
    monkeypatch.setattr(_core, "_sleep", sleeps.append)

    with pytest.raises(llm.CallFailed) as caught:
        llm.generate("copilot:fake-model", "Hello.")

    assert (caught.value.attempts, caught.value.permanent) == (1, True)
    assert sleeps == []
    assert len(fake.sends) == 1

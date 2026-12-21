import asyncio
import base64
import concurrent.futures
import os
import shutil
import tempfile
import threading
from importlib.util import find_spec
from typing import Any, Callable

from utils.llm import _pdf
from utils.llm._types import (
    Capability,
    CapabilityError,
    ConfigError,
    Image,
    ModelRef,
    ProviderError,
    TextRequest,
)

MAX_CONCURRENT_TURNS = 4
TURN_TIMEOUT_S = 900.0
START_TIMEOUT_S = 300.0
STOP_TIMEOUT_S = 30.0
CLEANUP_TIMEOUT_S = 10.0
STUCK_LOOP_TIMEOUT_S = (
    START_TIMEOUT_S + TURN_TIMEOUT_S + STOP_TIMEOUT_S + 2 * CLEANUP_TIMEOUT_S + 30
)
NEUTRAL_SYSTEM_MESSAGE = "Follow the user's instructions."
PERMANENT_STATUS_CODES = frozenset({400, 401, 402, 403, 404, 413, 422})

SDK_MISSING = (
    "copilot: models need the Copilot SDK. "
    "Install it with: pip install microsoft-copilot-sdk==2.0.16"
)
NOT_AUTHENTICATED = (
    "GitHub Copilot is not authenticated. Set COPILOT_GITHUB_TOKEN to a GitHub "
    "token with Copilot access, for example: "
    'export COPILOT_GITHUB_TOKEN="$(env -u GITHUB_TOKEN gh auth token)". '
    "The SDK's isolated runtime does not read the keychain where copilot login "
    "stores credentials."
)


def sdk_client_factory(base_directory: str) -> Any:
    try:
        from copilot import CopilotClient, RuntimeConnection
    except ImportError:
        raise ConfigError(SDK_MISSING) from None
    token = os.environ.get("COPILOT_GITHUB_TOKEN")
    # Passing the token stops the runtime from falling back to another login if
    # GitHub rejects it.
    return CopilotClient(
        mode="empty",
        runtime=RuntimeConnection.for_spawned_stdio(base_directory=base_directory),
        github={"token": token} if token else None,
    )


class CopilotProvider:
    CEILING = frozenset({Capability.IMAGE_INPUT})

    def __init__(self, client_factory: Callable[[str], Any] = sdk_client_factory):
        if client_factory is sdk_client_factory and find_spec("copilot") is None:
            raise ConfigError(SDK_MISSING)
        self._client_factory = client_factory
        self._slots = threading.BoundedSemaphore(MAX_CONCURRENT_TURNS)
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._base_directory: str | None = None
        self._started: concurrent.futures.Future | None = None

    def complete(self, model: str, request: TextRequest) -> str:
        client, models = self._ensure_started()
        info = models.get(model)
        if info is None:
            raise ConfigError(
                f"copilot:{model} is not available to this Copilot account. "
                f"Available: {', '.join(sorted(models))}."
            )
        ref = ModelRef("copilot", model)
        supports = getattr(getattr(info, "capabilities", None), "supports", None)
        vision = getattr(supports, "vision", None) is True
        if not vision and any(isinstance(part, Image) for part in request.parts):
            raise CapabilityError(
                ref,
                Capability.IMAGE_INPUT,
                "This Copilot model does not accept images.",
            )
        prompt, attachments = _to_turn(
            _pdf.adapt(ref, request.parts, with_pages=vision)
        )
        with self._slots:
            turn = asyncio.run_coroutine_threadsafe(
                self._turn(client, model, request.system, prompt, attachments),
                self._loop,
            )
            if not concurrent.futures.wait([turn], timeout=STUCK_LOOP_TIMEOUT_S).done:
                turn.cancel()
                asyncio.run_coroutine_threadsafe(
                    _quietly(client.force_stop(), STOP_TIMEOUT_S), self._loop
                )
                raise ProviderError(
                    "The Copilot runtime stopped responding.", permanent=False
                )
        try:
            return turn.result()
        except Exception as error:
            classified = _classify(error)
            if classified is error:
                raise
            raise classified from error

    def close(self) -> None:
        if os.getpid() != self._pid:
            return
        with self._lock:
            loop, thread = self._loop, self._thread
            base_directory, started = self._base_directory, self._started
            self._loop = self._thread = self._base_directory = self._started = None
        if loop is None:
            return
        if started is not None:
            started.cancel()
            if not started.cancelled() and started.exception() is None:
                client, _ = started.result()
                stopping = asyncio.run_coroutine_threadsafe(
                    _quietly(client.stop(), STOP_TIMEOUT_S), loop
                )
                concurrent.futures.wait([stopping], timeout=STOP_TIMEOUT_S)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(CLEANUP_TIMEOUT_S)
        shutil.rmtree(base_directory, ignore_errors=True)

    def _ensure_started(self) -> tuple[Any, dict[str, Any]]:
        with self._lock:
            if self._loop is None:
                self._base_directory = tempfile.mkdtemp(
                    prefix="paper-orchestra-copilot-"
                )
                self._loop = asyncio.new_event_loop()
                self._loop.set_default_executor(
                    concurrent.futures.ThreadPoolExecutor(thread_name_prefix="copilot")
                )
                self._thread = threading.Thread(
                    target=_serve, args=(self._loop,), name="copilot-loop", daemon=True
                )
                self._thread.start()
                # The SDK's stop() needs the loop's executor. Thread pools shut down
                # in a threading exit hook, before atexit handlers run, so close()
                # registers one too. Hooks run in reverse order, and importing
                # ThreadPoolExecutor, which the executor above needs, registered the
                # pool's hook first. The hook also runs when a multiprocessing worker
                # exits.
                threading._register_atexit(self.close)
            if self._started is None:
                self._started = asyncio.run_coroutine_threadsafe(
                    self._start(), self._loop
                )
            started = self._started
        try:
            if not concurrent.futures.wait([started], timeout=START_TIMEOUT_S).done:
                started.cancel()
                raise ProviderError("Copilot did not start in time.", permanent=False)
            return started.result()
        except Exception as error:
            with self._lock:
                if self._started is started:
                    self._started = None
            if isinstance(error, (ConfigError, ProviderError)):
                raise
            classified = _classify(error)
            if classified is error:
                raise ProviderError(
                    f"Copilot did not start: {error}", permanent=False
                ) from error
            raise classified from error

    async def _start(self) -> tuple[Any, dict[str, Any]]:
        try:
            client = self._client_factory(self._base_directory)
        except ConfigError:
            raise
        except Exception as error:
            raise ConfigError(
                f"Could not set up the Copilot runtime: {error}"
            ) from error
        try:
            await client.start()
            status = await client.get_auth_status()
            if not status.is_authenticated:
                raise ConfigError(NOT_AUTHENTICATED)
            models = {
                model.id: model
                for model in await client.list_models()
                if _enabled(model)
            }
        except BaseException:
            await _quietly(client.stop(), STOP_TIMEOUT_S)
            raise
        print(f"Using GitHub Copilot as {status.login} ({status.auth_type}).")
        return client, models

    async def _turn(
        self,
        client: Any,
        model: str,
        system: str | None,
        prompt: str,
        attachments: list[dict],
    ) -> str:
        try:
            async with asyncio.timeout(START_TIMEOUT_S):
                # start() restarts a runtime that exited and returns at once otherwise.
                await client.start()
                session = await client.create_session(
                    model=model,
                    system_message={
                        "mode": "replace",
                        "content": system or NEUTRAL_SYSTEM_MESSAGE,
                    },
                    tools={"available_tools": []},
                    state={"infinite_sessions": {"enabled": False}},
                    working_directory=self._base_directory,
                )
        except TimeoutError:
            await _quietly(client.force_stop(), STOP_TIMEOUT_S)
            raise ProviderError(
                "The Copilot runtime did not open a session in time.", permanent=False
            ) from None
        try:
            event = await session.send_and_wait(
                prompt, attachments=attachments or None, timeout=TURN_TIMEOUT_S
            )
        except TimeoutError:
            # The SDK timeout stops the wait, not the agent's turn.
            if not await _quietly(session.abort(), CLEANUP_TIMEOUT_S):
                await _quietly(client.force_stop(), STOP_TIMEOUT_S)
            raise
        finally:
            await asyncio.shield(
                _quietly(client.delete_session(session.session_id), CLEANUP_TIMEOUT_S)
            )
        content = getattr(getattr(event, "data", None), "content", None)
        if not content:
            raise ProviderError(
                "Copilot returned no assistant message.", permanent=False
            )
        return content


def _serve(loop: asyncio.AbstractEventLoop) -> None:
    loop.run_forever()
    loop.close()


async def _quietly(awaitable, timeout: float) -> bool:
    try:
        await asyncio.wait_for(awaitable, timeout)
    except Exception:
        return False
    return True


def _enabled(model: Any) -> bool:
    state = getattr(getattr(model, "policy", None), "state", None)
    return getattr(state, "value", state) != "disabled"


def _to_turn(parts: list[str | Image]) -> tuple[str, list[dict]]:
    texts, attachments = [], []
    for part in parts:
        if isinstance(part, Image):
            n = len(attachments) + 1
            subtype = part.mime_type.partition("/")[2]
            ext = "jpg" if subtype == "jpeg" else subtype
            texts.append(f"[image {n}]")
            attachments.append(
                {
                    "type": "blob",
                    "data": base64.b64encode(part.data).decode("ascii"),
                    "mimeType": part.mime_type,
                    "displayName": f"image-{n}.{ext}",
                }
            )
        else:
            texts.append(part)
    return "\n\n".join(texts), attachments


def _classify(error: Exception) -> Exception:
    data = getattr(error, "data", None)
    data = data if isinstance(data, dict) else {}
    status = data.get("statusCode")
    status = status if isinstance(status, int) else None
    retry_after = data.get("retryAfterSeconds")
    retry_after = retry_after if isinstance(retry_after, (int, float)) else None
    if status is not None or retry_after is not None:
        return ProviderError(
            str(error),
            permanent=status in PERMANENT_STATUS_CODES,
            retry_after=retry_after,
        )
    if isinstance(error, TimeoutError):
        return ProviderError(str(error), permanent=False)
    return error

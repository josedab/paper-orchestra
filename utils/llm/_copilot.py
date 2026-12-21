import asyncio
import base64
import concurrent.futures
import contextlib
import os
import shutil
import tempfile
import threading
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any, Callable

from utils.llm import _pdf
from utils.llm._types import (
    Capability,
    CapabilityError,
    ConfigError,
    Image,
    ModelRef,
    Part,
    ProviderError,
    TextRequest,
)

MAX_CONCURRENT_TURNS = 4
TURN_TIMEOUT_S = 900.0
START_TIMEOUT_S = 300.0
STOP_TIMEOUT_S = 30.0
FORCE_STOP_TIMEOUT_S = 10.0
CLEANUP_TIMEOUT_S = 10.0
FORCE_STOP_ATTEMPTS = 3
CLEANUP_BUDGET_S = STOP_TIMEOUT_S + FORCE_STOP_TIMEOUT_S + 2 * CLEANUP_TIMEOUT_S
STUCK_LOOP_TIMEOUT_S = START_TIMEOUT_S + TURN_TIMEOUT_S + CLEANUP_BUDGET_S + 30
SHUTDOWN_TIMEOUT_S = (
    3 * CLEANUP_BUDGET_S + FORCE_STOP_ATTEMPTS * FORCE_STOP_TIMEOUT_S + 5
)
NEUTRAL_SYSTEM_MESSAGE = "Follow the user's instructions."
PERMANENT_STATUS_CODES = frozenset({400, 401, 402, 403, 404, 413, 422})
# The runtime leaves out images of any other type and tells the model it did.
IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})
IMAGE_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
)

SDK_MISSING = (
    "copilot: models need the Copilot SDK. "
    "Install it with: pip install microsoft-copilot-sdk==2.0.16"
)
NOT_AUTHENTICATED = (
    "GitHub Copilot is not authenticated. Set COPILOT_GITHUB_TOKEN to a GitHub "
    "token with Copilot access, for example: "
    'export COPILOT_GITHUB_TOKEN="$(env -u GH_TOKEN -u GITHUB_TOKEN gh auth token)". '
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


@dataclass(eq=False)
class _Generation:
    client: Any
    directory: str
    models: dict[str, Any]
    # The SDK starts a stopped client again when asked to create, delete or ping,
    # so a retired generation's client is only ever stopped.
    retired: bool = False


class CopilotProvider:
    def __init__(self, client_factory: Callable[[str], Any] = sdk_client_factory):
        if client_factory is sdk_client_factory and find_spec("copilot") is None:
            raise ConfigError(SDK_MISSING)
        self._client_factory = client_factory
        self._slots = threading.BoundedSemaphore(MAX_CONCURRENT_TURNS)
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._closed = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._base_directory: str | None = None
        self._tasks: set[asyncio.Task] = set()
        self._cleanups: set[asyncio.Task] = set()
        self._starting: asyncio.Task | None = None
        self._provisioning: concurrent.futures.Future | None = None
        self._generation: _Generation | None = None
        # Every generation whose client may be running, until a stop is confirmed.
        self._generations: set[_Generation] = set()
        self._login: tuple[str, str] | None = None

    def complete(self, model: str, request: TextRequest) -> str:
        generation = self._call(self._ready(), STUCK_LOOP_TIMEOUT_S)
        if model not in generation.models:
            # The list may come from a runtime that died after reading it.
            generation = self._call(self._recheck(generation), STUCK_LOOP_TIMEOUT_S)
        info = generation.models.get(model)
        if info is None:
            raise ConfigError(
                f"copilot:{model} is not available to this Copilot account. "
                f"Available: {', '.join(sorted(generation.models))}."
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
        parts = [_as_sent(ref, part) for part in request.parts]
        prompt, attachments = _to_turn(_pdf.adapt(ref, parts, with_pages=vision))
        with self._slots:
            try:
                return self._call(
                    self._turn(generation, model, request.system, prompt, attachments),
                    STUCK_LOOP_TIMEOUT_S,
                )
            except Exception as error:
                classified = _classify(error)
                if classified is error:
                    raise
                raise classified from error

    def close(self) -> None:
        if os.getpid() != self._pid:
            return
        with self._lock:
            self._closed = True
            loop, thread = self._loop, self._thread
            self._loop = self._thread = None
        if loop is None:
            return
        shutdown = asyncio.run_coroutine_threadsafe(self._shutdown(), loop)
        concurrent.futures.wait([shutdown], timeout=SHUTDOWN_TIMEOUT_S)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(CLEANUP_TIMEOUT_S)
        if running := [generation.directory for generation in self._generations]:
            print(
                f"Warning: {len(running)} Copilot runtime(s) did not stop and may "
                f"still be running. Their directories were {', '.join(running)}."
            )
        # The base directory stays set, so a start that was already queued still
        # makes its runtime directory inside the tree removed here.
        shutil.rmtree(self._base_directory, ignore_errors=True)

    def _call(self, coroutine: Any, timeout: float) -> Any:
        future = self._submit(coroutine)
        if not concurrent.futures.wait([future], timeout=timeout).done:
            future.cancel()
            raise ProviderError(
                "The Copilot runtime stopped responding.", permanent=False
            )
        try:
            return future.result()
        except concurrent.futures.CancelledError:
            raise ProviderError(
                "The Copilot provider closed during the call.", permanent=True
            ) from None

    def _submit(self, coroutine: Any) -> concurrent.futures.Future:
        with self._lock:
            if self._closed:
                coroutine.close()
                raise ProviderError("The Copilot provider is closed.", permanent=True)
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
            # Handing the task to the loop under the lock queues it before any
            # shutdown that close() schedules, so the shutdown finds and cancels it.
            return asyncio.run_coroutine_threadsafe(
                self._tracked(coroutine), self._loop
            )

    async def _tracked(self, coroutine: Any) -> Any:
        task = asyncio.current_task()
        self._tasks.add(task)
        try:
            return await coroutine
        finally:
            self._tasks.discard(task)

    def _cleanup(self, coroutine: Any) -> asyncio.Task:
        # Cleanup is never cancelled. close() waits for it before stopping the loop.
        task = asyncio.ensure_future(coroutine)
        self._cleanups.add(task)
        task.add_done_callback(self._cleanups.discard)
        return task

    async def _ready(self) -> _Generation:
        if self._generation is not None:
            return self._generation
        if self._starting is None:
            self._starting = asyncio.ensure_future(self._start())
        return await asyncio.shield(self._starting)

    async def _recheck(self, generation: _Generation) -> _Generation:
        await self._retire_if_dead(generation)
        return await self._ready()

    async def _start(self) -> _Generation:
        generation = None
        try:
            async with asyncio.timeout(START_TIMEOUT_S):
                build = self._provision()
                try:
                    client, directory = await asyncio.wrap_future(build)
                finally:
                    if build.done():
                        self._provisioning = None
                generation = _Generation(client, directory, {})
                self._generations.add(generation)
                await client.start()
                status = await client.get_auth_status()
                if not status.is_authenticated:
                    raise ConfigError(NOT_AUTHENTICATED)
                generation.models = {
                    model.id: model
                    for model in await client.list_models()
                    if _enabled(model)
                }
        except BaseException as error:
            if generation is not None:
                await asyncio.shield(
                    self._cleanup(self._stop(generation, graceful=True))
                )
            failure = _start_failure(error)
            if failure is error:
                raise
            raise failure from error
        finally:
            self._starting = None
        if (status.login, status.auth_type) != self._login:
            self._login = (status.login, status.auth_type)
            print(f"Using GitHub Copilot as {status.login} ({status.auth_type}).")
        self._generation = generation
        return generation

    def _provision(self) -> concurrent.futures.Future:
        # Building the client can download the runtime. A start that runs out of
        # time leaves its build running for the next start to wait on, in a daemon
        # thread so that it cannot hold up exit.
        if self._provisioning is None:
            self._provisioning = concurrent.futures.Future()
            self._provisioning.set_running_or_notify_cancel()
            threading.Thread(
                target=_fulfil,
                args=(self._provisioning, self._new_client, self._base_directory),
                name="copilot-provision",
                daemon=True,
            ).start()
        return self._provisioning

    def _new_client(self, base_directory: str) -> tuple[Any, str]:
        directory = tempfile.mkdtemp(prefix="runtime-", dir=base_directory)
        try:
            return self._client_factory(directory), directory
        except ConfigError:
            raise
        except Exception as error:
            raise ConfigError(
                f"Could not set up the Copilot runtime: {error}"
            ) from error

    async def _turn(
        self,
        generation: _Generation,
        model: str,
        system: str | None,
        prompt: str,
        attachments: list[dict],
    ) -> str:
        if generation is not self._generation:
            raise ProviderError(
                "The Copilot runtime was replaced while the call waited.",
                permanent=False,
            )
        try:
            async with asyncio.timeout(START_TIMEOUT_S):
                session = await generation.client.create_session(
                    model=model,
                    system_message={
                        "mode": "replace",
                        "content": system or NEUTRAL_SYSTEM_MESSAGE,
                    },
                    tools={"available_tools": []},
                    state={"infinite_sessions": {"enabled": False}},
                    working_directory=generation.directory,
                )
        except TimeoutError:
            self._retire(generation)
            raise ProviderError(
                "The Copilot runtime did not open a session in time.", permanent=False
            ) from None
        except Exception:
            await self._retire_if_dead(generation)
            raise
        if generation.retired:
            # It was retired while the session opened. Make sure its client stops,
            # even if a stop already ran before the session request finished.
            self._generations.add(generation)
            self._cleanup(self._stop(generation, graceful=False))
            raise ProviderError(
                "The Copilot runtime was replaced while the call waited.",
                permanent=False,
            )
        timed_out = False
        try:
            event = await session.send_and_wait(
                prompt, attachments=attachments or None, timeout=TURN_TIMEOUT_S
            )
        except TimeoutError:
            timed_out = True
            raise
        except Exception:
            await self._retire_if_dead(generation)
            raise
        finally:
            await asyncio.shield(
                self._cleanup(self._close_session(generation, session, timed_out))
            )
        content = getattr(getattr(event, "data", None), "content", None)
        if not content:
            raise ProviderError(
                "Copilot returned no assistant message.", permanent=False
            )
        return content

    async def _close_session(
        self, generation: _Generation, session: Any, abort: bool
    ) -> None:
        # The SDK timeout stops the wait, not the agent's turn.
        if abort and not generation.retired:
            if not await _quietly(session.abort(), CLEANUP_TIMEOUT_S):
                self._retire(generation)
        # The SDK keeps a session registered until a delete succeeds.
        if not generation.retired and not await _quietly(
            generation.client.delete_session(session.session_id), CLEANUP_TIMEOUT_S
        ):
            self._retire(generation)

    async def _retire_if_dead(self, generation: _Generation) -> None:
        if not generation.retired and not await _quietly(
            generation.client.ping(), CLEANUP_TIMEOUT_S
        ):
            self._retire(generation)

    def _retire(self, generation: _Generation) -> None:
        if generation.retired:
            return
        generation.retired = True
        if self._generation is generation:
            self._generation = None
        self._cleanup(self._stop(generation, graceful=False))

    async def _stop(self, generation: _Generation, *, graceful: bool) -> None:
        client = generation.client
        stopped = graceful and await _quietly(client.stop(), STOP_TIMEOUT_S)
        if stopped or await _quietly(client.force_stop(), FORCE_STOP_TIMEOUT_S):
            self._generations.discard(generation)

    async def _shutdown(self) -> None:
        work = list(self._tasks)
        if self._starting is not None:
            work.append(self._starting)
        for task in work:
            task.cancel()
        if work:
            await asyncio.wait(work, timeout=CLEANUP_BUDGET_S)
        await self._drain()
        generation, self._generation = self._generation, None
        if generation is not None:
            generation.retired = True
            self._cleanup(self._stop(generation, graceful=True))
            await self._drain()
        for _ in range(FORCE_STOP_ATTEMPTS):
            if not self._generations:
                break
            await asyncio.gather(
                *(self._stop(g, graceful=False) for g in list(self._generations))
            )

    async def _drain(self) -> None:
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(CLEANUP_BUDGET_S):
                while self._cleanups:
                    await asyncio.wait(set(self._cleanups))


def _serve(loop: asyncio.AbstractEventLoop) -> None:
    loop.run_forever()
    loop.close()


def _fulfil(future: concurrent.futures.Future, function: Callable, *args: Any) -> None:
    try:
        result = function(*args)
    except BaseException as error:
        future.set_exception(error)
    else:
        future.set_result(result)


async def _quietly(awaitable, timeout: float) -> bool:
    # On 3.11, wait_for() starts the call in a new task on a later pass of the loop,
    # by which time the caller's retired check may be stale.
    try:
        async with asyncio.timeout(timeout):
            await awaitable
    except Exception:
        return False
    return True


def _start_failure(error: BaseException) -> BaseException:
    if isinstance(error, TimeoutError):
        return ProviderError("Copilot did not start in time.", permanent=False)
    if not isinstance(error, Exception) or isinstance(
        error, (ConfigError, ProviderError)
    ):
        return error
    classified = _classify(error)
    if classified is error:
        return ProviderError(f"Copilot did not start: {error}", permanent=False)
    return classified


def _enabled(model: Any) -> bool:
    state = getattr(getattr(model, "policy", None), "state", None)
    return getattr(state, "value", state) != "disabled"


def _as_sent(ref: ModelRef, part: Part) -> Part:
    if not isinstance(part, Image):
        return part
    # Image.from_path labels any extension it does not know as PNG.
    kind = _image_type(part.data)
    if kind not in IMAGE_TYPES:
        raise CapabilityError(
            ref,
            Capability.IMAGE_INPUT,
            "Copilot takes PNG, JPEG, WebP and GIF images, "
            f"not {kind or 'images in an unrecognized format'}.",
        )
    return Image(part.data, kind)


def _image_type(data: bytes) -> str | None:
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return next(
        (kind for signature, kind in IMAGE_SIGNATURES if data.startswith(signature)),
        None,
    )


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
            permanent=None if status is None else status in PERMANENT_STATUS_CODES,
            retry_after=retry_after,
        )
    if isinstance(error, TimeoutError):
        return ProviderError(str(error), permanent=False)
    return error

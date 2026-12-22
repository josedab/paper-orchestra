import dataclasses
import os
import threading
import time
from typing import Callable, Iterable, Sequence, TypeVar, overload

import dotenv
from pydantic import BaseModel, RootModel

from utils.llm._types import (
    CallFailed,
    Capability,
    CapabilityError,
    ConfigError,
    Image,
    ImageRequest,
    ModelRef,
    Part,
    ProviderError,
    TextRequest,
)
from utils.llm.parsing import _json_reply

dotenv.load_dotenv(os.path.join(os.path.dirname(__file__), "../../.env"))

T = TypeVar("T")
M = TypeVar("M", bound=BaseModel)

ATTEMPTS = 5
BASE_DELAY_S = 5
MAX_RETRY_AFTER_S = 300
PERMANENT_MARKERS = (
    "maximum number of tokens allowed",
    "400 bad request",
    "code: 400",
    "400 invalid_argument",
)

SERVED_WITHOUT = frozenset({Capability.TEMPERATURE, Capability.PDF_INPUT})

HINTS: dict[Capability, str] = {
    Capability.IMAGE_INPUT: "Use a model that accepts images.",
    Capability.GROUNDED_SEARCH: "Use a gemini: model for grounded search.",
    Capability.IMAGE_OUTPUT: "Use a gemini: image model such as gemini-3-pro-image-preview.",
    Capability.RESPONSE_SCHEMA: "Use a gemini: model to constrain a reply to a schema.",
}


def _load_gemini():
    from utils.llm._gemini import GeminiProvider

    return GeminiProvider


def _load_openai():
    from utils.llm._openai import OpenAIProvider

    return OpenAIProvider


def _load_copilot():
    from utils.llm._copilot import CopilotProvider

    return CopilotProvider


@dataclasses.dataclass(frozen=True)
class ProviderEntry:
    ceiling: frozenset[Capability]
    load: Callable[[], type]


PROVIDERS: dict[str, ProviderEntry] = {
    "copilot": ProviderEntry(frozenset({Capability.IMAGE_INPUT}), _load_copilot),
    "gemini": ProviderEntry(
        frozenset(
            {
                Capability.TEMPERATURE,
                Capability.IMAGE_INPUT,
                Capability.PDF_INPUT,
                Capability.GROUNDED_SEARCH,
                Capability.IMAGE_OUTPUT,
                Capability.RESPONSE_SCHEMA,
            }
        ),
        _load_gemini,
    ),
    "openai": ProviderEntry(frozenset({Capability.IMAGE_INPUT}), _load_openai),
}
MODEL_ID_PREFIXES = ("ft",)

_instances: dict[str, object] = {}
_instances_lock = threading.Lock()
_warned: set[tuple[str, Capability]] = set()
_warned_lock = threading.Lock()
_sleep = time.sleep


def _reset_after_fork() -> None:
    global _instances_lock, _warned_lock
    _instances.clear()
    _instances_lock = threading.Lock()
    _warned_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def parse_model(spec: str) -> ModelRef:
    spec = spec.strip()
    if not spec:
        raise ConfigError("Empty model name.")
    head, colon, rest = spec.partition(":")
    prefix = head.lower()
    if colon and prefix in PROVIDERS:
        model = rest.strip()
        if not model:
            raise ConfigError(f"Missing model id in {spec!r}. Use {prefix}:<model>.")
        return ModelRef(prefix, model)
    if colon and prefix not in MODEL_ID_PREFIXES:
        choices = ", ".join(f"{name}:" for name in sorted(PROVIDERS))
        raise ConfigError(
            f"Unknown provider {head!r} in {spec!r}. Use one of: {choices}."
        )
    lowered = spec.lower()
    if "gpt" in lowered or "o1" in lowered or "o3" in lowered:
        return ModelRef("openai", spec)
    return ModelRef("gemini", spec)


def require(model: str, *capabilities: Capability) -> None:
    _require(parse_model(model), capabilities)


def _require(ref: ModelRef, needs: Iterable[Capability]) -> frozenset[Capability]:
    missing = frozenset(needs) - PROVIDERS[ref.provider].ceiling
    for need in Capability:
        if need in missing and need not in SERVED_WITHOUT:
            raise CapabilityError(ref, need, HINTS.get(need, ""))
    return missing


def _gate(ref: ModelRef, request: TextRequest) -> TextRequest:
    if request.response_schema is not None and (
        # Gemini takes a schema together with Google Search only as a preview,
        # so grounded replies are validated after they arrive.
        request.grounded_search
        or Capability.RESPONSE_SCHEMA not in PROVIDERS[ref.provider].ceiling
    ):
        request = dataclasses.replace(request, response_schema=None)
    if Capability.TEMPERATURE not in _require(ref, request.needs()):
        return request
    with _warned_lock:
        if (ref.provider, Capability.TEMPERATURE) not in _warned:
            _warned.add((ref.provider, Capability.TEMPERATURE))
            print(
                f"Warning: {ref.provider} models ignore temperature; dropping temperature={request.temperature}."
            )
    return dataclasses.replace(request, temperature=None)


def _provider(name: str):
    with _instances_lock:
        if name not in _instances:
            try:
                provider_class = PROVIDERS[name].load()
            except ImportError as error:
                raise ConfigError(
                    f"{name}: models need a package that is not installed "
                    f"({error}). Install the packages in requirements.txt."
                ) from error
            _instances[name] = provider_class()
        return _instances[name]


def _with_retries(ref: ModelRef, attempt: Callable[[], T]) -> T:
    for n in range(1, ATTEMPTS + 1):
        try:
            return attempt()
        except ConfigError:
            raise
        except Exception as e:
            print(
                f"Warning: {ref} call failed on attempt {n} of {ATTEMPTS}. Error: {e}"
            )
            permanent = getattr(e, "permanent", None)
            if not isinstance(permanent, bool):
                permanent = any(
                    marker in str(e).lower() for marker in PERMANENT_MARKERS
                )
            if permanent:
                print("Detected a permanent error. Not retrying.")
                raise CallFailed(ref, n, True, e) from e
            retry_after = getattr(e, "retry_after", None)
            if retry_after is not None and retry_after > MAX_RETRY_AFTER_S:
                print(f"The service asked to wait {retry_after} seconds. Not retrying.")
                raise CallFailed(ref, n, True, e) from e
            if n == ATTEMPTS:
                print(f"Error: All {ATTEMPTS} retry attempts failed.")
                raise CallFailed(ref, n, False, e) from e
            delay = 0 if n == 1 else BASE_DELAY_S * 2 ** (n - 2)
            if retry_after is not None:
                delay = max(delay, retry_after)
            print(f"Retrying in {delay} seconds...")
            if delay > 0:
                _sleep(delay)


@overload
def generate(
    model: str,
    parts: str | Sequence[Part],
    *,
    system: str | None = None,
    temperature: float | None = None,
    grounded_search: bool = False,
    parse: None = None,
) -> str: ...


@overload
def generate(
    model: str,
    parts: str | Sequence[Part],
    *,
    system: str | None = None,
    temperature: float | None = None,
    grounded_search: bool = False,
    parse: type[M],
) -> M: ...


@overload
def generate(
    model: str,
    parts: str | Sequence[Part],
    *,
    system: str | None = None,
    temperature: float | None = None,
    grounded_search: bool = False,
    parse: Callable[[str], T | None],
) -> T: ...


def generate(
    model,
    parts,
    *,
    system=None,
    temperature=None,
    grounded_search=False,
    parse=None,
):
    ref = parse_model(model)
    schema = parse if isinstance(parse, type) and issubclass(parse, BaseModel) else None
    request = _gate(
        ref,
        TextRequest(
            (parts,) if isinstance(parts, str) else tuple(parts),
            system=system,
            temperature=temperature,
            grounded_search=grounded_search,
            response_schema=schema,
        ),
    )
    provider = _provider(ref.provider)

    def attempt():
        text = provider.complete(ref.model, request)
        if parse is None:
            return text
        if schema is not None:
            return _validate(schema, text)
        value = parse(text)
        if value is None:
            raise ProviderError(
                f"Parsed response is None, Here is the raw response:\n{text}",
                permanent=False,
            )
        return value

    return _with_retries(ref, attempt)


def _validate(schema: type[M], text: str) -> M:
    try:
        value = _json_reply(text, want_object=not issubclass(schema, RootModel))
        return schema.model_validate(value)
    except ValueError as error:
        raise ProviderError(
            f"The reply is not a valid {schema.__name__}. {error}\n"
            f"Here is the raw response:\n{text}",
            permanent=False,
        ) from error


def generate_image(
    model: str, prompt: str, *, system: str | None = None, aspect_ratio: str = "16:9"
) -> Image:
    ref = parse_model(model)
    request = ImageRequest(prompt, system=system, aspect_ratio=aspect_ratio)
    _require(ref, (Capability.IMAGE_OUTPUT,))
    provider = _provider(ref.provider)

    def attempt():
        image = provider.generate_image(ref.model, request)
        if image is None:
            raise ProviderError("The image model returned no image.", permanent=False)
        return image

    return _with_retries(ref, attempt)

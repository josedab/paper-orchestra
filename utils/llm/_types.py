import enum
from dataclasses import dataclass
from typing import Literal, TypeAlias

from utils.common_utils import get_image_mime_type

ProviderName: TypeAlias = Literal["gemini", "openai", "copilot"]


@dataclass(frozen=True)
class Image:
    data: bytes
    mime_type: str

    @classmethod
    def from_path(cls, path: str) -> "Image":
        with open(path, "rb") as f:
            return cls(f.read(), get_image_mime_type(path, default="image/png"))


@dataclass(frozen=True)
class Pdf:
    data: bytes

    @classmethod
    def from_path(cls, path: str) -> "Pdf":
        with open(path, "rb") as f:
            return cls(f.read())


Part: TypeAlias = str | Image | Pdf


class Capability(enum.Enum):
    TEMPERATURE = "temperature"
    IMAGE_INPUT = "image input"
    PDF_INPUT = "PDF input"
    GROUNDED_SEARCH = "grounded search"
    IMAGE_OUTPUT = "image generation"
    RESPONSE_SCHEMA = "response schema"


@dataclass(frozen=True)
class ModelRef:
    provider: ProviderName
    model: str

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass(frozen=True)
class TextRequest:
    parts: tuple[Part, ...]
    system: str | None = None
    temperature: float | None = None
    grounded_search: bool = False
    response_schema: type | None = None

    def __post_init__(self):
        if not self.parts:
            raise ValueError("A model request needs at least one part.")
        for part in self.parts:
            if not isinstance(part, (str, Image, Pdf)):
                raise TypeError(
                    f"Request parts must be str, Image or Pdf, not {type(part).__name__}."
                )

    def needs(self) -> frozenset[Capability]:
        needs = set()
        if self.temperature is not None:
            needs.add(Capability.TEMPERATURE)
        if any(isinstance(part, Image) for part in self.parts):
            needs.add(Capability.IMAGE_INPUT)
        if any(isinstance(part, Pdf) for part in self.parts):
            needs.add(Capability.PDF_INPUT)
        if self.grounded_search:
            needs.add(Capability.GROUNDED_SEARCH)
        if self.response_schema is not None:
            needs.add(Capability.RESPONSE_SCHEMA)
        return frozenset(needs)


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    system: str | None = None
    aspect_ratio: str = "16:9"


class ConfigError(ValueError):
    pass


class CapabilityError(ConfigError):
    def __init__(self, model: ModelRef, capability: Capability, hint: str = ""):
        self.model = model
        self.capability = capability
        self.hint = hint
        message = f"{model} has no {capability.value}."
        super().__init__(f"{message} {hint}" if hint else message)

    def __reduce__(self):
        return type(self), (self.model, self.capability, self.hint)


class CallFailed(RuntimeError):
    def __init__(
        self,
        model: ModelRef,
        attempts: int,
        permanent: bool,
        error: BaseException | str,
    ):
        self.model = model
        self.attempts = attempts
        self.permanent = permanent
        self.reason = str(error)
        plural = "" if attempts == 1 else "s"
        super().__init__(
            f"{model} failed after {attempts} attempt{plural}: {self.reason}"
        )

    def __reduce__(self):
        return type(self), (self.model, self.attempts, self.permanent, self.reason)


class ProviderError(Exception):
    # permanent=None leaves the decision to the retry loop's message check.
    def __init__(
        self, message: str, *, permanent: bool | None, retry_after: float | None = None
    ):
        self.permanent = permanent
        self.retry_after = retry_after
        super().__init__(message)

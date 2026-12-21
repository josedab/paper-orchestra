import base64
import os

import openai

from utils.llm import _pdf
from utils.llm._types import (
    Capability,
    ConfigError,
    Image,
    ModelRef,
    ProviderError,
    TextRequest,
)


class OpenAIProvider:
    CEILING = frozenset({Capability.IMAGE_INPUT})

    def __init__(self):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ConfigError("OPENAI_API_KEY must be set to use OpenAI models.")
        self._client = openai.OpenAI(api_key=api_key)

    def complete(self, model: str, request: TextRequest) -> str:
        parts = _pdf.adapt(ModelRef("openai", model), request.parts, with_pages=True)
        messages = []
        if request.system:
            role = "developer" if model.startswith(("o1", "o3")) else "system"
            messages.append({"role": role, "content": request.system})
        messages.append({"role": "user", "content": [_content(part) for part in parts]})
        response = self._client.chat.completions.create(model=model, messages=messages)
        text = response.choices[0].message.content
        if text is None:
            raise ProviderError("Empty response from OpenAI.", permanent=False)
        return text


def _content(part: str | Image) -> dict:
    if isinstance(part, str):
        return {"type": "text", "text": part}
    data = base64.b64encode(part.data).decode("utf-8")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{part.mime_type};base64,{data}"},
    }

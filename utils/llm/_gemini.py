import os
from typing import Sequence

from google import genai
from google.genai import types

from utils.llm._types import (
    ConfigError,
    Image,
    ImageRequest,
    Part,
    ProviderError,
    TextRequest,
)


class GeminiProvider:
    def __init__(self):
        project = os.getenv("VERTEX_AI_PROJECT")
        location = os.getenv("VERTEX_AI_LOCATION")
        api_key = os.getenv("GEMINI_API_KEY")
        if project and location:
            print(
                f"Using Vertex AI configuration. Project: {project}, Location: {location}"
            )
            self._client = genai.Client(
                vertexai=True, project=project, location=location
            )
        elif api_key:
            print("Using Gemini API Key configuration.")
            self._client = genai.Client(api_key=api_key)
        else:
            raise ConfigError(
                "Either VERTEX_AI_PROJECT/VERTEX_AI_LOCATION or GEMINI_API_KEY"
                " must be set to use Gemini models."
            )

    def complete(self, model: str, request: TextRequest) -> str:
        response = self._client.models.generate_content(
            model=model,
            contents=_contents(request.parts),
            config=types.GenerateContentConfig(**_config(request)),
        )
        candidates = getattr(response, "candidates", None)
        reason = candidates[0].finish_reason if candidates else None
        reason = getattr(reason, "value", reason)
        if reason not in (None, "STOP", "FINISH_REASON_UNSPECIFIED"):
            raise ProviderError(
                "Gemini stopped before the reply was complete "
                f"(finish reason {reason}).",
                permanent=False,
            )
        text = getattr(response, "text", None)
        if text is None:
            raise ProviderError(
                "Incomplete response from Gemini API or empty text", permanent=False
            )
        return text

    def generate_image(self, model: str, request: ImageRequest) -> Image | None:
        config = {
            "temperature": 0.7,
            "candidate_count": 1,
            "response_modalities": ["IMAGE"],
            "image_config": types.ImageConfig(
                aspect_ratio=request.aspect_ratio, image_size="1k"
            ),
        }
        if request.system is not None:
            config["system_instruction"] = request.system
        response = self._client.models.generate_content(
            model=model,
            contents=[types.Part.from_text(text=request.prompt)],
            config=types.GenerateContentConfig(**config),
        )
        candidates = getattr(response, "candidates", None)
        if not candidates or not candidates[0].content:
            return None
        for part in candidates[0].content.parts or []:
            data = getattr(part.inline_data, "data", None)
            if isinstance(data, bytes) and data:
                return Image(data, part.inline_data.mime_type or "image/png")
        return None


def _contents(parts: Sequence[Part]) -> list[types.Part]:
    contents = []
    for part in parts:
        if isinstance(part, str):
            contents.append(types.Part.from_text(text=part))
        elif isinstance(part, Image):
            contents.append(
                types.Part.from_bytes(data=part.data, mime_type=part.mime_type)
            )
        else:
            contents.append(
                types.Part.from_bytes(data=part.data, mime_type="application/pdf")
            )
    return contents


def _config(request: TextRequest) -> dict:
    config = {}
    if request.system is not None:
        config["system_instruction"] = request.system
    if request.temperature is not None:
        config["temperature"] = request.temperature
    if request.grounded_search:
        config["tools"] = [types.Tool(google_search=types.GoogleSearch())]
    if request.response_schema is not None:
        config["response_mime_type"] = "application/json"
        config["response_json_schema"] = request.response_schema.model_json_schema()
    return config

import io
import os
import threading
from typing import Sequence

from utils.llm._types import (
    Capability,
    CapabilityError,
    Image,
    ModelRef,
    Part,
    Pdf,
    ProviderError,
)

MAX_PAGES = 15
MIN_TEXT_CHARS = 100
# PyMuPDF is not thread-safe, and the pipeline calls models from worker threads.
_pymupdf_lock = threading.Lock()


def _reset_after_fork() -> None:
    global _pymupdf_lock
    _pymupdf_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def adapt(
    ref: ModelRef, parts: Sequence[Part], *, with_pages: bool
) -> list[str | Image]:
    adapted = []
    for part in parts:
        if isinstance(part, Pdf):
            adapted.extend(_read(ref, part.data, with_pages))
        else:
            adapted.append(part)
    return adapted


def _read(ref: ModelRef, data: bytes, with_pages: bool) -> list[str | Image]:
    failure = None
    try:
        text, pages, page_count = _read_with_pymupdf(data, with_pages)
    except Exception as error:
        failure = error
        text, pages, page_count = "", [], 0
    if len(text.strip()) < MIN_TEXT_CHARS:
        text = max(text, _pypdf_text(data), key=lambda found: len(found.strip()))
    items: list[str | Image] = []
    if text.strip():
        items.append("PDF text:\n" + text)
    if pages:
        items.append(f"PDF pages 1-{len(pages)} of {page_count} follow as images.")
        items.extend(pages)
    if items:
        if failure is not None:
            print(
                "Warning: PyMuPDF could not read the PDF, so only the text pypdf "
                f"extracted is sent. Error: {failure}"
            )
        return items
    if failure is not None:
        raise ProviderError(
            f"Could not read the PDF: {failure}", permanent=True
        ) from failure
    if with_pages:
        raise ProviderError("The PDF has no text and no pages.", permanent=True)
    raise CapabilityError(
        ref,
        Capability.PDF_INPUT,
        "The PDF has no extractable text, and this model gets no page images.",
    )


def _read_with_pymupdf(
    data: bytes, with_pages: bool
) -> tuple[str, list[Image], int]:
    import pymupdf

    with _pymupdf_lock, pymupdf.open(stream=data, filetype="pdf") as doc:
        text = "".join(page.get_text() for page in doc)
        shown = min(MAX_PAGES, doc.page_count) if with_pages else 0
        pages = [
            Image(doc[i].get_pixmap().tobytes("jpeg"), "image/jpeg")
            for i in range(shown)
        ]
        return text, pages, doc.page_count


def _pypdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        return ""

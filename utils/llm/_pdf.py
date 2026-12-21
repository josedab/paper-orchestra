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
    import pymupdf

    try:
        with _pymupdf_lock, pymupdf.open(stream=data, filetype="pdf") as doc:
            text = "".join(page.get_text() for page in doc)
            shown = min(MAX_PAGES, doc.page_count) if with_pages else 0
            pages = [
                Image(doc[i].get_pixmap().tobytes("jpeg"), "image/jpeg")
                for i in range(shown)
            ]
            page_count = doc.page_count
    except Exception as error:
        raise ProviderError(
            f"Could not read the PDF: {error}", permanent=True
        ) from error
    items: list[str | Image] = []
    if len(text) >= MIN_TEXT_CHARS:
        items.append("PDF text:\n" + text)
    if pages:
        items.append(f"PDF pages 1-{len(pages)} of {page_count} follow as images.")
        items.extend(pages)
    if items:
        return items
    if with_pages:
        raise ProviderError("The PDF has no text and no pages.", permanent=True)
    raise CapabilityError(
        ref,
        Capability.PDF_INPUT,
        "The PDF has no extractable text, and this model gets no page images.",
    )

import io
import os
import sys

import PIL.Image
import pytest

from utils.llm import _pdf
from utils.llm._types import (
    Capability,
    CapabilityError,
    Image,
    ModelRef,
    Pdf,
    ProviderError,
)

pytestmark = pytest.mark.usefixtures("hermetic")
REF = ModelRef("copilot", "m")
TEXT = (
    "PaperOrchestra turns research notes into papers.\n"
    "This page exists to test PDF text extraction.\n"
    "Every line fits inside the page margins."
)


@pytest.fixture
def make_pdf():
    pymupdf = pytest.importorskip("pymupdf")

    def make(pages, text=TEXT):
        doc = pymupdf.open()
        for _ in range(pages):
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        return Pdf(doc.tobytes())

    return make


def shape(items):
    tokens = []
    for item in items:
        if isinstance(item, Image):
            tokens.append("image")
        elif item.startswith("PDF text:\n"):
            tokens.append("text")
        else:
            tokens.append(item)
    return tokens


@pytest.mark.parametrize("with_pages", [True, False])
def test_parts_without_a_pdf_come_back_unchanged_without_pymupdf(
    monkeypatch, with_pages
):
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    parts = ("Describe.", Image(b"png", "image/png"))
    assert _pdf.adapt(REF, parts, with_pages=with_pages) == list(parts)


def test_pdf_becomes_its_text_then_its_page_images(make_pdf, monkeypatch):
    monkeypatch.setitem(sys.modules, "utils.pdf_utils", None)
    adapted = _pdf.adapt(
        REF, ("Summarize:", make_pdf(3), "Be brief."), with_pages=True
    )
    assert shape(adapted) == [
        "Summarize:",
        "text",
        "PDF pages 1-3 of 3 follow as images.",
        "image",
        "image",
        "image",
        "Be brief.",
    ]
    assert "PaperOrchestra turns research notes into papers." in adapted[1]
    for image in adapted[3:6]:
        assert image.mime_type == "image/jpeg"
        rendered = PIL.Image.open(io.BytesIO(image.data))
        assert (rendered.format, rendered.size) == ("JPEG", (595, 842))


def test_pages_stop_at_max_pages(make_pdf, monkeypatch):
    monkeypatch.setattr(_pdf, "MAX_PAGES", 2)
    adapted = _pdf.adapt(REF, (make_pdf(3),), with_pages=True)
    assert shape(adapted) == [
        "text",
        "PDF pages 1-2 of 3 follow as images.",
        "image",
        "image",
    ]


def test_without_pages_each_pdf_becomes_its_text(make_pdf):
    adapted = _pdf.adapt(
        REF, (make_pdf(2), "Versus", make_pdf(2)), with_pages=False
    )
    assert shape(adapted) == ["text", "Versus", "text"]


def test_a_pdf_with_blank_text_sends_only_its_pages(make_pdf):
    adapted = _pdf.adapt(REF, (make_pdf(2, text=""),), with_pages=True)
    assert shape(adapted) == [
        "PDF pages 1-2 of 2 follow as images.",
        "image",
        "image",
    ]


def test_short_text_is_kept_when_pypdf_finds_no_more(make_pdf):
    pytest.importorskip("pypdf")
    adapted = _pdf.adapt(REF, (make_pdf(2, text="Too short."),), with_pages=True)
    assert shape(adapted) == [
        "text",
        "PDF pages 1-2 of 2 follow as images.",
        "image",
        "image",
    ]
    assert "Too short." in adapted[0]


def test_short_text_falls_back_to_pypdf(make_pdf, monkeypatch):
    pytest.importorskip("pypdf")
    import pymupdf

    monkeypatch.setattr(pymupdf.Page, "get_text", lambda self, *a, **k: "Too short.")
    adapted = _pdf.adapt(REF, (make_pdf(1),), with_pages=False)
    assert len(adapted) == 1
    assert "PaperOrchestra turns research notes into papers." in adapted[0]


def test_pypdf_reads_the_text_when_pymupdf_cannot_open_the_pdf(
    make_pdf, monkeypatch, capsys
):
    pytest.importorskip("pypdf")
    import pymupdf

    pdf = make_pdf(1)

    def refuse(*args, **kwargs):
        raise RuntimeError("pymupdf cannot open this")

    monkeypatch.setattr(pymupdf, "open", refuse)
    adapted = _pdf.adapt(REF, (pdf,), with_pages=True)
    assert len(adapted) == 1
    assert "PaperOrchestra turns research notes into papers." in adapted[0]
    assert "pymupdf cannot open this" in capsys.readouterr().out


def test_pdf_without_text_for_a_model_without_pages_is_a_capability_error(make_pdf):
    with pytest.raises(CapabilityError) as caught:
        _pdf.adapt(REF, ("Rate it.", make_pdf(1, text="")), with_pages=False)
    assert (caught.value.model, caught.value.capability) == (
        REF,
        Capability.PDF_INPUT,
    )
    assert str(caught.value) == (
        "copilot:m has no PDF input. The PDF has no extractable text, "
        "and this model gets no page images."
    )


@pytest.mark.parametrize("with_pages", [True, False])
def test_corrupt_pdf_fails_without_retries(with_pages):
    pytest.importorskip("pymupdf")
    with pytest.raises(ProviderError, match="Could not read the PDF") as caught:
        _pdf.adapt(
            REF, ("Rate it.", Pdf(b"%PDF-1.4 truncated")), with_pages=with_pages
        )
    assert caught.value.permanent is True


def test_pymupdf_runs_under_one_lock(make_pdf, monkeypatch):
    import pymupdf

    pdf = make_pdf(1)
    held = []
    real_open = pymupdf.open

    def open_and_check(*args, **kwargs):
        held.append(_pdf._pymupdf_lock.locked())
        return real_open(*args, **kwargs)

    monkeypatch.setattr(pymupdf, "open", open_and_check)
    _pdf.adapt(REF, (pdf,), with_pages=True)
    assert held == [True]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_child_forked_while_a_pdf_renders_gets_a_free_pymupdf_lock():
    read_fd, write_fd = os.pipe()
    with _pdf._pymupdf_lock:
        pid = os.fork()
        if pid == 0:
            try:
                os.close(read_fd)
                free = _pdf._pymupdf_lock.acquire(timeout=1)
                os.write(write_fd, b"free" if free else b"held")
            finally:
                os._exit(0)
    os.close(write_fd)
    with os.fdopen(read_fd) as reader:
        child_saw = reader.read()
    os.waitpid(pid, 0)
    assert child_saw == "free"

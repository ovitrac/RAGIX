"""
The PDF reader's parsing budget: one heavy page must not lose its document.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-15

pypdf 6.21.0 and later cap the parsing work per content stream
(`stream_parsing_work_maximum_count`, 2,000,000 by default) and raise past it;
earlier versions have no cap. Dense vector plots pass the default. The reader's text pass
caught the error, but its drawing walk iterated the stream outside its `try`,
so a single heavy page failed the whole document.

The reader now parses with its own budget, `PARSE_BUDGET`, set for its own calls
and restored after each one; a stream still over it is counted as
`xobject-unresolvable`, and the document goes on. A page at the real cap would
take megabytes, so the tests lower the caps instead, where pypdf has one;
before 6.21.0 the same document must read in full. CI runs these
tests on the newest pypdf and on the floor.

Opening a page's content can fail before any parsing, on every pypdf: past its
decompression limit (75 MB), or under a filter it does not know. That page is
counted the same way, and the document goes on.

SYNTHETIC inputs only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "saqqara"))

import generators as G  # noqa: E402

from ragix_kernels.saqqara.adapters import adapter_for  # noqa: E402
from ragix_kernels.saqqara.adapters import pdf as pdf_adapter  # noqa: E402

pypdf = pytest.importorskip("pypdf")
HAS_CAP = hasattr(pypdf, "overwrite_configuration") and hasattr(
    pypdf.get_configuration(), "stream_parsing_work_maximum_count")
needs_cap = pytest.mark.skipif(not HAS_CAP, reason="this pypdf has no parsing cap (before 6.21.0)")

#: Path operators on the heavy page: about 6 parsing units each, so 4,200 in all.
LINES = 700
#: A cap the heavy page exceeds and the light page does not.
LOW = 500


def _two_pages(path: Path) -> Path:
    """Page 1: one line of text, an image and many strokes. Page 2: one line of text."""
    import zlib

    width = height = 8
    image = zlib.compress(bytes(range(width * height)))
    heavy = b"".join(b"0 0 m %d %d l S\n" % (i % 500, (i * 7) % 700) for i in range(LINES))
    heavy = (b"BT /F1 12 Tf 72 760 Td (Heavy page text) Tj ET\n"
             b"q 100 0 0 100 72 600 cm /Im1 Do Q\n" + heavy)
    light = b"BT /F1 12 Tf 72 760 Td (Light page text) Tj ET\n"
    font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
         b"/Resources << /Font << /F1 7 0 R >> /XObject << /Im1 8 0 R >> >> /Contents 5 0 R >>"),
        (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
         b"/Resources << /Font << /F1 7 0 R >> >> /Contents 6 0 R >>"),
        G._pdf_stream(heavy),
        G._pdf_stream(light),
        font,
        G._pdf_stream(image, extra=(
            f" /Type /XObject /Subtype /Image /Width {width} /Height {height}"
            " /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode")),
    ]
    path.write_bytes(G._pdf_assemble(objects))
    return path


def _read(path: Path):
    adapter = adapter_for(path)
    adapter.skips.clear()
    records = list(adapter.read(path))
    pages = {r.locator.page: r.facts for r in records if r.kind == "page"}
    drawings = [r for r in records if r.kind == "drawing"]
    return records, pages, drawings, dict(adapter.skips)


def test_both_pages_read_in_full_under_the_default_caps(tmp_path):
    _, pages, drawings, skips = _read(_two_pages(tmp_path / "two.pdf"))
    assert pages[1]["has_text"] and pages[2]["has_text"]
    assert not pages[1]["needs_ocr"]
    assert len(drawings) == LINES, "every stroke of the heavy page is read"
    assert "xobject-unresolvable" not in skips


@needs_cap
def test_the_reader_parses_past_a_low_pypdf_cap_and_restores_it(tmp_path):
    """The caller's cap is below the heavy page; the reader's budget is not."""
    path = _two_pages(tmp_path / "two.pdf")
    previous = pypdf.get_configuration()
    pypdf.overwrite_configuration(stream_parsing_work_maximum_count=LOW)
    try:
        _, pages, drawings, skips = _read(path)
        assert pypdf.get_configuration().stream_parsing_work_maximum_count == LOW, (
            "the reader puts the caller's configuration back")
    finally:
        pypdf.overwrite_configuration(configuration=previous)
    assert pages[1]["has_text"] and not pages[1]["needs_ocr"]
    assert len(drawings) == LINES
    assert "xobject-unresolvable" not in skips


@needs_cap
def test_a_stream_over_the_readers_budget_is_counted_and_the_document_goes_on(
        tmp_path, monkeypatch):
    """Over both caps, the heavy page is one unreadable stream, not a lost document."""
    path = _two_pages(tmp_path / "two.pdf")
    monkeypatch.setattr(pdf_adapter, "PARSE_BUDGET", LOW)
    previous = pypdf.get_configuration()
    pypdf.overwrite_configuration(stream_parsing_work_maximum_count=LOW)
    try:
        records, pages, drawings, skips = _read(path)
    finally:
        pypdf.overwrite_configuration(configuration=previous)
    assert set(pages) == {1, 2}, "both pages are reported"
    assert pages[2]["has_text"] and not pages[2]["needs_ocr"], "the light page reads in full"
    assert skips.get("xobject-unresolvable", 0) >= 1, "the heavy stream is counted"
    assert not drawings, "nothing is reported from a stream that was not read"
    assert pages[1]["needs_ocr"] and not pages[1]["has_text"], "the heavy page reads without text"


@pytest.mark.parametrize("kind", ["past-the-output-limit", "unknown-filter"])
def test_a_page_whose_content_cannot_be_opened_is_counted_and_the_document_goes_on(
        tmp_path, kind):
    """`get_contents` decompresses, so it can refuse a page before any parsing starts."""
    import zlib

    if kind == "past-the-output-limit":       # 76 MB of blanks, about 75 kB in the file
        bad = G._pdf_stream(zlib.compress(b" " * 76_000_000), extra=" /Filter /FlateDecode")
    else:
        bad = G._pdf_stream(b"abc", extra=" /Filter /NoSuchDecode")
    page = (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << /Font << /F1 7 0 R >> >> /Contents %d 0 R >>")
    path = tmp_path / "bad.pdf"
    path.write_bytes(G._pdf_assemble([
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        page % 5, page % 6, bad,
        G._pdf_stream(b"BT /F1 12 Tf 72 760 Td (Light page text) Tj ET\n"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]))
    records, pages, drawings, skips = _read(path)
    assert set(pages) == {1, 2}, "both pages are reported"
    assert pages[1]["needs_ocr"] and not pages[1]["has_text"]
    assert pages[2]["has_text"] and not pages[2]["needs_ocr"], "the light page reads in full"
    assert skips.get("xobject-unresolvable") == 1, "the page's stream is counted once"
    assert not drawings


def test_the_budget_is_declared_above_pypdfs_default():
    assert pdf_adapter.PARSE_BUDGET == 20_000_000
    if HAS_CAP:
        default = type(pypdf.get_configuration())().stream_parsing_work_maximum_count
        assert pdf_adapter.PARSE_BUDGET >= 10 * default

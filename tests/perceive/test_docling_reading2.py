"""
perceive_docling — reading2/1: Tesseract with ocr-direct/1's argv, on the display-l raster.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

S1 draft §3.5, FREEZE_S1 §1, INTERFACES GC1-GC3, GC41 (6); P-S1.15. Synthetic pages only: invented
sentences in a standard PDF font. Tesseract tests run when the system ``tesseract`` and its
``eng``, ``fra`` and ``osd`` data exist.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "saqqara"))

from generators import _pdf_assemble, _pdf_escape, _pdf_stream  # noqa: E402

from ragix_kernels.perceive import manifest as M  # noqa: E402
from ragix_kernels.perceive import reading2 as R  # noqa: E402
from ragix_kernels.perceive.orientation import TesseractRun  # noqa: E402

KNOWN_READING2_ARGV_SHA = "e6d37b1d67190f366932d784200791f08edb277502bea41ebb5409654fbf3df7"
SHA = "0" * 64


def _has_tesseract() -> bool:
    if shutil.which("tesseract") is None:
        return False
    langs = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True).stdout.split()
    return {"eng", "fra", "osd"} <= set(langs)


requires_tesseract = pytest.mark.skipif(not _has_tesseract(),
                                        reason="system tesseract with eng, fra and osd absent")

LINES = ["Synthetic report for the perception stage, page one.",
         "Reference SYN-2026-0042 issued on 8 December 2026 for testing.",
         "Le rapport synthetique decrit une page de test sans contenu reel.",
         "Totals: 1234 units, 56 items, 7 pallets, 89 boxes, 0 errors."]


def text_pdf(rotate: int = 0) -> bytes:
    ops = (b"BT /F1 12 Tf 72 760 Td 16 TL\n"
           + b"".join(b"(" + _pdf_escape(line) + b") Tj T*\n" for line in LINES) + b"ET\n")
    page = (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.2 841.92] "
            + (f"/Rotate {rotate} ".encode() if rotate else b"")
            + b"/Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>")
    return _pdf_assemble([b"<< /Type /Catalog /Pages 2 0 R >>",
                          b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
                          b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
                          page, _pdf_stream(ops)])


def rendered(rotate: int = 0):
    """(tagged PNG, display-l record, the manifest's page entry) for one synthetic page."""
    pdfium = pytest.importorskip("pypdfium2")
    from ragix_kernels.perceive import raster

    page = pdfium.PdfDocument(text_pdf(rotate))[0]
    r = raster.render_page(page, "display-l")
    width, height = page.get_size()
    entry = {"page": 1, "width_pt": width, "height_pt": height, "rotation_applied": rotate}
    return raster.png_bytes(r.image), dict(r.record), entry


RECORD = {"role": "display-l", "renderer": "pypdfium2", "renderer_version": "5.15.2",
          "pdfium": "159.0.8149.0@sourcebuild-toolchained", "raster_dpi": 300, "mode": "L",
          "frame": "display", "crop": "cropbox", "width_px": 2481, "height_px": 3508,
          "pixel_sha256": SHA}
PAGE = {"page": 1, "width_pt": 595.2, "height_pt": 841.92, "rotation_applied": 0}
ORIENTATION = {"schema": "orientation/1", "content_rotation": 0, "confidence": 17.3,
               "argv_sha256": M.argv_sha256(M.ORIENTATION_ARGV), "status": "ok"}
TSV = ("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
       "1\t1\t0\t0\t0\t0\t0\t0\t2481\t3508\t-1\t\n"
       "4\t1\t1\t1\t1\t0\t10\t20\t300\t40\t-1\t\n"
       "5\t1\t1\t1\t1\t1\t10\t20\t100\t40\t96.5\tSYN-2026-0042\n"
       "5\t1\t1\t1\t1\t2\t120\t22\t50\t38\t91.0\tissued\n")


def _fake(returncode=0, stdout=TSV.encode(), stderr=""):
    return lambda argv, png: TesseractRun(returncode, stdout, stderr)


def _head(**raster):
    return R.header(engine_version="5.3.4", tessdata={"osd": SHA, "fra": SHA, "eng": SHA},
                    raster={**RECORD, **raster})


# ------------------------------------------------------------------ the header (GC1-GC3)

def test_the_header_is_ocr_direct_verbatim():
    head = _head()
    assert head["argv"] == ["tesseract", "<png>", "stdout", "--dpi", "300", "-l", "fra+eng", "--psm", "1", "tsv"]
    assert head["argv_sha256"] == KNOWN_READING2_ARGV_SHA
    assert (head["schema"], head["engine"], head["psm"]) == ("reading2/1", "tesseract", 1)
    assert head["langs"] == ["fra", "eng"], "argv order, not the manifest's sorted set"
    assert head["env"] == {"OMP_THREAD_LIMIT": "1", "TESSDATA_PREFIX": None}
    assert head["raster"] == {k: RECORD[k] for k in R.RASTER_KEYS}
    assert list(head["tessdata"]) == ["eng", "fra", "osd"]


def test_gc3_options_sha256_covers_the_top_level_but_the_source_and_pages():
    head = _head()
    body = {k: v for k, v in head.items() if k != "options_sha256"}
    assert head["options_sha256"] == M.sha256_hex(M.canonical_json(body))
    a = R.document("1" * 64, head, [])
    b = R.document("2" * 64, head, [{"page": 1}])
    assert a["options_sha256"] == b["options_sha256"]
    assert _head(pdfium="153.0.7999.0")["options_sha256"] != head["options_sha256"], \
        "a different pdfium build is a different configuration (F4)"


def test_the_header_reads_display_l_only():
    with pytest.raises(ValueError):
        _head(role="display-rgb", mode="RGB")


# ------------------------------------------------------------------ pages, without Tesseract

def test_a_read_page():
    entry = R.read_page(b"png", page=PAGE, record=RECORD, orientation=ORIENTATION, run=_fake())
    assert list(entry) == ["page", "status", "tsv_sha256", "frame", "orientation_ref", "words"]
    assert entry["status"] == "read" and entry["tsv_sha256"] == M.sha256_hex(TSV.encode())
    assert entry["frame"] == {"origin": "top-left", "unit": "px", "raster_dpi": 300,
                              "width_px": 2481, "height_px": 3508, "width_pt": 595.2,
                              "height_pt": 841.92, "rotation_applied": 0, "pixel_sha256": SHA}
    assert entry["orientation_ref"] == {"argv_sha256": ORIENTATION["argv_sha256"],
                                        "content_rotation": 0, "status": "ok"}
    assert entry["words"] == [
        {"block": 1, "par": 1, "line": 1, "word": 1, "text": "SYN-2026-0042", "conf": 96.5,
         "bbox": [10, 20, 110, 60]},
        {"block": 1, "par": 1, "line": 1, "word": 2, "text": "issued", "conf": 91.0,
         "bbox": [120, 22, 170, 60]}]


@pytest.mark.parametrize("stderr", ["Estimating resolution as 443", "Invalid resolution 0 dpi"])
def test_a_guessed_resolution_refuses_the_page(stderr):
    entry = R.read_page(b"png", page=PAGE, record=RECORD, orientation=ORIENTATION,
                        run=_fake(stderr=stderr))
    assert (entry["status"], entry["reason"], entry["words"], entry["tsv_sha256"]) == \
        ("refused", "resolution-guessed", [], None)


@pytest.mark.parametrize("fake", [_fake(returncode=1), _fake(returncode=None),
                                  _fake(stdout=b"not a tsv"), _fake(stdout=b"\xff\xfe")])
def test_a_tesseract_error_fails_the_page(fake):
    entry = R.read_page(b"png", page=PAGE, record=RECORD, orientation=ORIENTATION, run=fake)
    assert (entry["status"], entry["reason"], entry["words"]) == ("failed", "tesseract-error", [])


def test_refused_and_failed_pages_are_events():
    refused = R.read_page(b"", page=PAGE, record=RECORD, orientation=ORIENTATION,
                          run=_fake(stderr="Estimating resolution"))
    failed = R.read_page(b"", page=dict(PAGE, page=2), record=RECORD, orientation=ORIENTATION,
                         run=_fake(returncode=1))
    read = R.read_page(b"", page=dict(PAGE, page=3), record=RECORD, orientation=ORIENTATION, run=_fake())
    assert M.events([], [refused, failed, read])["reading2-page-refused"] == 2


def test_the_frame_is_the_display_l_raster():
    with pytest.raises(ValueError):
        R.frame(PAGE, dict(RECORD, role="display-rgb"))


def test_the_sidecar_is_canonical_and_strict():
    doc = R.document(SHA, _head(), [R.read_page(b"", page=PAGE, record=RECORD,
                                                orientation=ORIENTATION, run=_fake())])
    data = R.document_bytes(doc)
    assert data == M.canonical_json(json.loads(data)).encode("utf-8")
    doc["pages"][0]["words"][0]["conf"] = math.nan
    with pytest.raises(ValueError):
        R.document_bytes(doc)


# ------------------------------------------------------------------ with Tesseract (P-S1.15)

@requires_tesseract
def test_a_synthetic_page_is_read_in_the_raster_frame():
    png, record, page = rendered()
    entry = R.read_page(png, page=page, record=record, orientation=ORIENTATION)
    assert entry["status"] == "read"
    assert "SYN-2026-0042" in {w["text"] for w in entry["words"]}
    for word in entry["words"]:
        left, top, right, bottom = word["bbox"]
        assert 0 <= left < right <= record["width_px"] and 0 <= top < bottom <= record["height_px"]


@requires_tesseract
def test_a_rotated_page_keeps_the_display_frame():
    png, record, page = rendered(90)
    entry = R.read_page(png, page=page, record=record, orientation=ORIENTATION)
    assert entry["frame"]["rotation_applied"] == 90
    assert (entry["frame"]["width_px"], entry["frame"]["height_px"]) == (record["width_px"], record["height_px"])
    assert record["width_px"] > record["height_px"]
    assert all(w["bbox"][2] <= record["width_px"] and w["bbox"][3] <= record["height_px"]
               for w in entry["words"])


@requires_tesseract
def test_two_readings_give_the_same_bytes():
    png, record, page = rendered()
    a = R.read_page(png, page=page, record=record, orientation=ORIENTATION)
    b = R.read_page(png, page=page, record=record, orientation=ORIENTATION)
    assert a["tsv_sha256"] == b["tsv_sha256"]
    assert M.canonical_json(a) == M.canonical_json(b)


# ------------------------------------------------------------------ the word-order direction (GC41 (6))


def _word(x, y, *, block=1, par=1, line=1, word=1, w=60, h=20):
    """A word whose box has its centre at (x, y), px, top-left origin."""
    return {"block": block, "par": par, "line": line, "word": word, "text": "w", "conf": 90.0,
            "bbox": [x - w / 2, y - h / 2, x + w / 2, y + h / 2]}


def _line(points, **key):
    return [_word(x, y, word=i, **key) for i, (x, y) in enumerate(points, start=1)]


@pytest.mark.parametrize("points, expected", [
    ([(100, 500), (200, 500), (300, 500)], 0),     # left to right: upright
    ([(300, 500), (200, 500), (100, 500)], 180),   # right to left: upside down
    ([(500, 100), (500, 200), (500, 300)], 270),   # downwards: the clockwise turn that makes it upright
    ([(500, 300), (500, 200), (500, 100)], 90),    # upwards
])
def test_word_order_gives_the_four_turns(points, expected):
    assert R.word_order_rotation(_line(points)) == expected


def test_word_order_reads_the_word_number_not_the_list_order():
    words = _line([(100, 500), (200, 500), (300, 500)])
    assert R.word_order_rotation(list(reversed(words))) == 0


def test_word_order_with_no_line_of_two_words_is_none():
    assert R.word_order_rotation([]) is None
    assert R.word_order_rotation([_word(100, 100, line=1), _word(400, 100, line=2), _word(700, 100, line=3)]) is None


def test_word_order_keys_a_line_by_block_par_and_line():
    # Line 1 of block 1 and line 1 of block 2: one word each, so no direction. Keyed by line alone,
    # the two would make one line, running downwards.
    words = [_word(100, 100, block=1), _word(100, 900, block=2)]
    assert R.word_order_rotation(words) is None


def test_word_order_sums_the_lines():
    words = (_line([(100, 100), (500, 100)], line=1)            # +400 in x
             + _line([(100, 200), (100, 300)], line=2)          # +100 in y
             + _line([(500, 400), (400, 400)], line=3))         # −100 in x
    assert R.word_order_rotation(words) == 0                    # (300, 100): x dominates


@pytest.mark.parametrize("second", [(100, 400), (100, -200)])
def test_word_order_tie_is_none(second):
    # |sx| = |sy| ≠ 0: no dominant axis.
    words = _line([(100, 100), (400, 100)], line=1) + _line([(100, 100), second], line=2)
    assert R.word_order_rotation(words) is None


@requires_tesseract
@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_word_order_on_a_rendered_page_undoes_its_rotate(rotate):
    png, record, page = rendered(rotate)
    entry = R.read_page(png, page=page, record=record, orientation=ORIENTATION)
    assert entry["status"] == "read"
    assert R.word_order_rotation(entry["words"]) == (360 - rotate) % 360

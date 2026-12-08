"""
perceive_docling — orientation/1: one Tesseract OSD per page, on the tagged display-l raster.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

S1 draft §3.7, FREEZE_S1 §1, INTERFACES GC1, GC2; P-S1.21. Synthetic pages only: invented
sentences in a standard PDF font, rendered by ``raster.render_page`` as the runner renders them.
Tesseract tests run when the system ``tesseract`` and its ``eng``, ``fra`` and ``osd`` data exist.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "saqqara"))

from generators import _pdf_assemble, _pdf_escape, _pdf_stream  # noqa: E402

from ragix_kernels.perceive import orientation as O  # noqa: E402
from ragix_kernels.perceive.orientation import (  # noqa: E402
    TesseractRun,
    concrete_argv,
    orientation_ref,
    parse_osd,
    read_orientation,
    tesseract_env,
)

KNOWN_ORIENTATION_ARGV_SHA = "986f71c913e291941888f542be7605166a5963489240317b5adc1c65c982e503"


def _has_tesseract() -> bool:
    if shutil.which("tesseract") is None:
        return False
    langs = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True).stdout.split()
    return {"eng", "fra", "osd"} <= set(langs)


requires_tesseract = pytest.mark.skipif(not _has_tesseract(),
                                        reason="system tesseract with eng, fra and osd absent")

LINES = ["Synthetic report for the perception stage, page one.",
         "The quick brown fox jumps over the lazy dog near the river.",
         "Le rapport synthetique decrit une page de test sans contenu reel.",
         "Reference SYN-2026-0042 issued on 8 December 2026 for testing.",
         "Each line carries enough letters for orientation detection.",
         "Sphinx of black quartz, judge my vow; pack my box with jugs.",
         "Une deuxieme phrase en francais pour la lecture directe.",
         "Totals: 1234 units, 56 items, 7 pallets, 89 boxes, 0 errors."] * 3


def text_pdf(rotate: int = 0, text: bool = True) -> bytes:
    """One A4 page of upright text in user space, with an optional /Rotate."""
    ops = (b"BT /F1 12 Tf 72 760 Td 16 TL\n"
           + b"".join(b"(" + _pdf_escape(line) + b") Tj T*\n" for line in LINES) + b"ET\n") if text else b""
    page = (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.2 841.92] "
            + (f"/Rotate {rotate} ".encode() if rotate else b"")
            + b"/Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>")
    return _pdf_assemble([b"<< /Type /Catalog /Pages 2 0 R >>",
                          b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
                          b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
                          page, _pdf_stream(ops)])


def display_l(pdf: bytes):
    pdfium = pytest.importorskip("pypdfium2")
    from ragix_kernels.perceive import raster

    return raster.render_page(pdfium.PdfDocument(pdf)[0], "display-l")


def tagged_png(image) -> bytes:
    from ragix_kernels.perceive import raster

    return raster.png_bytes(image)


def _fake(returncode=0, stdout=b"", stderr=""):
    return lambda argv, png: TesseractRun(returncode, stdout, stderr)


OSD_REPORT = (b"Page number: 0\nOrientation in degrees: 270\nRotate: 90\n"
              b"Orientation confidence: 17.32\nScript: Latin\nScript confidence: 11.67\n")


# ------------------------------------------------------------------ the record, without Tesseract

def test_an_ok_record_from_a_report():
    record = read_orientation(b"png", run=_fake(stdout=OSD_REPORT))
    assert record == {"schema": "orientation/1", "content_rotation": 90, "confidence": 17.32,
                      "tesseract": {"orientation_deg": 270, "rotate": 90, "script": "Latin",
                                    "script_confidence": 11.67},
                      "argv_sha256": KNOWN_ORIENTATION_ARGV_SHA, "status": "ok"}


@pytest.mark.parametrize("stderr", ["Estimating resolution as 443",
                                    "Warning. Invalid resolution 0 dpi. Using 70 instead."])
def test_a_guessed_resolution_refuses_whatever_it_gave(stderr):
    record = read_orientation(b"png", run=_fake(stdout=OSD_REPORT, stderr=stderr))
    assert record["status"] == "refused"
    assert record["content_rotation"] is None and record["confidence"] is None
    assert set(record["tesseract"].values()) == {None}


@pytest.mark.parametrize("fake", [
    _fake(returncode=1, stderr="Too few characters. Skipping this page"),
    _fake(returncode=None, stderr="timed out after 120 s"),
    _fake(stdout=b"Page number: 0\nRotate: 90\n"),
    _fake(stdout=OSD_REPORT.replace(b"Rotate: 90", b"Rotate: 45")),
])
def test_errors_and_unreadable_reports_fail(fake):
    record = read_orientation(b"png", run=fake)
    assert record["status"] == "failed" and record["content_rotation"] is None


def test_parse_osd_needs_all_five_fields():
    assert parse_osd(OSD_REPORT.decode())["orientation_confidence"] == 17.32
    with pytest.raises(ValueError):
        parse_osd("Rotate: 90\n")


def test_orientation_ref_copies_three_fields():
    record = read_orientation(b"png", run=_fake(stdout=OSD_REPORT))
    assert orientation_ref(record) == {"argv_sha256": KNOWN_ORIENTATION_ARGV_SHA,
                                       "content_rotation": 90, "status": "ok"}


def test_gc2_the_tesseract_environment():
    env = tesseract_env({"PATH": "/bin", "TESSDATA_PREFIX": "/elsewhere", "OMP_THREAD_LIMIT": "8"})
    assert env == {"PATH": "/bin", "OMP_THREAD_LIMIT": "1"}
    assert O.TESSERACT_ENV == {"OMP_THREAD_LIMIT": "1", "TESSDATA_PREFIX": None}


def test_the_environment_is_set_on_the_subprocess_only(monkeypatch):
    monkeypatch.setenv("OMP_THREAD_LIMIT", "4")
    tesseract_env()
    assert os.environ["OMP_THREAD_LIMIT"] == "4"


def test_concrete_argv_resolves_the_two_literals_only():
    assert concrete_argv(O.ORIENTATION_ARGV, "/opt/tesseract", "/w/p.png") == \
        ["/opt/tesseract", "/w/p.png", "stdout", "--dpi", "300", "--psm", "0", "-l", "osd"]
    with pytest.raises(ValueError):
        concrete_argv(["tesseract", "x.png"], "tesseract", "/w/p.png")


def test_importing_the_readings_loads_nothing_heavy():
    probe = ("import json, sys\n"
             "import ragix_kernels.perceive.orientation, ragix_kernels.perceive.reading2\n"
             "heavy = ('docling', 'torch', 'cv2', 'PIL', 'pypdfium2')\n"
             "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in heavy)))")
    done = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == []


# ------------------------------------------------------------------ with Tesseract (P-S1.21)

@requires_tesseract
def test_an_upright_page_reads_zero():
    record = read_orientation(tagged_png(display_l(text_pdf()).image))
    assert record["status"] == "ok" and record["content_rotation"] == 0
    assert record["tesseract"]["script"] == "Latin"
    assert isinstance(record["confidence"], float)


@requires_tesseract
@pytest.mark.parametrize("ccw", [90, 180, 270])
def test_content_rotation_is_the_clockwise_turn_that_rights_the_text(ccw):
    """Content turned counter-clockwise by ``ccw`` is righted by a clockwise turn of ``ccw``."""
    image = display_l(text_pdf()).image.rotate(ccw, expand=True)
    record = read_orientation(tagged_png(image))
    assert (record["status"], record["content_rotation"]) == ("ok", ccw)


@requires_tesseract
@pytest.mark.parametrize("rotate", [90, 180, 270])
def test_osd_sees_the_display_frame(rotate):
    """Upright text under /Rotate r is displayed turned clockwise by r: (360 - r) rights it."""
    record = read_orientation(tagged_png(display_l(text_pdf(rotate)).image))
    assert (record["status"], record["content_rotation"]) == ("ok", (360 - rotate) % 360)


@requires_tesseract
def test_an_untagged_png_is_refused():
    """In --psm 0 Tesseract ignores --dpi and reads the tag: untagged, it guesses."""
    buffer = io.BytesIO()
    display_l(text_pdf()).image.save(buffer, format="PNG")
    assert read_orientation(buffer.getvalue())["status"] == "refused"


@requires_tesseract
def test_a_blank_page_fails():
    assert read_orientation(tagged_png(display_l(text_pdf(text=False)).image))["status"] == "failed"


@requires_tesseract
def test_two_readings_give_the_same_bytes():
    png = tagged_png(display_l(text_pdf(90)).image)
    a, b = read_orientation(png), read_orientation(png)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


@requires_tesseract
def test_version_and_traineddata_are_read_not_assumed():
    assert re.fullmatch(r"\d+\.\d+\.\d+", O.tesseract_version() or "")
    hashes = O.tessdata_sha256(["osd", "fra", "eng", "xx_absent"])
    assert list(hashes) == ["eng", "fra", "osd", "xx_absent"]
    assert all(re.fullmatch(r"[0-9a-f]{64}", hashes[k]) for k in ("eng", "fra", "osd"))
    assert hashes["xx_absent"] is None

"""
perceive_docling — frames: the displayed frame on /Rotate 90, 180, 270 and on a CropBox inset.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

S1 draft §3.3, §5, FREEZE_S1 §1; P-S1.11 (size part), P-S1.12, P-S1.23. The item-residual
criterion of P-S1.11 (F7) is measured at G2 on S4's set, not here. Live tests need the scan
environment (``RAGIX_SCAN_PYTHON``, ``RAGIX_SCAN_MODELS``). Synthetic documents only.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "saqqara"))

from generators import _pdf_assemble, _pdf_escape, _pdf_stream  # noqa: E402

from ragix_kernels.perceive import manifest as M  # noqa: E402
from ragix_kernels.perceive.raster import FRAME_TOL_PT  # noqa: E402

# ------------------------------------------------------------------ live-run support (S1's own)

SCAN_PYTHON = os.environ.get("RAGIX_SCAN_PYTHON")
SCAN_MODELS = os.environ.get("RAGIX_SCAN_MODELS")
requires_scan_env = pytest.mark.skipif(not (SCAN_PYTHON and SCAN_MODELS),
                                       reason="RAGIX_SCAN_PYTHON and RAGIX_SCAN_MODELS name no scan environment")
RUNNER = ROOT / "ragix_kernels" / "perceive" / "runner.py"
LINES = ["Synthetic report for the perception stage, page one.",
         "The quick brown fox jumps over the lazy dog.",
         "Reference SYN-2026-0042 issued on 8 December 2026.",
         "Le rapport synthetique decrit une page de test.",
         "Totals: 1234 units, 56 items, 7 pallets, 89 boxes."] * 4
A4 = (595.2, 841.92)
OPTIONS = {"ocr": {"langs": ["fra", "eng"]}}


def _text_ops() -> bytes:
    return (b"BT /F1 12 Tf 72 760 Td 16 TL\n"
            + b"".join(b"(" + _pdf_escape(line) + b") Tj T*\n" for line in LINES) + b"ET\n")


def text_pdf(rotations=(0,), cropbox=None) -> bytes:
    """Upright text in user space, one page per /Rotate value, an optional CropBox on each."""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", None,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", _pdf_stream(_text_ops())]
    kids = []
    for rotate in rotations:
        crop = f"/CropBox [{' '.join(str(v) for v in cropbox)}] " if cropbox else ""
        turn = f"/Rotate {rotate} " if rotate else ""
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {A4[0]} {A4[1]}] {crop}{turn}"
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>".encode())
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()
    return _pdf_assemble(objs)


def scanned_pdf(pages=((0, 0),)) -> bytes:
    """Image-only pages: the text page rendered grey at 200 dpi, turned counter-clockwise by
    ``ccw``, filling a page with an optional /Rotate. Each page is ``(ccw, rotate)``."""
    pdfium = pytest.importorskip("pypdfium2")
    upright = pdfium.PdfDocument(text_pdf())[0].render(scale=200 / 72, grayscale=True).to_pil().convert("L")
    objs, kids = [b"<< /Type /Catalog /Pages 2 0 R >>", None], []
    for ccw, rotate in pages:
        image = upright.rotate(ccw, expand=True) if ccw else upright
        w, h = image.size
        pw, ph = A4 if h >= w else (A4[1], A4[0])
        n = len(objs) + 1
        turn = f"/Rotate {rotate} " if rotate else ""
        objs += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw} {ph}] {turn}"
                 f"/Resources << /XObject << /Im1 {n + 2} 0 R >> >> /Contents {n + 1} 0 R >>".encode(),
                 _pdf_stream(f"q {pw} 0 0 {ph} 0 0 cm /Im1 Do Q".encode()),
                 _pdf_stream(zlib.compress(image.tobytes()),
                             f" /Type /XObject /Subtype /Image /Width {w} /Height {h} "
                             f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode")]
        kids.append(f"{n} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()
    return _pdf_assemble(objs)


def place(folder: Path, data: bytes) -> dict:
    """The kernel's copy: ``<sha256>.pdf`` in ``folder``, and its document entry."""
    sha = hashlib.sha256(data).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{sha}.pdf").write_bytes(data)
    return {"source_sha256": sha, "path": str(folder / f"{sha}.pdf"), "out_dir": str(folder / "out" / sha)}


def run_runner(work: Path, documents, *, config=None, models=None, cmd="tesseract", retain=False,
               timeout=900):
    """Start the runner as the kernel does (scan interpreter, -I, by path); return its replies."""
    request = M.runner_request(options=M.resolve_options(config or OPTIONS),
                               models_path=models or SCAN_MODELS, private_root=str(work / "private"),
                               documents=documents, tesseract_cmd=cmd, retain_rasters=retain)
    done = subprocess.run([SCAN_PYTHON, "-I", str(RUNNER)], input=json.dumps(request), text=True,
                          capture_output=True, timeout=timeout, cwd=work)
    assert done.returncode == 0, done.stderr[-2000:]
    replies = M.runner_replies(done.stdout)
    assert [r["source_sha256"] for r in replies] == [d["source_sha256"] for d in documents]
    return replies



CROP = (36.0, 18.0, 559.2, 800.0)  # an asymmetric inset


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    work = tmp_path_factory.mktemp("frames")
    rotated = place(work / "in", text_pdf((0, 90, 180, 270)))
    inset = place(work / "in", text_pdf((0, 90), cropbox=CROP))
    replies = run_runner(work, [rotated, inset])
    out = {}
    for document, reply in zip((rotated, inset), replies):
        reading2 = next(f for f in reply["files"] if f["role"] == "reading2")
        out[document["source_sha256"]] = (reply["core"], json.loads(
            (Path(document["out_dir"]) / reading2["name"]).read_text(encoding="utf-8")))
    return [out[rotated["source_sha256"]], out[inset["source_sha256"]]]


def _displayed(box, rotate):
    width, height = box[2] - box[0], box[3] - box[1]
    return (height, width) if rotate in (90, 270) else (width, height)


@requires_scan_env
def test_p_s1_12_rotation_applied_is_the_pages_rotate(frames):
    (core, reading2), (inset, inset_r2) = frames
    assert [p["rotate"] for p in core["pages"]] == [0, 90, 180, 270]
    for manifest_pages, r2 in ((core["pages"], reading2), (inset["pages"], inset_r2)):
        for page, r2_page in zip(manifest_pages, r2["pages"]):
            assert page["rotation_applied"] == page["rotate"] == r2_page["frame"]["rotation_applied"]


@requires_scan_env
def test_p_s1_23_the_page_size_is_the_displayed_size_and_doclings(frames):
    for core, _ in frames:
        for page in core["pages"]:
            expected = _displayed(page["page_box_rect"], page["rotate"])
            assert (page["width_pt"], page["height_pt"]) == pytest.approx(expected, abs=1e-9)
            assert abs(page["size_pt"][0] - page["width_pt"]) <= FRAME_TOL_PT
            assert abs(page["size_pt"][1] - page["height_pt"]) <= FRAME_TOL_PT


@requires_scan_env
def test_the_crop_box_defines_the_frame(frames):
    _, (inset, _) = frames[0], frames[1]
    for page in inset["pages"]:
        assert page["page_box"] == "crop"
        assert page["page_box_rect"] == list(CROP) and page["mediabox"] == [0.0, 0.0, 595.2, 841.92]


@requires_scan_env
def test_both_rasters_share_the_display_frame(frames):
    for core, reading2 in frames:
        for page, r2_page in zip(core["pages"], reading2["pages"]):
            rgb, grey = page["rasters"]
            assert (rgb["role"], grey["role"]) == ("display-rgb", "display-l")
            assert (rgb["width_px"], rgb["height_px"]) == (grey["width_px"], grey["height_px"])
            assert 0 <= rgb["width_px"] - page["width_pt"] * 300 / 72 <= 1
            assert 0 <= rgb["height_px"] - page["height_pt"] * 300 / 72 <= 1
            assert r2_page["frame"]["pixel_sha256"] == grey["pixel_sha256"]
            assert (r2_page["frame"]["width_pt"], r2_page["frame"]["height_pt"]) == (page["width_pt"], page["height_pt"])

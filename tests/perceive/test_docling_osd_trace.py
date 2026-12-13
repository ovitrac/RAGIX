"""
perceive_docling — the OSD trace: per page, per region, with boxes; and it fails closed.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

S1 draft §3.3, §4.4, FREEZE_S1 §1, INTERFACES GC7, GC41 (10); P-S1.5, P-S1.13, P-S1.14; G3 F1 (the
region's image size follows docling-parse's crop). The trace's
bookkeeping is tested on its own state; the live tests need the scan environment
(``RAGIX_SCAN_PYTHON``, ``RAGIX_SCAN_MODELS``). Synthetic documents only.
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
from ragix_kernels.perceive import osd_trace as T  # noqa: E402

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



# ------------------------------------------------------------------ preconditions and bookkeeping

def test_the_pins_are_checked_first():
    with pytest.raises(T.TraceUnavailable, match="docling-slim"):
        T.check_preconditions({"docling-slim": "2.151.0", "docling-core": "2.107.1", "docling-parse": "7.26.0"})
    with pytest.raises(T.TraceUnavailable, match="docling-core"):
        T.check_preconditions({"docling-slim": "2.150.1", "docling-core": None, "docling-parse": "7.26.0"})


A4 = (595.28, 841.89)  # S4's generator pages
F1 = (595.2, 841.68)  # page × 3 just above an integer on the height: ceil canvas 2526 px (G3, F1)
F1B = (595.2, 841.44)  # S17's second size: 2524.32 → ceil canvas 2525 px, flip at y ≈ 618.7 pt


def _state(calls=((0, [15, 30], "ok"),), regions=([0.0, 0.0, 5.0, 10.0],), commands=None, origin="TOPLEFT",
           page_size=A4):
    trace = T.Trace()
    trace.pages[1] = {"regions": [{"box": list(b), "origin": origin} for b in regions], "scale": 3.0,
                      "calls": [], "region_failed": 0}
    if page_size is not None:
        trace.pages[1]["page_size"] = list(page_size)
    for call, image_px, status in calls:
        record = {"page_no": 1, "call": call, "image_px": image_px, "status": status}
        if status == "ok":
            record.update(content_rotation=90, confidence=2.5)
        trace.pages[1]["calls"].append(record)
    trace.osd_commands = len(calls) if commands is None else commands
    return trace


def test_a_consistent_trace_passes_and_gives_the_calls():
    trace = _state(calls=((0, [15, 30], "ok"), (1, [6, 6], "failed")),
                   regions=([0.0, 0.0, 5.0, 10.0], [10.0, 10.0, 12.0, 12.0]))
    trace.check()
    assert trace.calls_for(1) == [
        {"region": 0, "box": [0.0, 0.0, 5.0, 10.0], "image_px": [15, 30], "status": "ok",
         "content_rotation": 90, "confidence": 2.5},
        {"region": 1, "box": [10.0, 10.0, 12.0, 12.0], "image_px": [6, 6], "status": "failed"}]
    assert trace.calls_for(2) == []


@pytest.mark.parametrize("trace,match", [
    (_state(commands=2), "logged commands"),
    (_state(calls=()), "0 OSD calls for 1 regions"),
    (_state(calls=((0, [15, 30], "ok"), (1, [15, 30], "ok"))), "2 OSD calls for 1 regions"),
    (_state(calls=((0, [16, 30], "ok"),)), "OSD saw"),
    (_state(origin="BOTTOMLEFT"), "BOTTOMLEFT"),
])
def test_p_s1_5_an_inconsistent_trace_fails_closed(trace, match):
    with pytest.raises(T.TraceUnavailable, match=match):
        trace.check()


# ------------------------------------------------------------------ the region's image size (G3, F1)

@pytest.mark.parametrize("box,page_size,sizes", [
    # a 586 × 789 pt region crossing y = 438.375 pt: ceil canvas one pixel taller than round(789 × 3)
    ((4.0, 26.0, 590.0, 815.0), F1, [(1757, 2367), (1758, 2368)]),
    # the full page, as a full-page OCR region would be
    ((0.0, 0.0, 595.2, 841.68), F1, [(1785, 2525), (1786, 2526)]),
    # S17's second size: a region crossing y ≈ 618.7 pt is one pixel taller; one above it is not
    ((4.0, 26.0, 590.0, 815.0), F1B, [(1757, 2367), (1758, 2368)]),
    ((4.0, 26.0, 590.0, 600.0), F1B, [(1757, 1722), (1758, 1722)]),
    # an A4 region of the G2 calibration run (G2_A): the ceil canvas gives the size recorded there
    ((44.0, 77.0, 547.0, 415.0), A4, [(1508, 1014), (1509, 1014)]),
    # not positive: nothing is accepted
    ((0.0, 0.0, 5.0, 10.0), (0.0, 841.68), []),
])
def test_crop_sizes_follow_docling_parse(box, page_size, sizes):
    assert T.crop_sizes(box, page_size, 3.0) == sizes


@pytest.mark.parametrize("box,page_size,image_px", [
    ((4.0, 26.0, 590.0, 815.0), F1, [1758, 2368]),
    ((0.0, 0.0, 595.2, 841.68), F1, [1786, 2526]),
    ((4.0, 26.0, 590.0, 815.0), F1B, [1758, 2368]),
    ((44.0, 77.0, 547.0, 415.0), A4, [1509, 1014]),
])
def test_g3_f1_the_size_docling_parse_crops_passes(box, page_size, image_px):
    _state(calls=((0, image_px, "ok"),), regions=(box,), page_size=page_size).check()


@pytest.mark.parametrize("box,page_size,image_px,match", [
    # round(height × scale), the former expectation: no canvas gives it with this width
    ((4.0, 26.0, 590.0, 815.0), F1, [1758, 2367], "OSD saw"),
    ((4.0, 26.0, 590.0, 815.0), F1, [1758, 2369], "OSD saw"),
    ((4.0, 26.0, 590.0, 815.0), F1B, [1758, 2369], "OSD saw"),
    # the two canvas rules are never mixed across axes
    ((0.0, 0.0, 595.2, 841.68), F1, [1786, 2525], "OSD saw"),
    ((44.0, 77.0, 547.0, 415.0), A4, [1509, 1015], "OSD saw"),
    # no page size recorded: fail closed
    ((44.0, 77.0, 547.0, 415.0), None, [1509, 1014], "OSD saw"),
])
def test_g3_f1_any_other_size_fails_closed(box, page_size, image_px, match):
    with pytest.raises(T.TraceUnavailable, match=match):
        _state(calls=((0, image_px, "ok"),), regions=(box,), page_size=page_size).check()


def test_failures_outside_a_traced_page_fail_closed():
    trace = _state()
    trace.note_region_failed()  # no current page on this thread
    with pytest.raises(T.TraceUnavailable, match="outside"):
        trace.check()


def test_ocr_failures_are_attributed_to_the_current_page():
    trace = _state()
    trace._local.page_no = 1
    trace.note_region_failed()
    trace.note_region_failed()
    trace.check()
    assert trace.region_failed(1) == 2 and trace.region_failed(3) == 0


def test_only_osd_commands_are_counted():
    trace = T.Trace()
    for message in ("command: tesseract --psm 0 -l osd /x.png stdout", "command: tesseract /x.png stdout -l fra",
                    "something --psm 0"):
        trace.note_command(message)
    assert trace.osd_commands == 1


# ------------------------------------------------------------------ live

@pytest.fixture(scope="module")
def scanned(tmp_path_factory):
    work = tmp_path_factory.mktemp("osd_trace")
    document = place(work / "in", scanned_pdf(((0, 0), (90, 0), (0, 180))))
    return run_runner(work, [document])[0]["core"]


@requires_scan_env
def test_p_s1_13_osd_per_region_with_boxes(scanned):
    assert scanned["status"] == "perceived"
    for page, angle in zip(scanned["pages"], (0, 90, 180)):
        osd = page["osd"]
        assert osd["regions"] >= 1 and osd["region_frame"] == M.OSD_REGION_FRAME
        assert osd["angles"] == {str(angle): osd["ok"]} and osd["osd_resolved"] is True
        assert page["pre_rotation"] == angle  # GC41 (10): Docling read these pages upright
        for call in osd["calls"]:
            left, top, right, bottom = call["box"]
            size = [round((right - left) * 3.0), round((bottom - top) * 3.0)]
            # Q1 (v1.0.66): the pixels as passed to Tesseract, in the copy's frame on a turned page
            assert call["image_px"] == (size[::-1] if angle in (90, 270) else size)
            assert 0 <= left < right <= page["width_pt"] and 0 <= top < bottom <= page["height_pt"]


@requires_scan_env
def test_p_s1_14_p_s1_22_regions_and_the_page_reading_agree_on_clean_scans(scanned):
    for page, angle in zip(scanned["pages"], (0, 90, 180)):
        assert page["orientation"]["content_rotation"] == angle
        agreement = page["orientation_agreement"]
        assert agreement["page"] == "agree" and agreement["disagree"] == agreement["unresolved"] == []


PROBE = """
import hashlib, importlib.util, json, os, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("perceive_runner", sys.argv[1])
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
request = json.loads(sys.stdin.read())
os.environ.update(runner.runner_environment(os.environ, request["private_root"], 4, "cpu"))
runner.make_private_dirs(request["private_root"])
guard = runner.NetworkGuard(); guard.install(); runner._load_siblings()
session = runner.Session(request, guard, 0.0); session.preflight(); assert session.refusal is None
session.build()
def convert():
    result = session.converter.convert(Path(request["documents"][0]["path"]), raises_on_error=False)
    path = Path(request["private_root"]) / "tmp" / "doc.json"
    result.document.save_as_json(path); data = path.read_bytes(); path.unlink()
    return hashlib.sha256(data).hexdigest()
traced = convert()
calls = sum(len(p["calls"]) for p in session.trace.pages.values())
session.trace.uninstall()
print(json.dumps({"traced": traced, "plain": convert(), "calls": calls}))
"""


@requires_scan_env
def test_p_s1_5_the_trace_changes_no_byte(tmp_path):
    document = place(tmp_path / "in", scanned_pdf(((0, 0), (90, 0))))
    request = M.runner_request(options=M.resolve_options(OPTIONS), models_path=SCAN_MODELS,
                               private_root=str(tmp_path / "private"), documents=[document])
    done = subprocess.run([SCAN_PYTHON, "-I", "-c", PROBE, str(RUNNER)], input=json.dumps(request),
                          text=True, capture_output=True, timeout=900, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["calls"] >= 2, "the traced conversion made OSD calls"
    assert result["traced"] == result["plain"]

"""
perceive_docling — pre-orientation: the decision, the copy, the map back to the source's frame.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-10

INTERFACES GC41 (10), named on ``G2/G2_S1_preorient_v0.1.md`` (v1.0.66, v1.0.64 (a), (b), v1.0.67).
Synthetic inputs only. The map of a ``DoclingDocument`` needs docling-core, so it is probed in the
scan environment (``RAGIX_SCAN_PYTHON``); the rest runs here.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "saqqara"))

from generators import _pdf_assemble, _pdf_stream  # noqa: E402

from ragix_kernels.perceive import manifest as M  # noqa: E402
from ragix_kernels.perceive import preorient as P  # noqa: E402

SCAN_PYTHON = os.environ.get("RAGIX_SCAN_PYTHON")
requires_scan_python = pytest.mark.skipif(not SCAN_PYTHON, reason="RAGIX_SCAN_PYTHON names no scan environment")


# ------------------------------------------------------------------ the decision (B1, v1.0.67)


def _words(direction):
    """One line of three words running in ``direction`` (the turn that makes it upright)."""
    step = {0: (100, 0), 180: (-100, 0), 270: (0, 100), 90: (0, -100)}[direction]
    return [{"block": 1, "par": 1, "line": 1, "word": i, "text": "w", "conf": 90.0,
             "bbox": [500 + i * step[0], 500 + i * step[1], 560 + i * step[0], 520 + i * step[1]]}
            for i in range(1, 4)]


def _read(direction=None, status="read"):
    return {"page": 1, "status": status, "words": _words(direction) if direction is not None else []}


def _ok(angle):
    return {"status": "ok", "content_rotation": angle, "confidence": 9.0}


@pytest.mark.parametrize("orientation, page, pre_orient, expected", [
    (_ok(90), _read(90), True, (90, "agree", 90)),
    (_ok(90), _read(270), True, (270, "disagree", 0)),           # the check withholds the angle
    (_ok(90), _read(status="refused"), True, (None, "unavailable", 90)),
    (_ok(90), None, True, (None, "unavailable", 90)),           # no reading2/1 page
    (_ok(90), _read(), True, (None, "unavailable", 90)),         # read, but no line of two words
    (_ok(0), _read(0), True, (0, "agree", 0)),                  # the check is computed at 0 too
    (_ok(0), _read(180), True, (180, "disagree", 0)),
    (_ok(90), _read(90), False, (90, "agree", 0)),               # computed whatever the option
    ({"status": "failed", "content_rotation": None}, _read(90), True, (90, None, 0)),
    ({"status": "refused", "content_rotation": None}, _read(), True, (None, None, 0)),
])
def test_the_decision_table(orientation, page, pre_orient, expected):
    d = P.page_decision(orientation, page, pre_orient=pre_orient)
    assert (d["word_order_rotation"], d["word_order_check"], d["turn"]) == expected
    assert d["word_order_check"] in P.WORD_ORDER_CHECKS


# ------------------------------------------------------------------ the copy (§4)


def _pdf(rotates=(0, 90), tree_rotate=False, trailer_extra=b""):
    """Two text pages; ``rotates`` gives each page's /Rotate (0 = absent)."""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", None,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            _pdf_stream(b"BT /F1 12 Tf 72 760 Td (Synthetic page for the copy.) Tj ET\n")]
    kids = []
    for r in rotates:
        turn = f"/Rotate {r} " if r else ""
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.2 841.92] {turn}"
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>".encode())
        kids.append(f"{len(objs)} 0 R")
    tree = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} "
    objs[1] = (tree + ("/Rotate 90 " if tree_rotate else "") + ">>").encode()
    data = _pdf_assemble(objs)
    return data.replace(b"/Root 1 0 R >>", b"/Root 1 0 R" + trailer_extra + b" >>") if trailer_extra else data


def _rotations(data):
    pdfium = pytest.importorskip("pypdfium2")
    pdf = pdfium.PdfDocument(data)
    try:
        return [pdf[i].get_rotation() for i in range(len(pdf))]
    finally:
        pdf.close()


def test_the_copy_is_the_source_plus_one_update_setting_rotate():
    source = _pdf()
    rotates = {1: 270, 2: 0}  # page 1 gains /Rotate, page 2's is replaced
    copy = P.build_copy(source, rotates)
    assert copy.startswith(source) and copy.count(b"startxref") == 2
    P.check_copy(source, copy, rotates)
    assert _rotations(source) == [0, 90] and _rotations(copy) == [270, 0]
    tail = copy[len(source):]
    assert tail.count(b" 0 obj") == 2 and b"stream" not in tail  # no content or image object


def test_the_copy_leaves_unturned_pages_alone():
    source = _pdf((0, 0, 0))
    copy = P.build_copy(source, {2: 90})
    P.check_copy(source, copy, {2: 90})
    assert _rotations(copy) == [0, 90, 0]
    assert copy[len(source):].count(b" 0 obj") == 1


def test_the_copy_is_deterministic():
    source = _pdf()
    assert P.build_copy(source, {1: 90}) == P.build_copy(source, {1: 90})


@pytest.mark.parametrize("source, rotates, detail", [
    (_pdf(trailer_extra=b" /Note /ObjStm"), {1: 90}, "not one classic xref"),
    (_pdf(tree_rotate=True), {1: 90}, "/Rotate on the page tree"),
    (_pdf(), {3: 90}, "page 3 is not in the page tree"),
])
def test_outside_the_preconditions_there_is_no_copy(source, rotates, detail):
    with pytest.raises(P.CopyUnsupported, match=detail):
        P.build_copy(source, rotates)


def test_an_updated_source_is_unsupported():
    once = P.build_copy(_pdf(), {1: 90})
    with pytest.raises(P.CopyUnsupported, match="not one classic xref"):
        P.build_copy(once, {2: 0})


def test_a_copy_that_fails_its_checks_is_invalid():
    source = _pdf()
    copy = P.build_copy(source, {1: 90})
    with pytest.raises(P.CopyInvalid, match="prefix"):
        P.check_copy(source, copy.replace(b"%PDF-1.4", b"%PDF-1.5", 1), {1: 90})
    with pytest.raises(P.CopyInvalid, match="beyond /Rotate"):
        P.check_copy(source, copy.replace(b"/Contents 4 0 R /Rotate 90", b"/Contents 4 0 R /Rotate 90 /UserUnit 1"),
                     {1: 90})
    with pytest.raises(P.CopyInvalid, match="exactly the turned pages"):
        P.check_copy(source, copy, {1: 90, 2: 0})
    with pytest.raises(P.CopyInvalid, match="planned 180"):
        P.check_copy(source, copy, {1: 180})


# ------------------------------------------------------------------ the map (§2), pure parts

W, H = 600.0, 800.0  # the source's displayed size (portrait); a 90 or 270 turn makes the copy 800 × 600


def _forward(x, y, turn, width, height):
    """The clockwise quarter turn the copy applied, source → copy (an independent statement)."""
    return {90: (height - y, x), 180: (width - x, height - y), 270: (y, width - x)}[turn]


@pytest.mark.parametrize("turn, expected", [
    (90, [50.0, 500.0, 150.0, 700.0]),
    (180, [300.0, 650.0, 500.0, 750.0]),
    (270, [450.0, 100.0, 550.0, 300.0]),
])
def test_map_box_known_answers(turn, expected):
    assert P.map_box([100, 50, 300, 150], turn, W, H) == expected


@pytest.mark.parametrize("turn", P.TURNS)
@pytest.mark.parametrize("box", [[0, 0, 600, 800], [10.5, 20.25, 30.75, 790.0], [599, 1, 600, 2]])
def test_map_box_undoes_the_turn(turn, box):
    corners = [_forward(box[0], box[1], turn, W, H), _forward(box[2], box[3], turn, W, H)]
    copy_box = [min(c[0] for c in corners), min(c[1] for c in corners),
                max(c[0] for c in corners), max(c[1] for c in corners)]
    assert P.map_box(copy_box, turn, W, H) == [float(v) for v in box]


def test_source_size_swaps_for_a_quarter_turn():
    assert P.source_size(90, 800.0, 600.0) == (600.0, 800.0) == P.source_size(270, 800.0, 600.0)
    assert P.source_size(180, 600.0, 800.0) == (600.0, 800.0)


def test_the_osd_regions_of_a_turned_page():
    calls = [{"region": 1, "box": [100, 50, 300, 150], "image_px": [833, 417], "status": "ok",
              "content_rotation": 0, "confidence": 5.0},
             {"region": 2, "box": [100, 50, 300, 150], "image_px": [833, 417], "status": "failed"}]
    mapped = P.map_osd_calls(calls, (90, W, H, 600.0))
    assert mapped[0]["box"] == [50.0, 500.0, 150.0, 700.0]
    assert mapped[0]["content_rotation"] == 90           # upright in the copy: turned 90 in the source
    assert mapped[0]["image_px"] == [833, 417]           # as passed to Tesseract (Q1)
    assert "content_rotation" not in mapped[1] and calls[0]["box"] == [100, 50, 300, 150]
    assert M.osd_block(mapped)["osd_rotation"] == 90


# ------------------------------------------------------------------ the manifest (B3)


def test_the_preoriented_artefact_and_its_reasons():
    assert "preoriented" in M.ARTEFACT_ROLES
    for reason in ("disabled", "nothing-to-turn", "copy-unsupported"):
        assert M.artefact_entry("preoriented", "not-run", reason=reason)["reason"] == reason
    entry = M.artefact_entry("preoriented", "not-run", reason="copy-unsupported",
                             detail="not one classic xref table and trailer")
    assert entry["detail"] == "not one classic xref table and trailer"
    assert M.artefact_entry("preoriented", "failed", reason="invalid-output")["status"] == "failed"
    assert "schema" not in M.artefact_entry("preoriented", "written", sha256="0" * 64, size=10)


def test_pre_oriented_is_true_iff_the_copy_is_written():
    source = {"sha256": "0" * 64, "bytes": 1, "input_format": "pdf", "pages_in_file": 1}
    base = [M.artefact_entry("docling", "written", sha256="1" * 64, size=1),
            M.artefact_entry("confidence", "written", sha256="2" * 64, size=1)]
    options = M.resolve_options({"ocr": {"langs": ["fra", "eng"]}})
    kw = dict(source=source, engine_version=None, components=[], models=[], model_files=[], ocr={},
              options=options, status="perceived", refusal_=None, pages=[])
    written = base + [M.artefact_entry("preoriented", "written", sha256="3" * 64, size=1)]
    assert M.manifest_core(artefacts=written, pre_oriented=True, **kw)["pre_oriented"] is True
    not_run = base + [M.artefact_entry("preoriented", "not-run", reason="nothing-to-turn")]
    assert M.manifest_core(artefacts=not_run, **kw)["pre_oriented"] is False
    with pytest.raises(ValueError, match="pre_oriented"):
        M.manifest_core(artefacts=not_run, pre_oriented=True, **kw)
    with pytest.raises(ValueError, match="pre_oriented"):
        M.manifest_core(artefacts=written, pre_oriented=False, **kw)
    refused = {**kw, "status": "refused", "refusal_": M.refusal("unsupported-format", detected="zip")}
    assert M.manifest_core(artefacts=[], **refused)["pre_oriented"] is False


# ------------------------------------------------------------------ the map of a DoclingDocument (scan env)

MAP_PROBE = r'''
import json, sys, types
from pathlib import Path

root = Path(sys.argv[1])
package = types.ModuleType("ragix_kernels")
package.__path__ = [str(root / "ragix_kernels")]
sys.modules["ragix_kernels"] = package
from ragix_kernels.perceive import preorient as P
from docling_core.types.doc.base import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.document import DoclingDocument, ImageRef, ProvenanceItem, TableCell, TableData
from docling_core.types.doc.labels import DocItemLabel

BL, TL = CoordOrigin.BOTTOMLEFT, CoordOrigin.TOPLEFT


def prov(page, l, t, r, b, origin=BL):
    return ProvenanceItem(page_no=page, bbox=BoundingBox(l=l, t=t, r=r, b=b, coord_origin=origin), charspan=(0, 1))


def document(table_pages=(1,)):
    doc = DoclingDocument(name="synthetic")
    doc.add_page(page_no=1, size=Size(width=800, height=600))    # turned 90: the source is 600 x 800
    doc.add_page(page_no=2, size=Size(width=600, height=800))    # not turned
    # copy top-left box [100, 50, 300, 150] on page 1, given bottom-left (copy height 600)
    doc.add_text(label=DocItemLabel.TEXT, text="a", prov=prov(1, 100, 550, 300, 450))
    doc.add_text(label=DocItemLabel.TEXT, text="b", prov=prov(2, 10, 790, 20, 780))
    cell = TableCell(bbox=BoundingBox(l=100, t=50, r=300, b=150, coord_origin=TL), row_span=1, col_span=1,
                     start_row_offset_idx=0, end_row_offset_idx=1, start_col_offset_idx=0,
                     end_col_offset_idx=1, text="c")
    table = doc.add_table(data=TableData(num_rows=1, num_cols=1, table_cells=[cell]), prov=prov(table_pages[0], 100, 550, 300, 450))
    for page in table_pages[1:]:
        table.prov.append(prov(page, 10, 790, 20, 780))
    return doc


def box(b):
    return [b["l"], b["t"], b["r"], b["b"], b["coord_origin"]]


out = {}
doc = document()
frames = P.map_document(doc, {1: 90, 2: 0})
d = doc.model_dump(mode="json")
out["frames"] = {str(k): list(v) for k, v in frames.items()}
out["sizes"] = {k: [v["size"]["width"], v["size"]["height"]] for k, v in d["pages"].items()}
out["text1"] = box(d["texts"][0]["prov"][0]["bbox"])
out["text2"] = box(d["texts"][1]["prov"][0]["bbox"])
out["table"] = box(d["tables"][0]["prov"][0]["bbox"])
out["cell"] = box(d["tables"][0]["data"]["table_cells"][0]["bbox"])
out["grid"] = box(d["tables"][0]["data"]["grid"][0][0]["bbox"])
plain = document()
before = plain.model_dump(mode="json")
out["untouched"] = P.map_document(plain, {1: 0, 2: 0}) == {} and plain.model_dump(mode="json") == before

errors = {}
doc = document()
doc.pages[1].image = ImageRef(mimetype="image/png", dpi=72, size=Size(width=8, height=6), uri="file:///page.png")
try:
    P.map_document(doc, {1: 90})
except P.MapError as e:
    errors["image"] = str(e)
try:
    P.map_document(document(table_pages=(1, 2)), {1: 90})
except P.MapError as e:
    errors["two_pages"] = str(e)
out["errors"] = errors
print(json.dumps(out))
'''


@requires_scan_python
def test_the_map_of_a_docling_document():
    done = subprocess.run([SCAN_PYTHON, "-I", "-c", MAP_PROBE, str(ROOT)], capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["frames"] == {"1": [90, 600.0, 800.0, 600.0]}
    assert out["sizes"] == {"1": [600.0, 800.0], "2": [600.0, 800.0]}
    # source top-left [50, 500, 150, 700]; bottom-left with the source's height 800
    assert out["text1"] == [50.0, 300.0, 150.0, 100.0, "BOTTOMLEFT"]
    assert out["table"] == [50.0, 300.0, 150.0, 100.0, "BOTTOMLEFT"]
    assert out["cell"] == [50.0, 500.0, 150.0, 700.0, "TOPLEFT"]
    assert out["grid"] == out["cell"]                         # the computed grid follows the cells
    assert out["text2"] == [10.0, 790.0, 20.0, 780.0, "BOTTOMLEFT"]  # page 2 is not turned
    assert out["untouched"] is True
    assert "image" in out["errors"]["image"]
    assert "several pages" in out["errors"]["two_pages"]

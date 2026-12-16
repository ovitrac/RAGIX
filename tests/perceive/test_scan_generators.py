"""Propositions P-S4.* on the synthetic-scan generator (WP-SCAN, lane S4).

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-07

Every test asserts a relation, never a stored hash (GC17 d). Rendering by
pdfium runs in a child process only: the reader's suite checks that no
renderer is imported in-process (K6.8).
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from tests.perceive import scan_generators as G

REPO = Path(__file__).resolve().parents[2]
GEN_FILE = Path(G.__file__)

# (recipe, preset, seed) written so far; S07 and S10 are the renderer must-pass pair.
WRITTEN = [("S01", "clean", 2), ("S07", "hard", 7), ("S10", "office", 10)]
CLEAN = [("S01", "clean", 2), ("S01r", "clean", 2), ("S01s", "clean", 2), ("S07", "clean", 7),
         ("S10", "clean", 10)]

_IMG = re.compile(
    rb"<< /Length (\d+) /Type /XObject /Subtype /Image /Width (\d+) /Height (\d+)"
    rb" /ColorSpace /(\w+) /BitsPerComponent (\d+) /Filter /(\w+) >>\nstream\n"
)


def _rasters(pdf: bytes):
    """The stored rasters, read from the file bytes (no renderer involved)."""
    from PIL import Image

    out = []
    for m in _IMG.finditer(pdf):
        n, w, h = int(m[1]), int(m[2]), int(m[3])
        cs, bpc, flt = m[4].decode(), int(m[5]), m[6].decode()
        data = pdf[m.end():m.end() + n]
        if flt == "FlateDecode":
            raw = zlib.decompress(data)
            mode = "1" if bpc == 1 else ("L" if cs == "DeviceGray" else "RGB")
            img = Image.frombytes(mode, (w, h), raw)
        else:
            img = Image.open(io.BytesIO(data))
            img.load()
        out.append(img.convert("L"))
    return out


def _affine(a, x, y):
    return a[0] * x + a[1] * y + a[2], a[3] * x + a[4] * y + a[5]


def _box_corners(b):
    return [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]


def _grow(mask, r):
    out = mask.copy()
    for s in range(1, r + 1):
        out[:, s:] |= mask[:, :-s]
        out[:, :-s] |= mask[:, s:]
    acc = out.copy()
    for s in range(1, r + 1):
        acc[s:, :] |= out[:-s, :]
        acc[:-s, :] |= out[s:, :]
    return acc


def _elements(page):
    for key in ("lines", "tables", "marks", "distractors", "pictures"):
        yield from page[key]


# ---------------------------------------------------------------- registry


def test_registry_is_closed_and_pending_refuses(monkeypatch):
    with pytest.raises(G.ScanGenError, match="registry is closed"):
        G.build_document("S99", "clean", 1, fonts=None)
    with pytest.raises(G.ScanGenError, match="registry is closed"):
        G.build_document("S01", "foggy", 1, fonts=None)
    assert not any(r.pending for r in G.SCAN_RECIPES.values())  # every §7 document is written
    monkeypatch.setitem(G.SCAN_RECIPES, "S99", G.Recipe("S99", None, ("R17",), "office", 1))
    monkeypatch.setitem(G.SCAN_RECIPES, "S99r", G.Recipe("S99r", None, (), "office", 1, "rot90key", "S99"))
    with pytest.raises(G.ScanGenError, match="_pending"):
        G.build_document("S99", "office", 1, fonts=None)
    with pytest.raises(G.ScanGenError, match="_pending"):
        G.build_document("S99r", "office", 1, fonts=None)
    for bad in (True, -1, "3", 2.0):
        with pytest.raises(G.ScanGenError, match="seed"):
            G.build_document("S01", "clean", bad, fonts=None)


def test_g2_registry_declares_every_document_of_section_7():
    names = {f"S{k:02d}" for k in range(1, 17) if k != 13}
    names |= {f"S13{c}" for c in ("a", "ap", "b", "bp", "c", "cp", "d", "e")}
    names |= {"S01r", "S05r", "S08r", "S09r", "S12r", "S01s", "S05s", "S08s", "S09s"}
    g3 = {"S13f", "S13g", "S13h", "S13i", "S13j", "S13k", "S13l", "S17", "S01r180", "S01r270", "S01crop"}  # set_g3, added stage by stage (S4 proposal, pinned v1.0.116)
    g3 |= {f"S13{c}" for c in "mnopqrstuvwxyz"}  # stage 8 (GC53; reviewer N91, N93-N96)
    g3 |= {f"S18{c}" for c in "abcdefg"}  # GC56 (2); reviewer N102, N109-N113
    assert set(G.G3_RECIPES) == g3
    assert set(G.SCAN_RECIPES) == names | set(G.G4_CELLS) | g3  # plus the G4 stamp set's four recipes
    assert sum(G.SCAN_RECIPES[k].pages for k in names) == 125  # S15 has 13 pages (GC28)
    for r in G.SCAN_RECIPES.values():
        assert r.preset in G.SCAN_PRESETS and r.storage in G.STORAGES


def test_fonts_are_refused_never_substituted(tmp_path):
    with pytest.raises(G.ScanGenUnavailable, match="never substituted"):
        G.find_fonts(tmp_path)
    (tmp_path / "DejaVuSans.ttf").write_bytes(b"not the pinned font")
    with pytest.raises(G.ScanGenUnavailable, match="DejaVuSans.ttf"):
        G.find_fonts(tmp_path)


def test_named_streams_are_stable_and_independent():
    pytest.importorskip("numpy")
    a1 = G.Stream(5, "content:S01:fields").uniforms(8)
    a2 = G.Stream(5, "content:S01:fields").uniforms(8)
    b = G.Stream(5, "content:S01:cover:1").uniforms(8)
    assert list(a1) == list(a2) and list(a1) != list(b)
    st = G.Stream(1, "bounds")
    draws = {st.randint(3, 5) for _ in range(400)}
    assert draws == {3, 4, 5}
    z = G.Stream(1, "normals").normals(20001)
    assert len(z) == 20001 and abs(float(z.mean())) < 0.03 and abs(float(z.std()) - 1.0) < 0.03


def test_languages_follow_seed_parity(scan_doc):
    assert scan_doc("S01", "clean", 2).gt["document"]["language"] == "en"
    assert scan_doc("S07", "hard", 7).gt["document"]["language"] == "fr"


# ------------------------------------------------------------ determinism


@pytest.mark.parametrize("recipe,preset,seed", WRITTEN)
def test_p_s4_1_same_inputs_same_bytes(scan_doc, scan_fonts, tmp_path, recipe, preset, seed):
    first = scan_doc(recipe, preset, seed)
    again = G.generate(recipe, preset, seed, tmp_path, fonts=scan_fonts)
    assert again.pdf_path.read_bytes() == first.pdf_path.read_bytes()
    assert again.gt_path.read_bytes() == first.gt_path.read_bytes()
    assert again.manifest == first.manifest


def test_p_s4_2_no_dependence_on_clock_place_or_environment(scan_doc, tmp_path):
    ref = scan_doc("S01", "clean", 2)
    out = tmp_path / "elsewhere" / "deeper"
    child = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from tests.perceive import scan_generators as G;"
        "G.generate('S01', 'clean', 2, sys.argv[2], fonts=G.find_fonts())"
    )
    env = dict(os.environ, TZ="Pacific/Chatham", LANG="fr_FR.UTF-8", LC_ALL="C.UTF-8", USER="someone-else")
    subprocess.run([sys.executable, "-I", "-B", "-c", child, str(REPO), str(out)], cwd=tmp_path, env=env,
                   check=True, timeout=300)
    assert (out / ref.pdf_path.name).read_bytes() == ref.pdf_path.read_bytes()
    assert (out / ref.gt_path.name).read_bytes() == ref.gt_path.read_bytes()


# ---------------------------------------------------------------- labels


@pytest.mark.parametrize("recipe,preset,seed", WRITTEN + [("S01r", "clean", 2), ("S01s", "clean", 2)])
def test_p_s4_9_synthetic_in_five_places(scan_doc, recipe, preset, seed):
    d = scan_doc(recipe, preset, seed)
    pdf = d.pdf_path.read_bytes()
    # 1. on every page, a footer line with role ``label``
    for page in d.gt["pages"]:
        assert any(ln["role"] == "label" and ln["text"] == "SYNTHETIC" for ln in page["lines"])
    # 2. /Info /Title and /Subject
    assert b"/Title (SYNTHETIC scan " + d.doc_id.encode() + b")" in pdf
    assert b"/Subject (SYNTHETIC - generated, no real document)" in pdf
    # 3. the ground truth
    assert d.gt["synthetic"] is True and d.gt["label"] == G.LABEL
    # 4. the manifest record
    assert d.manifest["synthetic"] is True
    assert d.manifest["origin"] == f"SYNTHETIC: tests/perceive/scan_generators.py:{recipe}"
    # 5. the names
    for name in (d.doc_id, d.pdf_path.name, d.gt_path.name, d.manifest["path"], d.manifest["gt_path"]):
        assert name.startswith("syn_")


def test_p_s4_18_the_generator_imports_no_detector_or_renderer():
    tree = ast.parse(GEN_FILE.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    banned = ("cv2", "ragix_kernels", "pypdfium2", "fitz", "pymupdf")
    assert not [m for m in mods if m.split(".")[0] in banned], mods


# --------------------------------------------------------- ground-truth form


def _walk(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, obj


@pytest.mark.parametrize("recipe,preset,seed", WRITTEN)
def test_truth_is_quantised_canonical_and_complete(scan_doc, recipe, preset, seed):
    d = scan_doc(recipe, preset, seed)
    raw = d.gt_path.read_bytes()
    assert raw == G.canonical_json(json.loads(raw))
    for path, v in _walk(d.gt):
        exempt = (".affine_", ".degradations[", ".fill_ratio")  # coefficients and parameters, not pt values
        if isinstance(v, float) and not any(e in path for e in exempt):
            assert math.isfinite(v) and abs(v * 100 - round(v * 100)) < 1e-6, (path, v)
    assert d.gt["source"]["pdf_sha256"] == d.manifest["sha256"]
    assert d.gt["source"]["pages_in_file"] == len(d.gt["pages"]) == G.SCAN_RECIPES[recipe].pages
    for page in d.gt["pages"]:
        assert page["text_layer"] == {"present": False} and page["route_reference"] == "perceive"
        assert page["text_chars"] == sum(len(ln["text"].replace(" ", "")) for ln in page["lines"])


@pytest.mark.parametrize("recipe,preset,seed", WRITTEN)
def test_ids_are_unique_and_name_their_page(scan_doc, recipe, preset, seed):
    gt = scan_doc(recipe, preset, seed).gt
    seen = set()
    for page in gt["pages"]:
        for key in ("lines", "identifiers", "tables", "marks", "distractors", "pictures", "paragraphs"):
            for el in page[key]:
                m = re.fullmatch(r"p(\d+)-([litmdfg])(\d+)", el["id"])
                assert m and int(m[1]) == page["file_page"], el["id"]
                assert el["id"] not in seen
                seen.add(el["id"])


@pytest.mark.parametrize("recipe,preset,seed", WRITTEN)
def test_identifier_spans_point_at_their_printed_value(scan_doc, recipe, preset, seed):
    gt = scan_doc(recipe, preset, seed).gt
    for page in gt["pages"]:
        text_of = {ln["id"]: ln["text"] for ln in page["lines"]}
        text_of.update({mk["id"]: mk["text"] for mk in page["marks"]})
        for it in page["identifiers"]:
            owner = it["line"] if it["line"] is not None else it["mark"]
            assert (it["line"] is None) != (it["mark"] is None)
            s, e = it["span"]
            assert text_of[owner][s:e] == it["value_printed"]
            assert all(0 <= p < len(it["value_printed"]) for p in it["confusable_positions"])
            if it["class"] == "date":
                assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", it["value_normalised"])


def test_cover_carries_five_identifier_kinds(scan_doc):
    gt = scan_doc("S01", "clean", 2).gt
    kinds = {it["kind"] for it in gt["pages"][0]["identifiers"]}
    assert {"identifier", "revision", "status", "date", "number_with_unit"} <= kinds
    assert gt["document"]["identifier"] is not None
    seq = gt["sequences"][0]
    assert seq["N_printed"] == 3 and seq["pages_present"] == [1, 2, 3] and gt["missing_pages"] == []
    counters = [mk for p in gt["pages"] for mk in p["marks"] if mk["kind"] == "page_counter"]
    assert [(mk["n"], mk["N"]) for mk in counters] == [(1, 3), (2, 3), (3, 3)]


# ----------------------------------------------------------------- frames


def test_s07_frames_as_declared(scan_doc):
    gt = scan_doc("S07", "hard", 7).gt
    pages = gt["pages"]
    assert [p["rotate"] for p in pages] == [0, 270, 180, 0, 0, 0, 0, 0]
    assert [p["content_rotation"] for p in pages] == [0, 0, 0, 90, 90, 270, 180, 0]
    assert [p["content_rotation_raster"] for p in pages] == [0, 270, 180, 90, 90, 270, 180, 0]
    for p in pages:
        assert p["frame_check"] == {"rotation_expected": p["rotate"], "size_expected_pt": p["size_scan_pt"],
                                    "on_mismatch": "perception-frame-mismatch"}
    crop = pages[7]
    assert crop["crop_box_pt"] == [18.0, 12.0, 817.89, 565.28]
    assert crop["size_scan_pt"] == [799.89, 553.28]
    assert all(p["crop_box_pt"] is None for p in pages[:7])
    sparse = [p["text_chars"] for p in pages[3:7]]
    assert min(sparse) < 50 and abs(sparse[0] - 20) <= 10 and abs(sparse[2] - 150) <= 15
    assert pages[2]["size_scan_pt"] == pages[0]["size_scan_pt"]  # what a size-only check cannot see


@pytest.mark.parametrize("recipe,preset,seed", WRITTEN + [("S01r", "clean", 2), ("S01s", "clean", 2)])
def test_p_s4_21_content_rotation_agrees_with_the_affine(scan_doc, recipe, preset, seed):
    for p in scan_doc(recipe, preset, seed).gt["pages"]:
        a = p["affine_design_to_scan"]
        ccw = math.degrees(math.atan2(-a[3], a[0]))  # design x axis, as displayed (y down)
        assert round(ccw / 90.0) * 90 % 360 == p["content_rotation"], (p["file_page"], ccw)


@pytest.mark.parametrize("recipe,preset,seed", CLEAN)
def test_p_s4_5_closure_in_the_stored_raster(scan_doc, recipe, preset, seed):
    """Every dark pixel of a clean stored raster lies in an element's box, mapped
    by ``affine_design_to_scanpx``; every line has ink in its own box."""
    np = pytest.importorskip("numpy")
    from PIL import Image, ImageDraw

    d = scan_doc(recipe, preset, seed)
    for raster, page in zip(_rasters(d.pdf_path.read_bytes()), d.gt["pages"]):
        assert list(raster.size) == page["raster_px"]
        dark = np.asarray(raster) < 128
        a = page["affine_design_to_scanpx"]
        cover = Image.new("L", raster.size, 0)
        draw = ImageDraw.Draw(cover)
        for el in _elements(page):
            draw.polygon([_affine(a, x, y) for x, y in _box_corners(el["bbox_design_pt"])], fill=255)
        outside = dark & ~_grow(np.asarray(cover) > 0, 2)
        assert int(outside.sum()) == 0, (page["file_page"], int(outside.sum()))
        for ln in page["lines"]:
            m = Image.new("L", raster.size, 0)
            ImageDraw.Draw(m).polygon([_affine(a, x, y) for x, y in _box_corners(ln["bbox_design_pt"])], fill=255)
            assert (dark & (np.asarray(m) > 0)).any(), ln["id"]


_RENDER_CHILD = r"""
import sys
import pypdfium2 as pdfium
pdf = pdfium.PdfDocument(sys.argv[1])
for i in range(len(pdf)):
    pdf[i].render(scale=2.0, grayscale=True).to_pil().convert("L").save(f"{sys.argv[2]}/p{i + 1}.png")
"""


@pytest.mark.parametrize("recipe,preset,seed", CLEAN)
def test_display_frame_matches_an_independent_renderer(scan_doc, tmp_path, recipe, preset, seed):
    """``polygon_scan_pt`` against pdfium's display (CropBox, then /Rotate),
    rendered in a child process; every dark pixel lies in some element."""
    if importlib.util.find_spec("pypdfium2") is None:
        pytest.skip("pypdfium2 is not installed")
    np = pytest.importorskip("numpy")
    from PIL import Image, ImageDraw

    d = scan_doc(recipe, preset, seed)
    subprocess.run([sys.executable, "-I", "-B", "-c", _RENDER_CHILD, str(d.pdf_path), str(tmp_path)], check=True,
                   timeout=300)
    for page in d.gt["pages"]:
        im = Image.open(tmp_path / f"p{page['file_page']}.png")
        assert abs(im.width / 2.0 - page["size_scan_pt"][0]) <= 1.0
        assert abs(im.height / 2.0 - page["size_scan_pt"][1]) <= 1.0
        dark = np.asarray(im) < 110
        cover = Image.new("L", im.size, 0)
        draw = ImageDraw.Draw(cover)
        for el in _elements(page):
            draw.polygon([(2.0 * x, 2.0 * y) for x, y in el["polygon_scan_pt"]], fill=255)
        outside = dark & ~_grow(np.asarray(cover) > 0, 3)
        assert int(outside.sum()) == 0, (page["file_page"], int(outside.sum()))
        for ln in page["lines"]:
            m = Image.new("L", im.size, 0)
            ImageDraw.Draw(m).polygon([(2.0 * x, 2.0 * y) for x, y in ln["polygon_scan_pt"]], fill=255)
            assert (dark & (np.asarray(m) > 0)).any(), ln["id"]


# ---------------------------------------------------------------- storage

# What an (a) page and its (b) twin may differ in (§3.5), plus the fields that
# follow from them: frame_check.rotation_expected = rotate; mediabox_pt and
# raster_px are the swapped stored sizes; degradations gains the storage step.
_TWIN_MAY_DIFFER = {"storage", "rotate", "content_rotation_raster", "affine_design_to_scanpx", "bbox_unrotated_pt",
                    "frame_check", "mediabox_pt", "raster_px", "degradations"}


def _without(obj, keys):
    if isinstance(obj, dict):
        return {k: _without(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [_without(v, keys) for v in obj]
    return obj


def test_p_s4_26_rot90key_twin_changes_the_file_not_the_truth(scan_doc):
    np = pytest.importorskip("numpy")
    a, b = scan_doc("S01", "clean", 2), scan_doc("S01r", "clean", 2)
    for pa, pb in zip(a.gt["pages"], b.gt["pages"]):
        assert pb["rotate"] == 90 and pb["content_rotation"] == 0 and pb["content_rotation_raster"] == 90
        assert pb["frame_check"]["rotation_expected"] == 90
        assert _without(pa, _TWIN_MAY_DIFFER) == _without(pb, _TWIN_MAY_DIFFER)
    for ra, rb in zip(_rasters(a.pdf_path.read_bytes()), _rasters(b.pdf_path.read_bytes())):
        assert np.array_equal(np.rot90(np.asarray(ra), 1), np.asarray(rb))


def test_p_s4_26_sideways_twin_is_the_exact_90_degree_map(scan_doc):
    a, c = scan_doc("S01", "clean", 2), scan_doc("S01s", "clean", 2)
    for pa, pc in zip(a.gt["pages"], c.gt["pages"]):
        W = pa["size_scan_pt"][0]
        assert pc["rotate"] == 0 and pc["content_rotation"] == 90
        assert pc["size_scan_pt"] == [pa["size_scan_pt"][1], pa["size_scan_pt"][0]]
        for la, lc in zip(pa["lines"], pc["lines"]):
            assert la["text"] == lc["text"]
            x0, y0, x1, y1 = la["bbox_scan_pt"]
            for got, want in zip(lc["bbox_scan_pt"], (y0, W - x1, y1, W - x0)):
                assert abs(got - want) <= 0.011, (la["id"], lc["bbox_scan_pt"], la["bbox_scan_pt"])


# ------------------------------------------------------------------ marks


def test_s10_layers_and_stroke_weight_fields(scan_doc):
    gt = scan_doc("S10", "office", 10).gt
    stamps = [[mk for mk in p["marks"] if mk["kind"] == "stamp"] for p in gt["pages"]]
    assert [len(s) for s in stamps] == [1, 2, 2, 2]
    wm = [s[0] for s in stamps]
    assert {m["recipe"] for m in wm} == {"watermark"} and {m["text"] for m in wm} == {wm[0]["text"]}
    assert all(m["layer"] == "light" and not m["bordered"] for m in wm)
    coloured, dark_u, dark_b = stamps[1][1], stamps[2][1], stamps[3][1]
    assert coloured["layer"] == "colour" and coloured["colour"]["design_rgb"] in ([196, 30, 36], [28, 62, 170])
    assert any(it["kind"] == "stamp_date" and it["mark"] == coloured["id"] for it in gt["pages"][1]["identifiers"])
    assert (dark_u["layer"], dark_u["bordered"], dark_u["recipe"]) == ("dark", False, "stamp_dark_unbordered")
    assert (dark_b["layer"], dark_b["bordered"], dark_b["recipe"]) == ("dark", True, "stamp_dark_bordered")
    for m in (dark_u, dark_b):
        assert m["glyph_weight"] in ("bold", "regular") and m["stem_px"] >= 1 and m["stem_ratio_body"] > 0
        assert m["contrast_dL_design"] >= 30 and m["overlaps_text_ids"]
    for m in wm:
        assert 0.35 <= m["extent_rel_diag"] <= 1.0


def test_p_s4_19_measured_contrast_matches_design_on_a_clean_render(scan_doc):
    gt = scan_doc("S10", "clean", 10).gt
    marks = [mk for p in gt["pages"] for mk in p["marks"] if mk["kind"] == "stamp"]
    assert marks
    for mk in marks:
        assert mk["contrast_dL_measured"] is not None, mk["id"]
        assert abs(mk["contrast_dL_measured"] - mk["contrast_dL_design"]) <= 1.0, (
            mk["id"], mk["contrast_dL_design"], mk["contrast_dL_measured"])

"""Propositions P-S4.* on the G2 recipes R04-R19 and documents S02-S16 (lane S4).

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

Structural checks run on the ``clean`` preset (the structure does not depend on
it); one test builds every written document at the preset §7 pairs it with.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys

import pytest

from tests.perceive import scan_generators as G
from tests.perceive.test_scan_generators import (_RENDER_CHILD, _affine, _box_corners, _elements, _grow,
                                                  _rasters, _without, _TWIN_MAY_DIFFER)

SEED = 20
WRITTEN = sorted(n for n, r in G.SCAN_RECIPES.items() if not r.pending and r.twin_of is None)


def _page_images(pdf: bytes):
    """Per page, its image XObjects in name order (/Im1, /Im2, ...), decoded from the file (no renderer);
    a soft mask is not a page resource, so it is not listed."""
    import io

    from PIL import Image
    from pypdf import PdfReader

    out = []
    for page in PdfReader(io.BytesIO(pdf)).pages:
        xo = page["/Resources"].get("/XObject") or {}
        imgs = []
        for name in sorted(xo, key=lambda n: int(n[3:])):
            obj = xo[name].get_object()
            w, h, bpc = int(obj["/Width"]), int(obj["/Height"]), int(obj["/BitsPerComponent"])
            if obj["/Filter"] == "/FlateDecode":
                mode = "1" if bpc == 1 else ("L" if obj["/ColorSpace"] == "/DeviceGray" else "RGB")
                img = Image.frombytes(mode, (w, h), obj.get_data())
            else:
                img = Image.open(io.BytesIO(obj._data))
                img.load()
            imgs.append(img.convert("L"))
        out.append(imgs)
    return out


def _page_rasters(pdf: bytes, gt: dict):
    """One raster per page: R17 b's strips stacked again, set_g3's pieces pasted again in drawing
    order; None for a page without a page raster (b'; S13p, S13v, S13w: figures)."""
    from PIL import Image

    out = []
    for page, parts in zip(gt["pages"], _page_images(pdf), strict=True):
        if page["raster_px"] is None:
            out.append(None)
            continue
        enc = next(d for d in page["degradations"] if d["step"] == "encoding")
        whole = Image.new("L", tuple(page["raster_px"]))
        if enc.get("pieces"):
            assert len(parts) == len(enc["pieces"])
            for part, (x0, y0, x1, y1) in zip(parts, enc["pieces"]):
                assert part.size == (x1 - x0, y1 - y0)
                whole.paste(part, (x0, y0))
        else:
            assert len(parts) == enc.get("tiles", 1)
            y = 0
            for part in parts:
                whole.paste(part, (0, y))
                y += part.height
            assert (parts[0].width, y) == tuple(page["raster_px"])
        out.append(whole)
    return out


def _noisy(page) -> bool:
    return any(d["step"] in ("noise", "blur") for d in page["degradations"])


@pytest.mark.parametrize("recipe", WRITTEN)
def test_every_written_document_builds_at_its_preset(scan_doc, recipe):
    spec = G.SCAN_RECIPES[recipe]
    d = scan_doc(recipe, spec.preset, SEED)
    assert len(d.gt["pages"]) == spec.pages
    assert set(spec.recipes) <= {r for p in d.gt["pages"] for r in p["recipes"]}


@pytest.mark.parametrize("recipe", WRITTEN)
def test_storage_is_a_page_field(scan_doc, recipe):
    """FREEZE_S4 :101 lists ``storage`` among the page fields given to all."""
    gt = scan_doc(recipe, "clean", SEED).gt
    assert {p["storage"] for p in gt["pages"]} == {gt["generator"]["storage"]}
    for twin in ("r", "s"):
        if f"{recipe}{twin}" in G.SCAN_RECIPES:
            tw = scan_doc(f"{recipe}{twin}", "clean", SEED).gt
            assert {p["storage"] for p in tw["pages"]} == {G.SCAN_RECIPES[f"{recipe}{twin}"].storage}


@pytest.mark.parametrize("recipe", WRITTEN)
def test_p_s4_5_closure_on_every_written_document(scan_doc, recipe):
    """Every dark pixel of the clean stored raster lies in an element's box."""
    np = pytest.importorskip("numpy")
    from PIL import Image, ImageDraw

    d = scan_doc(recipe, "clean", SEED)
    for raster, page in zip(_page_rasters(d.pdf_path.read_bytes(), d.gt), d.gt["pages"], strict=True):
        if _noisy(page) or raster is None:  # S14's hard page; R17 b' has no image
            continue
        dark = np.asarray(raster) < 128
        a = page["affine_design_to_scanpx"]
        cover = Image.new("L", raster.size, 0)
        draw = ImageDraw.Draw(cover)
        for el in _elements(page):
            draw.polygon([_affine(a, x, y) for x, y in _box_corners(el["bbox_design_pt"])], fill=255)
        outside = dark & ~_grow(np.asarray(cover) > 0, 2)
        assert int(outside.sum()) == 0, (recipe, page["file_page"], int(outside.sum()))


@pytest.mark.parametrize("recipe", ["S08", "S11", "S16", "S13a", "S13bp", "S13cp"])
def test_display_frame_on_marks_and_distractors(scan_doc, tmp_path, recipe):
    if importlib.util.find_spec("pypdfium2") is None:
        pytest.skip("pypdfium2 is not installed")
    np = pytest.importorskip("numpy")
    from PIL import Image, ImageDraw

    d = scan_doc(recipe, "clean", SEED)
    subprocess.run([sys.executable, "-I", "-B", "-c", _RENDER_CHILD, str(d.pdf_path), str(tmp_path)], check=True,
                   timeout=300)
    for page in d.gt["pages"]:
        im = Image.open(tmp_path / f"p{page['file_page']}.png")
        dark = np.asarray(im) < 110
        cover = Image.new("L", im.size, 0)
        draw = ImageDraw.Draw(cover)
        for el in _elements(page):
            draw.polygon([(2.0 * x, 2.0 * y) for x, y in el["polygon_scan_pt"]], fill=255)
        assert int((dark & ~_grow(np.asarray(cover) > 0, 3)).sum()) == 0, page["file_page"]


# ------------------------------------------------------------------ tables


def _tables(gt):
    return {t["id"]: t for p in gt["pages"] for t in p["tables"]}


def test_r04_spans_and_r04b_uncovered_position(scan_doc):
    gt = scan_doc("S05", "clean", SEED).gt
    t1, t2 = gt["pages"][0]["tables"]
    for t in (t1, t2):
        assert t["header_rows"] == 2 and t["n_cols"] == 6
        assert sum(c["rowspan"] == 2 for c in t["cells"]) == 2 and sum(c["colspan"] == 2 for c in t["cells"]) == 2
    assert t1["uncovered"] == [] and t2["uncovered"] == [[5, 3]]
    assert not [c for c in t2["cells"] if c["row"] == 5 and c["col"] == 3]


def test_r05_continuation_edges_and_r05c_negatives(scan_doc):
    gt = scan_doc("S05", "clean", SEED).gt
    tabs = _tables(gt)
    chain = [gt["pages"][k]["tables"][0] for k in (1, 2, 3)]
    for a, b in zip(chain, chain[1:]):
        assert a["continues_to"] == {"table_id": b["id"], "file_page": int(b["id"][1:b["id"].index("-")])}
        assert b["continues_from"] == {"table_id": a["id"], "file_page": int(a["id"][1:a["id"].index("-")])}
        assert a["logical_table_id"] == b["logical_table_id"] and b["header_rows"] == 1
        assert a["column_widths_pt"] == b["column_widths_pt"]
    assert chain[0]["continues_from"] is None and chain[-1]["continues_to"] is None
    p5, p6 = gt["pages"][4]["tables"][0], gt["pages"][5]["tables"][0]
    # R05c: a captioned table with other widths, then N2a: a headless table on p5's grid, another table
    assert p5["continues_from"] is None and p5["column_widths_pt"] != chain[-1]["column_widths_pt"]
    assert p6["header_rows"] == 0 and p6["column_widths_pt"] == p5["column_widths_pt"]
    assert p6["continues_from"] is None and p5["continues_to"] is None
    assert p6["logical_table_id"] != p5["logical_table_id"]
    for t in tabs.values():  # every edge points at a table that exists, and back
        if t["continues_to"]:
            assert tabs[t["continues_to"]["table_id"]]["continues_from"]["table_id"] == t["id"]


def test_r05b_headless_continuation_r05d_paragraph_r03b(scan_doc):
    gt = scan_doc("S06", "clean", SEED).gt
    a, b = gt["pages"][0]["tables"][0], gt["pages"][1]["tables"][0]
    assert a["continues_to"]["table_id"] == b["id"] and b["continues_from"]["table_id"] == a["id"]
    assert a["header_rows"] == 1 and b["header_rows"] == 0
    (para,) = [g for p in gt["pages"] for g in p["paragraphs"]]
    assert para["spans_pages"] == [2, 3] and len(para["line_ids"]) >= 2
    assert gt["pages"][3]["content_rotation"] in (90, 270) and gt["pages"][3]["rotate"] == 0


# ----------------------------------------------------------- forms and marks


def test_r06_tick_styles_and_touching_label(scan_doc):
    gt = scan_doc("S08", "clean", SEED).gt
    boxes = [mk for mk in gt["pages"][0]["marks"] if mk["kind"] == "checkbox"]
    assert {mk["tick_style"] for mk in boxes if mk["state"] == "selected"} == {"check", "cross", "fill", "scribble"}
    assert all(mk["tick_style"] is None for mk in boxes if mk["state"] == "unselected")
    assert any(mk["state"] == "unselected" for mk in boxes)
    assert sum(mk["touching"] for mk in boxes) == 1


def test_r15_every_distractor_is_drawn_with_kind_null(scan_doc):
    gt = scan_doc("S08", "clean", SEED).gt
    ds = [d for p in gt["pages"] for d in p["distractors"]]
    assert {d["distractor"] for d in ds} == set(G.DISTRACTORS)
    assert all(d["kind"] is None for d in ds)
    side = [ln for p in gt["pages"] for ln in p["lines"] if abs(ln["angle_deg"]) == 90.0]
    assert side, "the 90-degree side text is a line of the truth"


def test_p_s4_8_a_redaction_box_carries_no_content(scan_doc):
    np = pytest.importorskip("numpy")
    d = scan_doc("S11", "clean", SEED)
    page = d.gt["pages"][1]
    raster = np.asarray(_rasters(d.pdf_path.read_bytes())[1])
    boxes = [mk for mk in page["marks"] if mk["kind"] == "redaction_box"]
    assert len(boxes) == 4
    a = page["affine_design_to_scanpx"]
    for mk in boxes:
        assert "text" not in mk
        x0, y0 = _affine(a, *mk["bbox_design_pt"][:2])
        x1, y1 = _affine(a, *mk["bbox_design_pt"][2:])
        inside = raster[int(y0) + 3:int(y1) - 2, int(x0) + 3:int(x1) - 2]
        assert inside.size and int(inside.max()) == 0
        assert not [ln for ln in page["lines"] if mk["id"] in ln["occluded_by"]]  # nothing drawn under it


def test_r11_strikes_and_r13_signatures(scan_doc):
    gt = scan_doc("S11", "clean", SEED).gt
    strikes = [mk for mk in gt["pages"][0]["marks"] if mk["kind"] == "strike_through"]
    assert len(strikes) == 2
    lines = {ln["id"]: ln for ln in gt["pages"][0]["lines"]}
    for mk in strikes:
        (lid,) = mk["struck_text_ids"]
        assert lines[lid]["struck_by"] == mk["id"]
    whole, word = sorted(strikes, key=lambda mk: mk["segment_pt"][0] - mk["segment_pt"][2])
    assert (whole["segment_pt"][2] - whole["segment_pt"][0]) > (word["segment_pt"][2] - word["segment_pt"][0])
    assert len([mk for mk in gt["pages"][2]["marks"] if mk["kind"] == "signature_zone"]) == 2


def test_p_s4_11_counter_operations_and_missing_pages(scan_doc):
    gt = scan_doc("S12", "clean", SEED).gt
    seqs = {s["sequence_id"]: s for s in gt["sequences"]}
    assert set(seqs) == {"main", "annex"}
    expected = 0
    for s in seqs.values():
        removed = sum(o["op"] == "remove" for o in s["operations"])
        duplicated = sum(o["op"] == "duplicate" for o in s["operations"])
        expected += s["N_printed"] - removed + duplicated
    assert len(gt["pages"]) == expected == 6
    printed: dict[str, set[int]] = {}
    for p in gt["pages"]:
        for mk in p["marks"]:
            if mk["kind"] == "page_counter":
                printed.setdefault(mk["sequence_id"], set()).add(mk["n"])
    for sid, s in seqs.items():
        assert sorted(printed[sid]) == s["pages_present"]
        missing = [m["n"] for m in gt["missing_pages"] if m["sequence_id"] == sid]
        assert missing == [n for n in range(1, s["N_printed"] + 1) if n not in s["pages_present"]]
    assert gt["missing_pages"] == [{"sequence_id": "main", "n": 3}]
    assert [p["design_page"] for p in gt["pages"]] == [1, 2, 2, 5, 4, 6]
    unreadable = [(mk["sequence_id"], mk["n"]) for p in gt["pages"] for mk in p["marks"]
                  if mk["kind"] == "page_counter" and not mk["readable"]]
    assert unreadable == [("main", 1)]


def test_r16_one_family_three_revisions(scan_doc):
    docs = [scan_doc(r, "clean", SEED).gt for r in ("S02", "S03", "S04")]
    assert len({d["document"]["identifier"] for d in docs}) == 1
    assert len({d["document"]["family"]["family_id"] for d in docs}) == 1
    assert [d["document"]["revision"] for d in docs] == ["A", "B", "C"]
    status = G.STATUSES[docs[0]["document"]["language"]]
    assert [d["document"]["status_printed"] for d in docs] == [status[1], status[2], status[1]]
    issued = [next(it["value_normalised"] for it in d["pages"][0]["identifiers"] if it["kind"] == "date")
              for d in docs]
    assert issued == sorted(issued) and len(set(issued)) == 3
    for p in docs[0]["pages"]:  # A: WITHDRAWN on every page while the cover prints IN FORCE
        assert [mk["text"] for mk in p["marks"] if mk["recipe"] == "revision_family"] == [status[3]]
    assert not [mk for d in docs[1:] for p in d["pages"] for mk in p["marks"] if mk["recipe"] == "revision_family"]


def test_r18_pictures_and_r19_dense_identifiers(scan_doc):
    gt = scan_doc("S14", "office", SEED).gt
    pics = gt["pages"][0]["pictures"]
    assert sorted(p["caption_position"] for p in pics) == ["above", "below"]
    roles = {ln["id"]: ln["role"] for ln in gt["pages"][0]["lines"]}
    assert all(roles[p["caption_line"]] == "caption" for p in pics)
    p2, p3 = gt["pages"][1], gt["pages"][2]
    assert {it["class"] for it in p2["identifiers"]} >= {"code", "date", "revision", "quantity"}
    assert any(it["occluded_by"] for it in p2["identifiers"]), "some identifiers lie under the stamp"
    assert p2["scan_dpi"] == 300 and p3["scan_dpi"] == 150


# ---------------------------------------------------------------- contrast


def test_p_s4_19_r07_sweep_measured_matches_design_when_clean(scan_doc):
    gt = scan_doc("S09", "clean", SEED).gt
    marks = [mk for p in gt["pages"] for mk in p["marks"]]
    assert [round(mk["contrast_dL_design"]) for mk in marks] == [round(t) for t in G.S09_SWEEP]
    for mk in marks:
        assert mk["layer"] == "light" and mk["bordered"] and mk["recipe"] == "stamp_diagonal"
        assert abs(mk["contrast_dL_measured"] - mk["contrast_dL_design"]) <= 1.0, mk["id"]


def test_p_s4_27_outline_fields_and_measured_contrast(scan_doc):
    gt = scan_doc("S15", "office", SEED).gt
    marks = [mk for p in gt["pages"] for mk in p["marks"]]
    assert [mk["stroke_px"] for mk in marks] == [s for s in G.S15_STROKES for _ in G.S15_TARGETS] + [2]
    assert marks[-1]["contrast_dL_design"] == pytest.approx(38.0, abs=0.5)  # GC28's extra page
    for mk in marks:
        assert mk["glyph_style"] == "outline" and 0.0 < mk["fill_ratio"] < 1.0
        assert mk["contrast_dL_measured"] is not None, mk["id"]  # 2 px strokes included (e = 0)
        assert mk["contrast_erosion_px"] == (1 if mk["stroke_px"] >= 3 else 0)
        assert mk["crosses_table_ids"] and mk["overlaps_text_ids"]


# ---------------------------------------------------------------- storage


@pytest.mark.parametrize("base", ["S12", "S05"])
def test_p_s4_26_rot90key_twins_of_the_g2_set(scan_doc, base):
    np = pytest.importorskip("numpy")
    a, b = scan_doc(base, "clean", SEED), scan_doc(f"{base}r", "clean", SEED)
    for pa, pb in zip(a.gt["pages"], b.gt["pages"]):
        assert _without(pa, _TWIN_MAY_DIFFER) == _without(pb, _TWIN_MAY_DIFFER)
    assert a.gt["sequences"] == b.gt["sequences"] and a.gt["missing_pages"] == b.gt["missing_pages"]
    for ra, rb in zip(_rasters(a.pdf_path.read_bytes()), _rasters(b.pdf_path.read_bytes())):
        assert np.array_equal(np.rot90(np.asarray(ra), 1), np.asarray(rb))


def test_p_s4_26_sideways_twin_keeps_marks_on_the_90_degree_map(scan_doc):
    a, c = scan_doc("S08", "clean", SEED), scan_doc("S08s", "clean", SEED)
    for pa, pc in zip(a.gt["pages"], c.gt["pages"]):
        W = pa["size_scan_pt"][0]
        assert pc["content_rotation"] == 90
        for ea, ec in zip(pa["marks"] + pa["distractors"], pc["marks"] + pc["distractors"]):
            x0, y0, x1, y1 = ea["bbox_scan_pt"]
            for got, want in zip(ec["bbox_scan_pt"], (y0, W - x1, y1, W - x0)):
                assert abs(got - want) <= 0.011, ea["id"]

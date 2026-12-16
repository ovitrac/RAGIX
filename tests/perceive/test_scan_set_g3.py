"""The set_g3 documents of WP-SCAN (lane S4): S13f to S13l (L5 cases (i) to
(iv)), S01r180, S01r270 and S01crop (L6) and S17 (L8).

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-14

S4's L5/L6 proposal, pinned at INTERFACES v1.0.116 (§3b for S17). Every input is
SYNTHETIC. S13f (must route) and S13g (must not) draw mode3_char_share in
[0.5, 0.98] and [0.02, 0.5). S17's page 1 is a scan page off A4 (R20) whose OCR
canvas rounds up: at scale 3 the canvas is ceil(3 h) px, and a region crossing y*
is cropped 1 px taller than the region gives (S1's root cause, verified by Coord).
S13h and S13i place the scan, scaled, on a page of its own size or of the other
size (R2 drawn); S13i and S13j carry covered_char_share (R1', schema amendment
"set_g3-A"), recomputed here per character from the file. S13k and S13l show
text in a Type3 bitmap font with no /ToUnicode (undecodable_char_share, the same
amendment), recomputed here with pypdf 6.17.0's own _cmap, the probe's source.
The L6 twins store S01 turned 180 or 270 degrees (with the /Rotate that restores
it) or seen through an off-origin CropBox; each is its base in the displayed frame.
set_g3.json lists every document above, stage 8's S13m to S13z (calibration
only, test_scan_stage8.py) and S18a to S18g (calibration only, test_scan_s18.py),
with its split: 143 documents and 161 pages in calibration, 38 and 56 in test, on
seeds no other set, walk, top-up or reservation takes; its hashes join
expected_sha256.json, and SCAN_BASELINE=1 rebuilds all 181 documents. L5's test rows sit at 6004-6007 (N81): no test here probes, routes,
extracts or prints a value of them; they are hashed and checked for schema and
labels only.
"""

from __future__ import annotations

import json
import math
import re

import pytest

from tests.perceive import scan_generators as G
from tests.perceive.test_scan_generators import _TWIN_MAY_DIFFER, _rasters, _without
from tests.perceive.test_scan_ground_truth import GT_VALIDATOR, _errors, _this_toolchain
from tests.perceive.test_scan_recipes import _page_rasters
from tests.perceive.test_scan_text_layer import _walk

S17_SEEDS = (5000, 5001, 6000, 6001)  # both sizes in each split (calibration 5000-5099, test 6000-6099)
L5_SEEDS = (5000, 5001, 5002, 5003, 6000, 6001, 6002, 6003)  # calibration, and 6000-6003: read, retired for L5 tests (N81)


def _s17_height(seed: int) -> float:
    return 841.68 if seed % 2 == 0 else 841.44


def _region_px(top: float, bottom: float, h_pt: float, scale: float) -> int:
    """A region's height in px at a given render scale, its edges rounded."""
    return round(bottom * scale) - round(top * scale)


# ----------------------------------------------------------------- the flip line


def test_flip_line_matches_the_root_cause():
    """y* = 0.5 / (ceil(3 h) / h - 3): 438.4 pt at 841.68, 618.7 pt at 841.44, and
    beyond the page on A4, which is why no A4 page ever tripped it."""
    assert round(G.ocr_flip_line_pt(841.68), 1) == 438.4
    assert round(G.ocr_flip_line_pt(841.44), 1) == 618.7
    a4 = G.ocr_flip_line_pt(G.A4_PT[1])
    assert round(a4, 1) == 1275.6 and a4 > G.A4_PT[1]
    assert G.ocr_flip_line_pt(842.0) == math.inf  # 3 h whole: the canvas does not round up
    h = 841.68
    s = math.ceil(3 * h) / h
    assert math.ceil(3 * h) == 2526 and round(s, 7) == 3.0011406
    # S1's example region [46, 75, 448, 760] (pt, from the top) crosses y*
    assert _region_px(75, 760, h, s) == 2056 and _region_px(75, 760, h, 3) == 2055
    # a region wholly above y* keeps its height
    assert _region_px(75, 400, h, s) == _region_px(75, 400, h, 3)


def test_s17_sizes_are_whole_rasters_at_300_dpi():
    for (w, h), px in zip(G.S17_SIZES, ((2480, 3507), (2480, 3506)), strict=True):
        assert (G.round_half_up(w * 300 / 72), G.round_half_up(h * 300 / 72)) == px
        assert (px[0] * 72 / 300, px[1] * 72 / 300) == pytest.approx((w, h), abs=1e-9)


# ----------------------------------------------------------------- S17's documents


@pytest.mark.parametrize("seed", S17_SEEDS)
def test_s17_page_1_is_off_a4_and_page_2_is_a4(scan_doc, seed):
    gt = scan_doc("S17", "office", seed).gt
    p1, p2 = gt["pages"]
    h = _s17_height(seed)
    raster = [2480, 3507] if seed % 2 == 0 else [2480, 3506]
    assert p1["size_design_pt"] == p1["mediabox_pt"] == p1["size_scan_pt"] == [595.2, h]
    assert p1["frame_check"]["size_expected_pt"] == [595.2, h]
    assert p1["frame_check"]["rotation_expected"] == 0 and p1["raster_px"] == raster
    assert p1["recipes"] == ["R02", "R20"] and p1["route_reference"] == "perceive"
    assert p2["mediabox_pt"] == [G.q2(G.A4_PT[0]), G.q2(G.A4_PT[1])] and p2["raster_px"] == [2480, 3508]
    assert p2["recipes"] == ["R02"]
    assert gt["generator"]["recipe"] == "S17" and gt["generator"]["seed"] == seed


@pytest.mark.parametrize("seed", S17_SEEDS)
def test_s17_pdf_carries_the_exact_mediabox(scan_doc, seed):
    pypdf = pytest.importorskip("pypdf")
    d = scan_doc("S17", "office", seed)
    raw = d.pdf_path.read_bytes()
    h = _s17_height(seed)
    assert re.findall(rb"/MediaBox \[[^\]]*\]", raw) == [f"/MediaBox [0 0 595.2 {h}]".encode(),
                                                          b"/MediaBox [0 0 595.276 841.89]"]
    reader = pypdf.PdfReader(d.pdf_path)
    assert [float(v) for v in reader.pages[0].mediabox] == [0.0, 0.0, 595.2, h]
    assert all(pg.get("/Rotate", 0) == 0 for pg in reader.pages)


@pytest.mark.parametrize("seed", S17_SEEDS)
def test_s17_paragraph_crosses_the_flip_line(scan_doc, seed):
    """One truth paragraph of 12 lines spans y*, at least 60 pt above and below it,
    in the design frame and in the scan frame (the build asserts 20 pt)."""
    p1 = scan_doc("S17", "office", seed).gt["pages"][0]
    y_star = G.ocr_flip_line_pt(_s17_height(seed))
    assert len(p1["paragraphs"]) == 1
    para = p1["paragraphs"][0]
    lines = {ln["id"]: ln for ln in p1["lines"]}
    member = [lines[i] for i in para["line_ids"]]
    assert len(member) == G.R20_LINES and para["spans_pages"] == [1]
    assert all(ln["role"] == "body" for ln in member)
    for frame in ("bbox_design_pt", "bbox_scan_pt"):
        top = min(ln[frame][1] for ln in member)
        bottom = max(ln[frame][3] for ln in member)
        assert top <= y_star - 60 and bottom >= y_star + 60, (frame, top, bottom, y_star)
    # body text above the paragraph, and below it down to the footer
    body = [ln for ln in p1["lines"] if ln["role"] == "body" and ln["id"] not in para["line_ids"]]
    assert any(ln["bbox_design_pt"][3] < y_star - 60 for ln in body)
    assert any(ln["bbox_design_pt"][1] > y_star + 60 for ln in body)


@pytest.mark.parametrize("seed", S17_SEEDS[:2])
def test_s17_truth_matches_the_schema(scan_doc, seed):
    errs = _errors(GT_VALIDATOR, scan_doc("S17", "office", seed).gt)
    assert not errs, "\n".join(errs[:8])


def test_s17_doc_id_and_twin_free():
    assert G.SCAN_RECIPES["S17"].storage == "upright" and G.SCAN_RECIPES["S17"].twin_of is None
    assert G.parse_doc_id("syn_S17_office_s5001") == ("S17", "office", 5001)


# ----------------------------------------------------------------- R20's guards


def test_r20_refuses_a_paragraph_that_does_not_cross():
    def line(top, bottom):
        return {"box": [56.7, top, 500.0, bottom]}

    G.r20_check_crossing([line(400, 412), line(470, 482)], 438.4)  # crosses by 38.4 and 43.6 pt
    for lines in ([], [line(300, 312), line(410, 422)], [line(430, 442), line(500, 512)]):
        with pytest.raises(G.ScanGenError, match="R20"):
            G.r20_check_crossing(lines, 438.4)


def test_r20_refuses_a_flip_line_without_room(scan_fonts):
    """On A4, y* lies beyond the page; near the footer the paragraph cannot reach
    below it: both are refused, not drawn."""
    st = G.Stream(1, "content:test:r20")
    for y_star in (G.ocr_flip_line_pt(G.A4_PT[1]), G.A4_PT[1] - 80.0, 100.0):
        page = G.DesignPage(scan_fonts, "en", tag="1")
        with pytest.raises(G.ScanGenError, match="no room"):
            G.r20_crossing_paragraph(page, st, "en", y_star)


def test_r20_paragraph_moved_off_the_line_is_refused(scan_fonts):
    """Mutation: the paragraph drawn for one y* does not pass the check at another."""
    page = G.DesignPage(scan_fonts, "en", tag="1", size=G.S17_SIZES[0])
    y_star = G.ocr_flip_line_pt(page.h_pt)
    g = G.r20_crossing_paragraph(page, G.Stream(1, "content:test:r20"), "en", y_star)
    lines = [ln for ln in page.lines if ln["_key"] in g["line_keys"]]
    G.r20_check_crossing(lines, y_star)
    with pytest.raises(G.ScanGenError, match="R20"):
        G.r20_check_crossing(lines, y_star + 120.0)


def test_size_override_refuses_landscape(scan_fonts):
    with pytest.raises(G.ScanGenError, match="landscape"):
        G.DesignPage(scan_fonts, "en", landscape=True, size=G.S17_SIZES[0])
    page = G.DesignPage(scan_fonts, "en", size=G.S17_SIZES[1])
    assert (page.w_pt, page.h_pt, page.wpx, page.hpx) == (595.2, 841.44, 2480, 3506)


# ----------------------------------------------------------------- L5 case (i): S13f and S13g


def _apply(m, x, y):
    a, b, c, d, e, f = m
    return a * x + b * y + c, d * x + e * y + f


def _inverse(m):
    a, b, c, d, e, f = m
    det = a * e - b * d
    return [e / det, -b / det, (b * f - c * e) / det, -d / det, a / det, (c * d - a * f) / det]


def _aabb(m, box):
    pts = [_apply(m, x, y) for x in (box[0], box[2]) for y in (box[1], box[3])]
    return [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)]


def _check_design_box_maps_back(page, ln):
    """A line drawn by the PDF: its design box is its scan box mapped back through
    the inverse of affine_design_to_scan (q2 boxes, q6 affine: 0.02 pt)."""
    back = _aabb(_inverse(page["affine_design_to_scan"]), ln["bbox_scan_pt"])
    assert ln["bbox_design_pt"] == pytest.approx(back, abs=0.02), (ln["id"], back)


def _layer_split(page):
    tl = page["text_layer"]
    return ([ll for ll in tl["layer_lines"] if ll["render_mode"] == 3],
            [ll for ll in tl["layer_lines"] if ll["render_mode"] == 0])


@pytest.mark.parametrize("seed", L5_SEEDS)
def test_s13f_routes_on_r1_with_visible_lines_over_the_scan(scan_doc, seed):
    gt = scan_doc("S13f", "office", seed).gt
    (page,) = gt["pages"]
    ri, tl = page["rule_inputs"], page["text_layer"]
    assert page["recipes"] == ["R17"] and page["route_reference"] == "perceive"
    assert 0.5 <= ri["mode3_char_share"] <= 0.98
    assert ri["max_image_cover"] == 1.0 and ri["layer_occluded"] is False
    assert tl["quality"] == "poor" and tl["render_mode"] == 3 and tl["occluded_by_image"] is False
    hidden, visible = _layer_split(page)
    assert 1 <= len(visible) <= 4 and hidden
    lines = {ln["id"]: ln for ln in page["lines"]}
    overlay = [ln for ln in page["lines"] if ln["font"]["family"] == "Courier"]
    assert [ll["claims_line"] for ll in visible] == [ln["id"] for ln in overlay]
    for ll, ln in zip(visible, overlay, strict=True):
        assert ll["text"] == ln["text"] and ln["role"] in ("header", "footer")
        assert ln["font"] == {"family": "Courier", "size_pt": G.OVERLAY_SIZE, "weight": "regular"}
        assert ln["angle_deg"] == 0.0  # PDF text: the scan's skew does not apply
        assert ln["bbox_scan_pt"] == ln["bbox_unrotated_pt"] == ll["bbox_scan_pt"]
        _check_design_box_maps_back(page, ln)  # the frame rule of every truth line
        assert ln["struck_by"] is None and ln["occluded_by"] == []
    assert all(lines[ll["claims_line"]]["font"]["family"] != "Courier" for ll in hidden)
    n_hidden = sum(len(ll["text"]) for ll in hidden)
    n_visible = sum(len(ll["text"]) for ll in visible)
    assert abs(ri["mode3_char_share"] - G.q6(n_hidden / (n_hidden + n_visible))) <= 1e-12
    # slots: a legend at the top always; then a Bates number, the page number, a second legend
    texts = [ln["text"] for ln in overlay]
    assert re.fullmatch(r"(?:[A-Z ]+ )?No\. \d+", texts[0].replace(" - ", " "))
    if len(texts) > 1:
        assert re.fullmatch(r"SYN\d{7}", texts[1])
    if len(texts) > 2:
        assert texts[2] == G.OVERLAY_PAGE


@pytest.mark.parametrize("seed", L5_SEEDS)
def test_s13g_stays_native_with_a_minority_copied_in_mode_3(scan_doc, seed):
    gt = scan_doc("S13g", "office", seed).gt
    (page,) = gt["pages"]
    ri, tl = page["rule_inputs"], page["text_layer"]
    assert page["recipes"] == ["R17"] and page["route_reference"] == "native"
    assert 0.02 <= ri["mode3_char_share"] < 0.5
    assert ri["max_image_cover"] == 1.0 and ri["layer_occluded"] is False
    assert tl["quality"] == "native" and tl["render_mode"] == 0 and tl["injected_errors"] == []
    hidden, visible = _layer_split(page)
    assert [ll["text"] for ll in visible] == [ln["text"] for ln in page["lines"]]
    by_line = {ll["claims_line"]: ll for ll in visible}
    assert 0 < len(hidden) < len(visible)
    for ll in hidden:  # an exact copy, over its own line
        assert ll["text"] == by_line[ll["claims_line"]]["text"]
        assert ll["bbox_scan_pt"] == by_line[ll["claims_line"]]["bbox_scan_pt"]
    assert len({ll["claims_line"] for ll in hidden}) == len(hidden)
    n_hidden = sum(len(ll["text"]) for ll in hidden)
    n_visible = sum(len(ll["text"]) for ll in visible)
    assert abs(ri["mode3_char_share"] - G.q6(n_hidden / (n_hidden + n_visible))) <= 1e-12


@pytest.mark.parametrize("recipe", ["S13f", "S13g", "S13h"])
@pytest.mark.parametrize("seed", L5_SEEDS)
def test_l5_rule_inputs_recomputed_from_the_content_stream(scan_doc, recipe, seed):
    """P-S4.25 on the new pages: the shares and the cover, from pypdf's operators."""
    d = scan_doc(recipe, "office", seed)
    (page,), (wp,) = d.gt["pages"], _walk(d.pdf_path)
    ri = page["rule_inputs"]
    _x0, _y0, w, h = wp["mediabox"]
    shown = sum(len(tx[0]) for tx in wp["texts"])
    hidden = sum(len(tx[0]) for tx in wp["texts"] if tx[1] == 3)
    assert abs(hidden / shown - ri["mode3_char_share"]) <= 1e-6
    cover = max((min(r[2], w) - max(r[0], 0.0)) * (min(r[3], h) - max(r[1], 0.0)) / (w * h) for r, _o in wp["images"])
    assert abs(cover - ri["max_image_cover"]) <= 1e-6
    # the text is drawn after the image: nothing is under it
    assert all(o > max(oi for _r, oi in wp["images"]) for *_rest, o in wp["texts"])


def test_l5_shares_spread_over_their_ranges(scan_doc):
    f = sorted(scan_doc("S13f", "office", s).gt["pages"][0]["rule_inputs"]["mode3_char_share"] for s in L5_SEEDS)
    g = sorted(scan_doc("S13g", "office", s).gt["pages"][0]["rule_inputs"]["mode3_char_share"] for s in L5_SEEDS)
    assert f[0] < 0.6 and f[-1] > 0.9 and g[0] < 0.1 and g[-1] > 0.4
    counts = {len(_layer_split(scan_doc("S13f", "office", s).gt["pages"][0])[1]) for s in L5_SEEDS}
    assert counts == {1, 2, 3, 4}


@pytest.mark.parametrize("recipe", ["S13f", "S13g"])
def test_l5_truth_matches_the_schema(scan_doc, recipe):
    errs = _errors(GT_VALIDATOR, scan_doc(recipe, "office", L5_SEEDS[0]).gt)
    assert not errs, "\n".join(errs[:8])


def test_s13f_visible_lines_are_not_in_the_raster(scan_doc):
    """The stored image is blank paper under every visible line (clean preset):
    the lines are drawn by the PDF, not scanned."""
    np = pytest.importorskip("numpy")
    d = scan_doc("S13f", "clean", L5_SEEDS[0])
    (page,) = d.gt["pages"]
    (raster,) = _page_rasters(d.pdf_path.read_bytes(), d.gt)
    arr = np.asarray(raster.convert("L"))
    a, b, c, dd, e, f = page["affine_design_to_scanpx"]
    overlay = [ln for ln in page["lines"] if ln["font"]["family"] == "Courier"]
    assert overlay
    for ln in overlay:
        x0, y0, x1, y1 = ln["bbox_design_pt"]
        px0, py0 = int(a * x0 + b * y0 + c), int(dd * x0 + e * y0 + f)
        px1, py1 = int(math.ceil(a * x1 + b * y1 + c)), int(math.ceil(dd * x1 + e * y1 + f))
        assert arr[py0:py1, px0:px1].size and arr[py0:py1, px0:px1].min() >= 128, ln["text"]
    # non-vacuity: the scanned title is ink
    title = next(ln for ln in page["lines"] if ln["role"] == "title")
    x0, y0, x1, y1 = title["bbox_design_pt"]
    assert arr[int(dd * x0 + e * y0 + f):int(dd * x1 + e * y1 + f), int(a * x0 + c):int(a * x1 + c)].min() < 128


def test_legend_is_exact_and_distinct():
    for n in range(G.OVERLAY_LEGEND[0], G.OVERLAY_LEGEND[1] + 1):
        for s in range(20):
            out = G._legend(G.Stream(s, "legend:test"), n)
            assert len(out) == n and re.search(r"No\. \d{1,11}$", out), out
            prefix = out.rsplit("No. ", 1)[0].strip()
            phrases = prefix.split(" - ") if prefix else []
            assert all(ph in G.LEGENDS for ph in phrases), out
            assert len(phrases) == len(set(phrases)), out
    for n in (G.OVERLAY_LEGEND[0] - 1, G.OVERLAY_LEGEND[1] + 1):
        with pytest.raises(G.ScanGenError, match="legend"):
            G._legend(G.Stream(1, "legend:test"), n)


def test_overlay_counts_carry_every_reachable_total():
    lo, hi = G.OVERLAY_LEGEND
    top = 2 * hi + 10 + len(G.OVERLAY_PAGE)
    for v in range(lo, top + 1):
        for s in range(5):
            counts = G._overlay_counts(G.Stream(s, "counts:test"), v)
            assert sum(counts) == v and 1 <= len(counts) <= 4
            assert lo <= counts[0] <= hi and (len(counts) < 4 or lo <= counts[3] <= hi)
            assert counts[1:3] == [10, len(G.OVERLAY_PAGE)][:len(counts) - 1]
    for v in (lo - 1, top + 1):
        with pytest.raises(G.ScanGenError, match="S13f"):
            G._overlay_counts(G.Stream(1, "counts:test"), v)


# ----------------------------------------------------------------- L5 cases (ii) and (iii): S13h, S13i, S13j

A4_Q2 = [G.q2(G.A4_PT[0]), G.q2(G.A4_PT[1])]
LETTER_Q2 = [612.0, 792.0]
R2_G2 = 0.5625712385228474  # G2's R2, kept by GC54: S2's IMAGE_COVER_THRESHOLD (contract.py, blob c3c4d2d5 at 61e823c4)


def _one_image(wp):
    (rect, order), = wp["images"]
    return rect, order


def _rect_top_left(rect, h):
    """An image rect in user space (y up) as (x0, top, x1, bottom) from the page's top."""
    x0, y0, x1, y1 = rect
    return x0, h - y1, x1, h - y0


def _within(box, frame, eps=0.01):
    return frame[0] - eps <= box[0] and box[2] <= frame[2] + eps and frame[1] - eps <= box[1] and box[3] <= frame[3] + eps


def _clear_of(box, frame):
    return box[3] <= frame[1] or box[1] >= frame[3] or box[2] <= frame[0] or box[0] >= frame[2]


def _check_affine_from_file(page, rect, h):
    """affine_design_to_scan = (raster px -> page pt, the placement read from the
    file) composed with affine_design_to_scanpx."""
    x0, top, x1, bottom = _rect_top_left(rect, h)
    w_px, h_px = page["raster_px"]
    sx, sy = (x1 - x0) / w_px, (bottom - top) / h_px
    a, b, c, d, e, f = page["affine_design_to_scanpx"]
    expect = [sx * a, sx * b, x0 + sx * c, sy * d, sy * e, top + sy * f]
    assert page["affine_design_to_scan"] == pytest.approx(expect, abs=2e-5)


def _covered_from_file(wp):
    """covered_char_share's two counts, from pypdf's operators: a character's box is
    its line's box cut into equal advances (Courier, one Tz per line); it is covered
    when it lies wholly inside an image placement drawn after it."""
    covered = shown = 0
    for text, _mode, (x0, y0, _x1, y1), adv, order in wp["texts"]:
        for i in range(len(text)):
            c0, c1 = x0 + i * adv, x0 + (i + 1) * adv
            shown += 1
            covered += any(o > order and r[0] <= c0 and c1 <= r[2] and r[1] <= y0 and y1 <= r[3] for r, o in wp["images"])
    return covered, shown


@pytest.mark.parametrize("recipe", ["S13h", "S13i"])
@pytest.mark.parametrize("seed", L5_SEEDS)
def test_placed_scan_frames(scan_doc, recipe, seed):
    """Every frame of a placed scan, against the file: the page is the MediaBox
    (even seeds: the design's own size; odd seeds: the other of A4 and Letter); the
    raster is the design's at 300 dpi; one image, centred, aspect kept; the affine
    is the placement composed with the raster's; scanned lines lie in the image."""
    d = scan_doc(recipe, "office", seed)
    (page,), (wp,) = d.gt["pages"], _walk(d.pdf_path)
    design, mb = page["size_design_pt"], page["mediabox_pt"]
    assert design in (A4_Q2, LETTER_Q2) and mb in (A4_Q2, LETTER_Q2)
    assert (design == mb) == (seed % 2 == 0)
    assert page["size_scan_pt"] == page["frame_check"]["size_expected_pt"] == mb
    assert page["frame_check"]["rotation_expected"] == 0 and page["rotate"] == 0 and page["storage"] == "upright"
    assert page["raster_px"] == [G.round_half_up(v * 300 / 72) for v in (G.A4_PT if design == A4_Q2 else LETTER_Q2)]
    assert wp["mediabox"][2:] == pytest.approx(mb, abs=0.01)
    rect, _order = _one_image(wp)
    w, h = wp["mediabox"][2:]
    x0, y0, x1, y1 = rect
    assert 0 <= x0 and 0 <= y0 and x1 <= w and y1 <= h
    assert abs(x0 + x1 - w) <= 1e-3 and abs(y0 + y1 - h) <= 1e-3  # centred
    assert abs((x1 - x0) / (y1 - y0) - page["raster_px"][0] / page["raster_px"][1]) <= 1e-3  # aspect kept
    assert abs((x1 - x0) * (y1 - y0) / (w * h) - page["rule_inputs"]["max_image_cover"]) <= 1e-6
    _check_affine_from_file(page, rect, h)
    image = _rect_top_left(rect, h)
    for ln in page["lines"]:
        if ln["font"]["family"] == "Courier":  # S13i's visible lines: in the border, drawn by the PDF
            assert _clear_of(ln["bbox_scan_pt"], image), ln["id"]
            _check_design_box_maps_back(page, ln)
        else:  # scanned: D maps the design box onto the scan box, inside the image
            assert _within(ln["bbox_scan_pt"], image), ln["id"]
            assert ln["bbox_scan_pt"] == pytest.approx(_aabb(page["affine_design_to_scan"], ln["bbox_design_pt"]), abs=0.02)
            assert not ln.get("clipped")


@pytest.mark.parametrize("seed", L5_SEEDS)
def test_s13h_routes_on_r1_with_a_drawn_cover(scan_doc, seed):
    page = scan_doc("S13h", "office", seed).gt["pages"][0]
    ri, tl = page["rule_inputs"], page["text_layer"]
    assert page["recipes"] == ["R17"] and page["route_reference"] == "perceive"
    assert ri["mode3_char_share"] == 1.0 and 0.2 <= ri["max_image_cover"] <= 0.99
    assert ri["layer_occluded"] is False and "covered_char_share" not in ri
    assert tl["quality"] == "poor" and tl["render_mode"] == 3 and tl["occluded_by_image"] is False


def test_placed_scans_spread_over_both_mismatches_and_r2(scan_doc):
    """Both mismatch directions occur in each block of seeds, and S13h's cover falls on both
    sides of G2's fitted R2 (S2's ruling: [0.2, 0.99], so that a test draw can)."""
    pairs = {(tuple(p["size_design_pt"]), tuple(p["mediabox_pt"]))
             for s in L5_SEEDS[4:] for p in scan_doc("S13h", "office", s).gt["pages"]}
    assert pairs == {(tuple(A4_Q2), tuple(A4_Q2)), (tuple(A4_Q2), tuple(LETTER_Q2)), (tuple(LETTER_Q2), tuple(A4_Q2))}
    covers = [scan_doc("S13h", "office", s).gt["pages"][0]["rule_inputs"]["max_image_cover"] for s in L5_SEEDS]
    assert min(covers) < R2_G2 < max(covers)
    for half in (L5_SEEDS[:4], L5_SEEDS[4:]):
        assert any(scan_doc("S13h", "office", s).gt["pages"][0]["rule_inputs"]["max_image_cover"] < R2_G2 for s in half)


@pytest.mark.parametrize("seed", L5_SEEDS)
def test_s13i_routes_on_r1_prime_with_visible_lines_in_the_border(scan_doc, seed):
    d = scan_doc("S13i", "office", seed)
    (page,), (wp,) = d.gt["pages"], _walk(d.pdf_path)
    ri, tl = page["rule_inputs"], page["text_layer"]
    assert page["recipes"] == ["R17"] and page["route_reference"] == "perceive"
    assert 0.5 <= ri["covered_char_share"] <= 0.98 and 0.6 <= ri["max_image_cover"] <= 0.99
    assert ri["mode3_char_share"] == 0.0 and ri["layer_occluded"] is False  # the visible lines are not under it
    assert tl["quality"] == "poor" and tl["render_mode"] == 0 and tl["occluded_by_image"] is False
    hidden, visible = _layer_split(page)
    assert hidden == []  # mode 0 only: the layer is hidden by the image drawn after it
    overlay = [ln for ln in page["lines"] if ln["font"]["family"] == "Courier"]
    assert 1 <= len(overlay) <= 4
    by_id = {ll["claims_line"]: ll for ll in visible}
    rect, img_order = _one_image(wp)
    image = _rect_top_left(rect, wp["mediabox"][3])
    for ln in overlay:
        assert ln["role"] in ("header", "footer") and by_id[ln["id"]]["text"] == ln["text"]
        assert ln["font"] == {"family": "Courier", "size_pt": G.OVERLAY_SIZE, "weight": "regular"}
        assert ln["bbox_scan_pt"][1] >= 0 and ln["bbox_scan_pt"][3] <= wp["mediabox"][3]
    # every layer line not claiming a visible line lies under the image
    under = [ll for ll in visible if ll["claims_line"] not in {ln["id"] for ln in overlay}]
    assert under and all(_within(ll["bbox_scan_pt"], image) for ll in under)
    n_under = sum(len(ll["text"]) for ll in under)
    n_all = sum(len(ll["text"]) for ll in visible)
    assert abs(ri["covered_char_share"] - G.q6(n_under / n_all)) <= 1e-12
    assert all(o < img_order for *_rest, o in wp["texts"])  # the whole layer is drawn before the image


@pytest.mark.parametrize("seed", L5_SEEDS)
def test_s13j_stays_native_with_a_minority_under_the_patch(scan_doc, seed):
    d = scan_doc("S13j", "office", seed)
    (page,), (wp,) = d.gt["pages"], _walk(d.pdf_path)
    ri, tl = page["rule_inputs"], page["text_layer"]
    assert page["recipes"] == ["R17"] and page["route_reference"] == "native"
    assert 0.02 <= ri["covered_char_share"] < 0.5 and 0.6 <= ri["max_image_cover"] <= G.S13J_COVER[1]
    assert ri["mode3_char_share"] == 0.0 and ri["layer_occluded"] is False
    assert tl["quality"] == "native" and tl["render_mode"] == 0 and tl["injected_errors"] == []
    assert page["affine_design_to_scan"] == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    rect, img_order = _one_image(wp)
    w, h = wp["mediabox"][2:]
    patch = _rect_top_left(rect, h)
    assert patch[0] == 0.0 and patch[2] == pytest.approx(w, abs=1e-3) and patch[3] == pytest.approx(G.S13J_BOTTOM, abs=1e-3)
    assert abs(page["raster_px"][1] - (patch[3] - patch[1]) * 150 / 72) <= 0.5  # the patch, at 150 dpi
    assert page["raster_px"][0] == G.round_half_up(w * 150 / 72)
    _check_affine_from_file(page, rect, h)
    assert all(o < img_order for *_rest, o in wp["texts"])  # pasted after the text
    hidden, visible = _layer_split(page)
    assert hidden == []
    assert [ll["text"] for ll in visible if ll["claims_line"]] == [ln["text"] for ln in page["lines"]]
    under = [ll for ll in visible if ll["claims_line"] is None]
    assert under and all(_within(ll["bbox_scan_pt"], patch) for ll in under)
    assert all(_clear_of(ln["bbox_scan_pt"], patch) for ln in page["lines"])  # every truth line stays visible
    n_under = sum(len(ll["text"]) for ll in under)
    assert abs(ri["covered_char_share"] - G.q6(n_under / sum(len(ll["text"]) for ll in visible))) <= 1e-12


@pytest.mark.parametrize("recipe", ["S13i", "S13j"])
@pytest.mark.parametrize("seed", L5_SEEDS)
def test_covered_share_recomputed_from_the_file(scan_doc, recipe, seed):
    """P-S4.25 for R1': covered_char_share from pypdf's operators, per character."""
    d = scan_doc(recipe, "office", seed)
    (page,), (wp,) = d.gt["pages"], _walk(d.pdf_path)
    covered, shown = _covered_from_file(wp)
    ri = page["rule_inputs"]
    assert abs(covered / shown - ri["covered_char_share"]) <= 1e-6
    assert abs(sum(len(tx[0]) for tx in wp["texts"] if tx[1] == 3) / shown - ri["mode3_char_share"]) <= 1e-6
    rect, _o = _one_image(wp)
    w, h = wp["mediabox"][2:]
    assert abs((rect[2] - rect[0]) * (rect[3] - rect[1]) / (w * h) - ri["max_image_cover"]) <= 1e-6


def test_covered_shares_spread_over_their_ranges(scan_doc):
    i = sorted(scan_doc("S13i", "office", s).gt["pages"][0]["rule_inputs"]["covered_char_share"] for s in L5_SEEDS)
    j = sorted(scan_doc("S13j", "office", s).gt["pages"][0]["rule_inputs"]["covered_char_share"] for s in L5_SEEDS)
    assert i[0] < 0.6 and i[-1] > 0.85 and j[0] < 0.25 and j[-1] > 0.4


@pytest.mark.parametrize("recipe", ["S13h", "S13i", "S13j"])
@pytest.mark.parametrize("seed", (5001, 5003))
def test_l5_placed_truth_matches_the_schema(scan_doc, recipe, seed):
    errs = _errors(GT_VALIDATOR, scan_doc(recipe, "office", seed).gt)
    assert not errs, "\n".join(errs[:8])


def test_covered_share_key_only_on_s13i_and_s13j(scan_doc):
    """Schema amendment set_g3-A: the key is optional and emitted on the new
    recipes' pages only; no G2 truth changes (S13d keeps its three keys)."""
    for recipe, has in (("S13i", True), ("S13j", True), ("S13h", False), ("S13f", False), ("S13g", False),
                        ("S13d", False)):
        for page in scan_doc(recipe, "office", L5_SEEDS[0]).gt["pages"]:
            assert ("covered_char_share" in page["rule_inputs"]) is has, recipe
    s13d = scan_doc("S13d", "office", 1).gt["pages"]
    assert all(set(p["rule_inputs"]) == {"mode3_char_share", "max_image_cover", "layer_occluded"} for p in s13d)
    ri = GT_VALIDATOR.schema["$defs"]["page"]["properties"]["rule_inputs"]
    assert "covered_char_share" in ri["properties"] and "covered_char_share" not in ri["required"]
    assert ri["additionalProperties"] is False and "set_g3-A" in ri["description"]


def test_placed_geometry_refuses_an_unreachable_cover():
    """The cover is capped by what fits; a range above the cap is refused, not drawn."""
    from types import SimpleNamespace

    st = G.Stream(1, "geometry:test")
    G._placed_geometry(SimpleNamespace(seed=0), st, G.S13H_COVER)
    for seed, cover, border in ((1, (0.95, 0.99), 0.0), (3, (0.95, 0.99), 0.0), (0, (0.6, 0.99), 200.0)):
        with pytest.raises(G.ScanGenError, match="cover"):
            G._placed_geometry(SimpleNamespace(seed=seed), st, cover, border)


# ----------------------------------------------------------------- L5 case (iv): S13k, S13l

CASE_IV = ("S13k", "S13l")


def _type3_lines(page):
    return [ln for ln in page["lines"] if ln["font"]["family"] != "Courier"]


def _shown(pdf_path):
    """The page's font dictionaries and, per Tj, (font name, size, Tm, codes), from
    pypdf's operators."""
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import ContentStream

    reader = pypdf.PdfReader(str(pdf_path))
    page = reader.pages[0]
    fonts = {str(k): v.get_object() for k, v in page["/Resources"]["/Font"].items()}
    out, name, size, tm = [], None, None, None
    for operands, op in ContentStream(page.get_contents(), reader).operations:
        if op == b"Tf":
            name, size = str(operands[0]), float(operands[1])
        elif op == b"Tm":
            tm = [float(v) for v in operands]
        elif op == b"Tj":
            raw = operands[0].original_bytes if hasattr(operands[0], "original_bytes") else bytes(operands[0])
            out.append((name, size, tm, bytes(raw)))
    return fonts, out, [float(v) for v in page.mediabox]


def _unmapped_from_cmap(pdf_path):
    """S2's chars_unmapped and chars_shown, through pypdf 6.17.0's
    _cmap.get_encoding (the function the native extraction builds fonts from): a
    code is unmapped when /ToUnicode gives it nothing (or U+FFFD) and its
    encoding entry is a glyph name pypdf kept as written (outside the Adobe Glyph
    List) or U+FFFD."""
    from pypdf._cmap import get_encoding

    fonts, shown, _mb = _shown(pdf_path)
    maps = {name: get_encoding(font) for name, font in fonts.items()}
    unmapped = total = 0
    for name, _size, _tm, codes in shown:
        enc, umap = maps[name]
        for code in codes:
            total += 1
            raw = enc.get(code) if isinstance(enc, dict) else bytes([code]).decode(enc, "surrogatepass")
            if raw in umap:
                unmapped += not umap[raw] or umap[raw] == "\ufffd"
            else:
                unmapped += raw is None or (len(raw) > 1 and raw.startswith("/")) or raw == "\ufffd"
    return unmapped, total


@pytest.mark.parametrize("recipe", CASE_IV)
@pytest.mark.parametrize("seed", L5_SEEDS)
def test_undecodable_share_recomputed_with_pypdfs_cmap(scan_doc, recipe, seed):
    """The probe's source, exactly: the q6 shares are equal, not close."""
    d = scan_doc(recipe, "office", seed)
    unmapped, shown = _unmapped_from_cmap(d.pdf_path)
    (page,) = d.gt["pages"]
    assert G.q6(unmapped / shown) == page["rule_inputs"]["undecodable_char_share"]
    assert unmapped == sum(len(ln["text"]) for ln in _type3_lines(page))
    assert shown == sum(len(ln["text"]) for ln in page["lines"])  # one code per character, spaces included


@pytest.mark.parametrize("recipe", CASE_IV)
@pytest.mark.parametrize("seed", L5_SEEDS[:4])
def test_type3_font_as_written(scan_doc, recipe, seed):
    """/Differences names /1, /2, ... (S13k) or /s1, /s2, ... (S13l), none in pypdf's
    glyph list; no /ToUnicode; readable extents: /Widths equal to each d1, a
    FontMatrix without skew, a FontBBox. The Courier font is unchanged."""
    from pypdf._codecs import adobe_glyphs

    fonts, _shown_, _mb = _shown(scan_doc(recipe, "office", seed).pdf_path)
    assert set(fonts) == {"/F1", "/T1"}
    f1 = fonts["/F1"]
    assert (f1["/Subtype"], f1["/BaseFont"], f1["/Encoding"]) == ("/Type1", "/Courier", "/WinAnsiEncoding")
    t3 = fonts["/T1"]
    assert t3["/Subtype"] == "/Type3" and "/ToUnicode" not in t3
    assert [float(v) for v in t3["/FontMatrix"]] == [0.001, 0, 0, 0.001, 0, 0]
    diffs = list(t3["/Encoding"]["/Differences"])
    n = len(diffs) - 1
    prefix = "" if recipe == "S13k" else "s"
    assert diffs[0] == 1 and [str(x) for x in diffs[1:]] == [f"/{prefix}{i}" for i in range(1, n + 1)]
    assert not any(str(x) in adobe_glyphs for x in diffs[1:])
    assert (t3["/FirstChar"], t3["/LastChar"], len(t3["/Widths"])) == (1, n, n)
    procs = t3["/CharProcs"]
    assert sorted(str(k) for k in procs) == sorted(str(x) for x in diffs[1:])
    payloads = []
    for name, w in zip(diffs[1:], t3["/Widths"], strict=True):
        data = procs[name].get_object().get_data().decode("ascii")
        assert float(data.split()[0]) == float(w) and data.split()[6] == "d1", data[:60]
        if " ID " in data:
            payloads.append(data.split(" ID ", 1)[1])
    assert len(payloads) == len(set(payloads))  # every visible glyph its own bitmap: no .notdef stands in
    bbox = [float(v) for v in t3["/FontBBox"]]
    assert bbox[1] < 0 < bbox[3] and bbox[0] < bbox[2]


@pytest.mark.parametrize("recipe", CASE_IV)
@pytest.mark.parametrize("seed", L5_SEEDS[:4])
def test_type3_line_boxes_from_the_file(scan_doc, recipe, seed):
    """Each Type3 line's box: advances from /Widths at Tz 100, the band from
    /FontBBox, at the Tm written (the probe reads the same numbers)."""
    d = scan_doc(recipe, "office", seed)
    fonts, shown, mb = _shown(d.pdf_path)
    t3 = fonts["/T1"]
    widths = [float(w) for w in t3["/Widths"]]
    _l, desc, _r, asc = (float(v) / 1000.0 for v in t3["/FontBBox"])
    boxes = []
    for name, size, tm, codes in shown:
        if name == "/T1":
            x, yb = tm[4], tm[5]
            adv = sum(widths[c - 1] for c in codes) * size / 1000.0
            boxes.append([x, mb[3] - (yb + asc * size), x + adv, mb[3] - (yb + desc * size)])
    lines = _type3_lines(d.gt["pages"][0])
    assert len(boxes) == len(lines) >= 1
    for box, ln in zip(boxes, lines, strict=True):
        assert ln["bbox_scan_pt"] == pytest.approx(box, abs=0.006)
        assert ln["bbox_design_pt"] == ln["bbox_scan_pt"] == ln["bbox_unrotated_pt"]


@pytest.mark.parametrize("seed", L5_SEEDS)
def test_s13k_reference_perceive_with_most_text_undecodable(scan_doc, seed):
    """Body lines from the top are in the Type3 font; the title, the page number
    and the label stay in Courier, and only they are layer lines."""
    (page,) = scan_doc("S13k", "office", seed).gt["pages"]
    ri, tl = page["rule_inputs"], page["text_layer"]
    assert page["recipes"] == ["R17"] and page["route_reference"] == "perceive"
    assert 0.25 <= ri["undecodable_char_share"] <= 1.0
    assert ri["mode3_char_share"] == 0.0 and ri["max_image_cover"] == 0.0 and ri["layer_occluded"] is False
    assert "covered_char_share" not in ri and page["raster_px"] is None
    assert tl["quality"] == "native" and tl["render_mode"] == 0 and tl["injected_errors"] == []
    t3 = _type3_lines(page)
    body = [ln for ln in page["lines"] if ln["role"] == "body"]
    assert t3 == body[:len(t3)] and t3  # a prefix of the body, top-down
    assert all(ln["font"] == {"family": "DejaVu Sans", "size_pt": 10.0, "weight": "regular"} for ln in t3)
    courier = [ln for ln in page["lines"] if ln not in t3]
    assert {ln["role"] for ln in courier} >= {"title", "footer", "label"}
    assert any(ln["text"] == G.OVERLAY_PAGE for ln in courier)
    assert [ll["claims_line"] for ll in tl["layer_lines"]] == [ln["id"] for ln in courier]
    assert all(ll["text"] == ln["text"] for ll, ln in zip(tl["layer_lines"], courier, strict=True))
    n3 = sum(len(ln["text"]) for ln in t3)
    assert ri["undecodable_char_share"] == G.q6(n3 / sum(len(ln["text"]) for ln in page["lines"]))


@pytest.mark.parametrize("seed", L5_SEEDS)
def test_s13l_stays_native_with_a_few_symbols(scan_doc, seed):
    """A checklist: Courier labels, and on the same row, in the symbols' column, a
    run of symbols and spaces in the Type3 font."""
    (page,) = scan_doc("S13l", "office", seed).gt["pages"]
    ri, tl = page["rule_inputs"], page["text_layer"]
    assert page["recipes"] == ["R17"] and page["route_reference"] == "native"
    assert 0.005 <= ri["undecodable_char_share"] < 0.25
    assert ri["mode3_char_share"] == 0.0 and ri["max_image_cover"] == 0.0 and page["raster_px"] is None
    assert tl["quality"] == "native" and tl["render_mode"] == 0
    t3 = _type3_lines(page)
    labels = {ln["bbox_design_pt"][1]: ln for ln in page["lines"] if ln["text"] in G.CHECK_LABELS[
        scan_doc("S13l", "office", seed).gt["document"]["language"]]}
    assert t3
    for ln in t3:
        cells = ln["text"].split(" ")
        assert all(c in G.S13L_SYMBOLS for c in cells) and " ".join(cells) == ln["text"]
        assert ln["bbox_scan_pt"][0] == pytest.approx(56.7 + G.S13L_COLUMN, abs=0.01)
        row = min(labels, key=lambda top: abs(top - ln["bbox_design_pt"][1]))
        assert abs(row - ln["bbox_design_pt"][1]) <= 3.0  # a label on the same row
    claimed = {ll["claims_line"] for ll in tl["layer_lines"]}
    assert not claimed & {ln["id"] for ln in t3}
    assert claimed == {ln["id"] for ln in page["lines"]} - {ln["id"] for ln in t3}
    n3 = sum(len(ln["text"]) for ln in t3)
    assert ri["undecodable_char_share"] == G.q6(n3 / sum(len(ln["text"]) for ln in page["lines"]))


@pytest.mark.parametrize("recipe", CASE_IV)
@pytest.mark.parametrize("seed", L5_SEEDS[:4])
def test_type3_text_is_not_extracted(scan_doc, recipe, seed):
    """The toolchain's extractors return no decodable text for the Type3 codes:
    pdfium gives only the codes themselves (no letter, no symbol) inside each
    Type3 line's box, and neither pypdf nor pdfium returns a symbol or a word
    found only in the Type3 lines. The Courier lines are read (non-vacuity)."""
    pypdf = pytest.importorskip("pypdf")
    pdfium = pytest.importorskip("pypdfium2")
    d = scan_doc(recipe, "office", seed)
    (page,) = d.gt["pages"]
    h = page["mediabox_pt"][1]
    t3 = _type3_lines(page)
    courier = [ln for ln in page["lines"] if ln not in t3]
    text_pypdf = pypdf.PdfReader(str(d.pdf_path)).pages[0].extract_text()
    doc = pdfium.PdfDocument(str(d.pdf_path))
    try:
        tp = doc[0].get_textpage()
        text_pdfium = tp.get_text_range()
        for ln in t3:
            x0, y0, x1, y1 = ln["bbox_scan_pt"]
            got = tp.get_text_bounded(left=x0, bottom=h - y1 + 1.0, right=x1, top=h - y0 - 1.0)
            assert got and not any(c.isalnum() or c in G.S13L_SYMBOLS for c in got), (ln["id"], got[:40])
    finally:
        doc.close()
    courier_words = {w for ln in courier for w in ln["text"].split()}
    only = {w for ln in t3 for w in ln["text"].split() if w not in courier_words and len(w) >= 5}
    courier_text = "\n".join(ln["text"] for ln in courier)  # BODY repeats sentences: keep what Courier lacks
    heads = [ln["text"][:20] for ln in t3 if len(ln["text"]) >= 20 and ln["text"][:20] not in courier_text]
    if recipe == "S13k":
        assert only and heads
    for text in (text_pypdf, text_pdfium):
        tokens = set(text.split())
        assert not any(s in text for s in G.S13L_SYMBOLS)
        assert not only & tokens  # whole words: "pièce" may sit inside a Courier "pièces"
        assert not [head for head in heads if head in text]
        seen = [w for w in courier_words if len(w) >= 4]
        assert seen and all(w in text for w in seen)


@pytest.mark.parametrize("recipe", CASE_IV)
def test_type3_glyphs_render(scan_doc, recipe):
    """pdfium draws the glyph bitmaps: ink inside every Type3 line's box."""
    pdfium = pytest.importorskip("pypdfium2")
    np = pytest.importorskip("numpy")
    d = scan_doc(recipe, "office", L5_SEEDS[0])
    doc = pdfium.PdfDocument(str(d.pdf_path))
    try:
        arr = np.asarray(doc[0].render(scale=150 / 72).to_pil().convert("L"))
    finally:
        doc.close()
    k = 150 / 72
    for ln in _type3_lines(d.gt["pages"][0]):
        x0, y0, x1, y1 = (round(v * k) for v in ln["bbox_scan_pt"])
        assert (arr[y0:y1, x0:x1] < 128).sum() > 20 * len(ln["text"].replace(" ", "")), ln["id"]


def test_undecodable_shares_spread_over_their_ranges(scan_doc):
    k = sorted(scan_doc("S13k", "office", s).gt["pages"][0]["rule_inputs"]["undecodable_char_share"] for s in L5_SEEDS)
    sl = sorted(scan_doc("S13l", "office", s).gt["pages"][0]["rule_inputs"]["undecodable_char_share"] for s in L5_SEEDS)
    assert k[0] < 0.5 and k[-1] > 0.9 and sl[0] < 0.1 and sl[-1] > 0.2


@pytest.mark.parametrize("recipe", CASE_IV)
def test_case_iv_truth_matches_the_schema(scan_doc, recipe):
    for seed in (5000, 6001):
        errs = _errors(GT_VALIDATOR, scan_doc(recipe, "office", seed).gt)
        assert not errs, "\n".join(errs[:8])


def test_undecodable_key_only_on_case_iv(scan_doc):
    """Amendment set_g3-A: optional, emitted on S13k and S13l only."""
    for recipe, has in (("S13k", True), ("S13l", True), ("S13f", False), ("S13g", False), ("S13h", False),
                        ("S13i", False), ("S13j", False), ("S13d", False), ("S17", False)):
        for page in scan_doc(recipe, "office", L5_SEEDS[0]).gt["pages"]:
            assert ("undecodable_char_share" in page["rule_inputs"]) is has, recipe
    page_def = GT_VALIDATOR.schema["$defs"]["page"]["properties"]
    ri = page_def["rule_inputs"]
    assert "undecodable_char_share" in ri["properties"] and "undecodable_char_share" not in ri["required"]
    assert "undecodable_char_share" in ri["description"] and "set_g3-A" in page_def["route_reference"]["description"]


def test_type3_font_refuses_names_pypdf_knows_and_empty_sets(scan_fonts):
    """/a1 is a Zapf Dingbats name in the Adobe Glyph List: it would map."""
    font = G.type3_font(scan_fonts, "ab ", "")
    assert font.names == ["/1", "/2", "/3"] and font.codes == {"a": 1, "b": 2, " ": 3}
    assert font.procs[2].split()[6] == b"d1" and b" ID " not in font.procs[2]  # the space: an advance, no mark
    with pytest.raises(G.ScanGenError, match="Glyph List"):
        G.type3_font(scan_fonts, "ab", "a")
    for chars in ("", " "):
        with pytest.raises(G.ScanGenError):
            G.type3_font(scan_fonts, chars, "")


def test_type3_text_needs_its_declared_share(scan_fonts):
    """Mutation: a page with Type3 text that does not declare undecodable_char_share
    is refused, as is a share outside the declared range."""
    for layer_patch, match in (({"undecodable": None}, "does not declare"),
                               ({"undecodable": (0.99, 1.0, True)}, "outside")):
        b = G.DocBuilder(scan_fonts, 5000, "S13k", G.language_of(5000))
        G.doc_s13k(b)
        b.finalize()
        page = b.pages[0]
        page.layer.update(layer_patch)
        G._layer_design(b, page)
        ids: dict[str, str] = {}
        sp = G._native_page(page, doc_key="S13k", seed=5000, file_page=1, ids=ids)
        with pytest.raises(G.ScanGenError, match=match):
            G._attach_layer(sp, page, ids, invisible=True)


# ----------------------------------------------------------------- L6: S01r180, S01r270, S01crop

L6_TWINS = (("S01r180", "rot180key", 180), ("S01r270", "rot270key", 270), ("S01crop", "cropinset", 0))
L6_SEEDS = (1, 5000, 6001)
CROP_MAY_DIFFER = {"affine_design_to_scan", "bbox_scan_pt", "bbox_unrotated_pt", "crop_box_pt", "polygon_scan_pt",
                   "frame_check", "size_scan_pt", "storage"}


@pytest.mark.parametrize("twin,storage,rotate", L6_TWINS)
@pytest.mark.parametrize("seed", L6_SEEDS)
def test_l6_twin_truth_fields_for_s1s_pairing(scan_doc, twin, storage, rotate, seed):
    """S1 pairs on generator.storage, generator.twin_of and generator.seed; its frozen
    pairing regex (S\\d\\d)r_ matches none of the new ids."""
    d = scan_doc(twin, "clean", seed)
    gen = d.gt["generator"]
    assert (gen["recipe"], gen["storage"], gen["twin_of"], gen["seed"]) == (twin, storage, "S01", seed)
    assert gen["recipes"] == list(G.SCAN_RECIPES["S01"].recipes)
    assert d.gt["document"]["doc_id"] == f"syn_{twin}_clean_s{seed}" == d.doc_id
    assert G.twin_key("S01", storage) == twin and G.parse_doc_id(d.doc_id) == (twin, "clean", seed)
    assert not re.search(r"(S\d\d)r_", f"{twin}_")
    assert len(d.gt["pages"]) == 3
    for page in d.gt["pages"]:
        assert page["storage"] == storage and page["rotate"] == rotate
        assert page["frame_check"]["rotation_expected"] == rotate


@pytest.mark.parametrize("twin,k", [("S01r180", 2), ("S01r270", 3)])
@pytest.mark.parametrize("seed", L6_SEEDS)
def test_l6_turned_twins_are_their_base_in_the_display(scan_doc, twin, k, seed):
    """The raster is the base's turned k x 90 degrees counter-clockwise (Pillow
    ROTATE_k), /Rotate (clockwise) restores it, and the truth equals the base's
    outside the storage frame (as P-S4.26 holds for rot90key)."""
    np = pytest.importorskip("numpy")
    a, b = scan_doc("S01", "clean", seed), scan_doc(twin, "clean", seed)
    for pa, pb in zip(a.gt["pages"], b.gt["pages"], strict=True):
        assert _without(pa, _TWIN_MAY_DIFFER) == _without(pb, _TWIN_MAY_DIFFER)
        assert pb["degradations"][-2:] == [{"step": "storage", "storage": pb["storage"], "turn": 90 * k},
                                           pa["degradations"][-1]]
    assert a.gt["sequences"] == b.gt["sequences"] and a.gt["missing_pages"] == b.gt["missing_pages"]
    for ra, rb in zip(_rasters(a.pdf_path.read_bytes()), _rasters(b.pdf_path.read_bytes()), strict=True):
        assert np.array_equal(np.rot90(np.asarray(ra), k), np.asarray(rb))
    assert re.findall(rb"/Rotate (\d+)", b.pdf_path.read_bytes()) == [str(90 * k).encode()] * 3


@pytest.mark.parametrize("seed", L6_SEEDS)
def test_l6_crop_twin_is_its_base_through_an_off_origin_cropbox(scan_doc, seed):
    """CropBox [24 14 w-30 h-18]: the displayed frame's top-left corner sits at
    (24, 18) pt from the MediaBox's (x right, y down). Every scan-frame box and
    polygon moves by (-24, -18); nothing else changes; every box stays inside."""
    np = pytest.importorskip("numpy")
    pypdf = pytest.importorskip("pypdf")
    a, c = scan_doc("S01", "clean", seed), scan_doc("S01crop", "clean", seed)
    il, ib, ir, it = G.CROPINSET_PT
    assert (il, ib, ir, it) == (24.0, 14.0, 30.0, 18.0)
    reader = pypdf.PdfReader(str(c.pdf_path))
    for pg, pa, pc in zip(reader.pages, a.gt["pages"], c.gt["pages"], strict=True):
        w, h = (float(v) for v in pg.mediabox[2:])
        assert [float(v) for v in pg.cropbox] == pytest.approx([il, ib, w - ir, h - it], abs=1e-6)
        assert pg.get("/Rotate", 0) == 0
        assert _without(pa, CROP_MAY_DIFFER) == _without(pc, CROP_MAY_DIFFER)
        cw, ch = G.q2(w - il - ir), G.q2(h - ib - it)
        assert pc["size_scan_pt"] == pc["frame_check"]["size_expected_pt"] == [cw, ch]
        assert pc["crop_box_pt"] == [il, ib, G.q2(w - ir), G.q2(h - it)]
        boxes_a, boxes_c = list(G._scan_boxes(pa)), list(G._scan_boxes(pc))
        assert len(boxes_a) == len(boxes_c) > 10
        for ba, bc in zip(boxes_a, boxes_c, strict=True):
            assert bc == pytest.approx([ba[0] - il, ba[1] - it, ba[2] - il, ba[3] - it], abs=0.011)
            assert -0.01 <= bc[0] and -0.01 <= bc[1] and bc[2] <= cw + 0.01 and bc[3] <= ch + 0.01
        for la, lc in zip(pa["lines"], pc["lines"], strict=True):
            moved = [v for x, y in la["polygon_scan_pt"] for v in (x - il, y - it)]
            assert [v for pt in lc["polygon_scan_pt"] for v in pt] == pytest.approx(moved, abs=0.011)
            assert lc["bbox_unrotated_pt"] == lc["bbox_scan_pt"]  # /Rotate 0: the cropped frame is the display
        da, dc = pa["affine_design_to_scan"], pc["affine_design_to_scan"]
        assert dc == pytest.approx([da[0], da[1], da[2] - il, da[3], da[4], da[5] - it], abs=2e-6)
    for ra, rc in zip(_rasters(a.pdf_path.read_bytes()), _rasters(c.pdf_path.read_bytes()), strict=True):
        assert np.array_equal(np.asarray(ra), np.asarray(rc))


def _centres(page, frame):
    return [((ln[frame][0] + ln[frame][2]) / 2, (ln[frame][1] + ln[frame][3]) / 2) for ln in page["lines"]]


@pytest.mark.parametrize("twin", ["S01r180", "S01r270", "S01crop"])
def test_l6_m1_residual_and_the_wrong_frame(scan_doc, twin):
    """M1's frozen method as the proposal states it: the twin against its base at
    the same seed, the items' median residual in the displayed frame <= 0.5 pt,
    and the wrong frame rejected by > 10 pt (the stored frame for a turn, the
    MediaBox frame for the crop, about 30 pt)."""
    a, b = scan_doc("S01", "clean", 1), scan_doc(twin, "clean", 1)
    shift = (G.CROPINSET_PT[0], G.CROPINSET_PT[3]) if twin == "S01crop" else (0.0, 0.0)
    for pa, pb in zip(a.gt["pages"], b.gt["pages"], strict=True):
        base = _centres(pa, "bbox_scan_pt")
        right = [math.dist((x - shift[0], y - shift[1]), q) for (x, y), q in zip(base, _centres(pb, "bbox_scan_pt"))]
        if twin == "S01crop":
            wrong = [math.dist(p, q) for p, q in zip(base, _centres(pb, "bbox_scan_pt"))]
        else:
            wrong = [math.dist(p, q) for p, q in zip(base, _centres(pb, "bbox_unrotated_pt"))]
        assert sorted(right)[len(right) // 2] <= 0.5
        assert sorted(wrong)[len(wrong) // 2] > 10.0


@pytest.mark.parametrize("twin", ["S01r180", "S01r270", "S01crop"])
def test_l6_truth_matches_the_schema(scan_doc, twin):
    errs = _errors(GT_VALIDATOR, scan_doc(twin, "clean", 5000).gt)
    assert not errs, "\n".join(errs[:8])


def test_l6_cropbox_assertion_refuses_an_item_outside(scan_fonts, monkeypatch):
    """Mutation: an inset that cuts into the header leaves a truth box outside the
    CropBox, and the build refuses the document instead of writing it."""
    monkeypatch.setattr(G, "CROPINSET_PT", (24.0, 14.0, 30.0, 120.0))
    with pytest.raises(G.ScanGenError, match="leave the CropBox"):
        G.build_document("S01crop", "clean", 1, fonts=scan_fonts)


def test_l6_storages_and_the_widened_registry_key():
    """Amendment set_g3-A (GC51): Sxx, then a letter and letters or digits. The
    ids' trailing digits are why the pattern was widened."""
    pattern = re.compile(GT_VALIDATOR.schema["$defs"]["registryKey"]["pattern"])
    for key in ("S01r180", "S01r270", "S01crop", "S01r", "S13cp", "S13f", "S17", "G4L"):
        assert pattern.search(key), key
    for key in ("S010", "S01R180", "S01-crop", "S01r180_", "S01_r", "G4L1", "S1r180"):
        assert not pattern.search(key), key
    enum = GT_VALIDATOR.schema["$defs"]["storage"]["enum"]
    assert set(G.STORAGES) == set(enum) and set(G._TWIN_SUFFIX) == set(enum) - {"upright"}
    assert {k: G.STORAGES[k] for k in ("rot180key", "rot270key", "cropinset")} == {"rot180key": 180, "rot270key": 270,
                                                                                   "cropinset": 0}


# ------------------------------------------------------------- the set file (stage 6)

G3_SET_RECIPES = {r for _, recipes, _ in G.G3_CASES for r in recipes}
L6_FAMILY = {"S01", "S01r180", "S01r270", "S01crop"}


@pytest.fixture(scope="module")
def g3_set() -> dict:
    return G.load_set(G.SET_G3)


def _rows(g3_set, split=None, recipe=None) -> list[dict]:
    return [d for d in g3_set["documents"]
            if (split is None or d["split"] == split) and (recipe is None or d["recipe"] == recipe)]


def test_set_g3_is_what_the_builder_writes(g3_set):
    """The committed file is g3_set()'s output: a change of rule shows as a diff of the file."""
    assert json.loads(G.SET_G3.read_text(encoding="utf-8")) == json.loads(json.dumps(G.g3_set(), ensure_ascii=False))
    assert (g3_set["schema"], g3_set["set"], g3_set["split"], g3_set["synthetic"]) == ("scan-set/1", "g3", None, True)
    assert g3_set["label"] == G.LABEL and g3_set["author"].endswith("| Adservio | 2026-12-14")


STAGE8_K = {"S13m": 6, "S13n": 4, "S13o": 8, "S13p": 10, "S13q": 4, "S13r": 2, "S13s": 4, "S13t": 4, "S13u": 4,
            "S13v": 3, "S13w": 3, "S13x": 3, "S13y": 3, "S13z": 3}  # README S4_images_cover §4, §8 (approved)


S18_K = {"S18a": 12, "S18b": 4, "S18c": 8, "S18d": 4, "S18e": 4, "S18f": 4, "S18g": 8}  # README S4_n102_proposal §1 (approved)


def test_set_g3_has_143_and_38_documents_161_and_56_pages(g3_set):
    """Coord's ruling (2026-12-13): L5 S13f to S13l at k = 4 (28 one-page documents), L6 S01 and
    its three twins at 2 seeds (8 documents of 3 pages), S17 at 2 seeds (2 documents of 2 pages),
    per split. Stage 8 (GC53; reviewer N91, N93-N96): 61 one-page documents, calibration only.
    S18 (GC56 (2); reviewer N102, N109-N113): 44 one-page documents, calibration only."""
    assert G3_SET_RECIPES == set(G.G3_RECIPES) | {"S01"}
    want_totals = {"calibration": (143, 161), "test": (38, 56)}
    calibration_k = STAGE8_K | S18_K
    for split in G.SPLITS:
        rows = _rows(g3_set, split)
        assert (len(rows), sum(d["pages"] for d in rows)) == want_totals[split]
        assert g3_set["totals"][split] == dict(zip(("documents", "pages"), want_totals[split]))
        for case, recipes, k in G.G3_CASES:
            assert g3_set["k"][case] == k
            for recipe in recipes:
                kk = k[split] if isinstance(k, dict) else k
                if recipe in calibration_k:
                    assert kk == (calibration_k[recipe] if split == "calibration" else 0), recipe
                else:
                    assert kk == (4 if case.startswith("L5") else 2)
                seeds = [d["seed"] for d in _rows(g3_set, split, recipe)]
                want = 6004 if (case.startswith("L5") and split == "test") else G.G3_SEED0[split]
                assert seeds == G.g3_seeds(case, split, kk) == list(range(want, want + kk)), (split, recipe)
                assert {d["case"] for d in _rows(g3_set, split, recipe)} <= {case}
        assert {d["language"] for d in rows} == {"en", "fr"}
    assert set(calibration_k) == {r for case, rs, k in G.G3_CASES if isinstance(k, dict) for r in rs}


def test_set_g3_rows_name_their_document(g3_set):
    """Each row is its registry entry at its seed, and split_of reads the row's split."""
    for d in g3_set["documents"]:
        spec = G.SCAN_RECIPES[d["recipe"]]
        assert d["name"] == f"{d['recipe']}-{'t' if d['split'] == 'test' else 'c'}{d['seed']}"
        assert d["doc_id"] == f"syn_{d['recipe']}_{d['preset']}_s{d['seed']}"
        assert G.parse_doc_id(d["doc_id"]) == (d["recipe"], d["preset"], d["seed"])
        assert (d["preset"], d["pages"], d["storage"], d["twin_of"]) == \
            (spec.preset, spec.pages, spec.storage, spec.twin_of)
        assert d["language"] == G.language_of(d["seed"])
        assert G.split_of(d["recipe"], d["preset"], d["seed"]) == d["split"]
    assert G.split_of("S13h", "office", 5004) is None and G.split_of("S01", "clean", 5002) is None
    assert G.split_of("S13h", "office", 6000) is None and G.split_of("S13h", "office", 6004) == "test"
    assert G.split_of("S01", "clean", 6000) == "test" and G.split_of("S17", "office", 6001) == "test"
    families = {}
    for d in _rows(g3_set):
        if d["case"] == "L6":
            families.setdefault(d["seed"], set()).add(d["recipe"])
    assert families == {s: L6_FAMILY for s in (5000, 5001, 6000, 6001)}


def test_set_g3_takes_no_seed_in_use(g3_set):
    """Q5: no set_g3 seed is a seed of the G2 or G4 sets, of a G4 sizing walk, of the G4 top-up
    or a reserved one; the test seeds are fresh, the splits disjoint, the head says so."""
    used = G.seeds_in_use()
    assert set(used) == {"set_g2.json", "set_g2_test.json", "set_g4_stamps.json", "G4 sizing walks",
                         "G4 top-up, GC39 (3)(c)", *G.RESERVED_EXPLORATION_SEEDS}
    assert used["G4 sizing walks"] == set(range(2000, 2200)) | set(range(3000, 3200))
    assert used["G4 top-up, GC39 (3)(c)"] == set(range(4000, 4036))
    assert (min(used["set_g2.json"]), max(used["set_g2.json"])) == (1, 137)
    assert (min(used["set_g2_test.json"]), max(used["set_g2_test.json"])) == (1001, 1137)
    taken = set().union(*used.values())
    for split in G.SPLITS:
        seeds = {d["seed"] for d in _rows(g3_set, split)}
        assert not seeds & taken
        assert seeds <= set(range(G.G3_SEED0[split], G.G3_SEED0[split] + G.G3_SEED_SPAN))
    assert min(d["seed"] for d in _rows(g3_set, "test")) >= G.TEST_SEED_MIN
    keys = {s: {(d["recipe"], d["preset"], d["seed"]) for d in _rows(g3_set, s)} for s in G.SPLITS}
    assert not keys["calibration"] & keys["test"]
    for name, seeds in used.items():
        assert f"{name} {G._ranges(seeds)}" in g3_set["seed_rule"]
    # N81: L5's test rows avoid 6000-6003, read in Coord's stage checks; L6 and R1 keep 6000-6001
    assert g3_set["retired"] == {"L5 test": [6000, 6001, 6002, 6003]}
    assert ("L5's test split 6000-6003: read in Coord's stage checks (v1.0.119–v1.0.122), retired for "
            "L5's test split") in g3_set["seed_rule"]
    l5_test = {d["seed"] for d in _rows(g3_set, "test") if d["case"].startswith("L5")}
    assert l5_test == {6004, 6005, 6006, 6007}
    assert {d["seed"] for d in _rows(g3_set, "test") if not d["case"].startswith("L5")} == {6000, 6001}


def test_set_g3_refuses_a_seed_in_use_or_outside_its_split(monkeypatch):
    """The build refuses a seed another set, walk, top-up or reservation takes, and a seed outside
    its split's span or a test seed below TEST_SEED_MIN."""
    with monkeypatch.context() as m:
        m.setattr(G, "G4_TOPUP_SEEDS", (4000, 5002))
        with pytest.raises(G.ScanGenError, match=r"seed 5002 is in use \(G4 top-up"):
            G.g3_set()
    with monkeypatch.context() as m:
        m.setattr(G, "G3_SEED0", {"calibration": 20, "test": 6000})
        with pytest.raises(G.ScanGenError, match=r"seed 20 is in use \(S1 runs A and B; S15 bins"):
            G.g3_set()
    with monkeypatch.context() as m:
        m.setattr(G, "G3_SEED0", {"calibration": 5000, "test": 600})
        with pytest.raises(G.ScanGenError, match="seed 600 is outside the test seeds"):
            G.g3_set()
    with monkeypatch.context() as m:
        m.setattr(G, "G3_SEED0", {"calibration": 4997, "test": 6000})
        m.setattr(G, "G3_SEED_SPAN", 3)
        with pytest.raises(G.ScanGenError, match="seed 5000 is outside the calibration seeds"):
            G.g3_set()
    assert G._ranges({1, 2, 3, 7, 9, 10}) == "1-3, 7, 9-10" and G._ranges(set()) == ""
    assert G.g3_seeds("L5 (ii)", "test", 4) == [6004, 6005, 6006, 6007]
    assert G.g3_seeds("L5 (i)", "calibration", 4) == [5000, 5001, 5002, 5003]
    assert G.g3_seeds("L6", "test", 2) == [6000, 6001] == G.g3_seeds("R1", "test", 2)


def test_s17_rows_carry_both_expected_outcomes(scan_doc, g3_set):
    """Proposal §3b: refused whole before S1's fix 1, perceived with both pages after it, page 1 at
    its size within 0.01 pt; the size is the truth's own, the outcomes are claims (Q8)."""
    rows = _rows(g3_set, recipe="S17")
    assert [d["seed"] for d in rows] == list(S17_SEEDS)
    for d in rows:
        e, h = d["expected"], _s17_height(d["seed"])
        before, after = e["before_fix"], e["after_fix"]
        assert (before["refusal"], before["component"], before["pages_kept"]) == \
            ("perception-unavailable", "osd-trace", 0)
        assert before["reason"] == "page 1 region k: OSD saw [w, h+1] px, the region gives [w, h]"
        assert (after["outcome"], after["pages_kept"], after["rotation_applied"]) == ("perceived", 2, 0)
        assert after["page_1_size_pt"] == [595.2, h] and after["size_tol_pt"] == 0.01
        assert "44fa093" in before["code"] and "fa2a34b" in after["code"] and e["status"] == "claimed"
        assert e["flip_line_pt"] == round(G.ocr_flip_line_pt(h), 2) == (438.38 if h == 841.68 else 618.71)
        gt = scan_doc(d["doc_id"]).gt
        assert gt["pages"][0]["size_scan_pt"] == pytest.approx(after["page_1_size_pt"], abs=after["size_tol_pt"])
        assert gt["document"]["split"] == d["split"] and len(gt["pages"]) == d["pages"]
    assert "expected" not in {k for d in g3_set["documents"] if d["recipe"] != "S17" for k in d}


@pytest.mark.parametrize("recipe", sorted(G3_SET_RECIPES))
def test_a_document_per_recipe_hashes_as_recorded(scan_doc, scan_fonts, g3_set, recipe):
    """expected_sha256.json holds a document's PDF and truth hashes per recipe, and the truth carries
    the split label and page count its row gives: L6's and R1's first test document, L5's first
    calibration document (N81: the default run builds no L5 test row; SCAN_BASELINE=1 hashes them); stage 8
    and S18 recipes, their first calibration document (no test row)."""
    entry = _this_toolchain(scan_fonts)
    cal = recipe in {r for case, rs, k in G.G3_CASES if case.startswith("L5") or isinstance(k, dict) for r in rs}
    d = _rows(g3_set, "calibration" if cal else "test", recipe)[0]  # stage 8, S18: calibration only
    doc = scan_doc(d["doc_id"])
    assert entry["documents"][d["doc_id"]] == {"pdf_sha256": doc.manifest["sha256"],
                                               "gt_sha256": doc.manifest["gt_sha256"]}
    assert doc.gt["document"]["split"] == d["split"] and doc.gt["source"]["pages_in_file"] == d["pages"]


def test_full_g3_set_hashes_schema_and_labels(requires_scan_baseline, scan_fonts, tmp_path_factory, g3_set):
    """Every set_g3 document: its hashes as recorded, its truth valid under the schema, its split,
    page count, storage and base as its row says (SCAN_BASELINE=1, as G2's and G4's). A schema
    breach is reported by its path only, so no value of a test document is printed (N81)."""
    entry = _this_toolchain(scan_fonts)
    listed = {d["doc_id"]: d for d in g3_set["documents"]}
    out = tmp_path_factory.mktemp("g3_set")
    docs = G.generate_set(G.SET_G3, out, fonts=scan_fonts, quiet=True)  # a refusal names its document only
    assert [doc.doc_id for doc in docs] == list(listed)
    for doc in docs:
        row = listed[doc.doc_id]
        assert entry["documents"][doc.doc_id] == {"pdf_sha256": doc.manifest["sha256"],
                                                  "gt_sha256": doc.manifest["gt_sha256"]}, doc.doc_id
        errs = sorted("/".join(str(p) for p in e.absolute_path) for e in GT_VALIDATOR.iter_errors(doc.gt))
        assert not errs, f"{doc.doc_id}: schema breach at " + ", ".join(errs[:5])
        assert doc.gt["document"]["split"] == row["split"]
        assert doc.gt["source"]["pages_in_file"] == row["pages"]
        assert (doc.gt["generator"]["storage"], doc.gt["generator"]["twin_of"]) == (row["storage"], row["twin_of"])


# ------------------------------------------------------ doc_s13j's partial line (stage 7)

#: Calibration-span seeds in no set at which no whole hidden line fits under S13j's drawn target:
#: refused before Coord's ruling A (N81), one partial line since. No test seed is built here.
S13J_PARTIAL_SEEDS = (5005, 5007)


@pytest.mark.parametrize("seed", S13J_PARTIAL_SEEDS)
def test_s13j_places_one_partial_line_when_no_whole_line_fits(scan_doc, seed):
    """When the first hidden line already overshoots the drawn target, S13j places one partial line,
    a strict prefix of a wrapped body line, cut to the target and raised to the 0.02 floor. The range
    check is unchanged, and the page passes every S13j check, the share recomputed from the file."""
    assert G.split_of("S13j", "office", seed) is None and seed < G.G3_SEED0["test"]
    test_s13j_stays_native_with_a_minority_under_the_patch(scan_doc, seed)
    test_covered_share_recomputed_from_the_file(scan_doc, "S13j", seed)
    gt = scan_doc("S13j", "office", seed).gt
    page = gt["pages"][0]
    under = [ll["text"] for ll in _layer_split(page)[1] if ll["claims_line"] is None]
    assert len(under) == 1 and not under[0].endswith(" ")
    per_line = int((page["size_design_pt"][0] - 2 * 56.7) // (G.COURIER_ADVANCE_EM * 10.0))
    wrapped = {ln for s in G.BODY[gt["document"]["language"]] for ln in G._wrap_chars(s, per_line)}
    assert any(ln.startswith(under[0]) and len(under[0]) < len(ln) for ln in wrapped)

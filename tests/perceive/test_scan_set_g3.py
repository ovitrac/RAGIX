"""The set_g3 documents of WP-SCAN (lane S4): S13f to S13j (L5 cases (i) to
(iii)) and S17 (L8) so far; case (iv) and L6 follow.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-14

S4's L5/L6 proposal, pinned at INTERFACES v1.0.116 (§3b for S17). Every input is
SYNTHETIC. S13f (must route) and S13g (must not) draw mode3_char_share in
[0.5, 0.98] and [0.02, 0.5). S17's page 1 is a scan page off A4 (R20) whose OCR
canvas rounds up: at scale 3 the canvas is ceil(3 h) px, and a region crossing y*
is cropped 1 px taller than the region gives (S1's root cause, verified by Coord).
S13h and S13i place the scan, scaled, on a page of its own size or of the other
size (R2 drawn); S13i and S13j carry covered_char_share (R1', schema amendment
"set_g3-A"), recomputed here per character from the file.
"""

from __future__ import annotations

import math
import re

import pytest

from tests.perceive import scan_generators as G
from tests.perceive.test_scan_ground_truth import GT_VALIDATOR, _errors
from tests.perceive.test_scan_recipes import _page_rasters
from tests.perceive.test_scan_text_layer import _walk

S17_SEEDS = (5000, 5001, 6000, 6001)  # both sizes in each split (calibration 5000-5099, test 6000-6099)
L5_SEEDS = (5000, 5001, 5002, 5003, 6000, 6001, 6002, 6003)  # k = 4 per split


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
R2_FITTED = 0.5625712385228474  # S2's fitted max_image_cover threshold (contract.py, blob 9bbc585f)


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
    """Both mismatch directions occur in each split, and S13h's cover falls on both
    sides of S2's fitted R2 (S2's ruling: [0.2, 0.99], so that a test draw can)."""
    pairs = {(tuple(p["size_design_pt"]), tuple(p["mediabox_pt"]))
             for s in L5_SEEDS[4:] for p in scan_doc("S13h", "office", s).gt["pages"]}
    assert pairs == {(tuple(A4_Q2), tuple(A4_Q2)), (tuple(A4_Q2), tuple(LETTER_Q2)), (tuple(LETTER_Q2), tuple(A4_Q2))}
    covers = [scan_doc("S13h", "office", s).gt["pages"][0]["rule_inputs"]["max_image_cover"] for s in L5_SEEDS]
    assert min(covers) < R2_FITTED < max(covers)
    for half in (L5_SEEDS[:4], L5_SEEDS[4:]):
        assert any(scan_doc("S13h", "office", s).gt["pages"][0]["rule_inputs"]["max_image_cover"] < R2_FITTED for s in half)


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

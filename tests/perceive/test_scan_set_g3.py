"""The set_g3 documents of WP-SCAN (lane S4): S17 (L8) so far; L5 and L6 follow.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-14

S4's L5/L6 proposal, pinned at INTERFACES v1.0.116 (§3b for S17). Every input is
SYNTHETIC. S17's page 1 is a scan page off A4 (R20) whose OCR canvas rounds up:
at scale 3 the canvas is ceil(3 h) px, and a region crossing y* is cropped 1 px
taller than the region gives (S1's root cause, verified by Coord).
"""

from __future__ import annotations

import math
import re

import pytest

from tests.perceive import scan_generators as G
from tests.perceive.test_scan_ground_truth import GT_VALIDATOR, _errors

S17_SEEDS = (5000, 5001, 6000, 6001)  # both sizes in each split (calibration 5000-5099, test 6000-6099)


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

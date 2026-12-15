"""Propositions P-S4.22-25 and the R17 cases on S13a-e (lane S4).

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

pypdf reads the files in-process. pypdfium2 runs in a child process only: the
reader's suite checks that no renderer is imported in-process (K6.8). The
content-stream walks here are written apart from the generator, from the PDF
operators and pypdf's own core-14 metrics.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import unicodedata

import pytest

from tests.perceive import scan_generators as G

SEED = 20
S13 = ("S13a", "S13ap", "S13b", "S13bp", "S13c", "S13cp", "S13d", "S13e")
STRIP = "strip"
# per file page: quality (None = no layer), route_reference, mode3_char_share, max_image_cover, layer_occluded
CASES = {
    "S13a": [("poor", "perceive", 1.0, 1.0, False), ("misaligned", "perceive", 1.0, 1.0, False)],
    "S13ap": [("good", "native", 1.0, 1.0, False)],
    "S13b": [("poor", "perceive", 1.0, STRIP, False)],
    "S13bp": [("native", "native", 0.5, 0.0, False)],
    "S13c": [(None, "perceive", None, 1.0, False)],
    "S13cp": [("native", "native", 0.0, 1.0, False)],
    "S13d": [("poor", "perceive", 0.0, 1.0, True)],
    "S13e": [("poor", "perceive", 1.0, 1.0, False), (None, "perceive", None, 1.0, False)],
}


def _norm(text: str) -> str:
    return " ".join(text.split())


def _layer_text(page) -> str:
    return _norm(" ".join(ll["text"] for ll in page["text_layer"].get("layer_lines", [])))


def _pdfium_child(code: str, *args) -> object:
    if importlib.util.find_spec("pypdfium2") is None:
        pytest.skip("pypdfium2 is not installed")
    out = subprocess.run([sys.executable, "-I", "-B", "-c", code, *map(str, args)], check=True, timeout=600,
                         capture_output=True, text=True)
    return json.loads(out.stdout)


# ------------------------------------------------------------ an independent walk


def _courier_metrics():
    from pypdf._codecs.core_font_metrics import CORE_FONT_METRICS

    fd = CORE_FONT_METRICS["Courier"].font_descriptor
    return 0.6, fd.ascent / 1000.0, -fd.descent / 1000.0


def _walk(pdf_path):
    """Per page: shown strings [(text, mode, box in user space, order)] and
    image placements [(rect in user space, order)], from pypdf's operators."""
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import ContentStream

    adv_em, asc, desc = _courier_metrics()
    reader = pypdf.PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        mb = [float(v) for v in page.mediabox]
        ops = ContentStream(page.get_contents(), reader).operations
        ctm, stack = [1.0, 0, 0, 1.0, 0, 0], []
        size = tz = 100.0
        mode, tm = 0, [1.0, 0, 0, 1.0, 0, 0]
        texts, images, order = [], [], 0
        for operands, op in ops:
            op = op.decode() if isinstance(op, bytes) else op
            if op == "q":
                stack.append(ctm)
            elif op == "Q":
                ctm = stack.pop()
            elif op == "cm":
                a, b, c, d, e, f = (float(v) for v in operands)
                A, B, C, D, E, F = ctm
                ctm = [a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D, e * A + f * C + E, e * B + f * D + F]
            elif op == "Do":
                a, b, c, d, e, f = ctm
                assert b == c == 0
                images.append(((e, f, e + a, f + d), order))
                order += 1
            elif op == "Tf":
                size = float(operands[1])
            elif op == "Tz":
                tz = float(operands[0])
            elif op == "Tr":
                mode = int(operands[0])
            elif op == "Tm":
                tm = [float(v) for v in operands]
            elif op in ("Tj", "TJ", "'", '"'):
                assert op == "Tj", op  # the generator writes Tj only
                raw = operands[0].original_bytes if hasattr(operands[0], "original_bytes") else bytes(operands[0])
                text = raw.decode("cp1252")
                x, y = tm[4], tm[5]
                w = len(text) * adv_em * size * tz / 100.0
                texts.append((text, mode, (x, y - desc * size, x + w, y + asc * size), adv_em * size * tz / 100.0, order))
                order += 1
        pages.append({"mediabox": mb, "texts": texts, "images": images})
    return pages


def _route_a_words(walked_page):
    """Route A's words in the scan frame (/Rotate 0, no CropBox on R17 pages)."""
    h = walked_page["mediabox"][3]
    words = []
    for text, _mode, (x0, y0, _x1, y1), adv, _o in walked_page["texts"]:
        for m in re.finditer(r"\S+", text):
            words.append((m.group(), [x0 + m.start() * adv, h - y1, x0 + m.end() * adv, h - y0]))
    return words


# ------------------------------------------------------------------ the cases


@pytest.mark.parametrize("recipe", S13)
def test_r17_cases_routes_and_rule_inputs(scan_doc, recipe):
    gt = scan_doc(recipe, "office", SEED).gt
    assert [p["recipes"][0] for p in gt["pages"]] == ["R17"] * len(gt["pages"])
    for page, (quality, route, m3, cover, occl) in zip(gt["pages"], CASES[recipe], strict=True):
        tl, ri = page["text_layer"], page["rule_inputs"]
        assert page["route_reference"] == route
        assert ri["mode3_char_share"] == m3 and ri["layer_occluded"] is occl
        if cover == STRIP:
            raster_h = page["raster_px"][1]
            ideal = max(round((k + 1) * raster_h / 8) - round(k * raster_h / 8) for k in range(8)) / raster_h
            assert abs(ri["max_image_cover"] - ideal) <= 1e-6  # from the cm values as written
            assert 0.125 <= ri["max_image_cover"] < 0.126
        else:
            assert ri["max_image_cover"] == cover
        if quality is None:
            assert tl == {"present": False}
            continue
        assert tl["present"] and tl["quality"] == quality and tl["font"] == "Courier"
        assert tl["occluded_by_image"] is occl
        line_ids = {ln["id"] for ln in page["lines"]}
        for ll in tl["layer_lines"]:
            assert re.fullmatch(rf"p{page['file_page']}-x\d+", ll["id"])
            assert ll["claims_line"] in line_ids
            assert ll["render_mode"] in (0, 3)
        modes = [ll["render_mode"] for ll in tl["layer_lines"]]
        if recipe == "S13bp":  # the visible text, then its exact mode-3 copy
            n = len(page["lines"])
            assert modes == [0] * n + [3] * n
            assert [ll["text"] for ll in tl["layer_lines"][:n]] == [ll["text"] for ll in tl["layer_lines"][n:]]
        else:
            assert set(modes) == {tl["render_mode"]}
        if quality in ("good", "native"):
            texts = [ll["text"] for ll in tl["layer_lines"]]
            assert texts[:len(page["lines"])] == [ln["text"] for ln in page["lines"]]
            assert tl["injected_errors"] == []


def test_r17_page_forms_tiles_native_and_sideways(scan_doc):
    b = scan_doc("S13b", "office", SEED).gt["pages"][0]
    enc = [d for d in b["degradations"] if d["step"] == "encoding"]
    assert enc == [{"step": "encoding", "format": "jpeg", "quality": 75, "tiles": 8}]
    bp = scan_doc("S13bp", "office", SEED).gt["pages"][0]
    assert bp["raster_px"] is None and bp["scan_dpi"] is None and bp["degradations"] == []
    assert {ln["font"]["family"] for ln in bp["lines"]} == {"Courier"}
    cp = scan_doc("S13cp", "office", SEED).gt["pages"][0]
    assert cp["scan_dpi"] == 150 and {ln["font"]["family"] for ln in cp["lines"]} == {"Courier"}
    a2 = scan_doc("S13a", "office", SEED).gt["pages"][1]
    assert a2["content_rotation"] == 90 and a2["rotate"] == 0
    assert a2["text_layer"]["error_model"]["offset_frame"] == "upright-normalised"
    assert {e["type"] for e in a2["text_layer"]["injected_errors"]} == {"misplace"}
    assert a2["text_layer"]["layer_cer_design"] > 0.5


def test_r17_poor_layers_carry_the_listed_errors(scan_doc):
    a1 = scan_doc("S13a", "office", SEED).gt["pages"][0]
    tl = a1["text_layer"]
    em = tl["error_model"]
    assert em["substitution_rate"] in G.LAYER_SUB_RATES and em["confusion_share"] == 0.5
    assert em["merged_pairs"] == 1 and em["identifier_corruption"] == 1 and em["stamp_word_present"] is False
    types = {e["type"] for e in tl["injected_errors"]}
    assert {"substitution", "merge", "garble", "unstruck"} <= types
    stamp = next(m for m in a1["marks"] if m["kind"] == "stamp")
    assert stamp["text"].split()[0] not in _layer_text(a1).split()  # the stamp word is absent
    struck = [ln["id"] for ln in a1["lines"] if ln["struck_by"]]
    assert struck and all(any(e["type"] == "unstruck" and e["detail"]["line"] == s for e in tl["injected_errors"])
                          for s in struck)
    assert all(e["detail"]["mark"] == stamp["id"] for e in tl["injected_errors"] if e["type"] == "garble")
    assert len(tl["layer_lines"]) == len(a1["lines"]) - 1  # one merged pair
    for recipe in ("S13b", "S13d", "S13e"):
        page = scan_doc(recipe, "office", SEED).gt["pages"][0]
        assert page["text_layer"]["layer_cer_design"] > G.TAU_LAYER
        assert page["text_layer"]["error_model"]["stamp_word_present"] is None


@pytest.mark.parametrize("recipe", S13)
def test_p_s4_1_r17_documents_are_byte_stable(scan_doc, scan_fonts, recipe):
    d = scan_doc(recipe, "office", SEED)
    pdf, gt = G.build_document(recipe, "office", SEED, fonts=scan_fonts)
    assert pdf == d.pdf_path.read_bytes() and G.canonical_json(gt) == d.gt_path.read_bytes()


# ---------------------------------------------------------------- P-S4.22


_TEXT_CHILD = r"""
import sys, json
import pypdfium2 as pdfium
pdf = pdfium.PdfDocument(sys.argv[1])
print(json.dumps([pdf[i].get_textpage().get_text_range() for i in range(len(pdf))]))
"""


@pytest.mark.parametrize("recipe", S13)
def test_p_s4_22_the_text_is_extracted_as_written(scan_doc, recipe):
    pypdf = pytest.importorskip("pypdf")
    d = scan_doc(recipe, "office", SEED)
    reader = pypdf.PdfReader(str(d.pdf_path))
    by_pdfium = _pdfium_child(_TEXT_CHILD, d.pdf_path)
    for page, rp, fp in zip(d.gt["pages"], reader.pages, by_pdfium, strict=True):
        assert _norm(rp.extract_text()) == _layer_text(page), page["file_page"]
        assert _norm(fp) == _layer_text(page), page["file_page"]


def test_p_s4_22_holds_in_the_other_language(scan_doc):
    pypdf = pytest.importorskip("pypdf")
    for recipe in ("S13a", "S13bp", "S13d"):
        d = scan_doc(recipe, "office", SEED + 1)
        assert d.gt["document"]["language"] != scan_doc(recipe, "office", SEED).gt["document"]["language"]
        for page, rp in zip(d.gt["pages"], pypdf.PdfReader(str(d.pdf_path)).pages, strict=True):
            assert _norm(rp.extract_text()) == _layer_text(page)


# ---------------------------------------------------------------- P-S4.23


_PIXELS_CHILD = r"""
import sys, json, hashlib
import pypdfium2 as pdfium
out = []
for path in sys.argv[1:]:
    pdf = pdfium.PdfDocument(path)
    out.append([hashlib.sha256(pdf[i].render(scale=300 / 72).to_pil().convert("RGB").tobytes()).hexdigest()
                for i in range(len(pdf))])
print(json.dumps(out))
"""


@pytest.mark.parametrize("recipe", ["S13a", "S13ap", "S13b", "S13d"])
def test_p_s4_23_an_invisible_layer_changes_no_pixel(scan_fonts, tmp_path, recipe):
    with_layer, _gt = G.build_document(recipe, "office", SEED, fonts=scan_fonts)
    without, _gt2 = G.build_document(recipe, "office", SEED, fonts=scan_fonts, invisible_layer=False)
    assert with_layer != without
    assert {k: v for k, v in _gt.items() if k != "source"} == {k: v for k, v in _gt2.items() if k != "source"}
    a, b = tmp_path / "with.pdf", tmp_path / "without.pdf"
    a.write_bytes(with_layer)
    b.write_bytes(without)
    h_with, h_without = _pdfium_child(_PIXELS_CHILD, a, b)
    assert h_with == h_without


def test_p_s4_23_is_not_vacuous_visible_text_renders(scan_fonts, tmp_path):
    """The same comparison on b' (visible Courier) must see the visible text."""
    pdf, _gt = G.build_document("S13bp", "office", SEED, fonts=scan_fonts)
    blank, _ = G.build_document("S13bp", "office", SEED, fonts=scan_fonts, invisible_layer=False)
    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    a.write_bytes(pdf)
    b.write_bytes(blank)
    h_a, h_b = _pdfium_child(_PIXELS_CHILD, a, b)
    assert h_a == h_b  # only the mode-3 copy is dropped, and it is invisible
    raw = pdf.replace(b" 0 Tr ", b" 3 Tr ")  # the visible text made invisible: the pixels change
    c = tmp_path / "c.pdf"
    c.write_bytes(raw)
    (h_c,) = _pdfium_child(_PIXELS_CHILD, c)
    assert h_c != h_a


# ---------------------------------------------------------------- P-S4.24


def _em(value: str, hyp: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", hyp) is not None


@pytest.mark.parametrize("recipe", ["S13a", "S13ap", "S13b", "S13bp", "S13cp", "S13d", "S13e"])
def test_p_s4_24_route_a_scored_against_the_truth(scan_doc, recipe):
    d = scan_doc(recipe, "office", SEED)
    walked = _walk(d.pdf_path)
    for page, wp in zip(d.gt["pages"], walked, strict=True):
        tl = page["text_layer"]
        if not tl["present"]:
            assert wp["texts"] == []
            continue
        words = _route_a_words(wp)
        assert G.q6(G.cer_5_2(words, page["lines"])) == tl["layer_cer_design"]
        hyps = G.hypotheses_5_2(words, page["lines"])
        hyp_of = {ln["id"]: G._strict(h) for ln, h in zip(page["lines"], hyps)}
        corrupted = {e["detail"]["identifier"] for e in tl["injected_errors"] if "identifier" in e["detail"]}
        if tl["quality"] == "poor":
            assert corrupted
        for it in page["identifiers"]:
            if it["line"] is None:
                continue
            hit = _em(G._strict(it["value_printed"]), hyp_of[it["line"]])
            if it["id"] in corrupted:
                assert not hit, it["id"]
            elif tl["quality"] in ("good", "native") and len(tl["layer_lines"]) == len(page["lines"]):
                assert hit, it["id"]
        if recipe == "S13bp":  # route A reads the visible text and its copy: every word twice
            assert tl["layer_cer_design"] > 1.0
            for it in page["identifiers"]:  # "23 23 June June 2036 2036": three words never match
                if it["value_printed"].count(" ") >= 2:
                    assert not _em(G._strict(it["value_printed"]), hyp_of[it["line"]]), it["id"]


def test_cer_5_2_on_hand_made_cases():
    sq = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]  # noqa: E731
    lines = [{"text": "ab cd", "polygon_scan_pt": sq(0, 0, 100, 10), "angle_deg": 0.0},
             {"text": "ef", "polygon_scan_pt": sq(0, 20, 100, 30), "angle_deg": 0.0}]
    # reading order does not matter (P-S4.12); a spurious word is not counted
    words = [("cd", [50, 2, 60, 8]), ("ab", [10, 2, 20, 8]), ("ef", [10, 22, 20, 28]), ("zz", [10, 50, 20, 55])]
    assert G.cer_5_2(words, lines) == 0.0
    # a missing line contributes |ref|; a substitution counts one
    assert G.cer_5_2([("ab", [10, 2, 20, 8]), ("cx", [50, 2, 60, 8])], lines) == (1 + 2) / 7
    # inside the 1 pt growth, not beyond it
    assert G.cer_5_2([("ab", [10, 10.4, 20, 11.6]), ("cd", [50, 2, 60, 8]), ("ef", [10, 22, 20, 28])], lines) == 0.0
    assert G.cer_5_2([("ab", [10, 11.5, 20, 13.0]), ("cd", [50, 2, 60, 8]), ("ef", [10, 22, 20, 28])], lines) == 3 / 7
    # a line turned 90 degrees counter-clockwise reads bottom to top
    up = [{"text": "ab cd", "polygon_scan_pt": sq(0, 0, 10, 100), "angle_deg": 90.0}]
    assert G.cer_5_2([("cd", [2, 10, 8, 20]), ("ab", [2, 70, 8, 80])], up) == 0.0
    assert G.cer_5_2([], []) is None


# ---------------------------------------------------------------- P-S4.25


@pytest.mark.parametrize("recipe", S13)
def test_p_s4_25_rule_inputs_recomputed_from_the_content_stream(scan_doc, recipe):
    d = scan_doc(recipe, "office", SEED)
    for page, wp in zip(d.gt["pages"], _walk(d.pdf_path), strict=True):
        ri = page["rule_inputs"]
        _x0, _y0, w, h = wp["mediabox"]
        shown = sum(len(t[0]) for t in wp["texts"])
        hidden = sum(len(t[0]) for t in wp["texts"] if t[1] == 3)
        m3 = hidden / shown if shown else None
        assert (m3 is None and ri["mode3_char_share"] is None) or abs(m3 - ri["mode3_char_share"]) <= 1e-6
        cover = max(((min(r[2], w) - max(r[0], 0.0)) * (min(r[3], h) - max(r[1], 0.0)) / (w * h)
                     for r, _o in wp["images"]), default=0.0)
        assert abs(cover - ri["max_image_cover"]) <= 1e-6
        occluded = bool(wp["texts"]) and all(
            any(r[0] <= b[0] and b[2] <= r[2] and r[1] <= b[1] and b[3] <= r[3]
                for r, oi in wp["images"] if oi > o)  # an image drawn after the text covers it
            for _t, _m, b, _a, o in wp["texts"])
        assert occluded is ri["layer_occluded"]


def test_tau_layer_and_the_layer_font_are_the_declared_ones():
    assert G.TAU_LAYER == 0.02
    adv, asc, desc = _courier_metrics()
    assert (G.COURIER_ADVANCE_EM, G.COURIER_ASCENT_EM, G.COURIER_DESCENT_EM) == (adv, asc, desc)
    assert all(unicodedata.normalize("NFC", k) == k for k in G.CONFUSION_MAP)

"""set_g3 stage 8 (GC53; reviewer N91, N93-N96, N98, N99): the text-layer route's calibration pages (lane S4).

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-15

Calibration rows only (stage 8 has no test row; N81: nothing here builds a test document). The rule
inputs of amendment set_g3-B are recomputed from the file, apart from the generator: image placements,
clips and soft masks from pypdf's operators and resources; text boxes from the Courier metrics.
"""

from __future__ import annotations

import pytest

from tests.perceive import scan_generators as G

STAGE8 = ("S13m", "S13n", "S13o", "S13p", "S13q", "S13r", "S13s", "S13t", "S13u", "S13v", "S13w", "S13x", "S13y",
          "S13z")
TOL = 1e-6


@pytest.fixture(scope="module")
def g3_rows() -> list[dict]:
    return [d for d in G.load_set(G.SET_G3)["documents"] if d["split"] == "calibration"]


def _stage8_ids() -> list[str]:
    return [d["doc_id"] for d in G.load_set(G.SET_G3)["documents"] if d["recipe"] in STAGE8]


def _walk(pdf_path):
    """Per page: shown strings [(font, n codes, mode, box or None, advance or None, order)] and images
    [(placement, painted region or None if masked, order)], in user space, from pypdf's operators. A
    clip (``x y w h re W n``) is read under the CTM in force; the generator writes axis-aligned ones."""
    pypdf = pytest.importorskip("pypdf")
    from pypdf._codecs.core_font_metrics import CORE_FONT_METRICS
    from pypdf.generic import ContentStream

    fd = CORE_FONT_METRICS["Courier"].font_descriptor
    adv_em, asc, desc = 0.6, fd.ascent / 1000.0, -fd.descent / 1000.0
    reader = pypdf.PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        res = page["/Resources"]
        xobj = res.get("/XObject") or {}
        mb = [float(v) for v in page.mediabox]
        cb = [float(v) for v in page.cropbox]
        ops = ContentStream(page.get_contents(), reader).operations
        ctm, clip, stack, path = [1.0, 0, 0, 1.0, 0, 0], None, [], None
        font, size, tz, mode, tm = None, 0.0, 100.0, 0, [1.0, 0, 0, 1.0, 0, 0]
        texts, images, order, pending_clip = [], [], 0, False
        for operands, op in ops:
            op = op.decode() if isinstance(op, bytes) else op
            if op == "q":
                stack.append((ctm, clip))
            elif op == "Q":
                ctm, clip = stack.pop()
            elif op == "cm":
                a, b, c, d, e, f = (float(v) for v in operands)
                A, B, C, D, E, F = ctm
                ctm = [a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D, e * A + f * C + E, e * B + f * D + F]
            elif op == "re":
                x, y, w, h = (float(v) for v in operands)
                a, b, c, d, e, f = ctm
                assert b == c == 0
                xs, ys = (a * x + e, a * (x + w) + e), (d * y + f, d * (y + h) + f)
                path = (min(xs), min(ys), max(xs), max(ys))
            elif op == "W":
                pending_clip = True
            elif op in ("n", "f", "f*"):
                if op == "n" and pending_clip and path:
                    clip = path if clip is None else (max(clip[0], path[0]), max(clip[1], path[1]),
                                                      min(clip[2], path[2]), min(clip[3], path[3]))
                path, pending_clip = None, False
            elif op == "Do":
                a, b, c, d, e, f = ctm
                assert b == c == 0
                rect = (min(e, e + a), min(f, f + d), max(e, e + a), max(f, f + d))
                masked = "/SMask" in xobj[operands[0]].get_object()
                painted = None if masked else (rect if clip is None else (
                    max(rect[0], clip[0]), max(rect[1], clip[1]), min(rect[2], clip[2]), min(rect[3], clip[3])))
                images.append((rect, painted, order))
                order += 1
            elif op == "Tf":
                font, size = str(operands[0]), float(operands[1])
            elif op == "Tz":
                tz = float(operands[0])
            elif op == "Tr":
                mode = int(operands[0])
            elif op == "Tm":
                tm = [float(v) for v in operands]
            elif op in ("Tj", "TJ", "'", '"'):
                assert op == "Tj", op  # the generator writes Tj only
                raw = operands[0].original_bytes if hasattr(operands[0], "original_bytes") else bytes(operands[0])
                if font == "/F1":  # Courier, one byte per code
                    x, y = tm[4], tm[5]
                    a = adv_em * size * tz / 100.0
                    texts.append((font, len(raw), mode, (x, y - desc * size, x + len(raw) * a, y + asc * size), a, order))
                else:  # /T1 Type3, one byte per code; /T0 Type0 Identity-H, two
                    texts.append((font, len(raw) // (2 if font == "/T0" else 1), mode, None, None, order))
                order += 1
        frame = (max(mb[0], cb[0]), max(mb[1], cb[1]), min(mb[2], cb[2]), min(mb[3], cb[3]))
        pages.append({"frame": frame, "texts": texts, "images": images, "fonts": res.get("/Font") or {}})
    return pages


def _cells_covered(box, rects) -> bool:
    """Every cell of the grid cut by the box's and the rectangles' edges, inside the box, lies in a rectangle."""
    xs = sorted({box[0], box[2]} | {v for r in rects for v in (r[0], r[2]) if box[0] < v < box[2]})
    ys = sorted({box[1], box[3]} | {v for r in rects for v in (r[1], r[3]) if box[1] < v < box[3]})
    return all(any(r[0] <= (xs[i] + xs[i + 1]) / 2 <= r[2] and r[1] <= (ys[j] + ys[j + 1]) / 2 <= r[3] for r in rects)
               for i in range(len(xs) - 1) for j in range(len(ys) - 1))


def _union_area(rects) -> float:
    xs = sorted({v for r in rects for v in (r[0], r[2])})
    ys = sorted({v for r in rects for v in (r[1], r[3])})
    return sum((xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j]) for i in range(len(xs) - 1) for j in range(len(ys) - 1)
               if any(r[0] <= (xs[i] + xs[i + 1]) / 2 <= r[2] and r[1] <= (ys[j] + ys[j + 1]) / 2 <= r[3] for r in rects))


def _chars(t):
    """The equal-advance boxes of a Courier string."""
    _f, n, _m, box, a, _o = t
    return [(box[0] + j * a, box[1], box[0] + (j + 1) * a, box[3]) for j in range(n)]


@pytest.mark.parametrize("doc_id", _stage8_ids())
def test_set_g3_b_rule_inputs_recomputed_from_the_file(scan_doc, doc_id):
    """images_cover, invisible_on_image_share, covered_char_share (clip- and mask-aware),
    undecodable_char_share and mode3_char_share, from the file, against the truth (1e-6)."""
    d = scan_doc(doc_id)
    for page, wp in zip(d.gt["pages"], _walk(d.pdf_path), strict=True):
        ri = page["rule_inputs"]
        F = wp["frame"]
        clipped = [(max(r[0], F[0]), max(r[1], F[1]), min(r[2], F[2]), min(r[3], F[3])) for r, _p, _o in wp["images"]]
        clipped = [r for r in clipped if r[2] > r[0] and r[3] > r[1]]
        cover = min(1.0, _union_area(clipped) / ((F[2] - F[0]) * (F[3] - F[1]))) if clipped else 0.0
        assert abs(cover - ri["images_cover"]) <= TOL
        shown = sum(t[1] for t in wp["texts"])
        n3 = sum(t[1] for t in wp["texts"] if t[2] == 3)
        assert (ri["mode3_char_share"] is None and not shown) or abs(n3 / shown - ri["mode3_char_share"]) <= TOL
        rects = [r for r, _p, _o in wp["images"]]
        on = sum(_cells_covered(c, rects) for t in wp["texts"] if t[2] == 3 for c in _chars(t))
        assert (ri["invisible_on_image_share"] is None) == (n3 == 0)
        if n3:
            assert abs(on / n3 - ri["invisible_on_image_share"]) <= TOL
        if "covered_char_share" in ri:
            covered = sum(1 for t in wp["texts"] if t[3] for c in _chars(t)
                          if any(p and p[0] <= c[0] and c[2] <= p[2] and p[1] <= c[1] and c[3] <= p[3]
                                 for _r, p, o in wp["images"] if o > t[5]))
            assert abs(covered / shown - ri["covered_char_share"]) <= TOL
        if "undecodable_char_share" in ri:
            unmapped = sum(t[1] for t in wp["texts"] if t[0] in ("/T0", "/T1"))
            assert abs(unmapped / shown - ri["undecodable_char_share"]) <= TOL


@pytest.mark.parametrize("recipe", ["S13y", "S13z"])
def test_n96_misread_share_agrees_with_pypdf(scan_doc, g3_rows, recipe):
    """misread_char_share is defined from the generator (a code's UTF-16BE reading under Identity-H with
    no usable ToUnicode against the character drawn); pypdf 6.17.0's extraction reads the same codes."""
    pypdf = pytest.importorskip("pypdf")
    for row in (r for r in g3_rows if r["recipe"] == recipe):
        d = scan_doc(row["doc_id"])
        page = d.gt["pages"][0]
        drawn = "".join(ln["text"] for ln in page["lines"] if ln["font"]["family"] == G.FAMILY_NAMES["mono"])
        got = []

        def visit(text, _cm, _tm, font, _size):
            if font is not None and "DejaVuSansMono" in str(font.get("/BaseFont", "")) and text.strip("\n"):
                got.append(text)

        pypdf.PdfReader(str(d.pdf_path)).pages[0].extract_text(visitor_text=visit)
        read = "".join(got)
        assert len(read) == len(drawn)
        # codes shown: the Type0 lines and the layer's lines (on a native page, its visible Courier lines)
        shown = len(drawn) + sum(len(ll["text"]) for ll in page["text_layer"]["layer_lines"])
        misread = sum(a != b for a, b in zip(read, drawn))
        assert abs(misread / shown - page["rule_inputs"]["misread_char_share"]) <= TOL
        assert (misread == 0) is (recipe == "S13y")


def test_set_g3_b_keys_on_set_g3_pages_only(scan_doc):
    """Scope B: G2's pages carry none of the stage-8 keys (S13b's G2 calibration page)."""
    ri = scan_doc("syn_S13b_office_s132").gt["pages"][0]["rule_inputs"]
    assert not {"images_cover", "invisible_on_image_share", "misread_char_share"} & set(ri)


def test_stage8_ranges_and_references(scan_doc, g3_rows):
    """Each recipe's drawn ranges and route_reference, as approved (README S4_images_cover §4, §8)."""
    for row in (r for r in g3_rows if r["recipe"] in STAGE8):
        page = scan_doc(row["doc_id"]).gt["pages"][0]
        ri, ref, r, s = page["rule_inputs"], page["route_reference"], row["recipe"], row["seed"]
        c = ri["images_cover"]
        if r in ("S13m", "S13n"):
            assert (c, ref, ri["mode3_char_share"]) == (1.0, "perceive", 1.0) and ri["max_image_cover"] < 0.6
        elif r == "S13o":
            assert G._in_band(c, G.S13O_LOW if s % 8 < 4 else G.S13O_HIGH) and ref == "perceive"
        elif r == "S13p":
            band = G.S13P_BANDS[0 if s % 10 < 3 else 1 if s % 10 < 7 else 2]
            assert G._in_band(c, band) and ref == "native"
            assert 0.6 <= ri["mode3_char_share"] <= 0.9 and page["text_layer"]["outlined_lines"]
        elif r == "S13q":
            assert 0.8 < c < 1.0 and ref == "perceive"
        elif r == "S13r":
            assert (c, ri["invisible_on_image_share"], ref) == (1.0, 1.0, "native")
            assert 0.6 <= ri["mode3_char_share"] <= 0.9 and page["text_layer"]["outlined_lines"]
        elif r == "S13s":
            assert 0.5 <= ri["mode3_char_share"] <= 0.6 and ref == "perceive"
        elif r == "S13t":
            assert 0.25 <= ri["undecodable_char_share"] <= 0.46 and ref == "perceive"
        elif r == "S13u":
            assert 0.20 <= ri["undecodable_char_share"] < 0.24 and ref == "native"
        elif r in ("S13v", "S13w"):
            assert 0.6 <= c <= 0.9 and ri["covered_char_share"] == 0.0 and ref == "native"
        elif r == "S13x":
            assert 0.5 <= ri["covered_char_share"] <= 0.98 and 0.6 <= c <= 0.99 and ref == "perceive"
        elif r == "S13y":
            assert 0.5 <= ri["undecodable_char_share"] <= 1.0 and ri["misread_char_share"] == 0.0 and ref == "native"
        else:
            assert ri["misread_char_share"] == ri["undecodable_char_share"] >= 0.25 and ref == "perceive"


def test_stage8_apart_rows_are_the_rule(scan_doc, g3_rows):
    """N98: a set_g3 calibration page is apart iff it is native, its layer holds an exact mode-3 copy,
    mode3_char_share >= 0.5 and the copy lies wholly on an image (invisible_on_image_share 1.0): S13r
    and S13p seed 5007. Only R17 rows carry a layer."""
    apart = set()
    for row in (r for r in g3_rows if r["recipe"].startswith("S13")):
        page = scan_doc(row["doc_id"]).gt["pages"][0]
        tl, ri = page["text_layer"], page["rule_inputs"]
        lines = {ln["id"]: ln["text"] for ln in page["lines"]}
        copy3 = [ll for ll in tl.get("layer_lines", []) if ll["render_mode"] == 3]
        exact = bool(copy3) and tl["quality"] == "native" and all(
            ll["claims_line"] and lines[ll["claims_line"]] == ll["text"] for ll in copy3)
        if (page["route_reference"] == "native" and exact and (ri["mode3_char_share"] or 0) >= 0.5
                and ri["invisible_on_image_share"] == 1.0):
            apart.add(row["doc_id"])
    assert apart == {r["doc_id"] for r in g3_rows if r.get("fit") == "apart"}
    assert apart == {"syn_S13r_office_s5000", "syn_S13r_office_s5001", "syn_S13p_office_s5007"}


TAU3 = 0.25  # R3's threshold, ruled by Olivier at GC54, provisional (not frozen at G3)


def test_n103_boundary_rows_lie_on_their_side_of_tau3(scan_doc, g3_rows):
    """N103: S13t and S13u are "fit": "boundary" (drawn around tau3, no evidence for its value; they count in
    the route check and enter no fit). Truth side: each realised unmapped share lies on its declared side of
    tau3 and route_reference names that side. The route check under the contract is S2's."""
    rows = [r for r in g3_rows if r.get("fit") == "boundary"]
    assert {r["recipe"] for r in rows} == {"S13t", "S13u"} and len(rows) == 8
    for row in rows:
        page = scan_doc(row["doc_id"]).gt["pages"][0]
        u = page["rule_inputs"]["undecodable_char_share"]
        assert (u >= TAU3, page["route_reference"]) == ((True, "perceive") if row["recipe"] == "S13t" else (False, "native"))


def test_n99_seams_tell_the_union_from_one_placement(scan_doc, g3_rows):
    """N99: on the cut-scan pages, from the file, every mode-3 character lies on the union of the
    placements; on some S13m pages some lie on no single placement (lines crossing a seam), so the
    union reading and the one-placement reading differ."""
    differ = 0
    for row in (r for r in g3_rows if r["recipe"] in ("S13m", "S13n", "S13o", "S13q")):
        d = scan_doc(row["doc_id"])
        wp = _walk(d.pdf_path)[0]
        rects = [r for r, _p, _o in wp["images"]]
        chars = [c for t in wp["texts"] if t[2] == 3 for c in _chars(t)]
        assert all(_cells_covered(c, rects) for c in chars)
        one = sum(any(r[0] <= c[0] and c[2] <= r[2] and r[1] <= c[1] and c[3] <= r[3] for r in rects) for c in chars)
        differ += row["recipe"] == "S13m" and one < len(chars)
        enc = next(s for s in d.gt["pages"][0]["degradations"] if s["step"] == "encoding")
        assert len(enc["pieces"]) == len(rects) >= 2
    assert differ >= 1


def test_s13q_placements_overflow_the_page_box(scan_doc, g3_rows):
    """S13q exists to make the union clamp to the page box: on every seed the placements' union runs
    past a vertical and a horizontal page edge, and images_cover is the clamped value."""
    for row in (r for r in g3_rows if r["recipe"] == "S13q"):
        wp = _walk(scan_doc(row["doc_id"]).pdf_path)[0]
        F = wp["frame"]
        rects = [r for r, _p, _o in wp["images"]]
        x0, y0 = min(r[0] for r in rects), min(r[1] for r in rects)
        x1, y1 = max(r[2] for r in rects), max(r[3] for r in rects)
        assert (x0 < F[0]) != (x1 > F[2]) and (y0 < F[1]) != (y1 > F[3])


def test_s13v_clip_meets_no_text_and_the_placement_holds_half(scan_doc, g3_rows):
    """N91: S13v's figure, drawn after the text, has a placement box holding at least half of the
    characters and a clip that meets no text box; S13w's figure has a soft mask."""
    for row in (r for r in g3_rows if r["recipe"] in ("S13v", "S13w")):
        wp = _walk(scan_doc(row["doc_id"]).pdf_path)[0]
        (rect, painted, o_img), = wp["images"]
        chars = [c for t in wp["texts"] for c in _chars(t)]
        inside = sum(rect[0] <= c[0] and c[2] <= rect[2] and rect[1] <= c[1] and c[3] <= rect[3] for c in chars)
        assert inside / len(chars) >= 0.5 and all(t[5] < o_img for t in wp["texts"])
        if row["recipe"] == "S13w":
            assert painted is None
        else:
            assert painted is not None and not any(
                min(t[3][2], painted[2]) > max(t[3][0], painted[0]) and min(t[3][3], painted[3]) > max(t[3][1], painted[1])
                for t in wp["texts"])

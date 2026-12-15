"""
Gate K10 — the text-layer probe, and the route rule that reads it (K10.21).

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-13

WP-SCAN G2, M3 (draft §5.1; FREEZE_S2 1.6 and §7 M3; INTERFACES GC34 and GC53). The probe
measures, per page, the eight keys of the route record and the two measures the fit reads.
These tests build their own pdfs with a small byte writer, so that a claim about the probe
rests on bytes written here and not on another lane's generator; the cross-check against
S4's synthetic set is the calibration measurement (G2_prep/S2_route_fit/, F5, and
G2_prep/S2_route_fix/ for GC53). The last part tests the rule, `text_layer_route`, and its
five thresholds: four ruled, one fitted by that measurement.

Unless a test says otherwise, a page is 200 x 200 pt, `F1` is Courier (WinAnsi, no
`/Widths`: advance 0.6 em, ascent 0.629 em, descent 0.157 em from the base-14 metrics), and
`Im1` is a 1 x 1 image. At 10 pt a Courier code is 6 pt wide and its band runs from 1.57 pt
below the baseline to 6.29 pt above it.
"""

from __future__ import annotations

import inspect
import json
import math
import re
from pathlib import Path

import pytest

import ragix_kernels
from ragix_kernels.saqqara.adapters.pdf import MAX_FORM_DEPTH
from ragix_kernels.saqqara.analyzers.contract import (
    COVERED_SHARE_THRESHOLD,
    IMAGE_COVER_THRESHOLD,
    INVISIBLE_ON_IMAGE_THRESHOLD,
    INVISIBLE_SHARE_THRESHOLD,
    UNMAPPED_SHARE_THRESHOLD,
    text_layer_route,
)
from ragix_kernels.saqqara.adapters.text_layer_probe import (
    CHAR_KEYS,
    MEASURE_KEYS,
    PROBE_SKIPS,
    ROUTE_KEYS,
    probe,
)

# ------------------------------------------------------------------------- byte writer


def _n(value: float) -> bytes:
    """A pdf number: plain decimal, never an exponent."""
    text = ("%.6f" % value).rstrip("0").rstrip(".")
    return (text if text not in ("", "-0") else "0").encode()


class Doc:
    """A minimal pdf: numbered objects, one page tree, a classic cross-reference table."""

    def __init__(self) -> None:
        self.objects: list[bytes | None] = [b"<< /Type /Catalog /Pages 2 0 R >>", None]
        self.kids: list[int] = []
        self.courier = self.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>")
        self.image = self.stream(b"/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray "
                                 b"/BitsPerComponent 8", b"\x80")

    def reserve(self) -> int:
        self.objects.append(None)
        return len(self.objects)

    def add(self, body: bytes, number: int | None = None) -> int:
        number = number or self.reserve()
        self.objects[number - 1] = body
        return number

    def stream(self, head: bytes, data: bytes, number: int | None = None) -> int:
        return self.add(b"<< " + head + b" /Length " + _n(len(data)) + b" >>\nstream\n" + data + b"\nendstream",
                        number)

    def form(self, content: bytes, resources: bytes = b"<< >>", matrix: bytes = b"[1 0 0 1 0 0]",
             number: int | None = None) -> int:
        return self.stream(b"/Type /XObject /Subtype /Form /BBox [-1000 -1000 1000 1000] /Matrix " + matrix
                           + b" /Resources " + resources, content, number)

    def page(self, content: bytes | None, resources: bytes, media=(0, 0, 200, 200), crop=None) -> int:
        head = b"<< /Type /Page /Parent 2 0 R /MediaBox [" + b" ".join(_n(v) for v in media) + b"]"
        if crop is not None:
            head += b" /CropBox [" + b" ".join(_n(v) for v in crop) + b"]"
        if content is not None:
            head += b" /Contents " + ref(self.stream(b"", content))
        number = self.add(head + b" /Resources " + resources + b" >>")
        self.kids.append(number)
        return number

    def resources(self, fonts=None, xobjects=None) -> bytes:
        fonts = {"F1": self.courier, **(fonts or {})}
        xobjects = {"Im1": self.image, **(xobjects or {})}
        def table(entries):
            return b"<< " + b" ".join(b"/" + k.encode() + b" " + ref(v) for k, v in entries.items()) + b" >>"
        return b"<< /Font " + table(fonts) + b" /XObject " + table(xobjects) + b" >>"

    def build(self) -> bytes:
        self.objects[1] = (b"<< /Type /Pages /Kids [" + b" ".join(ref(k) for k in self.kids) + b"] /Count "
                           + _n(len(self.kids)) + b" >>")
        out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for number, body in enumerate(self.objects, start=1):
            offsets.append(len(out))
            out += _n(number) + b" 0 obj\n" + (body if body is not None else b"null") + b"\nendobj\n"
        start = len(out)
        out += b"xref\n0 " + _n(len(self.objects) + 1) + b"\n0000000000 65535 f \n"
        for offset in offsets:
            out += b"%010d 00000 n \n" % offset
        out += (b"trailer\n<< /Size " + _n(len(self.objects) + 1) + b" /Root 1 0 R >>\nstartxref\n"
                + _n(start) + b"\n%%EOF\n")
        return bytes(out)

    def write(self, folder: Path, name: str = "probe.pdf") -> Path:
        path = folder / name
        path.write_bytes(self.build())
        return path


def ref(number: int) -> bytes:
    return _n(number) + b" 0 R"


def place(x0: float, y0: float, x1: float, y1: float, name: bytes = b"Im1") -> bytes:
    """An image placed on the box [x0, x1] x [y0, y1] by an axis-aligned cm."""
    return (b" q " + b" ".join(_n(v) for v in (x1 - x0, 0, 0, y1 - y0, x0, y0)) + b" cm /" + name
            + b" Do Q ")


FULL = place(0, 0, 200, 200)


def run(tmp_path: Path, content: bytes | None, doc: Doc | None = None, fonts=None, xobjects=None,
        media=(0, 0, 200, 200), crop=None) -> tuple[dict, dict]:
    """One page, probed: its dict and the document's skips."""
    doc = doc or Doc()
    doc.page(content, doc.resources(fonts, xobjects), media, crop)
    result = probe(doc.write(tmp_path))
    assert len(result["pages"]) == 1
    return result["pages"][0], result["skips"]


def counts(page: dict) -> dict:
    return {k: page[k] for k in CHAR_KEYS}


def zeros(**overrides) -> dict:
    return {**dict.fromkeys(CHAR_KEYS, 0), **overrides}


def to_unicode(doc: Doc, pairs: list[tuple[bytes, bytes]], width: int = 1) -> int:
    """A /ToUnicode CMap from (code hex, unicode hex) pairs."""
    space = (b"<00> <FF>" if width == 1 else b"<0000> <FFFF>")
    body = (b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
            b"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
            b"/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n" + space
            + b"\nendcodespacerange\n" + _n(len(pairs)) + b" beginbfchar\n"
            + b"".join(b"<" + c + b"> <" + u + b">\n" for c, u in pairs)
            + b"endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend")
    return doc.stream(b"", body)


def descriptor(doc: Doc, extra: bytes = b"/Ascent 629 /Descent -157") -> int:
    return doc.add(b"<< /Type /FontDescriptor /FontName /X /Flags 32 /ItalicAngle 0 /StemV 80 " + extra + b" >>")


def type0(doc: Doc, encoding: bytes = b"/Identity-H", unicode: int | None = None,
          widths: bytes = b"[1 [500 600]] /DW 1000") -> int:
    fd = descriptor(doc, b"/Ascent 800 /Descent -200 /FontBBox [0 -200 1000 800]")
    cid = doc.add(b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /X /CIDSystemInfo << /Registry (Adobe) "
                  b"/Ordering (Identity) /Supplement 0 >> /FontDescriptor " + ref(fd) + b" /W " + widths + b" >>")
    tail = b" /ToUnicode " + ref(unicode) if unicode else b""
    return doc.add(b"<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding " + encoding
                   + b" /DescendantFonts [" + ref(cid) + b"]" + tail + b" >>")


# ---------------------------------------------------------------------- vocabulary


def test_the_eight_route_keys_the_two_measures_and_the_skips_are_declared_in_order():
    assert ROUTE_KEYS == ("chars_shown", "chars_invisible", "chars_covered", "chars_clip_only",
                          "full_page_image", "images_cover", "chars_invisible_on_image",
                          "chars_unmapped")
    assert MEASURE_KEYS == ("image_placements", "chars_extent_unknown")
    assert set(CHAR_KEYS) == {k for k in ROUTE_KEYS + MEASURE_KEYS if k.startswith("chars_")}
    assert PROBE_SKIPS == ("form-cycle", "form-too-deep", "xobject-unresolvable", "probe-cmap-unsupported")


def test_a_page_carries_its_number_the_route_keys_and_the_measures_in_plain_json(tmp_path):
    page, skips = run(tmp_path, b"BT /F1 10 Tf 20 100 Td (ab) Tj ET" + FULL)
    assert list(page) == ["page", *ROUTE_KEYS, *MEASURE_KEYS]
    assert page["page"] == 1
    assert skips == dict.fromkeys(PROBE_SKIPS, 0)
    assert json.loads(json.dumps(page)) == page
    assert page["image_placements"] == [[0.0, 0.0, 200.0, 200.0]]


def test_a_page_without_content_shows_nothing_and_counts_no_skip(tmp_path):
    page, skips = run(tmp_path, None)
    assert counts(page) == zeros()
    assert page["full_page_image"] == page["images_cover"] == 0.0 and page["image_placements"] == []
    assert skips == dict.fromkeys(PROBE_SKIPS, 0)


def test_the_pages_come_in_file_order_with_their_numbers(tmp_path):
    doc = Doc()
    for text in (b"(a)", b"(bc)", b"(def)"):
        doc.page(b"BT /F1 10 Tf 20 100 Td " + text + b" Tj ET", doc.resources())
    pages = probe(doc.write(tmp_path))["pages"]
    assert [(p["page"], p["chars_shown"]) for p in pages] == [(1, 1), (2, 2), (3, 3)]


# --------------------------------------------------------------------------- modes


def test_mode_3_codes_are_invisible_and_spaces_count(tmp_path):
    page, _ = run(tmp_path, b"BT /F1 10 Tf 20 100 Td 3 Tr (ab c) Tj 0 Tr (de) Tj ET")
    assert counts(page) == zeros(chars_shown=6, chars_invisible=4)


def test_the_render_mode_is_graphics_state_saved_by_q_and_kept_across_text_objects(tmp_path):
    content = (b"q 3 Tr BT /F1 10 Tf 20 100 Td (ab) Tj ET BT 20 80 Td (cd) Tj ET Q "
               b"BT /F1 10 Tf 20 60 Td (ef) Tj ET")
    page, _ = run(tmp_path, content)
    assert counts(page) == zeros(chars_shown=6, chars_invisible=4)


@pytest.mark.parametrize("mode", range(8))
def test_only_a_visible_mode_can_be_covered_and_mode_7_is_counted_apart(tmp_path, mode):
    page, _ = run(tmp_path, b"BT /F1 10 Tf " + _n(mode) + b" Tr 20 100 Td (ab) Tj ET" + FULL)
    assert counts(page) == zeros(chars_shown=2,
                                 chars_invisible=2 if mode == 3 else 0,
                                 chars_invisible_on_image=2 if mode == 3 else 0,
                                 chars_clip_only=2 if mode == 7 else 0,
                                 chars_covered=0 if mode in (3, 7) else 2)


def test_a_malformed_render_mode_leaves_the_mode_unchanged(tmp_path):
    page, _ = run(tmp_path, b"BT /F1 10 Tf 3 Tr 9 Tr 20 100 Td (ab) Tj ET")
    assert page["chars_invisible"] == 2


# ----------------------------------------------------------------- shows and spacing


def test_tj_kerning_quote_and_double_quote_count_every_code_and_move_the_pen(tmp_path):
    """ab sits on 20..32 under the image; the kern moves c 10 pt right, out of it."""
    content = (b"BT /F1 10 Tf 12 TL 20 150 Td [(ab) -1000 (c)] TJ (de) ' 1 2 (fg) \" ET"
               + place(19, 145, 33, 165))
    page, _ = run(tmp_path, content)
    assert counts(page) == zeros(chars_shown=7, chars_covered=2)


@pytest.mark.parametrize("state, text, covered", [
    (b"", b"a", 1),
    (b"200 Tz", b"a", 0),
    (b"50 Tz", b"a", 1),
    (b"3 Tc", b"a", 0),
    (b"-3 Tc", b"a", 1),
    (b"3 Tw", b"a", 1),
    (b"3 Tw", b" ", 0),
    (b"0 Tw", b" ", 1),
    (b"20 Ts", b"a", 0),
    (b"-2 Ts", b"a", 1),
    (b"-5 Ts", b"a", 0),
])
def test_scaling_spacing_and_rise_shape_the_box(tmp_path, state, text, covered):
    """The image spans [19, 27] x [95, 108]; the default box is [20, 26] x [98.43, 106.29]."""
    content = b"BT /F1 10 Tf " + state + b" 20 100 Td (" + text + b") Tj ET" + place(19, 95, 27, 108)
    page, _ = run(tmp_path, content)
    assert page["chars_covered"] == covered


def test_a_box_on_the_edges_of_a_placement_is_inside_it(tmp_path):
    """Widths 500 and a band of [-250, 750], all exact in binary: a spans [20, 25] x
    [97.5, 107.5], the image's own box. Containment is inclusive, as in S4's design."""
    doc = Doc()
    fd = descriptor(doc, b"/Ascent 750 /Descent -250")
    f2 = doc.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /W3 /FirstChar 97 /LastChar 97 /Widths [500] "
                 b"/FontDescriptor " + ref(fd) + b" >>")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td (a) Tj ET" + place(20, 97.5, 25, 107.5),
                  doc=doc, fonts={"F2": f2})
    assert page["chars_covered"] == 1


def test_a_rotated_text_matrix_gives_the_axis_aligned_box_of_the_turned_code(tmp_path):
    """Turned a quarter: x runs 93.71..101.57 and y 100..106."""
    content = b"BT /F1 10 Tf 0 1 -1 0 100 100 Tm (a) Tj ET"
    inside, _ = run(tmp_path, content + place(93.5, 99.5, 101.8, 106.5))
    assert inside["chars_covered"] == 1
    narrow, _ = run(tmp_path, content + place(94, 99.5, 101.8, 106.5))
    assert narrow["chars_covered"] == 0


# ----------------------------------------------------------------------- composite


def test_a_type0_identity_h_code_is_two_bytes_with_its_cid_widths(tmp_path):
    """CID 1 is 5 pt wide and CID 2 is 6 pt, from /W; CIDs 3 and 4 take /DW, 10 pt each."""
    doc = Doc()
    f2 = type0(doc)
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td <0001000200030004> Tj ET" + place(19, 95, 31.5, 110),
                  doc=doc, fonts={"F2": f2})
    assert counts(page) == zeros(chars_shown=4, chars_covered=2, chars_unmapped=4)


def test_word_spacing_never_applies_to_a_two_byte_code(tmp_path):
    doc = Doc()
    f2 = type0(doc, widths=b"[32 [600]]")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 5 Tw 20 100 Td <0020> Tj ET" + place(19, 95, 27, 110),
                  doc=doc, fonts={"F2": f2})
    assert page["chars_covered"] == 1


def test_a_cid_without_width_and_without_an_explicit_dw_has_an_unknown_extent(tmp_path):
    doc = Doc()
    f2 = type0(doc, widths=b"[1 [500]]")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td <00010002> Tj ET" + FULL, doc=doc, fonts={"F2": f2})
    assert counts(page) == zeros(chars_shown=2, chars_covered=1, chars_extent_unknown=1, chars_unmapped=2)


def test_identity_v_codes_are_counted_and_their_extents_are_unknown(tmp_path):
    doc = Doc()
    f2 = type0(doc, encoding=b"/Identity-V")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td <00010002> Tj ET" + FULL, doc=doc, fonts={"F2": f2})
    assert counts(page) == zeros(chars_shown=2, chars_extent_unknown=2, chars_unmapped=2)


def test_any_other_cmap_nulls_its_page_once_and_leaves_the_image_measure(tmp_path):
    doc = Doc()
    f2 = type0(doc, encoding=b"/UniJIS-UCS2-H")
    resources = doc.resources({"F2": f2})
    doc.page(b"BT /F1 10 Tf 20 150 Td (ab) Tj /F2 10 Tf 20 100 Td <00010002> Tj <0003> Tj ET"
             + place(0, 0, 100, 200), resources)
    doc.page(b"BT /F1 10 Tf 20 100 Td (ab) Tj ET", resources)
    doc.page(b"BT /F2 10 Tf 20 100 Td <0001> Tj ET", resources)
    result = probe(doc.write(tmp_path))
    first, second, third = result["pages"]
    assert counts(first) == dict.fromkeys(CHAR_KEYS) == counts(third)
    assert first["full_page_image"] == 0.5 and first["image_placements"] == [[0.0, 0.0, 100.0, 200.0]]
    assert counts(second) == zeros(chars_shown=2)
    assert result["skips"]["probe-cmap-unsupported"] == 2


# ----------------------------------------------------------------------------- forms


def _nested(doc: Doc) -> int:
    """Fm1 (x2) invokes Fm2 (+5 in x), which shows abc at its origin: 20..56 x 6.86..22.58."""
    fm2 = doc.form(b"BT /F1 10 Tf (abc) Tj ET", b"<< /Font << /F1 " + ref(doc.courier) + b" >> >>",
                   b"[1 0 0 1 5 0]")
    return doc.form(b"/Fm2 Do", b"<< /XObject << /Fm2 " + ref(fm2) + b" >> >>", b"[2 0 0 2 0 0]")


@pytest.mark.parametrize("box, covered", [
    ((19, 5.5, 57, 23.5), 3),
    ((21, 5.5, 57, 23.5), 2),
    ((19, 7, 57, 23.5), 0),
])
def test_text_in_nested_forms_counts_once_under_every_matrix(tmp_path, box, covered):
    doc = Doc()
    fm1 = _nested(doc)
    page, _ = run(tmp_path, b"q 1 0 0 1 10 10 cm /Fm1 Do Q" + place(*box), doc=doc, xobjects={"Fm1": fm1})
    assert counts(page) == zeros(chars_shown=3, chars_covered=covered)


def test_a_form_does_not_leak_its_state_and_inherits_the_invoking_one(tmp_path):
    """The form sets mode 3 and shows; the page's next show is back in mode 0. The form
    shows with the font and the mode the page set before invoking it."""
    doc = Doc()
    fm = doc.form(b"3 Tr BT 20 100 Td (ab) Tj ET")
    fm_inherit = doc.form(b"BT 20 80 Td (cd) Tj ET")
    content = (b"BT /F1 10 Tf ET /Fm1 Do BT 20 60 Td (ef) Tj ET "
               b"q 3 Tr /Fm2 Do Q")
    page, _ = run(tmp_path, content, doc=doc, xobjects={"Fm1": fm, "Fm2": fm_inherit})
    assert counts(page) == zeros(chars_shown=6, chars_invisible=4, chars_extent_unknown=0)


def test_a_form_without_resources_gets_none(tmp_path):
    doc = Doc()
    fm = doc.stream(b"/Type /XObject /Subtype /Form /BBox [0 0 200 200]", b"BT /F1 10 Tf 20 100 Td (ab) Tj ET")
    page, _ = run(tmp_path, b"/Fm1 Do", doc=doc, xobjects={"Fm1": fm})
    assert counts(page) == zeros(chars_shown=2, chars_extent_unknown=2, chars_unmapped=2)


def test_an_image_in_a_form_is_placed_through_the_form_matrix(tmp_path):
    doc = Doc()
    fm = doc.form(b"q 100 0 0 100 0 0 cm /Im1 Do Q", b"<< /XObject << /Im1 " + ref(doc.image) + b" >> >>",
                  b"[1 0 0 1 50 50]")
    page, _ = run(tmp_path, b"/Fm1 Do", doc=doc, xobjects={"Fm1": fm})
    assert page["image_placements"] == [[50.0, 50.0, 150.0, 150.0]]
    assert page["full_page_image"] == 0.25


def test_a_form_cycle_is_counted_and_its_text_counted_once(tmp_path):
    doc = Doc()
    number = doc.reserve()
    doc.form(b"BT /F1 10 Tf 20 100 Td (a) Tj ET /Fm1 Do",
             b"<< /Font << /F1 " + ref(doc.courier) + b" >> /XObject << /Fm1 " + ref(number) + b" >> >>",
             number=number)
    page, skips = run(tmp_path, b"/Fm1 Do", doc=doc, xobjects={"Fm1": number})
    assert page["chars_shown"] == 1
    assert skips["form-cycle"] == 1


def test_a_chain_deeper_than_max_form_depth_is_counted_where_it_stops(tmp_path):
    doc = Doc()
    font = b"/Font << /F1 " + ref(doc.courier) + b" >>"
    inner = doc.form(b"BT /F1 10 Tf 20 100 Td (a) Tj ET", b"<< " + font + b" >>")
    for _ in range(MAX_FORM_DEPTH):
        inner = doc.form(b"BT /F1 10 Tf 20 100 Td (a) Tj ET /Fn Do",
                         b"<< " + font + b" /XObject << /Fn " + ref(inner) + b" >> >>")
    page, skips = run(tmp_path, b"/Fn Do", doc=doc, xobjects={"Fn": inner})
    assert page["chars_shown"] == MAX_FORM_DEPTH
    assert skips["form-too-deep"] == 1


def test_an_unresolvable_xobject_and_an_unopenable_stream_are_counted_with_partial_counts(tmp_path):
    doc = Doc()
    broken = doc.stream(b"/Type /XObject /Subtype /Form /BBox [0 0 200 200] /Filter /FooDecode",
                        b"no reader knows this filter")
    missing = 999
    page, skips = run(tmp_path, b"BT /F1 10 Tf 20 100 Td (ab) Tj ET /Bad Do /Broken Do", doc=doc,
                      xobjects={"Bad": missing, "Broken": broken})
    assert page["chars_shown"] == 2
    assert skips["xobject-unresolvable"] == 2


# ---------------------------------------------------------------------------- images


@pytest.mark.parametrize("media, crop, box, share", [
    ((0, 0, 200, 200), None, (0, 0, 100, 100), 0.25),
    ((0, 0, 400, 400), (0, 0, 200, 200), (0, 0, 200, 200), 1.0),
    ((0, 0, 400, 400), (0, 0, 200, 200), (0, 0, 400, 400), 1.0),
    ((0, 0, 400, 400), (0, 0, 200, 200), (0, 0, 100, 200), 0.5),
    ((0, 0, 400, 400), (0, 0, 200, 200), (200, 200, 400, 400), 0.0),
    ((0, 0, 200, 200), (100, 0, 300, 200), (100, 0, 200, 200), 1.0),
    ((0, 0, 200, 200), (100, 0, 300, 200), (0, 0, 150, 200), 0.5),
])
def test_the_page_box_is_the_cropbox_within_the_mediabox(tmp_path, media, crop, box, share):
    page, _ = run(tmp_path, place(*box), media=media, crop=crop)
    assert page["full_page_image"] == page["images_cover"] == share


def test_the_largest_single_placement_gives_the_page_cover_never_their_sum(tmp_path):
    page, _ = run(tmp_path, place(0, 0, 100, 200) + place(100, 0, 200, 200) + place(0, 0, 50, 50))
    assert page["full_page_image"] == 0.5
    assert page["images_cover"] == 1.0
    assert len(page["image_placements"]) == 3


def test_an_inline_image_is_a_placement(tmp_path):
    content = (b"BT /F1 10 Tf 20 100 Td (ab) Tj ET "
               b"q 200 0 0 100 0 50 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \x80 EI Q")
    page, _ = run(tmp_path, content)
    assert page["image_placements"] == [[0.0, 50.0, 200.0, 150.0]]
    assert page["full_page_image"] == 0.5
    assert page["chars_covered"] == 2


def test_text_drawn_before_an_image_is_covered_and_text_drawn_after_is_not(tmp_path):
    page, _ = run(tmp_path, b"BT /F1 10 Tf 20 100 Td (ab) Tj ET" + FULL + b"BT /F1 10 Tf 20 80 Td (cd) Tj ET")
    assert counts(page) == zeros(chars_shown=4, chars_covered=2)


def test_a_partial_cover_is_not_a_cover(tmp_path):
    """a spans 20..26 and the image starts at 23; b spans 26..32, inside."""
    page, _ = run(tmp_path, b"BT /F1 10 Tf 20 100 Td (ab) Tj ET" + place(23, 0, 200, 200))
    assert page["chars_covered"] == 1


# ------------------------------------------------------- images_cover, the union (GC53)


_LETTER = (0, 0, 612, 841.89)


def test_eight_strips_tiling_the_page_cover_it_exactly_once_and_the_rule_accepts_it(tmp_path):
    """Eight strips 76.5 pt wide tile a 612 x 841.89 page edge to edge. Summed in floats, their
    union comes to just over the page (S4 saw the same on S13b, 1.0000000000000002); the probe
    caps it at 1.0, so the rule's [0, 1] check accepts the page. One strip is an eighth of the
    page. The mode-3 line straddles the first edge, at 76.5: on the union, though on no single
    strip, so all four codes lie on an image."""
    strips = b"".join(place(76.5 * k, 0, 76.5 * (k + 1), 841.89) for k in range(8))
    area = 0.0
    for _ in range(8):
        area += 76.5 * 841.89
    assert area / (612 * 841.89) > 1.0
    page, _ = run(tmp_path, b"BT /F1 10 Tf 3 Tr 70 400 Td (abcd) Tj ET" + strips, media=_LETTER)
    assert page["images_cover"] == 1.0
    assert page["full_page_image"] == 0.125
    assert counts(page) == zeros(chars_shown=4, chars_invisible=4, chars_invisible_on_image=4)
    assert text_layer_route(page) == ROUTE


@pytest.mark.parametrize("boxes, union, largest", [
    ([(0, 0, 100, 100), (50, 50, 150, 150)], 0.4375, 0.25),
    ([(0, 0, 120, 200), (80, 0, 200, 200)], 1.0, 0.6),
    ([(0, 0, 100, 100), (0, 0, 100, 100)], 0.25, 0.25),
    ([(0, 0, 100, 100), (25, 25, 75, 75)], 0.25, 0.25),
])
def test_two_overlapping_images_count_their_overlap_once(tmp_path, boxes, union, largest):
    page, _ = run(tmp_path, b"".join(place(*box) for box in boxes))
    assert (page["images_cover"], page["full_page_image"]) == (union, largest)


@pytest.mark.parametrize("boxes, union", [
    ([(-100, 0, 100, 200)], 0.5),
    ([(-100, -100, 100, 100), (50, 150, 300, 300)], 0.4375),
    ([(200, 0, 300, 200), (0, -50, 200, 0)], 0.0),
])
def test_an_image_partly_or_wholly_off_the_page_counts_only_its_part_on_it(tmp_path, boxes, union):
    """Each placement is clipped to the page box first: 100 x 100 and 150 x 50 on a 200 x 200
    page, no overlap; a placement touching the page only along an edge covers nothing."""
    page, _ = run(tmp_path, b"".join(place(*box) for box in boxes))
    assert page["images_cover"] == union


def test_a_rotated_image_counts_its_box_an_upper_bound_of_what_it_paints(tmp_path):
    """cm [60 80 -80 60 100 20] turns and scales the unit square onto the parallelogram (100, 20),
    (160, 100), (80, 160), (20, 80), which paints |ad - bc| = 10000 pt2; its axis-aligned box,
    x and y 20..160, is (|a| + |c|)(|b| + |d|) = 19600 pt2. Both covers read the box. A mode-3
    code at (25, 30), outside the painted parallelogram and inside its box, counts on the image:
    the over-cover errs toward perception."""
    content = b"BT /F1 10 Tf 3 Tr 25 30 Td (a) Tj ET q 60 80 -80 60 100 20 cm /Im1 Do Q"
    page, _ = run(tmp_path, content)
    assert page["image_placements"] == [[20.0, 20.0, 160.0, 160.0]]
    assert page["images_cover"] == page["full_page_image"] == 19600 / 40000
    assert (60 + 80) * (80 + 60) == 19600 and abs(60 * 60 - 80 * -80) == 10000
    assert page["chars_invisible_on_image"] == 1


# --------------------------------------------- chars_invisible_on_image (GC53, N93)


@pytest.mark.parametrize("text, image, on_image", [
    (b"(abcd)", place(0, 0, 100, 200), 4),
    (b"(abcd)", place(0, 0, 32, 200), 2),
    (b"(abcd)", place(0, 0, 31.9, 200), 1),
    (b"(abcd)", place(0, 0, 23, 200) + place(23, 0, 200, 200), 4),
    (b"(abcd)", place(0, 0, 23, 200) + place(23.1, 0, 200, 200), 3),
    (b"(abcd)", place(0, 0, 200, 99) + place(0, 99, 200, 200), 4),
    (b"(abcd)", place(0, 0, 200, 99) + place(0, 99.5, 200, 200), 0),
    (b"(abcd)", place(150, 150, 190, 190), 0),
])
def test_a_mode_3_code_lies_on_an_image_when_its_whole_box_lies_inside_their_union(
        tmp_path, text, image, on_image):
    """At 20, 100 the codes span 20..26, 26..32, 32..38, 38..44, each over y 98.43..106.29.
    Partly on and partly off one image, only the codes inside count; a code across two images
    that meet counts, across a gap it does not, in x or in y; a logo elsewhere holds none."""
    page, _ = run(tmp_path, b"BT /F1 10 Tf 3 Tr 20 100 Td " + text + b" Tj ET" + image)
    assert counts(page) == zeros(chars_shown=4, chars_invisible=4, chars_invisible_on_image=on_image)


def test_an_image_drawn_before_the_mode_3_layer_holds_it_too(tmp_path):
    """Drawing order does not matter to mode 3, which paints nothing: unlike chars_covered."""
    page, _ = run(tmp_path, FULL + b"BT /F1 10 Tf 3 Tr 20 100 Td (ab) Tj 0 Tr (cd) Tj ET")
    assert counts(page) == zeros(chars_shown=4, chars_invisible=2, chars_invisible_on_image=2)


def test_a_mode_3_code_whose_box_cannot_be_read_is_never_on_an_image(tmp_path):
    """No metrics at all: the codes are counted, never on the image, and chars_extent_unknown
    stays the visible codes' measure."""
    doc = Doc()
    f2 = doc.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /NotABaseFont >>")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 3 Tr 20 100 Td (ab) Tj ET" + FULL, doc=doc, fonts={"F2": f2})
    assert counts(page) == zeros(chars_shown=2, chars_invisible=2)


# --------------------------------------------------------------------------- extents


def test_a_font_without_any_metrics_gives_unknown_extents_never_covered(tmp_path):
    doc = Doc()
    f2 = doc.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /NotABaseFont >>")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td (ab) Tj ET" + FULL, doc=doc, fonts={"F2": f2})
    assert counts(page) == zeros(chars_shown=2, chars_extent_unknown=2)


@pytest.mark.parametrize("missing, unknown, covered", [(b"", 2, 2), (b" /MissingWidth 600", 0, 4)])
def test_an_unknown_advance_loses_the_pen_until_the_next_positioning(tmp_path, missing, unknown, covered):
    """Only a has a width. In aba, b is unknown, so the second a's position is too; the Td
    after it positions the pen again. An explicit /MissingWidth gives b its advance."""
    doc = Doc()
    fd = descriptor(doc, b"/Ascent 629 /Descent -157" + missing)
    f2 = doc.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /W1 /FirstChar 97 /LastChar 97 /Widths [600] "
                 b"/FontDescriptor " + ref(fd) + b" >>")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td (aba) Tj 0 -20 Td (a) Tj ET" + FULL,
                  doc=doc, fonts={"F2": f2})
    assert counts(page) == zeros(chars_shown=4, chars_extent_unknown=unknown, chars_covered=covered)


def test_the_core_metrics_give_a_base_font_its_own_widths(tmp_path):
    """Helvetica i is 222 and W is 944: at 10 pt, i spans 20..22.22 and W 22.22..31.66."""
    doc = Doc()
    f2 = doc.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    content = b"BT /F2 10 Tf 20 100 Td (iW) Tj ET"
    left, _ = run(tmp_path, content + place(19, 95, 22.3, 110), doc=doc, fonts={"F2": f2})
    doc = Doc()
    f2 = doc.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    right, _ = run(tmp_path, content + place(22.1, 95, 32, 110), doc=doc, fonts={"F2": f2})
    assert (left["chars_covered"], right["chars_covered"]) == (1, 1)


def test_widths_written_in_the_file_win_over_the_core_metrics(tmp_path):
    """/Widths gives i 600, so it spans 20..26; W is outside /Widths and gets no core width."""
    doc = Doc()
    f2 = doc.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding "
                 b"/FirstChar 105 /LastChar 105 /Widths [600] >>")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td (iW) Tj ET" + place(19, 95, 22.3, 110),
                  doc=doc, fonts={"F2": f2})
    assert counts(page) == zeros(chars_shown=2, chars_extent_unknown=1)


@pytest.mark.parametrize("font, covered", [
    (b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding /FontDescriptor {fd} >>", 1),
    (b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>", 0),
    (b"<< /Type /Font /Subtype /Type1 /BaseFont /W2 /FirstChar 97 /LastChar 97 /Widths [600] "
     b"/FontDescriptor {bbox} >>", 1),
])
def test_the_band_comes_from_the_descriptor_then_the_core_metrics_then_the_bbox(tmp_path, font, covered):
    """The image spans y 99.5..110.5. A band of [0, 1000] puts a on 100..110, inside; Courier's
    core band starts at 98.43, below it."""
    doc = Doc()
    fd = descriptor(doc, b"/Ascent 1000 /Descent 0")
    bbox = descriptor(doc, b"/FontBBox [0 0 600 1000]")
    body = font.replace(b"{fd}", ref(fd)).replace(b"{bbox}", ref(bbox))
    f2 = doc.add(body)
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td (a) Tj ET" + place(19, 99.5, 27, 110.5),
                  doc=doc, fonts={"F2": f2})
    assert page["chars_covered"] == covered


def _type3(doc: Doc, matrix: bytes = b"[0.01 0 0 0.01 0 0]", names: bytes = b"/a") -> int:
    proc = doc.stream(b"", b"50 0 d0")
    return doc.add(b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 50 80] /FontMatrix " + matrix
                   + b" /CharProcs << " + names + b" " + ref(proc) + b" >> /Encoding << /Type /Encoding "
                   b"/Differences [97 " + names + b"] >> /FirstChar 97 /LastChar 97 /Widths [50] /Resources << >> >>")


@pytest.mark.parametrize("right, covered", [(25.5, 1), (24.5, 0)])
def test_a_type3_font_is_measured_through_its_font_matrix(tmp_path, right, covered):
    """Width 50 x 0.01 = 0.5 em, 5 pt at 10 pt: a spans 20..25; its band is 0..8 pt."""
    doc = Doc()
    f2 = _type3(doc)
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td (a) Tj ET" + place(19, 99, right, 108.5),
                  doc=doc, fonts={"F2": f2})
    assert counts(page) == zeros(chars_shown=1, chars_covered=covered)


def test_a_skewed_type3_font_matrix_gives_an_unknown_extent(tmp_path):
    doc = Doc()
    f2 = _type3(doc, matrix=b"[0.01 0.001 0 0.01 0 0]")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td (a) Tj ET" + FULL, doc=doc, fonts={"F2": f2})
    assert counts(page) == zeros(chars_shown=1, chars_extent_unknown=1)


@pytest.mark.parametrize("content", [b"BT /F9 10 Tf 20 100 Td (ab) Tj ET", b"BT 20 100 Td (ab) Tj ET"])
def test_a_font_the_resources_do_not_hold_counts_one_code_per_byte_unknown_and_unmapped(tmp_path, content):
    page, skips = run(tmp_path, content + FULL)
    assert counts(page) == zeros(chars_shown=2, chars_extent_unknown=2, chars_unmapped=2)
    assert skips == dict.fromkeys(PROBE_SKIPS, 0)


# --------------------------------------------------------------------------- unmapped


def _helvetica(doc: Doc, differences: bytes = b"[97 /g1]", unicode: int | None = None) -> int:
    tail = b" /ToUnicode " + ref(unicode) if unicode else b""
    return doc.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << /Type /Encoding "
                   b"/BaseEncoding /WinAnsiEncoding /Differences " + differences + b" >>" + tail + b" >>")


@pytest.mark.parametrize("pairs, unmapped", [
    (None, 1),
    ([(b"61", b"0078")], 0),
    ([(b"61", b"FFFD")], 1),
    ([(b"61", b"25A1")], 0),
])
def test_a_glyph_name_outside_the_agl_is_unmapped_unless_tounicode_maps_it(tmp_path, pairs, unmapped):
    """a is /g1, outside the Adobe Glyph List; b keeps WinAnsi's b. A /ToUnicode entry decides
    first: a value maps the code, U+FFFD does not, and U+25A1 is a value like any other."""
    doc = Doc()
    f2 = _helvetica(doc, unicode=to_unicode(doc, pairs) if pairs else None)
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td (ab) Tj ET", doc=doc, fonts={"F2": f2})
    assert page["chars_unmapped"] == unmapped
    assert page["chars_shown"] == 2


def test_a_glyph_name_in_the_agl_is_mapped(tmp_path):
    doc = Doc()
    f2 = _helvetica(doc, differences=b"[97 /Euro]")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td (ab) Tj ET", doc=doc, fonts={"F2": f2})
    assert page["chars_unmapped"] == 0


def test_a_type3_font_with_names_outside_the_agl_is_unmapped(tmp_path):
    doc = Doc()
    f2 = _type3(doc, names=b"/1")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td (a) Tj ET", doc=doc, fonts={"F2": f2})
    assert page["chars_unmapped"] == 1


def test_a_type0_code_is_mapped_only_by_a_tounicode_entry(tmp_path):
    doc = Doc()
    f2 = type0(doc, unicode=to_unicode(doc, [(b"0001", b"0041"), (b"0002", b"0042")], width=2))
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td <0001000200030004> Tj ET", doc=doc, fonts={"F2": f2})
    assert page["chars_unmapped"] == 2


def _type1_with_font_file(doc: Doc, unicode: int | None) -> int:
    """Helvetica whose /Differences make a the glyph /g1, outside the Adobe Glyph List, and
    whose embedded font file encodes 97 as /x."""
    font_file = doc.stream(b"/Length1 64 /Length2 0 /Length3 0",
                           b"%!PS-AdobeFont-1.0: X\n/Encoding 256 array\ndup 97 /x put\nreadonly def\n")
    fd = descriptor(doc, b"/Ascent 629 /Descent -157 /FontFile " + ref(font_file))
    tail = b" /ToUnicode " + ref(unicode) if unicode else b""
    return doc.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << /Type /Encoding "
                   b"/BaseEncoding /WinAnsiEncoding /Differences [97 /g1] >> /FontDescriptor " + ref(fd)
                   + tail + b" >>")


def test_a_tounicode_that_parses_to_no_entry_counts_as_absent(tmp_path):
    """N96 (GC54): a /ToUnicode that is present and parses to no entry is read as no /ToUnicode,
    so the page counts alike with it and without it. The font is one where pypdf 6.x reads the
    two apart: it takes an embedded Type1 font file's own encoding (97 is /x) only when /ToUnicode
    is absent, so with the empty one a would stay /g1, unmapped and without a core width. pypdf
    7.x reads that encoding in `_parse_encoding`, and only without /BaseEncoding, so it gives a
    the same reading either way, a different one from 6.x: the test compares, never fixes, the
    counts."""
    pages = []
    for empty in (False, True):
        doc = Doc()
        f2 = _type1_with_font_file(doc, to_unicode(doc, []) if empty else None)
        page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td (ab) Tj ET", doc=doc, fonts={"F2": f2})
        pages.append(counts(page))
    assert pages[0] == pages[1]
    assert pages[0]["chars_shown"] == 2


@pytest.mark.parametrize("empty", [False, True])
def test_a_type0_font_whose_tounicode_parses_to_no_entry_is_unmapped_as_without_one(tmp_path, empty):
    """N96, and the known limit beside it (GC53): an Identity-H font with no usable /ToUnicode
    has every code unmapped, although pypdf reads <0041> as U+0041 and gets A right."""
    doc = Doc()
    f2 = type0(doc, unicode=to_unicode(doc, [], width=2) if empty else None)
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td <00410042> Tj ET", doc=doc, fonts={"F2": f2})
    assert page["chars_unmapped"] == 2


def test_blind_spot_an_undefined_standard_encoding_slot_counts_as_mapped(tmp_path):
    """Known blind spot, shared with the native extraction (INTERFACES v1.0.116, GC34): pypdf
    fills WinAnsi's undefined 0x81 with U+0081."""
    page, _ = run(tmp_path, b"BT /F1 10 Tf 20 100 Td <81> Tj ET")
    assert page["chars_unmapped"] == 0


def test_blind_spot_a_symbolic_truetype_without_encoding_or_tounicode_counts_as_mapped(tmp_path):
    """Known blind spot, shared with the native extraction (INTERFACES v1.0.116, GC34): pypdf
    falls back to the standard encoding."""
    doc = Doc()
    fd = doc.add(b"<< /Type /FontDescriptor /FontName /ABCDEF+Sym /Flags 4 /ItalicAngle 0 /StemV 80 "
                 b"/Ascent 800 /Descent -200 >>")
    f2 = doc.add(b"<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+Sym /FirstChar 1 /LastChar 2 "
                 b"/Widths [500 500] /FontDescriptor " + ref(fd) + b" >>")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td <0102> Tj ET", doc=doc, fonts={"F2": f2})
    assert counts(page) == zeros(chars_shown=2)


# ------------------------------------------------------------------- pins and purity


def test_the_private_pypdf_imports_have_not_moved():
    """The probe reads two private pypdf names (INTERFACES GC34). If either moves or changes
    its values, this fails here first: re-read both, and repeat the measurement that showed
    pypdf 6.16.2, 6.17.0 and 7.4.0 giving every key and every route outcome alike on the 181
    calibration pages (G2_prep/S2_pypdf_versions/, README abf386a02d4397ad; INTERFACES GC53).
    The version itself is not pinned here: the floor is the project's dependency, 6.16.2."""
    from pypdf._codecs.core_font_metrics import CORE_FONT_METRICS

    courier = CORE_FONT_METRICS["Courier"]
    assert (courier.font_descriptor.ascent, courier.font_descriptor.descent) == (629, -157)
    assert courier.character_widths["a"] == 600
    assert CORE_FONT_METRICS["Helvetica"].character_widths["i"] == 222
    from pypdf._cmap import get_encoding

    assert list(inspect.signature(get_encoding).parameters) == ["ft"]


def test_the_probe_is_pure_and_repeatable(tmp_path):
    doc = Doc()
    doc.page(b"BT /F1 10 Tf 20 100 Td 3 Tr (ab) Tj ET" + FULL, doc.resources())
    path = doc.write(tmp_path)
    before = sorted((p.name, p.stat().st_size) for p in tmp_path.iterdir())
    assert probe(path) == probe(str(path))
    assert sorted((p.name, p.stat().st_size) for p in tmp_path.iterdir()) == before


# ------------------------------------------------------------------- K10.21, the route

#: The gaps behind the five ruled values (INTERFACES GC54): G2's for R1, R1' and R2 (S-2's
#: G2_prep/S2_route_fit/out/fit.json aba8663d8526d4e5), and those measured on the 181 calibration
#: pages for the on-image share and R3 (G2_prep/S2_route_fix/, the must-not side's highest value
#: and the must-route side's lowest).
_R1_GAP = (0.0, 1.0)
_R1P_GAP = (0.0, 1.0)
_R2_GAP = (0.12514247704569487, 1.0)
_ON_IMAGE_GAP = (0.0, 1.0)
_R3_GAP = (0.2188679245283019, 0.4619450317124736)
ROUTE = "invisible-text-layer"
UNDECODABLE = "undecodable-text-layer"


def least(threshold: float, total: int) -> int:
    """The fewest of `total` codes whose share reaches `threshold`, so that a boundary case
    follows the constant and never a literal."""
    count = math.ceil(threshold * total)
    while count < total and count / total < threshold:
        count += 1
    while count > 0 and (count - 1) / total >= threshold:
        count -= 1
    return count


def inputs(shown=100, invisible=0, covered=0, clip_only=0, cover=1.0, union=None, on_image=None,
           unmapped=0) -> dict:
    """A page's eight keys; by default its mode-3 codes all lie on its images."""
    return {"chars_shown": shown, "chars_invisible": invisible, "chars_covered": covered,
            "chars_clip_only": clip_only, "full_page_image": cover,
            "images_cover": cover if union is None else union,
            "chars_invisible_on_image": invisible if on_image is None else on_image,
            "chars_unmapped": unmapped}


def test_the_five_thresholds_are_the_ruled_values():
    """R1, R1', R2 and the on-image share sit at their gaps' midpoints; R3 is S13k's drawn lower
    bound, inside its gap on the 181 pages and not its midpoint."""
    assert (INVISIBLE_SHARE_THRESHOLD, COVERED_SHARE_THRESHOLD, IMAGE_COVER_THRESHOLD,
            INVISIBLE_ON_IMAGE_THRESHOLD, UNMAPPED_SHARE_THRESHOLD) == (0.5, 0.5, 0.5625712385228474, 0.5, 0.25)
    for value, (low, high) in ((INVISIBLE_SHARE_THRESHOLD, _R1_GAP), (COVERED_SHARE_THRESHOLD, _R1P_GAP),
                               (IMAGE_COVER_THRESHOLD, _R2_GAP), (INVISIBLE_ON_IMAGE_THRESHOLD, _ON_IMAGE_GAP)):
        assert value == (low + high) / 2
        assert low < value < high
    low, high = _R3_GAP
    assert low < UNMAPPED_SHARE_THRESHOLD < high
    assert UNMAPPED_SHARE_THRESHOLD != (low + high) / 2


def test_each_threshold_and_the_rule_are_defined_once_in_the_analyzers_contract():
    root = Path(ragix_kernels.__file__).parent
    for name in ("INVISIBLE_SHARE_THRESHOLD", "COVERED_SHARE_THRESHOLD", "IMAGE_COVER_THRESHOLD",
                 "INVISIBLE_ON_IMAGE_THRESHOLD", "UNMAPPED_SHARE_THRESHOLD", "def text_layer_route"):
        pattern = re.compile(r"^\s*" + re.escape(name) + (r"\s*=" if not name.startswith("def") else r"\b"),
                             re.M)
        homes = sorted(str(p.relative_to(root)) for p in root.rglob("*.py") if pattern.search(p.read_text()))
        assert homes == ["saqqara/analyzers/contract.py"], (name, homes)


@pytest.mark.parametrize("page, reason", [
    (inputs(invisible=least(INVISIBLE_SHARE_THRESHOLD, 100)), ROUTE),
    (inputs(invisible=least(INVISIBLE_SHARE_THRESHOLD, 100) - 1), None),
    (inputs(invisible=50, on_image=least(INVISIBLE_ON_IMAGE_THRESHOLD, 50)), ROUTE),
    (inputs(invisible=50, on_image=least(INVISIBLE_ON_IMAGE_THRESHOLD, 50) - 1), None),
    (inputs(invisible=100, on_image=0), None),
    (inputs(invisible=100, cover=0.0), ROUTE),
    (inputs(covered=least(COVERED_SHARE_THRESHOLD, 100)), ROUTE),
    (inputs(covered=least(COVERED_SHARE_THRESHOLD, 100) - 1), None),
    (inputs(covered=50, cover=IMAGE_COVER_THRESHOLD), ROUTE),
    (inputs(covered=50, cover=math.nextafter(IMAGE_COVER_THRESHOLD, 0.0)), None),
    (inputs(covered=50, cover=0.5, union=1.0), None),
    (inputs(invisible=49, covered=49), None),
    (inputs(shown=0, cover=1.0), None),
    (inputs(shown=0, invisible=5, covered=5, unmapped=5, cover=1.0), None),
    (inputs(clip_only=100), None),
    (inputs(shown=2256, invisible=1128, on_image=0, cover=0.0), None),
    (inputs(shown=2256, invisible=1128, cover=1.0), ROUTE),
    (inputs(unmapped=least(UNMAPPED_SHARE_THRESHOLD, 100)), UNDECODABLE),
    (inputs(unmapped=least(UNMAPPED_SHARE_THRESHOLD, 100) - 1), None),
    (inputs(shown=1003, unmapped=least(UNMAPPED_SHARE_THRESHOLD, 1003)), UNDECODABLE),
    (inputs(shown=1003, unmapped=least(UNMAPPED_SHARE_THRESHOLD, 1003) - 1), None),
    (inputs(unmapped=100, cover=0.0), UNDECODABLE),
    (inputs(invisible=50, unmapped=100), ROUTE),
    (inputs(invisible=50, on_image=0, unmapped=100), UNDECODABLE),
    (inputs(covered=50, unmapped=100), ROUTE),
])
def test_the_route_at_each_threshold(page, reason):
    """Each part reads "value >= threshold". No character shown gives None before any share is
    read. Mode 7 never enters it. R1's branch reads the on-image count and no cover; R1''s reads
    the largest placement, never the union. S13b''s share, 1128/2256, sits exactly on R1: R1
    passes it, and the on-image share decides. R3 needs no image, and the invisible reason
    comes first when both hold."""
    assert text_layer_route(page) == reason


@pytest.mark.parametrize("name, shown, invisible, covered, cover, union, on_image, unmapped, reason", [
    ("S13a p1", 1315, 1315, 0, 1.0, 1.0, 1315, 0, ROUTE),
    ("S13a p2", 1402, 1402, 0, 1.0, 1.0, 1402, 0, ROUTE),
    ("S13d p1", 1501, 0, 1501, 1.0, 1.0, 0, 0, ROUTE),
    ("S13e p1", 1397, 1397, 0, 1.0, 1.0, 1397, 0, ROUTE),
    ("S13b p1", 1351, 1351, 0, 0.12514247704569487, 1.0, 1351, 0, ROUTE),
    ("S13f s5003 p1", 272, 161, 0, 1.0, 1.0, 161, 0, ROUTE),
    ("S13h s5002 p1", 1449, 1449, 0, 0.23826353749824145, 0.23826353749824145, 1449, 0, ROUTE),
    ("S13i s5003 p1", 320, 0, 178, 0.7853126717263208, 0.7853126717263208, 0, 0, ROUTE),
    ("S13k s5000 p1", 946, 0, 0, 0.0, 0.0, 0, 437, UNDECODABLE),
    ("S13b' p1", 2256, 1128, 0, 0.0, 0.0, 0, 0, None),
    ("S13c' p1", 1439, 0, 0, 1.0, 1.0, 0, 0, None),
    ("S13g s5001 p1", 2466, 1156, 0, 1.0, 1.0, 1156, 0, None),
    ("S13j s5003 p1", 781, 0, 334, 0.6954172160258465, 0.6954172160258465, 0, 0, None),
    ("S13l s5001 p1", 265, 0, 0, 0.0, 0.0, 0, 58, None),
    ("S13a' p1", 1363, 1363, 0, 1.0, 1.0, 1363, 0, ROUTE),
    ("S13c p1", 0, 0, 0, 1.0, 1.0, 0, 0, None),
    ("S13e p2", 0, 0, 0, 1.0, 1.0, 0, 0, None),
])
def test_the_calibration_pages_route_as_ruled(name, shown, invisible, covered, cover, union, on_image, unmapped,
                                               reason):
    """The probe's values on the 181 calibration pages (G2_prep/S2_route_fix/out/probe.json): the
    lowest must-route page of each part routes, and the highest must-not page does not. S13b and
    S13h route by R1's branch on the union their placements make; S13g's mode-3 copy lies on its
    image and its share, under 0.5, keeps it native. S13a' routes by its inputs (native by
    reference, FREEZE_S4 :132 "reported"); a page with no layer gives None."""
    page = inputs(shown, invisible, covered, 0, cover, union, on_image, unmapped)
    assert text_layer_route(page) == reason


class _Watched(dict):
    """A page dict that records every key the rule looks up."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.looked: list[str] = []

    def __getitem__(self, key):
        self.looked.append(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.looked.append(key)
        return super().get(key, default)

    def __iter__(self):
        raise AssertionError("the rule iterates over the page")

    def keys(self):
        raise AssertionError("the rule lists the page's keys")

    def items(self):
        raise AssertionError("the rule lists the page's items")


def test_the_rule_looks_up_its_eight_keys_and_nothing_else():
    page = _Watched(inputs(invisible=60), chars_extent_unknown=-1, image_placements="not read", page=0)
    assert text_layer_route(page) == ROUTE
    assert set(page.looked) == set(ROUTE_KEYS)


_COUNTS = ("chars_shown", "chars_invisible", "chars_covered", "chars_clip_only", "chars_invisible_on_image",
           "chars_unmapped")
_COVERS = ("full_page_image", "images_cover")
_REFUSED = (
    [(key, None, "null") for key in ROUTE_KEYS]
    + [(key, True, "bool") for key in ROUTE_KEYS]
    + [(key, False, "bool") for key in _COUNTS]
    + [(key, value, "integer") for key in _COUNTS for value in (1.5, 3.0, "3", -1)]
    + [(key, value, "finite") for key in _COVERS for value in (math.nan, math.inf, -math.inf, -0.1, 1.1, "0.5")]
)


def test_the_keys_are_counts_or_covers():
    assert set(_COUNTS) | set(_COVERS) == set(ROUTE_KEYS)
    assert not set(_COUNTS) & set(_COVERS)


@pytest.mark.parametrize("key, value, kind", _REFUSED)
def test_a_value_the_rule_cannot_trust_raises_naming_its_key(key, value, kind):
    page = inputs(invisible=60)
    page[key] = value
    with pytest.raises(ValueError, match=re.escape(key)):
        text_layer_route(page)


@pytest.mark.parametrize("key", ROUTE_KEYS)
def test_a_missing_key_raises_naming_it(key):
    page = inputs(invisible=60)
    del page[key]
    with pytest.raises(ValueError, match=re.escape(key) + " is missing"):
        text_layer_route(page)


@pytest.mark.parametrize("content, reason", [
    (b"BT /F1 10 Tf 3 Tr 20 100 Td (ab) Tj ET" + FULL, ROUTE),
    (b"BT /F1 10 Tf 3 Tr 20 100 Td (ab) Tj ET" + place(0, 90, 200, 120), ROUTE),
    (b"BT /F1 10 Tf 3 Tr 20 40 Td (ab) Tj ET" + place(0, 80, 200, 200), None),
    (b"BT /F1 10 Tf 3 Tr 20 100 Td (ab) Tj ET" + place(0, 0, 200, 100), None),
    (b"BT /F1 10 Tf 20 100 Td (ab) Tj ET" + FULL, ROUTE),
    (FULL + b"BT /F1 10 Tf 20 100 Td (ab) Tj ET", None),
    (b"BT /F1 10 Tf 20 150 Td (ab) Tj ET" + place(0, 100, 200, 200) + place(0, 0, 200, 100), None),
    (b"BT /F1 10 Tf 7 Tr 20 100 Td (ab) Tj ET" + FULL, None),
    (FULL, None),
])
def test_the_rule_over_the_probe(tmp_path, content, reason):
    """Mode 3 on a full image routes, and so on a band no larger than its line; mode 3 off a
    letterhead covering 0.6 of the page does not, nor mode 3 half off an image. A visible layer
    drawn before a full image routes and one drawn after it does not; one drawn under half of a
    page that two halves cover does not, since R1''s branch reads the largest placement and not
    the union; mode 7 is never hidden text; a page with no text gives None."""
    page, _ = run(tmp_path, content)
    assert text_layer_route(page) == reason


def _most_codes_one_unmapped_routes() -> int:
    """The most codes a line may show, one of them unmapped, and still reach R3."""
    total = 1
    while 1 / (total + 1) >= UNMAPPED_SHARE_THRESHOLD:
        total += 1
    return total


@pytest.mark.parametrize("extra, reason", [(0, UNDECODABLE), (1, None)])
def test_r3_over_the_probe_on_each_side_of_its_threshold(tmp_path, extra, reason):
    """a is /g1, unmapped, and every b is mapped: one code in n reaches R3 (n = 4 at 0.25), one
    in n + 1 does not. No image. The line's length follows the constant."""
    total = _most_codes_one_unmapped_routes() + extra
    doc = Doc()
    f2 = _helvetica(doc)
    text = b"(a" + b"b" * (total - 1) + b")"
    page, _ = run(tmp_path, b"BT /F2 10 Tf 20 100 Td " + text + b" Tj ET", doc=doc, fonts={"F2": f2})
    assert (page["chars_shown"], page["chars_unmapped"]) == (total, 1)
    assert text_layer_route(page) == reason


def test_a_page_the_probe_nulled_never_routes_in_silence(tmp_path):
    doc = Doc()
    f2 = type0(doc, encoding=b"/UniJIS-UCS2-H")
    page, _ = run(tmp_path, b"BT /F2 10 Tf 3 Tr 20 100 Td <0001> Tj ET" + FULL, doc=doc, fonts={"F2": f2})
    assert page["chars_invisible_on_image"] is None
    with pytest.raises(ValueError, match="chars_shown is null"):
        text_layer_route(page)

"""
saqqara.adapters.text_layer_probe — what a page's text layer shows, hides, and lies under.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-13

WP-SCAN G2, M3 (draft §5.1; FREEZE_S2 1.6 and §7 M3; INTERFACES GC34, GC53 and GC54). A scanned
page often carries a text layer someone else wrote: an OCR engine's characters, set invisible
(render mode 3) over the picture, or drawn first and then painted over by it; or a layer
whose font maps its codes to no character. The native reader reads that layer as if it were
the page, and the route exists to send such a page to perception instead. The route record
carries eight numbers per page, the rule reads six of them, and this module measures them:

- `chars_shown`: every character code shown, in any render mode, spaces included;
- `chars_invisible`: the codes shown in mode 3;
- `chars_covered`: the codes shown in a visible mode (0, 1, 2, 4, 5, 6) whose box lies
  entirely inside an image placed later on the page;
- `chars_clip_only`: the codes shown in mode 7, which only add to the clipping path
  (recorded, never read by the rule);
- `full_page_image`: the largest share of the page box one image placement covers;
- `images_cover`: the share of the page box covered by the union of the page's image
  placements, each clipped to the page box, overlaps counted once (GC53; recorded, never read
  by the rule while placement boxes are not cut to their clip path, GC54);
- `chars_invisible_on_image`: the codes shown in mode 3 whose box lies entirely inside the
  union of the page's image placements, wherever they come in drawing order (GC54). The union,
  not any one placement: a code across the seam of two placements that meet counts, a code
  over a gap between them does not;
- `chars_unmapped`: the codes the font maps to no Unicode value (GC34, R3).

It also returns, for the fit and never for the meta, the image placements and the visible
codes whose box could not be read (`chars_extent_unknown`). It is a pure function of the
file: it writes no tree and no meta, and it never reads the layer's text, its quality or its
language. The rule that turns these numbers into a route lives beside its thresholds, in
`analyzers/contract.py`.

**A placement is a box, an upper bound of what it paints.** An image placement (an Image
XObject drawn by `Do`, or an inline image) is its unit square under the transformation in
force, taken as its axis-aligned bounding box in default user space, as in the image walk.
For a transformation [a b c d e f] the box's area is (|a|+|c|)(|b|+|d|) against the painted
|ad - bc|; the two are equal iff b = c = 0 or a = d = 0. So `full_page_image` exceeds the
painted share by at most its placement's excess over the page box's area, and `images_cover`
by at most the sum of those excesses (clipping to the page box only lowers both); and
`chars_covered` and `chars_invisible_on_image` may count a code under a box's corner. Clip
paths, soft masks and transparency are not read either: a clipped or masked image counts
whole, with no bound (a placement box larger than its clip path is GC54's case). Every
over-cover raises a number the rule compares from below, so it errs toward perception, never
toward the native reader.

**It reads the operators itself.** The text visitor of pypdf hands the text inside a Form
XObject twice (hole H2, SPEC.md). A probe built on it would count those characters twice and
lose their transformation. So this module walks the page's content and every form it invokes
with pypdf's `ContentStream`, as the native reader's image walk does (`pdf.py`, `_descend`),
and keeps the text state itself: one walk, text and images in drawing order, each character
counted once under the full transformation. The walk shares the image walk's helpers and its
bounds (`MAX_FORM_DEPTH`, cycle detection), and its stops are counted skips, never silences.
This departs from the draft's "inherits hole H2" by name (INTERFACES, QP1).

**A character is a code.** A simple font (Type1, MMType1, TrueType, Type3) shows one byte per
code; a Type0 font whose CMap is Identity-H or Identity-V shows two. Any other CMap is not
read: the page counts one `probe-cmap-unsupported` skip and every `chars_*` key of that page
is None, never a count of bytes that may not be codes. The route treats a None explicitly; it
never routes on one in silence.

**A box is read, never estimated** (K2.25). A code's box is its advance (with Tc, Tw and Tz)
by its font's descent-to-ascent band (with Ts), mapped through the text matrix and the
transformation in force, and taken axis-aligned in default user space. Each value comes from
the file or from the 14 base fonts' published metrics, never from a default:

- the advance from `/Widths`, else an explicit `/MissingWidth`; for a Type0 font from the
  descendant's `/W`, else an explicit `/DW`; for a base font named exactly in pypdf's core
  metrics and carrying no `/Widths`, from those metrics through the font's encoding; for a
  Type3 font through its `/FontMatrix`, when that matrix has no skew;
- the ascent and descent from `/FontDescriptor`, else from the core metrics, else from
  `/FontBBox`.

A visible code whose box cannot be read counts in `chars_extent_unknown` and is never counted
as covered; so does every visible code after an unknown advance, until the next positioning
operator (Td, TD, Tm, T*, ' or "), since its position is then unknown too. A mode-3 code whose
box cannot be read, by the same two causes, is never counted on an image, and
`chars_extent_unknown` stays the visible codes' measure. Vertical writing (Identity-V) is
counted, and its boxes are unknown: vertical metrics are not read.

**Unmapped is the font's verdict, from the native extraction's own source.** A code is
unmapped when its font gives it no Unicode value, read through `pypdf._cmap.get_encoding`, the
function `extract_text` builds every font from (read at pypdf 6.17.0, `_font.py:376`):

- a `/ToUnicode` entry that is neither empty nor U+FFFD maps the code; a `/ToUnicode` that
  parses to no entry at all counts as absent, the font being read again without it (GC54);
- otherwise a Type0 code is unmapped;
- otherwise a simple font's code is unmapped when its encoding gives a glyph name pypdf kept
  as written because the Adobe Glyph List lacks it (`/g1`), or U+FFFD.

U+25A1 is never looked at: a box glyph is a legitimate character. Two blind spots come with
that source, and the probe and the reader share them by design: pypdf fills the undefined
slots of the standard encodings with the byte's own value, so those codes count as mapped;
and a symbolic TrueType font with neither `/Encoding` nor `/ToUnicode` falls back to the
standard encoding, so its codes count as mapped although its text is usually not. A third
blind spot runs the other way and is the probe's alone, a known limit and not fixed (GC54): a
Type0 font with Identity-H or Identity-V and no usable `/ToUnicode` has every code unmapped,
although pypdf decodes its codes as UTF-16BE and reads the text right when they are Unicode
values (alike under pypdf 6.16.2, 6.17.0 and 7.4.0).

What it does not read: clipping paths, soft masks and transparency (a placement is its unit
square under the transformation, as in the image walk); the glyph procedures of Type3 fonts;
shadings. A form without `/Resources` gets none, as in the image walk. A `Tf` naming a font
the resources do not hold shows one code per byte, with unknown extents, unmapped. Both
private pypdf imports, `_codecs.core_font_metrics` and `_cmap.get_encoding`, are tested so
that a move fails loudly. pypdf 6.16.2, 6.17.0 and 7.4.0 give every key and every route
outcome alike on the 181 calibration pages (INTERFACES GC53; the measurement to repeat if a
name moves is `G2_prep/S2_pypdf_versions/`). They do not read alike a Type1 font whose
embedded font file carries its own encoding: 6.x takes it as a map and only without
`/ToUnicode`, 7.x takes it into the encoding and only without `/BaseEncoding`.
"""

from __future__ import annotations

from pathlib import Path

from .pdf import MAX_FORM_DEPTH, _apply, _concat, _deref, _form_matrix, _unit_square

#: The eight per-page keys of the route record, in that order (FREEZE_S2 1.6; INTERFACES GC34,
#: GC53 and GC54): the rule validates all eight and reads six, `chars_clip_only` and `images_cover`
#: being recorded only.
ROUTE_KEYS = ("chars_shown", "chars_invisible", "chars_covered", "chars_clip_only",
              "full_page_image", "images_cover", "chars_invisible_on_image", "chars_unmapped")
#: What the fit reads beside them; never written to the meta.
MEASURE_KEYS = ("image_placements", "chars_extent_unknown")
#: The keys a nulled page sets to None.
CHAR_KEYS = ("chars_shown", "chars_invisible", "chars_covered", "chars_clip_only",
             "chars_invisible_on_image", "chars_extent_unknown", "chars_unmapped")
#: Every place the walk stops or declines, counted per document.
PROBE_SKIPS = ("form-cycle", "form-too-deep", "xobject-unresolvable", "probe-cmap-unsupported")

#: Render modes that paint the glyph (ISO 32000-1, Table 106).
VISIBLE_MODES = frozenset((0, 1, 2, 4, 5, 6))
INVISIBLE_MODE = 3
CLIP_ONLY_MODE = 7

_IDENTITY: tuple[float, ...] = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
_TWO_BYTE_CMAPS = ("/Identity-H", "/Identity-V")


def _numbers(operands, count: int) -> tuple[float, ...] | None:
    """`count` numeric operands as floats, or None where the operator is malformed."""
    try:
        if len(operands) != count:
            return None
        return tuple(float(v) for v in operands)
    except (TypeError, ValueError):
        return None


def _number(value) -> float | None:
    try:
        return float(_deref(value))
    except (TypeError, ValueError):
        return None


def _string_bytes(value) -> bytes | None:
    """The bytes a string operand holds, as written in the stream."""
    from pypdf.generic import ByteStringObject, TextStringObject

    if isinstance(value, TextStringObject):
        return value.original_bytes
    if isinstance(value, (ByteStringObject, bytes)):
        return bytes(value)
    return None


def _translate(tx: float, ty: float, m) -> tuple[float, ...]:
    return _concat((1.0, 0.0, 0.0, 1.0, tx, ty), m)


def _box_of(points) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def _inside(box, outer) -> bool:
    return outer[0] <= box[0] and box[2] <= outer[2] and outer[1] <= box[1] and box[3] <= outer[3]


def _page_box(page) -> tuple[float, float, float, float] | None:
    """CropBox ∩ MediaBox, the frame the perception stage renders, or None without area."""
    try:
        boxes = []
        for rect in (page.mediabox, page.cropbox):
            values = [float(v) for v in rect]
            boxes.append((min(values[0], values[2]), min(values[1], values[3]),
                          max(values[0], values[2]), max(values[1], values[3])))
    except Exception:
        return None
    left, bottom = max(boxes[0][0], boxes[1][0]), max(boxes[0][1], boxes[1][1])
    right, top = min(boxes[0][2], boxes[1][2]), min(boxes[0][3], boxes[1][3])
    if right <= left or top <= bottom:
        return None
    return (left, bottom, right, top)


def _cover(box, frame) -> float:
    width = min(box[2], frame[2]) - max(box[0], frame[0])
    height = min(box[3], frame[3]) - max(box[1], frame[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / ((frame[2] - frame[0]) * (frame[3] - frame[1]))


def _union_cover(boxes, frame) -> float:
    """The share of `frame` covered by the union of `boxes`, each clipped to it, overlaps once.

    An exact union of axis-aligned rectangles by vertical slabs: between two consecutive edges
    in x, the covered height is the merged length of the y-intervals of the boxes spanning the
    slab. Capped at 1.0 against rounding in the sum.
    """
    clipped = []
    for left, bottom, right, top in boxes:
        left, bottom = max(left, frame[0]), max(bottom, frame[1])
        right, top = min(right, frame[2]), min(top, frame[3])
        if right > left and top > bottom:
            clipped.append((left, bottom, right, top))
    edges = sorted({x for box in clipped for x in (box[0], box[2])})
    area = 0.0
    for x0, x1 in zip(edges, edges[1:]):
        spans = sorted((box[1], box[3]) for box in clipped if box[0] <= x0 and x1 <= box[2])
        height, low, high = 0.0, None, None
        for y0, y1 in spans:
            if high is None or y0 > high:
                if high is not None:
                    height += high - low
                low, high = y0, y1
            elif y1 > high:
                high = y1
        if high is not None:
            height += high - low
        area += (x1 - x0) * height
    return min(1.0, area / ((frame[2] - frame[0]) * (frame[3] - frame[1])))


def _spans_cover(spans, low: float, high: float) -> bool:
    """True when the closed y-intervals `spans` together contain [low, high]."""
    reach, touched = low, False
    for y0, y1 in sorted(spans):
        if y0 > reach:
            return False
        if y1 >= reach:
            reach, touched = y1, True
        if touched and reach >= high:
            return True
    return False


def _inside_union(box, placements) -> bool:
    """True when `box` lies entirely inside the union of the closed boxes `placements`.

    Exact on the coordinates, which it only compares: inside one placement, or else, between
    every two consecutive x-edges of the placements that cross the box, the y-intervals of the
    placements spanning that slab together contain the box's height. A box without width is
    tested on its one x.
    """
    if any(_inside(box, placed) for placed in placements):
        return True
    left, bottom, right, top = box
    if right == left:
        return _spans_cover([(p[1], p[3]) for p in placements if p[0] <= left <= p[2]], bottom, top)
    inner = {x for p in placements for x in (p[0], p[2]) if left < x < right}
    edges = sorted({left, right} | inner)
    for x0, x1 in zip(edges, edges[1:]):
        spans = [(p[1], p[3]) for p in placements if p[0] <= x0 and x1 <= p[2]]
        if not _spans_cover(spans, bottom, top):
            return False
    return True


# ------------------------------------------------------------------------------- fonts


class _Font:
    """What the walk needs from one font: code length, advance, band, and mapping.

    Every advance and band is in text-space units per unit of font size, so a code's box is
    these numbers times Tfs, before Tc, Tw, Tz and Ts.
    """

    __slots__ = ("kind", "two_byte", "vertical", "unsupported", "ascent", "descent",
                 "_widths", "_first", "_missing", "_cid", "_cid_ranges", "_default",
                 "_core", "_scale", "_encoding", "_unicode", "_readable")

    def __init__(self, font) -> None:
        self.kind = "unresolved"
        self.two_byte = self.vertical = self.unsupported = False
        self.ascent = self.descent = None
        self._widths = self._first = self._missing = self._default = self._core = None
        self._cid: dict[int, float] = {}
        self._cid_ranges: list[tuple[int, int, float]] = []
        self._scale = 0.001
        self._encoding, self._unicode, self._readable = None, {}, False
        if font is None:
            return
        try:
            self._read(font)
        except Exception:
            # A font dictionary the walk cannot read is a font it does not know: its codes
            # are still counted, one per byte, with unknown boxes, unmapped.
            self.__init__(None)

    # .......................................................................... reading

    def _read(self, font) -> None:
        subtype = str(_deref(font.get("/Subtype", "")))
        if subtype == "/Type0":
            self.kind = "type0"
            encoding = _deref(font.get("/Encoding"))
            name = str(encoding) if encoding is not None and not hasattr(encoding, "get_data") else ""
            if name not in _TWO_BYTE_CMAPS:
                self.unsupported = True
                return
            self.two_byte, self.vertical = True, name == "/Identity-V"
            descendants = _deref(font.get("/DescendantFonts"))
            descendant = _deref(descendants[0]) if descendants else {}
            self._read_cid_widths(descendant)
            self._read_band(_deref(descendant.get("/FontDescriptor")), None, None)
        else:
            self.kind = "type3" if subtype == "/Type3" else "simple"
            widths = font.get("/Widths")
            first = font.get("/FirstChar")
            if widths is not None and first is not None:
                self._widths = [_number(w) for w in _deref(widths)]
                self._first = int(_deref(first))
            descriptor = _deref(font.get("/FontDescriptor")) if font.get("/FontDescriptor") else None
            if descriptor:
                self._missing = _number(descriptor.get("/MissingWidth")) if "/MissingWidth" in descriptor else None
            if self.kind == "type3":
                matrix = [_number(v) for v in _deref(font.get("/FontMatrix")) or []]
                if len(matrix) == 6 and None not in matrix and matrix[1] == 0 and matrix[2] == 0:
                    self._scale = (matrix[0], matrix[3])
                else:
                    self._scale = None
                self._read_band(descriptor, None, font.get("/FontBBox"))
            else:
                self._core = self._core_metrics(font)
                self._read_band(descriptor, self._core, None)
        self._read_unicode(font)

    @staticmethod
    def _core_metrics(font):
        """The published metrics of a base font named exactly, or None.

        The import is not guarded: if pypdf moves this private module, the probe fails
        loudly rather than measuring every base font as unknown.
        """
        from pypdf._codecs.core_font_metrics import CORE_FONT_METRICS

        name = str(_deref(font.get("/BaseFont", ""))).removeprefix("/")
        return CORE_FONT_METRICS.get(name)

    def _read_cid_widths(self, descendant) -> None:
        items = [_deref(v) for v in (_deref(descendant.get("/W")) or [])]
        index = 0
        while index < len(items):
            first = items[index]
            following = items[index + 1] if index + 1 < len(items) else None
            if isinstance(following, list):
                for offset, width in enumerate(following):
                    value = _number(width)
                    if value is not None:
                        self._cid[int(first) + offset] = value
                index += 2
            elif index + 2 < len(items):
                value = _number(items[index + 2])
                if value is not None:
                    self._cid_ranges.append((int(first), int(following), value))
                index += 3
            else:
                break
        if "/DW" in descendant:
            self._default = _number(descendant.get("/DW"))

    def _read_band(self, descriptor, core, bbox) -> None:
        """Ascent and descent in glyph units: descriptor, else core metrics, else /FontBBox."""
        ascent = descent = None
        if descriptor and "/Ascent" in descriptor and "/Descent" in descriptor:
            ascent, descent = _number(descriptor.get("/Ascent")), _number(descriptor.get("/Descent"))
        if (ascent is None or descent is None) and core is not None:
            ascent, descent = float(core.font_descriptor.ascent), float(core.font_descriptor.descent)
        if ascent is None or descent is None:
            source = bbox if bbox is not None else (descriptor.get("/FontBBox") if descriptor else None)
            values = [_number(v) for v in (_deref(source) or [])] if source is not None else []
            if len(values) == 4 and None not in values:
                ascent, descent = max(values[1], values[3]), min(values[1], values[3])
        if ascent is None or descent is None:
            return
        if self.kind == "type3":
            if self._scale is None:
                return
            self.ascent, self.descent = ascent * self._scale[1], descent * self._scale[1]
        else:
            self.ascent, self.descent = ascent / 1000.0, descent / 1000.0

    def _read_unicode(self, font) -> None:
        """The font's map, from the function pypdf's extraction builds fonts from.

        The import is not guarded, for the reason `_core_metrics` gives. A font whose map
        cannot be parsed gives no Unicode value: every code it shows is unmapped.
        """
        from pypdf._cmap import get_encoding

        try:
            self._encoding, self._unicode = get_encoding(font)
            if not self._unicode and "/ToUnicode" in font:
                # A /ToUnicode that parses to no entry counts as absent (GC54): pypdf 6.x
                # reads an embedded Type1 font file's own encoding only without one.
                bare = font.__class__(font)
                del bare["/ToUnicode"]
                self._encoding, self._unicode = get_encoding(bare)
            self._readable = True
        except Exception:
            self._encoding, self._unicode, self._readable = None, {}, False

    # ............................................................................ codes

    def codes(self, data: bytes) -> list[bytes]:
        step = 2 if self.two_byte else 1
        return [data[i:i + step] for i in range(0, len(data), step)]

    def advance(self, code: bytes) -> float | None:
        """The code's horizontal advance, or None where the file does not give it."""
        if self.vertical or (self.two_byte and len(code) != 2):
            return None
        value = int.from_bytes(code, "big")
        if self.kind == "type0":
            if value in self._cid:
                return self._cid[value] / 1000.0
            for first, last, width in self._cid_ranges:
                if first <= value <= last:
                    return width / 1000.0
            return self._default / 1000.0 if self._default is not None else None
        width = None
        if self._widths is not None:
            index = value - self._first
            if 0 <= index < len(self._widths):
                width = self._widths[index]
        elif self._core is not None:
            glyph = self._glyph(value)
            if glyph is not None:
                width = self._core.character_widths.get(glyph)
        if width is None:
            width = self._missing
        if width is None:
            return None
        if self.kind == "type3":
            return None if self._scale is None else width * self._scale[0]
        return width / 1000.0

    def _glyph(self, value: int) -> str | None:
        """The character the encoding gives a byte, the key of the core metrics' widths."""
        if isinstance(self._encoding, dict):
            return self._encoding.get(value)
        if isinstance(self._encoding, str):
            try:
                return bytes((value,)).decode(self._encoding)
            except Exception:
                return None
        return None

    def unmapped(self, code: bytes) -> bool:
        """True when the font gives this code no Unicode value (module docstring)."""
        if not self._readable or self.kind == "unresolved":
            return True
        if isinstance(self._encoding, dict) and not self.two_byte:
            raw = self._encoding.get(code[0])
        elif isinstance(self._encoding, str):
            try:
                raw = code.decode(self._encoding, "surrogatepass")
            except Exception:
                raw = code.decode("charmap", "surrogatepass")
        else:
            raw = None
        if raw is not None and raw in self._unicode:
            value = self._unicode[raw]
            return not value or value == "\ufffd"
        if self.kind == "type0" or raw is None:
            return True
        return (len(raw) > 1 and raw.startswith("/")) or raw == "\ufffd"


# -------------------------------------------------------------------------------- walk


class _Graphics:
    """The graphics-state parameters the probe reads; q saves them and Q restores them."""

    __slots__ = ("ctm", "font", "size", "tc", "tw", "th", "tl", "mode", "rise")

    def __init__(self) -> None:
        self.ctm = _IDENTITY
        self.font: _Font | None = None
        self.size = 0.0
        self.tc = self.tw = self.tl = self.rise = 0.0
        self.th = 1.0
        self.mode = 0

    def copy(self) -> "_Graphics":
        other = _Graphics.__new__(_Graphics)
        for name in self.__slots__:
            setattr(other, name, getattr(self, name))
        return other


class _Page:
    """One page's counts, in drawing order."""

    def __init__(self) -> None:
        self.shown = self.invisible = self.clip_only = self.extent_unknown = self.unmapped = 0
        self.boxes: list[tuple[int, tuple[float, float, float, float]]] = []
        self.hidden: list[tuple[float, float, float, float]] = []
        self.placements: list[tuple[int, tuple[float, float, float, float]]] = []
        self.order = 0
        self.nulled = False

    def tick(self) -> int:
        self.order += 1
        return self.order


class _Probe:
    def __init__(self, pdf) -> None:
        self.pdf = pdf
        self.skips = dict.fromkeys(PROBE_SKIPS, 0)
        self._fonts: dict[object, _Font] = {}

    def skip(self, name: str) -> None:
        self.skips[name] += 1

    def font(self, resources, name) -> _Font:
        fonts = _deref(_deref(resources).get("/Font")) if resources else None
        try:
            ref = fonts.raw_get(name) if fonts and name in fonts else None
        except Exception:
            ref = None
        if ref is None:
            return _Font(None)
        key = getattr(ref, "idnum", None)
        key = ("ref", key) if key is not None else ("obj", id(ref))
        if key not in self._fonts:
            try:
                self._fonts[key] = _Font(_deref(ref))
            except Exception:
                self._fonts[key] = _Font(None)
        return self._fonts[key]

    # ............................................................................. page

    def page(self, page, number: int) -> dict:
        state = _Page()
        source = page.get_contents()
        if source is not None:
            self.descend(source, page.get("/Resources"), _Graphics(), 0, (), state)
        frame = _page_box(page)
        covered = 0
        for order, box in state.boxes:
            if any(later > order and _inside(box, placed) for later, placed in state.placements):
                covered += 1
        placed = [box for _, box in state.placements]
        on_image = sum(1 for box in state.hidden if _inside_union(box, placed))
        result = {
            "page": number,
            "chars_shown": state.shown,
            "chars_invisible": state.invisible,
            "chars_covered": covered,
            "chars_clip_only": state.clip_only,
            "full_page_image": (max((_cover(box, frame) for _, box in state.placements), default=0.0)
                                if frame is not None else None),
            "images_cover": _union_cover(placed, frame) if frame is not None else None,
            "chars_invisible_on_image": on_image,
            "chars_unmapped": state.unmapped,
            "image_placements": [list(box) for _, box in state.placements],
            "chars_extent_unknown": state.extent_unknown,
        }
        if state.nulled:
            result.update(dict.fromkeys(CHAR_KEYS))
        return result

    # ........................................................................... stream

    def descend(self, source, resources, graphics: _Graphics, depth: int, seen: tuple,
                state: _Page) -> None:
        """Walk one content stream, following the forms it invokes (pdf.py, `_descend`)."""
        from pypdf.generic import ContentStream

        catalogue = self._catalogue(resources)
        try:
            content = ContentStream(source, self.pdf)
            operations = content.operations
        except Exception:
            self.skip("xobject-unresolvable")
            return

        entry = graphics.copy()
        stack: list[_Graphics] = []
        tm = tlm = _IDENTITY
        pen = True
        g = graphics
        for operands, operator in operations:
            if operator == b"q":
                stack.append(g.copy())
            elif operator == b"Q":
                g = stack.pop() if stack else entry.copy()
            elif operator == b"cm":
                m = _numbers(operands, 6)
                if m is not None:
                    g.ctm = _concat(m, g.ctm)
            elif operator == b"BT":
                tm = tlm = _IDENTITY
                pen = True
            elif operator == b"Tf":
                if len(operands) == 2:
                    size = _number(operands[1])
                    g.font = self.font(resources, operands[0])
                    if size is not None:
                        g.size = size
            elif operator in (b"Tc", b"Tw", b"Tz", b"TL", b"Ts"):
                v = _numbers(operands, 1)
                if v is not None:
                    if operator == b"Tc":
                        g.tc = v[0]
                    elif operator == b"Tw":
                        g.tw = v[0]
                    elif operator == b"Tz":
                        g.th = v[0] / 100.0
                    elif operator == b"TL":
                        g.tl = v[0]
                    else:
                        g.rise = v[0]
            elif operator == b"Tr":
                v = _numbers(operands, 1)
                if v is not None and v[0] == int(v[0]) and 0 <= v[0] <= 7:
                    g.mode = int(v[0])
            elif operator in (b"Td", b"TD"):
                v = _numbers(operands, 2)
                if v is not None:
                    if operator == b"TD":
                        g.tl = -v[1]
                    tm = tlm = _translate(v[0], v[1], tlm)
                    pen = True
            elif operator == b"Tm":
                v = _numbers(operands, 6)
                if v is not None:
                    tm = tlm = v
                    pen = True
            elif operator == b"T*":
                tm = tlm = _translate(0.0, -g.tl, tlm)
                pen = True
            elif operator in (b"Tj", b"'", b'"'):
                if operator == b'"':
                    if len(operands) != 3:
                        continue
                    aw, ac = _number(operands[0]), _number(operands[1])
                    if aw is not None and ac is not None:
                        g.tw, g.tc = aw, ac
                    operands = operands[2:]
                if operator != b"Tj":
                    tm = tlm = _translate(0.0, -g.tl, tlm)
                    pen = True
                data = _string_bytes(operands[0]) if operands else None
                if data is not None:
                    tm, pen = self.show(data, g, tm, pen, state)
            elif operator == b"TJ":
                for item in (operands[0] if operands and isinstance(operands[0], list) else []):
                    data = _string_bytes(item)
                    if data is not None:
                        tm, pen = self.show(data, g, tm, pen, state)
                        continue
                    shift = _number(item)
                    if shift is not None and pen and g.font is not None and not g.font.vertical:
                        tm = _translate(-shift / 1000.0 * g.size * g.th, 0.0, tm)
            elif operator == b"Do" and operands:
                found = catalogue.get(str(operands[0]))
                if found is None:
                    continue
                subtype, obj, ref = found
                if subtype == "/Image":
                    state.placements.append((state.tick(), _unit_square(g.ctm)))
                elif subtype == "/Form":
                    self.enter(obj, ref, g, depth, seen, state)
                elif subtype == "unresolvable":
                    self.skip("xobject-unresolvable")
            elif operator == b"INLINE IMAGE":
                state.placements.append((state.tick(), _unit_square(g.ctm)))

    def _catalogue(self, resources) -> dict[str, tuple[str, object, object]]:
        """The XObjects a stream may invoke, by name, as the image walk builds them."""
        xobjects = _deref(_deref(resources).get("/XObject") if resources else None)
        catalogue: dict[str, tuple[str, object, object]] = {}
        for name in list(xobjects or {}):
            try:
                ref = xobjects.raw_get(name)
            except Exception:
                ref = xobjects[name]
            try:
                obj = _deref(ref)
                subtype = obj.get("/Subtype")
            except Exception:
                obj, subtype = None, None
            catalogue[str(name)] = (str(subtype) if subtype is not None else "unresolvable", obj, ref)
        return catalogue

    def enter(self, form, ref, graphics: _Graphics, depth: int, seen: tuple, state: _Page) -> None:
        """Follow one form, unless following it would not terminate (pdf.py, `_enter`).

        The form starts from a copy of the invoking state, as `Do` brackets it in q and Q:
        what it changes does not leak back.
        """
        key = getattr(ref, "idnum", None)
        if key is not None and key in seen:
            self.skip("form-cycle")
            return
        if depth + 1 > MAX_FORM_DEPTH:
            self.skip("form-too-deep")
            return
        chain = seen + (key,) if key is not None else seen
        inner = graphics.copy()
        inner.ctm = _concat(_form_matrix(form), graphics.ctm)
        self.descend(form, form.get("/Resources"), inner, depth + 1, chain, state)

    # ............................................................................. show

    def show(self, data: bytes, g: _Graphics, tm, pen: bool, state: _Page):
        """Count one string's codes, record the boxes of the visible and the mode-3 ones, move
        the pen."""
        font = g.font if g.font is not None else _Font(None)
        if font.unsupported:
            if not state.nulled:
                state.nulled = True
                self.skip("probe-cmap-unsupported")
            return tm, False
        visible = g.mode in VISIBLE_MODES
        boxed = visible or g.mode == INVISIBLE_MODE
        for code in font.codes(data):
            state.shown += 1
            if g.mode == INVISIBLE_MODE:
                state.invisible += 1
            elif g.mode == CLIP_ONLY_MODE:
                state.clip_only += 1
            if font.unmapped(code):
                state.unmapped += 1
            advance = font.advance(code) if pen else None
            if advance is None:
                pen = False
                if visible:
                    state.extent_unknown += 1
                continue
            space = g.tw if (not font.two_byte and code == b" ") else 0.0
            tx = (advance * g.size + g.tc + space) * g.th
            if boxed:
                if font.ascent is None or font.descent is None:
                    if visible:
                        state.extent_unknown += 1
                else:
                    low = g.rise + font.descent * g.size
                    high = g.rise + font.ascent * g.size
                    m = _concat(tm, g.ctm)
                    box = _box_of([_apply(m, x, y) for x in (0.0, tx) for y in (low, high)])
                    if visible:
                        state.boxes.append((state.tick(), box))
                    else:
                        state.hidden.append(box)
            tm = _translate(tx, 0.0, tm)
        return tm, pen


def probe(path: str | Path) -> dict:
    """Measure every page of the pdf at `path`.

    Returns `{"pages": [...], "skips": {...}}`: one dict per page in file order, holding its
    number (`page`, from 1), the eight `ROUTE_KEYS` and the two `MEASURE_KEYS`, in plain JSON
    types; and the document's counted skips, every name of `PROBE_SKIPS` present.
    `image_placements` lists each placement's box [left, bottom, right, top] in default user
    space, in drawing order.
    """
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    walker = _Probe(reader)
    pages = [walker.page(page, number) for number, page in enumerate(reader.pages, start=1)]
    return {"pages": pages, "skips": dict(walker.skips)}

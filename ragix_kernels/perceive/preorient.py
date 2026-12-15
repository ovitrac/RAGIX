"""
Pre-orientation: Docling reads a copy whose turned pages are upright, and its output is mapped back
to the source's display frame before it leaves the stage.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-10

INTERFACES GC41 (10), named on ``G2/G2_S1_preorient_v0.1.md`` (v1.0.66; v1.0.64 (a), (b); v1.0.67's
definition of the check). The decision and the copy are standard library only; ``check_copy``
uses pypdfium2 and ``map_document`` a docling-core ``DoclingDocument``, both imported on use.

- ``page_decision``: ``word_order_rotation`` (reading2/1's words, when the page was read; else
  ``None``), ``word_order_check`` (``None`` when orientation/1 is not ok; else ``unavailable``,
  ``agree`` or ``disagree``, the angle 0 included, whatever the option), and the turn: orientation/1's
  angle iff ``pre_orient``, orientation/1 ok, the angle ≠ 0 and the check ≠ ``disagree``; else 0.
- ``build_copy``: the source's bytes plus one incremental update that redefines each turned page's
  dictionary with ``/Rotate`` set, an xref section for those objects only, and the source's trailer
  plus ``/Prev``. No content or image object is redefined, so the pixels are the source's.
  ``CopyUnsupported`` outside the preconditions; ``check_copy`` raises ``CopyInvalid``.
- ``map_document``: for each turned page, an exact quarter turn of Docling's boxes and page size
  back to the source's display frame, in place. ``MapError`` when the output holds geometry the
  map does not cover (an image, a box of another class, a cell box with no single page).
- ``map_osd_calls``: the OSD trace's region entries of a turned page: the box mapped, the angle
  composed with the turn; ``image_px`` kept as passed (Q1).
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from ragix_kernels.perceive.reading2 import word_order_rotation

TURNS = (90, 180, 270)
WORD_ORDER_CHECKS = ("agree", "disagree", "unavailable", None)
ROTATE = re.compile(rb"\s*/Rotate\s+-?\d+")


class CopyUnsupported(ValueError):
    """The source is outside the copy's preconditions: no copy, nothing turns."""


class CopyInvalid(ValueError):
    """A built copy failed its checks: it is not used."""


class MapError(ValueError):
    """Docling's output holds geometry the map does not cover (fail closed)."""


# ------------------------------------------------------------------ the decision (B1)


def page_decision(orientation: Mapping[str, Any], reading2_page: Mapping[str, Any] | None, *,
                  pre_orient: bool) -> dict[str, Any]:
    """``word_order_rotation``, ``word_order_check`` and ``turn`` for one page (v1.0.67)."""
    read = reading2_page is not None and reading2_page.get("status") == "read"
    direction = word_order_rotation(reading2_page["words"]) if read else None
    ok = orientation.get("status") == "ok"
    if not ok:
        check = None
    elif direction is None:
        check = "unavailable"
    else:
        check = "agree" if direction == orientation["content_rotation"] else "disagree"
    angle = int(orientation["content_rotation"]) if ok else 0
    turn = angle if pre_orient and ok and angle != 0 and check != "disagree" else 0
    return {"word_order_rotation": direction, "word_order_check": check, "turn": turn}


# ------------------------------------------------------------------ the copy (§4)


def _object(data: bytes, number: int) -> bytes:
    found = re.findall(rb"(?<![0-9])%d 0 obj\s*(<<.*?>>)\s*endobj" % number, data, re.S)
    if len(found) != 1:
        raise CopyUnsupported(f"object {number} is defined {len(found)} times")
    return found[0]


def _page_objects(data: bytes) -> list[int]:
    """The page objects in page order, under the preconditions (else ``CopyUnsupported``)."""
    if (data.count(b"xref") != 2 or data.count(b"trailer") != 1 or b"/ObjStm" in data
            or re.search(rb"/Type\s*/XRef", data)):
        raise CopyUnsupported("not one classic xref table and trailer")
    found = re.search(rb"trailer\s*(<<.*?>>)\s*startxref\s*(\d+)\s*%%EOF\s*$", data, re.S)
    if found is None:
        raise CopyUnsupported("no trailer at the end of the file")
    root = re.search(rb"/Root\s+(\d+)\s+0\s+R", found.group(1))
    tree_ref = re.search(rb"/Pages\s+(\d+)\s+0\s+R", _object(data, int(root.group(1)))) if root else None
    if tree_ref is None:
        raise CopyUnsupported("no page tree reachable from the trailer")
    tree = _object(data, int(tree_ref.group(1)))
    kids, count = re.search(rb"/Kids\s*\[(.*?)\]", tree, re.S), re.search(rb"/Count\s+(\d+)", tree)
    if kids is None or count is None:
        raise CopyUnsupported("a page tree without /Kids or /Count")
    numbers = [int(k) for k in re.findall(rb"(\d+)\s+0\s+R", kids.group(1))]
    if int(count.group(1)) != len(numbers) or ROTATE.search(tree):
        raise CopyUnsupported("page tree not flat, or /Rotate on the page tree")
    return numbers


def build_copy(data: bytes, rotates: Mapping[int, int]) -> bytes:
    """The source plus one incremental update setting ``/Rotate`` on the pages in ``rotates``
    (``{page number: new /Rotate}``)."""
    numbers = _page_objects(data)
    trailer, prev = re.search(rb"trailer\s*(<<.*?>>)\s*startxref\s*(\d+)\s*%%EOF\s*$", data, re.S).groups()
    tail, offsets = b"\n", {}
    for page in sorted(rotates):
        if not 1 <= page <= len(numbers):
            raise CopyUnsupported(f"page {page} is not in the page tree")
        number = numbers[page - 1]
        old = _object(data, number)
        if not re.match(rb"<<\s*/Type\s*/Page\b(?!s)", old):
            raise CopyUnsupported(f"object {number} is not a page")
        hits = len(ROTATE.findall(old))
        if hits > 1:
            raise CopyUnsupported(f"object {number} has {hits} /Rotate")
        rotate = int(rotates[page])
        new = (ROTATE.sub(b" /Rotate %d" % rotate, old) if hits
               else old[:-2].rstrip() + b" /Rotate %d >>" % rotate)
        offsets[number] = len(data) + len(tail)
        tail += b"%d 0 obj\n%s\nendobj\n" % (number, new)
    xref = len(data) + len(tail)
    tail += b"xref\n" + b"".join(b"%d 1\n%010d 00000 n \n" % (n, offsets[n]) for n in sorted(offsets))
    tail += b"trailer\n" + trailer[:-2].rstrip() + b" /Prev %d >>\nstartxref\n%d\n%%%%EOF\n" % (int(prev), xref)
    return data + tail


def check_copy(source: bytes, copy: bytes, rotates: Mapping[int, int]) -> None:
    """The copy's checks (§4), else ``CopyInvalid``: the source is its prefix; the update defines
    exactly the turned pages' objects, each equal to the source's once ``/Rotate`` is removed from
    both; pdfium opens it with the same page count, each page's ``/Rotate`` as planned, and the
    MediaBox and CropBox unchanged."""
    import pypdfium2 as pdfium

    if not copy.startswith(source):
        raise CopyInvalid("the source is not the copy's prefix")
    numbers = _page_objects(source)
    defined = dict(re.findall(rb"(?<![0-9])(\d+) 0 obj\s*(<<.*?>>)\s*endobj", copy[len(source):], re.S))
    if {int(n) for n in defined} != {numbers[p - 1] for p in rotates}:
        raise CopyInvalid("the update does not define exactly the turned pages")
    for n, new in defined.items():
        if ROTATE.sub(b"", new) != ROTATE.sub(b"", _object(source, int(n))):
            raise CopyInvalid(f"object {int(n)} differs from the source beyond /Rotate")
    a, b = pdfium.PdfDocument(source), pdfium.PdfDocument(copy)
    try:
        if len(a) != len(b):
            raise CopyInvalid(f"{len(b)} pages, the source has {len(a)}")
        for i in range(len(a)):
            pa, pb = a[i], b[i]
            try:
                planned = int(rotates.get(i + 1, pa.get_rotation())) % 360
                if pb.get_rotation() % 360 != planned:
                    raise CopyInvalid(f"page {i + 1}: /Rotate {pb.get_rotation()}, planned {planned}")
                if pa.get_mediabox() != pb.get_mediabox() or pa.get_cropbox() != pb.get_cropbox():
                    raise CopyInvalid(f"page {i + 1}: MediaBox or CropBox changed")
            finally:
                pa.close()
                pb.close()
    finally:
        a.close()
        b.close()


# ------------------------------------------------------------------ the map (§2)


def source_size(turn: int, copy_width: float, copy_height: float) -> tuple[float, float]:
    """The source's displayed (width, height) from the copy's, for a page turned by ``turn``."""
    return (copy_height, copy_width) if turn in (90, 270) else (copy_width, copy_height)


def map_point(x: float, y: float, turn: int, width: float, height: float) -> tuple[float, float]:
    """A point of the copy's display frame (top-left origin) → the source's; ``width`` and
    ``height`` are the source's displayed size."""
    if turn == 90:
        return y, height - x
    if turn == 180:
        return width - x, height - y
    if turn == 270:
        return width - y, x
    raise ValueError(f"turn {turn!r} is not one of {TURNS}")


def map_box(box: Sequence[float], turn: int, width: float, height: float) -> list[float]:
    """A top-left ``[l, t, r, b]`` box of the copy → the source's, with ``l < r`` and ``t < b``."""
    x1, y1 = map_point(float(box[0]), float(box[1]), turn, width, height)
    x2, y2 = map_point(float(box[2]), float(box[3]), turn, width, height)
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def _map_bbox(bbox: Any, turn: int, width: float, height: float, copy_height: float) -> None:
    """A docling-core ``BoundingBox``, in place; its ``coord_origin`` is kept."""
    bottom_left = str(getattr(bbox.coord_origin, "value", bbox.coord_origin)) == "BOTTOMLEFT"
    top, bottom = (copy_height - bbox.t, copy_height - bbox.b) if bottom_left else (bbox.t, bbox.b)
    left, top, right, bottom = map_box([bbox.l, top, bbox.r, bottom], turn, width, height)
    if bottom_left:
        top, bottom = height - top, height - bottom
    bbox.l, bbox.t, bbox.r, bbox.b = float(left), float(top), float(right), float(bottom)


def map_document(doc: Any, turns: Mapping[int, int]) -> dict[int, tuple[int, float, float, float]]:
    """Docling's output → the source's display frame, in place, for the pages in ``turns``.

    Mapped (docling-core's model, §2 of the draft): ``pages[n].size``; every ``ProvenanceItem.bbox``
    on a turned page; every ``TableCell`` (and ``RichTableCell``) ``bbox`` whose item lies on one
    turned page. ``TableData.grid`` is computed from the same cells. Returns
    ``{page: (turn, width, height, copy_height)}`` for the pages Docling holds.
    """
    from docling_core.types.doc.base import BoundingBox, Size
    from docling_core.types.doc.document import ImageRef, ProvenanceItem, TableCell
    from pydantic import BaseModel

    frames: dict[int, tuple[int, float, float, float]] = {}
    for n, turn in sorted(turns.items()):
        if turn not in TURNS:
            continue
        page = doc.pages.get(n)
        if page is None:
            continue
        if page.image is not None:
            raise MapError(f"page {n}: Docling holds an image of a turned page")
        copy_width, copy_height = float(page.size.width), float(page.size.height)
        width, height = source_size(turn, copy_width, copy_height)
        frames[n] = (turn, width, height, copy_height)
    if not frames:
        return frames
    seen: set[int] = set()

    def on_turned(pages: frozenset[int]) -> int | None:
        hit = [p for p in pages if p in frames]
        if not hit:
            return None
        if len(pages) != 1:
            raise MapError("a box whose item lies on several pages, one of them turned")
        return hit[0]

    def walk(obj: Any, pages: frozenset[int]) -> None:
        if obj is None or isinstance(obj, (str, bytes, int, float, bool)) or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, ProvenanceItem):
            if obj.page_no in frames:
                _map_bbox(obj.bbox, *frames[obj.page_no])
            return
        if isinstance(obj, ImageRef):
            if any(p in frames for p in pages):
                raise MapError("an image on a turned page")
            return
        if isinstance(obj, (BoundingBox, Size)):
            if frames and (not pages or any(p in frames for p in pages)):
                raise MapError(f"a {type(obj).__name__} the map does not cover")
            return
        if isinstance(obj, BaseModel):
            prov = getattr(obj, "prov", None)
            if isinstance(prov, list) and prov:
                pages = frozenset(p.page_no for p in prov)
            if isinstance(obj, TableCell) and obj.bbox is not None:
                seen.add(id(obj.bbox))
                if not pages:
                    raise MapError("a cell box whose item has no page")
                page = on_turned(pages)
                if page is not None:
                    _map_bbox(obj.bbox, *frames[page])
            for name in type(obj).model_fields:
                walk(getattr(obj, name), pages)
        elif isinstance(obj, (list, tuple)):
            for value in obj:
                walk(value, pages)
        elif isinstance(obj, dict):
            for value in obj.values():
                walk(value, pages)

    for name in type(doc).model_fields:
        if name != "pages":
            walk(getattr(doc, name), frozenset())
    for n, (_, width, height, _) in frames.items():
        doc.pages[n].size.width, doc.pages[n].size.height = float(width), float(height)
    return frames


def map_osd_calls(calls: Sequence[Mapping[str, Any]], frame: tuple[int, float, float, float]) -> list[dict[str, Any]]:
    """A turned page's OSD region entries in the source's frame: ``box`` (top-left, pt) mapped,
    ``content_rotation`` composed with the turn; ``image_px`` as passed to Tesseract (Q1)."""
    turn, width, height, _ = frame
    out = []
    for call in calls:
        entry = dict(call)
        entry["box"] = map_box(call["box"], turn, width, height)
        if entry.get("content_rotation") is not None:
            entry["content_rotation"] = (int(entry["content_rotation"]) + turn) % 360
        out.append(entry)
    return out

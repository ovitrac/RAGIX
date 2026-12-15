"""
The OSD trace: which page and region each Docling OSD call served, and what it concluded. Fails closed.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

Imported by the runner only; Docling is imported inside the functions that need it (S1 draft §4.4).

Docling runs OSD on every OCR region of a page, and its own error names ``page_i``, the index
inside the current page batch, not the page number. Neither the log's order nor its numbers can
attribute a call to a page, so two methods are wrapped (docling 2.150.1):

- ``BaseOcrModel.get_ocr_rects(self, page)``: notes the page number and its non-zero regions;
- ``TesseractOcrCliModel._perform_osd(self, ifilename)``: notes the image size, success or
  ``CalledProcessError``, and the angle by the module's own ``_parse_orientation``.

The wrappers return the same values and raise the same exceptions. Before wrapping, the pinned
versions and the exact signatures are checked; after a document, every OSD call must map to one
non-zero region of its page, in order, the image OSD saw must have the size docling-parse's crop
gives that region (``crop_sizes``), and the calls must number the ``--psm 0`` commands Docling
logged. Anything else is ``TraceUnavailable``, which refuses the document
(``perception-unavailable {osd-trace}``, P-S1.5): there is never a run without per-region OSD.

A Tesseract OCR failure on a region is attributed to the page the trace is on when Docling logs
it (``note_region_failed``): logging is synchronous, in the thread that ran the region.
"""

from __future__ import annotations

import inspect
import math
import subprocess
from threading import Lock, local
from typing import Any, Callable, Mapping

#: The versions whose code the wraps were read against. Any other refuses (fail closed).
PINS = {"docling-slim": "2.150.1", "docling-core": "2.107.1", "docling-parse": "7.26.0"}
SIGNATURES = {"get_ocr_rects": ("self", "page"), "_perform_osd": ("self", "ifilename"),
              "_parse_orientation": ("df_osd",)}
OSD_COMMAND = "--psm 0"
#: The image OSD saw has exactly one of the sizes ``crop_sizes`` gives its region: no tolerance
#: (draft §4.4; G3, F1). Any other size fails closed.
IMAGE_PX_TOL = 0


class TraceUnavailable(Exception):
    """The trace cannot be trusted for this run or this document."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def check_preconditions(versions: Mapping[str, str | None]) -> None:
    """Pins and signatures, before anything is wrapped."""
    for name, pinned in PINS.items():
        if versions.get(name) != pinned:
            raise TraceUnavailable(f"{name} {versions.get(name)} is not the pinned {pinned}")
    try:
        from docling.models.base_ocr_model import BaseOcrModel
        from docling.models.stages.ocr import tesseract_ocr_cli_model as tcli
    except ImportError as error:
        raise TraceUnavailable(f"cannot import the traced modules: {error.name}") from None
    targets: dict[str, Callable[..., Any] | None] = {
        "get_ocr_rects": getattr(BaseOcrModel, "get_ocr_rects", None),
        "_perform_osd": getattr(getattr(tcli, "TesseractOcrCliModel", None), "_perform_osd", None),
        "_parse_orientation": getattr(tcli, "_parse_orientation", None),
    }
    for name, function in targets.items():
        if function is None:
            raise TraceUnavailable(f"{name} is absent")
        if tuple(inspect.signature(function).parameters) != SIGNATURES[name]:
            raise TraceUnavailable(f"{name} has parameters {tuple(inspect.signature(function).parameters)}")


def crop_sizes(box: Any, page_size: Any, scale: float) -> list[tuple[int, int]]:
    """The image sizes docling-parse 7.26.0 can give a top-left region ``box`` (points) of a page of
    ``page_size`` (points) at ``scale``, sorted; ``[]`` for a page or scale that is not positive.

    ``get_page_image(scale, cropbox)`` renders the whole page on an integer canvas, then crops at the
    effective scale canvas / page on each axis, each edge rounded on its own
    (``docling_parse/pdf_parser.py:1766-1782``). The canvas comes from the C++ decoder, whose rule
    Python does not show, so both candidates are given: floor or ceil of page × scale, the same rule
    on both axes. When page × scale is not an integer, the effective scale differs from ``scale``:
    at 841.68 pt × 3 the ceil canvas is 2526 px, and a region crossing y = 438.375 pt is cropped one
    pixel taller than round(height × scale) (G3, F1).
    """
    left, top, right, bottom = (float(v) for v in box)
    width, height = (float(v) for v in page_size)
    if width <= 0 or height <= 0 or scale <= 0:
        return []
    sizes = set()
    for rule in (math.floor, math.ceil):
        canvas_w, canvas_h = rule(width * scale), rule(height * scale)
        x_scale, y_scale = canvas_w / width, canvas_h / height
        sizes.add((min(canvas_w, round(right * x_scale)) - max(0, round(left * x_scale)),
                   min(canvas_h, round(bottom * y_scale)) - max(0, round(top * y_scale))))
    return sorted(sizes)


def _origin(box: Any) -> str:
    origin = getattr(box, "coord_origin", None)
    return str(getattr(origin, "value", origin))


class Trace:
    """Per document: for each page, its non-zero regions and one call record per OSD call."""

    def __init__(self) -> None:
        self._local = local()
        self._lock = Lock()
        self._installed: dict[str, Any] = {}
        self.reset()

    # -------------------------------------------------------------- state

    def reset(self) -> None:
        with self._lock:
            self.pages: dict[int, dict[str, Any]] = {}
            self.osd_commands = 0
            self.unattributed_failures = 0
            self.errors: list[str] = []

    def current_page(self) -> int | None:
        return getattr(self._local, "page_no", None)

    def note_command(self, message: str) -> None:
        if message.startswith("command:") and OSD_COMMAND in message:
            with self._lock:
                self.osd_commands += 1

    def note_region_failed(self) -> None:
        page_no = self.current_page()
        with self._lock:
            if page_no is None or page_no not in self.pages:
                self.unattributed_failures += 1
            else:
                self.pages[page_no]["region_failed"] += 1

    # -------------------------------------------------------------- wraps

    def install(self) -> None:
        from docling.models.base_ocr_model import BaseOcrModel
        from docling.models.stages.ocr import tesseract_ocr_cli_model as tcli

        if self._installed:
            raise RuntimeError("the trace is already installed")
        real_rects, real_osd = BaseOcrModel.get_ocr_rects, tcli.TesseractOcrCliModel._perform_osd
        parse_orientation = tcli._parse_orientation
        trace = self

        def get_ocr_rects(self, page):
            rects = real_rects(self, page)
            nonzero = [r for r in rects if r.area() != 0]  # Docling skips zero-area regions before OSD
            trace._local.page_no, trace._local.call = page.page_no, -1
            with trace._lock:
                if page.page_no in trace.pages:
                    trace.errors.append(f"page {page.page_no} entered twice")
                trace.pages[page.page_no] = {
                    "regions": [{"box": [float(r.l), float(r.t), float(r.r), float(r.b)],
                                 "origin": _origin(r)} for r in nonzero],
                    "scale": float(getattr(self, "scale", 0.0)),
                    "page_size": [float(page.size.width), float(page.size.height)],
                    "calls": [], "region_failed": 0}
            return rects

        def perform_osd(self, ifilename):
            from PIL import Image

            trace._local.call = getattr(trace._local, "call", -1) + 1
            page_no, call = trace.current_page(), trace._local.call
            with Image.open(ifilename) as image:
                size = [int(image.size[0]), int(image.size[1])]
            record: dict[str, Any] = {"page_no": page_no, "call": call, "image_px": size}
            try:
                df = real_osd(self, ifilename)
            except subprocess.CalledProcessError:
                record["status"] = "failed"
                trace._record(record)
                raise
            values = {str(k).strip(): str(v).strip() for k, v in zip(df["key"], df["value"])}
            try:
                record.update(status="ok", content_rotation=int(parse_orientation(df)),
                              confidence=float(values["Orientation confidence"]))
            except (KeyError, ValueError, IndexError) as error:
                record.update(status="ok", unreadable=type(error).__name__)
            trace._record(record)
            return df

        BaseOcrModel.get_ocr_rects = get_ocr_rects
        tcli.TesseractOcrCliModel._perform_osd = perform_osd
        self._installed = {"rects": (BaseOcrModel, real_rects), "osd": (tcli.TesseractOcrCliModel, real_osd)}

    def uninstall(self) -> None:
        if self._installed:
            owner, real = self._installed["rects"]
            owner.get_ocr_rects = real
            owner, real = self._installed["osd"]
            owner._perform_osd = real
            self._installed = {}

    def _record(self, record: dict[str, Any]) -> None:
        with self._lock:
            page = self.pages.get(record["page_no"])
            if page is None:
                self.errors.append("an OSD call outside any traced page")
            else:
                page["calls"].append(record)

    # -------------------------------------------------------------- after a document

    def check(self) -> None:
        """Fail closed: every call mapped to its region, sizes agreeing, counts agreeing."""
        if self.errors:
            raise TraceUnavailable(self.errors[0])
        if self.unattributed_failures:
            raise TraceUnavailable(f"{self.unattributed_failures} OCR failure(s) outside any traced page")
        calls = sum(len(p["calls"]) for p in self.pages.values())
        if calls != self.osd_commands:
            raise TraceUnavailable(f"{calls} traced OSD calls against {self.osd_commands} logged commands")
        for page_no, page in sorted(self.pages.items()):
            regions = page["regions"]
            if [c["call"] for c in page["calls"]] != list(range(len(regions))):
                raise TraceUnavailable(f"page {page_no}: {len(page['calls'])} OSD calls for "
                                       f"{len(regions)} regions")
            for call, region in zip(page["calls"], regions):
                if region["origin"] != "TOPLEFT":
                    raise TraceUnavailable(f"page {page_no}: a region in {region['origin']} coordinates")
                if "unreadable" in call:
                    raise TraceUnavailable(f"page {page_no}: an OSD report Docling read but the trace "
                                           f"could not ({call['unreadable']})")
                expected = crop_sizes(region["box"], page.get("page_size", (0.0, 0.0)), page["scale"])
                if not any(all(abs(a - b) <= IMAGE_PX_TOL for a, b in zip(call["image_px"], size))
                           for size in expected):
                    raise TraceUnavailable(f"page {page_no} region {call['call']}: OSD saw "
                                           f"{call['image_px']} px, the region gives "
                                           f"{[list(size) for size in expected]}")

    def calls_for(self, page_no: int) -> list[dict[str, Any]]:
        """The page's ``osd.calls`` (manifest.osd_block's input), regions in call order."""
        page = self.pages.get(page_no)
        if page is None:
            return []
        out = []
        for call, region in zip(page["calls"], page["regions"]):
            entry = {"region": call["call"], "box": region["box"], "image_px": call["image_px"],
                     "status": call["status"]}
            if call["status"] == "ok":
                entry.update(content_rotation=call["content_rotation"], confidence=call["confidence"])
            out.append(entry)
        return out

    def region_failed(self, page_no: int) -> int:
        return int(self.pages.get(page_no, {}).get("region_failed", 0))

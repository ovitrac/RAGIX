"""
perceive.marks.schema — marks/1: canonical bytes, identities, header, and the fail-closed writer.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

The marks/1 sidecar of WP-SCAN lane S3 (draft v0.6 §2; INTERFACES GC8–GC11, GC19, GC22, GC31).
Standard library only; the raster header comes from S1's `raster.raster_header`, imported, never
re-implemented (F5, GC11).

- `canonical_bytes(obj)`: `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False,
  allow_nan=False)`, UTF-8, no trailing newline (GC8).
- `options_sha256(fields)`: SHA-256 over `{dependencies, detectors, limits, options, raster}` (GC8).
- `mark_id(...)`: SHA-256 of canonical `[pixel_sha256, page, kind, polygon, detector, detector_version]`.
- `header(record, dependencies=...)`: the six header fields, `raster` from S1's record.
- `validate(doc)`: every problem found, as `path: message` lines; `[]` for a valid sidecar.
- `dumps(doc)`: the canonical bytes of a valid sidecar; otherwise `MarksSchemaError` naming every
  problem. Nothing is written for an invalid document: the writer fails closed.

What `validate` checks, beyond the shapes of v0.6 §2: the field rule of GC22 (19 common fields plus
the kind's own, nulls only where declared, closed vocabularies, `rule` declared in
`options.<detector>.confidence` with `confidence` equal to it: P-S3.2); the `undecided[]` entry and
the closed drop lists of GC31 (P-S3.5, with `typed` and `undecided` equal to the entries listed);
`mark_id` and `options_sha256` recomputed; list order; quantisation (0.01 pt for coordinates);
floats written as floats and never -0.0, so the bytes do not depend on how a value was computed.

Derived rules, provisional until the interface records them (INTERFACES §7.1); each follows from
v0.6 but is not written there as a rule:
- a mark's `detector` is its kind's (§3: stamp → stamp, strike_through → line, redaction_box →
  redaction, checkbox → checkbox, signature_zone → signature, page_counter → counter), and an
  undecided reason comes from the detectors §2.2 names (`mark-kind-undecided`: stamp or signature);
- `text_source` is "band" only for a page counter and "layer-crop" only for the other kinds;
- a page refused with `raster-over-limit`, `component-limit` or `perception-frame-mismatch` was not
  looked at: no mark, no undecided entry, every count zero; `raster-over-limit` is listed exactly
  when `width_px * height_px` exceeds `limits.max_pixels_per_page`;
- under `content-rotation-unresolved`, `content_rotation` is null, no page counter or strike-through
  is typed, no mark carries text, and the `line` and `counter` detectors examine nothing; a page
  looked at with a null `content_rotation` lists that reason;
- `status` is `MARKS` when any page has a mark, else `REFUSED` when any page has a refusal (P-S3.23),
  else `NO_MARKS_FOUND`.

`skew_deg` is null exactly when the page has no dark ink at the measuring scale (`skew.scale`),
where every candidate angle ties and nothing is measured (GC44 (a), (a′); INTERFACES v1.0.56,
v1.0.58). Otherwise it is a multiple of `skew.step_deg` within ± `skew.range_deg`.

The frame carries the word-order check (GC41 (6), a named amendment of FREEZE_S3 :11 and :89;
v1.0.67's definition, shared with S1's manifest; S3 draft v0.7.2 §2.3), computed by
`marks.frame.rotation_fields` from S1's `preorient.page_decision`. `word_order_rotation` is a
right angle or null; `word_order_source` is "reading2/1"; `word_order_check` is `agree`,
`disagree`, `unavailable` or null. `unavailable` has a null direction, `agree` and `disagree` a
non-null one. A null check means orientation/1 is not `ok`, so `content_rotation` is null too. A
kept angle equals the direction under `agree` and differs from it under `disagree`. With
`orientation.word_order_guard` on, `disagree` keeps no angle. When the guard withholds it, the page's
`content-rotation-unresolved` refusal carries `orientation_status`, `orientation_rotation`,
`orientation_conf` and `word_order_rotation` (equal to the frame's) among its signals.

A page counter's `n` is at least 1, and so is its `N` when the total is printed (GC43 Q6;
INTERFACES v1.0.48, v1.0.56). A 0 read in the band is not a counter: the detector leaves it
undecided as `counter-unparsed`.

Not checked here (so nobody reads more into a clean result): that a polygon is a rectangle
(quantisation breaks exactness), that its first edge follows `angle_deg`, that a box lies inside the
page, and that `signals` hold no coordinate beyond a guard on key names (`COORDINATE_KEYS`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ragix_kernels.perceive.marks.options import (
    DETECTOR_NAMES,
    default_limits,
    default_options,
    detector_versions,
)
from ragix_kernels.perceive.raster import HEADER_KEYS, ROLE_MODES, raster_header

SCHEMA = "marks/1"
STATUSES = ("MARKS", "NO_MARKS_FOUND", "REFUSED")

#: Top-level keys of a marks/1 document, and the five that `options_sha256` covers (GC8).
TOP_KEYS = ("schema", "source_sha256", "raster", "detectors", "dependencies", "options",
            "options_sha256", "limits", "pages", "status")
HASHED_KEYS = ("dependencies", "detectors", "limits", "options", "raster")
DEPENDENCY_KEYS = ("opencv", "numpy", "tesseract", "tessdata")
LIMIT_KEYS = ("max_pixels_per_page", "max_components_per_page")
RASTER_ROLE = "display-rgb"

#: Detectors that examine candidates (`layers` does not), the keys of `examined`.
EXAMINED_DETECTORS = tuple(name for name in DETECTOR_NAMES if name != "layers")
EXAMINED_KEYS = ("candidates", "typed", "undecided", "dropped")

PAGE_KEYS = ("page", "frame", "marks", "undecided", "examined", "refusals")
FRAME_KEYS = ("origin", "unit", "width_pt", "height_pt", "width_px", "height_px", "raster_dpi",
              "pixel_sha256", "rotation_applied", "content_rotation", "content_rotation_conf",
              "content_rotation_source", "skew_deg", "word_order_rotation", "word_order_source",
              "word_order_check")
CONTENT_ROTATION_SOURCE = "orientation/1"
ROTATIONS = (0, 90, 180, 270)
#: The word-order check (GC41 (6); v1.0.67): its source, and the non-null values of the check.
WORD_ORDER_SOURCE = "reading2/1"
WORD_ORDER_CHECKS = ("agree", "disagree", "unavailable")
#: The signals of the refusal when the guard withholds the angle (v0.7.2 §2.3).
GUARD_SIGNALS = ("orientation_status", "orientation_rotation", "orientation_conf", "word_order_rotation")

#: A mark (v0.6 §2.1, GC22).
KINDS = ("stamp", "strike_through", "redaction_box", "checkbox", "signature_zone", "page_counter")
KIND_DETECTOR = {"stamp": "stamp", "strike_through": "line", "redaction_box": "redaction",
                 "checkbox": "checkbox", "signature_zone": "signature", "page_counter": "counter"}
COMMON_FIELDS = ("mark_id", "kind", "bbox", "polygon", "angle_deg", "layer", "colour", "contrast_dL",
                 "extent", "bordered", "text", "text_source", "text_engine", "text_conf", "detector",
                 "detector_version", "rule", "confidence", "signals")
TEXT_FIELDS = ("text", "text_source", "text_engine", "text_conf")
KIND_FIELDS = {"stamp": (), "strike_through": ("segment", "ink_above", "ink_below"),
               "redaction_box": ("solidity_oriented", "knockout_holes"),
               "checkbox": ("state", "fill_inner", "fill_box"), "signature_zone": (),
               "page_counter": ("n", "N", "pattern", "band", "raw")}
TEXTLESS_KINDS = ("redaction_box", "signature_zone")
LAYERS = ("light", "colour", "dark")
TEXT_SOURCES = ("layer-crop", "band")
TEXT_ENGINES = ("tesseract",)
BANDS = ("head", "foot")
STATES = ("selected", "unselected")
COLOUR_KEYS = ("mean_rgb", "mean_lab", "chroma")

#: An `undecided[]` entry (GC31 (1)), and the detectors each candidate-level reason comes from.
UNDECIDED_FIELDS = ("kind", "reason", "detector", "detector_version", "bbox", "polygon", "layer", "signals")
UNDECIDED_REASONS = {"mark-kind-undecided": ("stamp", "signature"),
                     "checkbox-state-undecided": ("checkbox",),
                     "line-role-undecided": ("line",),
                     "counter-unparsed": ("counter",)}

#: Page-level refusals (v0.6 §2.2). The first three mean the pass did not look at the page.
REFUSAL_KEYS = ("reason", "signals")
NOT_LOOKED_REASONS = ("raster-over-limit", "component-limit", "perception-frame-mismatch")
ROTATION_UNRESOLVED = "content-rotation-unresolved"
REFUSAL_REASONS = NOT_LOOKED_REASONS + (ROTATION_UNRESOLVED,)
ORIENTATION_SENSITIVE_KINDS = ("page_counter", "strike_through")
ORIENTATION_SENSITIVE_DETECTORS = ("line", "counter")

#: Closed drop lists (GC31 (3)), per detector; ST5's five are provisional.
DROP_REASONS = {
    "stamp": ("below-min-area", "on-axis", "no-border-pair", "passed-to-signature",
              "small-blob", "straight-segment", "solid", "too-few-pieces", "aspect-below-min"),
    "checkbox": ("size-out-of-range", "aspect-out-of-range", "not-convex-quad", "off-axis",
                 "inside-stamp", "nested", "C0-solid-square"),
    "line": ("L1-grid-rule", "L3-underline"),
    "redaction": ("below-min-size", "R1-not-solid", "R2-knockout"),
    "signature": ("below-min-size", "fill-too-high", "covered-by-segments", "glyph-run"),
    "counter": ("no-pattern",),
}

#: Key names refused anywhere inside `signals` (GC19: signals carry no coordinates). A guard on
#: names, not a proof: a coordinate under another name is not caught here.
COORDINATE_KEYS = frozenset({
    "bbox", "box", "boxes", "polygon", "polygons", "segment", "segments_xy", "quad", "corners",
    "points", "point", "centre", "center", "x", "y", "x0", "y0", "x1", "y1", "x2", "y2",
    "cx", "cy", "left", "top", "right", "bottom", "l", "t", "r", "b",
})

_CANON = {"sort_keys": True, "separators": (",", ":"), "ensure_ascii": False, "allow_nan": False}
_HEX64 = re.compile(r"[0-9a-f]{64}")
#: Largest gap between chroma and hypot(a*, b*) that rounding to 2 decimals can explain.
_CHROMA_TOL = 0.005 * math.sqrt(2.0) + 0.005 + 1e-9


class MarksSchemaError(ValueError):
    """A marks/1 document that breaks its schema; `problems` lists every finding."""

    def __init__(self, problems: Iterable[str]):
        self.problems = tuple(problems)
        super().__init__(f"marks/1 refused, {len(self.problems)} problem(s):\n" + "\n".join(self.problems))


# ------------------------------------------------------------------------------------ identities

def canonical_bytes(obj: Any) -> bytes:
    """The canonical JSON bytes of `obj` (GC8): sorted keys, no spaces, UTF-8, no NaN, no newline."""
    return json.dumps(obj, **_CANON).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def options_sha256(fields: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical object of the five hashed fields, read from `fields` (GC8)."""
    return sha256_hex(canonical_bytes({key: fields[key] for key in HASHED_KEYS}))


def mark_id(pixel_sha256: str, page: int, kind: str, polygon: Sequence[Sequence[float]],
            detector: str, detector_version: str) -> str:
    """A mark's identity: SHA-256 of canonical `[pixel_sha256, page, kind, polygon, detector, version]`."""
    return sha256_hex(canonical_bytes([pixel_sha256, page, kind, polygon, detector, detector_version]))


def quantise_pt(value: float) -> float:
    """A coordinate on the 0.01 pt grid (D3), never -0.0."""
    return round(value + 0.0, 2) + 0.0


def header(record: Mapping[str, Any], *, dependencies: Mapping[str, Any],
           options: Optional[Mapping[str, Any]] = None, detectors: Optional[Mapping[str, str]] = None,
           limits: Optional[Mapping[str, int]] = None) -> Dict[str, Any]:
    """The header fields of a marks/1 document, `options_sha256` included.

    `record` is S1's `display-rgb` raster record; its per-page keys are dropped by S1's
    `raster_header` (GC11). Omitted options, detector versions and limits take the declared defaults.
    The values are copied through their canonical form, so the header shares nothing with the caller.
    """
    fields = {
        "raster": raster_header(record),
        "detectors": detector_versions() if detectors is None else dict(detectors),
        "dependencies": dependencies,
        "options": default_options() if options is None else options,
        "limits": default_limits() if limits is None else dict(limits),
    }
    fields = json.loads(canonical_bytes(fields))
    fields["options_sha256"] = options_sha256(fields)
    return fields


def mark_order(mark: Mapping[str, Any]) -> tuple:
    """Order of `marks`: `(kind, top, left, mark_id)`."""
    return (mark["kind"], mark["bbox"][1], mark["bbox"][0], mark["mark_id"])


def undecided_order(entry: Mapping[str, Any]) -> tuple:
    """Order of `undecided`: `(detector, reason, top, left)`, then the canonical bytes of `polygon`."""
    return (entry["detector"], entry["reason"], entry["bbox"][1], entry["bbox"][0],
            canonical_bytes(entry["polygon"]))


def document_status(pages: Sequence[Mapping[str, Any]]) -> str:
    """`MARKS` if any page has a mark; else `REFUSED` if any page has a refusal; else `NO_MARKS_FOUND`."""
    if any(page["marks"] for page in pages):
        return "MARKS"
    if any(page["refusals"] for page in pages):
        return "REFUSED"
    return "NO_MARKS_FOUND"


# ---------------------------------------------------------------------------------- the writer

def dumps(doc: Mapping[str, Any]) -> bytes:
    """The canonical bytes of a valid marks/1 document; `MarksSchemaError` otherwise (fails closed)."""
    problems = validate(doc)
    if problems:
        raise MarksSchemaError(problems)
    return canonical_bytes(doc)


# ------------------------------------------------------------------------------------ validation

class _Problems:
    def __init__(self) -> None:
        self.items: List[str] = []

    def add(self, path: str, message: str) -> None:
        self.items.append(f"{path}: {message}")


def _is_float(value: Any) -> bool:
    return type(value) is float and math.isfinite(value)


def _is_int(value: Any) -> bool:
    return type(value) is int


def _keys(p: _Problems, path: str, obj: Any, expected: Sequence[str]) -> bool:
    """Exactly `expected` keys; reports missing and foreign ones. False if `obj` is not a dict."""
    if not isinstance(obj, dict):
        p.add(path, f"must be an object, got {type(obj).__name__}")
        return False
    missing = [key for key in expected if key not in obj]
    foreign = sorted(str(key) for key in obj if key not in expected)
    if missing:
        p.add(path, f"missing field(s) {missing}")
    if foreign:
        p.add(path, f"foreign field(s) {foreign}")
    return True


def _float(p: _Problems, path: str, value: Any, *, places: Optional[int] = None,
           lo: Optional[float] = None, hi: Optional[float] = None,
           lo_open: bool = False, hi_open: bool = False) -> bool:
    if value is None:
        p.add(path, "is null")
        return False
    if not _is_float(value):
        p.add(path, f"must be a finite float, got {value!r}")
        return False
    if value == 0.0 and math.copysign(1.0, value) < 0:
        p.add(path, "is -0.0")
        return False
    ok = True
    if places is not None and round(value, places) != value:
        p.add(path, f"{value!r} is not rounded to {places} decimals")
        ok = False
    if lo is not None and (value <= lo if lo_open else value < lo):
        p.add(path, f"{value!r} is below the range")
        ok = False
    if hi is not None and (value >= hi if hi_open else value > hi):
        p.add(path, f"{value!r} is above the range")
        ok = False
    return ok


def _int(p: _Problems, path: str, value: Any, *, lo: Optional[int] = None) -> bool:
    if not _is_int(value):
        p.add(path, f"must be an int, got {value!r}")
        return False
    if lo is not None and value < lo:
        p.add(path, f"{value!r} is below {lo}")
        return False
    return True


def _choice(p: _Problems, path: str, value: Any, allowed: Sequence[Any]) -> bool:
    if value is None or value not in allowed or type(value) is bool:
        p.add(path, f"{value!r} is not one of {list(allowed)}")
        return False
    return True


def _text(p: _Problems, path: str, value: Any) -> bool:
    if not isinstance(value, str) or not value:
        p.add(path, f"must be a non-empty string, got {value!r}")
        return False
    return True


def _hex(p: _Problems, path: str, value: Any) -> bool:
    if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
        p.add(path, f"must be 64 lower-case hex digits, got {value!r}")
        return False
    return True


def _floats(p: _Problems, path: str, value: Any, n: int, *, places: Optional[int] = None,
            lo: Optional[float] = None, hi: Optional[float] = None) -> bool:
    if not isinstance(value, list) or len(value) != n:
        p.add(path, f"must be a list of {n} floats, got {value!r}")
        return False
    return all([_float(p, f"{path}[{i}]", v, places=places, lo=lo, hi=hi) for i, v in enumerate(value)])


def _polygon(p: _Problems, path: str, value: Any) -> bool:
    """Four quantised points, clockwise on the page (a positive shoelace sum with y down)."""
    if not isinstance(value, list) or len(value) != 4:
        p.add(path, f"must be a list of 4 points, got {value!r}")
        return False
    if not all([_floats(p, f"{path}[{i}]", point, 2, places=2) for i, point in enumerate(value)]):
        return False
    twice_area = sum(value[i][0] * value[(i + 1) % 4][1] - value[(i + 1) % 4][0] * value[i][1]
                     for i in range(4))
    if not twice_area > 0:
        p.add(path, "is not clockwise on the page (shoelace sum with y down must be > 0)")
        return False
    return True


def _box(p: _Problems, path: str, bbox: Any, polygon: Any, polygon_ok: bool) -> bool:
    """`bbox` = [l, t, r, b], quantised, the envelope of `polygon`."""
    if not _floats(p, f"{path}.bbox", bbox, 4, places=2):
        return False
    if polygon_ok:
        envelope = [min(q[0] for q in polygon), min(q[1] for q in polygon),
                    max(q[0] for q in polygon), max(q[1] for q in polygon)]
        if bbox != envelope:
            p.add(f"{path}.bbox", f"{bbox} is not the envelope of the polygon {envelope}")
            return False
    return True


def _signals(p: _Problems, path: str, value: Any) -> None:
    if not isinstance(value, dict):
        p.add(path, f"must be an object (possibly empty), got {type(value).__name__}")
        return
    stack: List[tuple] = [(path, value)]
    while stack:
        where, obj = stack.pop()
        if isinstance(obj, dict):
            for key, item in obj.items():
                if isinstance(key, str) and key.lower() in COORDINATE_KEYS:
                    p.add(f"{where}.{key}", "signals carry no coordinates (GC19)")
                stack.append((f"{where}.{key}", item))
        elif isinstance(obj, list):
            stack.extend((f"{where}[{i}]", item) for i, item in enumerate(obj))


def _check_options(p: _Problems, options: Any) -> Optional[Dict[str, Any]]:
    """The option values the other checks read; None when they cannot be read."""
    if not isinstance(options, dict) or not options:
        p.add("options", "must be a non-empty object (GC9: never {})")
        return None
    ok = True
    confidences: Dict[str, Dict[str, float]] = {}
    for detector in EXAMINED_DETECTORS:
        declared = options.get(detector, {}).get("confidence") if isinstance(options.get(detector), dict) else None
        if not isinstance(declared, dict) or not declared:
            p.add(f"options.{detector}.confidence", "must declare the detector's rules and confidences")
            ok = False
            continue
        for rule, value in declared.items():
            ok &= _float(p, f"options.{detector}.confidence.{rule}", value, lo=0.0, hi=1.0,
                         lo_open=True, hi_open=True)
        confidences[detector] = declared
    try:
        min_conf, guard = options["orientation"]["min_conf"], options["orientation"]["word_order_guard"]
        range_deg, step_deg = options["skew"]["range_deg"], options["skew"]["step_deg"]
        langs = options["ocr"]["langs"]
    except (KeyError, TypeError):
        p.add("options", "must declare orientation.min_conf, orientation.word_order_guard, skew.range_deg, "
                         "skew.step_deg and ocr.langs")
        return None
    ok &= _float(p, "options.orientation.min_conf", min_conf)
    if not isinstance(guard, bool):
        p.add("options.orientation.word_order_guard", f"must be a boolean, got {guard!r}")
        ok = False
    ok &= _float(p, "options.skew.range_deg", range_deg, lo=0.0)
    ok &= _float(p, "options.skew.step_deg", step_deg, lo=0.0, lo_open=True)
    if not isinstance(langs, list) or not langs or not all(isinstance(x, str) and x for x in langs):
        p.add("options.ocr.langs", f"must be a non-empty list of language names, got {langs!r}")
        ok = False
    if not ok:
        return None
    return {"confidence": confidences, "min_conf": min_conf, "word_order_guard": guard,
            "range_deg": range_deg, "step_deg": step_deg, "langs": langs}


def _check_header(p: _Problems, doc: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Top-level checks; returns what the page checks need, or None."""
    if doc.get("schema") != SCHEMA:
        p.add("schema", f"must be {SCHEMA!r}, got {doc.get('schema')!r}")
    _hex(p, "source_sha256", doc.get("source_sha256"))
    _choice(p, "status", doc.get("status"), STATUSES)

    raster = doc.get("raster")
    raster_ok = _keys(p, "raster", raster, HEADER_KEYS)
    if raster_ok:
        if raster.get("role") != RASTER_ROLE or raster.get("mode") != ROLE_MODES[RASTER_ROLE]:
            p.add("raster", f"must be the {RASTER_ROLE} raster in mode {ROLE_MODES[RASTER_ROLE]}")
        if raster.get("frame") != "display" or raster.get("crop") != "cropbox":
            p.add("raster", "must be in the display frame over the crop box")
        for key in ("renderer", "renderer_version", "pdfium"):
            _text(p, f"raster.{key}", raster.get(key))
        raster_ok = _int(p, "raster.raster_dpi", raster.get("raster_dpi"), lo=1) and raster_ok

    detectors = doc.get("detectors")
    if _keys(p, "detectors", detectors, DETECTOR_NAMES):
        for name in DETECTOR_NAMES:
            _text(p, f"detectors.{name}", detectors.get(name))
    else:
        detectors = None

    options = _check_options(p, doc.get("options"))

    dependencies = doc.get("dependencies")
    if _keys(p, "dependencies", dependencies, DEPENDENCY_KEYS):
        for name in ("opencv", "numpy", "tesseract"):
            _text(p, f"dependencies.{name}", dependencies.get(name))
        tessdata = dependencies.get("tessdata")
        if not isinstance(tessdata, dict):
            p.add("dependencies.tessdata", "must be an object, language → SHA-256 of its traineddata")
        else:
            for lang, digest in tessdata.items():
                _hex(p, f"dependencies.tessdata.{lang}", digest)
            if options is not None and sorted(tessdata) != sorted(set(options["langs"])):
                p.add("dependencies.tessdata", f"languages {sorted(tessdata)} differ from options.ocr.langs "
                                               f"{sorted(set(options['langs']))}")

    limits = doc.get("limits")
    if _keys(p, "limits", limits, LIMIT_KEYS):
        if not all([_int(p, f"limits.{key}", limits.get(key), lo=1) for key in LIMIT_KEYS]):
            limits = None
    else:
        limits = None

    if all(key in doc for key in HASHED_KEYS):
        try:
            expected = options_sha256(doc)
        except (TypeError, ValueError):
            expected = None  # reported by the canonical-form check
        if expected is not None and doc.get("options_sha256") != expected:
            p.add("options_sha256", f"{doc.get('options_sha256')!r} is not the hash of the five hashed "
                                    f"fields ({expected})")

    if not raster_ok or detectors is None or options is None or limits is None:
        return None
    return {"raster_dpi": raster["raster_dpi"], "detectors": detectors, "options": options, "limits": limits}


def _check_mark(p: _Problems, path: str, mark: Any, ctx: Mapping[str, Any], page_ctx: Mapping[str, Any]) -> bool:
    if not isinstance(mark, dict):
        p.add(path, f"must be an object, got {type(mark).__name__}")
        return False
    kind = mark.get("kind")
    if not _choice(p, f"{path}.kind", kind, KINDS):
        return False
    _keys(p, path, mark, COMMON_FIELDS + KIND_FIELDS[kind])

    polygon = mark.get("polygon")
    polygon_ok = _polygon(p, f"{path}.polygon", polygon)
    box_ok = _box(p, path, mark.get("bbox"), polygon, polygon_ok)
    _float(p, f"{path}.angle_deg", mark.get("angle_deg"), places=2, lo=-90.0, hi=90.0, lo_open=True)
    _choice(p, f"{path}.layer", mark.get("layer"), LAYERS)
    _float(p, f"{path}.contrast_dL", mark.get("contrast_dL"), places=2)
    _float(p, f"{path}.extent", mark.get("extent"), places=4, lo=0.0)
    if mark.get("bordered") is not None and type(mark.get("bordered")) is not bool:
        p.add(f"{path}.bordered", f"must be true, false or null, got {mark.get('bordered')!r}")

    colour = mark.get("colour")
    if _keys(p, f"{path}.colour", colour, COLOUR_KEYS):
        _floats(p, f"{path}.colour.mean_rgb", colour.get("mean_rgb"), 3, places=2, lo=0.0, hi=255.0)
        lab = colour.get("mean_lab")
        lab_ok = _floats(p, f"{path}.colour.mean_lab", lab, 3, places=2)
        if lab_ok and not 0.0 <= lab[0] <= 100.0:
            p.add(f"{path}.colour.mean_lab[0]", f"L* {lab[0]!r} is outside 0–100")
        chroma = colour.get("chroma")
        if _float(p, f"{path}.colour.chroma", chroma, places=2, lo=0.0) and lab_ok:
            if abs(chroma - math.hypot(lab[1], lab[2])) > _CHROMA_TOL:
                p.add(f"{path}.colour.chroma", f"{chroma!r} is not hypot(a*, b*) = {math.hypot(lab[1], lab[2]):.4f}")

    texts = [mark.get(key) for key in TEXT_FIELDS]
    if any(value is not None for value in texts):
        if kind in TEXTLESS_KINDS:
            p.add(path, f"a {kind} carries no text (presence and geometry only)")
        elif page_ctx["rotation_unresolved"]:
            p.add(path, f"no mark text under {ROTATION_UNRESOLVED}")
        if any(value is None for value in texts):
            p.add(path, "the four text fields are null together")
        else:
            _text(p, f"{path}.text", texts[0])
            _choice(p, f"{path}.text_source", texts[1], ("band",) if kind == "page_counter" else ("layer-crop",))
            _choice(p, f"{path}.text_engine", texts[2], TEXT_ENGINES)
            _float(p, f"{path}.text_conf", texts[3], places=2, lo=0.0, hi=100.0)

    detector, version, rule = mark.get("detector"), mark.get("detector_version"), mark.get("rule")
    if detector != KIND_DETECTOR[kind]:
        p.add(f"{path}.detector", f"a {kind} is typed by {KIND_DETECTOR[kind]!r}, got {detector!r}")
    elif version != ctx["detectors"][detector]:
        p.add(f"{path}.detector_version", f"{version!r} is not detectors.{detector} = {ctx['detectors'][detector]!r}")
    declared = ctx["options"]["confidence"].get(KIND_DETECTOR[kind], {})
    if rule not in declared:
        p.add(f"{path}.rule", f"{rule!r} is not declared in options.{KIND_DETECTOR[kind]}.confidence")
    elif mark.get("confidence") != declared[rule] or type(mark.get("confidence")) is not float:
        p.add(f"{path}.confidence", f"{mark.get('confidence')!r} is not the declared {declared[rule]!r} of {rule}")
    _signals(p, f"{path}.signals", mark.get("signals"))

    if kind == "checkbox":
        _choice(p, f"{path}.state", mark.get("state"), STATES)
        for key in ("fill_inner", "fill_box"):
            _float(p, f"{path}.{key}", mark.get(key), lo=0.0, hi=1.0)
    elif kind == "strike_through":
        _floats(p, f"{path}.segment", mark.get("segment"), 4, places=2)
        for key in ("ink_above", "ink_below"):
            _float(p, f"{path}.{key}", mark.get(key), lo=0.0)
    elif kind == "redaction_box":
        _float(p, f"{path}.solidity_oriented", mark.get("solidity_oriented"), lo=0.0, hi=1.0)
        _int(p, f"{path}.knockout_holes", mark.get("knockout_holes"), lo=0)
    elif kind == "page_counter":
        _int(p, f"{path}.n", mark.get("n"), lo=1)  # no page 0, nor a total of 0 (GC43 Q6)
        if mark.get("N") is not None:
            _int(p, f"{path}.N", mark.get("N"), lo=1)
        _text(p, f"{path}.pattern", mark.get("pattern"))
        _choice(p, f"{path}.band", mark.get("band"), BANDS)
        _text(p, f"{path}.raw", mark.get("raw"))
    if page_ctx["rotation_unresolved"] and kind in ORIENTATION_SENSITIVE_KINDS:
        p.add(path, f"no {kind} is typed under {ROTATION_UNRESOLVED}")

    if polygon_ok and page_ctx["pixel_sha256"] is not None and isinstance(version, str):
        expected = mark_id(page_ctx["pixel_sha256"], page_ctx["page"], kind, polygon, detector, version)
        if mark.get("mark_id") != expected:
            p.add(f"{path}.mark_id", f"{mark.get('mark_id')!r} is not the recomputed {expected}")
    else:
        _hex(p, f"{path}.mark_id", mark.get("mark_id"))
    return box_ok and polygon_ok and isinstance(mark.get("mark_id"), str)


def _check_undecided(p: _Problems, path: str, entry: Any, ctx: Mapping[str, Any]) -> bool:
    if not _keys(p, path, entry, UNDECIDED_FIELDS):
        return False
    if entry.get("kind") is not None:
        p.add(f"{path}.kind", f"is always null, got {entry.get('kind')!r}")
    reason, detector = entry.get("reason"), entry.get("detector")
    reason_ok = _choice(p, f"{path}.reason", reason, tuple(UNDECIDED_REASONS))
    if _choice(p, f"{path}.detector", detector, EXAMINED_DETECTORS):
        if reason_ok and detector not in UNDECIDED_REASONS[reason]:
            p.add(f"{path}.detector", f"{reason!r} comes from {list(UNDECIDED_REASONS[reason])}, got {detector!r}")
        if entry.get("detector_version") != ctx["detectors"][detector]:
            p.add(f"{path}.detector_version",
                  f"{entry.get('detector_version')!r} is not detectors.{detector} = {ctx['detectors'][detector]!r}")
    polygon_ok = _polygon(p, f"{path}.polygon", entry.get("polygon"))
    box_ok = _box(p, path, entry.get("bbox"), entry.get("polygon"), polygon_ok)
    _choice(p, f"{path}.layer", entry.get("layer"), LAYERS)
    _signals(p, f"{path}.signals", entry.get("signals"))
    return reason_ok and polygon_ok and box_ok and isinstance(detector, str)


def _check_word_order(p: _Problems, path: str, frame: Mapping[str, Any], content: Any,
                      ctx: Mapping[str, Any]) -> None:
    """The word-order check's three frame keys, and what they imply for `content_rotation`
    (GC41 (6); v1.0.67's definition, S3 draft v0.7.2 §2.3)."""
    direction, check = frame.get("word_order_rotation"), frame.get("word_order_check")
    direction_ok = direction is None or (_is_int(direction) and direction in ROTATIONS)
    if not direction_ok:
        p.add(f"{path}.word_order_rotation", f"{direction!r} is not one of {list(ROTATIONS)} or null")
    if frame.get("word_order_source") != WORD_ORDER_SOURCE:
        p.add(f"{path}.word_order_source", f"must be {WORD_ORDER_SOURCE!r}")
    if check is not None and check not in WORD_ORDER_CHECKS:
        p.add(f"{path}.word_order_check", f"{check!r} is not one of {list(WORD_ORDER_CHECKS)} or null")
        return
    if not direction_ok:
        return
    if check == "unavailable" and direction is not None:
        p.add(f"{path}.word_order_check", "is 'unavailable', but word_order_rotation is not null")
    if check in ("agree", "disagree") and direction is None:
        p.add(f"{path}.word_order_check", f"is {check!r}, but word_order_rotation is null")
    if check is None and content is not None:
        p.add(f"{path}.word_order_check", "is null (orientation/1 not ok), but content_rotation is kept")
    if content is None or direction is None:
        return
    if check == "agree" and content != direction:
        p.add(f"{path}.word_order_check", "is 'agree', but content_rotation differs from word_order_rotation")
    if check == "disagree":
        if content == direction:
            p.add(f"{path}.word_order_check", "is 'disagree', but content_rotation equals word_order_rotation")
        if ctx["options"]["word_order_guard"]:
            p.add(f"{path}.content_rotation", "must be null: the word-order check disagrees and "
                                              "orientation.word_order_guard is on")


def _check_frame(p: _Problems, path: str, frame: Any, ctx: Mapping[str, Any],
                 reasons: Sequence[str], looked: bool) -> Optional[str]:
    """Frame checks; returns the page's `pixel_sha256` when it is well formed."""
    if not _keys(p, path, frame, FRAME_KEYS):
        return None
    if frame.get("origin") != "top-left" or frame.get("unit") != "pt":
        p.add(path, "marks/1 is written in pt with a top-left origin")
    for key in ("width_pt", "height_pt"):
        _float(p, f"{path}.{key}", frame.get(key), lo=0.0, lo_open=True)
    size_ok = all([_int(p, f"{path}.{key}", frame.get(key), lo=1) for key in ("width_px", "height_px")])
    if frame.get("raster_dpi") != ctx["raster_dpi"] or not _is_int(frame.get("raster_dpi")):
        p.add(f"{path}.raster_dpi", f"{frame.get('raster_dpi')!r} is not raster.raster_dpi = {ctx['raster_dpi']}")
    pixel_ok = _hex(p, f"{path}.pixel_sha256", frame.get("pixel_sha256"))
    rotation = frame.get("rotation_applied")
    if not _is_int(rotation) or rotation not in ROTATIONS:
        p.add(f"{path}.rotation_applied", f"{rotation!r} is not one of {list(ROTATIONS)}")
    content = frame.get("content_rotation")
    if content is not None and (not _is_int(content) or content not in ROTATIONS):
        p.add(f"{path}.content_rotation", f"{content!r} is not one of {list(ROTATIONS)} or null")
    conf = frame.get("content_rotation_conf")
    if conf is not None:
        _float(p, f"{path}.content_rotation_conf", conf)
    if frame.get("content_rotation_source") != CONTENT_ROTATION_SOURCE:
        p.add(f"{path}.content_rotation_source", f"must be {CONTENT_ROTATION_SOURCE!r}")
    skew = frame.get("skew_deg")  # null: no dark ink at the measuring scale (GC44 (a), (a′))
    if skew is not None and _float(p, f"{path}.skew_deg", skew, lo=-ctx["options"]["range_deg"],
                                   hi=ctx["options"]["range_deg"]):
        steps = skew / ctx["options"]["step_deg"]
        if abs(steps - round(steps)) > 1e-6:
            p.add(f"{path}.skew_deg", f"{skew!r} is not a multiple of skew.step_deg")
    _check_word_order(p, path, frame, content, ctx)

    if ROTATION_UNRESOLVED in reasons and content is not None:
        p.add(f"{path}.content_rotation", f"must be null under {ROTATION_UNRESOLVED}")
    if content is None and looked and ROTATION_UNRESOLVED not in reasons:
        p.add(f"{path}.content_rotation", f"is null, but the page does not list {ROTATION_UNRESOLVED}")
    if content is not None and _is_float(conf) and conf < ctx["options"]["min_conf"]:
        p.add(f"{path}.content_rotation", "is kept below orientation.min_conf")
    if size_ok:
        over = frame["width_px"] * frame["height_px"] > ctx["limits"]["max_pixels_per_page"]
        if over != ("raster-over-limit" in reasons):
            p.add(path, "raster-over-limit must be listed exactly when width_px * height_px exceeds "
                        "limits.max_pixels_per_page")
    return frame.get("pixel_sha256") if pixel_ok else None


def _check_page(p: _Problems, path: str, page: Any, ctx: Mapping[str, Any], mark_ids: set) -> None:
    if not _keys(p, path, page, PAGE_KEYS):
        return
    number = page.get("page")
    number_ok = _int(p, f"{path}.page", number, lo=1)

    refusals = page.get("refusals")
    reasons: List[str] = []
    if not isinstance(refusals, list):
        p.add(f"{path}.refusals", "must be a list")
    else:
        for i, refusal in enumerate(refusals):
            where = f"{path}.refusals[{i}]"
            if _keys(p, where, refusal, REFUSAL_KEYS):
                if _choice(p, f"{where}.reason", refusal.get("reason"), REFUSAL_REASONS):
                    reasons.append(refusal["reason"])
                _signals(p, f"{where}.signals", refusal.get("signals"))
        if len(reasons) == len(refusals) and reasons != sorted(set(reasons)):
            p.add(f"{path}.refusals", "must be ordered by reason, each reason once")
    looked = not any(reason in NOT_LOOKED_REASONS for reason in reasons)
    rotation_unresolved = ROTATION_UNRESOLVED in reasons

    pixel = _check_frame(p, f"{path}.frame", page.get("frame"), ctx, reasons, looked)
    frame = page.get("frame")
    if (rotation_unresolved and ctx["options"]["word_order_guard"] and isinstance(frame, dict)
            and frame.get("word_order_check") == "disagree"):
        # the guard withheld the angle: its refusal says so, with the direction (v0.7.2 §2.3)
        signals = next(r.get("signals") for r in refusals if isinstance(r, dict)
                       and r.get("reason") == ROTATION_UNRESOLVED)
        where = f"{path}.refusals[{ROTATION_UNRESOLVED}].signals"
        if isinstance(signals, dict):
            missing = [key for key in GUARD_SIGNALS if key not in signals]
            if missing:
                p.add(where, f"the guard withheld the angle; missing {missing}")
            elif signals["word_order_rotation"] != frame.get("word_order_rotation"):
                p.add(where, "word_order_rotation differs from the frame's")
    page_ctx = {"page": number if number_ok else None, "pixel_sha256": pixel if number_ok else None,
                "rotation_unresolved": rotation_unresolved}

    typed = {name: 0 for name in EXAMINED_DETECTORS}
    marks = page.get("marks")
    if not isinstance(marks, list):
        p.add(f"{path}.marks", "must be a list")
        marks = []
    keys = []
    for i, mark in enumerate(marks):
        if _check_mark(p, f"{path}.marks[{i}]", mark, ctx, page_ctx):
            keys.append(mark_order(mark))
            if mark["mark_id"] in mark_ids:
                p.add(f"{path}.marks[{i}].mark_id", "appears twice in the document")
            mark_ids.add(mark["mark_id"])
        if isinstance(mark, dict) and mark.get("detector") in typed:
            typed[mark["detector"]] += 1
    if len(keys) == len(marks) and any(a >= b for a, b in zip(keys, keys[1:])):
        p.add(f"{path}.marks", "must be ordered by (kind, top, left, mark_id), each mark once")

    held = {name: 0 for name in EXAMINED_DETECTORS}
    undecided = page.get("undecided")
    if not isinstance(undecided, list):
        p.add(f"{path}.undecided", "must be a list")
        undecided = []
    keys = []
    for i, entry in enumerate(undecided):
        if _check_undecided(p, f"{path}.undecided[{i}]", entry, ctx):
            keys.append(undecided_order(entry))
        if isinstance(entry, dict) and entry.get("detector") in held:
            held[entry["detector"]] += 1
    if len(keys) == len(undecided) and any(a >= b for a, b in zip(keys, keys[1:])):
        p.add(f"{path}.undecided", "must be ordered by (detector, reason, top, left, polygon), each entry once")

    examined = page.get("examined")
    if _keys(p, f"{path}.examined", examined, EXAMINED_DETECTORS):
        for name in EXAMINED_DETECTORS:
            where, entry = f"{path}.examined.{name}", examined.get(name)
            if not _keys(p, where, entry, EXAMINED_KEYS):
                continue
            counts_ok = all([_int(p, f"{where}.{key}", entry.get(key), lo=0)
                             for key in ("candidates", "typed", "undecided")])
            dropped = entry.get("dropped")
            if not isinstance(dropped, dict):
                p.add(f"{where}.dropped", "must be an object, reason → count")
                continue
            for reason, count in dropped.items():
                if reason not in DROP_REASONS[name]:
                    p.add(f"{where}.dropped", f"{reason!r} is not in the closed drop list of {name}")
                counts_ok &= _int(p, f"{where}.dropped.{reason}", count, lo=1)
            if not counts_ok:
                continue
            if entry["candidates"] != entry["typed"] + entry["undecided"] + sum(dropped.values()):
                p.add(where, "candidates != typed + undecided + dropped (P-S3.5)")
            if entry["typed"] != typed[name]:
                p.add(f"{where}.typed", f"{entry['typed']} differs from the {typed[name]} mark(s) listed")
            if entry["undecided"] != held[name]:
                p.add(f"{where}.undecided", f"{entry['undecided']} differs from the {held[name]} entry(ies) listed")
            if not looked and entry["candidates"]:
                p.add(where, "a page the pass did not look at examines nothing")
            if rotation_unresolved and name in ORIENTATION_SENSITIVE_DETECTORS and entry["candidates"]:
                p.add(where, f"{name} examines nothing under {ROTATION_UNRESOLVED}")
    if not looked and (marks or undecided):
        p.add(path, "a page the pass did not look at holds no mark and no undecided entry")


def validate(doc: Any) -> List[str]:
    """Every problem of a marks/1 document, as `path: message` lines; `[]` when it is valid."""
    p = _Problems()
    if not isinstance(doc, dict):
        p.add("$", f"a marks/1 document is an object, got {type(doc).__name__}")
        return p.items
    try:
        if json.loads(canonical_bytes(doc)) != doc:
            p.add("$", "is not plain JSON: it does not survive its canonical bytes unchanged "
                       "(a tuple, or a non-string key)")
    except (TypeError, ValueError) as exc:
        p.add("$", f"has no canonical JSON form: {exc}")
    _keys(p, "$", doc, TOP_KEYS)
    ctx = _check_header(p, doc)

    pages = doc.get("pages")
    if not isinstance(pages, list) or not pages:
        p.add("pages", "must be a non-empty list")
        return p.items
    if ctx is None:
        p.add("pages", "not checked: the header is not readable")
        return p.items
    mark_ids: set = set()
    for i, page in enumerate(pages):
        _check_page(p, f"pages[{i}]", page, ctx, mark_ids)
    numbers = [page.get("page") for page in pages if isinstance(page, dict)]
    if len(numbers) == len(pages) and all(_is_int(n) for n in numbers):
        if any(a >= b for a, b in zip(numbers, numbers[1:])):
            p.add("pages", "must be in ascending page order, each page once")
        if all(isinstance(page.get("marks"), list) and isinstance(page.get("refusals"), list) for page in pages):
            expected = document_status(pages)
            if doc.get("status") != expected:
                p.add("status", f"{doc.get('status')!r}; the pages give {expected!r}")
    return p.items

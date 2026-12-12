"""
Reader of a perceived document: Docling JSON with its perception manifest and sidecars.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-07

A scanned page has no text layer to read, so a perception stage reads it first and
leaves a derivative: Docling's JSON, a manifest that binds it to the scan's bytes, and
two optional second readings (`reading2/1`, `marks/1`). This reader turns that set into
records, as every other reader turns its format into records. It parses with `json` and
never loads Docling or docling-core: a loader that clamps or migrates on load would hand
over a box or a label other than the one the file holds.

WP-SCAN G2, slice A. It holds the geometry: the one conversion every box-valued field goes
through, into the leaf convention ruled at G1 (bottom-left origin, y up, points, quantized,
never clamped); the page marks' fields; the loading of a perceived set with its whole-document
refusals (draft §3.1); the closed key table of the Docling JSON, generated from the pinned
docling-core; the bridge from the perception manifest; the traversal and the records of text,
key-value, form, field, table and picture items; the page records, with their facts and the
item fact `osd_region` (draft §3.7, INTERFACES GC45); the second reading's words, as
`reading2_word` records (draft §3.11; GC45 P3); the page marks, as `page_mark` records (draft
§3.8; INTERFACES GC47); the `perception_meta` record (GC49); and the reader's entry, `DoclingJsonAdapter`, which the kernel's route
constructs (INTERFACES GC15, GC42). "Workspace run R<n>" cites a G2 measurement kept in the workspace (`base/WP_SCAN/G2_prep/S2_docling_roundtrip/`), not in the
repository.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from ..analyzers.contract import COVERAGE_TAU
from ..model import DocumentLocator, LocatorError, PerceivedLocator, PerceptionLocator
from .contract import FIGURE_FACTS, Adapter, Mastaba

#: The leaf convention (G1 ruling, option A): Docling's name and value.
LEAF_ORIGIN = "BOTTOMLEFT"
COORD_ORIGINS = ("BOTTOMLEFT", "TOPLEFT")

#: Tolerance of the frame check, in pt. Defined by the perception stage; replaced by its
#: import once that module lands (the value is not re-derived here).
FRAME_TOL_PT = 0.01

Box = tuple[float, float, float, float]


class GeometryError(ValueError):
    """A box that cannot be converted: unknown origin, bad frame, wrong shape."""


def quantize(value: float, q: float) -> float:
    """`value` on the grid of step `q`: q·round(value/q), written without float residue."""
    if not (isinstance(q, float) and math.isfinite(q) and q > 0):
        raise GeometryError(f"quantum must be a positive finite float, got {q!r}")
    digits = max(0, -math.floor(math.log10(q)))
    return round(round(value / q) * q, digits) + 0.0   # + 0.0 turns -0.0 into 0.0


def scale_px(box: Sequence[float], frame: Mapping[str, object]) -> Box:
    """A TOPLEFT pixel box in points, scaled per axis by the frame it was read in (no dpi)."""
    try:
        sx = float(frame["width_pt"]) / float(frame["width_px"])
        sy = float(frame["height_pt"]) / float(frame["height_px"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise GeometryError(f"frame cannot scale pixels: {exc}") from None
    left, top, right, bottom = _four(box)
    return (left * sx, top * sy, right * sx, bottom * sy)


def to_leaf_box(box: Sequence[float], coord_origin_in: str, height: float, q: float,
                target: str = LEAF_ORIGIN) -> Box:
    """One box in the leaf convention.

    `height` is the height of the frame the box was written in: Docling's page size for
    its own TOPLEFT boxes, the perception stage's per-page `height_pt` for the sidecars.
    Only the origin changes; nothing is rotated, mirrored or clamped. Quantized last.
    """
    if coord_origin_in not in COORD_ORIGINS or target not in COORD_ORIGINS:
        raise GeometryError(f"unknown coordinate origin {coord_origin_in!r} -> {target!r}")
    left, top, right, bottom = _four(box)
    if coord_origin_in != target:
        top, bottom = height - top, height - bottom
    return (quantize(left, q), quantize(top, q), quantize(right, q), quantize(bottom, q))


def to_leaf_point(x: float, y: float, coord_origin_in: str, height: float, q: float,
                  target: str = LEAF_ORIGIN) -> tuple[float, float]:
    """One polygon vertex, by the same rule as a box."""
    if coord_origin_in not in COORD_ORIGINS or target not in COORD_ORIGINS:
        raise GeometryError(f"unknown coordinate origin {coord_origin_in!r} -> {target!r}")
    if coord_origin_in != target:
        y = height - y
    return (quantize(float(x), q), quantize(float(y), q))


def to_leaf_segment(segment: Sequence[float], coord_origin_in: str, height: float, q: float,
                    target: str = LEAF_ORIGIN) -> Box:
    """A segment `[x1, y1, x2, y2]`: both endpoints by the vertex rule, order kept (GC19)."""
    x1, y1, x2, y2 = _four(segment)
    return (*to_leaf_point(x1, y1, coord_origin_in, height, q, target),
            *to_leaf_point(x2, y2, coord_origin_in, height, q, target))


# --- page marks (marks/1, FREEZE_S3 §1; GC15 v1.0.6, GC19 v1.0.7) --------------------------

#: The sidecars write their frame origin in their own words (marks/1 `pages[].frame.origin`).
SIDECAR_ORIGINS = {"top-left": "TOPLEFT", "bottom-left": "BOTTOMLEFT"}

#: Every mark's fields (FREEZE_S3 :15), in S3's order.
MARK_FIELDS = ("mark_id", "kind", "bbox", "polygon", "angle_deg", "layer", "colour",
               "contrast_dL", "extent", "bordered", "text", "text_source", "text_engine",
               "text_conf", "detector", "detector_version", "rule", "confidence", "signals")

#: The fields a kind adds, in FREEZE_S3 :16's order. `stamp` and `signature_zone` add none.
MARK_FIELDS_BY_KIND = {
    "checkbox": ("state", "fill_inner", "fill_box"),
    "strike_through": ("segment", "ink_above", "ink_below"),
    "redaction_box": ("solidity_oriented", "knockout_holes"),
    "page_counter": ("n", "N", "pattern", "band", "raw"),
    "stamp": (),
    "signature_zone": (),
}

#: A mark's coordinate fields: `bbox` goes to the leaf; the other two become facts, converted.
#: `signals` carry no coordinates (S3, GC19), `angle_deg` is measured on the page (verbatim).
MARK_COORDINATE_FIELDS = ("bbox", "polygon", "segment")

#: The closed fact set of a `page_mark` record: the union over kinds, `bbox` excepted (GC15).
PAGE_MARK_FACTS = tuple(f for f in MARK_FIELDS if f != "bbox") + tuple(
    f for kind in MARK_FIELDS_BY_KIND for f in MARK_FIELDS_BY_KIND[kind])


def mark_fields(kind: str) -> tuple[str, ...]:
    """The fields a mark of `kind` declares: the common ones, then its kind's own."""
    if kind not in MARK_FIELDS_BY_KIND:
        # The input check maps a value outside the closed vocabulary to its refusal before
        # this point; reaching here with one is a programming error.
        raise ValueError(f"not a marks/1 mark kind: {kind!r}")
    return MARK_FIELDS + MARK_FIELDS_BY_KIND[kind]


def undeclared_mark_fields(mark: Mapping[str, object]) -> tuple[str, ...]:
    """The keys of `mark` that its kind does not declare, sorted (`perception-unknown-field`).

    The check is per kind: a `state` on a stamp is undeclared, though `state` is in the union.
    """
    return tuple(sorted(set(mark) - set(mark_fields(str(mark.get("kind"))))))


#: GC22 (INTERFACES v1.0.9): the only fields that may be null. The four text fields are null
#: together, and always null on a redaction or a signature; `N` may be null on a page counter.
MARK_TEXT_FIELDS = ("text", "text_source", "text_engine", "text_conf")
MARK_NULLABLE = ("bordered",) + MARK_TEXT_FIELDS
MARK_NULLABLE_BY_KIND = {"page_counter": ("N",)}
MARK_TEXTLESS_KINDS = ("redaction_box", "signature_zone")
#: GC22: closed vocabularies of a mark's values (FREEZE_S3 :11, :16, :36).
MARK_VOCABULARY = {"layer": ("light", "colour", "dark"), "text_source": ("layer-crop", "band"),
                   "band": ("head", "foot"), "state": ("selected", "unselected")}
COLOUR_KEYS = ("mean_rgb", "mean_lab", "chroma")


def check_mark(mark: Mapping[str, Any], page: int | None) -> None:
    """Refuse a mark that marks/1 does not allow (GC15, GC22); `signals` stay unchecked.

    An undeclared key is `perception-unknown-field`; a missing field, a null where none is
    allowed, or a value outside a closed vocabulary is `perception-schema-unsupported`.
    Whether the rule and its confidence agree is the producer's invariant (P-S3.2), not read here.
    """
    def refuse(reason: str, name: str, value: Any) -> None:
        raise PerceptionRefused(reason, input="marks", page=page, field=name, declared=value)

    kind = mark.get("kind")
    if kind not in MARK_FIELDS_BY_KIND:
        refuse("perception-schema-unsupported", "kind", kind)
    for name in undeclared_mark_fields(mark):
        refuse("perception-unknown-field", name, mark[name])
    declared = mark_fields(str(kind))
    for name in declared:
        if name not in mark:
            refuse("perception-schema-unsupported", name, None)
    nullable = MARK_NULLABLE + MARK_NULLABLE_BY_KIND.get(str(kind), ())
    for name in declared:
        if mark[name] is None and name not in nullable:
            refuse("perception-schema-unsupported", name, None)
    nulls = [mark[name] is None for name in MARK_TEXT_FIELDS]
    if any(nulls) and not all(nulls):
        name = MARK_TEXT_FIELDS[nulls.index(True)]
        refuse("perception-schema-unsupported", name, None)
    if kind in MARK_TEXTLESS_KINDS and not all(nulls):
        refuse("perception-schema-unsupported", "text", mark["text"])
    for name, allowed in MARK_VOCABULARY.items():
        if name in mark and mark[name] is not None and mark[name] not in allowed:
            refuse("perception-schema-unsupported", name, mark[name])
    colour = mark["colour"]
    if not isinstance(colour, Mapping):
        refuse("perception-schema-unsupported", "colour", colour)
    for name in sorted(set(colour) - set(COLOUR_KEYS)):
        refuse("perception-unknown-field", f"colour.{name}", colour[name])
    for name in COLOUR_KEYS:
        if name not in colour:
            refuse("perception-schema-unsupported", f"colour.{name}", None)


#: A mark's id: S3's recipe, a SHA-256 hex (S3 v0.7.2 §2.1), which the reader checks for form only,
#: since recomputing it needs the raster's `pixel_sha256` (S3's validator does; INTERFACES GC47 QM2).
MARK_ID = re.compile(r"[0-9a-f]{64}")


def check_mark_values(mark: Mapping[str, Any], page: int | None, frame_origin: str) -> None:
    """The values of a mark the reader computes on, after `check_mark` (INTERFACES GC47 QM2, QM3):
    `mark_id` a 64-hex str, which the leaf carries; `bbox` four finite numbers, left ≤ right and
    ordered for the page's declared origin (top ≤ bottom in a top-left frame, bottom ≤ top in a
    bottom-left one; GC29 (3)); `polygon` four [x, y] pairs of finite numbers (FREEZE_S3 :15);
    a strike's `segment` four finite numbers; `confidence` a finite number strictly between 0 and
    1, which the builder makes the node's (GC48 P8: an inferred node may not hold 1.0, and no node
    holds 0, `model.py:701-715`). Otherwise `perception-schema-unsupported` {input: marks, page,
    field, declared}, so that no unnamed `GeometryError`, `LocatorError` or `ValueError` reaches
    the caller. The page's `frame.origin` has passed `check_sidecar_frames`."""
    checks = [("mark_id", isinstance(mark["mark_id"], str) and bool(MARK_ID.fullmatch(mark["mark_id"]))),
              ("bbox", _sidecar_box(mark["bbox"], frame_origin)), ("polygon", _sidecar_polygon(mark["polygon"])),
              ("confidence", _number(mark["confidence"]) and 0 < mark["confidence"] < 1)]
    if "segment" in mark:
        checks.append(("segment", _four_numbers(mark["segment"])))
    for name, ok in checks:
        if not ok:
            raise PerceptionRefused("perception-schema-unsupported", input="marks", page=page, field=name,
                                    declared=mark[name])


def _four_numbers(value: object) -> bool:
    return isinstance(value, list) and len(value) == 4 and all(_number(v) for v in value)


def _sidecar_box(box: object, frame_origin: str) -> bool:
    """A sidecar box the reader can convert: four finite numbers, left ≤ right, and ordered for the
    page's declared origin (top ≤ bottom in a top-left frame, bottom ≤ top in a bottom-left one)."""
    down = SIDECAR_ORIGINS[frame_origin] == "TOPLEFT"
    return (_four_numbers(box) and box[0] <= box[2]                                  # type: ignore[index]
            and (box[1] <= box[3] if down else box[3] <= box[1]))                     # type: ignore[index]


def _sidecar_polygon(polygon: object) -> bool:
    """Four [x, y] pairs of finite numbers (FREEZE_S3 :15)."""
    return isinstance(polygon, list) and len(polygon) == 4 and all(
        isinstance(p, list) and len(p) == 2 and all(_number(v) for v in p) for p in polygon)


#: An `undecided[]` entry of a marks/1 page (S3 v0.6 §2.2; GC31 (1)): exactly these eight fields,
#: none omitted, none null but `kind`, which is always null.
UNDECIDED_FIELDS = ("kind", "reason", "detector", "detector_version", "bbox", "polygon", "layer", "signals")
#: The closed values of an entry: the four candidate-level reasons (page-level ones go to
#: `refusals[]`), the six `examined` detectors, and a mark's layers. `signals` stays open.
UNDECIDED_VOCABULARY = {
    "reason": ("mark-kind-undecided", "checkbox-state-undecided", "line-role-undecided", "counter-unparsed"),
    "detector": ("stamp", "checkbox", "line", "redaction", "signature", "counter"),
    "layer": MARK_VOCABULARY["layer"],
}


def check_undecided(entry: Mapping[str, Any], page: int | None, index: int) -> None:
    """Refuse an `undecided[]` entry that S3 v0.6 §2.2 does not allow, as `check_mark` refuses a
    mark (GC31 (1); N20): an undeclared key is `perception-unknown-field`; a missing field, a
    non-null `kind`, another null, or a value outside a closed set is `perception-schema-unsupported`.
    `field` is the entry's path, `undecided[<index>].<name>`."""
    def refuse(reason: str, name: str, value: Any) -> None:
        raise PerceptionRefused(reason, input="marks", page=page, field=f"undecided[{index}]{name}",
                                declared=value)

    if not isinstance(entry, Mapping):
        refuse("perception-schema-unsupported", "", entry)
    for name in sorted(set(entry) - set(UNDECIDED_FIELDS)):
        refuse("perception-unknown-field", f".{name}", entry[name])
    for name in UNDECIDED_FIELDS:
        if name not in entry:
            refuse("perception-schema-unsupported", f".{name}", None)
    if entry["kind"] is not None:
        refuse("perception-schema-unsupported", ".kind", entry["kind"])
    for name in UNDECIDED_FIELDS[1:]:
        if entry[name] is None:
            refuse("perception-schema-unsupported", f".{name}", None)
    for name, allowed in UNDECIDED_VOCABULARY.items():
        if entry[name] not in allowed:
            refuse("perception-schema-unsupported", f".{name}", entry[name])


def check_undecided_values(entry: Mapping[str, Any], page: int | None, index: int, frame_origin: str) -> None:
    """The values of an `undecided[]` entry that `undecided_parts` converts, after `check_undecided`,
    as `check_mark_values` checks a mark's (INTERFACES GC47 M5, extended by Coord at v1.0.95): `bbox`
    four finite numbers ordered for the page's declared origin, left ≤ right; `polygon` four [x, y]
    pairs of finite numbers. Otherwise `perception-schema-unsupported` {input: marks, page, field:
    `undecided[<index>].bbox` or `.polygon`, declared}."""
    for name, ok in (("bbox", _sidecar_box(entry["bbox"], frame_origin)), ("polygon", _sidecar_polygon(entry["polygon"]))):
        if not ok:
            raise PerceptionRefused("perception-schema-unsupported", input="marks", page=page,
                                    field=f"undecided[{index}].{name}", declared=entry[name])


def undecided_parts(entry: Mapping[str, object], frame_origin: str, height_pt: float,
                    q: float) -> dict[str, object]:
    """One `undecided[]` entry as the page fact `page_marks` carries it (GC31 (2), N17 option (a)):
    `bbox` and `polygon` converted exactly as a mark's (y flipped with S1's `height_pt`, then
    quantized, vertex order kept); every other field verbatim. The entry has passed
    `check_undecided`; the page's `frame` stays verbatim beside it."""
    if frame_origin not in SIDECAR_ORIGINS:
        raise GeometryError(f"unknown sidecar frame origin {frame_origin!r}")
    origin = SIDECAR_ORIGINS[frame_origin]
    out: dict[str, object] = {}
    for name in UNDECIDED_FIELDS:
        value = entry[name]
        if name == "bbox":
            value = list(to_leaf_box(value, origin, height_pt, q))  # type: ignore[arg-type]
        elif name == "polygon":
            value = [list(to_leaf_point(x, y, origin, height_pt, q)) for x, y in value]  # type: ignore[union-attr]
        out[name] = value
    return out


def page_mark_parts(mark: Mapping[str, object], frame_origin: str, height_pt: float,
                    q: float) -> tuple[Box, dict[str, object]]:
    """The leaf box and the facts of one `page_mark` record.

    `frame_origin` is the sidecar page's declared `frame.origin`, `height_pt` the perception
    stage's per-page height (the frame check has already held them against its manifest).
    The box goes to the leaf; `polygon` and `segment` are converted vertex by vertex, order
    kept; every other field is carried verbatim, nested values included. The mark has passed
    `check_mark`, so every field its kind declares is present (GC22).
    """
    if frame_origin not in SIDECAR_ORIGINS:
        raise GeometryError(f"unknown sidecar frame origin {frame_origin!r}")
    origin = SIDECAR_ORIGINS[frame_origin]
    leaf = to_leaf_box(mark["bbox"], origin, height_pt, q)  # type: ignore[arg-type]
    facts: dict[str, object] = {}
    for name in mark_fields(str(mark["kind"])):
        if name == "bbox":
            continue
        value = mark[name]
        if name == "polygon":
            value = [list(to_leaf_point(x, y, origin, height_pt, q)) for x, y in value]  # type: ignore[union-attr]
        elif name == "segment":
            value = list(to_leaf_segment(value, origin, height_pt, q))  # type: ignore[arg-type]
        facts[name] = value
    return leaf, facts


def is_leaf_box(box: Box) -> bool:
    """The leaf check: finite, top ≥ bottom (y up) and right ≥ left."""
    left, top, right, bottom = box
    return all(math.isfinite(v) for v in box) and top >= bottom and right >= left


def _four(box: Sequence[float]) -> Box:
    if len(box) != 4:
        raise GeometryError(f"a box has four coordinates, got {len(box)}")
    try:
        values = tuple(float(v) for v in box)
    except (TypeError, ValueError) as exc:
        raise GeometryError(f"box coordinates must be numbers: {exc}") from None
    return values  # type: ignore[return-value]


# --- loading a perceived set and its whole-document refusals (draft §3.1, FREEZE_S2 §2) --------

REFUSALS = ("perception-absent", "perception-schema-unsupported", "perception-unknown-field",
            "perception-hash-mismatch", "perception-frame-mismatch")

MANIFEST_SCHEMA = "perception-manifest/1"
#: The manifest's sections the reader reads keys from: each must be an object (INTERFACES GC42 (c)).
MANIFEST_SECTIONS = ("source", "engine", "ocr")
DOCLING_SCHEMA = ("DoclingDocument", "1.11.0")
SIDECAR_SCHEMA = {"reading2": "reading2/1", "marks": "marks/1"}
#: Each artefact file is named by the SHA-256 of its own bytes plus its role's suffix (FREEZE_S1 §1).
#: The pre-oriented copy Docling read is a PDF (S1's `perceive/runner.py` `_write`): hashed, never
#: parsed (INTERFACES GC41 (10), QB2).
ARTEFACT_SUFFIX = {"docling": ".json", "confidence": ".confidence.json",
                   "reading2": ".reading2.json", "marks": ".marks.json", "preoriented": ".pdf"}
#: The raster each sidecar was read from (FREEZE_S1 §1 `rasters[]`; FREEZE_S3 :11).
SIDECAR_RASTER = {"reading2": "display-l", "marks": "display-rgb"}
REGION_FRAME = {"origin": "top-left", "unit": "pt", "frame": "docling-page (displayed)"}
#: The closed values of a sidecar page's frame (FREEZE_S1 §1 reading2/1; FREEZE_S3 :11 marks/1).
SIDECAR_FRAME_VOCABULARY = {"reading2": {"origin": ("top-left",), "unit": ("px",)},
                            "marks": {"origin": tuple(SIDECAR_ORIGINS), "unit": ("pt",)}}


class PerceptionRefused(Exception):
    """A whole-document refusal: one of the five named reasons, with its signals. No partial records."""

    def __init__(self, reason: str, **signals: Any) -> None:
        if reason not in REFUSALS:
            raise ValueError(f"not a reader refusal: {reason!r}")
        super().__init__(reason, signals)
        self.reason, self.signals = reason, signals


@dataclass(frozen=True)
class PerceivedSet:
    """What the reader reads for one document, checked: the manifest, Docling's JSON, the
    confidence report and the sidecars S1 wrote (None when not `written`), with their hashes."""

    manifest: Mapping[str, Any]
    docling: Mapping[str, Any]
    confidence: Mapping[str, Any]
    reading2: Mapping[str, Any] | None
    marks: Mapping[str, Any] | None
    hashes: Mapping[str, str] = field(default_factory=dict)   # role -> sha256 ("" when not written)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_perceived_set(manifest_path: Path | str | None, source_sha256: str) -> PerceivedSet:
    """Read and check one perceived set; raise `PerceptionRefused` on the first failure.

    `manifest_path` is S1's manifest for the scan (None or missing: no manifest);
    `source_sha256` is the SHA-256 of the scan's bytes, from the kernel. The checks, in order:
    the derivative exists (`perception-absent`), the manifest's `source`, `engine` and `ocr` are
    objects, the source and every written artefact match their hashes (the pre-oriented copy
    included), `pre_oriented` is a bool that is true exactly when that copy is written, the
    schemas are the pinned ones, every key of the Docling JSON is one the
    pinned schema declares, the manifest lists every page once (each entry an object with an
    int `page`), every page entry holds exactly its placed keys, with a status Docling's pages
    agree with (`check_page_entries`), every page of every sidecar has S1's frame, and every
    mark and every undecided candidate is one marks/1 allows.
    """
    path = Path(manifest_path) if manifest_path is not None else None
    if path is None or not path.is_file():
        raise PerceptionRefused("perception-absent", upstream="no-manifest")
    manifest = _json(path.read_bytes())
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise PerceptionRefused("perception-schema-unsupported", input="manifest",
                                field="schema", declared=manifest.get("schema"), expected=MANIFEST_SCHEMA)
    refusal = manifest.get("refusal") or {}
    if manifest.get("status") == "refused" or refusal:
        raise PerceptionRefused("perception-absent", upstream=refusal.get("reason") or manifest.get("status"))
    for name in MANIFEST_SECTIONS:
        if not isinstance(manifest.get(name), Mapping):
            raise PerceptionRefused("perception-schema-unsupported", input="manifest", field=name)
    declared_source = manifest["source"].get("sha256")
    if declared_source != source_sha256:
        raise PerceptionRefused("perception-hash-mismatch", input="source", field="sha256",
                                declared=declared_source, expected=source_sha256)
    store = path.parent.parent
    written = {a["role"]: a for a in manifest.get("artefacts", ()) if a.get("status") == "written"}
    for role in ("docling", "confidence"):
        if role not in written:
            raise PerceptionRefused("perception-absent", upstream=manifest.get("status"))
    for role in ("reading2", "marks"):
        check_sidecar_entry(manifest, role)
    texts: dict[str, Any] = {}
    for role, entry in written.items():
        if role not in ARTEFACT_SUFFIX:
            continue                                  # rasters: records only, never read here
        file = store / f"{entry.get('sha256')}{ARTEFACT_SUFFIX[role]}"
        if not file.is_file():
            raise PerceptionRefused("perception-absent", upstream=manifest.get("status"))
        data = file.read_bytes()
        found = sha256_hex(data)
        if found != entry.get("sha256"):
            raise PerceptionRefused("perception-hash-mismatch", input=role, field="sha256",
                                    declared=entry.get("sha256"), expected=found)
        if role != "preoriented":
            texts[role] = _json(data)
    # GC41 (10), QB3, QB4: S1's own invariant (`perceive/manifest.py`); a manifest written before
    # pre-orientation has no `pre_oriented`, which reads as false.
    pre_oriented = manifest.get("pre_oriented", False)
    if type(pre_oriented) is not bool or pre_oriented != ("preoriented" in written):
        raise PerceptionRefused("perception-schema-unsupported", input="manifest", field="pre_oriented",
                                declared=manifest.get("pre_oriented"))
    docling = texts["docling"]
    pin = (docling.get("schema_name"), docling.get("version"))
    if pin != DOCLING_SCHEMA or written["docling"].get("schema") != "/".join(DOCLING_SCHEMA):
        raise PerceptionRefused("perception-schema-unsupported", input="docling", field="schema",
                                declared="/".join(str(v) for v in pin), expected="/".join(DOCLING_SCHEMA))
    check_docling_keys(docling)
    listed = manifest.get("pages")
    if not isinstance(listed, list):
        raise PerceptionRefused("perception-schema-unsupported", input="manifest", field="pages", declared=listed)
    for index, entry in enumerate(listed):
        if not (isinstance(entry, Mapping) and _int(entry.get("page"))):
            raise PerceptionRefused("perception-schema-unsupported", input="manifest", field=f"pages[{index}].page",
                                    declared=entry.get("page") if isinstance(entry, Mapping) else entry)
    pages = {p["page"]: p for p in listed}
    check_page_count(manifest, docling, pages)
    check_page_entries(manifest, docling, pages)
    for role in ("reading2", "marks"):
        sidecar = texts.get(role)
        if sidecar is None:
            continue
        if sidecar.get("schema") != SIDECAR_SCHEMA[role] or written[role].get("schema") != SIDECAR_SCHEMA[role]:
            raise PerceptionRefused("perception-schema-unsupported", input=role, field="schema",
                                    declared=sidecar.get("schema"), expected=SIDECAR_SCHEMA[role])
        if sidecar.get("source_sha256") != source_sha256:
            raise PerceptionRefused("perception-hash-mismatch", input=role, field="source_sha256",
                                    declared=sidecar.get("source_sha256"), expected=source_sha256)
        if role == "reading2":
            check_reading2_meta(sidecar)
        check_sidecar_frames(role, sidecar, pages)
    if texts.get("reading2") is not None:
        for entry in texts["reading2"]["pages"]:
            check_reading2_page(entry, int(entry["page"]))
    if texts.get("marks") is not None:
        seen: set[str] = set()                        # GC47 QM2: one leaf identity per mark
        for entry in texts["marks"]["pages"]:
            for mark in entry.get("marks", ()):
                check_mark(mark, int(entry["page"]))
                check_mark_values(mark, int(entry["page"]), entry["frame"]["origin"])
                if mark["mark_id"] in seen:
                    raise PerceptionRefused("perception-schema-unsupported", input="marks",
                                            page=int(entry["page"]), field="mark_id", declared=mark["mark_id"])
                seen.add(mark["mark_id"])
            for index, candidate in enumerate(entry.get("undecided", ())):
                check_undecided(candidate, int(entry["page"]), index)
                check_undecided_values(candidate, int(entry["page"]), index, entry["frame"]["origin"])
    for number, page in pages.items():
        frame = (page.get("osd") or {}).get("region_frame")
        if frame != REGION_FRAME:
            raise PerceptionRefused("perception-frame-mismatch", input="osd", page=number,
                                    field="region_frame", declared=frame, expected=REGION_FRAME)
    hashes = {role: (written[role]["sha256"] if role in written else "") for role in ARTEFACT_SUFFIX}
    return PerceivedSet(manifest=manifest, docling=docling, confidence=texts["confidence"],
                        reading2=texts.get("reading2"), marks=texts.get("marks"), hashes=hashes)


def perception_bridge(pset: PerceivedSet, q: float, artifact_retained: bool) -> PerceptionLocator:
    """The bridge of a checked perceived set: one per document, first in every chain (draft §2.2;
    FREEZE_S2 :9, :76, K10.1–K10.4; its sources are FREEZE_S1 :107).

    From S1's manifest, verbatim: `source.input_format`, `source.sha256`, `pre_oriented` (false
    when a manifest written before pre-orientation lacks it), `engine.name` and `.version`,
    `components`, `models`, `ocr.engine`, `.version` and `.langs`, `options_sha256`, `threads`
    and `device`. From the artefacts `load_perceived_set` checked: `derived_sha256` is the Docling
    JSON's hash, and `marks_sha256`, `reading2_sha256` and `preoriented_sha256` are the sidecars'
    and the pre-oriented copy's hashes, or "" when the manifest says the artefact was not written
    (FREEZE_S2 :9, F9; INTERFACES GC41 (10)). `schema` is the
    pin the JSON was checked against. From the reader: `quantum` = `q`. From the kernel:
    `artifact_retained`.

    Nothing is filled in or reordered. A manifest field the locator refuses refuses the document,
    `perception-schema-unsupported` {`input`: "manifest", `field`: the bridge field} (INTERFACES
    GC42 Q1): the first manifest field `LocatorError` names, in the locator's check order, or
    "bridge" if its message names none. A refused value of the caller's own (`quantum`,
    `artifact_retained`) is no fault of the manifest: its `LocatorError` (K10.1) is raised as is.
    """
    manifest = pset.manifest
    source, engine, ocr = (manifest.get(name) or {} for name in ("source", "engine", "ocr"))
    try:
        return PerceptionLocator(
            input_format=source.get("input_format"), schema="/".join(DOCLING_SCHEMA),
            source_sha256=source.get("sha256"), derived_sha256=pset.hashes.get("docling"),
            marks_sha256=pset.hashes.get("marks", ""), reading2_sha256=pset.hashes.get("reading2", ""),
            pre_oriented=manifest.get("pre_oriented", False), preoriented_sha256=pset.hashes.get("preoriented", ""),
            engine=engine.get("name"), engine_version=engine.get("version"),
            components=manifest.get("components"), models=manifest.get("models"),
            ocr_engine=ocr.get("engine"), ocr_version=ocr.get("version"), ocr_langs=ocr.get("langs"),
            options_sha256=manifest.get("options_sha256"), threads=manifest.get("threads"),
            device=manifest.get("device"), quantum=q, artifact_retained=artifact_retained)
    except LocatorError as error:
        named = refused_bridge_fields(error)
        if named and not set(named) & set(MANIFEST_BRIDGE_FIELDS):
            raise
        field_name = next((name for name in named if name in MANIFEST_BRIDGE_FIELDS), "bridge")
        raise PerceptionRefused("perception-schema-unsupported", input="manifest", field=field_name) from None


#: The bridge's fields read from S1's manifest (FREEZE_S1 :107), in the locator's check order.
#: The others are the reader's (`output_format`, `schema`, the checked hashes, `quantum`,
#: `rule`) or the kernel's (`artifact_retained`).
MANIFEST_BRIDGE_FIELDS = ("input_format", "source_sha256", "pre_oriented", "engine", "engine_version",
                          "components", "models", "ocr_engine", "ocr_version", "ocr_langs", "options_sha256",
                          "threads", "device")
_LOCATOR_REFUSAL = "invalid perception provenance: "


def refused_bridge_fields(error: LocatorError) -> tuple[str, ...]:
    """The fields a bridge's `LocatorError` names, in its order; () if it names none."""
    text = str(error)
    if not text.startswith(_LOCATOR_REFUSAL):
        return ()
    return tuple(name.strip() for name in text[len(_LOCATOR_REFUSAL):].split(",") if name.strip())


#: The per-artefact status of a sidecar and the reasons each non-written status takes (INTERFACES
#: F9, §5.2; S1 `perceive/runner.py`). A written entry has no `reason`.
ARTEFACT_STATUSES = {"written": (), "failed": ("library-error", "invalid-output"),
                     "not-run": ("disabled", "component-missing")}


def check_sidecar_entry(manifest: Mapping[str, Any], role: str) -> Mapping[str, Any]:
    """The manifest's entry for the `reading2` or `marks` sidecar, checked (INTERFACES GC49 T7,
    QS12): present, since S1 lists both in every manifest it does not refuse; `status` one of F9's
    three; `reason` one of that status's, and absent when `written`. Otherwise
    `perception-schema-unsupported` {input: manifest, field `artefacts[role=<role>]`, `.status` or
    `.reason`, declared}. `.detail` is S1's and not read."""
    at = f"artefacts[role={role}]"
    entries = [a for a in manifest.get("artefacts", ()) if isinstance(a, Mapping) and a.get("role") == role]
    if not entries:
        raise PerceptionRefused("perception-schema-unsupported", input="manifest", field=at)
    entry = entries[-1]
    status = entry.get("status")
    if status not in ARTEFACT_STATUSES:
        raise PerceptionRefused("perception-schema-unsupported", input="manifest", field=f"{at}.status",
                                declared=status)
    reasons = ARTEFACT_STATUSES[status]
    if (entry.get("reason") not in reasons) if reasons else ("reason" in entry):
        raise PerceptionRefused("perception-schema-unsupported", input="manifest", field=f"{at}.reason",
                                declared=entry.get("reason"))
    return entry


def check_reading2_meta(sidecar: Mapping[str, Any]) -> None:
    """The reading2/1 values `tree.meta.perception.reading2` carries (FREEZE_S2 :37, X3; INTERFACES
    GC49 T6, T7), read from the sidecar's top level: `engine` and `engine_version` non-empty str,
    `psm` an int ≥ 0, `langs` a non-empty list of non-empty str, `raster.raster_dpi` an int > 0.
    Otherwise `perception-schema-unsupported` {input: reading2, field, declared}."""
    raster = sidecar.get("raster")
    dpi = raster.get("raster_dpi") if isinstance(raster, Mapping) else None
    langs = sidecar.get("langs")
    checks = (("engine", isinstance(sidecar.get("engine"), str) and sidecar.get("engine") != ""),
              ("engine_version", isinstance(sidecar.get("engine_version"), str) and sidecar.get("engine_version") != ""),
              ("psm", _int(sidecar.get("psm")) and sidecar.get("psm") >= 0),
              ("langs", isinstance(langs, list) and bool(langs) and all(isinstance(v, str) and v for v in langs)),
              ("raster", isinstance(raster, Mapping)),
              ("raster.raster_dpi", _int(dpi) and dpi > 0))
    for name, ok in checks:
        if not ok:
            declared = dpi if name == "raster.raster_dpi" else sidecar.get(name)
            raise PerceptionRefused("perception-schema-unsupported", input="reading2", field=name, declared=declared)


#: The facts of the `perception_meta` record, in order (GC49 T6).
PERCEPTION_META_FACTS = ("marks", "reading2")


def perception_meta_record(pset: PerceivedSet) -> Mastaba:
    """The one `perception_meta` record (INTERFACES GC49 T6, QS9, QS11), last in the stream, which
    the builder's docling plan attaches into `tree.meta.perception` beside the bridge: `marks` =
    {`status`, `reason`} from S1's marks entry (`reason` None when `written`), and `reading2` =
    {`engine`, `engine_version`, `raster_dpi`, `psm`, `langs`} from the reading2/1 sidecar's top
    level, absent when reading2/1 is not written (as GC45 Q1 rules for the page fact; the bridge's
    `reading2_sha256` "" says so too). Its locator is the root's leaf."""
    entry = check_sidecar_entry(pset.manifest, "marks")
    facts: dict[str, Any] = {"marks": {"status": entry["status"], "reason": entry.get("reason")}}
    if pset.reading2 is not None:
        r2 = pset.reading2
        facts["reading2"] = {"engine": r2["engine"], "engine_version": r2["engine_version"],
                             "raster_dpi": r2["raster"]["raster_dpi"], "psm": r2["psm"], "langs": list(r2["langs"])}
    return Mastaba(kind="perception_meta", locator=DocumentLocator(), facts=facts)


def check_sidecar_frames(role: str, sidecar: Mapping[str, Any], pages: Mapping[int, Mapping[str, Any]]) -> None:
    """R-4 (F6): every page of the sidecar, against S1's page entry and the raster it was read from.

    Sizes in pt within `FRAME_TOL_PT`; `rotation_applied`, `width_px`, `height_px` and
    `raster_dpi` exactly. One entry per manifest page, no more, no fewer.
    """
    numbers = [int(p["page"]) for p in sidecar.get("pages", ())]
    if sorted(numbers) != sorted(pages) or len(set(numbers)) != len(numbers):
        raise PerceptionRefused("perception-frame-mismatch", input=role, page=None, field="pages",
                                declared=numbers, expected=sorted(pages))
    for entry in sidecar["pages"]:
        number = int(entry["page"])
        page, frame = pages[number], entry.get("frame") or {}
        for name, allowed in SIDECAR_FRAME_VOCABULARY[role].items():     # GC22: closed values
            if frame.get(name) not in allowed:
                raise PerceptionRefused("perception-schema-unsupported", input=role, page=number,
                                        field=f"frame.{name}", declared=frame.get(name))
        raster = next((r for r in page.get("rasters", ()) if r.get("role") == SIDECAR_RASTER[role]), {})
        checks = [(name, frame.get(name), page.get(name), "pt") for name in ("width_pt", "height_pt")]
        checks += [("rotation_applied", frame.get("rotation_applied"), page.get("rotation_applied"), "exact")]
        checks += [(name, frame.get(name), raster.get(name), "exact")
                   for name in ("width_px", "height_px", "raster_dpi")]
        for name, declared, expected, rule in checks:
            if rule == "pt":
                ok = (isinstance(declared, (int, float)) and isinstance(expected, (int, float))
                      and abs(declared - expected) <= FRAME_TOL_PT)
            else:
                ok = declared == expected and declared is not None
            if not ok:
                raise PerceptionRefused("perception-frame-mismatch", input=role, page=number,
                                        field=name, declared=declared, expected=expected)


#: A reading2/1 page's statuses (FREEZE_S1 §1; GC27 (g)): only a `read` page has words.
READING2_STATUSES = ("read", "refused", "failed")
#: A reading2/1 word, as S1 writes it from Tesseract's TSV (`perceive/reading2.py`), in
#: FREEZE_S2 :32's order; the facts of a `reading2_word` record, its `bbox` converted.
READING2_WORD_FACTS = ("block", "par", "line", "word", "text", "conf", "bbox")


def check_reading2_page(entry: Mapping[str, Any], number: int) -> None:
    """One reading2/1 page entry, as S1 writes it, before any word becomes a record.

    `status` is one of `READING2_STATUSES`; the frame's `width_px` and `height_px` are ints > 0,
    which `scale_px` divides by; `words` is a list, empty unless the page is `read`. Each word has
    exactly the keys of `READING2_WORD_FACTS`: ints `block`, `par`, `line`, `word` (never bool), a
    str `text`, a finite `conf`, and a `bbox` of four finite numbers, top-left px, left ≤ right and
    top ≤ bottom (GC29 (3)). A missing field is `perception-schema-unsupported` {input: reading2,
    page, field}; a bad value adds `declared`; a key the word does not have is
    `perception-unknown-field` (GC45 Q4 (ii)'s rule for S1's page entry, applied to its words).
    """
    def refuse(field: str, *value: object) -> PerceptionRefused:
        extra = {"declared": value[0]} if value else {}
        return PerceptionRefused("perception-schema-unsupported", input="reading2", page=number,
                                 field=field, **extra)
    for name in ("status", "words"):
        if name not in entry:
            raise refuse(name)
    if entry["status"] not in READING2_STATUSES:
        raise refuse("status", entry["status"])
    frame = entry.get("frame") or {}
    for name in ("width_px", "height_px"):
        if not (_int(frame.get(name)) and frame[name] > 0):
            raise refuse(f"frame.{name}", frame.get(name))
    words = entry["words"]
    if not isinstance(words, list):
        raise refuse("words", words)
    if words and entry["status"] != "read":
        raise PerceptionRefused("perception-schema-unsupported", input="reading2", page=number,
                                field="words", declared=len(words), expected=0)
    for index, word in enumerate(words):
        at = f"words[{index}]"
        if not isinstance(word, Mapping):
            raise refuse(at, word)
        for key in word:
            if key not in READING2_WORD_FACTS:
                raise PerceptionRefused("perception-unknown-field", input="reading2", page=number,
                                        field=f"{at}.{key}", declared=word[key])
        for name in READING2_WORD_FACTS:
            if name not in word:
                raise refuse(f"{at}.{name}")
        box = word["bbox"]
        checks = (*((name, _int(word[name])) for name in ("block", "par", "line", "word")),
                  ("text", isinstance(word["text"], str)), ("conf", _number(word["conf"])),
                  ("bbox", isinstance(box, list) and len(box) == 4 and all(_number(v) for v in box)
                   and box[0] <= box[2] and box[1] <= box[3]))
        for name, ok in checks:
            if not ok:
                raise refuse(f"{at}.{name}", word[name])


def check_page_count(manifest: Mapping[str, Any], docling: Mapping[str, Any],
                     pages: Mapping[int, Mapping[str, Any]]) -> None:
    """The manifest lists every page of the file once; Docling's pages are among them.

    A page the manifest lists and the JSON lacks is not a refusal by itself: S1 marks it
    `not-perceived` (`check_page_entries` holds the two to agree), and it becomes a page
    record with that status and a counted `page-not-perceived` (draft §3.7; INTERFACES GC45).
    """
    in_file = (manifest.get("source") or {}).get("pages_in_file")
    listed = [int(p["page"]) for p in manifest.get("pages", ())]
    if listed != list(range(1, len(listed) + 1)) or len(listed) != in_file:
        raise PerceptionRefused("perception-frame-mismatch", input="manifest", page=None,
                                field="pages", declared=len(listed), expected=in_file)
    extra = sorted(int(n) for n in (docling.get("pages") or {}) if int(n) not in pages)
    if extra:
        raise PerceptionRefused("perception-frame-mismatch", input="docling", page=extra[0],
                                field="pages", declared=sorted(int(n) for n in docling["pages"]),
                                expected=sorted(pages))


#: The keys of S1's page entry, each placed (INTERFACES §5.2; GC45 Q4): carried, checked or
#: dropped, in the order S1 writes them (`ragix_kernels/perceive/runner.py` at `4b5571a`).
PAGE_ENTRY_KEYS = ("page", "status", "page_box", "page_box_rect", "mediabox", "rotate", "rotation_applied",
                   "width_pt", "height_pt", "size_pt", "rasters", "osd", "orientation",
                   "orientation_agreement", "ocr_region_failed", "confidence")
#: The keys pre-orientation adds to every page entry, present exactly when the manifest's core
#: has `pre_oriented` (GC41 (10); GC45 Q4, S1's (a)), with S1's values (`perceive/preorient.py`).
PREORIENT_PAGE_KEYS = ("pre_rotation", "word_order_rotation", "word_order_check")
PREORIENT_VALUES = {"pre_rotation": (0, 90, 180, 270),
                    "word_order_rotation": (0, 90, 180, 270, None),
                    "word_order_check": ("agree", "disagree", "unavailable", None)}
#: The closed values of the page entry's keys the reader reads itself: the status (FREEZE_S1 :82),
#: and the two every leaf on the page copies (FREEZE_S1 :45-46). An OSD call's status is
#: `perceive/manifest.py`'s `OSD_CALL_STATUSES`.
PAGE_VALUES = {"status": ("perceived", "not-perceived"), "page_box": ("crop", "media"),
               "rotation_applied": (0, 90, 180, 270)}
OSD_CALL_STATUSES = ("ok", "failed")


def _one_of(value: object, allowed: Sequence[object]) -> bool:
    """`value` is one of `allowed` by type as well as value: `True` is not 1, `90.0` is not 90."""
    return any(value is a if a is None else (type(value) is type(a) and value == a) for a in allowed)


def check_page_entries(manifest: Mapping[str, Any], docling: Mapping[str, Any],
                       pages: Mapping[int, Mapping[str, Any]]) -> None:
    """S1's page entries, closed and consistent with Docling's pages (INTERFACES GC45 Q2, Q4).

    Each entry holds `PAGE_ENTRY_KEYS`, plus `PREORIENT_PAGE_KEYS` exactly when the core has
    `pre_oriented`: a key outside that set is `perception-unknown-field`, a key of the set that is
    missing or a value outside its vocabulary is `perception-schema-unsupported` {input: manifest,
    field: `pages.<n>.<key>`}, as `check_mark` reads marks/1 (the values checked are those the
    reader reads itself, `PAGE_VALUES`, and the pre-orientation keys'). `status` is `perceived` exactly when
    Docling's `pages` holds the page; a disagreement either way is `perception-frame-mismatch`
    {input: docling, field: pages}. A page not perceived has no OSD call (GC30 (j)), since no
    Docling page height could convert its boxes; one that has calls is `perception-frame-mismatch`
    {input: osd, field: calls}. Each call has an int `region`, a box of four finite numbers in
    top-left order (l ≤ r, t ≤ b; zero width or height kept, as GC29 (3)) and an `ok` or `failed`
    `status`; anything else is `perception-schema-unsupported` with the call's path.
    """
    keys = PAGE_ENTRY_KEYS + (PREORIENT_PAGE_KEYS if "pre_oriented" in manifest else ())
    held = docling.get("pages") or {}
    for number, page in pages.items():
        at = f"pages.{number}"
        for key in page:
            if key not in keys:
                raise PerceptionRefused("perception-unknown-field", input="manifest", field=f"{at}.{key}",
                                        declared=page[key])
        for key in keys:
            if key not in page:
                raise PerceptionRefused("perception-schema-unsupported", input="manifest", field=f"{at}.{key}")
        for key, allowed in (*PAGE_VALUES.items(), *PREORIENT_VALUES.items()):
            if key in page and not _one_of(page[key], allowed):
                raise PerceptionRefused("perception-schema-unsupported", input="manifest", field=f"{at}.{key}",
                                        declared=page[key])
        status = page["status"]
        if (status == "perceived") != (str(number) in held):
            raise PerceptionRefused("perception-frame-mismatch", input="docling", field="pages", page=number,
                                    declared=status)
        calls = page["osd"].get("calls") if isinstance(page["osd"], Mapping) else None
        if not isinstance(calls, list):
            raise PerceptionRefused("perception-schema-unsupported", input="manifest", field=f"{at}.osd.calls",
                                    declared=calls)
        if status == "not-perceived" and calls:
            raise PerceptionRefused("perception-frame-mismatch", input="osd", page=number, field="calls",
                                    declared=len(calls), expected=0)
        for index, call in enumerate(calls):
            check_osd_call(call, f"{at}.osd.calls[{index}]")


def check_osd_call(call: object, at: str) -> None:
    """One OSD call of S1's page entry, as `osd_block` writes it (`perceive/manifest.py`)."""
    if not isinstance(call, Mapping):
        raise PerceptionRefused("perception-schema-unsupported", input="manifest", field=at, declared=call)
    box = call.get("box")
    checks = (("region", _int(call.get("region"))),
              ("box", isinstance(box, list) and len(box) == 4 and all(_number(v) for v in box)
               and box[0] <= box[2] and box[1] <= box[3]),
              ("status", call.get("status") in OSD_CALL_STATUSES))
    for name, ok in checks:
        if not ok:
            raise PerceptionRefused("perception-schema-unsupported", input="manifest", field=f"{at}.{name}",
                                    declared=call.get(name))


def _json(data: bytes) -> Any:
    """Parse with `json` (D1). The confidence report's bare `NaN` is accepted (Python's default)."""
    return json.loads(data.decode("utf-8"))


# --- the closed keys of the Docling JSON (draft §3.1 `perception-unknown-field`; GC21) ----------

#: The pinned schema's key sets, generated from docling-core's own validation schema and never
#: edited by hand: `tests/saqqara/docling_keys.py` writes it, and its `--check` (or the K10 test
#: that calls it, when docling-core is importable) compares this literal with the pinned docling-core. Per model: (extra, required keys, keys,
#: {key: spec}, {label or kind: allowed values}); extra is forbid, ignore (pydantic's default) or
#: open (the `meta` models, keys left out); spec = Model | [S] list | {S} object | S|T union |
#: @prop:value=Model,... (a union told apart by `prop`), with a trailing ? where null is allowed.
#: A key absent from the spec map holds a plain value. Models reached only through an open model
#: are left out.
# docling-core 2.107.1, schema version 1.11.0; generated by tests/saqqara/docling_keys.py
DOCLING_KEYS_SOURCE = {'BaseMeta': ('open', '', '', {}, {}),
 'BoundingBox': ('ignore', 'b l r t', 'b coord_origin l r t', {}, {}),
 'ChartBar': ('ignore', 'label values', 'label values', {}, {}),
 'ChartLine': ('ignore', 'label values', 'label values', {}, {}),
 'ChartPoint': ('ignore', 'value', 'value', {}, {}),
 'ChartSlice': ('ignore', 'label value', 'label value', {}, {}),
 'ChartStackedBar': ('ignore', 'label values', 'label values', {}, {}),
 'CodeItem': ('forbid',
              'orig self_ref text',
              'captions children code_language comments content_layer footnotes formatting '
              'hyperlink image label meta orig parent prov references self_ref source text',
              {'captions': '[RefItem]',
               'children': '[RefItem]',
               'comments': '[FineRef]',
               'footnotes': '[RefItem]',
               'formatting': 'Formatting?',
               'image': 'ImageRef?',
               'meta': 'FloatingMeta?',
               'parent': 'RefItem?',
               'prov': '[ProvenanceItem]',
               'references': '[RefItem]',
               'source': '[@kind:track=TrackSource]'},
              {'label': 'code'}),
 'DescriptionAnnotation': ('ignore',
                           'provenance text',
                           'kind provenance text',
                           {},
                           {'kind': 'description'}),
 'DoclingDocument': ('ignore',
                     'name',
                     'body field_items field_regions form_items furniture groups key_value_items '
                     'name origin pages pictures schema_name tables texts version',
                     {'body': 'GroupItem',
                      'field_items': '[FieldItem]',
                      'field_regions': '[FieldRegionItem]',
                      'form_items': '[FormItem]',
                      'furniture': 'GroupItem',
                      'groups': '[ListGroup|InlineGroup|GroupItem]',
                      'key_value_items': '[KeyValueItem]',
                      'origin': 'DocumentOrigin?',
                      'pages': '{PageItem}',
                      'pictures': '[PictureItem]',
                      'tables': '[TableItem]',
                      'texts': '[TitleItem|SectionHeaderItem|ListItem|CodeItem|FormulaItem|FieldHeadingItem|FieldValueItem|TextItem]'},
                     {}),
 'DocumentOrigin': ('ignore',
                    'binary_hash filename mimetype',
                    'binary_hash filename mimetype uri',
                    {},
                    {}),
 'FieldHeadingItem': ('forbid',
                      'orig self_ref text',
                      'children comments content_layer formatting hyperlink label level meta orig '
                      'parent prov self_ref source text',
                      {'children': '[RefItem]',
                       'comments': '[FineRef]',
                       'formatting': 'Formatting?',
                       'meta': 'BaseMeta?',
                       'parent': 'RefItem?',
                       'prov': '[ProvenanceItem]',
                       'source': '[@kind:track=TrackSource]'},
                      {'label': 'field_heading'}),
 'FieldItem': ('forbid',
               'self_ref',
               'children comments content_layer label meta parent prov self_ref source',
               {'children': '[RefItem]',
                'comments': '[FineRef]',
                'meta': 'BaseMeta?',
                'parent': 'RefItem?',
                'prov': '[ProvenanceItem]',
                'source': '[@kind:track=TrackSource]'},
               {'label': 'field_item'}),
 'FieldRegionItem': ('forbid',
                     'self_ref',
                     'children comments content_layer label meta parent prov self_ref source',
                     {'children': '[RefItem]',
                      'comments': '[FineRef]',
                      'meta': 'BaseMeta?',
                      'parent': 'RefItem?',
                      'prov': '[ProvenanceItem]',
                      'source': '[@kind:track=TrackSource]'},
                     {'label': 'field_region'}),
 'FieldValueItem': ('forbid',
                    'orig self_ref text',
                    'children comments content_layer formatting hyperlink kind label meta orig '
                    'parent prov self_ref source text',
                    {'children': '[RefItem]',
                     'comments': '[FineRef]',
                     'formatting': 'Formatting?',
                     'meta': 'BaseMeta?',
                     'parent': 'RefItem?',
                     'prov': '[ProvenanceItem]',
                     'source': '[@kind:track=TrackSource]'},
                    {'label': 'field_value', 'kind': 'read_only fillable'}),
 'FineRef': ('ignore', '$ref', '$ref range', {}, {}),
 'FloatingMeta': ('open', '', '', {}, {}),
 'FormItem': ('forbid',
              'graph self_ref',
              'captions children comments content_layer footnotes graph image label meta parent '
              'prov references self_ref source',
              {'captions': '[RefItem]',
               'children': '[RefItem]',
               'comments': '[FineRef]',
               'footnotes': '[RefItem]',
               'graph': 'GraphData',
               'image': 'ImageRef?',
               'meta': 'FloatingMeta?',
               'parent': 'RefItem?',
               'prov': '[ProvenanceItem]',
               'references': '[RefItem]',
               'source': '[@kind:track=TrackSource]'},
              {'label': 'form'}),
 'Formatting': ('ignore', '', 'bold italic script strikethrough underline', {}, {}),
 'FormulaItem': ('forbid',
                 'orig self_ref text',
                 'children comments content_layer formatting hyperlink label meta orig parent prov '
                 'self_ref source text',
                 {'children': '[RefItem]',
                  'comments': '[FineRef]',
                  'formatting': 'Formatting?',
                  'meta': 'BaseMeta?',
                  'parent': 'RefItem?',
                  'prov': '[ProvenanceItem]',
                  'source': '[@kind:track=TrackSource]'},
                 {'label': 'formula'}),
 'GraphCell': ('ignore',
               'cell_id label orig text',
               'cell_id item_ref label orig prov text',
               {'item_ref': 'RefItem?', 'prov': 'ProvenanceItem?'},
               {'label': 'unspecified key value checkbox'}),
 'GraphData': ('ignore', '', 'cells links', {'cells': '[GraphCell]', 'links': '[GraphLink]'}, {}),
 'GraphLink': ('ignore',
               'label source_cell_id target_cell_id',
               'label source_cell_id target_cell_id',
               {},
               {'label': 'unspecified to_value to_key to_parent to_child'}),
 'GroupItem': ('forbid',
               'self_ref',
               'children content_layer label meta name parent self_ref',
               {'children': '[RefItem]', 'meta': 'BaseMeta?', 'parent': 'RefItem?'},
               {'label': 'unspecified list ordered_list chapter section sheet slide form_area '
                         'key_value_area comment_section inline picture_area'}),
 'ImageRef': ('ignore', 'dpi mimetype size uri', 'dpi mimetype size uri', {'size': 'Size'}, {}),
 'InlineGroup': ('forbid',
                 'self_ref',
                 'children content_layer label meta name parent self_ref',
                 {'children': '[RefItem]', 'meta': 'BaseMeta?', 'parent': 'RefItem?'},
                 {'label': 'inline'}),
 'KeyValueItem': ('forbid',
                  'graph self_ref',
                  'captions children comments content_layer footnotes graph image label meta '
                  'parent prov references self_ref source',
                  {'captions': '[RefItem]',
                   'children': '[RefItem]',
                   'comments': '[FineRef]',
                   'footnotes': '[RefItem]',
                   'graph': 'GraphData',
                   'image': 'ImageRef?',
                   'meta': 'FloatingMeta?',
                   'parent': 'RefItem?',
                   'prov': '[ProvenanceItem]',
                   'references': '[RefItem]',
                   'source': '[@kind:track=TrackSource]'},
                  {'label': 'key_value_region'}),
 'ListGroup': ('forbid',
               'self_ref',
               'children content_layer label meta name parent self_ref',
               {'children': '[RefItem]', 'meta': 'BaseMeta?', 'parent': 'RefItem?'},
               {'label': 'list'}),
 'ListItem': ('forbid',
              'orig self_ref text',
              'children comments content_layer enumerated formatting hyperlink label marker meta '
              'orig parent prov self_ref source text',
              {'children': '[RefItem]',
               'comments': '[FineRef]',
               'formatting': 'Formatting?',
               'meta': 'BaseMeta?',
               'parent': 'RefItem?',
               'prov': '[ProvenanceItem]',
               'source': '[@kind:track=TrackSource]'},
              {'label': 'list_item'}),
 'MiscAnnotation': ('ignore', 'content', 'content kind', {}, {'kind': 'misc'}),
 'PageItem': ('ignore',
              'page_no size',
              'image page_no size',
              {'image': 'ImageRef?', 'size': 'Size'},
              {}),
 'PictureBarChartData': ('ignore',
                         'bars title x_axis_label y_axis_label',
                         'bars kind title x_axis_label y_axis_label',
                         {'bars': '[ChartBar]'},
                         {'kind': 'bar_chart_data'}),
 'PictureClassificationClass': ('ignore', 'class_name confidence', 'class_name confidence', {}, {}),
 'PictureClassificationData': ('ignore',
                               'predicted_classes provenance',
                               'kind predicted_classes provenance',
                               {'predicted_classes': '[PictureClassificationClass]'},
                               {'kind': 'classification'}),
 'PictureItem': ('forbid',
                 'self_ref',
                 'annotations captions children comments content_layer footnotes image label meta '
                 'parent prov references self_ref source',
                 {'annotations': '[@kind:bar_chart_data=PictureBarChartData,classification=PictureClassificationData,description=DescriptionAnnotation,line_chart_data=PictureLineChartData,misc=MiscAnnotation,molecule_data=PictureMoleculeData,pie_chart_data=PicturePieChartData,scatter_chart_data=PictureScatterChartData,stacked_bar_chart_data=PictureStackedBarChartData,tabular_chart_data=PictureTabularChartData]',
                  'captions': '[RefItem]',
                  'children': '[RefItem]',
                  'comments': '[FineRef]',
                  'footnotes': '[RefItem]',
                  'image': 'ImageRef?',
                  'meta': 'PictureMeta?',
                  'parent': 'RefItem?',
                  'prov': '[ProvenanceItem]',
                  'references': '[RefItem]',
                  'source': '[@kind:track=TrackSource]'},
                 {'label': 'picture chart'}),
 'PictureLineChartData': ('ignore',
                          'lines title x_axis_label y_axis_label',
                          'kind lines title x_axis_label y_axis_label',
                          {'lines': '[ChartLine]'},
                          {'kind': 'line_chart_data'}),
 'PictureMeta': ('open', '', '', {}, {}),
 'PictureMoleculeData': ('ignore',
                         'class_name confidence provenance segmentation smi',
                         'class_name confidence kind provenance segmentation smi',
                         {},
                         {'kind': 'molecule_data'}),
 'PicturePieChartData': ('ignore',
                         'slices title',
                         'kind slices title',
                         {'slices': '[ChartSlice]'},
                         {'kind': 'pie_chart_data'}),
 'PictureScatterChartData': ('ignore',
                             'points title x_axis_label y_axis_label',
                             'kind points title x_axis_label y_axis_label',
                             {'points': '[ChartPoint]'},
                             {'kind': 'scatter_chart_data'}),
 'PictureStackedBarChartData': ('ignore',
                                'stacked_bars title x_axis_label y_axis_label',
                                'kind stacked_bars title x_axis_label y_axis_label',
                                {'stacked_bars': '[ChartStackedBar]'},
                                {'kind': 'stacked_bar_chart_data'}),
 'PictureTabularChartData': ('ignore',
                             'chart_data title',
                             'chart_data kind title',
                             {'chart_data': 'TableData'},
                             {'kind': 'tabular_chart_data'}),
 'ProvenanceItem': ('ignore',
                    'bbox charspan page_no',
                    'bbox charspan page_no',
                    {'bbox': 'BoundingBox'},
                    {}),
 'RefItem': ('ignore', '$ref', '$ref', {}, {}),
 'RichTableCell': ('ignore',
                   'end_col_offset_idx end_row_offset_idx ref start_col_offset_idx '
                   'start_row_offset_idx text',
                   'bbox col_span column_header end_col_offset_idx end_row_offset_idx fillable ref '
                   'row_header row_section row_span start_col_offset_idx start_row_offset_idx text',
                   {'bbox': 'BoundingBox?', 'ref': 'RefItem'},
                   {}),
 'SectionHeaderItem': ('forbid',
                       'orig self_ref text',
                       'children comments content_layer formatting hyperlink label level meta orig '
                       'parent prov self_ref source text',
                       {'children': '[RefItem]',
                        'comments': '[FineRef]',
                        'formatting': 'Formatting?',
                        'meta': 'BaseMeta?',
                        'parent': 'RefItem?',
                        'prov': '[ProvenanceItem]',
                        'source': '[@kind:track=TrackSource]'},
                       {'label': 'section_header'}),
 'Size': ('ignore', '', 'height width', {}, {}),
 'TableCell': ('ignore',
               'end_col_offset_idx end_row_offset_idx start_col_offset_idx start_row_offset_idx '
               'text',
               'bbox col_span column_header end_col_offset_idx end_row_offset_idx fillable '
               'row_header row_section row_span start_col_offset_idx start_row_offset_idx text',
               {'bbox': 'BoundingBox?'},
               {}),
 'TableData': ('ignore',
               '',
               'num_cols num_rows orientation table_cells grid',
               {'table_cells': '[RichTableCell|TableCell]', 'grid': '[[TableCell]]'},
               {}),
 'TableItem': ('forbid',
               'data self_ref',
               'annotations captions children comments content_layer data footnotes image label '
               'meta parent prov references self_ref source',
               {'annotations': '[@kind:description=DescriptionAnnotation,misc=MiscAnnotation]',
                'captions': '[RefItem]',
                'children': '[RefItem]',
                'comments': '[FineRef]',
                'data': 'TableData',
                'footnotes': '[RefItem]',
                'image': 'ImageRef?',
                'meta': 'FloatingMeta?',
                'parent': 'RefItem?',
                'prov': '[ProvenanceItem]',
                'references': '[RefItem]',
                'source': '[@kind:track=TrackSource]'},
               {'label': 'document_index table'}),
 'TextItem': ('forbid',
              'label orig self_ref text',
              'children comments content_layer formatting hyperlink label meta orig parent prov '
              'self_ref source text',
              {'children': '[RefItem]',
               'comments': '[FineRef]',
               'formatting': 'Formatting?',
               'meta': 'BaseMeta?',
               'parent': 'RefItem?',
               'prov': '[ProvenanceItem]',
               'source': '[@kind:track=TrackSource]'},
              {'label': 'caption checkbox_selected checkbox_unselected footnote page_footer '
                        'page_header paragraph reference text empty_value field_key field_hint '
                        'marker handwritten_text'}),
 'TitleItem': ('forbid',
               'orig self_ref text',
               'children comments content_layer formatting hyperlink label meta orig parent prov '
               'self_ref source text',
               {'children': '[RefItem]',
                'comments': '[FineRef]',
                'formatting': 'Formatting?',
                'meta': 'BaseMeta?',
                'parent': 'RefItem?',
                'prov': '[ProvenanceItem]',
                'source': '[@kind:track=TrackSource]'},
               {'label': 'title'}),
 'TrackSource': ('ignore',
                 'end_time start_time',
                 'end_time identifier kind start_time voice',
                 {},
                 {'kind': 'track'})}
#: End of the generated table.

DOCLING_ROOT = "DoclingDocument"


def _spec_at(text: str, i: int) -> tuple[Any, int]:
    parts = []
    while True:
        part, i = _atom_at(text, i)
        parts.append(part)
        if i < len(text) and text[i] == "|":
            i += 1
            continue
        return (parts[0] if len(parts) == 1 else {"u": parts}), i


def _atom_at(text: str, i: int) -> tuple[Any, int]:
    if i < len(text) and text[i] in "[{":
        close = "]" if text[i] == "[" else "}"
        inner, j = _spec_at(text, i + 1)
        if j >= len(text) or text[j] != close:
            raise ValueError(f"unclosed {text[i]!r} in spec {text!r}")
        return ({"l": inner} if close == "]" else {"d": inner}), j + 1
    if i < len(text) and text[i] == "@":
        end = i + 1
        while end < len(text) and text[end] not in "]}|":
            end += 1
        prop, pairs = text[i + 1:end].split(":", 1)
        return {"by": prop, "map": dict(pair.split("=", 1) for pair in pairs.split(","))}, end
    j = i
    while j < len(text) and (text[j].isalnum() or text[j] == "_"):
        j += 1
    if j == i:
        raise ValueError(f"no model name at {i} in spec {text!r}")
    return {"m": text[i:j]}, j


def parse_spec(text: str) -> Any:
    """One spec of `DOCLING_KEYS_SOURCE` as a structure: {"m": model}, {"l": spec} (list),
    {"d": spec} (object), {"u": [spec, ...]} (union), {"by": prop, "map": {value: model}}."""
    spec, end = _spec_at(text, 0)
    if end != len(text):
        raise ValueError(f"trailing text at {end} in spec {text!r}")
    return spec


def _model(extra: str, required: str, keys: str, links: Mapping[str, str],
           match: Mapping[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {"extra": extra, "required": required.split(),
                           "keys": {k: parse_spec(links[k].removesuffix("?")) if k in links else "v"
                                    for k in keys.split()}}
    if match:
        out["match"] = {k: v.split() for k, v in match.items()}
    nullable = sorted(k for k, text in links.items() if text.endswith("?"))
    if nullable:
        out["nullable"] = nullable
    return out


#: `DOCLING_KEYS_SOURCE` parsed: {model: {"extra", "required", "keys": {key: spec}, "match"?,
#: "nullable"?}}, spec "v" for a plain value. The generator's `--check` compares it with its own
#: table.
DOCLING_KEYS: dict[str, dict[str, Any]] = {name: _model(*row) for name, row in DOCLING_KEYS_SOURCE.items()}

#: GC21 (d): the media-track `source` of every item.
_TRACK_SOURCE = {"l": {"by": "kind", "map": {"track": "TrackSource"}}}


def _join(path: str, key: object) -> str:
    return f"{path}.{key}" if path else str(key)


def union_models(spec: Mapping[str, Any]) -> list[str]:
    """The models a model, union or discriminated spec can resolve to, in the schema's order."""
    if "m" in spec:
        return [spec["m"]]
    if "by" in spec:
        return list(spec["map"].values())
    return [name for part in spec["u"] for name in union_models(part)]


def resolve_model(value: Mapping[str, Any], spec: Mapping[str, Any]) -> str:
    """The model that reads `value` where `spec` stands.

    A discriminated union takes its `prop`'s model. Otherwise the candidates are narrowed by
    `label` or `kind` (a label no model allows stays for the label table: `unmapped-label`, GC22),
    then by required keys, and the first whose keys hold all of the value's is taken; if none
    does, the first left, whose check then names the undeclared key.
    """
    if "by" in spec and value.get(spec["by"]) in spec["map"]:
        return spec["map"][value[spec["by"]]]
    names = union_models(spec)
    fit = [n for n in names
           if all(value.get(p) in allowed for p, allowed in DOCLING_KEYS[n].get("match", {}).items())]
    pool = fit or names
    pool = [n for n in pool if set(DOCLING_KEYS[n]["required"]) <= value.keys()] or pool
    return next((n for n in pool if value.keys() <= DOCLING_KEYS[n]["keys"].keys()), pool[0])


def check_docling_keys(document: Mapping[str, Any]) -> None:
    """Check the Docling JSON's keys and shape against the pinned schema, at every level.

    - A key the schema does not declare → `perception-unknown-field`. Every model is closed,
      pydantic's ignoring default included (GC21), down to an open model (the `meta` models),
      where the schema declares no closed set and the check stops.
    - A missing required key, or a value of the wrong JSON kind where the schema declares a
      model, a list or an object of models (null included, unless allowed) →
      `perception-schema-unsupported` (GC24). Scalar values are not read here: each field's own
      rule reads them.
    - A non-empty `source` (a media track) → `perception-schema-unsupported` (GC21 d).

    Signals {input: docling, field: the path, declared: the value, or None if missing}. A
    model's own keys are checked before its values.
    """
    _check_value(document, {"m": DOCLING_ROOT}, "", nullable=False)


def _unsupported(path: str, value: Any) -> PerceptionRefused:
    return PerceptionRefused("perception-schema-unsupported", input="docling", field=path, declared=value)


def _check_value(value: Any, spec: Any, path: str, nullable: bool) -> None:
    if spec == "v":
        return
    if value is None:
        if nullable:
            return
        raise _unsupported(path, value)
    if "l" in spec:
        if not isinstance(value, list):
            raise _unsupported(path, value)
        for index, item in enumerate(value):
            _check_value(item, spec["l"], f"{path}[{index}]", nullable=False)
        return
    if not isinstance(value, Mapping):
        raise _unsupported(path, value)
    if "d" in spec:
        for key, item in value.items():
            _check_value(item, spec["d"], _join(path, key), nullable=False)
        return
    model = DOCLING_KEYS[resolve_model(value, spec)]
    if model["extra"] == "open":
        return
    keys = model["keys"]
    for key, item in value.items():
        if key not in keys:
            raise PerceptionRefused("perception-unknown-field", input="docling", field=_join(path, key),
                                    declared=item)
    for key in model["required"]:
        if key not in value:
            raise _unsupported(_join(path, key), None)
    for key, item in value.items():
        if keys[key] == _TRACK_SOURCE and item:
            raise _unsupported(_join(path, key), item)
        _check_value(item, keys[key], _join(path, key), nullable=key in model.get("nullable", ()))


# --- traversal and reading order (draft §3.2; FREEZE_S2 :42) -------------------------------------

#: The seven item lists other than `groups` (`document.py:332-345`; workspace run R4).
ITEM_LISTS = ("texts", "pictures", "tables", "key_value_items", "form_items", "field_regions", "field_items")
ROOTS = ("body", "furniture")


@dataclass(frozen=True)
class Visit:
    """One item reached from a root, in reading order.

    `group` is {ref, label} of the innermost group on the item's path, None if there is none;
    `groups` the group refs on that path, outermost first. The path runs through items too, so
    the text under a picture under a group is that group's member. `parent` is the ref of the
    nearest item on the path, through groups, None under a root (the `parent` fact, draft §3.4).
    """
    ref: str
    item: Mapping[str, Any]
    root: str
    group: Mapping[str, str] | None
    groups: tuple[str, ...]
    parent: str | None = None


@dataclass
class Traversal:
    """The items in reading order, and what the traversal counted (draft §3.9 skip reasons)."""
    visits: list[Visit] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    #: (skip reason, ref), or (skip reason, ref, signals) when the ref alone does not name what was
    #: counted, as for a graph cell: the containing item's ref, with `cell_id` (GC29 (2)).
    trace: list[tuple] = field(default_factory=list)
    groups_read: int = 0

    def count(self, reason: str, ref: str, /, **signals: Any) -> None:
        """Count `reason` on the item `ref`. Both are positional-only, so that a signal may
        itself be named `ref`, as a table cell's is (GC35 T4)."""
        self.counts[reason] = self.counts.get(reason, 0) + 1
        self.trace.append((reason, ref, signals) if signals else (reason, ref))


def split_ref(ref: object) -> tuple[str, int | None] | None:
    """`#/texts/3` → ("texts", 3); `#/body` → ("body", None); anything else → None."""
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    parts = ref[2:].split("/")
    if len(parts) == 1 and parts[0] in ROOTS:
        return parts[0], None
    if len(parts) == 2 and parts[0] in ITEM_LISTS + ("groups",) and parts[1].isdigit():
        return parts[0], int(parts[1])
    return None


def _ref_path(where: tuple[str, int | None]) -> str:
    return where[0] if where[1] is None else f"{where[0]}[{where[1]}]"


def traverse(document: Mapping[str, Any]) -> Traversal:
    """Walk `body` depth-first through `children`, groups included, then `furniture`.

    Items come out in reading order, each reached once. An item reached from `furniture` is
    read and counted `furniture-root-used`; a group with no children is counted
    `empty-group`; an item of the seven lists never reached is counted `orphan-item`, with
    its ref in the trace.

    A node reached twice (a cycle included), or a `$ref` that names no node or has a bad form,
    makes the tree malformed: `perception-unknown-field` {input: docling, field: the pointer's
    path, declared: the ref} (draft :327; GC26 (a)). A node reached at one position whose
    `self_ref` names another, or whose declared `parent` is not the node it is reached from
    (group, item, `#/body` or `#/furniture`), gives one item two identifiers:
    `perception-schema-unsupported` {input: docling, field: `<path>.self_ref` or
    `<path>.parent`, declared: the value} (GC26 (c), (e)). Groups are checked as items are.
    """
    out = Traversal()
    reached: set[tuple[str, int | None]] = set()
    for root in ROOTS:
        reached.add((root, None))
        stack = [((root, None), None, (), None)]
        while stack:
            where, group, groups, parent = stack.pop()
            node = document[where[0]] if where[1] is None else document[where[0]][where[1]]
            if where[0] == "groups":
                out.groups_read += 1
                ref = f"#/groups/{where[1]}"
                group, groups = {"ref": ref, "label": node.get("label")}, groups + (ref,)
                if not node.get("children"):
                    out.count("empty-group", ref)
            elif where[1] is not None:
                ref = f"#/{where[0]}/{where[1]}"
                out.visits.append(Visit(ref, node, root, group, groups, parent))
                if root == "furniture":
                    out.count("furniture-root-used", ref)
                parent = ref
            pending = []
            for index, pointer in enumerate(node.get("children") or ()):
                ref = pointer.get("$ref") if isinstance(pointer, Mapping) else None
                target = split_ref(ref)
                at = f"{_ref_path(where)}.children[{index}]"
                if target is None or not _exists(document, target):
                    raise PerceptionRefused("perception-unknown-field", input="docling", field=at, declared=ref)
                if target in reached:
                    raise PerceptionRefused("perception-unknown-field", input="docling", field=at, declared=ref)
                reached.add(target)
                _check_identity(document, target, where)
                pending.append((target, group, groups, parent))
            stack.extend(reversed(pending))
    for name in ITEM_LISTS:
        for index in range(len(document.get(name) or ())):
            if (name, index) not in reached:
                out.count("orphan-item", f"#/{name}/{index}")
    return out


def _ref_of(where: tuple[str, int | None]) -> str:
    return f"#/{where[0]}" if where[1] is None else f"#/{where[0]}/{where[1]}"


def _check_identity(document: Mapping[str, Any], target: tuple[str, int], holder: tuple[str, int | None]) -> None:
    node = document[target[0]][target[1]]
    if node.get("self_ref") != _ref_of(target):
        raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                field=f"{_ref_path(target)}.self_ref", declared=node.get("self_ref"))
    parent = node.get("parent")
    declared = parent.get("$ref") if isinstance(parent, Mapping) else parent
    if declared != _ref_of(holder):
        raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                field=f"{_ref_path(target)}.parent", declared=declared)


def _exists(document: Mapping[str, Any], where: tuple[str, int | None]) -> bool:
    if where[1] is None:
        return isinstance(document.get(where[0]), Mapping)
    items = document.get(where[0])
    return isinstance(items, list) and where[1] < len(items) and isinstance(items[where[1]], Mapping)


# --- labels and record kinds (draft §3.3; FREEZE_S2 :27-:35; GC26) ------------------------------

_SAME = ("title", "section_header", "text", "paragraph", "reference", "footnote", "caption", "list_item",
         "code", "formula", "page_header", "page_footer", "handwritten_text", "checkbox_selected",
         "checkbox_unselected", "empty_value", "field_key", "field_hint", "field_heading", "field_value",
         "field_region", "field_item", "key_value_region", "form")

#: Docling label → the reader's record kind: the label verbatim, so the reader says what the
#: derivative says, except `marker` (record `marker_text`: the node kind `marker` is the
#: checkboxes'), `picture`/`chart` (record `picture`) and `table`/`document_index` (record
#: `table`). The plan, not the reader, maps a record kind to a node kind. A label absent here
#: (`grading_scale`, any other) is counted `unmapped-label`, never given a default kind.
RECORD_KIND = {**{label: label for label in _SAME}, "marker": "marker_text",
               "picture": "picture", "chart": "picture", "table": "table", "document_index": "table"}

#: Record kinds not named by an item label: a table cell, a key-value or form graph cell
#: (GC26), a page, a marks/1 mark, a reading2/1 word, the document's `perception_meta`. The
#: builder's docling plan attaches a `reading2_word` to its page's `reading2.words` and the
#: `perception_meta` record into `tree.meta.perception` (GC48 P5, GC49 T6); neither is a node.
OTHER_RECORD_KINDS = ("cell", "graph_cell", "page", "page_mark", "perception_meta", "reading2_word")

#: `GroupLabel` of the pinned schema. Groups are not records: each member carries `group` and
#: `groups` (draft §3.3); a group's `name` and `meta` are ignored (GC21 i, GC22 (1)).
GROUP_LABELS = ("unspecified", "list", "ordered_list", "chapter", "section", "sheet", "slide",
                "form_area", "key_value_area", "comment_section", "inline", "picture_area")


def record_kind(label: object) -> str | None:
    """The record kind of a Docling item label, or None: count `unmapped-label`."""
    return RECORD_KIND.get(label) if isinstance(label, str) else None


#: The labels the models of each item list allow, from the pinned schema. The label table
#: declares an outcome per label and item class (draft §3.3), so an item whose label its own
#: list's models do not allow (a `tables` item labelled `picture`) has none: it is counted
#: `unmapped-label`, as a label no model allows is (GC22 (2)), and never read by another kind's
#: builder. docling-core refuses such an item; the reader counts it.
LIST_LABELS: dict[str, tuple[str, ...]] = {
    name: tuple(label for model in union_models(DOCLING_KEYS["DoclingDocument"]["keys"][name]["l"])
                for label in DOCLING_KEYS[model].get("match", {}).get("label", ()))
    for name in ITEM_LISTS}


def item_label(visit: Visit) -> str | None:
    """The label of the item `visit` reached when its own list's models allow it, else None."""
    where = split_ref(visit.ref)
    label = visit.item.get("label")
    return label if where is not None and label in LIST_LABELS.get(where[0], ()) else None


# --- text records (draft §3.4; FREEZE_S2 :27-:28, K10.10; GC21; GC26; GC29) ----------------------

#: The labels whose items hold text (`orig`): the models TextItem, TitleItem, SectionHeaderItem,
#: ListItem, CodeItem, FormulaItem, FieldHeadingItem and FieldValueItem of the pinned schema.
#: `field_region` and `field_item` hold none; a GraphCell's text is a `graph_cell` record.
TEXT_LABELS = ("title", "section_header", "text", "paragraph", "reference", "footnote", "caption",
               "list_item", "code", "formula", "page_header", "page_footer", "handwritten_text",
               "checkbox_selected", "checkbox_unselected", "marker", "empty_value", "field_key",
               "field_hint", "field_heading", "field_value")

#: The shared text set (FREEZE_S2 :27), with `meta` and `comments` (GC21 a, c). `Node.text` is
#: `orig`; the fact `text` is Docling's `text`, present only when it differs. A fact from an
#: optional key is present only when non-null or non-empty (GC21; GC26 e for `parent`).
TEXT_FACTS = ("label", "content_layer", "parent", "group", "groups", "charspan", "text",
              "formatting", "hyperlink", "meta", "comments")

#: What a label adds (FREEZE_S2 :28-:29; GC21 f: a code item's links live on the item). A title
#: adds no `level`: TitleItem has none.
TEXT_FACTS_BY_LABEL = {"section_header": ("level",), "field_heading": ("level",),
                       "list_item": ("enumerated", "marker"), "field_value": ("kind",),
                       "code": ("code_language", "captions", "references", "footnotes")}

#: The closed fact set of each text record kind (K2.19).
TEXT_FACT_SETS = {RECORD_KIND[label]: TEXT_FACTS + TEXT_FACTS_BY_LABEL.get(label, ())
                  for label in TEXT_LABELS}

#: The keys of a text item that become no fact, and where each goes. Every key of the text
#: models is a fact or listed here.
TEXT_KEYS_USED = {
    "self_ref": "the leaf `self_ref`",
    "prov": "the leaf: one record per entry",
    "orig": "the record text (`Node.text`)",
    "children": "the traversal",
    "parent": "the traversal; the `parent` fact is the nearest item on the path (GC26 e)",
    "source": "a non-empty list refuses the document (GC21 d)",
    "image": "never read into the tree; counted `image-not-retained` (GC21 e)",
}

#: Optional keys copied verbatim when non-null (`hyperlink`, `formatting`, `meta`) or non-empty
#: (the ref lists, `$ref` and `range` as written).
_WHEN_SET = ("formatting", "hyperlink", "meta")
_WHEN_NON_EMPTY = ("comments", "captions", "references", "footnotes", "annotations")


def charspans_tile(spans: Sequence[Sequence[int]], orig: str) -> bool:
    """The charspans tile `orig` (K10.10 as amended by GC29 (1)): in prov order they start at 0,
    end at len(orig), never overlap or go back, and every character between two consecutive
    spans is whitespace. Docling leaves the space that joins two parts out of both (workspace run R7)."""
    position = 0
    for index, (start, end) in enumerate(spans):
        gap = orig[position:start]
        if (index == 0 and start != 0) or start < position or end < start or (gap and not gap.isspace()):
            return False
        position = end
    return position == len(orig)


def _int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def prov_leaf(at: str, prov: Mapping[str, Any], document: Mapping[str, Any],
              q: float) -> tuple[int, Box, bool]:
    """(page, leaf box, outside the page) for the provenance entry at path `at`.

    The box is converted from its own `coord_origin` with Docling's page height and quantized,
    never clamped; `outside` compares it with Docling's page size quantized the same way, the
    frame it is written in, with no further tolerance (count `bbox-outside-page`, the box kept;
    GC29 R3). A `page_no` Docling's `pages` lacks, an origin outside the vocabulary, or a box
    inverted for its origin or with r < l, refuses the document: `perception-schema-unsupported`
    {input: docling, field, declared} (GC29 (3)). A box of zero width or height is kept.
    """
    if not isinstance(prov, Mapping):
        raise PerceptionRefused("perception-schema-unsupported", input="docling", field=at, declared=prov)
    number = prov.get("page_no")
    page = (document.get("pages") or {}).get(str(number)) if _int(number) and number >= 1 else None
    if not isinstance(page, Mapping):
        raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                field=f"{at}.page_no", declared=number)
    leaf, outside = box_leaf(f"{at}.bbox", prov.get("bbox") or {}, number, document, q)
    return number, leaf, outside


def page_size(document: Mapping[str, Any], number: int) -> Mapping[str, Any]:
    """Docling's `size` of page `number`, which its `pages` holds: a width and a height, each a
    finite number > 0, or the document is refused {input: docling, field: `pages.<n>.size.<name>`}.
    No default is filled in (GC29 (3), (4) R2)."""
    size = document["pages"][str(number)].get("size") or {}
    for name in ("width", "height"):
        if not (_number(size.get(name)) and size[name] > 0):
            raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                    field=f"pages.{number}.size.{name}", declared=size.get(name))
    return size


def box_leaf(at: str, box: Mapping[str, Any], number: int, document: Mapping[str, Any],
             q: float) -> tuple[Box, bool]:
    """(leaf box, outside the page) for the Docling box at path `at` on page `number`, which
    Docling's `pages` holds: the checks and the conversion of `prov_leaf`, for a provenance box
    or a table cell's own box (GC35 T7)."""
    origin = box.get("coord_origin")
    if origin not in COORD_ORIGINS:
        raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                field=f"{at}.coord_origin", declared=origin)
    corners = tuple(box.get(k) for k in ("l", "t", "r", "b"))
    if not all(_number(v) for v in corners) or corners[2] < corners[0] or (
            corners[1] < corners[3] if origin == "BOTTOMLEFT" else corners[1] > corners[3]):
        raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                field=at, declared=dict(box))
    size = page_size(document, number)
    leaf = to_leaf_box(corners, origin, size["height"], q)
    width, height = quantize(size["width"], q), quantize(size["height"], q)
    outside = (min(leaf[0], leaf[2]) < 0 or max(leaf[0], leaf[2]) > width
               or min(leaf[1], leaf[3]) < 0 or max(leaf[1], leaf[3]) > height)
    return leaf, outside


def text_records(pset: PerceivedSet, walk: Traversal, q: float) -> list[Mastaba]:
    """The records of every text item `walk` reached, in reading order (draft §3.4).

    One record per `prov` entry, `part` = its index; the text of each is `orig[charspan]`, and
    the whitespace between two parts belongs to no record (GC29 (1)). When the charspans do not
    tile `orig`, the whole text goes on part 0, the other parts carry none, and
    `charspan-not-tiling` is counted. An item without `prov` gives no record and is
    counted `item-without-provenance`; an empty `orig` is kept and counted `empty-text`; a code
    item's `image` is counted `image-not-retained`; a box outside its page is kept and counted
    `bbox-outside-page`. Counts and refs go to `walk`. `q` is the bridge's quantum.
    """
    frames = _frames(pset)
    records: list[Mastaba] = []
    for visit in walk.visits:
        if item_label(visit) in TEXT_LABELS:
            records += text_item_records(visit, pset.docling, frames, walk, q)
    return records


def _frames(pset: PerceivedSet) -> dict[int, Mapping[str, Any]]:
    """S1's page entries by page number: where a leaf's `page_box` and `rotation_applied` come from."""
    return {int(p["page"]): p for p in pset.manifest.get("pages", ())}


def _leaf(visit: Visit, part: int, number: int, box: Box, frames: Mapping[int, Mapping[str, Any]],
          cell_id: int | None = None, row: int | None = None, col: int | None = None) -> PerceivedLocator:
    frame = frames[number]
    return PerceivedLocator(page=number, bbox=box, self_ref=visit.ref, part=part, cell_id=cell_id,
                            row=row, col=col,
                            coord_origin=LEAF_ORIGIN, page_box=frame.get("page_box"),
                            rotation_applied=frame.get("rotation_applied"))


def text_item_records(visit: Visit, document: Mapping[str, Any], frames: Mapping[int, Mapping[str, Any]],
                      walk: Traversal, q: float) -> list[Mastaba]:
    """The records of the text item `visit` reached (see `text_records`)."""
    item = visit.item
    label = item.get("label")
    path = _ref_path(split_ref(visit.ref))
    prov = item.get("prov") or []
    orig = item.get("orig")
    if not isinstance(orig, str):
        raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                field=f"{path}.orig", declared=orig)
    if label == "code" and item.get("image") is not None:
        walk.count("image-not-retained", visit.ref)
    if not prov:
        walk.count("item-without-provenance", visit.ref)
        return []
    if orig == "":
        walk.count("empty-text", visit.ref)
    spans = []
    for index, entry in enumerate(prov):
        span = entry.get("charspan") if isinstance(entry, Mapping) else None
        if not (isinstance(span, list) and len(span) == 2 and all(_int(v) for v in span)):
            raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                    field=f"{path}.prov[{index}].charspan", declared=span)
        spans.append(span)
    tiles = charspans_tile(spans, orig)
    if not tiles:
        walk.count("charspan-not-tiling", visit.ref)
    facts = _item_facts(item, visit, label)
    records: list[Mastaba] = []
    for index, entry in enumerate(prov):
        number, box, outside = prov_leaf(f"{path}.prov[{index}]", entry, document, q)
        if outside:
            walk.count("bbox-outside-page", visit.ref)
        text = orig[spans[index][0]:spans[index][1]] if tiles else (orig if index == 0 else None)
        records.append(Mastaba(kind=RECORD_KIND[label], locator=_leaf(visit, index, number, box, frames),
                               text=text, facts={**facts, "charspan": list(spans[index])}))
    return records


def _item_facts(item: Mapping[str, Any], visit: Visit, label: str) -> dict[str, Any]:
    """The facts every part of an item shares: what its kind's set declares and the item holds
    (GC29 R2). A text item's `charspan` is set per part; a graph item adds `links`."""
    facts: dict[str, Any] = {"label": label}
    if "content_layer" in item:
        facts["content_layer"] = item["content_layer"]
    if visit.parent is not None:
        facts["parent"] = visit.parent
    if visit.group is not None:
        facts["group"] = dict(visit.group)
        facts["groups"] = list(visit.groups)
    if "text" in item and item["text"] != item.get("orig"):
        facts["text"] = item["text"]
    for name in _WHEN_SET:
        if item.get(name) is not None:
            facts[name] = item[name]
    for name in _WHEN_NON_EMPTY:
        if item.get(name):
            facts[name] = item[name]
    for name in TEXT_FACTS_BY_LABEL.get(label, ()):
        if name not in _WHEN_NON_EMPTY and name in item:
            facts[name] = item[name]
    if label in GRAPH_LABELS and (item.get("graph") or {}).get("links"):
        facts["links"] = item["graph"]["links"]
    return facts


# --- graph cells of key-value and form items (draft §3.3; GC21 h; GC26; GC29 (2)) ---------------

#: The items whose `graph` holds cells.
GRAPH_LABELS = ("key_value_region", "form")

#: A `graph_cell` record's facts (GC29 (2)): what a GraphCell holds, with `parent` = the containing
#: item. It has no `content_layer`, `meta` or `comments` key, so none is a fact. The leaf carries
#: the item's `self_ref` and the cell's `cell_id`, the key the item's `links` use.
GRAPH_CELL_FACTS = ("label", "parent", "charspan", "text", "item_ref")

#: The keys of a GraphCell that become no fact, and where each goes.
GRAPH_CELL_KEYS_USED = {
    "cell_id": "the leaf `cell_id`",
    "prov": "the leaf; one optional entry, so `part` is 0",
    "orig": "the record text (`Node.text`)",
}


def graph_cell_records(pset: PerceivedSet, walk: Traversal, q: float) -> list[Mastaba]:
    """The `graph_cell` records of every key-value and form item `walk` reached, in reading
    order, each item's cells in the order of its `graph.cells` (GC29 (2))."""
    frames = _frames(pset)
    records: list[Mastaba] = []
    for visit in walk.visits:
        if item_label(visit) in GRAPH_LABELS:
            records += cell_records(visit, pset.docling, frames, walk, q)
    return records


def cell_records(visit: Visit, document: Mapping[str, Any], frames: Mapping[int, Mapping[str, Any]],
                 walk: Traversal, q: float) -> list[Mastaba]:
    """One record per cell of the item `visit` reached. A cell without `prov` gives none and is
    counted `item-without-provenance`; an empty `orig` is kept and counted `empty-text`; a
    charspan that does not tile `orig` leaves the whole `orig` on the record and is counted
    `charspan-not-tiling`; a box outside its page is kept and counted. Each count names the
    item's ref, with the `cell_id` in its signals. The graph is checked first (`check_graph`)."""
    path = _ref_path(split_ref(visit.ref))
    check_graph(visit.item, path)
    records: list[Mastaba] = []
    for index, cell in enumerate((visit.item.get("graph") or {}).get("cells") or ()):
        at = f"{path}.graph.cells[{index}]"
        cell_id, orig = cell.get("cell_id"), cell.get("orig")
        if not _int(cell_id):
            raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                    field=f"{at}.cell_id", declared=cell_id)
        if not isinstance(orig, str):
            raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                    field=f"{at}.orig", declared=orig)
        prov = cell.get("prov")
        if prov is None:
            walk.count("item-without-provenance", visit.ref, cell_id=cell_id)
            continue
        if not isinstance(prov, Mapping):
            raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                    field=f"{at}.prov", declared=prov)
        if orig == "":
            walk.count("empty-text", visit.ref, cell_id=cell_id)
        span = prov.get("charspan")
        if not (isinstance(span, list) and len(span) == 2 and all(_int(v) for v in span)):
            raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                    field=f"{at}.prov.charspan", declared=span)
        number, box, outside = prov_leaf(f"{at}.prov", prov, document, q)
        tiles = charspans_tile([span], orig)
        if not tiles:
            walk.count("charspan-not-tiling", visit.ref, cell_id=cell_id)
        if outside:
            walk.count("bbox-outside-page", visit.ref, cell_id=cell_id)
        facts: dict[str, Any] = {"label": cell.get("label"), "parent": visit.ref, "charspan": list(span)}
        if "text" in cell and cell["text"] != orig:
            facts["text"] = cell["text"]
        if cell.get("item_ref") is not None:
            facts["item_ref"] = cell["item_ref"]
        records.append(Mastaba(kind="graph_cell", locator=_leaf(visit, 0, number, box, frames, cell_id),
                               text=orig[span[0]:span[1]] if tiles else orig, facts=facts))
    return records


def check_graph(item: Mapping[str, Any], path: str) -> None:
    """A graph's cells have one `cell_id` each, and every link names two of them (GC32 (3)).

    `cell_id` is in the record key (FREEZE_S2 :13) and the links resolve through it, so a
    second cell with one id, or a link end that names no cell of the graph, refuses the
    document as a `$ref` naming no node does (GC26 (a)): `perception-unknown-field` {input:
    docling, field: the path of the id, declared: the id}. A `cell_id` or a link end that is
    not an integer is `perception-schema-unsupported`, as every other wrong kind is (GC29 (3)).
    """
    graph = item.get("graph") or {}
    seen: set[int] = set()
    for index, cell in enumerate(graph.get("cells") or ()):
        cell_id = cell.get("cell_id") if isinstance(cell, Mapping) else None
        at = f"{path}.graph.cells[{index}].cell_id"
        if not _int(cell_id):
            raise PerceptionRefused("perception-schema-unsupported", input="docling", field=at, declared=cell_id)
        if cell_id in seen:
            raise PerceptionRefused("perception-unknown-field", input="docling", field=at, declared=cell_id)
        seen.add(cell_id)
    for index, link in enumerate(graph.get("links") or ()):
        for end in ("source_cell_id", "target_cell_id"):
            value = link.get(end) if isinstance(link, Mapping) else None
            at = f"{path}.graph.links[{index}].{end}"
            if not _int(value):
                raise PerceptionRefused("perception-schema-unsupported", input="docling", field=at, declared=value)
            if value not in seen:
                raise PerceptionRefused("perception-unknown-field", input="docling", field=at, declared=value)


# --- key-value, form and field items (draft §3.3; GC21 e, f, j; GC32 (1)) ----------------------

#: Items that hold no text. One record per `prov` part, text None, no `charspan` (Docling writes
#: (0, 0) there; FREEZE_S2 :30-:31's figure and table sets carry none either) (GC32 (1)).
ITEM_FACTS = ("label", "content_layer", "parent", "group", "groups", "meta", "comments")
ITEM_FACT_SETS = {
    "key_value_region": ITEM_FACTS + ("captions", "references", "footnotes", "links"),
    "form": ITEM_FACTS + ("captions", "references", "footnotes", "links"),
    "field_region": ITEM_FACTS,
    "field_item": ITEM_FACTS,
}

#: The keys of these items that become no fact, and where each goes.
ITEM_KEYS_USED = {
    "self_ref": "the leaf `self_ref`",
    "prov": "the leaf: one record per entry; `charspan` not read (GC32 (1))",
    "children": "the traversal",
    "parent": "the traversal; the `parent` fact is the nearest item on the path (GC26 e)",
    "source": "a non-empty list refuses the document (GC21 d)",
    "image": "never read into the tree; counted `image-not-retained` (GC21 e)",
    "graph": "`cells` → `graph_cell` records; `links` → the `links` fact (GC21 j)",
}


def field_item_records(pset: PerceivedSet, walk: Traversal, q: float) -> list[Mastaba]:
    """The records of every key-value, form and field item `walk` reached, in reading order;
    a key-value or form item's graph cells follow its own parts."""
    frames = _frames(pset)
    records: list[Mastaba] = []
    for visit in walk.visits:
        label = item_label(visit)
        if label in ITEM_FACT_SETS:
            records += item_records(visit, pset.docling, frames, walk, q)
            if label in GRAPH_LABELS:
                records += cell_records(visit, pset.docling, frames, walk, q)
    return records


def item_records(visit: Visit, document: Mapping[str, Any], frames: Mapping[int, Mapping[str, Any]],
                 walk: Traversal, q: float) -> list[Mastaba]:
    """The records of one item that holds no text: one per `prov` part, text None. An empty
    `prov` gives none and is counted `item-without-provenance`; an `image` is counted
    `image-not-retained`; a box outside its page is kept and counted."""
    item = visit.item
    label = item.get("label")
    path = _ref_path(split_ref(visit.ref))
    if item.get("image") is not None:
        walk.count("image-not-retained", visit.ref)
    prov = item.get("prov") or []
    if not prov:
        walk.count("item-without-provenance", visit.ref)
        return []
    facts = _item_facts(item, visit, label)
    records: list[Mastaba] = []
    for index, entry in enumerate(prov):
        number, box, outside = prov_leaf(f"{path}.prov[{index}]", entry, document, q)
        if outside:
            walk.count("bbox-outside-page", visit.ref)
        records.append(Mastaba(kind=RECORD_KIND[label], locator=_leaf(visit, index, number, box, frames),
                               text=None, facts=dict(facts)))
    return records



# --- tables and their cells (draft §3.5; FREEZE_S2 :31, K10.11; GC21 b, e, f, g; GC35) ----------

TABLE_LABELS = ("table", "document_index")

#: A table record's facts (GC35 T1, amending FREEZE_S2 :31): the item's, then TableData's
#: `num_rows`, `num_cols` and `orientation`, and the three counts `n_cells`, `uncovered` and
#: `overcovered` (review gc32_gc37 N40, a second amendment of FREEZE_S2 :31).
TABLE_FACTS = ("label", "content_layer", "parent", "group", "groups", "meta", "comments", "captions",
               "references", "footnotes", "annotations", "num_rows", "num_cols", "orientation",
               "n_cells", "uncovered", "overcovered")

#: A `cell` record's facts (FREEZE_S2 :31; GC21 g): spans, end offsets, flags, a rich cell's `ref`.
CELL_FACTS = ("row_span", "col_span", "end_row_offset_idx", "end_col_offset_idx", "column_header",
              "row_header", "row_section", "fillable", "ref")

#: The keys of a table that become no fact, and where each goes.
TABLE_KEYS_USED = {
    "self_ref": "the leaf `self_ref` of the table and of each of its cells",
    "prov": "the leaf: one record per entry, two or more refuse (GC35 T3); `charspan` not read",
    "children": "the traversal: the items of rich cells, read after the table (GC35 T8)",
    "parent": "the traversal; the `parent` fact is the nearest item on the path (GC26 e)",
    "source": "a non-empty list refuses the document (GC21 d)",
    "image": "never read into the tree; counted `image-not-retained` (GC21 e)",
    "data": "`num_rows`, `num_cols`, `orientation` → facts; `table_cells` → `cell` records",
}
#: TableData's keys that become no fact.
TABLE_DATA_KEYS_USED = {
    "table_cells": "one `cell` record each, in Docling's order (GC35 T8)",
    "grid": "never read: a second, derived copy of `table_cells` (draft §3.5)",
}
#: A table cell's keys that become no fact.
CELL_KEYS_USED = {
    "bbox": "the leaf box, converted from its own `coord_origin` (GC35 T7)",
    "text": "the record text, verbatim; \"\" kept and not counted (GC35 T5)",
    "start_row_offset_idx": "the leaf `row`",
    "start_col_offset_idx": "the leaf `col`",
}

_OFFSETS = (("row", "start_row_offset_idx", "end_row_offset_idx", "row_span", "num_rows"),
            ("col", "start_col_offset_idx", "end_col_offset_idx", "col_span", "num_cols"))


def table_records(pset: PerceivedSet, walk: Traversal, q: float) -> list[Mastaba]:
    """The records of every table `walk` reached, in reading order (see `table_item_records`)."""
    frames = _frames(pset)
    records: list[Mastaba] = []
    for visit in walk.visits:
        if item_label(visit) in TABLE_LABELS:
            records += table_item_records(visit, pset.docling, frames, walk, q)
    return records


def check_table(data: Mapping[str, Any], path: str) -> tuple[int, int]:
    """Check a table's grid and cells; return (`uncovered`, `overcovered`): the grid positions
    no cell covers, and the grid positions two or more cells cover.

    Refused with `perception-schema-unsupported` {input: docling, field, declared} (GC35 T6;
    fail-closed, none on the bench): `num_rows` or `num_cols` missing or not an integer ≥ 0 (no
    grid to check against; no default is filled in, GC29 R2); an offset that is not an integer,
    a bool included; start ≥ end; end − start ≠ a span that is written; an offset outside the
    grid; a `text` that is not a string. A position covered by two or more cells is not refused:
    every cell keeps its record (K10.11), and the position is counted once in `overcovered`,
    however many cells cover it (review gc32_gc37 N40; one such position in scan output).
    """
    size = {}
    for name in ("num_rows", "num_cols"):
        value = data.get(name)
        if not (_int(value) and value >= 0):
            raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                    field=f"{path}.data.{name}", declared=value)
        size[name] = value
    covered: dict[tuple[int, int], int] = {}          # grid position → the cells covering it
    for index, cell in enumerate(data.get("table_cells") or ()):
        at = f"{path}.data.table_cells[{index}]"
        spans = {}
        for _, start, end, span, extent in _OFFSETS:
            for name in (start, end):
                if not _int(cell.get(name)):
                    raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                            field=f"{at}.{name}", declared=cell.get(name))
            first, last = cell[start], cell[end]
            if first < 0:
                raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                        field=f"{at}.{start}", declared=first)
            if last <= first or last > size[extent]:
                raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                        field=f"{at}.{end}", declared=last)
            if span in cell and not (_int(cell[span]) and cell[span] == last - first):
                raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                        field=f"{at}.{span}", declared=cell[span])
            spans[start] = range(first, last)
        if not isinstance(cell.get("text"), str):
            raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                    field=f"{at}.text", declared=cell.get("text"))
        for row in spans["start_row_offset_idx"]:
            for col in spans["start_col_offset_idx"]:
                covered[(row, col)] = covered.get((row, col), 0) + 1
    uncovered = size["num_rows"] * size["num_cols"] - len(covered)
    return uncovered, sum(1 for n in covered.values() if n > 1)


def table_item_records(visit: Visit, document: Mapping[str, Any], frames: Mapping[int, Mapping[str, Any]],
                       walk: Traversal, q: float) -> list[Mastaba]:
    """The records of one table: its record, then one `cell` record per `TableCell`, in
    `table_cells` order (GC35 T8). Every cell is checked first (`check_table`).

    - A table without `prov` gives no record, nor do its cells (no page), and is counted
      `item-without-provenance` once, with {`n_cells`} (GC35 T2). Two or more `prov` parts
      refuse the document: `perception-schema-unsupported` at `<path>.prov` (T3).
    - A cell takes its table's page and part; `row` and `col` are its start offsets. Its box is
      converted from its own `coord_origin` with that page's height; outside the page it is
      kept and counted `bbox-outside-page`, with {`row`, `col`} (T7). A cell without a box gives
      no record and is counted `item-without-provenance`, with {`row`, `col`, `ref`}: `ref` is
      the cell's own `ref`, verbatim, or None for a plain cell, so the trace keeps the link from
      the grid position to the group a rich cell names (T4; N41, ruled). Both counts name the
      table.
    - An `image` is counted `image-not-retained`; non-empty `annotations` are a fact and are
      counted `deprecated-annotations` (GC21 b, e). An empty cell keeps "" (T5).
    """
    item = visit.item
    label = item_label(visit)
    path = _ref_path(split_ref(visit.ref))
    data = item.get("data") or {}
    uncovered, overcovered = check_table(data, path)
    cells = data.get("table_cells") or []
    if item.get("image") is not None:
        walk.count("image-not-retained", visit.ref)
    if item.get("annotations"):
        walk.count("deprecated-annotations", visit.ref)
    prov = item.get("prov") or []
    if not prov:
        walk.count("item-without-provenance", visit.ref, n_cells=len(cells))
        return []
    if len(prov) > 1:
        raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                field=f"{path}.prov", declared=prov)
    number, box, outside = prov_leaf(f"{path}.prov[0]", prov[0], document, q)
    if outside:
        walk.count("bbox-outside-page", visit.ref)
    facts = _item_facts(item, visit, label)
    facts.update({name: data[name] for name in ("num_rows", "num_cols", "orientation") if data.get(name) is not None})
    facts.update(n_cells=len(cells), uncovered=uncovered, overcovered=overcovered)
    records = [Mastaba(kind=RECORD_KIND[label], locator=_leaf(visit, 0, number, box, frames),
                       text=None, facts=facts)]
    for index, cell in enumerate(cells):
        row, col = cell["start_row_offset_idx"], cell["start_col_offset_idx"]
        if cell.get("bbox") is None:
            walk.count("item-without-provenance", visit.ref, row=row, col=col, ref=cell.get("ref"))
            continue
        leaf, outside = box_leaf(f"{path}.data.table_cells[{index}].bbox", cell["bbox"], number, document, q)
        if outside:
            walk.count("bbox-outside-page", visit.ref, row=row, col=col)
        records.append(Mastaba(kind="cell", locator=_leaf(visit, 0, number, leaf, frames, row=row, col=col),
                               text=cell["text"],
                               facts={name: cell[name] for name in CELL_FACTS if cell.get(name) is not None}))
    return records

# --- pictures (draft §3.6; FREEZE_S2 :30, :74; GC16 b; GC21 a, b, e; GC37) --------------------

#: The labels of the `pictures` list. Both give a `picture` record (draft §3.3), which the plan
#: maps to the node kind `figure`; the `label` fact keeps the two apart.
PICTURE_LABELS = ("picture", "chart")

#: A picture record's facts (GC37 P1, amending FREEZE_S2 :30): the item's `label`,
#: `content_layer`, `parent`, `group` and `groups`; the shared `FIGURE_FACTS`, every one present
#: and None when unknown (`adapters/contract.py`); the item's `meta`, `comments`, `captions`,
#: `references`, `footnotes` and `annotations`, when set.
PICTURE_FACTS = ("label", "content_layer", "parent", "group", "groups", *FIGURE_FACTS,
                 "meta", "comments", "captions", "references", "footnotes", "annotations")

#: The keys of a picture that become no fact of their own, and where each goes.
PICTURE_KEYS_USED = {
    "self_ref": "the leaf `self_ref`",
    "prov": "the leaf: one record; two or more parts refuse (GC37 P3); `charspan` not read",
    "children": "the traversal: the items inside the picture, read after it (GC37 P6)",
    "parent": "the traversal; the `parent` fact is the nearest item on the path (GC26 e)",
    "source": "a non-empty list refuses the document (GC21 d); the fact `source` is `perceived`",
    "image": "`mimetype` and `size` → `media_type`, `width`, `height` (FREEZE_S2 :74); counted "
             "`image-not-retained` (GC21 e)",
}
#: An `ImageRef`'s keys that become no fact.
IMAGE_KEYS_USED = {
    "dpi": "ignored: the scale Docling rendered the crop at (GC21 e)",
    "uri": "never read: it may carry the image's bytes (K6.2)",
}


def _pixels(value: Any) -> Any:
    """An image dimension: an int when the number is whole, else verbatim (GC37 P2). The fact
    name is shared with the native reader, which writes pixel counts as ints."""
    return int(value) if _number(value) and float(value).is_integer() else value


def picture_records(pset: PerceivedSet, walk: Traversal, q: float) -> list[Mastaba]:
    """The records of every picture `walk` reached, in reading order (see `picture_item_records`)."""
    frames = _frames(pset)
    records: list[Mastaba] = []
    for visit in walk.visits:
        if item_label(visit) in PICTURE_LABELS:
            records += picture_item_records(visit, pset.docling, frames, walk, q)
    return records


def picture_item_records(visit: Visit, document: Mapping[str, Any], frames: Mapping[int, Mapping[str, Any]],
                         walk: Traversal, q: float) -> list[Mastaba]:
    """The record of one picture, text None (GC37). The items inside it are read after it,
    through the traversal (P6).

    - `media_type` is the `image`'s `mimetype`, and `width`, `height` its `size`, as ints when
      whole; all three are None when the picture has no `image` (FREEZE_S2 :74; GC21 e). A
      number that is not whole stays verbatim and the record is counted `image-size-not-whole`,
      with {`width`, `height`} verbatim. The `image`'s `dpi` and `uri` are never read. No crop is kept, so `asset` is None and an `image` is
      counted `image-not-retained`. `colorspace`, `bits` and `smask` are None: Docling states
      none of them (P2).
    - `x`, `y`, `w`, `h` come from the leaf box (BOTTOMLEFT), as the native reader writes them:
      left, bottom, and the quantized box's width and height, quantized again (P2).
    - A picture without `prov` gives no record and is counted `item-without-provenance` (P4).
      Two or more parts refuse the document, `perception-schema-unsupported` at `<path>.prov`:
      Docling crops the image from the first part only (P3). A box outside its page is kept
      and counted `bbox-outside-page` (P5).
    - Non-empty `annotations` are a fact and are counted `deprecated-annotations` (GC21 b).
    """
    item = visit.item
    label = item_label(visit)
    path = _ref_path(split_ref(visit.ref))
    image = item.get("image")
    if image is not None:
        walk.count("image-not-retained", visit.ref)
    if item.get("annotations"):
        walk.count("deprecated-annotations", visit.ref)
    prov = item.get("prov") or []
    if not prov:
        walk.count("item-without-provenance", visit.ref)
        return []
    if len(prov) > 1:
        raise PerceptionRefused("perception-schema-unsupported", input="docling",
                                field=f"{path}.prov", declared=prov)
    number, box, outside = prov_leaf(f"{path}.prov[0]", prov[0], document, q)
    if outside:
        walk.count("bbox-outside-page", visit.ref)
    left, top, right, bottom = box
    size = (image or {}).get("size") or {}
    width, height = size.get("width"), size.get("height")
    if any(_number(v) and not float(v).is_integer() for v in (width, height)):
        walk.count("image-size-not-whole", visit.ref, width=width, height=height)
    facts = _item_facts(item, visit, label)
    facts.update(asset=None, source="perceived", media_type=(image or {}).get("mimetype"),
                 width=_pixels(width), height=_pixels(height),
                 x=left, y=bottom, w=quantize(right - left, q), h=quantize(top - bottom, q),
                 colorspace=None, bits=None, smask=None)
    return [Mastaba(kind=RECORD_KIND[label], locator=_leaf(visit, 0, number, box, frames),
                    text=None, facts=facts)]


# --- every record, in reading order (draft §3.2-§3.3; K10.7, K10.8) ---------------------------


def read_records(pset: PerceivedSet, walk: Traversal, q: float) -> list[Mastaba]:
    """Every record of the Docling JSON, in reading order: the order of `walk`'s visits, and
    within an item its parts in `prov` order, then its graph cells (GC32 (4)) or its table cells
    in `table_cells` order (GC35 T8); the items inside a picture or a rich cell come after it.

    Each item has one outcome, by its label and its list (`item_label`; draft §3.3, K10.7): a
    text, key-value, form, field, table or picture item goes to its builder; any other item is counted
    `unmapped-label` and gives no record, never a default kind. An item reached gives records,
    or a counted skip, or both (K10.8); an item never reached was counted `orphan-item` by the
    traversal.
    """
    frames = _frames(pset)
    document = pset.docling
    records: list[Mastaba] = []
    for visit in walk.visits:
        label = item_label(visit)
        if label in TEXT_LABELS:
            records += text_item_records(visit, document, frames, walk, q)
        elif label in ITEM_FACT_SETS:
            records += item_records(visit, document, frames, walk, q)
            if label in GRAPH_LABELS:
                records += cell_records(visit, document, frames, walk, q)
        elif label in TABLE_LABELS:
            records += table_item_records(visit, document, frames, walk, q)
        elif label in PICTURE_LABELS:
            records += picture_item_records(visit, document, frames, walk, q)
        else:
            walk.count("unmapped-label", visit.ref)
    return records


# --- pages (draft §3.7; INTERFACES §5.2, GC45) --------------------------------------------------

#: The page entry's fields a page record carries verbatim (§5.2), in FREEZE_S2 :32's order.
PAGE_VERBATIM = ("status", "page_box", "page_box_rect", "mediabox", "rotate", "rotation_applied",
                 "confidence", "orientation", "orientation_agreement", "ocr_region_failed")
#: A page record's facts, in FREEZE_S2 :32's order, pre-orientation's keys after
#: `ocr_region_failed` (GC45 Q4 (i)).
PAGE_FACTS = ("width", "height", *PAGE_VERBATIM, *PREORIENT_PAGE_KEYS, "osd", "osd_regions",
              "reading2", "page_marks")
#: An `osd_regions` entry: S1's OSD call without `image_px` (§5.2; X2). `content_rotation` and
#: `confidence` are absent when the call lacks them (FREEZE_S1 :49), never filled in.
OSD_REGION_FIELDS = ("region", "box", "status", "content_rotation", "confidence")
#: The `reading2` page fact: the reading2/1 page entry's fields the tree keeps (§5.2), `reason`
#: when the entry has one. `page` is the leaf's; `orientation_ref` is dropped, a copy of the page's
#: `orientation` (FREEZE_S1 :63; GC45 Q5). A `read` page adds `words: []`: its words are
#: `reading2_word` records, which the builder's docling plan attaches there (GC45 P3, GC48 P5;
#: FREEZE_S2 :32).
READING2_PAGE_FIELDS = ("status", "reason", "frame", "tsv_sha256")
#: The `page_marks` page fact: the marks/1 page entry without `marks[]` and `page` (FREEZE_S2 :32).
PAGE_MARKS_FIELDS = ("frame", "undecided", "examined", "refusals")


def _required(entry: Mapping[str, Any], names: Sequence[str], role: str, number: int) -> None:
    for name in names:
        if name not in entry:
            raise PerceptionRefused("perception-schema-unsupported", input=role, page=number, field=name)


def osd_regions(page: Mapping[str, Any], height: float | None, q: float) -> list[dict[str, Any]]:
    """The page fact `osd_regions`: one entry per OSD call of S1's page entry, in S1's order; the
    box, top-left pt in Docling's displayed page (`REGION_FRAME`), in the leaf convention with
    Docling's page height `height` (FREEZE_S2 :17), quantized. `[]` when the page has no call;
    a page not perceived has none (`check_page_entries`), so `height` is never None here."""
    out = []
    for call in page["osd"]["calls"]:
        entry = {name: call[name] for name in OSD_REGION_FIELDS if name in call}
        entry["box"] = list(to_leaf_box(call["box"], "TOPLEFT", height, q))  # type: ignore[arg-type]
        out.append(entry)
    return out


def reading2_fact(entry: Mapping[str, Any], number: int) -> dict[str, Any]:
    """The page fact `reading2` from the reading2/1 page entry (`READING2_PAGE_FIELDS`), with
    `words: []` on a `read` page (FREEZE_S2 :32: words only when `status` = read; GC45 P3). A
    missing `status`, `frame` or `tsv_sha256` refuses {input: reading2, page, field}."""
    _required(entry, ("status", "frame", "tsv_sha256"), "reading2", number)
    fact = {name: entry[name] for name in READING2_PAGE_FIELDS if name in entry}
    if entry["status"] == "read":
        fact["words"] = []
    return fact


def page_marks_fact(entry: Mapping[str, Any], number: int, height_pt: float, q: float) -> dict[str, Any]:
    """The page fact `page_marks` from the marks/1 page entry: `frame`, `examined` and `refusals`
    verbatim, each `undecided[]` entry through `undecided_parts` (GC31 (2)), its boxes flipped with
    S1's `height_pt` (FREEZE_S2 :17). A missing field refuses {input: marks, page, field}."""
    _required(entry, PAGE_MARKS_FIELDS, "marks", number)
    origin = entry["frame"]["origin"]
    return {"frame": entry["frame"],
            "undecided": [undecided_parts(u, origin, height_pt, q) for u in entry["undecided"]],
            "examined": entry["examined"], "refusals": entry["refusals"]}


def page_records(pset: PerceivedSet, walk: Traversal, q: float) -> list[Mastaba]:
    """One `page` record per page entry of S1's manifest, every page, in page order (GC45 P1).

    The locator is the page container's: no box, no `self_ref`, the leaf convention, and S1's
    `page_box` and `rotation_applied` (P2). The facts are `PAGE_FACTS` (P3): `width` and `height`
    are Docling's `pages[n].size`, verbatim and not quantized (a size is not a converted box);
    S1's fields verbatim, null kept; `osd` without `calls`; `osd_regions`; `reading2` and
    `page_marks` from the sidecars. A fact whose source is absent is absent (Q1; GC29 (4) R2):
    `reading2` or `page_marks` when that artefact is not `written`, `width` and `height` on a page
    Docling did not perceive. Such a page keeps its record, its `status` verbatim, and counts
    `page-not-perceived` once, traced with its page (Q2). The facts are copies, so nothing built
    from a record reaches back into the perceived set.
    """
    document = pset.docling
    reading2 = {int(p["page"]): p for p in pset.reading2["pages"]} if pset.reading2 is not None else None
    marks = {int(p["page"]): p for p in pset.marks["pages"]} if pset.marks is not None else None
    records: list[Mastaba] = []
    for page in sorted(pset.manifest["pages"], key=lambda p: int(p["page"])):
        number = int(page["page"])
        facts: dict[str, Any] = {}
        height = None
        if page["status"] == "perceived":
            size = page_size(document, number)
            facts["width"], facts["height"] = size["width"], size["height"]
            height = float(size["height"])
        else:
            walk.count("page-not-perceived", "", page=number)
        for name in PAGE_VERBATIM + PREORIENT_PAGE_KEYS:
            if name in page:
                facts[name] = page[name]
        facts["osd"] = {name: value for name, value in page["osd"].items() if name != "calls"}
        facts["osd_regions"] = osd_regions(page, height, q)
        if reading2 is not None:
            facts["reading2"] = reading2_fact(reading2[number], number)
        if marks is not None:
            facts["page_marks"] = page_marks_fact(marks[number], number, float(page["height_pt"]), q)
        locator = PerceivedLocator(page=number, bbox=None, self_ref="", part=0, coord_origin=LEAF_ORIGIN,
                                   page_box=page["page_box"], rotation_applied=page["rotation_applied"])
        records.append(Mastaba(kind="page", locator=locator, facts=deepcopy(facts)))
    return records


def osd_region_of(box: Box, regions: Sequence[Mapping[str, Any]], tau: float) -> int | None:
    """The `region` of the region in `regions` holding the largest share of `box`, when that share
    is ≥ `tau`; a tie goes to the lowest `region` (GC45 Q3). The share is area(box ∩ region) /
    area(box), both boxes in the leaf convention as the tree holds them, after quantization, so a
    replay from the tree finds the same region. A box of zero area has no share: None."""
    left, top, right, bottom = box
    area = (right - left) * (top - bottom)
    if area <= 0:
        return None
    best: tuple[float, int] | None = None
    for region in regions:
        r_left, r_top, r_right, r_bottom = region["box"]
        width, height = min(right, r_right) - max(left, r_left), min(top, r_top) - max(bottom, r_bottom)
        if width <= 0 or height <= 0:
            continue
        share = width * height / area
        if share >= tau and (best is None or share > best[0] or (share == best[0] and region["region"] < best[1])):
            best = (share, region["region"])
    return None if best is None else best[1]


def with_osd_region(pages: Sequence[Mastaba], items: Sequence[Mastaba],
                    tau: float = COVERAGE_TAU) -> list[Mastaba]:
    """`items` with the item fact `osd_region` (FREEZE_S2 :33; GC45 Q3) on each item part whose box
    lies under a failed OSD region of its page by `tau` or more (`osd_region_of`). Items only: a
    table cell or a graph cell shares its item's ref, so it carries none. The text and the box are
    untouched (draft §3.7)."""
    failed = {page.locator.page: [r for r in page.facts["osd_regions"] if r["status"] == "failed"]
              for page in pages}
    out = []
    for record in items:
        leaf = record.locator
        region = None
        if (leaf.bbox is not None and leaf.row is None and leaf.col is None and leaf.cell_id is None
                and leaf.mark_id is None):
            region = osd_region_of(leaf.bbox, failed.get(leaf.page, ()), tau)
        out.append(record if region is None else replace(record, facts={**record.facts, "osd_region": region}))
    return out


def reading2_word_records(pset: PerceivedSet, pages: Sequence[Mastaba], q: float) -> list[Mastaba]:
    """One `reading2_word` record per word of each `read` page of reading2/1, by page, in the
    sidecar's order (draft §3.11; GC45 P3). Its locator is its page record's (GC45 P2); its facts
    are `READING2_WORD_FACTS`, verbatim but for `bbox`: top-left px, scaled per axis by the page's
    frame (`scale_px`; FREEZE_S2 :23, no dpi), flipped with S1's `height_pt` (FREEZE_S2 :17),
    quantized. None when reading2/1 is not written; none for a refused or failed page."""
    if pset.reading2 is None:
        return []
    locators = {page.locator.page: page.locator for page in pages}
    heights = {entry["page"]: entry["height_pt"] for entry in pset.manifest["pages"]}
    out = []
    for entry in sorted(pset.reading2["pages"], key=lambda e: int(e["page"])):
        if entry["status"] != "read":
            continue
        number = int(entry["page"])
        for word in entry["words"]:
            facts = {name: word[name] for name in READING2_WORD_FACTS}
            facts["bbox"] = list(to_leaf_box(scale_px(word["bbox"], entry["frame"]), "TOPLEFT",
                                             float(heights[number]), q))
            out.append(Mastaba(kind="reading2_word", locator=locators[number], facts=facts))
    return out


def page_mark_records(pset: PerceivedSet, pages: Sequence[Mastaba], q: float) -> list[Mastaba]:
    """One `page_mark` record per mark of each marks/1 page, every mark, none merged or dropped, by
    page, in the sidecar's order (draft §3.8; INTERFACES GC47 M1). Its locator is its page record's
    with the leaf box and `mark_id` (M2); its facts are `page_mark_parts`' (GC15, GC19; M3), and
    `text` stays None, the mark's `text` being a fact (QM4). None when marks/1 is not written."""
    if pset.marks is None:
        return []
    locators = {page.locator.page: page.locator for page in pages}
    heights = {entry["page"]: entry["height_pt"] for entry in pset.manifest["pages"]}
    out = []
    for entry in sorted(pset.marks["pages"], key=lambda e: int(e["page"])):
        number = int(entry["page"])
        for mark in entry.get("marks", ()):
            leaf, facts = page_mark_parts(mark, entry["frame"]["origin"], float(heights[number]), q)
            locator = replace(locators[number], bbox=leaf, mark_id=mark["mark_id"])
            out.append(Mastaba(kind="page_mark", locator=locator, facts=facts))
    return out


def perceived_records(pset: PerceivedSet, walk: Traversal, q: float) -> list[Mastaba]:
    """Every record of a perceived document: the page records in page order, then the reading2/1
    words by page, then the items in reading order (`read_records`), each part under a failed OSD
    region with its `osd_region`, then the page marks by page (INTERFACES GC47 QM1: a mark's node
    goes under its page container, and the items stay as they are whether marks/1 is written),
    then the one `perception_meta` record (GC49 T6), so that every record before it stays as it is."""
    pages = page_records(pset, walk, q)
    return (pages + reading2_word_records(pset, pages, q) + with_osd_region(pages, read_records(pset, walk, q))
            + page_mark_records(pset, pages, q) + [perception_meta_record(pset)])


# --- the reader's entry (INTERFACES GC15, GC42) -------------------------------------------------

#: The reader's skip reasons, closed (draft §3.9, with GC37's `image-size-not-whole`), checked at
#: the point of counting (`Adapter._skip`). `page-not-perceived` counts a page record, not a drop.
SKIP_REASONS = ("unmapped-label", "orphan-item", "item-without-provenance", "bbox-outside-page",
                "charspan-not-tiling", "empty-text", "empty-group", "image-not-retained",
                "image-size-not-whole", "page-not-perceived", "furniture-root-used", "deprecated-annotations")

#: The facts of each record kind the reader emits, one entry per kind (K10.7; GC15's K2.5 twin).
#: Every item kind's set ends with `osd_region` (GC45 Q3); a cell's, a word's and a mark's do not.
#: A `page_mark` carries its own kind's fields of the union (GC15; GC47 M3); `perception_meta`
#: carries `reading2` only when reading2/1 is written (GC49 QS11).
FACT_SETS: dict[str, tuple[str, ...]] = {
    **{kind: facts + ("osd_region",) for kind, facts in {**TEXT_FACT_SETS, **ITEM_FACT_SETS}.items()},
    "graph_cell": GRAPH_CELL_FACTS, "table": TABLE_FACTS + ("osd_region",), "cell": CELL_FACTS,
    "picture": PICTURE_FACTS + ("osd_region",), "page": PAGE_FACTS, "reading2_word": READING2_WORD_FACTS,
    "page_mark": PAGE_MARK_FACTS, "perception_meta": PERCEPTION_META_FACTS}


class DoclingJsonAdapter(Adapter):
    """The reader of a perceived document, constructed by the kernel's route and never registered
    (INTERFACES GC15): it claims no suffix, since a `.json` claim would capture every JSON file,
    and `register_adapter` refuses an adapter with no extension.

    `read_perceived` reads one document: the perceived set is loaded and checked, its bridge
    built, the items traversed and every record built before the first is yielded, so a
    whole-document refusal (`PerceptionRefused`) leaves no partial records. Each record's
    `conversion` is the bridge (GC42 Q4). `skips` holds that document's counts, by reason
    (draft §3.9), and is reset at the start of each document.
    """

    format = "docling"
    version = "0.1.0"
    extensions = ()
    fact_sets = FACT_SETS
    skip_reasons = SKIP_REASONS

    def read(self, path: Path) -> Iterator[Mastaba]:
        raise NotImplementedError(
            f"{self.format}: a perceived document is reached by the kernel's route through its "
            "perception manifest, never by a suffix (INTERFACES GC15); use read_perceived")

    def read_perceived(self, manifest_path: Path | str | None, source_sha256: str, *,
                       quantum: float = 0.01, artifact_retained: bool) -> Iterator[Mastaba]:
        """The records of the scan whose bytes hash to `source_sha256`, read from S1's manifest
        at `manifest_path`: the pages, the reading2/1 words, the items in reading order, then the
        page marks (`perceived_records`).
        `quantum` is the grid of every coordinate; `artifact_retained` is the kernel's
        (FREEZE_S2 :9)."""
        self.skips = {}
        pset = load_perceived_set(manifest_path, source_sha256)
        bridge = perception_bridge(pset, quantum, artifact_retained)
        walk = traverse(pset.docling)
        records = perceived_records(pset, walk, quantum)
        for reason, n in walk.counts.items():
            for _ in range(n):
                self._skip(reason)
        for record in records:
            yield replace(record, conversion=bridge)

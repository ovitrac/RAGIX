"""
saqqara.model — the tree: nodes, kinds, locators, provenance, stable JSON.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-08-27

Specified by K1 in SPEC.md (K1.1-K1.8). Nothing here exists that no proposition asks for.

Four ideas, and the reason each is shaped the way it is:

`Locator` — one class per format, because a citation is only meaningful in the coordinate system
of the thing cited: a page and a box for a laid-out document, a sheet and a cell for a
spreadsheet, a paragraph and a run for a word processor. Locators of one format order among
themselves; comparing across formats raises rather than inventing an order that means nothing.

`Provenance` — an ordered chain of locators, from the broadest coordinate to the narrowest, plus
the kernel that produced the node and its version. It is required at construction (K1.1). Making
a citation an argument rather than an attribute is the whole point: a node without provenance
cannot be built, so there is no window in which one exists and no later pass that can forget to
fill it in.

`KindRegistry` — the standard kinds are declared, not wired in. An adapter that needs a kind
nobody anticipated registers it instead of patching the core, and an unregistered kind is refused
at construction (K1.3). This is what makes the vocabulary closed without making it fixed.

`Tree` — canonical JSON in both directions (K1.2). Keys are sorted, separators fixed, text left as
text: a serialisation that varies between two runs cannot support a hash, and a hash is what makes
a citation checkable.

The P1 interface has been reopened twice, deliberately, both on 2026-08-27, and both times to make
a coordinate able to name a place it could already be asked about. First `PptxLocator` gained `notes`.
A slide and its speaker notes shared one coordinate, so a locator was not a unique address inside
its own format — a defect in the central promise of this package, costing one field to fix before
publication and a breaking change to fix after it (K1.9). Then it gained `row` and `col`, so that a
cell inside a table on a slide can be cited rather than only the table containing it.

Every node also declares whether it was **read** or **inferred** (K1.4). A node read from a file
carries full confidence; an inferred node must carry less. The model refuses both contradictions,
so a kernel cannot present a guess with the authority of a reading.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from dataclasses import fields as dataclass_fields
from typing import Any, ClassVar, Iterator, Optional

__all__ = [
    "CANONICAL_JSON",
    "DocumentLocator",
    "ConversionLocator",
    "DocxLocator",
    "KindError",
    "Locator",
    "LocatorError",
    "MdLocator",
    "Node",
    "PdfLocator",
    "PerceivedLocator",
    "PerceptionLocator",
    "PptxLocator",
    "Provenance",
    "ProvenanceError",
    "STANDARD_KINDS",
    "Tree",
    "XlsxLocator",
    "kind_registry",
    "locator_from_dict",
    "register_locator",
]


# --------------------------------------------------------------------- errors

class KindError(ValueError):
    """A node kind that the registry does not know."""


class ProvenanceError(ValueError):
    """A node built without a usable citation."""


class LocatorError(ValueError):
    """A locator that cannot be rebuilt or compared."""


# ------------------------------------------------------------------- locators

@dataclass(frozen=True)
class Locator:
    """A position inside a source, in that source's own coordinate system.

    Subclasses declare `format` and implement `key()`. Two locators of the same
    format compare by their keys; two of different formats do not compare at
    all — an order between a page and a spreadsheet cell would be arbitrary,
    and an arbitrary order is worse than a refusal.
    """

    format: ClassVar[str] = ""

    def key(self) -> tuple:
        """Ordering key within this format. Sortable, hence never None."""
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        out = {"format": self.format}
        for name, value in sorted(vars(self).items()):
            if value is not None:
                out[name] = list(value) if isinstance(value, tuple) else value
        return out

    def __lt__(self, other: "Locator") -> bool:
        if not isinstance(other, Locator):
            return NotImplemented
        if other.format != self.format:
            raise LocatorError(
                f"cannot order a {self.format!r} locator against a {other.format!r} one"
            )
        return self.key() < other.key()


#: format name -> locator class, for rebuilding from JSON.
_LOCATORS: dict[str, type[Locator]] = {}


def register_locator(cls: type[Locator]) -> type[Locator]:
    """Declare a locator class for its format. Refuses to redefine one."""
    if not cls.format:
        raise LocatorError(f"{cls.__name__} declares no format")
    known = _LOCATORS.get(cls.format)
    if known is not None and known is not cls:
        raise LocatorError(f"format {cls.format!r} is already served by {known.__name__}")
    _LOCATORS[cls.format] = cls
    return cls


def locator_from_dict(data: dict[str, Any]) -> Locator:
    """Rebuild a locator. An unknown format is refused, never approximated."""
    fmt = data.get("format")
    cls = _LOCATORS.get(fmt)
    if cls is None:
        raise LocatorError(f"unknown locator format: {fmt!r}")
    fields = {k: v for k, v in data.items() if k != "format"}
    if "bbox" in fields and isinstance(fields["bbox"], list):
        fields["bbox"] = tuple(fields["bbox"])
    return cls(**fields)


@register_locator
@dataclass(frozen=True)
class DocumentLocator(Locator):
    """The document as a whole — the coordinate a tree root cites."""

    format: ClassVar[str] = "document"

    def key(self) -> tuple:
        return ()


@register_locator
@dataclass(frozen=True)
class ConversionLocator(Locator):
    """Bridge from original bytes to the derivative whose coordinates follow."""

    format: ClassVar[str] = "conversion"
    input_format: str = ""
    output_format: str = ""
    source_sha256: str = ""
    derived_sha256: str = ""
    converter: str = ""
    converter_version: str = ""
    filter_name: str = ""
    artifact_retained: bool = False
    rule: str = "office-conversion/1"

    def __post_init__(self):
        import re

        if (
            (self.input_format, self.output_format)
            not in {("doc", "docx"), ("xls", "xlsx")}
            or any(
                not re.fullmatch(r"[0-9a-f]{64}", value)
                for value in (self.source_sha256, self.derived_sha256)
            )
            or not all((self.converter, self.converter_version, self.filter_name))
            or type(self.artifact_retained) is not bool
            or self.rule != "office-conversion/1"
        ):
            raise LocatorError("invalid Office conversion provenance")

    def key(self):
        return (
            self.input_format,
            self.output_format,
            self.source_sha256,
            self.derived_sha256,
            self.converter,
            self.converter_version,
            self.filter_name,
        )


@register_locator
@dataclass(frozen=True)
class PdfLocator(Locator):
    """A page, optionally a box on it (left, top, right, bottom)."""

    format: ClassVar[str] = "pdf"
    page: int = 0
    bbox: Optional[tuple[float, float, float, float]] = None
    #: The resource name an image was drawn under. Addressing belongs to the
    #: locator; the facts describe the object, not where it was found.
    xobject: Optional[str] = None

    def key(self) -> tuple:
        return (self.page, self.bbox or (0.0, 0.0, 0.0, 0.0), self.xobject or "")


@register_locator
@dataclass(frozen=True)
class XlsxLocator(Locator):
    """A sheet, optionally a cell on it, optionally the merged extent it anchors."""

    format: ClassVar[str] = "xlsx"
    sheet: str = ""
    sheet_index: int = 0
    cell: Optional[str] = None
    row: Optional[int] = None
    col: Optional[int] = None
    merged_range: Optional[str] = None
    #: Where a picture is anchored. Addressing belongs to the locator.
    anchor: Optional[str] = None

    def key(self) -> tuple:
        return (self.sheet_index, self.row or 0, self.col or 0)


@register_locator
@dataclass(frozen=True)
class DocxLocator(Locator):
    """A position in a word-processing flow.

    `flow` names the stream — the body, a page header, a nested table — because
    an index only means something within its own stream (K2.10).
    """

    format: ClassVar[str] = "docx"
    flow: str = "body"
    paragraph: Optional[int] = None
    run: Optional[int] = None
    #: The relationship a picture part was reached through.
    relationship: Optional[str] = None
    table_index: Optional[int] = None
    row: Optional[int] = None
    col: Optional[int] = None

    def key(self) -> tuple:
        return (
            self.flow,
            self.paragraph if self.paragraph is not None else -1,
            self.table_index if self.table_index is not None else -1,
            self.row or 0,
            self.col or 0,
            self.run or 0,
        )


@register_locator
@dataclass(frozen=True)
class PptxLocator(Locator):
    """A slide, one-based as a reader counts them; a shape on it, or its notes.

    `notes` exists because a slide and the speaker notes attached to it are two
    different places, and a coordinate that cannot tell them apart is not an
    address. Ordering puts the notes after the slide's shapes: they are read
    last because they are said last.

    `row` and `col` address a cell inside a table on a slide. Without them a
    table shape could be cited but nothing inside it could, which is the same
    defect `notes` was added to fix, one level further down.
    """

    format: ClassVar[str] = "pptx"
    slide: int = 1
    shape: Optional[int] = None
    notes: bool = False
    #: The shape's own identifier, which the format states and the index does not.
    shape_id: Optional[int] = None
    row: Optional[int] = None
    col: Optional[int] = None

    def key(self) -> tuple:
        return (self.slide, 1 if self.notes else 0,
                self.shape if self.shape is not None else -1,
                self.row if self.row is not None else -1,
                self.col if self.col is not None else -1)


@register_locator
@dataclass(frozen=True)
class MdLocator(Locator):
    """A line, one-based."""

    format: ClassVar[str] = "md"
    line: int = 1

    def key(self) -> tuple:
        return (self.line,)


# ------------------------------------------------------ perception (K10, WP-SCAN)

_HEX64 = re.compile(r"[0-9a-f]{64}")
_COMPONENT = re.compile(r"[^\s=]+==[^\s=]+")
_MODEL = re.compile(r"[^\s@]+@[^\s@]+")
_LANG = re.compile(r"\S+")
_SELF_REF = re.compile(
    r"#/(texts|pictures|tables|key_value_items|form_items|field_regions|field_items)/\d+"
)


def _is_int(value: Any) -> bool:
    """An int that is not a bool: `True` is not a thread count, a page or a row."""
    return type(value) is int


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _is_hex64(value: Any, *, empty: bool = False) -> bool:
    return isinstance(value, str) and (
        bool(_HEX64.fullmatch(value)) or (empty and value == "")
    )


def _is_one_of(value: Any, choices: frozenset) -> bool:
    return isinstance(value, (str, int)) and not isinstance(value, bool) and value in choices


def _is_sorted_unique(values: Any, pattern: re.Pattern) -> bool:
    """A tuple of strings, each matching `pattern`, sorted and without repeats."""
    return (
        isinstance(values, tuple)
        and all(isinstance(v, str) and pattern.fullmatch(v) for v in values)
        and list(values) == sorted(set(values))
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@register_locator
@dataclass(frozen=True)
class PerceptionLocator(Locator):
    """Bridge from a scan to the Docling JSON whose coordinates follow (rule `perception/1`).

    The perception counterpart of `ConversionLocator`: first in every chain of a
    perceived document, one per document, copied to `tree.meta.perception`. It names
    every input that can change a byte of the tree: the scan, the derivative, the two
    sidecars, the engine with its components and models, the OCR, the options, the
    threads, the device, and the quantum the reader rounds to. It carries no page and
    no box; those belong to the leaf, `PerceivedLocator`.

    `marks_sha256` and `reading2_sha256` are "" exactly when the perception manifest
    says the artefact was not written: a pass that did not run has no bytes to hash.
    `pre_oriented` is the manifest's flag that Docling read a copy whose turned pages are
    upright, and `preoriented_sha256` that copy's hash, "" exactly when the flag is false
    (WP-SCAN INTERFACES GC41 (10); F9).

    `to_dict` writes tuples as lists, and `locator_from_dict` restores only `bbox`. The
    three tuple fields are therefore restored here, before validation: a bridge that
    came back from JSON must hash, or the builder's set of bridges raises `TypeError`.
    A string is never coerced: `tuple("abc")` would be three components, not one.
    """

    format: ClassVar[str] = "perception"
    INPUT_FORMATS: ClassVar[frozenset] = frozenset({"pdf"})
    DEVICES: ClassVar[frozenset] = frozenset({"cpu", "cuda"})
    SCHEMA: ClassVar[str] = "DoclingDocument/1.11.0"
    RULE: ClassVar[str] = "perception/1"

    input_format: str = ""
    output_format: str = "docling"
    schema: str = "DoclingDocument/1.11.0"
    source_sha256: str = ""
    derived_sha256: str = ""
    marks_sha256: str = ""
    reading2_sha256: str = ""
    pre_oriented: bool = False
    preoriented_sha256: str = ""
    engine: str = ""
    engine_version: str = ""
    components: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    ocr_engine: str = ""
    ocr_version: str = ""
    ocr_langs: tuple[str, ...] = ()
    options_sha256: str = ""
    threads: int = 0
    device: str = ""
    quantum: float = 0.01
    artifact_retained: bool = False
    rule: str = "perception/1"

    def __post_init__(self) -> None:
        for name in ("components", "models", "ocr_langs"):
            value = getattr(self, name)
            if isinstance(value, list):
                object.__setattr__(self, name, tuple(value))

        no_ocr = self.ocr_engine == "none"
        checks = (
            ("input_format", _is_one_of(self.input_format, self.INPUT_FORMATS)),
            ("output_format", self.output_format == "docling"),
            ("schema", self.schema == self.SCHEMA),
            ("source_sha256", _is_hex64(self.source_sha256)),
            ("derived_sha256", _is_hex64(self.derived_sha256)),
            ("marks_sha256", _is_hex64(self.marks_sha256, empty=True)),
            ("reading2_sha256", _is_hex64(self.reading2_sha256, empty=True)),
            ("pre_oriented", type(self.pre_oriented) is bool),
            ("preoriented_sha256", _is_hex64(self.preoriented_sha256, empty=True)
             and (self.preoriented_sha256 == "") == (self.pre_oriented is not True)),
            ("engine", _is_text(self.engine)),
            ("engine_version", _is_text(self.engine_version)),
            ("components", bool(self.components) and _is_sorted_unique(self.components, _COMPONENT)),
            ("models", bool(self.models) and _is_sorted_unique(self.models, _MODEL)),
            ("ocr_engine", _is_text(self.ocr_engine)),
            ("ocr_version", isinstance(self.ocr_version, str) and (self.ocr_version == "") == no_ocr),
            ("ocr_langs", _is_sorted_unique(self.ocr_langs, _LANG) and (self.ocr_langs == ()) == no_ocr),
            ("options_sha256", _is_hex64(self.options_sha256)),
            ("threads", _is_int(self.threads) and self.threads >= 1),
            ("device", _is_one_of(self.device, self.DEVICES)),
            ("quantum", type(self.quantum) is float and math.isfinite(self.quantum) and self.quantum > 0),
            ("artifact_retained", type(self.artifact_retained) is bool),
            ("rule", self.rule == self.RULE),
        )
        failed = [name for name, ok in checks if not ok]
        if failed:
            raise LocatorError(f"invalid perception provenance: {', '.join(failed)}")

    def key(self) -> tuple:
        """Every field but retention, as `ConversionLocator.key()` leaves it out."""
        return tuple(
            getattr(self, f.name) for f in dataclass_fields(self) if f.name != "artifact_retained"
        )


@register_locator
@dataclass(frozen=True)
class PerceivedLocator(Locator):
    """A place on a perceived page: the leaf of every perceived chain.

    `page` counts as `PdfLocator` does, from 1. `bbox` is (left, top, right, bottom) in
    page points, y up, written in the convention `coord_origin` names; None for a page
    container. The frame the box lives in is recorded with it, `page_box` and
    `rotation_applied` (the page's `/Rotate`, already applied by Docling; OSD never), so
    a leaf never relies on an unstated convention and is never compared with a native
    locator without the declared transform.

    `self_ref` is Docling's pointer into the retained derivative ("" for a page or a page
    mark), `part` indexes the item's `prov` list, `row`/`col` are a table cell's start
    offsets (both or neither), `cell_id` a key-value or form graph cell, and `mark_id` a
    marks/1 mark, exclusive with `self_ref`. Why not `PdfLocator`: it has no item
    reference, no part and no cell, and adding them would change a frozen K1 interface.

    Optional coordinates sort as -1 (or "") when absent: `row is None`, not `not row`,
    since row 0 and no row are two places.
    """

    format: ClassVar[str] = "perceived"
    ORIGINS: ClassVar[frozenset] = frozenset({"BOTTOMLEFT", "TOPLEFT"})
    PAGE_BOXES: ClassVar[frozenset] = frozenset({"crop", "media"})
    ROTATIONS: ClassVar[frozenset] = frozenset({0, 90, 180, 270})

    page: int = 0
    bbox: Optional[tuple[float, float, float, float]] = None
    self_ref: str = ""
    part: int = 0
    row: Optional[int] = None
    col: Optional[int] = None
    cell_id: Optional[int] = None
    mark_id: Optional[str] = None
    coord_origin: str = ""
    page_box: str = ""
    rotation_applied: Optional[int] = None

    def __post_init__(self) -> None:
        if isinstance(self.bbox, list):
            object.__setattr__(self, "bbox", tuple(self.bbox))
        box = self.bbox
        checks = (
            ("page", _is_int(self.page) and self.page >= 1),
            ("bbox", box is None or (
                isinstance(box, tuple) and len(box) == 4 and all(_is_number(v) for v in box)
                and box[1] >= box[3] and box[2] >= box[0])),
            ("self_ref", isinstance(self.self_ref, str)
             and (self.self_ref == "" or bool(_SELF_REF.fullmatch(self.self_ref)))),
            ("part", _is_int(self.part) and self.part >= 0),
            ("row/col", (self.row is None and self.col is None) or (
                _is_int(self.row) and _is_int(self.col) and self.row >= 0 and self.col >= 0)),
            ("cell_id", self.cell_id is None or _is_int(self.cell_id)),
            ("mark_id", self.mark_id is None or (isinstance(self.mark_id, str) and self.self_ref == "")),
            ("coord_origin", _is_one_of(self.coord_origin, self.ORIGINS)),
            ("page_box", _is_one_of(self.page_box, self.PAGE_BOXES)),
            ("rotation_applied", _is_int(self.rotation_applied)
             and self.rotation_applied in self.ROTATIONS),
        )
        failed = [name for name, ok in checks if not ok]
        if failed:
            raise LocatorError(f"invalid perceived locator: {', '.join(failed)}")

    def key(self) -> tuple:
        return (
            self.page,
            self.coord_origin,
            self.page_box,
            self.rotation_applied,
            self.self_ref,
            self.part,
            self.row if self.row is not None else -1,
            self.col if self.col is not None else -1,
            self.cell_id if self.cell_id is not None else -1,
            self.mark_id if self.mark_id is not None else "",
            self.bbox or (0.0, 0.0, 0.0, 0.0),
        )


# ----------------------------------------------------------------- provenance

@dataclass(frozen=True)
class Provenance:
    """Where a node came from, and what produced it.

    `chain` runs broadest first: sheet then cell, page then box. It must not be
    empty — a node whose citation is an empty list cites nothing.
    """

    source_path: str
    source_format: str
    chain: tuple[Locator, ...]
    kernel: str
    kernel_version: str
    source_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        missing = [
            name
            for name in ("source_path", "source_format", "kernel", "kernel_version")
            if not getattr(self, name)
        ]
        if missing:
            raise ProvenanceError(f"provenance is missing: {', '.join(missing)}")
        if not self.chain:
            raise ProvenanceError("provenance carries an empty locator chain")
        for loc in self.chain:
            if not isinstance(loc, Locator):
                raise ProvenanceError(f"not a locator: {loc!r}")

    @property
    def leaf(self) -> Locator:
        """The narrowest coordinate — what a citation points a reader at."""
        return self.chain[-1]

    def to_dict(self) -> dict[str, Any]:
        out = {
            "source_path": self.source_path,
            "source_format": self.source_format,
            "chain": [loc.to_dict() for loc in self.chain],
            "kernel": self.kernel,
            "kernel_version": self.kernel_version,
        }
        if self.source_sha256:
            out["source_sha256"] = self.source_sha256
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Provenance":
        return cls(
            source_path=data["source_path"],
            source_format=data["source_format"],
            chain=tuple(locator_from_dict(d) for d in data["chain"]),
            kernel=data["kernel"],
            kernel_version=data["kernel_version"],
            source_sha256=data.get("source_sha256"),
        )


# ----------------------------------------------------------------------- kinds

STANDARD_KINDS = (
    "document",
    "section",
    "heading",
    "paragraph",
    "list",
    "list_item",
    "table",
    "figure",
    "caption",
)


class KindRegistry:
    """The kinds a node may declare.

    Closed but not fixed: the standard kinds are declared here, and an adapter
    that genuinely needs another registers it rather than editing this file. An
    unregistered kind is refused at construction, so the vocabulary of a tree is
    always something someone decided on.
    """

    def __init__(self, kinds: tuple[str, ...] = STANDARD_KINDS) -> None:
        self._kinds = set(kinds)

    def register(self, kind: str) -> str:
        if not kind or not isinstance(kind, str):
            raise KindError(f"not a usable kind: {kind!r}")
        self._kinds.add(kind)
        return kind

    def check(self, kind: str) -> str:
        if kind not in self._kinds:
            raise KindError(
                f"unregistered kind: {kind!r}. Register it deliberately "
                "(kind_registry.register) rather than widening the core."
            )
        return kind

    def known(self) -> tuple[str, ...]:
        return tuple(sorted(self._kinds))

    def __contains__(self, kind: object) -> bool:
        return kind in self._kinds


#: The process-wide registry. Adapters register their kinds at import time.
kind_registry = KindRegistry()


# ----------------------------------------------------------------------- nodes

def _serialisable(value: Any) -> Any:
    """A fact as JSON, asking objects that know how to serialise themselves.

    `facts` is deliberately open: an adapter records what it observed, and an
    analyzer may record a decision as the object that decision is. `Abstention` is
    the standing example — abstention is an object in this package and travels
    onward as a fact, so it must survive being written down rather than be
    flattened at the door.

    Anything that is neither JSON-native nor `to_dict`-aware RAISES. Falling back
    to `str()` would store a repr that parses back as text and looks like data: a
    corruption that survives every round-trip test, because it round-trips
    perfectly. A refusal here is loud and immediate; the alternative is a fact
    that quietly stopped being one.
    """
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "to_dict"):
        return _serialisable(value.to_dict())
    if isinstance(value, dict):
        return {k: _serialisable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialisable(v) for v in value]
    raise TypeError(
        f"fact of type {type(value).__name__} cannot be serialised: give it a "
        "to_dict() or store it as JSON-native data"
    )


@dataclass
class Node:
    """One element of a document, with its citation.

    `facts` holds what the reader observed and did not interpret — a data type,
    a boldness, a number format. `span` is the extent the node covers in its
    source's own terms; it stays an opaque serialisable value until an adapter
    needs it typed (P2), because inventing a geometry no proposition asks for
    would be a shape decided by a guess.
    """

    kind: str
    provenance: Provenance
    text: Optional[str] = None
    level: Optional[int] = None
    span: Optional[Any] = None
    facts: dict[str, Any] = field(default_factory=dict)
    children: list["Node"] = field(default_factory=list)
    origin: str = "read"
    confidence: float = 1.0

    def __post_init__(self) -> None:
        kind_registry.check(self.kind)
        if not isinstance(self.provenance, Provenance):
            raise ProvenanceError(f"{self.kind!r} node built without provenance")
        if self.origin not in ("read", "inferred"):
            raise ValueError(f"origin must be 'read' or 'inferred', not {self.origin!r}")
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError(f"confidence must lie in (0, 1], not {self.confidence!r}")
        if self.origin == "inferred" and self.confidence == 1.0:
            raise ValueError(
                "an inferred node may not claim full confidence: it was not read, "
                "and presenting a guess with the authority of a reading is the "
                "failure this check exists to prevent"
            )
        if self.origin == "read" and self.confidence < 1.0:
            raise ValueError(
                "a node read from the file carries full confidence; lower it only "
                "by declaring origin='inferred'"
            )

    def walk(self) -> Iterator["Node"]:
        """This node, then its descendants, depth first."""
        yield self
        for child in self.children:
            yield from child.walk()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "provenance": self.provenance.to_dict(),
            "origin": self.origin,
            "confidence": self.confidence,
        }
        if self.text is not None:
            out["text"] = self.text
        if self.level is not None:
            out["level"] = self.level
        if self.span is not None:
            out["span"] = self.span
        if self.facts:
            out["facts"] = _serialisable(self.facts)
        if self.children:
            out["children"] = [c.to_dict() for c in self.children]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Node":
        return cls(
            kind=data["kind"],
            provenance=Provenance.from_dict(data["provenance"]),
            text=data.get("text"),
            level=data.get("level"),
            span=data.get("span"),
            facts=data.get("facts", {}),
            children=[cls.from_dict(c) for c in data.get("children", [])],
            origin=data.get("origin", "read"),
            confidence=data.get("confidence", 1.0),
        )


# ------------------------------------------------------------------------ tree

#: Canonical JSON settings. Fixed so that two runs produce the same bytes.
CANONICAL_JSON = {"sort_keys": True, "separators": (",", ":"), "ensure_ascii": False}


@dataclass
class Tree:
    """A document: its root node and whatever metadata the source declared."""

    root: Node
    meta: dict[str, Any] = field(default_factory=dict)

    def walk(self) -> Iterator[Node]:
        return self.root.walk()

    def to_dict(self) -> dict[str, Any]:
        return {"meta": self.meta, "root": self.root.to_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Tree":
        return cls(root=Node.from_dict(data["root"]), meta=data.get("meta", {}))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), **CANONICAL_JSON)

    @classmethod
    def from_json(cls, text: str) -> "Tree":
        return cls.from_dict(json.loads(text))

    def replace_source_path(self, path: str) -> "Tree":
        """The same tree read from another path — used to prove path-invariance."""

        def rewrite(node: Node) -> Node:
            return Node(
                kind=node.kind,
                provenance=replace(node.provenance, source_path=path),
                text=node.text,
                level=node.level,
                span=node.span,
                facts=dict(node.facts),
                children=[rewrite(c) for c in node.children],
                origin=node.origin,
                confidence=node.confidence,
            )

        return Tree(root=rewrite(self.root), meta=dict(self.meta))

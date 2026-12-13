"""
Fixture generators for gate K10: synthetic Docling JSON and perceived sets.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-07

Every fixture is built by code at test time, as in `generators.py`: no Docling JSON is
committed, and Docling is never imported (K10.17). This module imports what
`generators.py` imports, the standard library and `saqqara.model`, because the tender
suite imports K0 and K0 builds every fixture (FREEZE_S2 §3, X15). "Workspace run R<n>" cites
a G2 measurement kept in the workspace (`base/WP_SCAN/G2_prep/`), not in the repository.

`docling_doc` writes the document Docling 2.150.1 writes, schema `DoclingDocument`
1.11.0 (docling-core 2.107.1), as `export_to_dict()` gives it: `exclude_none`, so a
field Docling leaves unset is absent, and every default it does write is written here
(a list item's `marker`, a code item's `code_language`, a table's `grid`). Checked
outside the suite: for the documents this module builds, docling-core's
`DoclingDocument.model_validate(d).export_to_dict()` returns `d` unchanged.

`write_perceived_set` writes S1's perceived set around such a document. Schema sources,
names carried verbatim: FREEZE_S1 `4f19b2923bd5406e` (draft `c393f5f17cf7c74d`), FREEZE_S3
`320fc0c56e18886d` (marks/1), INTERFACES R-1, R-3 and R-10, and S1's answers to the G2
clarifications (INTERFACES §7). Pixel hashes follow R-10, written inline until S1's
`raster.py` can be imported (G2); page pixel sizes are measured values only.

Status: G3 work in progress, uncommitted.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ragix_kernels.saqqara.model import CANONICAL_JSON

SCHEMA_NAME = "DoclingDocument"
SCHEMA_VERSION = "1.11.0"

#: A box written when a spec gives none: (left, top, right, bottom), y up, in points.
DEFAULT_BOX = (72.0, 720.0, 300.0, 700.0)

#: Fields Docling writes for some text labels even when the producer sets nothing
#: (docling-core 2.107.1, read from `export_to_dict()` of each item class).
_TEXT_DEFAULTS: dict[str, dict[str, Any]] = {
    "section_header": {"level": 1},
    "field_heading": {"level": 1},
    "list_item": {"enumerated": False, "marker": "-"},
    "field_value": {"kind": "read_only"},
    "code": {"captions": [], "references": [], "footnotes": [], "code_language": "unknown"},
}

_COMMON_KEYS = {"label", "page", "bbox", "charspan", "prov", "content_layer", "parent",
                "group", "orphan", "order", "extra"}
_TEXT_KEYS = _COMMON_KEYS | {"orig", "text", "level", "enumerated", "marker",
                             "code_language", "kind"}
_FLOAT_KEYS = _COMMON_KEYS | {"captions", "references", "footnotes"}
_TABLE_KEYS = _FLOAT_KEYS | {"num_rows", "num_cols", "cells", "orientation"}
_GRAPH_KEYS = _COMMON_KEYS | {"cells", "links"}
_CELL_KEYS = {"row", "col", "row_span", "col_span", "text", "bbox", "column_header",
              "row_header", "row_section", "fillable"}
_GRAPH_CELL_KEYS = {"label", "cell_id", "text", "orig", "page", "bbox", "charspan"}


def _ref(path: str) -> dict[str, str]:
    return {"$ref": path}


def _box(box: Sequence[float], origin: str) -> dict[str, Any]:
    left, top, right, bottom = (float(v) for v in box)
    return {"l": left, "t": top, "r": right, "b": bottom, "coord_origin": origin}


def _prov_entry(page: int, box: Sequence[float], charspan: Sequence[int]) -> dict[str, Any]:
    return {"page_no": int(page), "bbox": _box(box, "BOTTOMLEFT"),
            "charspan": [int(charspan[0]), int(charspan[1])]}


def _prov(spec: Mapping[str, Any], span: Sequence[int]) -> list[dict[str, Any]]:
    """The item's `prov`: explicit entries, or one from `page`, `bbox` and `charspan`.

    `prov=[]` writes an item without provenance (counted `item-without-provenance`).
    """
    if "prov" in spec:
        return [_prov_entry(p["page"], p.get("bbox", DEFAULT_BOX), p.get("charspan", span))
                for p in spec["prov"]]
    return [_prov_entry(spec.get("page", 1), spec.get("bbox", DEFAULT_BOX),
                        spec.get("charspan", span))]


def _check_keys(kind: str, index: int, spec: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(f"{kind}[{index}]: unknown spec keys {sorted(unknown)}")


def _grid(cells: list[dict[str, Any]], rows: int, cols: int) -> list[list[dict[str, Any]]]:
    """Docling's `TableData.grid`: placeholders, then every cell over the positions it spans.

    The grid holds plain cells (`list[list[TableCell]]`, docling-core 2.107.1
    `items/table/table_data.py:131`), so a rich cell enters it without its `ref`.
    """
    grid = [[{"row_span": 1, "col_span": 1,
              "start_row_offset_idx": i, "end_row_offset_idx": i + 1,
              "start_col_offset_idx": j, "end_col_offset_idx": j + 1,
              "text": "", "column_header": False, "row_header": False,
              "row_section": False, "fillable": False}
             for j in range(cols)] for i in range(rows)]
    for cell in cells:
        for i in range(min(cell["start_row_offset_idx"], rows), min(cell["end_row_offset_idx"], rows)):
            for j in range(min(cell["start_col_offset_idx"], cols), min(cell["end_col_offset_idx"], cols)):
                grid[i][j] = {k: v for k, v in cell.items() if k != "ref"}
    return grid


def _table_cell(spec: Mapping[str, Any]) -> dict[str, Any]:
    unknown = set(spec) - _CELL_KEYS
    if unknown:
        raise ValueError(f"table cell: unknown spec keys {sorted(unknown)}")
    row, col = int(spec["row"]), int(spec["col"])
    rs, cs = int(spec.get("row_span", 1)), int(spec.get("col_span", 1))
    cell: dict[str, Any] = {}
    if spec.get("bbox") is not None:
        cell["bbox"] = _box(spec["bbox"], "TOPLEFT")
    cell.update({
        "row_span": rs, "col_span": cs,
        "start_row_offset_idx": row, "end_row_offset_idx": row + rs,
        "start_col_offset_idx": col, "end_col_offset_idx": col + cs,
        "text": spec.get("text", ""),
        "column_header": bool(spec.get("column_header", False)),
        "row_header": bool(spec.get("row_header", False)),
        "row_section": bool(spec.get("row_section", False)),
        "fillable": bool(spec.get("fillable", False)),
    })
    return cell


def _graph_cell(spec: Mapping[str, Any]) -> dict[str, Any]:
    unknown = set(spec) - _GRAPH_CELL_KEYS
    if unknown:
        raise ValueError(f"graph cell: unknown spec keys {sorted(unknown)}")
    text = spec.get("text", "")
    cell = {"label": spec.get("label", "unspecified"), "cell_id": int(spec["cell_id"]),
            "text": text, "orig": spec.get("orig", text)}
    if "page" in spec or "bbox" in spec:
        cell["prov"] = _prov_entry(spec.get("page", 1), spec.get("bbox", DEFAULT_BOX),
                                   spec.get("charspan", (0, len(cell["orig"]))))
    return cell


def docling_doc(
    pages: Iterable[Sequence[float]],
    *,
    texts: Sequence[Mapping[str, Any]] = (),
    tables: Sequence[Mapping[str, Any]] = (),
    pictures: Sequence[Mapping[str, Any]] = (),
    key_value_items: Sequence[Mapping[str, Any]] = (),
    form_items: Sequence[Mapping[str, Any]] = (),
) -> dict:
    """A DoclingDocument 1.11.0, as a dict. No I/O.

    `pages`: one `(width, height)` in points per page, numbered from 1.

    Every item spec is a mapping. Common keys:
      `page` (1), `bbox` (`DEFAULT_BOX`; BOTTOMLEFT, y up, as Docling writes item boxes),
      `charspan`, or `prov` = a list of {`page`, `bbox`, `charspan`} for a multi-part item
      (`[]` for none); `content_layer` ("body"); `parent` = None (the body), "furniture"
      (the deprecated root), or `("pictures" | "tables", index)`; `group` = `(label, key)`:
      items sharing a key go into one group with that `GroupLabel`, placed where its first
      member falls; `orphan` = True: the item names the body as parent but no node lists
      it; `order`: a number that moves the item within its parent (default: its position,
      texts first, then pictures, tables, key-value and form items); `extra`: Docling
      fields written verbatim (`formatting`, `hyperlink`, `meta`, ...).
    `texts`: `label`, `orig`, `text` (Docling's text, default `orig`), and per label
      `level`, `enumerated`, `marker`, `code_language`, `kind`.
    `pictures`: `label` ("picture" or "chart"), `captions`, `references`, `footnotes`
      (indices into `texts`).
    `tables`: `label` ("table" or "document_index"), `num_rows`, `num_cols`,
      `orientation`, and `cells`: {`row`, `col`, `row_span`, `col_span`, `text`, `bbox`
      (TOPLEFT, as Docling writes cell boxes), `column_header`, `row_header`,
      `row_section`, `fillable`}. Docling's `grid` is derived as Docling derives it.
    `key_value_items`, `form_items`: `cells`: {`label`, `cell_id`, `text`, `orig`, and
      optionally `page`, `bbox`, `charspan`}; `links`: (`label`, source, target) triples.

    A label is written as given, so a negative fixture can carry one Docling would not.
    """
    doc: dict[str, Any] = {
        "schema_name": SCHEMA_NAME,
        "version": SCHEMA_VERSION,
        "name": "docling_doc",
        "furniture": {"self_ref": "#/furniture", "children": [], "content_layer": "furniture",
                      "name": "_root_", "label": "unspecified"},
        "body": {"self_ref": "#/body", "children": [], "content_layer": "body",
                 "name": "_root_", "label": "unspecified"},
        "groups": [], "texts": [], "pictures": [], "tables": [],
        "key_value_items": [], "form_items": [],
        "pages": {},
    }
    for number, (width, height) in enumerate(pages, start=1):
        doc["pages"][str(number)] = {"size": {"width": float(width), "height": float(height)},
                                     "page_no": number}

    placed: list[tuple[str, int, Mapping[str, Any]]] = []   # (list name, index, spec)

    for i, spec in enumerate(texts):
        _check_keys("texts", i, spec, _TEXT_KEYS)
        orig = spec.get("orig", "")
        label = spec["label"]
        item = {"self_ref": f"#/texts/{i}", "parent": None, "children": [],
                "content_layer": spec.get("content_layer", "body"), "label": label,
                "prov": _prov(spec, (0, len(orig))), "orig": orig, "text": spec.get("text", orig)}
        fields = dict(_TEXT_DEFAULTS.get(label, {}))
        fields.update({k: spec[k] for k in ("level", "enumerated", "marker", "code_language", "kind")
                       if k in spec})
        item.update(fields)
        item.update(spec.get("extra", {}))
        doc["texts"].append(item)
        placed.append(("texts", i, spec))

    for name, specs, allowed in (("pictures", pictures, _FLOAT_KEYS), ("tables", tables, _TABLE_KEYS)):
        for i, spec in enumerate(specs):
            _check_keys(name, i, spec, allowed)
            item = {"self_ref": f"#/{name}/{i}", "parent": None, "children": [],
                    "content_layer": spec.get("content_layer", "body"),
                    "label": spec.get("label", "picture" if name == "pictures" else "table"),
                    "prov": _prov(spec, (0, 0)),
                    "captions": [_ref(f"#/texts/{t}") for t in spec.get("captions", ())],
                    "references": [_ref(f"#/texts/{t}") for t in spec.get("references", ())],
                    "footnotes": [_ref(f"#/texts/{t}") for t in spec.get("footnotes", ())]}
            if name == "tables":
                rows, cols = int(spec.get("num_rows", 0)), int(spec.get("num_cols", 0))
                cells = [_table_cell(c) for c in spec.get("cells", ())]
                item["data"] = {"table_cells": cells, "num_rows": rows, "num_cols": cols,
                                "orientation": spec.get("orientation", "rot_0"),
                                "grid": _grid(cells, rows, cols)}
            item["annotations"] = []
            item.update(spec.get("extra", {}))
            doc[name].append(item)
            placed.append((name, i, spec))

    for name, specs, label in (("key_value_items", key_value_items, "key_value_region"),
                               ("form_items", form_items, "form")):
        for i, spec in enumerate(specs):
            _check_keys(name, i, spec, _GRAPH_KEYS)
            item = {"self_ref": f"#/{name}/{i}", "parent": None, "children": [],
                    "content_layer": spec.get("content_layer", "body"), "label": label,
                    "prov": _prov(spec, (0, 0)),
                    "captions": [], "references": [], "footnotes": [],
                    "graph": {"cells": [_graph_cell(c) for c in spec.get("cells", ())],
                              "links": [{"label": lab, "source_cell_id": int(s),
                                         "target_cell_id": int(t)}
                                        for lab, s, t in spec.get("links", ())]}}
            item.update(spec.get("extra", {}))
            doc[name].append(item)
            placed.append((name, i, spec))

    # Attach every item to its parent, in order; a group sits where its first member falls.
    holders = {"body": doc["body"], "furniture": doc["furniture"]}
    groups: dict[Any, dict[str, Any]] = {}
    ranked = sorted(enumerate(placed), key=lambda e: (e[1][2].get("order", e[0]), e[0]))
    for _, (name, i, spec) in ranked:
        item = doc[name][i]
        parent = spec.get("parent")
        if parent is None or parent in holders:
            holder = holders[parent or "body"]
        else:
            holder = doc[parent[0]][parent[1]]
        if spec.get("orphan"):
            item["parent"] = _ref(holder["self_ref"])
            continue
        if "group" in spec:
            label, key = spec["group"]
            group = groups.get((label, key))
            if group is None:
                group = {"self_ref": f"#/groups/{len(doc['groups'])}",
                         "parent": _ref(holder["self_ref"]), "children": [],
                         "content_layer": item["content_layer"], "name": "group", "label": label}
                doc["groups"].append(group)
                groups[(label, key)] = group
                holder["children"].append(_ref(group["self_ref"]))
            holder = group
        item["parent"] = _ref(holder["self_ref"])
        holder["children"].append(_ref(item["self_ref"]))
    return doc


# ====================================================================== perceived sets
#
# A perceived set is what S1's stage leaves for one source document: the scan, Docling's
# JSON, the confidence report, the reading2/1 and marks/1 sidecars and the manifest
# (FREEZE_S1 §1). Field names are carried verbatim from the schema sources named in the
# module docstring; every value below is synthetic test data.

MANIFEST_SCHEMA = "perception-manifest/1"
KERNEL = {"name": "perceive_docling", "version": "1.0.0"}
DOCLING_SCHEMA_ID = f"{SCHEMA_NAME}/{SCHEMA_VERSION}"
ORIENTATION_SCHEMA = "orientation/1"
READING2_SCHEMA = "reading2/1"
MARKS_SCHEMA = "marks/1"
RASTER_DPI = 300
OCR_SCALE = 3.0
#: S1's constant; imported from `ragix_kernels.perceive.raster` at G2.
FRAME_TOL_PT = 0.01

#: pdfium's raster size at 300 dpi per displayed page size (width, height) in points.
#: Measured, never computed (INTERFACES R-3): S3 `S3_proto/replay_20261207/rotate.log:1-3`,
#: S1 `S1_probe/probe_result_raster_modes.json`. Any other page size is refused.
MEASURED_RASTER_PX = {(595.2, 841.92): (2481, 3508), (841.92, 595.2): (3508, 2481)}

EVENT_NAMES = ("orientation-unresolved", "ocr-region-failed", "page-not-perceived",
               "reading2-page-refused", "orientation-refused")
ARTEFACT_STATUS_REASONS = {"failed": ("library-error", "invalid-output"),
                           "not-run": ("disabled", "component-missing")}
_ARTEFACT_SUFFIX = {"docling": ".json", "confidence": ".confidence.json",
                    "reading2": ".reading2.json", "marks": ".marks.json"}

#: A default this module cannot write yet, and why. Writing it raises NotImplementedError.
PENDING: dict[str, str] = {}

ORIENTATION_ARGV = ["tesseract", "<png>", "stdout", "--dpi", "300", "--psm", "0", "-l", "osd"]
READING2_ARGV = ["tesseract", "<png>", "stdout", "--dpi", "300", "-l", "fra+eng", "--psm", "1", "tsv"]


def canonical_json(value: Any) -> str:
    """S1's canonical form: saqqara's `CANONICAL_JSON` plus `allow_nan=False`, no newline."""
    return json.dumps(value, allow_nan=False, **CANONICAL_JSON)


def sha256_hex(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def argv_sha256(argv: Sequence[str]) -> str:
    """SHA-256 of the canonical JSON of the argv list, image argument `"<png>"` (INTERFACES §7.1)."""
    return sha256_hex(canonical_json(list(argv)))


def _synthetic_sha(label: str) -> str:
    """A stand-in hash for bytes a fixture does not have (weights, traineddata)."""
    return sha256_hex(f"SYNTHETIC {label}")


def pixel_sha256(mode: str, width_px: int, height_px: int, data: bytes) -> str:
    """INTERFACES R-10, written inline. Replaced by S1's `raster.pixel_sha256` import at G2."""
    channels = {"L": 1, "RGB": 3}[mode]
    if len(data) != width_px * height_px * channels:
        raise ValueError(f"{mode} {width_px}x{height_px}: {len(data)} bytes")
    digest = hashlib.sha256(f"{mode}\0{width_px}\0{height_px}\0".encode("ascii"))
    digest.update(data)
    return digest.hexdigest()


@functools.lru_cache(maxsize=None)
def white_pixel_sha256(mode: str, width_px: int, height_px: int) -> str:
    """R-10 of a uniform white raster, hashed row by row (the same bytes as `pixel_sha256`)."""
    channels = {"L": 1, "RGB": 3}[mode]
    digest = hashlib.sha256(f"{mode}\0{width_px}\0{height_px}\0".encode("ascii"))
    row = b"\xff" * (width_px * channels)
    for _ in range(height_px):
        digest.update(row)
    return digest.hexdigest()


def raster_px(width_pt: float, height_pt: float) -> tuple[int, int]:
    try:
        return MEASURED_RASTER_PX[(float(width_pt), float(height_pt))]
    except KeyError:
        raise ValueError(f"no measured raster size for a {width_pt} x {height_pt} pt page; "
                         f"measured: {sorted(MEASURED_RASTER_PX)}") from None


# ------------------------------------------------------------------ confidence report

_SCORE_KEYS = ("parse_score", "layout_score", "table_score", "ocr_score")


def _nanmean(values: Sequence[float | None]) -> float | None:
    finite = [v for v in values if v is not None]
    return sum(finite) / len(finite) if finite else None


def _nanquantile(values: Sequence[float | None], q: float) -> float | None:
    """numpy's `nanquantile`, method "linear", including its two-sided interpolation."""
    finite = sorted(v for v in values if v is not None)
    if not finite:
        return None
    index = q * (len(finite) - 1)
    below = math.floor(index)
    above = min(below + 1, len(finite) - 1)
    t = index - below
    a, b = finite[below], finite[above]
    diff = b - a
    return b - diff * (1 - t) if t >= 0.5 else a + diff * t


def _grade(score: float | None) -> str:
    if score is None:
        return "unspecified"
    if score < 0.5:
        return "poor"
    if score < 0.8:
        return "fair"
    if score < 0.9:
        return "good"
    return "excellent"


def _page_confidence(scores: Mapping[str, float | None]) -> dict[str, Any]:
    values = [scores.get(k) for k in ("ocr_score", "table_score", "layout_score", "parse_score")]
    mean, low = _nanmean(values), _nanquantile(values, 0.05)
    out = {k: scores.get(k) for k in _SCORE_KEYS}
    out.update(mean_grade=_grade(mean), low_grade=_grade(low), mean_score=mean, low_score=low)
    return out


def confidence_report(pages: Mapping[int, Mapping[str, float | None]]) -> dict[str, Any]:
    """Docling's `ConfidenceReport` as S1 writes it (strict JSON, NaN → null).

    Per page the four scores (None = NaN); the derived fields follow docling 2.150.1:
    page `mean_score` = nanmean, `low_score` = nanquantile 0.05 (`datamodel/base_models.py:
    723-791`); document `layout_score`, `table_score`, `ocr_score` = nanmean over pages,
    `parse_score` = nanquantile 0.1 (`pipeline/standard_pdf_pipeline.py:1260-1280`), and
    `mean_score`/`low_score` = nanmean of the pages' (`base_models.py:836-860`).
    """
    per_page = {str(n): _page_confidence(pages[n]) for n in sorted(pages)}
    rows = [pages[n] for n in sorted(pages)]
    doc = {"layout_score": _nanmean([r.get("layout_score") for r in rows]),
           "parse_score": _nanquantile([r.get("parse_score") for r in rows], 0.1),
           "table_score": _nanmean([r.get("table_score") for r in rows]),
           "ocr_score": _nanmean([r.get("ocr_score") for r in rows])}
    mean = _nanmean([p["mean_score"] for p in per_page.values()])
    low = _nanmean([p["low_score"] for p in per_page.values()])
    doc.update(mean_grade=_grade(mean), low_grade=_grade(low), mean_score=mean, low_score=low,
               pages=per_page)
    return doc


#: Page scores when a fixture gives none: parse and table unmeasured, as S1 and S2 saw on
#: every probe page (G1_S1_perceive.md §3.1).
DEFAULT_PAGE_SCORES = {"layout_score": 0.85, "ocr_score": 0.95, "parse_score": None,
                       "table_score": None}


# ------------------------------------------------------------------ the source PDF

def _pdf_number(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text or "0"


def _pdf_file(objects: list[bytes], info: str) -> bytes:
    """Assemble numbered objects (1 = catalog) plus an /Info dictionary, with an xref table."""
    objects = objects + [f"<< /Title ({info}) /Producer (SYNTHETIC test fixture) >>".encode("ascii")]
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")
    out += b"".join(f"{o:010d} 00000 n \n".encode("ascii") for o in offsets)
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info {len(objects)} 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode("ascii")
    return bytes(out)


def _stream(payload: bytes, extra: str = "") -> bytes:
    return f"<< /Length {len(payload)}{extra} >>\nstream\n".encode("ascii") + payload + b"\nendstream"


def source_pdf(pages: Sequence[Sequence[float]], rotations: Sequence[int] = ()) -> bytes:
    """A blank PDF: one page per displayed (width, height), with its `/Rotate` (default 0).

    The MediaBox is the unrotated page, so `/Rotate` 90 or 270 swaps its sides.
    """
    rotations = list(rotations) + [0] * (len(pages) - len(rotations))
    count = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(count))
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{kids}] /Count {count} >>".encode("ascii")]
    for i, ((width, height), rotate) in enumerate(zip(pages, rotations)):
        w, h = (height, width) if rotate in (90, 270) else (width, height)
        objects.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_pdf_number(w)} "
                        f"{_pdf_number(h)}] /Rotate {int(rotate)} /Resources << >> "
                        f"/Contents {4 + 2 * i} 0 R >>").encode("ascii"))
        objects.append(_stream(b""))
    return _pdf_file(objects, "SYNTHETIC scan stand-in")


# ------------------------------------------------------------------ manifest parts

_TESSERACT_VERSION = "5.3.4"
_TESSDATA = {lang: _synthetic_sha(f"tessdata {lang}") for lang in ("eng", "fra", "osd")}
#: The reference build's `raster.renderer_info()`, verbatim: `pdfium` is `str(PDFIUM_INFO)`,
#: origin included (GC20; S1 probe record `probe_result_raster_modes_r10.json:186`).
_RENDERER = {"renderer": "pypdfium2", "renderer_version": "5.15.2",
             "pdfium": "159.0.8149.0@sourcebuild-toolchained"}
_MODEL_LOCK = sorted(
    ({"repo_id": repo, "commit": _synthetic_sha(f"commit {repo}")[:40],
      "files": {"model.safetensors": _synthetic_sha(f"weights {repo}")}}
     for repo in ("docling-project/docling-layout-heron", "docling-project/docling-models")),
    key=lambda entry: entry["repo_id"])


def perception_options(*, marks_enabled: bool = True, reading2_enabled: bool = True) -> dict:
    """S1's `options`, nested, every hashed key with its default (FREEZE_S1 §1; draft §2.3;
    INTERFACES §7.1 C13 adds `ocr.mode` and `ocr.replace_broken_text_layer`)."""
    return {"device": "cpu", "threads": 4,
            "marks": {"enabled": marks_enabled},
            "models": {"lock": [dict(e, files=dict(e["files"])) for e in _MODEL_LOCK]},
            "ocr": {"engine": "tesseract-cli", "langs": ["fra", "eng"], "psm": None, "scale": OCR_SCALE,
                    "mode": "pdf_aware_layout_regions", "replace_broken_text_layer": False},  # C13
            "orientation": {"argv_sha256": argv_sha256(ORIENTATION_ARGV)},
            "pages": {"first": 1, "last": None},
            "reading2": {"argv_sha256": argv_sha256(READING2_ARGV), "enabled": reading2_enabled},
            "table": {"mode": "accurate"}}


def _osd_block(calls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The page's `osd`, its summary derived from the calls (INTERFACES §7.1)."""
    entries = []
    for call in calls:
        entry = {"region": int(call["region"]), "box": [float(v) for v in call["box"]]}
        left, top, right, bottom = entry["box"]
        entry["image_px"] = list(call.get("image_px", (round((right - left) * OCR_SCALE),
                                                       round((bottom - top) * OCR_SCALE))))
        entry["status"] = call.get("status", "ok")
        if entry["status"] == "ok":
            entry["content_rotation"] = call.get("content_rotation", 0)
            entry["confidence"] = call.get("confidence", 17.32)
        entries.append(entry)
    ok = [e for e in entries if e["status"] == "ok"]
    angles: dict[str, int] = {}
    for e in ok:
        angles[str(e["content_rotation"])] = angles.get(str(e["content_rotation"]), 0) + 1
    shared = len(angles) == 1
    return {"regions": len(entries), "ok": len(ok), "failed": len(entries) - len(ok),
            "angles": angles, "osd_rotation": ok[0]["content_rotation"] if ok and shared else None,
            "osd_resolved": bool(entries) and len(ok) == len(entries) and shared,
            "region_frame": {"origin": "top-left", "unit": "pt", "frame": "docling-page (displayed)"},
            "calls": entries}


def _orientation(content_rotation: int = 0) -> dict[str, Any]:
    """An `ok` orientation/1 reading. Tesseract's "Orientation in degrees" is the
    counter-clockwise complement of "Rotate" (probe C′: "270 / Rotate 90", draft §3.7)."""
    return {"schema": ORIENTATION_SCHEMA, "content_rotation": content_rotation,
            "confidence": 17.32,
            "tesseract": {"orientation_deg": (360 - content_rotation) % 360,
                          "rotate": content_rotation, "script": "Latin", "script_confidence": 11.67},
            "argv_sha256": argv_sha256(ORIENTATION_ARGV), "status": "ok"}


def _agreement(osd: Mapping[str, Any], orientation: Mapping[str, Any]) -> dict[str, Any]:
    """`orientation_agreement`; `page` is null iff the page has no OSD region (S1, point 7)."""
    agree, disagree, unresolved = [], [], []
    for call in osd["calls"]:
        if call["status"] != "ok":
            unresolved.append(call["region"])
        elif call["content_rotation"] == orientation["content_rotation"]:
            agree.append(call["region"])
        else:
            disagree.append(call["region"])
    if not osd["calls"]:
        page = None
    elif unresolved or len(osd["angles"]) > 1 or orientation["status"] != "ok":
        page = "unresolved"
    elif disagree:
        page = "disagree"
    else:
        page = "agree"
    return {"page": page, "agree": agree, "disagree": disagree, "unresolved": unresolved}


def manifest_page(number: int, size: Sequence[float], *, rotate: int = 0,
                  osd_calls: Sequence[Mapping[str, Any]] = (),
                  scores: Mapping[str, float | None] | None = None) -> dict[str, Any]:
    """One `pages[]` entry of the manifest (FREEZE_S1 §1 `page`; draft §3.3)."""
    width, height = (float(v) for v in size)
    width_px, height_px = raster_px(width, height)
    unrotated = [0.0, 0.0, height, width] if rotate in (90, 270) else [0.0, 0.0, width, height]
    osd = _osd_block(osd_calls)
    orientation = _orientation()
    return {"page": number, "status": "perceived",
            "page_box": "crop", "page_box_rect": list(unrotated), "mediabox": list(unrotated),
            "rotate": rotate, "rotation_applied": rotate,
            "width_pt": width, "height_pt": height, "size_pt": [width, height],
            "rasters": [{"role": role, "mode": mode, "width_px": width_px, "height_px": height_px,
                         "raster_dpi": RASTER_DPI,
                         "pixel_sha256": white_pixel_sha256(mode, width_px, height_px)}
                        for role, mode in (("display-rgb", "RGB"), ("display-l", "L"))],
            "osd": osd, "orientation": orientation,
            "orientation_agreement": _agreement(osd, orientation),
            "ocr_region_failed": 0,
            "confidence": {k: (scores or DEFAULT_PAGE_SCORES).get(k) for k in
                           ("layout_score", "ocr_score", "parse_score", "table_score")}}


# ------------------------------------------------------------------ reading2/1

_TSV_HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"


def tesseract_tsv(width_px: int, height_px: int, words: Sequence[Mapping[str, Any]]) -> str:
    """The TSV Tesseract prints for `words` (level-1 page row, then one level-5 row per word)."""
    rows = [_TSV_HEADER, f"1\t1\t0\t0\t0\t0\t0\t0\t{width_px}\t{height_px}\t-1\t"]
    for w in words:
        left, top, right, bottom = w["bbox"]
        rows.append(f"5\t1\t{w['block']}\t{w['par']}\t{w['line']}\t{w['word']}\t{left}\t{top}\t"
                    f"{right - left}\t{bottom - top}\t{w['conf']}\t{w['text']}")
    return "\n".join(rows) + "\n"


def reading2_doc(source_sha256: str, pages: Sequence[Mapping[str, Any]],
                 words: Mapping[int, Sequence[Mapping[str, Any]]] | None = None,
                 tsv: Mapping[int, str] | None = None,
                 rotation_applied: Mapping[int, int] | None = None) -> dict[str, Any]:
    """reading2/1 (FREEZE_S1 §1; INTERFACES §7.1), its page frames from manifest `pages`.

    `words`: per page, {`block`, `par`, `line`, `word`, `text`, `conf`, `bbox` [l, t, r, b] px}.
    `tsv`: per page, the TSV text whose SHA-256 is `tsv_sha256` (default: `tesseract_tsv`).
    `rotation_applied`: per page, a frame rotation to declare instead of the manifest's
    (a negative fixture, K10.23).
    """
    words, tsv, rotation_applied = words or {}, tsv or {}, rotation_applied or {}
    doc: dict[str, Any] = {
        "schema": READING2_SCHEMA, "source_sha256": source_sha256,
        "engine": "tesseract", "engine_version": _TESSERACT_VERSION, "psm": 1, "langs": ["fra", "eng"],
        "argv": list(READING2_ARGV), "argv_sha256": argv_sha256(READING2_ARGV),
        "tessdata": dict(_TESSDATA),
        "raster": {"role": "display-l", **_RENDERER, "raster_dpi": RASTER_DPI, "mode": "L",
                   "frame": "display", "crop": "cropbox"},
        "env": {"OMP_THREAD_LIMIT": "1", "TESSDATA_PREFIX": None},
    }
    # Hashed: every top-level field except `source_sha256` (and `options_sha256`, `pages`).
    doc["options_sha256"] = sha256_hex(canonical_json(
        {k: v for k, v in doc.items() if k != "source_sha256"}))
    doc["pages"] = []
    for page in pages:
        n = page["page"]
        grey = next(r for r in page["rasters"] if r["role"] == "display-l")
        page_words = [dict(w, bbox=list(w["bbox"])) for w in words.get(n, ())]
        text = tsv.get(n, tesseract_tsv(grey["width_px"], grey["height_px"], page_words))
        orientation = page["orientation"]
        doc["pages"].append({
            "page": n, "status": "read",
            "frame": {"origin": "top-left", "unit": "px", "raster_dpi": grey["raster_dpi"],
                      "width_px": grey["width_px"], "height_px": grey["height_px"],
                      "width_pt": page["width_pt"], "height_pt": page["height_pt"],
                      "rotation_applied": rotation_applied.get(n, page["rotation_applied"]),
                      "pixel_sha256": grey["pixel_sha256"]},
            "orientation_ref": {"argv_sha256": orientation["argv_sha256"],
                                "content_rotation": orientation["content_rotation"],
                                "status": orientation["status"]},
            "tsv_sha256": sha256_hex(text),
            "words": page_words})
    return doc


# ------------------------------------------------------------------ marks/1

#: S3's default top-level fields of marks/1, copied byte for byte from S3's canonical example as
#: regenerated for the angle guard (workspace evidence, not in the repository:
#: `base/WP_SCAN/G2_prep/S3_marks_example_gc41/marks_example.json`, sha256 `fc043f7356fb2fd7`;
#: `make_example.py` `8ceea0105548f5ac`; INTERFACES §7.1 C8-C10, GC41 (6), v1.0.112). Against the
#: copy before it (the GC10 example `285f54569cbfea0e`), two keys: `options.orientation.word_order_guard`
#: (S3 `857da12`) and `raster.pdfium` (GC20). Provisional, as S3 marks it.
MARKS_DEFAULTS: dict[str, Any] = json.loads(r'''
{
 "dependencies": {
  "numpy": "2.5.5",
  "opencv": "4.14.0",
  "tessdata": {
   "eng": "a462933f54db42154daad78d521e97b4bdc52b998e32928329e1c8ab5cefdf2e"
  },
  "tesseract": "5.3.4"
 },
 "detectors": {
  "checkbox": "0.1.0",
  "counter": "0.1.0",
  "layers": "0.1.0",
  "line": "0.1.0",
  "redaction": "0.1.0",
  "signature": "0.1.0",
  "stamp": "0.1.0"
 },
 "limits": {
  "max_components_per_page": 100000,
  "max_pixels_per_page": 89478485
 },
 "options": {
  "checkbox": {
   "approx_eps": 0.06,
   "aspect": [
    0.8,
    1.25
   ],
   "confidence": {
    "C1-inner-fill": 0.9,
    "C2-inner-empty": 0.9
   },
   "inner_margin": 0.22,
   "selected_min": 0.1,
   "size_pt": [
    8.0,
    20.0
   ],
   "solid_box_min": 0.85,
   "square_tol_deg": 3.0,
   "unselected_max": 0.03
  },
  "counter": {
   "band_frac": 0.08,
   "confidence": {
    "P1-labelled": 0.95,
    "P2-bare": 0.85,
    "P3-n-only": 0.7
   },
   "patterns": {
    "P1-labelled": "(?i)\\b(?:page|p\\.|folio|pg\\.?)\\s*(\\d{1,4})\\s*(?:/|of|sur|de)\\s*(\\d{1,4})\\b",
    "P2-bare": "(?<![\\d/])(\\d{1,4})\\s*/\\s*(\\d{1,4})(?![\\d/])",
    "P3-n-only": "(?<![\\d/])(\\d{1,4})(?![\\d/])",
    "unparsed": "\\d+\\s*/\\s*\\d+"
   },
   "psm": 6
  },
  "ink": {
   "blur_sigma_px": 1.5,
   "colour": {
    "min_chroma": 18.0,
    "min_dL": 6.0
   },
   "dark": {
    "max_chroma": 18.0,
    "min_dL": 35.0
   },
   "lab": "opencv-u8",
   "light": {
    "halo_px": 7,
    "max_chroma": 12.0,
    "max_dL": 30.0,
    "min_dL": 3.0
   },
   "paper": {
    "scale": 0.25,
    "smooth_px": 15,
    "window_px": 15
   }
  },
  "line": {
   "above_min": 0.3,
   "band_h": 0.3,
   "below_min": 0.3,
   "confidence": {
    "L2-ink-above-and-below": 0.8
   },
   "kernel_h": 4.0,
   "max_thickness_h": 0.5,
   "text_dilate_px": 3,
   "underline_below_max": 0.1
  },
  "non_axis_deg": 8.0,
  "ocr": {
   "dpi": 300,
   "engine": "tesseract",
   "langs": [
    "eng"
   ]
  },
  "orientation": {
   "min_conf": 0.0,
   "word_order_guard": true
  },
  "redaction": {
   "confidence": {
    "R3": 0.85
   },
   "knockout_min_holes": 3,
   "min_height_h": 0.8,
   "min_width_h": 3.0,
   "open_h": 0.6,
   "solidity_min": 0.95
  },
  "signature": {
   "colour_fill_max": 0.2,
   "confidence": {
    "SG1-colour-stroke": 0.6,
    "SG2-dark-stroke": 0.5
   },
   "dark": {
    "fill_max": 0.15,
    "min_height_h": 1.5,
    "min_width_h": 3.0
   }
  },
  "skew": {
   "range_deg": 3.0,
   "row_close_px": 41,
   "scale": 0.25,
   "step_deg": 0.1
  },
  "stamp": {
   "border": {
    "canny": [
     50,
     150
    ],
    "hough_threshold": 80,
    "max_gap_px": 8,
    "min_len_add_px": 20,
    "min_len_frac": 0.5,
    "min_segments": 2
   },
   "colour": {
    "close_px": 25,
    "min_area_px": 4000,
    "open_px": 3
   },
   "confidence": {
    "ST1-light-layer-region": 0.8,
    "ST2-colour-border-segments": 0.9,
    "ST3-colour-text-read": 0.8,
    "ST4-dark-border-segments": 0.85
   },
   "dark_border": {
    "canny": [
     50,
     150
    ],
    "group_radius_px": 900,
    "hough_threshold": 120,
    "max_gap_px": 12,
    "min_len_px": 200,
    "min_segments": 2,
    "pair_tol_deg": 2.0
   },
   "light": {
    "close_px": 41,
    "min_area_px": 60000,
    "open_px": 3
   },
   "merge": {
    "angle_tol_deg": 4.0,
    "offset_frac": 0.5
   },
   "text_read": {
    "min_alnum": 4,
    "min_mean_conf": 60.0,
    "psm": 6,
    "try_flip_180": true
   }
  },
  "text_height": {
   "max_px": 200,
   "min_px": 8
  }
 },
 "raster": {
  "crop": "cropbox",
  "frame": "display",
  "mode": "RGB",
  "pdfium": "159.0.8149.0@sourcebuild-toolchained",
  "raster_dpi": 300,
  "renderer": "pypdfium2",
  "renderer_version": "5.15.2",
  "role": "display-rgb"
 }
}
''')
#: The detectors that examine candidates (`layers` examines none; S3's example, §3).
MARKS_EXAMINING = ("stamp", "checkbox", "line", "redaction", "signature", "counter")


def _q(value: float) -> float:
    """0.01 pt, as marks/1 writes coordinates (D3)."""
    return round(value, 2) + 0.0


def marks_options_sha256(marks: Mapping[str, Any]) -> str:
    """S3's hash: canonical JSON of {dependencies, detectors, limits, options, raster} (C8)."""
    return sha256_hex(canonical_json({k: marks[k] for k in
                                      ("dependencies", "detectors", "limits", "options", "raster")}))


#: The reason of the page refusal S3 writes when a frame's `content_rotation` is null (FREEZE_S3 :38).
ROTATION_UNRESOLVED = "content-rotation-unresolved"


def word_order_of(page: Mapping[str, Any],
                  word_order: tuple[int | None, str | None] | None = None) -> tuple[int | None, str | None]:
    """`word_order_rotation` and `word_order_check` of a marks/1 frame (GC41 (6); v1.0.67's one
    definition for S1's manifest and marks/1): S1's page entry's when it has them (a manifest written
    after pre-orientation, GC45 Q4); else `word_order`, as the test states it; else S1's value for a
    page with no words (`preorient.page_decision`): no direction, and `unavailable` when orientation/1
    is ok, null when it is not."""
    if "word_order_check" in page:
        return page["word_order_rotation"], page["word_order_check"]
    if word_order is not None:
        return word_order
    return None, ("unavailable" if page["orientation"]["status"] == "ok" else None)


def marks_frame(page: Mapping[str, Any], skew_deg: float = 0.0, *,
                word_order: tuple[int | None, str | None] | None = None, guard: bool = True) -> dict[str, Any]:
    """A marks/1 page frame from S1's manifest page entry: the `display-rgb` raster's sizes and
    pixel hash, the page's rotation, orientation/1 copied (`content_rotation_source` C10), and the
    word-order check (`word_order_of`). As S3 writes it (`marks.frame.rotation_fields` at `857da12`):
    `content_rotation` is orientation/1's angle, null when orientation/1 is not ok, or when the check
    is `disagree` and `guard` (`orientation.word_order_guard`, default true) is on;
    `content_rotation_conf` is orientation/1's confidence, verbatim, in every case."""
    rgb = next(r for r in page["rasters"] if r["role"] == "display-rgb")
    orientation = page["orientation"]
    direction, check = word_order_of(page, word_order)
    kept = orientation["status"] == "ok" and not (guard and check == "disagree")
    return {"origin": "top-left", "unit": "pt", "width_pt": page["width_pt"],
            "height_pt": page["height_pt"], "width_px": rgb["width_px"], "height_px": rgb["height_px"],
            "raster_dpi": rgb["raster_dpi"], "pixel_sha256": rgb["pixel_sha256"],
            "rotation_applied": page["rotation_applied"],
            "content_rotation": orientation["content_rotation"] if kept else None,
            "content_rotation_conf": orientation["confidence"],
            "content_rotation_source": "orientation/1", "skew_deg": skew_deg,
            "word_order_rotation": direction, "word_order_source": "reading2/1", "word_order_check": check}


def rotation_refusal(page: Mapping[str, Any], frame: Mapping[str, Any]) -> dict[str, Any] | None:
    """S3's `content-rotation-unresolved` refusal for a frame whose angle is null, with the signals of
    `rotation_fields`: S1's status when orientation/1 is not ok; else orientation/1's status, angle and
    confidence, and the direction the guard read. None when the angle is kept."""
    if frame["content_rotation"] is not None:
        return None
    orientation = page["orientation"]
    if orientation["status"] != "ok":
        signals: dict[str, Any] = {"orientation_status": orientation["status"]}
    else:
        signals = {"orientation_status": "ok", "orientation_rotation": orientation["content_rotation"],
                   "orientation_conf": orientation["confidence"],
                   "word_order_rotation": frame["word_order_rotation"]}
    return {"reason": ROTATION_UNRESOLVED, "signals": signals}


def stamp_mark(page: Mapping[str, Any], centre: Sequence[float], *, length: float = 160.0,
               height: float = 48.0, angle_deg: float = 25.0, skew_deg: float = 0.0) -> dict[str, Any]:
    """One `stamp` mark built by S3's recipe (`make_example.py`): an oriented rectangle about
    `centre` (top-left frame, pt), the other fields as in S3's example mark."""
    frame = marks_frame(page, skew_deg)
    t = math.radians(angle_deg)
    d, n = (math.cos(t), -math.sin(t)), (math.sin(t), math.cos(t))
    a, b = length / 2, height / 2
    cx, cy = centre
    polygon = [[_q(cx + u * d[0] + v * n[0]), _q(cy + u * d[1] + v * n[1])]
               for u, v in ((-a, -b), (a, -b), (a, b), (-a, b))]
    bbox = [min(p[0] for p in polygon), min(p[1] for p in polygon),
            max(p[0] for p in polygon), max(p[1] for p in polygon)]
    version = MARKS_DEFAULTS["detectors"]["stamp"]
    delta = (angle_deg - skew_deg) % 90.0
    return {
        "mark_id": sha256_hex(canonical_json([frame["pixel_sha256"], page["page"], "stamp", polygon,
                                              "stamp", version])),
        "kind": "stamp", "bbox": bbox, "polygon": polygon, "angle_deg": angle_deg, "layer": "colour",
        "colour": {"mean_rgb": [196.4, 52.1, 48.7], "mean_lab": [44.9, 56.34, 36.55], "chroma": 67.15},
        "contrast_dL": 52.65,
        "extent": round(length / math.hypot(frame["width_pt"], frame["height_pt"]), 4),
        "bordered": True, "text": "VALIDÉ", "text_source": "layer-crop", "text_engine": "tesseract",
        "text_conf": 71.5, "detector": "stamp", "detector_version": version,
        "rule": "ST2-colour-border-segments",
        "confidence": MARKS_DEFAULTS["options"]["stamp"]["confidence"]["ST2-colour-border-segments"],
        "signals": {"region_area_px": 61234, "fill": 0.214, "border_segments": 4,
                    "pairs": {"parallel": 2, "perpendicular": 4},
                    "axis_deviation_deg": round(min(delta, 90.0 - delta), 2), "fragments": 1,
                    "read_flip_180": False, "read_alnum": 6,
                    "thresholds": {"min_segments": 2, "non_axis_deg": 8.0}},
    }


#: marks/1 kind -> the detector that types it (S3's detector names, `MARKS_EXAMINING`).
MARK_DETECTOR = {"stamp": "stamp", "checkbox": "checkbox", "strike_through": "line",
                 "redaction_box": "redaction", "signature_zone": "signature", "page_counter": "counter"}
_DARK_INK = {"mean_rgb": [24.0, 24.0, 26.0], "mean_lab": [8.71, 0.42, -1.29], "chroma": 1.36}


def axis_mark(page: Mapping[str, Any], kind: str, box: Sequence[float], rule: str,
              **fields: Any) -> dict[str, Any]:
    """One axis-aligned mark of `kind` over `box` (l, t, r, b, top-left pt), typed by `rule`.

    Every common field of marks/1 (FREEZE_S3 :15) is written; `fields` are the kind's own
    (:16). Text is null: S3 reads text on stamps only, and never on redactions or signatures.
    The confidence is the rule's declared value in S3's defaults.
    """
    frame = marks_frame(page)
    left, top, right, bottom = (_q(v) for v in box)
    polygon = [[left, top], [right, top], [right, bottom], [left, bottom]]   # clockwise from top-left
    detector = MARK_DETECTOR[kind]
    version = MARKS_DEFAULTS["detectors"][detector]
    colour = fields.pop("colour", _DARK_INK)
    return {
        "mark_id": sha256_hex(canonical_json([frame["pixel_sha256"], page["page"], kind, polygon,
                                              detector, version])),
        "kind": kind, "bbox": [left, top, right, bottom], "polygon": polygon, "angle_deg": 0.0,
        "layer": fields.pop("layer", "dark"), "colour": colour, "contrast_dL": 86.5,
        "extent": round(math.hypot(right - left, bottom - top)
                        / math.hypot(frame["width_pt"], frame["height_pt"]), 4),
        "bordered": fields.pop("bordered", None), "text": None, "text_source": None,
        "text_engine": None, "text_conf": None, "detector": detector, "detector_version": version,
        "rule": rule, "confidence": MARKS_DEFAULTS["options"][detector]["confidence"][rule],
        "signals": fields.pop("signals", {}), **fields,
    }


def every_kind_marks(page: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One mark of each marks/1 kind, right of x = 340 pt or in the foot band, so clear of
    every item placed at `DEFAULT_BOX` (GC15 v1.0.6: page_mark's reverse direction, K10.7)."""
    return [
        stamp_mark(page, (460.0, 300.0)),
        axis_mark(page, "checkbox", (350.0, 400.0, 362.0, 412.0), "C1-inner-fill", bordered=True,
                  state="selected", fill_inner=0.62, fill_box=0.31),
        axis_mark(page, "strike_through", (350.0, 450.0, 500.0, 454.0), "L2-ink-above-and-below",
                  segment=[350.0, 452.0, 500.0, 452.0], ink_above=0.45, ink_below=0.41),
        axis_mark(page, "redaction_box", (350.0, 500.0, 500.0, 520.0), "R3",
                  solidity_oriented=0.99, knockout_holes=0),
        axis_mark(page, "signature_zone", (350.0, 560.0, 520.0, 600.0), "SG1-colour-stroke",
                  layer="colour", colour={"mean_rgb": [32.0, 48.0, 140.0],
                                          "mean_lab": [24.1, 22.8, -52.3], "chroma": 57.05}),
        axis_mark(page, "page_counter", (270.0, 800.0, 325.0, 812.0), "P1-labelled",
                  n=1, N=1, pattern="Page {n}/{N}", band="foot", raw="Page 1/1"),
    ]


def marks_doc(source_sha256: str, pages: Sequence[Mapping[str, Any]],
              marks: Mapping[int, Sequence[Mapping[str, Any]]] | None = None, *,
              word_order: Mapping[int, tuple[int | None, str | None]] | None = None,
              guard: bool = True) -> dict[str, Any]:
    """marks/1 over S1's manifest pages: S3's defaults, a frame per page, the given marks.

    `examined` counts each mark as one typed candidate of its detector; `status` is `MARKS`
    when any page has a mark, else `NO_MARKS_FOUND`. `word_order`: per page, the word-order
    check's (direction, check) when S1's page entry does not carry it (`word_order_of`). `guard`
    is `options.orientation.word_order_guard`, hashed into `options_sha256`. A page whose angle is
    null lists `rotation_refusal`; its marks are the caller's, so S3's rules for such a page (no
    page counter, no strike-through, no mark text) are the caller's to keep.
    """
    marks, word_order = marks or {}, word_order or {}
    doc: dict[str, Any] = {"schema": MARKS_SCHEMA, "source_sha256": source_sha256,
                           **json.loads(json.dumps(MARKS_DEFAULTS))}
    doc["options"]["orientation"]["word_order_guard"] = guard
    doc["options_sha256"] = marks_options_sha256(doc)
    doc["pages"] = []
    for page in pages:
        frame = marks_frame(page, word_order=word_order.get(page["page"]), guard=guard)
        refusal = rotation_refusal(page, frame)
        found = [dict(m) for m in marks.get(page["page"], ())]
        found.sort(key=lambda m: (m["kind"], m["bbox"][1], m["bbox"][0], m["mark_id"]))
        examined = {name: {"candidates": 0, "typed": 0, "undecided": 0, "dropped": {}}
                    for name in MARKS_EXAMINING}
        for m in found:
            examined[m["detector"]]["candidates"] += 1
            examined[m["detector"]]["typed"] += 1
        doc["pages"].append({"page": page["page"], "frame": frame, "marks": found,
                             "undecided": [], "examined": examined,
                             "refusals": [refusal] if refusal is not None else []})
    doc["status"] = "MARKS" if any(p["marks"] for p in doc["pages"]) else "NO_MARKS_FOUND"
    return doc


# ------------------------------------------------------------------ the set

def _check_status(role: str, entry: Mapping[str, Any]) -> None:
    status, reason = entry.get("status"), entry.get("reason")
    if status not in ARTEFACT_STATUS_REASONS or reason not in ARTEFACT_STATUS_REASONS[status]:
        raise ValueError(f"artefact {role}: {status}/{reason} is not in FREEZE_S1's vocabulary")


def write_perceived_set(target: Path | str, doc: Mapping[str, Any] | None, *,
                        marks: Mapping[str, Any] | None = None,
                        reading2: Mapping[int, Sequence[Mapping[str, Any]]] | None = None,
                        reading2_tsv: Mapping[int, str] | None = None,
                        confidence: Mapping[int, Mapping[str, float | None]] | None = None,
                        rotation_applied: Mapping[int, int] | None = None,
                        osd_calls: Mapping[int, Sequence[Mapping[str, Any]]] | None = None,
                        artefact_status: Mapping[str, Mapping[str, str]] | None = None,
                        **manifest_fields: Any) -> Path:
    """Write one perceived set under `<target>.d/` and return its manifest (suffix `.json`).

    Layout, as S1 writes it (FREEZE_S1 §1): `source.pdf` (a blank scan stand-in, one page
    per Docling page), and under `assets/perception/` each artefact named by the SHA-256 of
    its own bytes, plus `manifests/<source_sha256>.<options_sha256>.json`. No `run` section
    (outside every hash; S2 reads nothing from it). Rasters are records only, as with S1's
    default `retain.rasters: false`: white, hashed by R-10.

    `doc`: Docling's JSON, written as given; None only for a refused document.
    `marks`: a marks/1 document, written as given (canonical JSON); None for the default.
    `reading2`, `reading2_tsv`: per page, the words and the TSV text (see `reading2_doc`).
    `confidence`: per page, the four Docling scores (default `DEFAULT_PAGE_SCORES`).
    `rotation_applied`: per page, the page's `/Rotate`; the manifest, the scan and every
      generated sidecar declare it.
    `osd_calls`: per page, OSD regions {`region`, `box` [l, t, r, b] pt top-left, `status`,
      `content_rotation`, `confidence`}; default none (INTERFACES §7.1).
    `artefact_status`: {role: {`status`, `reason`}} writes that artefact `failed` or
      `not-run`, with no file and no `sha256`; `disabled` also sets its `options` switch off.
    `manifest_fields`: core fields written last, over the computed ones (`status`,
      `refusal`, ...). `status="refused"` writes S1's refused manifest: `artefacts` [],
      `pages` [], every event 0, no Docling JSON (INTERFACES §7.1).
    """
    root = Path(f"{target}.d")
    store = root / "assets" / "perception"
    (store / "manifests").mkdir(parents=True, exist_ok=True)
    statuses = {role: dict(entry) for role, entry in (artefact_status or {}).items()}
    for role, entry in statuses.items():
        if role not in _ARTEFACT_SUFFIX or role in ("docling", "confidence"):
            raise ValueError(f"artefact_status: {role} cannot fail alone (FREEZE_S1 §1)")
        _check_status(role, entry)
    refused = manifest_fields.get("status") == "refused"
    if doc is None and not refused:
        raise ValueError("doc is None: only a refused document has no Docling JSON")
    rotations = dict(rotation_applied or {})
    sizes = ([(p["size"]["width"], p["size"]["height"])
              for _, p in sorted(doc["pages"].items(), key=lambda kv: int(kv[0]))]
             if doc is not None else [(595.2, 841.92)])
    numbers = list(range(1, len(sizes) + 1))
    scan = source_pdf(sizes, [rotations.get(n, 0) for n in numbers])
    (root / "source.pdf").write_bytes(scan)
    source_sha = sha256_hex(scan)

    def disabled(role: str) -> bool:
        return statuses.get(role, {}).get("reason") == "disabled"

    options = perception_options(marks_enabled=not disabled("marks"),
                                 reading2_enabled=not disabled("reading2"))
    options_sha = sha256_hex(canonical_json(options))
    pages: list[dict[str, Any]] = []
    artefacts: list[dict[str, Any]] = []

    def store_file(role: str, text: str, schema: str | None) -> None:
        data = text.encode("utf-8")
        digest = sha256_hex(data)
        (store / f"{digest}{_ARTEFACT_SUFFIX[role]}").write_bytes(data)
        entry = {"role": role, "status": "written", "sha256": digest, "bytes": len(data)}
        if schema is not None:
            entry["schema"] = schema
        artefacts.append(entry)

    reading2_pages: list[dict[str, Any]] = []
    if not refused:
        scores = dict(confidence or {})
        pages = [manifest_page(n, sizes[n - 1], rotate=rotations.get(n, 0),
                               osd_calls=(osd_calls or {}).get(n, ()), scores=scores.get(n))
                 for n in numbers]
        store_file("docling", canonical_json(doc), DOCLING_SCHEMA_ID)
        store_file("confidence", canonical_json(confidence_report(
            {n: scores.get(n, DEFAULT_PAGE_SCORES) for n in numbers})), None)
        if "reading2" in statuses:
            artefacts.append({"role": "reading2", **statuses["reading2"]})
        else:
            sidecar = reading2_doc(source_sha, pages, reading2, reading2_tsv)
            reading2_pages = sidecar["pages"]
            store_file("reading2", canonical_json(sidecar), READING2_SCHEMA)
        if "marks" in statuses:
            artefacts.append({"role": "marks", **statuses["marks"]})
        else:
            sidecar = marks if marks is not None else marks_doc(source_sha, pages)
            store_file("marks", canonical_json(sidecar), sidecar.get("schema"))

    events = {
        "orientation-unresolved": sum(p["osd"]["failed"] for p in pages),
        "ocr-region-failed": sum(p["ocr_region_failed"] for p in pages),
        "page-not-perceived": sum(p["status"] == "not-perceived" for p in pages),
        "reading2-page-refused": sum(p["status"] in ("refused", "failed") for p in reading2_pages),
        "orientation-refused": sum(p["orientation"]["status"] in ("refused", "failed") for p in pages),
    }
    manifest = {
        "schema": MANIFEST_SCHEMA, "kernel": dict(KERNEL),
        "source": {"sha256": source_sha, "bytes": len(scan), "input_format": "pdf",
                   "pages_in_file": len(sizes)},
        "engine": {"name": "docling", "version": "2.150.1"},
        # S1's example list (G1_S1_perceive.md §3.2) less its opencv pin: that version has four
        # numeric parts, which tools/check_forbidden.py reads as an address (K0.4). The reader
        # requires only a sorted, unique `name==version` tuple (FREEZE_S2 §1).
        "components": sorted(["docling-core==2.107.1", "docling-ibm-models==4.0.4",
                              "docling-parse==7.26.0", "docling-slim==2.150.1", "pillow==13.0.0",
                              "pypdfium2==5.15.2", "torch==2.15.0+cpu"]),
        "models": [f"{e['repo_id']}@{e['commit']}" for e in _MODEL_LOCK],
        "model_files": [{"repo_id": e["repo_id"], "file": name, "bytes": 1024, "sha256": digest}
                        for e in _MODEL_LOCK for name, digest in sorted(e["files"].items())],
        "ocr": {"engine": "tesseract-cli", "version": _TESSERACT_VERSION,
                "langs": sorted(options["ocr"]["langs"]), "tessdata": dict(_TESSDATA)},
        "options": options, "options_sha256": options_sha,
        "threads": options["threads"], "device": options["device"],
        "status": "perceived", "refusal": None,
        "artefacts": artefacts, "pages": pages, "events": events,
    }
    manifest.update(manifest_fields)
    path = store / "manifests" / f"{source_sha}.{options_sha}.json"
    path.write_text(canonical_json(manifest), encoding="utf-8")
    return path


def _replace_artefact(manifest_path: Path, role: str, text: str) -> None:
    """Swap one written artefact for `text`, renaming it and updating its manifest entry.

    For negative fixtures whose producer departs from S1 (the manifest's name depends only
    on the source and the options, so it is unchanged).
    """
    store = manifest_path.parent.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next(a for a in manifest["artefacts"] if a["role"] == role)
    (store / f"{entry['sha256']}{_ARTEFACT_SUFFIX[role]}").unlink()
    data = text.encode("utf-8")
    entry["sha256"], entry["bytes"] = sha256_hex(data), len(data)
    (store / f"{entry['sha256']}{_ARTEFACT_SUFFIX[role]}").write_bytes(data)
    manifest_path.write_text(canonical_json(manifest), encoding="utf-8")


# ------------------------------------------------------------------ geometry helpers

A4 = (595.2, 841.92)
A4_LANDSCAPE = (841.92, 595.2)


def topleft(box: Sequence[float], page_height: float) -> tuple[float, float, float, float]:
    """A BOTTOMLEFT (l, t, r, b) box restated TOPLEFT on a page of the given height."""
    left, top, right, bottom = box
    return (left, page_height - top, right, page_height - bottom)


def to_px(box: Sequence[float], page: Sequence[float]) -> list[int]:
    """A TOPLEFT pt box in display-raster pixels, per axis (R-3), rounded."""
    width_px, height_px = raster_px(*page)
    sx, sy = width_px / page[0], height_px / page[1]
    left, top, right, bottom = box
    return [round(left * sx), round(top * sy), round(right * sx), round(bottom * sy)]


def _named_as_docling_names_it(doc: dict[str, Any], pages: Sequence[Sequence[float]],
                               rotations: Sequence[int] = ()) -> dict[str, Any]:
    """`name` and `origin` as Docling writes them for S1's copy `<source_sha256>.pdf`.

    `binary_hash` is a stand-in 64-bit value (the source hash's first 16 hex digits).
    """
    source_sha = sha256_hex(source_pdf(pages, rotations))
    doc["name"] = source_sha
    doc["origin"] = {"mimetype": "application/pdf", "binary_hash": int(source_sha[:16], 16),
                     "filename": f"{source_sha}.pdf"}
    return doc


# ====================================================================== the registry
#
# Each fixture takes a target path and returns the file it wrote: a perceived set's
# manifest (suffix `.json`), or the hand-written PDF of `docling_invisible_layer`.

FIXTURE_SUFFIX: dict[str, str] = {}
FIXTURES: dict[str, Any] = {}


def _fixture(suffix: str, needs_default_marks: bool = True):
    def register(build):
        build.pending = needs_default_marks and "marks" in PENDING
        FIXTURES[build.__name__] = build
        FIXTURE_SUFFIX[build.__name__] = suffix
        return build
    return register


@_fixture(".json")
def docling_minimal(target: Path) -> Path:
    """One page, a title and a paragraph; `name`/`origin` as on S1's copy (K10.1-4, .14, .17, .19)."""
    doc = docling_doc([A4], texts=[{"label": "title", "orig": "SYNTHETIC minimal"},
                                   {"label": "text", "orig": "One paragraph of text.",
                                    "bbox": (72.0, 690.0, 400.0, 670.0)}])
    return write_perceived_set(target, _named_as_docling_names_it(doc, [A4]))


_TEXT_LABELS = ("title", "section_header", "text", "paragraph", "reference", "footnote", "caption",
                "code", "formula", "page_header", "page_footer", "handwritten_text",
                "checkbox_selected", "checkbox_unselected", "marker", "empty_value", "field_key",
                "field_hint", "field_heading", "field_value", "list_item")
GROUP_LABELS = ("unspecified", "list", "ordered_list", "chapter", "section", "sheet", "slide",
                "form_area", "key_value_area", "comment_section", "inline", "picture_area")


#: A text's Docling `formatting`, every field written (FREEZE_S2 :27).
FORMATTING = {"bold": True, "italic": False, "underline": False, "strikethrough": False,
              "script": "baseline"}


def _declared_keys_as_facts(doc: dict[str, Any]) -> None:
    """GC21 (INTERFACES v1.0.8): every declared key that the reader keeps as a fact is written
    at least once on every record kind that declares it, so K10.7 holds in both directions.

    `meta` and `comments` on every item; `annotations` on a picture and a table; `captions`,
    `references`, `footnotes` on a picture, a table, the code item, the key-value and the form item; a
    rich cell (`ref`) in table 0, its item a child of the table; a graph cell's `item_ref`.
    `formatting` and `hyperlink` (FREEZE_S2 :27) on the first `text` item, as the shared text
    set declares them.
    """
    first = {}
    for item in doc["texts"]:
        first.setdefault(item["label"], item["self_ref"])
    text = doc["texts"][int(first["text"].rsplit("/", 1)[1])]
    text["formatting"] = dict(FORMATTING)
    text["hyperlink"] = "annex-1"
    links = {"captions": [_ref(first["caption"])], "references": [_ref(first["reference"])],
             "footnotes": [_ref(first["footnote"])]}
    for name in ("texts", "pictures", "tables", "key_value_items", "form_items", "field_regions",
                 "field_items"):
        for item in doc[name]:
            item["meta"] = {"summary": {"text": f"summary of {item['self_ref']}"}}
            item["comments"] = [{"$ref": first["text"], "range": [0, 1]}]
    code = next(item for item in doc["texts"] if item["label"] == "code")
    for item in (doc["pictures"][0], doc["tables"][0], code, doc["key_value_items"][0], doc["form_items"][0]):
        item.update(json.loads(json.dumps(links)))
    for item in (doc["pictures"][0], doc["tables"][0]):
        item["annotations"] = [{"kind": "misc", "content": {"note": "a deprecated list, kept"}}]
    rich = next(item for item in doc["texts"] if item["orig"] == "RICH")
    data = doc["tables"][0]["data"]
    data["table_cells"].append({**_table_cell({"row": 0, "col": 1, "text": "RICH",
                                               "bbox": topleft(DEFAULT_BOX, A4[1])}),
                                "ref": _ref(rich["self_ref"])})
    data["grid"] = _grid(data["table_cells"], data["num_rows"], data["num_cols"])
    doc["key_value_items"][0]["graph"]["cells"][1]["item_ref"] = _ref(first["field_value"])


@_fixture(".json")
def docling_every_label(target: Path) -> Path:
    """Every DocItemLabel and GroupLabel of DoclingDocument 1.11.0 (K10.7, .8, .12).

    Texts carry the 21 text labels, the list item inside the `list` group, as Docling writes
    it; each group label gathers one more text. `ordered_list` is deprecated in docling-core
    2.107.1 (`labels.py:92`), which reads it back as `list` (`items/group.py:37`); it is written
    as given, since the reader still owes it an outcome. Pictures
    `picture`, `chart`; tables `table`, `document_index`; a key-value and a form item;
    `field_region` and `field_item` in their own lists; every graph cell placed on page 1, one
    with `text` ≠ `orig`, so a `graph_cell` record emits each of its facts (GC29 (2));
    `grading_scale`, which no item
    class of docling-core 2.107.1 carries, as the last text (counted `unmapped-label`).

    K10.7 in both directions (GC29 R2, GC32, GC35, GC37): one more item of every text label, of
    each of the four other item kinds, a one-cell table and a picture sit in a `form_area` group
    of the form item, so their records emit `parent`, `group` and `groups`; the list item sits in its own
    `list` group there, since docling-core wraps a list item outside a list group in a new one
    (2.107.1, `document.py:5953`); each such text has `text` ≠ `orig` (a hyphen Docling joins),
    `formatting` and `hyperlink`; that form item has two cells and a link (`links`); the field
    region holds a field item. Table 0's rich cell has a box, so its `ref` is emitted. A hand-written
    marks/1 with one mark of each kind, clear of every item (`every_kind_marks`), so that every
    declared `page_mark` fact is emitted at G3 (GC15 v1.0.6).
    """
    texts: list[dict[str, Any]] = [
        {"label": label, "orig": label.upper(), **({"group": ("list", "list")} if label == "list_item" else {})}
        for label in _TEXT_LABELS]
    texts += [{"label": "text", "orig": f"member of {g}", "group": (g, g)} for g in GROUP_LABELS]
    texts.append({"label": "text", "orig": "RICH", "parent": ("tables", 0)})   # a rich cell's item (GC21 g)
    nested = {"parent": ("form_items", 0), "group": ("form_area", "nested")}
    texts += [{"label": label, "orig": f"{label} co- operation", "text": f"{label} cooperation", **nested,
               **({"group": ("list", "nested_list")} if label == "list_item" else {}),
               "extra": {"formatting": dict(FORMATTING), "hyperlink": "annex-2"}} for label in _TEXT_LABELS]
    texts.append({"label": "grading_scale", "orig": "GRADING SCALE"})          # last: no class holds it
    doc = docling_doc([A4], texts=texts,
                      pictures=[{"label": "picture"}, {"label": "chart"}, {"label": "picture", **nested}],
                      tables=[{"num_rows": 1, "num_cols": 2,
                               "cells": [{"row": 0, "col": 0, "text": "cell",
                                          "bbox": topleft(DEFAULT_BOX, A4[1])}]},
                              {"label": "document_index", "num_rows": 0, "num_cols": 0},
                              {"num_rows": 1, "num_cols": 1, **nested,
                               "cells": [{"row": 0, "col": 0, "text": "nested cell",
                                          "bbox": topleft(DEFAULT_BOX, A4[1])}]}],
                      key_value_items=[{"cells": [{"label": "key", "cell_id": 0, "text": "Ref", "page": 1},
                                                  {"label": "value", "cell_id": 1, "text": "A-1",
                                                   "orig": "A- 1", "page": 1}],
                                        "links": [("to_value", 0, 1)]},
                                       {**nested}],
                      form_items=[{"cells": [{"label": "checkbox", "cell_id": 0, "text": "", "page": 1}]},
                                  {"cells": [{"label": "key", "cell_id": 0, "text": "Signed", "page": 1},
                                             {"label": "value", "cell_id": 1, "text": "yes", "page": 1}],
                                   "links": [("to_value", 0, 1)], **nested}])
    region = {"self_ref": "#/field_regions/0", "parent": {"$ref": "#/body"},
              "children": [{"$ref": "#/field_items/0"}], "content_layer": "body",
              "label": "field_region", "prov": _prov({}, (0, 0))}
    item = {"self_ref": "#/field_items/0", "parent": {"$ref": "#/field_regions/0"}, "children": [],
            "content_layer": "body", "label": "field_item", "prov": _prov({}, (0, 0))}
    doc["field_regions"], doc["field_items"] = [region], [item]
    doc["body"]["children"].append({"$ref": "#/field_regions/0"})
    group = doc["form_items"][1]["parent"]["$ref"]                   # the form_area group of form 0
    doc["field_regions"].append({**region, "self_ref": "#/field_regions/1", "parent": _ref(group),
                                 "children": [_ref("#/field_items/1")], "prov": _prov({}, (0, 0))})
    doc["field_items"].append({**item, "self_ref": "#/field_items/1", "parent": _ref("#/field_regions/1"),
                               "prov": _prov({}, (0, 0))})
    doc["groups"][int(group.rsplit("/", 1)[1])]["children"].append(_ref("#/field_regions/1"))
    _declared_keys_as_facts(doc)
    page = manifest_page(1, A4)
    marks = marks_doc(sha256_hex(source_pdf([A4])), [page], {1: every_kind_marks(page)})
    return write_perceived_set(target, doc, marks=marks)


@_fixture(".json")
def docling_geometry(target: Path) -> Path:
    """Frames and boxes (K10.5, K10.6).

    Page 1 (A4, `/Rotate` 0): the same rectangle written BOTTOMLEFT (a text) and TOPLEFT
    (a table cell); a box off the 0.01 pt grid; a box above the page top (kept, counted
    `bbox-outside-page`). Page 2: A4 landscape. Page 3: displayed A4 with `/Rotate` 90.
    """
    rect = (72.0, 720.0, 300.0, 700.0)
    pages = [A4, A4_LANDSCAPE, A4]
    doc = docling_doc(pages, texts=[
        {"label": "text", "orig": "bottom-left box", "bbox": rect},
        {"label": "text", "orig": "off-grid box", "bbox": (72.004, 650.006, 300.0049, 630.0051)},
        {"label": "text", "orig": "above the page", "bbox": (72.0, 850.0, 300.0, 830.0)},
        {"label": "text", "orig": "landscape page", "page": 2, "bbox": (72.0, 500.0, 700.0, 480.0)},
        {"label": "text", "orig": "rotated page", "page": 3, "bbox": rect},
    ], tables=[{"num_rows": 1, "num_cols": 1, "bbox": rect,
                "cells": [{"row": 0, "col": 0, "text": "top-left box", "bbox": topleft(rect, A4[1])}]}])
    return write_perceived_set(target, doc, rotation_applied={3: 90})


@_fixture(".json")
def docling_text(target: Path) -> Path:
    """Text records (K10.10): `text` ≠ `orig`; a two-part item whose charspans tile `orig`;
    a two-part item whose charspans do not (`charspan-not-tiling`); non-ASCII; an empty `orig`;
    a two-part item whose spans leave out the one space that joins them, as Docling writes
    them (workspace run R7), which tiles (GC29 (1)); a two-part item that tiles and whose `text` ≠
    `orig`, so the item-level facts of a multi-part item are seen on each part (review N38)."""
    doc = docling_doc([A4, A4], texts=[
        {"label": "text", "orig": "Raw  text as read", "text": "Raw text as read"},
        {"label": "text", "orig": "continued across pages", "prov": [
            {"page": 1, "bbox": (72.0, 100.0, 300.0, 80.0), "charspan": (0, 10)},
            {"page": 2, "bbox": (72.0, 760.0, 300.0, 740.0), "charspan": (10, 22)}]},
        {"label": "text", "orig": "gap between parts", "prov": [
            {"page": 1, "bbox": (72.0, 70.0, 300.0, 50.0), "charspan": (0, 3)},
            {"page": 2, "bbox": (72.0, 730.0, 300.0, 710.0), "charspan": (8, 17)}]},
        {"label": "text", "orig": "Température 20 °C — révision β", "bbox": (72.0, 640.0, 400.0, 620.0)},
        {"label": "formula", "orig": "", "bbox": (72.0, 600.0, 200.0, 580.0)},
        {"label": "text", "orig": "joined by one space", "prov": [
            {"page": 1, "bbox": (72.0, 560.0, 300.0, 540.0), "charspan": (0, 9)},
            {"page": 2, "bbox": (72.0, 700.0, 300.0, 680.0), "charspan": (10, 19)}]},
        {"label": "text", "orig": "inter- national law", "text": "international law", "prov": [
            {"page": 1, "bbox": (72.0, 530.0, 300.0, 510.0), "charspan": (0, 6)},
            {"page": 2, "bbox": (72.0, 670.0, 300.0, 650.0), "charspan": (7, 19)}]},
    ])
    return write_perceived_set(target, doc)


@_fixture(".json")
def docling_tables(target: Path) -> Path:
    """Tables (K10.4, .11, .13): a spanning header with header flags and one uncovered
    position; a zero-cell table; a table on page 2. Then two cases seen in scan output
    (review gc32_gc37, run A): a position covered by two cells, the first spanning it
    (N40); a 1 × 1 table whose one cell is rich, with no box and text "", its `ref` naming
    a group under the table that holds a text (N41)."""
    rich = [(84.0, 600.0, 300.0, 590.0), (84.0, 580.0, 300.0, 570.0)]
    doc = docling_doc([A4, A4], texts=[
        {"label": "text", "orig": orig, "page": 2, "bbox": box, "parent": ("tables", 4),
         "group": ("unspecified", "rich cell")}
        for orig, box in zip(("Item", "Code"), rich)], tables=[
        {"num_rows": 3, "num_cols": 3, "bbox": (72.0, 720.0, 500.0, 600.0), "cells": [
            {"row": 0, "col": 0, "col_span": 2, "text": "Group", "column_header": True,
             "bbox": topleft((72.0, 720.0, 350.0, 700.0), A4[1])},
            {"row": 0, "col": 2, "text": "Unit", "column_header": True,
             "bbox": topleft((350.0, 720.0, 500.0, 700.0), A4[1])},
            {"row": 1, "col": 0, "text": "Item", "row_header": True,
             "bbox": topleft((72.0, 700.0, 200.0, 680.0), A4[1])},
            {"row": 1, "col": 1, "text": "12", "bbox": topleft((200.0, 700.0, 350.0, 680.0), A4[1])},
            {"row": 1, "col": 2, "text": "mm", "bbox": topleft((350.0, 700.0, 500.0, 680.0), A4[1])},
            {"row": 2, "col": 0, "text": "Total", "row_section": True,
             "bbox": topleft((72.0, 680.0, 200.0, 660.0), A4[1])},
            {"row": 2, "col": 2, "text": "mm", "bbox": topleft((350.0, 680.0, 500.0, 660.0), A4[1])}]},
        {"num_rows": 2, "num_cols": 2, "bbox": (72.0, 560.0, 300.0, 520.0)},
        {"num_rows": 1, "num_cols": 1, "page": 2, "bbox": (72.0, 720.0, 300.0, 700.0),
         "cells": [{"row": 0, "col": 0, "text": "page two",
                    "bbox": topleft((72.0, 720.0, 300.0, 700.0), A4[1])}]},
        {"num_rows": 1, "num_cols": 2, "page": 2, "bbox": (72.0, 680.0, 300.0, 660.0), "cells": [
            {"row": 0, "col": 0, "col_span": 2, "text": "spans both",
             "bbox": topleft((72.0, 680.0, 300.0, 660.0), A4[1])},
            {"row": 0, "col": 1, "text": "second", "bbox": topleft((200.0, 680.0, 300.0, 660.0), A4[1])}]},
        {"num_rows": 1, "num_cols": 1, "page": 2, "bbox": (72.0, 620.0, 320.0, 560.0),
         "cells": [{"row": 0, "col": 0, "text": "", "bbox": None}]}])
    doc["tables"][4]["data"]["table_cells"][0]["ref"] = _ref(doc["tables"][4]["children"][0]["$ref"])
    return write_perceived_set(target, doc)


@_fixture(".json")
def docling_scores(target: Path) -> Path:
    """Page scores and OSD regions (K10.9, K10.13), the document status `perceived`.

    Page 1: a low `ocr_score`; two OSD regions, one `failed`, covering the first paragraph
    exactly (and half of none other). Page 2: every score unmeasured (null).
    """
    first = (72.0, 720.0, 300.0, 700.0)
    second = (72.0, 300.0, 300.0, 280.0)
    doc = docling_doc([A4, A4], texts=[
        {"label": "text", "orig": "Under a failed OSD region", "bbox": first},
        {"label": "text", "orig": "Under a resolved OSD region", "bbox": second},
        {"label": "text", "orig": "Page two", "page": 2, "bbox": first}])
    return write_perceived_set(
        target, doc,
        confidence={1: {"layout_score": 0.81, "ocr_score": 0.21, "parse_score": None, "table_score": None},
                    2: {"layout_score": None, "ocr_score": None, "parse_score": None, "table_score": None}},
        osd_calls={1: [{"region": 0, "box": topleft(first, A4[1]), "status": "failed"},
                       {"region": 1, "box": topleft(second, A4[1]), "status": "ok",
                        "content_rotation": 0, "confidence": 17.32}]})


@_fixture(".json")
def docling_figures(target: Path) -> Path:
    """Pictures (K10.20): a picture with an image record and a caption; a chart with a
    reference and a footnote; a text inside the picture. The caption is a child of its
    picture, as Docling writes it (workspace run R9: every listed caption is one; GC37 P6)."""
    doc = docling_doc([A4], texts=[
        {"label": "caption", "orig": "Figure 1 – Block diagram", "parent": ("pictures", 0),
         "bbox": (72.0, 480.0, 300.0, 465.0)},
        {"label": "reference", "orig": "See figure 2", "bbox": (72.0, 300.0, 300.0, 285.0)},
        {"label": "footnote", "orig": "Synthetic data", "bbox": (72.0, 100.0, 300.0, 85.0)},
        {"label": "text", "orig": "label inside", "parent": ("pictures", 0),
         "bbox": (100.0, 600.0, 200.0, 590.0)},
    ], pictures=[
        {"captions": [0], "bbox": (72.0, 700.0, 400.0, 490.0),
         "extra": {"image": {"mimetype": "image/png", "dpi": 72,
                             "size": {"width": 328.0, "height": 210.0},
                             "uri": "data:image/png;base64,"}}},
        {"label": "chart", "references": [1], "footnotes": [2], "bbox": (72.0, 450.0, 400.0, 310.0)},
    ])
    return write_perceived_set(target, doc)


@_fixture(".json")
def docling_full_set(target: Path) -> Path:
    """Two pages with every sidecar written (K10.9, .13, .14, .16, .18, .22, .23; G4 rows).

    Page 1: a heading under a stamp (marks/1, hand-written), and a code the two readings
    disagree on (Docling `SYN-2026-0042`, reading2/1 `SYN-2026-0O42`). A table runs across
    the pages: same columns, its header repeated on page 2.
    """
    heading, code = (72.0, 760.0, 400.0, 740.0), (72.0, 700.0, 300.0, 680.0)
    def table(page: int, top: float) -> dict[str, Any]:
        rows = [(top, "Code", "Qty", True), (top - 20, f"ROW-{page}", str(page), False)]
        return {"num_rows": 2, "num_cols": 2, "page": page, "bbox": (72.0, top, 400.0, top - 40),
                "cells": [{"row": r, "col": c, "text": text, "column_header": head,
                           "bbox": topleft((72.0 + 164 * c, y, 236.0 + 164 * c, y - 20), A4[1])}
                          for r, (y, *values, head) in enumerate(rows)
                          for c, text in enumerate(values)]}
    doc = docling_doc([A4, A4], texts=[
        {"label": "section_header", "orig": "Inspection report", "bbox": heading},
        {"label": "text", "orig": "SYN-2026-0042", "bbox": code}],
        tables=[table(1, 300.0), table(2, 760.0)])
    words = {1: [{"block": 1, "par": 1, "line": 1, "word": 1, "text": "Inspection", "conf": 95.0,
                  "bbox": to_px(topleft((72.0, 760.0, 200.0, 740.0), A4[1]), A4)},
                 {"block": 1, "par": 1, "line": 1, "word": 2, "text": "report", "conf": 94.0,
                  "bbox": to_px(topleft((205.0, 760.0, 300.0, 740.0), A4[1]), A4)},
                 {"block": 2, "par": 1, "line": 1, "word": 1, "text": "SYN-2026-0O42", "conf": 71.0,
                  "bbox": to_px(topleft(code, A4[1]), A4)}]}
    pages = [manifest_page(n, A4) for n in (1, 2)]
    source_sha = sha256_hex(source_pdf([A4, A4]))
    stamp = stamp_mark(pages[0], (300.0, 92.0))       # across the heading line (TOPLEFT 81.92-101.92)
    # page 1's words read left to right on line (1, 1, 1): S1's word-order check is 0, `agree` (GC41 (6))
    marks = marks_doc(source_sha, pages, {1: [stamp]}, word_order={1: (0, "agree")})
    return write_perceived_set(target, doc, marks=marks,
                               reading2=words,
                               confidence={1: DEFAULT_PAGE_SCORES,
                                           2: {"layout_score": 0.88, "ocr_score": 0.93,
                                               "parse_score": None, "table_score": 0.97}})


@_fixture(".json", needs_default_marks=False)
def docling_absent(target: Path) -> Path:
    """A refused document: S1's refused manifest, no Docling JSON (K10.14; INTERFACES §7.1)."""
    return write_perceived_set(target, None, status="refused", refusal={
        "reason": "perception-unavailable",
        "signals": {"component": "docling", "missing": "opencv-python-headless"}},
        engine={"name": "docling", "version": None})      # a version the runner could not read


@_fixture(".json")
def docling_rotation_mismatch(target: Path) -> Path:
    """A `/Rotate` 180 page whose reading2/1 frame declares 0, at equal page size (K10.23)."""
    doc = docling_doc([A4], texts=[{"label": "text", "orig": "Upside-down page"}])
    path = write_perceived_set(target, doc, rotation_applied={1: 180})
    manifest = json.loads(path.read_text(encoding="utf-8"))
    sidecar = reading2_doc(manifest["source"]["sha256"], manifest["pages"], rotation_applied={1: 0})
    _replace_artefact(path, "reading2", canonical_json(sidecar))
    return path


@_fixture(".json", needs_default_marks=False)
def docling_marks_failed(target: Path) -> Path:
    """The marks artefact `failed`/`invalid-output`, no marks file; Docling `perceived` (K10.13, D10)."""
    doc = docling_doc([A4], texts=[{"label": "text", "orig": "Marks pass failed"}])
    return write_perceived_set(target, doc, artefact_status={
        "marks": {"status": "failed", "reason": "invalid-output"}})


# ------------------------------------------------------------------ docling_invisible_layer

def _image_page(width: float, height: float, content: bytes, image: bool, font: bool) -> list[bytes]:
    resources = []
    if font:
        resources.append("/Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Courier "
                         "/Encoding /WinAnsiEncoding >> >>")
    if image:
        resources.append("/XObject << /Im0 IMAGE 0 R >>")
    return [f"/MediaBox [0 0 {_pdf_number(width)} {_pdf_number(height)}] "
            f"/Resources << {' '.join(resources)} >>".encode("ascii"), content]


@_fixture(".pdf", needs_default_marks=False)
def docling_invisible_layer(target: Path) -> Path:
    """S4's R17 text-layer cases, one per page, standard library only (K10.21).

    Base-14 Courier, not embedded; one 8 × 8 grey image scaled over the whole page.
    Shares are all or nothing, so any threshold in (0, 100 %) separates them.
      p1 case a: full-page image, then a wrong mode-3 layer: R1 and R2 → route;
      p2 case b′: visible mode-0 text and an exact mode-3 copy, no image: R1 only;
      p3 case c′: full-page image, then visible mode-0 text over it: R2 only;
      p4 case d: a wrong mode-0 layer, then the full-page image over it: R1′ and R2 → route.
    """
    width, height = A4
    image = f"q {_pdf_number(width)} 0 0 {_pdf_number(height)} 0 0 cm /Im0 Do Q\n".encode("ascii")
    def text(words: str, mode: int) -> bytes:
        return f"BT {mode} Tr /F1 12 Tf 72 720 Td ({words}) Tj ET\n".encode("ascii")
    true, wrong = "INSPECTION REPORT SYN-2026-0042", "1NSPECT1ON REP0RT SYN-2O26-OO42"
    pages = [(image + text(wrong, 3), True, True),
             (text(true, 0) + text(true, 3), False, True),
             (image + text(true, 0), True, True),
             (text(wrong, 0) + image, True, True)]
    count = len(pages)
    image_number = 3 + 2 * count
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(count))
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{kids}] /Count {count} >>".encode("ascii")]
    for i, (content, has_image, has_font) in enumerate(pages):
        head, body = _image_page(width, height, content, has_image, has_font)
        head = head.replace(b"IMAGE", str(image_number).encode("ascii"))
        objects.append(b"<< /Type /Page /Parent 2 0 R " + head + f" /Contents {4 + 2 * i} 0 R >>".encode("ascii"))
        objects.append(_stream(body))
    pixels = bytes((96 + 8 * ((x + y) % 8)) for y in range(8) for x in range(8))
    objects.append(_stream(pixels, " /Type /XObject /Subtype /Image /Width 8 /Height 8"
                                   " /ColorSpace /DeviceGray /BitsPerComponent 8"))
    path = Path(target)                       # written where asked, as `generators.py` does
    path.write_bytes(_pdf_file(objects, "SYNTHETIC text-layer cases a, b', c', d"))
    return path

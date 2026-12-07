"""
Gate K10 — the Saqqara reader of Docling JSON: the two locators.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-07

This part carries K10.1 and K10.2, on the bridge `PerceptionLocator`, and the
construction checks of the leaf `PerceivedLocator` that K10.4 and K10.5 will rest on
(the claims about trees come with the reader). No reader and no Docling are involved:
a claim about a locator must not be able to fail because of a parser, nor pass because
of one. Every hash is the SHA-256 of a synthetic byte string.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from ragix_kernels.saqqara.model import (
    CANONICAL_JSON,
    LocatorError,
    PdfLocator,
    PerceivedLocator,
    PerceptionLocator,
    locator_from_dict,
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def bridge(**overrides) -> PerceptionLocator:
    """A bridge every field of which is valid; each test changes one."""
    fields = dict(
        input_format="pdf",
        output_format="docling",
        schema="DoclingDocument/1.11.0",
        source_sha256=sha("scan"),
        derived_sha256=sha("docling json"),
        marks_sha256=sha("marks/1"),
        reading2_sha256=sha("reading2/1"),
        engine="docling",
        engine_version="2.150.1",
        components=("docling-core==2.107.1", "docling-parse==7.26.0", "torch==2.15.0+cpu"),
        models=("docling-project/docling-layout-heron@rev1", "docling-project/docling-models@v2.3.0"),
        ocr_engine="none",
        ocr_version="",
        ocr_langs=(),
        options_sha256=sha("options"),
        threads=4,
        device="cpu",
        quantum=0.01,
        artifact_retained=True,
        rule="perception/1",
    )
    fields.update(overrides)
    return PerceptionLocator(**fields)


def leaf(**overrides) -> PerceivedLocator:
    fields = dict(
        page=1,
        bbox=(72.0, 720.0, 300.0, 700.0),
        self_ref="#/texts/0",
        part=0,
        coord_origin="BOTTOMLEFT",
        page_box="crop",
        rotation_applied=0,
    )
    fields.update(overrides)
    return PerceivedLocator(**fields)


def round_trip(loc):
    """Through JSON text, as a tree file carries it."""
    return locator_from_dict(json.loads(json.dumps(loc.to_dict(), **CANONICAL_JSON)))


# ----------------------------------------------------------------------- K10.1

def test_k10_1_a_valid_bridge_is_accepted():
    loc = bridge()
    assert loc.format == "perception" and loc.rule == "perception/1"
    assert bridge(marks_sha256="", reading2_sha256="").marks_sha256 == ""
    with_ocr = bridge(ocr_engine="tesseract", ocr_version="5.3.4", ocr_langs=("eng", "fra"))
    assert with_ocr.ocr_langs == ("eng", "fra")
    assert bridge(device="cuda", threads=1, quantum=0.5).device == "cuda"


INVALID = [
    # a malformed hash
    ("source_sha256", sha("scan").upper()),
    ("source_sha256", sha("scan")[:63]),
    ("source_sha256", ""),
    ("derived_sha256", "g" * 64),
    ("marks_sha256", "abc"),
    ("reading2_sha256", " " + sha("reading2/1")[1:]),
    ("options_sha256", ""),
    # an undeclared input format
    ("input_format", "docx"),
    ("input_format", "PDF"),
    ("input_format", ""),
    ("output_format", "json"),
    # a schema other than the pin
    ("schema", "DoclingDocument/1.10.0"),
    ("schema", "DoclingDocument/1.11.1"),
    # the engine and what it is built from
    ("engine", ""),
    ("engine_version", ""),
    ("components", ()),
    ("components", ("torch==2.15.0+cpu", "docling-core==2.107.1")),
    ("components", ("docling-core==2.107.1", "docling-core==2.107.1")),
    ("components", ("docling-core",)),
    ("components", ("docling-core == 2.107.1",)),
    ("components", "docling-core==2.107.1"),
    ("models", ()),
    ("models", ("docling-project/docling-models",)),
    ("models", ("b@1", "a@1")),
    # OCR `none` with a version or languages, and the converse
    ("ocr_version", "5.3.4"),
    ("ocr_langs", ("eng",)),
    ("ocr_engine", ""),
    # threads < 1 or a bool
    ("threads", 0),
    ("threads", -1),
    ("threads", True),
    ("threads", 4.0),
    ("threads", "4"),
    # a device outside {cpu, cuda}
    ("device", "gpu"),
    ("device", "CPU"),
    ("device", ""),
    # a quantum <= 0
    ("quantum", 0.0),
    ("quantum", -0.01),
    ("quantum", float("nan")),
    ("quantum", float("inf")),
    # retention is a bool
    ("artifact_retained", 1),
    ("artifact_retained", None),
    # another rule
    ("rule", "perception/2"),
    ("rule", "office-conversion/1"),
]


@pytest.mark.parametrize("field, value", INVALID, ids=[f"{f}={v!r}"[:60] for f, v in INVALID])
def test_k10_1_every_invalid_field_is_refused(field, value):
    with pytest.raises(LocatorError, match=f"invalid perception provenance: .*{field}"):
        bridge(**{field: value})


@pytest.mark.parametrize("overrides", [
    dict(ocr_engine="tesseract", ocr_version="", ocr_langs=("eng",)),
    dict(ocr_engine="tesseract", ocr_version="5.3.4", ocr_langs=()),
    dict(ocr_engine="tesseract", ocr_version="5.3.4", ocr_langs=("fra", "eng")),
    dict(ocr_engine="tesseract", ocr_version="5.3.4", ocr_langs=("eng", "eng")),
])
def test_k10_1_an_ocr_engine_needs_a_version_and_sorted_languages(overrides):
    with pytest.raises(LocatorError, match="invalid perception provenance"):
        bridge(**overrides)


# ----------------------------------------------------------------------- K10.2

@pytest.mark.parametrize("loc", [
    bridge(),
    bridge(marks_sha256="", reading2_sha256="", artifact_retained=False),
    bridge(ocr_engine="tesseract", ocr_version="5.3.4", ocr_langs=("eng", "fra")),
], ids=["no-ocr", "no-sidecars", "ocr"])
def test_k10_2_the_bridge_round_trips_equal_and_hashable(loc):
    back = round_trip(loc)
    assert back == loc
    for name in ("components", "models", "ocr_langs"):
        assert isinstance(getattr(back, name), tuple), f"a list left in {name}"
    assert len({loc, back}) == 1  # the builder's set of bridges (`builder.py:174`)
    assert json.dumps(back.to_dict(), **CANONICAL_JSON) == json.dumps(loc.to_dict(), **CANONICAL_JSON)


def test_k10_2_key_leaves_out_retention_and_orders_bridges():
    kept, dropped = bridge(artifact_retained=True), bridge(artifact_retained=False)
    assert kept.key() == dropped.key() and kept != dropped
    assert len(kept.key()) == 19 and None not in kept.key()
    assert sorted([bridge(threads=8), bridge(threads=2)])[0].threads == 2
    with pytest.raises(LocatorError):
        _ = bridge() < PdfLocator(page=1)


# ------------------------------------------- the leaf (construction, FREEZE §1.2)

def test_leaf_round_trips_equal_and_hashable():
    for loc in (
        leaf(),
        leaf(bbox=None, self_ref=""),                                   # a page container
        leaf(self_ref="#/tables/3", row=0, col=2),                       # a table cell
        leaf(self_ref="#/key_value_items/0", cell_id=7, part=1),         # a graph cell
        leaf(self_ref="", mark_id="m3", page_box="media", rotation_applied=90),  # a page mark
        leaf(coord_origin="TOPLEFT", rotation_applied=270),
    ):
        back = round_trip(loc)
        assert back == loc and len({loc, back}) == 1
        assert isinstance(back.bbox, (tuple, type(None)))


@pytest.mark.parametrize("overrides, field", [
    (dict(page=0), "page"),
    (dict(page=True), "page"),
    (dict(bbox=(72.0, 700.0, 300.0, 720.0)), "bbox"),       # top below bottom, y up
    (dict(bbox=(300.0, 720.0, 72.0, 700.0)), "bbox"),       # right left of left
    (dict(bbox=(72.0, 720.0, 300.0)), "bbox"),
    (dict(bbox=(72.0, 720.0, float("nan"), 700.0)), "bbox"),
    (dict(self_ref="#/groups/1"), "self_ref"),
    (dict(self_ref="texts/1"), "self_ref"),
    (dict(part=-1), "part"),
    (dict(row=1), "row/col"),
    (dict(row=-1, col=0), "row/col"),
    (dict(cell_id=True), "cell_id"),
    (dict(mark_id="m1"), "mark_id"),                         # exclusive with self_ref
    (dict(coord_origin="TOP"), "coord_origin"),
    (dict(coord_origin=""), "coord_origin"),
    (dict(page_box="art"), "page_box"),
    (dict(rotation_applied=45), "rotation_applied"),
    (dict(rotation_applied=None), "rotation_applied"),
    (dict(rotation_applied=True), "rotation_applied"),
])
def test_leaf_refuses_every_invalid_field(overrides, field):
    with pytest.raises(LocatorError, match=f"invalid perceived locator: .*{field}"):
        leaf(**overrides)


def test_leaf_frame_has_no_default():
    """A leaf never relies on an unstated convention: origin, page box and rotation are given."""
    with pytest.raises(LocatorError) as refused:
        PerceivedLocator(page=1)
    for name in ("coord_origin", "page_box", "rotation_applied"):
        assert name in str(refused.value)


def test_leaf_key_tells_row_zero_from_no_row():
    cell = leaf(self_ref="#/tables/0", row=0, col=0)
    table = leaf(self_ref="#/tables/0")
    assert cell.key() != table.key()
    assert sorted([cell, table]) == [table, cell]
    assert replace(cell, cell_id=0).key() != cell.key()
    with pytest.raises(LocatorError):
        _ = cell < PdfLocator(page=1)


# ------------------------------------------- the fixture module (FREEZE_S2 §3, X15)
#
# The generators K10 rests on are checked here against their schema sources, so that a
# reader test can only fail on the reader. Docling and docling-core stay out (K10.17);
# their own round trip is checked outside the suite (base/WP_SCAN/G2_prep/).

import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docling_json_fixtures as F  # noqa: E402

PERCEIVED = sorted(n for n, s in F.FIXTURE_SUFFIX.items() if s == ".json")


def test_fixture_registry_has_the_twelve_frozen_names():
    assert sorted(F.FIXTURES) == sorted([
        "docling_minimal", "docling_every_label", "docling_geometry", "docling_text",
        "docling_tables", "docling_scores", "docling_figures", "docling_full_set",
        "docling_absent", "docling_rotation_mismatch", "docling_invisible_layer",
        "docling_marks_failed"])
    assert set(F.FIXTURE_SUFFIX) == set(F.FIXTURES)
    assert F.FIXTURE_SUFFIX["docling_invisible_layer"] == ".pdf"
    assert not F.PENDING and not any(getattr(b, "pending", False) for b in F.FIXTURES.values())


def test_pixel_sha256_meets_s1_known_answer_vectors():
    """FREEZE_S1 §3 (`raster.py`), full values in G1_S1_perceive.md §2.1."""
    assert F.pixel_sha256("L", 2, 2, bytes.fromhex("004080ff")) == (
        "62193a50e8e56eb4c90f16dd91dbf4819ba17063191e7f22555167e8ed1ccb30")
    assert F.pixel_sha256("RGB", 2, 1, bytes.fromhex("ff00000000ff")) == (
        "2e8a134a1a312f8fd10524e95a8241a0568a79d00695bab147dc2093d8cdeb21")


@pytest.mark.parametrize("mode,channels", [("L", 1), ("RGB", 3)])
def test_white_raster_hash_is_the_r10_hash_of_white_bytes(mode, channels):
    assert F.white_pixel_sha256(mode, 7, 5) == F.pixel_sha256(mode, 7, 5, b"\xff" * (7 * 5 * channels))


def test_raster_sizes_are_measured_never_computed():
    assert F.raster_px(595.2, 841.92) == (2481, 3508)
    assert F.raster_px(841.92, 595.2) == (3508, 2481)
    with pytest.raises(ValueError, match="no measured raster size"):
        F.raster_px(612.0, 792.0)


def test_argv_fingerprints_follow_the_ruled_recipe():
    """INTERFACES §7.1: SHA-256 of the canonical JSON of the argv list, image `"<png>"`."""
    for argv in (F.ORIENTATION_ARGV, F.READING2_ARGV):
        assert argv[:2] == ["tesseract", "<png>"]
        assert F.argv_sha256(argv) == sha(json.dumps(argv, allow_nan=False, **CANONICAL_JSON))


def test_marks_defaults_reproduce_s3_example_hash():
    """S3's example (`marks_example.json` 285f5456…) hashes its five keys to 58ace264…."""
    assert F.marks_options_sha256(F.MARKS_DEFAULTS) == (
        "58ace26423464ca2bdc9c9cb870c917d8069545450f320ed1a1d22ac0172b333")
    assert F.MARKS_DEFAULTS["options"]


def test_confidence_report_follows_docling_formulas():
    report = F.confidence_report({
        1: {"layout_score": 0.81, "ocr_score": 0.21, "parse_score": None, "table_score": None},
        2: {"layout_score": None, "ocr_score": None, "parse_score": None, "table_score": None}})
    page = report["pages"]["1"]
    assert page["mean_score"] == pytest.approx(0.51) and page["mean_grade"] == "fair"
    assert page["low_score"] == pytest.approx(0.21 + 0.6 * 0.05) and page["low_grade"] == "poor"
    assert report["pages"]["2"]["mean_score"] is None and report["pages"]["2"]["mean_grade"] == "unspecified"
    assert report["ocr_score"] == pytest.approx(0.21) and report["parse_score"] is None
    assert report["mean_score"] == pytest.approx(0.51)
    json.dumps(report, allow_nan=False)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("docling_fixtures")
    return {name: F.FIXTURES[name](root / name) for name in F.FIXTURES}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", PERCEIVED)
def test_perceived_set_is_bound_by_its_hashes(built, name):
    path = built[name]
    manifest = _load(path)
    store, root = path.parent.parent, path.parent.parent.parent.parent
    assert path.name == f"{manifest['source']['sha256']}.{manifest['options_sha256']}.json"
    assert manifest["options_sha256"] == sha(F.canonical_json(manifest["options"]))
    scan = (root / "source.pdf").read_bytes()
    assert hashlib.sha256(scan).hexdigest() == manifest["source"]["sha256"]
    assert len(scan) == manifest["source"]["bytes"]
    assert manifest["schema"] == "perception-manifest/1" and manifest["kernel"] == F.KERNEL
    assert "run" not in manifest
    for entry in manifest["artefacts"]:
        files = list(store.glob(f"*{F._ARTEFACT_SUFFIX[entry['role']]}"))
        if entry["status"] == "written":
            data = (store / f"{entry['sha256']}{F._ARTEFACT_SUFFIX[entry['role']]}").read_bytes()
            assert hashlib.sha256(data).hexdigest() == entry["sha256"] and len(data) == entry["bytes"]
            expected = {"docling": "DoclingDocument/1.11.0", "reading2": "reading2/1", "marks": "marks/1"}
            assert entry.get("schema") == expected.get(entry["role"])
        else:
            assert "sha256" not in entry and "schema" not in entry
            assert entry["reason"] in F.ARTEFACT_STATUS_REASONS[entry["status"]]
        assert files or entry["status"] != "written"
    text = path.read_text(encoding="utf-8")
    assert str(root) not in text and "/home/" not in text and "\\\\" not in text


@pytest.mark.parametrize("name", PERCEIVED)
def test_perceived_set_events_and_pages_agree(built, name):
    manifest = _load(built[name])
    pages = manifest["pages"]
    assert list(manifest["events"]) and set(manifest["events"]) == set(F.EVENT_NAMES)
    assert manifest["events"]["orientation-unresolved"] == sum(p["osd"]["failed"] for p in pages)
    assert manifest["events"]["ocr-region-failed"] == sum(p["ocr_region_failed"] for p in pages)
    for p in pages:
        assert (p["width_pt"], p["height_pt"]) in F.MEASURED_RASTER_PX
        assert [r["role"] for r in p["rasters"]] == ["display-rgb", "display-l"]
        assert (p["orientation_agreement"]["page"] is None) == (p["osd"]["regions"] == 0)
        assert p["osd"]["osd_resolved"] == (p["osd"]["regions"] >= 1 and p["osd"]["failed"] == 0
                                           and len(p["osd"]["angles"]) == 1)
        assert p["rotation_applied"] == p["rotate"]


def _sidecar(path: Path, role: str) -> dict | None:
    manifest = _load(path)
    entry = next((a for a in manifest["artefacts"] if a["role"] == role and a["status"] == "written"), None)
    if entry is None:
        return None
    return _load(path.parent.parent / f"{entry['sha256']}{F._ARTEFACT_SUFFIX[role]}")


def _frame_mismatches(frame: dict, page: dict) -> list[str]:
    """R-4 against S1's page entry: pt within FRAME_TOL_PT, the rest exact."""
    raster = next(r for r in page["rasters"] if r["role"] == ("display-l" if frame["unit"] == "px" else "display-rgb"))
    out = [k for k in ("width_pt", "height_pt") if abs(frame[k] - page[k]) > F.FRAME_TOL_PT]
    out += [k for k in ("width_px", "height_px", "raster_dpi", "pixel_sha256") if frame[k] != raster[k]]
    out += ["rotation_applied"] if frame["rotation_applied"] != page["rotation_applied"] else []
    return out


@pytest.mark.parametrize("name", PERCEIVED)
def test_sidecar_frames_agree_with_the_manifest(built, name):
    manifest = _load(built[name])
    reading2, marks = _sidecar(built[name], "reading2"), _sidecar(built[name], "marks")
    for doc in (reading2, marks):
        if doc is None:
            continue
        assert doc["source_sha256"] == manifest["source"]["sha256"]
        assert [p["page"] for p in doc["pages"]] == [p["page"] for p in manifest["pages"]]
        for sidecar_page, page in zip(doc["pages"], manifest["pages"]):
            found = _frame_mismatches(sidecar_page["frame"], page)
            if name == "docling_rotation_mismatch" and doc is reading2:
                assert found == ["rotation_applied"] and page["rotation_applied"] == 180
            else:
                assert found == []
    if reading2 is not None:
        hashed = {k: v for k, v in reading2.items() if k not in ("source_sha256", "options_sha256", "pages")}
        assert reading2["options_sha256"] == sha(F.canonical_json(hashed))
        assert reading2["env"] == {"OMP_THREAD_LIMIT": "1", "TESSDATA_PREFIX": None}
        assert reading2["langs"] == ["fra", "eng"] and manifest["ocr"]["langs"] == ["eng", "fra"]
        for r2, page in zip(reading2["pages"], manifest["pages"]):
            assert r2["orientation_ref"] == {k: page["orientation"][k]
                                             for k in ("argv_sha256", "content_rotation", "status")}
            assert r2["orientation_ref"]["argv_sha256"] == manifest["options"]["orientation"]["argv_sha256"]
    if marks is not None:
        assert marks["options_sha256"] == F.marks_options_sha256(marks)
        for page in marks["pages"]:
            for detector, seen in page["examined"].items():
                assert seen["candidates"] == seen["typed"] + seen["undecided"] + sum(seen["dropped"].values())


def test_refused_set_is_s1s_refused_manifest(built):
    path = built["docling_absent"]
    manifest = _load(path)
    assert manifest["status"] == "refused" and manifest["artefacts"] == [] and manifest["pages"] == []
    assert manifest["refusal"]["reason"] == "perception-unavailable"
    assert set(manifest["events"].values()) == {0}
    assert manifest["options"] and manifest["threads"] == 4 and manifest["device"] == "cpu"
    assert not list(path.parent.parent.glob("*.json"))


def test_marks_failed_set_keeps_its_docling_status(built):
    manifest = _load(built["docling_marks_failed"])
    marks = next(a for a in manifest["artefacts"] if a["role"] == "marks")
    assert marks == {"role": "marks", "status": "failed", "reason": "invalid-output"}
    assert manifest["status"] == "perceived" and manifest["options"]["marks"]["enabled"] is True
    assert not list(built["docling_marks_failed"].parent.parent.glob("*.marks.json"))


def test_full_set_has_a_stamp_over_the_heading_and_a_disputed_code(built):
    path = built["docling_full_set"]
    marks, reading2 = _sidecar(path, "marks"), _sidecar(path, "reading2")
    (stamp,) = marks["pages"][0]["marks"]
    assert marks["status"] == "MARKS" and stamp["kind"] == "stamp" and stamp["confidence"] == 0.9
    left, top, right, bottom = stamp["bbox"]
    assert left < 400.0 and right > 72.0 and top < 101.92 and bottom > 81.92   # the heading, TOPLEFT
    assert stamp["mark_id"] == sha(F.canonical_json([
        marks["pages"][0]["frame"]["pixel_sha256"], 1, "stamp", stamp["polygon"], "stamp", "0.1.0"]))
    words = [w["text"] for w in reading2["pages"][0]["words"]]
    assert "SYN-2026-0O42" in words
    docling = _sidecar(path, "docling")
    assert "SYN-2026-0042" in [t["orig"] for t in docling["texts"]]


def test_invisible_layer_pdf_carries_the_four_cases(built):
    data = built["docling_invisible_layer"].read_bytes()
    assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")
    contents = re.findall(rb">>\nstream\n(.*?)\nendstream", data, re.S)[:4]   # the page contents
    assert [b"3 Tr" in c for c in contents] == [True, True, False, False]
    assert [b"/Im0 Do" in c for c in contents] == [True, False, True, True]
    assert contents[3].index(b"Tj") < contents[3].index(b"/Im0 Do")   # case d: text, then the image
    assert contents[2].index(b"/Im0 Do") < contents[2].index(b"Tj")   # case c': image, then text

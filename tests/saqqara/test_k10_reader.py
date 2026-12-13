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
import math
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
    turned = bridge(pre_oriented=True, preoriented_sha256=sha("copy"))       # GC41 (10)
    assert (turned.pre_oriented, turned.preoriented_sha256) == (True, sha("copy"))
    assert (bridge().pre_oriented, bridge().preoriented_sha256) == (False, "")


def test_k10_1_a_pre_oriented_bridge_needs_the_copys_hash():
    """GC41 (10), QB1: `preoriented_sha256` is "" exactly when `pre_oriented` is false."""
    with pytest.raises(LocatorError, match="invalid perception provenance: preoriented_sha256$"):
        bridge(pre_oriented=True)


INVALID = [
    # a malformed hash
    ("source_sha256", sha("scan").upper()),
    ("source_sha256", sha("scan")[:63]),
    ("source_sha256", ""),
    ("derived_sha256", "g" * 64),
    ("marks_sha256", "abc"),
    ("reading2_sha256", " " + sha("reading2/1")[1:]),
    ("options_sha256", ""),
    # pre-orientation (GC41 (10)): a flag, and the copy's hash only with it
    ("pre_oriented", 1),
    ("pre_oriented", None),
    ("pre_oriented", "true"),
    ("preoriented_sha256", "abc"),
    ("preoriented_sha256", sha("copy")),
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
    bridge(pre_oriented=True, preoriented_sha256=sha("copy")),
], ids=["no-ocr", "no-sidecars", "ocr", "pre-oriented"])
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
    assert len(kept.key()) == 21 and None not in kept.key()
    turned = bridge(pre_oriented=True, preoriented_sha256=sha("copy"))
    assert turned.key() != kept.key() and (True, sha("copy")) == turned.key()[7:9]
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
# their own round trip is checked outside the suite, in the workspace evidence
# (`base/WP_SCAN/G2_prep/`, not in the repository); "workspace run R<n>" cites one of its runs.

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
    """S3's example regenerated for the angle guard (`S3_marks_example_gc41/marks_example.json`
    fc043f73…; GC41 (6)) hashes its five keys to bcafe3af…, its `options_sha256` and S3's
    `EXAMPLE_OPTIONS_SHA256` at `857da12`."""
    assert F.marks_options_sha256(F.MARKS_DEFAULTS) == (
        "bcafe3af7b3ee827551637bc800e52ee802792eab2bee7c522a4292be74c087d")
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


# ------------------------------------------------- reader geometry (FREEZE_S2 §1.4)

from ragix_kernels.saqqara.adapters import docling_json as DJ  # noqa: E402


def test_bottomleft_box_is_kept_and_put_on_the_quantum():
    assert DJ.to_leaf_box((72, 720.004, 300.0049, 700), "BOTTOMLEFT", 841.92, 0.01) == (72.0, 720.0, 300.0, 700.0)


def test_topleft_box_is_flipped_by_the_height_of_its_own_frame():
    # one rectangle, written in both origins, gives one leaf box (K10.5)
    bl = DJ.to_leaf_box((72, 720, 300, 700), "BOTTOMLEFT", 841.92, 0.01)
    tl = DJ.to_leaf_box((72, 841.92 - 720, 300, 841.92 - 700), "TOPLEFT", 841.92, 0.01)
    assert bl == tl == (72.0, 720.0, 300.0, 700.0)
    assert DJ.to_leaf_box((72, 720, 300, 700), "TOPLEFT", 841.92, 0.01, target="TOPLEFT") == (72.0, 720.0, 300.0, 700.0)


def test_pixel_box_is_scaled_per_axis_by_its_frame_then_flipped():
    frame = {"width_pt": 595.2, "height_pt": 841.92, "width_px": 2481, "height_px": 3508}
    pt = DJ.scale_px((300, 400, 1250, 500), frame)
    assert pt == pytest.approx((300 * 595.2 / 2481, 400 * 841.92 / 3508, 1250 * 595.2 / 2481, 500 * 841.92 / 3508))
    leaf = DJ.to_leaf_box(pt, "TOPLEFT", 841.92, 0.01)
    assert leaf == (71.97, 745.92, 299.88, 721.92) and DJ.is_leaf_box(leaf)
    with pytest.raises(DJ.GeometryError):
        DJ.scale_px((0, 0, 1, 1), {"width_pt": 595.2, "height_pt": 841.92, "width_px": 0, "height_px": 3508})


def test_boxes_are_never_clamped_to_the_page():
    assert DJ.to_leaf_box((72, 850, 300, 830), "BOTTOMLEFT", 841.92, 0.01) == (72.0, 850.0, 300.0, 830.0)
    assert DJ.to_leaf_box((-2.9, -2, 598.1, 20), "TOPLEFT", 841.92, 0.01) == (-2.9, 843.92, 598.1, 821.92)


def test_quantize_writes_no_float_residue_and_no_negative_zero():
    assert DJ.quantize(841.9200000001, 0.01) == 841.92
    assert repr(DJ.quantize(0.1 + 0.2, 0.01)) == "0.3"
    assert repr(DJ.quantize(-0.001, 0.01)) == "0.0"
    with pytest.raises(DJ.GeometryError):
        DJ.quantize(1.0, 0)


def test_polygon_vertices_follow_the_box_rule():
    assert DJ.to_leaf_point(300, 92, "TOPLEFT", 841.92, 0.01) == (300.0, 749.92)
    assert DJ.to_leaf_point(300, 92, "BOTTOMLEFT", 841.92, 0.01) == (300.0, 92.0)


def test_leaf_check_wants_top_over_bottom_and_right_of_left():
    assert DJ.is_leaf_box((72.0, 720.0, 300.0, 700.0))
    assert not DJ.is_leaf_box((72.0, 700.0, 300.0, 720.0))      # top below bottom
    assert not DJ.is_leaf_box((300.0, 720.0, 72.0, 700.0))      # right left of left
    assert not DJ.is_leaf_box((72.0, float("inf"), 300.0, 700.0))


def test_unknown_origins_and_malformed_boxes_raise():
    with pytest.raises(DJ.GeometryError):
        DJ.to_leaf_box((0, 0, 1, 1), "CENTER", 841.92, 0.01)
    with pytest.raises(DJ.GeometryError):
        DJ.to_leaf_box((0, 0, 1), "TOPLEFT", 841.92, 0.01)
    with pytest.raises(DJ.GeometryError):
        DJ.to_leaf_box((0, "x", 1, 1), "TOPLEFT", 841.92, 0.01)


# --- page marks: the closed fact set and the conversion (GC15 v1.0.6, GC19 v1.0.7) ----------

PAGE_MARK_FACTS_SENT = (   # the tuple sent to Coord and folded into GC15, name by name
    "mark_id", "kind", "polygon", "angle_deg", "layer", "colour", "contrast_dL", "extent",
    "bordered", "text", "text_source", "text_engine", "text_conf", "detector",
    "detector_version", "rule", "confidence", "signals",
    "state", "fill_inner", "fill_box",
    "segment", "ink_above", "ink_below",
    "solidity_oriented", "knockout_holes",
    "n", "N", "pattern", "band", "raw",
)


def test_page_mark_facts_are_the_closed_union_less_the_box():
    assert DJ.PAGE_MARK_FACTS == PAGE_MARK_FACTS_SENT
    assert len(set(DJ.PAGE_MARK_FACTS)) == 31 and "bbox" not in DJ.PAGE_MARK_FACTS
    assert set(DJ.MARK_FIELDS_BY_KIND) == {"stamp", "strike_through", "redaction_box", "checkbox",
                                          "signature_zone", "page_counter"}


def test_mark_fields_are_checked_per_kind():
    stamp = {name: None for name in DJ.mark_fields("stamp")} | {"kind": "stamp"}
    assert DJ.undeclared_mark_fields(stamp) == ()
    assert DJ.undeclared_mark_fields(stamp | {"state": "selected"}) == ("state",)   # in the union, not a stamp's
    box = {name: None for name in DJ.mark_fields("checkbox")} | {"kind": "checkbox"}
    assert DJ.undeclared_mark_fields(box) == ()
    with pytest.raises(ValueError):
        DJ.mark_fields("watermark")


def test_a_stamp_becomes_a_leaf_box_and_verbatim_facts():
    page = F.manifest_page(1, (595.2, 841.92))
    mark = F.stamp_mark(page, (300.0, 92.0))
    leaf, facts = DJ.page_mark_parts(mark, "top-left", 841.92, 0.01)
    assert leaf == DJ.to_leaf_box(mark["bbox"], "TOPLEFT", 841.92, 0.01) and DJ.is_leaf_box(leaf)
    assert tuple(facts) == tuple(f for f in DJ.MARK_FIELDS if f != "bbox")
    assert facts["polygon"] == [[x, DJ.quantize(841.92 - y, 0.01)] for x, y in mark["polygon"]]
    for name in set(facts) - {"polygon"}:
        assert facts[name] == mark[name], name                      # colour, signals: nested, verbatim
    assert facts["confidence"] == mark["confidence"] and facts["angle_deg"] == mark["angle_deg"]


def test_a_strike_segment_is_converted_endpoint_by_endpoint():
    assert DJ.to_leaf_segment((100, 200, 300, 210), "TOPLEFT", 841.92, 0.01) == (100.0, 641.92, 300.0, 631.92)
    mark = {name: None for name in DJ.mark_fields("strike_through")} | {
        "kind": "strike_through", "bbox": [100, 199, 300, 211], "polygon": [[100, 199], [300, 199], [300, 211], [100, 211]],
        "segment": [100, 200, 300, 210]}
    leaf, facts = DJ.page_mark_parts(mark, "top-left", 841.92, 0.01)
    assert leaf == (100.0, 642.92, 300.0, 630.92)
    assert facts["segment"] == [100.0, 641.92, 300.0, 631.92]       # (x1, y1) -> (x2, y2) order kept
    assert facts["polygon"][0] == [100.0, 642.92] and "bbox" not in facts
    same, _ = DJ.page_mark_parts(mark, "bottom-left", 841.92, 0.01)
    assert same == (100.0, 199.0, 300.0, 211.0)                     # origin changed only, never re-based


def test_an_unknown_sidecar_origin_raises():
    with pytest.raises(DJ.GeometryError):
        DJ.page_mark_parts({"kind": "stamp", "bbox": [0, 0, 1, 1]}, "centre", 841.92, 0.01)


def _docling_boxes(node, height: float) -> list[tuple]:
    """Every Docling box in the JSON (provenance, cells, graph cells), as leaf boxes."""
    if isinstance(node, dict):
        if {"l", "t", "r", "b", "coord_origin"} <= set(node):
            return [DJ.to_leaf_box((node["l"], node["t"], node["r"], node["b"]), node["coord_origin"], height, 0.01)]
        return [box for value in node.values() for box in _docling_boxes(value, height)]
    if isinstance(node, list):
        return [box for value in node for box in _docling_boxes(value, height)]
    return []


def test_every_label_set_emits_every_declared_page_mark_fact_clear_of_every_item(built):
    """GC15 v1.0.6: page_mark's reverse direction closes at G3 on `docling_every_label`."""
    marks, doc = _sidecar(built["docling_every_label"], "marks"), _sidecar(built["docling_every_label"], "docling")
    (page,) = marks["pages"]
    height = page["frame"]["height_pt"]
    items = _docling_boxes(doc, height)
    assert items and {m["kind"] for m in page["marks"]} == set(DJ.MARK_FIELDS_BY_KIND)
    emitted: set[str] = set()
    for mark in page["marks"]:
        assert DJ.undeclared_mark_fields(mark) == ()
        assert set(mark) == set(DJ.mark_fields(mark["kind"]))                     # every field written
        detector = F.MARK_DETECTOR[mark["kind"]]
        assert mark["confidence"] == F.MARKS_DEFAULTS["options"][detector]["confidence"][mark["rule"]]
        leaf, facts = DJ.page_mark_parts(mark, page["frame"]["origin"], height, 0.01)
        emitted |= set(facts)
        for l, t, r, b in items:                                                    # disjoint from every item
            assert leaf[2] < l or leaf[0] > r or leaf[3] > t or leaf[1] < b, (mark["kind"], (l, t, r, b))
    assert emitted == set(DJ.PAGE_MARK_FACTS)


# --- loading a perceived set: the whole-document refusals (K10.14, K10.23) ---------------------

import shutil  # noqa: E402

LOADABLE = [n for n in PERCEIVED if n not in ("docling_absent", "docling_rotation_mismatch")]


def _source_sha(path: Path) -> str:
    return hashlib.sha256((path.parent.parent.parent.parent / "source.pdf").read_bytes()).hexdigest()


def _copy(built, name: str, tmp_path: Path) -> Path:
    """A private copy of a built set, for the negative cases; the module's sets stay intact."""
    root = built[name].parent.parent.parent.parent
    shutil.copytree(root, tmp_path / root.name)
    return tmp_path / root.name / built[name].relative_to(root)


def _refused(path, sha) -> DJ.PerceptionRefused:
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.load_perceived_set(path, sha)
    return caught.value


@pytest.mark.parametrize("name", LOADABLE)
def test_every_loadable_set_loads_with_its_hashes(built, name):
    path = built[name]
    loaded = DJ.load_perceived_set(path, _source_sha(path))
    written = {a["role"]: a["sha256"] for a in _load(path)["artefacts"] if a["status"] == "written"}
    assert loaded.hashes == {role: written.get(role, "") for role in DJ.ARTEFACT_SUFFIX}
    assert loaded.docling["schema_name"] == "DoclingDocument" and loaded.confidence
    assert (loaded.marks is None) == (name == "docling_marks_failed")


def test_absent_derivative_is_refused_with_its_upstream_signal(built, tmp_path):
    refusal = _refused(built["docling_absent"], "0" * 64)
    assert (refusal.reason, refusal.signals) == ("perception-absent", {"upstream": "perception-unavailable"})
    assert _refused(tmp_path / "none.json", "0" * 64).signals == {"upstream": "no-manifest"}
    assert _refused(None, "0" * 64).reason == "perception-absent"


@pytest.mark.parametrize("section", DJ.MANIFEST_SECTIONS)
@pytest.mark.parametrize("value", ["docling", ["docling"], 2, None, "absent"])
def test_a_manifest_section_that_is_not_an_object_is_refused_by_name(built, tmp_path, section, value):
    """GC42 (c): `source`, `engine` or `ocr` not an object (absent included) refuses the document."""
    assert DJ.MANIFEST_SECTIONS == ("source", "engine", "ocr")
    copy = _copy(built, "docling_minimal", tmp_path)
    manifest = _load(copy)
    if value == "absent":
        del manifest[section]
    else:
        manifest[section] = value
    copy.write_text(json.dumps(manifest), encoding="utf-8")
    refusal = _refused(copy, _source_sha(copy))
    assert (refusal.reason, refusal.signals) == (
        "perception-schema-unsupported", {"input": "manifest", "field": section})


def test_a_refused_manifest_is_absent_before_its_sections_are_read(built, tmp_path):
    copy = _copy(built, "docling_absent", tmp_path)
    manifest = _load(copy)
    manifest["engine"] = "docling"
    copy.write_text(json.dumps(manifest), encoding="utf-8")
    assert _refused(copy, "0" * 64).reason == "perception-absent"


def test_rotation_mismatch_is_refused_at_any_angle(built):
    path = built["docling_rotation_mismatch"]
    refusal = _refused(path, _source_sha(path))
    assert refusal.reason == "perception-frame-mismatch"
    assert refusal.signals == {"input": "reading2", "page": 1, "field": "rotation_applied",
                               "declared": 0, "expected": 180}


def test_hashes_bind_the_source_and_every_artefact(built, tmp_path):
    path = built["docling_full_set"]
    refusal = _refused(path, "f" * 64)
    assert (refusal.reason, refusal.signals["input"]) == ("perception-hash-mismatch", "source")
    copy = _copy(built, "docling_full_set", tmp_path)
    entry = next(a for a in _load(copy)["artefacts"] if a["role"] == "marks")
    file = copy.parent.parent / f"{entry['sha256']}.marks.json"
    file.write_bytes(file.read_bytes().replace(b'"VALID', b'"VALIX'))
    refusal = _refused(copy, _source_sha(copy))
    assert (refusal.reason, refusal.signals["input"], refusal.signals["declared"]) == (
        "perception-hash-mismatch", "marks", entry["sha256"])


def test_an_unpinned_docling_schema_is_refused(built, tmp_path):
    copy = _copy(built, "docling_minimal", tmp_path)
    doc = _sidecar(copy, "docling") | {"version": "1.10.0"}
    F._replace_artefact(copy, "docling", F.canonical_json(doc))
    refusal = _refused(copy, _source_sha(copy))
    assert (refusal.reason, refusal.signals["declared"]) == ("perception-schema-unsupported", "DoclingDocument/1.10.0")


@pytest.mark.parametrize("field,delta,refused", [
    ("width_pt", 0.01, False), ("width_pt", 0.02, True), ("height_pt", -0.02, True),
    ("width_px", 1, True), ("raster_dpi", 1, True), ("rotation_applied", 180, True)])
def test_sidecar_frames_meet_s1_within_the_tolerance_only_for_points(built, tmp_path, field, delta, refused):
    copy = _copy(built, "docling_full_set", tmp_path)
    marks = _sidecar(copy, "marks")
    marks["pages"][1]["frame"][field] += delta
    F._replace_artefact(copy, "marks", F.canonical_json(marks))
    if not refused:
        DJ.load_perceived_set(copy, _source_sha(copy))
        return
    refusal = _refused(copy, _source_sha(copy))
    assert refusal.reason == "perception-frame-mismatch"
    assert (refusal.signals["input"], refusal.signals["page"], refusal.signals["field"]) == ("marks", 2, field)


def test_a_sidecar_must_cover_every_manifest_page_once(built, tmp_path):
    copy = _copy(built, "docling_full_set", tmp_path)
    reading2 = _sidecar(copy, "reading2")
    reading2["pages"] = reading2["pages"][:1]
    F._replace_artefact(copy, "reading2", F.canonical_json(reading2))
    refusal = _refused(copy, _source_sha(copy))
    assert (refusal.reason, refusal.signals["field"], refusal.signals["declared"]) == (
        "perception-frame-mismatch", "pages", [1])


def test_refusal_reasons_are_closed():
    with pytest.raises(ValueError):
        DJ.PerceptionRefused("perception-maybe")


# --- a mark that marks/1 does not allow (GC22, INTERFACES v1.0.9) ------------------------------

def _marks_by_kind() -> dict[str, dict]:
    return {m["kind"]: m for m in F.every_kind_marks(F.manifest_page(1, F.A4))}


def test_every_fixture_mark_passes_the_check():
    for mark in _marks_by_kind().values():
        DJ.check_mark(mark, 1)
    counter = _marks_by_kind()["page_counter"] | {"N": None}             # N may be null on a counter
    DJ.check_mark(counter, 1)
    DJ.check_mark(_marks_by_kind()["stamp"] | {"signals": {}}, 1)        # signals: open, possibly empty


@pytest.mark.parametrize("kind,change,reason,field", [
    ("stamp", {"kind": "watermark"}, "perception-schema-unsupported", "kind"),
    ("stamp", {"state": "selected"}, "perception-unknown-field", "state"),
    ("stamp", {"extent": None}, "perception-schema-unsupported", "extent"),
    ("checkbox", {"N": None}, "perception-unknown-field", "N"),
    ("page_counter", {"n": None}, "perception-schema-unsupported", "n"),
    ("stamp", {"text_conf": None}, "perception-schema-unsupported", "text_conf"),       # null together
    ("redaction_box", {"text": "X", "text_source": "band", "text_engine": "tesseract", "text_conf": 50.0},
     "perception-schema-unsupported", "text"),
    ("stamp", {"layer": "neon"}, "perception-schema-unsupported", "layer"),
    ("stamp", {"text_source": "ocr"}, "perception-schema-unsupported", "text_source"),
    ("page_counter", {"band": "middle"}, "perception-schema-unsupported", "band"),
    ("checkbox", {"state": "maybe"}, "perception-schema-unsupported", "state"),
    ("stamp", {"colour": {"mean_rgb": [0, 0, 0], "mean_lab": [0, 0, 0], "chroma": 0.0, "hex": "#000"}},
     "perception-unknown-field", "colour.hex"),
    ("stamp", {"colour": {"mean_rgb": [0, 0, 0], "mean_lab": [0, 0, 0]}}, "perception-schema-unsupported", "colour.chroma"),
    ("stamp", {"signals": None}, "perception-schema-unsupported", "signals"),
])
def test_a_mark_outside_marks1_is_refused(kind, change, reason, field):
    mark = _marks_by_kind()[kind] | change
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.check_mark(mark, 1)
    assert (caught.value.reason, caught.value.signals["input"], caught.value.signals["page"],
            caught.value.signals["field"]) == (reason, "marks", 1, field)


def test_a_missing_mark_field_is_refused():
    mark = dict(_marks_by_kind()["strike_through"])
    del mark["ink_below"]
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.check_mark(mark, 2)
    assert caught.value.reason == "perception-schema-unsupported"
    assert caught.value.signals == {"input": "marks", "page": 2, "field": "ink_below", "declared": None}


def test_a_bad_mark_or_frame_value_refuses_the_whole_document(built, tmp_path):
    copy = _copy(built, "docling_every_label", tmp_path)
    marks = _sidecar(copy, "marks")
    marks["pages"][0]["marks"][0]["layer"] = "neon"
    F._replace_artefact(copy, "marks", F.canonical_json(marks))
    assert _refused(copy, _source_sha(copy)).signals["field"] == "layer"
    marks["pages"][0]["marks"][0]["layer"] = "dark"
    marks["pages"][0]["frame"]["origin"] = "centre"
    F._replace_artefact(copy, "marks", F.canonical_json(marks))
    refusal = _refused(copy, _source_sha(copy))
    assert (refusal.reason, refusal.signals["field"]) == ("perception-schema-unsupported", "frame.origin")


# --- undecided candidates of marks/1 (S3 v0.6 §2.2; GC31 (1), (2)) ------------------------------

def _undecided(**changes) -> dict:
    """A valid `undecided[]` entry: a checkbox whose state the rules could not decide."""
    entry = {"kind": None, "reason": "checkbox-state-undecided", "detector": "checkbox",
             "detector_version": "0.1.0", "bbox": [100.0, 200.0, 114.0, 214.0],
             "polygon": [[100.0, 200.0], [114.0, 200.0], [114.0, 214.0], [100.0, 214.0]],
             "layer": "dark", "signals": {"fill_inner": 0.3, "fill_box": 0.5}}
    return entry | changes


def test_a_valid_undecided_entry_passes_the_check():
    assert DJ.UNDECIDED_FIELDS == ("kind", "reason", "detector", "detector_version", "bbox",
                                   "polygon", "layer", "signals")
    DJ.check_undecided(_undecided(), 1, 0)
    DJ.check_undecided(_undecided(signals={}), 1, 0)                   # open, possibly empty
    for reason in DJ.UNDECIDED_VOCABULARY["reason"]:
        DJ.check_undecided(_undecided(reason=reason), 1, 0)
    assert DJ.UNDECIDED_VOCABULARY["detector"] == F.MARKS_EXAMINING     # the six `examined` keys


@pytest.mark.parametrize("change,reason,field", [
    ({"mark_id": "m-1"}, "perception-unknown-field", "undecided[2].mark_id"),       # N20: undeclared key
    ({"state": "selected"}, "perception-unknown-field", "undecided[2].state"),      # a mark's field
    ({"kind": "checkbox"}, "perception-schema-unsupported", "undecided[2].kind"),   # always null
    ({"reason": "raster-over-limit"}, "perception-schema-unsupported", "undecided[2].reason"),  # page level
    ({"reason": "below-min-area"}, "perception-schema-unsupported", "undecided[2].reason"),     # a drop reason
    ({"detector": "layers"}, "perception-schema-unsupported", "undecided[2].detector"),  # examines no candidate
    ({"layer": "neon"}, "perception-schema-unsupported", "undecided[2].layer"),
    ({"detector_version": None}, "perception-schema-unsupported", "undecided[2].detector_version"),
    ({"bbox": None}, "perception-schema-unsupported", "undecided[2].bbox"),
    ({"polygon": None}, "perception-schema-unsupported", "undecided[2].polygon"),
    ({"signals": None}, "perception-schema-unsupported", "undecided[2].signals"),
])
def test_an_undecided_entry_outside_s3_v06_is_refused(change, reason, field):
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.check_undecided(_undecided(**change), 3, 2)
    assert (caught.value.reason, caught.value.signals["input"], caught.value.signals["page"],
            caught.value.signals["field"]) == (reason, "marks", 3, field)


@pytest.mark.parametrize("name", ["kind", "reason", "signals"])
def test_a_missing_undecided_field_is_refused(name):
    entry = _undecided()
    del entry[name]
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.check_undecided(entry, 1, 0)
    assert caught.value.signals == {"input": "marks", "page": 1, "field": f"undecided[0].{name}", "declared": None}


def test_an_undecided_entry_that_is_not_an_object_is_refused():
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.check_undecided(["kind", None], 1, 4)
    assert (caught.value.reason, caught.value.signals["field"]) == ("perception-schema-unsupported", "undecided[4]")


def test_undecided_boxes_are_converted_exactly_as_a_marks():
    entry = _undecided()
    out = DJ.undecided_parts(entry, "top-left", 841.92, 0.01)
    assert tuple(out) == DJ.UNDECIDED_FIELDS
    assert out["bbox"] == [100.0, 641.92, 114.0, 627.92]
    assert out["polygon"] == [[100.0, 641.92], [114.0, 641.92], [114.0, 627.92], [100.0, 627.92]]   # order kept
    for name in set(DJ.UNDECIDED_FIELDS) - {"bbox", "polygon"}:
        assert out[name] == entry[name], name                            # signals: nested, verbatim
    mark = {name: None for name in DJ.mark_fields("stamp")} | {"kind": "stamp", "bbox": entry["bbox"],
                                                              "polygon": entry["polygon"]}
    leaf, facts = DJ.page_mark_parts(mark, "top-left", 841.92, 0.01)
    assert out["bbox"] == list(leaf) and out["polygon"] == facts["polygon"]
    assert DJ.undecided_parts(entry, "bottom-left", 841.92, 0.01)["bbox"] == entry["bbox"]   # origin only
    with pytest.raises(DJ.GeometryError):
        DJ.undecided_parts(entry, "centre", 841.92, 0.01)


def test_a_bad_undecided_entry_refuses_the_whole_document(built, tmp_path):
    copy = _copy(built, "docling_every_label", tmp_path)
    marks = _sidecar(copy, "marks")
    marks["pages"][0]["undecided"] = [_undecided()]
    F._replace_artefact(copy, "marks", F.canonical_json(marks))
    assert DJ.load_perceived_set(copy, _source_sha(copy)).marks["pages"][0]["undecided"] == [_undecided()]
    marks["pages"][0]["undecided"] = [_undecided(), _undecided(reason="no-pattern")]
    F._replace_artefact(copy, "marks", F.canonical_json(marks))
    refusal = _refused(copy, _source_sha(copy))
    assert (refusal.reason, refusal.signals["field"]) == ("perception-schema-unsupported", "undecided[1].reason")


# --- the closed keys of the Docling JSON (draft §3.1 `perception-unknown-field`; GC21) ----------

def _named(spec) -> list[str]:
    if spec == "v":
        return []
    if "m" in spec:
        return [spec["m"]]
    if "by" in spec:
        return list(spec["map"].values())
    inner = spec.get("l") or spec.get("d")
    return _named(inner) if inner is not None else [n for part in spec["u"] for n in _named(part)]


def _unions(spec) -> list[dict]:
    if spec == "v" or "m" in spec or "by" in spec:
        return []
    if "u" in spec:
        return [spec] + [u for part in spec["u"] for u in _unions(part)]
    return _unions(spec.get("l") or spec.get("d"))


def test_the_key_table_is_closed_under_its_own_specs():
    table = DJ.DOCLING_KEYS
    assert sorted(n for n, m in table.items() if m["extra"] == "open") == ["BaseMeta", "FloatingMeta", "PictureMeta"]
    for name, model in table.items():
        assert model["extra"] in ("forbid", "ignore", "open"), name
        assert set(model["required"]) <= model["keys"].keys(), name
        for key, spec in model["keys"].items():
            assert all(n in table for n in _named(spec)), (name, key)
            assert all("m" in part for union in _unions(spec) for part in union["u"]), (name, key)
    lists = ("texts", "pictures", "tables", "key_value_items", "form_items", "field_regions", "field_items")
    assert set(lists) | {"groups", "body", "furniture", "pages"} <= table[DJ.DOCLING_ROOT]["keys"].keys()
    assert table["TableData"]["keys"]["grid"] == {"l": {"l": {"m": "TableCell"}}}     # computed (workspace run R4)


import docling_keys as K  # noqa: E402


def test_the_key_table_cites_the_generator_in_the_repository():
    """GC42 (d): the literal says which script writes it, and that script is in the tree."""
    text = Path(DJ.__file__).read_text(encoding="utf-8")
    assert f"# docling-core {K.PINNED}, schema version {DJ.DOCLING_SCHEMA[1]}; generated by {K.SCRIPT}\n" in text
    assert (K.ROOT / K.SCRIPT).resolve() == Path(K.__file__).resolve() and K.READER.resolve() == Path(DJ.__file__).resolve()
    assert "G2_prep" not in text[text.index("# --- the closed keys"):text.index("DOCLING_KEYS_SOURCE = ")]


def test_the_key_table_is_the_one_the_pinned_docling_core_generates():
    """GC42 (d): regenerated from docling-core and compared, the literal's text included. Skips
    without docling-core, or with another version than the pin; `docling_keys.py --check` runs
    the same comparison from any Python that has it."""
    pytest.importorskip("docling_core")
    import importlib.metadata

    if importlib.metadata.version("docling-core") != K.PINNED:
        pytest.skip(f"docling-core {importlib.metadata.version('docling-core')} is not the pinned {K.PINNED}")
    assert K.check() == []


@pytest.mark.parametrize("text,spec", [
    ("RefItem", {"m": "RefItem"}),
    ("[RefItem]", {"l": {"m": "RefItem"}}),
    ("{PageItem}", {"d": {"m": "PageItem"}}),
    ("[[TableCell]]", {"l": {"l": {"m": "TableCell"}}}),
    ("[RichTableCell|TableCell]", {"l": {"u": [{"m": "RichTableCell"}, {"m": "TableCell"}]}}),
    ("[@kind:misc=MiscAnnotation,description=DescriptionAnnotation]",
     {"l": {"by": "kind", "map": {"misc": "MiscAnnotation", "description": "DescriptionAnnotation"}}}),
])
def test_a_spec_string_parses_to_its_structure(text, spec):
    assert DJ.parse_spec(text) == spec


@pytest.mark.parametrize("text", ["", "[RefItem", "RefItem]", "[]", "|RefItem"])
def test_a_malformed_spec_string_raises(text):
    with pytest.raises(ValueError):
        DJ.parse_spec(text)


@pytest.mark.parametrize("value,spec,model", [
    ({"label": "list_item", "self_ref": "#/texts/0", "orig": "", "text": ""}, "texts", "ListItem"),
    ({"label": "section_header", "self_ref": "#/texts/0", "orig": "", "text": ""}, "texts", "SectionHeaderItem"),
    ({"label": "paragraph", "self_ref": "#/texts/0", "orig": "", "text": ""}, "texts", "TextItem"),
    ({"label": "list", "self_ref": "#/groups/0"}, "groups", "ListGroup"),
    ({"label": "inline", "self_ref": "#/groups/0"}, "groups", "InlineGroup"),
    ({"label": "chapter", "self_ref": "#/groups/0"}, "groups", "GroupItem"),
])
def test_a_union_is_resolved_by_its_label(value, spec, model):
    assert DJ.resolve_model(value, DJ.DOCLING_KEYS[DJ.DOCLING_ROOT]["keys"][spec]["l"]) == model


def test_a_table_cell_is_rich_when_it_carries_a_ref():
    cells = DJ.DOCLING_KEYS["TableData"]["keys"]["table_cells"]["l"]
    cell = {"text": "", "start_row_offset_idx": 0, "end_row_offset_idx": 1,
            "start_col_offset_idx": 0, "end_col_offset_idx": 1}
    assert DJ.resolve_model(cell, cells) == "TableCell"
    assert DJ.resolve_model(cell | {"ref": {"$ref": "#/texts/0"}}, cells) == "RichTableCell"


@pytest.mark.parametrize("name", PERCEIVED)
def test_every_fixture_docling_json_holds_only_declared_keys(built, name):
    doc = _sidecar(built[name], "docling")
    assert (doc is None) == (name == "docling_absent")
    if doc is not None:
        DJ.check_docling_keys(doc)


def _every_label_doc(built) -> dict:
    return _sidecar(built["docling_every_label"], "docling")


def _rich_grid_cell(doc):
    return doc["tables"][0]["data"]["grid"][0][1]


@pytest.mark.parametrize("where,reason,field", [
    (lambda d: d, "perception-unknown-field", "producer"),
    (lambda d: d["body"], "perception-unknown-field", "body.producer"),
    (lambda d: d["groups"][0], "perception-unknown-field", "groups[0].producer"),
    (lambda d: d["texts"][0], "perception-unknown-field", "texts[0].producer"),
    (lambda d: d["texts"][0]["prov"][0]["bbox"], "perception-unknown-field", "texts[0].prov[0].bbox.producer"),
    (lambda d: d["texts"][0]["comments"][0], "perception-unknown-field", "texts[0].comments[0].producer"),
    (lambda d: d["tables"][0]["data"]["table_cells"][0], "perception-unknown-field",
     "tables[0].data.table_cells[0].producer"),
    (lambda d: d["key_value_items"][0]["graph"]["cells"][0], "perception-unknown-field",
     "key_value_items[0].graph.cells[0].producer"),
    (lambda d: d["pictures"][0]["annotations"][0], "perception-unknown-field", "pictures[0].annotations[0].producer"),
    (lambda d: d["pages"]["1"], "perception-unknown-field", "pages.1.producer"),
    (lambda d: d["furniture"], "perception-unknown-field", "furniture.producer"),
])
def test_an_undeclared_key_is_refused_at_any_level(built, where, reason, field):
    doc = _every_label_doc(built)
    where(doc)["producer"] = "x"
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.check_docling_keys(doc)
    assert (caught.value.reason, caught.value.signals) == (reason, {"input": "docling", "field": field, "declared": "x"})


def test_a_grid_cell_is_a_plain_cell_and_carries_no_ref(built):
    doc = _every_label_doc(built)
    _rich_grid_cell(doc)["ref"] = {"$ref": "#/texts/0"}
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.check_docling_keys(doc)
    assert caught.value.signals["field"] == "tables[0].data.grid[0][1].ref"


def test_the_check_stops_at_the_open_meta_models(built):
    doc = _every_label_doc(built)
    doc["texts"][0]["meta"]["producer"] = {"any": ["thing"]}
    doc["pictures"][0]["meta"] = {"producer": 1}
    doc["groups"][0]["meta"] = {"producer": 1}
    DJ.check_docling_keys(doc)


def test_a_media_track_source_refuses_the_document(built):
    doc = _every_label_doc(built)
    doc["texts"][0]["source"] = []
    DJ.check_docling_keys(doc)
    track = [{"kind": "track", "start_time": 0.0, "end_time": 1.0}]
    doc["texts"][0]["source"] = track
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.check_docling_keys(doc)
    assert (caught.value.reason, caught.value.signals) == (
        "perception-schema-unsupported", {"input": "docling", "field": "texts[0].source", "declared": track})


def _drop(holder: dict, key: str) -> None:
    del holder[key]


@pytest.mark.parametrize("change,field,declared", [
    (lambda d: _drop(d, "name"), "name", None),
    (lambda d: _drop(d["texts"][0], "self_ref"), "texts[0].self_ref", None),
    (lambda d: _drop(d["texts"][0], "orig"), "texts[0].orig", None),
    (lambda d: _drop(d["tables"][0], "data"), "tables[0].data", None),
    (lambda d: _drop(d["texts"][0]["prov"][0]["bbox"], "l"), "texts[0].prov[0].bbox.l", None),
    (lambda d: _drop(d["texts"][0]["comments"][0], "$ref"), "texts[0].comments[0].$ref", None),
    (lambda d: _drop(d["key_value_items"][0]["graph"]["cells"][0], "cell_id"),
     "key_value_items[0].graph.cells[0].cell_id", None),
    (lambda d: d["texts"][0].update(prov="x"), "texts[0].prov", "x"),
    (lambda d: d["texts"][0].update(prov=None), "texts[0].prov", None),
    (lambda d: d["texts"][0]["prov"][0].update(bbox=[1, 2, 3, 4]), "texts[0].prov[0].bbox", [1, 2, 3, 4]),
    (lambda d: d["texts"][0].update(meta="x"), "texts[0].meta", "x"),
    (lambda d: d["pictures"][0].update(source=None), "pictures[0].source", None),
    (lambda d: d.update(pages=[]), "pages", []),
    (lambda d: d["pages"].update({"1": 1}), "pages.1", 1),
    (lambda d: d["tables"][0]["data"]["table_cells"].append("x"), "tables[0].data.table_cells[2]", "x"),
])
def test_a_missing_required_key_or_a_wrong_kind_is_refused(built, change, field, declared):
    doc = _every_label_doc(built)
    change(doc)
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.check_docling_keys(doc)
    assert (caught.value.reason, caught.value.signals) == (
        "perception-schema-unsupported", {"input": "docling", "field": field, "declared": declared})


def test_null_is_kept_where_the_schema_allows_it(built):
    doc = _every_label_doc(built)
    doc["texts"][0].update(parent=None, meta=None, formatting=None)
    doc["pictures"][0]["image"] = None
    doc["key_value_items"][0]["graph"]["cells"][0].update(item_ref=None, prov=None)
    doc["origin"] = None
    DJ.check_docling_keys(doc)
    nullable = {(n, k) for n, m in DJ.DOCLING_KEYS.items() for k in m.get("nullable", ())}
    assert ("ProvenanceItem", "bbox") not in nullable and ("TextItem", "prov") not in nullable
    assert all(DJ.DOCLING_KEYS[n]["keys"][k] != "v" for n, k in nullable)


def test_a_models_own_keys_are_checked_before_its_values(built):
    doc = _every_label_doc(built)
    doc["texts"][0]["prov"] = "x"
    doc["texts"][0]["producer"] = 1
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.check_docling_keys(doc)
    assert caught.value.reason == "perception-unknown-field"


def test_an_undeclared_docling_key_refuses_the_whole_document(built, tmp_path):
    copy = _copy(built, "docling_every_label", tmp_path)
    doc = _sidecar(copy, "docling")
    doc["texts"][1]["prov"][0]["producer"] = "x"
    F._replace_artefact(copy, "docling", F.canonical_json(doc))
    refusal = _refused(copy, _source_sha(copy))
    assert (refusal.reason, refusal.signals["field"]) == ("perception-unknown-field", "texts[1].prov[0].producer")


# --- traversal and reading order (draft §3.2; K10.8) --------------------------------------------

def _texts(*specs) -> dict:
    return F.docling_doc([F.A4], texts=[{"label": "text", **s} for s in specs])


def test_every_label_set_reaches_every_item_once_in_reading_order(built):
    doc = _every_label_doc(built)
    walk = DJ.traverse(doc)
    refs = [v.ref for v in walk.visits]
    every = [f"#/{n}/{i}" for n in DJ.ITEM_LISTS for i in range(len(doc.get(n) or ()))]
    assert sorted(refs) == sorted(every) and len(set(refs)) == len(refs)
    assert walk.counts == {} and walk.trace == [] and walk.groups_read == len(F.GROUP_LABELS) + 2   # + form_area, list
    assert refs.index("#/texts/33") == refs.index("#/tables/0") + 1        # the rich cell's text, under its table
    members = {v.item["orig"]: v.group["label"] for v in walk.visits if v.group and "orig" in v.item}
    assert {members[f"member of {g}"] for g in F.GROUP_LABELS} == set(F.GROUP_LABELS)
    assert members["LIST_ITEM"] == "list"


def test_reading_order_is_the_order_of_children_not_of_the_lists():
    walk = DJ.traverse(_texts({"orig": "A", "order": 2}, {"orig": "B", "order": 1}, {"orig": "C", "order": 3}))
    assert [v.item["orig"] for v in walk.visits] == ["B", "A", "C"]
    assert {v.root for v in walk.visits} == {"body"}


def test_an_unreached_item_is_counted_orphan_with_its_ref():
    walk = DJ.traverse(_texts({"orig": "A"}, {"orig": "B", "orphan": True}))
    assert [v.ref for v in walk.visits] == ["#/texts/0"]
    assert (walk.counts, walk.trace) == ({"orphan-item": 1}, [("orphan-item", "#/texts/1")])


def test_the_furniture_root_is_read_after_the_body_and_counted():
    walk = DJ.traverse(_texts({"orig": "F", "parent": "furniture"}, {"orig": "A"}))
    assert [(v.item["orig"], v.root) for v in walk.visits] == [("A", "body"), ("F", "furniture")]
    assert walk.trace == [("furniture-root-used", "#/texts/0")]


def test_an_empty_group_is_read_and_counted():
    doc = _texts({"orig": "A"})
    doc["groups"].append({"self_ref": "#/groups/0", "parent": {"$ref": "#/body"}, "children": [],
                          "content_layer": "body", "name": "group", "label": "section"})
    doc["body"]["children"].append({"$ref": "#/groups/0"})
    walk = DJ.traverse(doc)
    assert (walk.groups_read, walk.trace) == (1, [("empty-group", "#/groups/0")])


def test_the_group_path_runs_through_items():
    doc = F.docling_doc([F.A4], pictures=[{"label": "picture", "group": ("picture_area", "g")}],
                        texts=[{"label": "text", "orig": "inside", "parent": ("pictures", 0)}])
    walk = {v.ref: v for v in DJ.traverse(doc).visits}
    inside = walk["#/texts/0"]
    assert inside.group == {"ref": "#/groups/0", "label": "picture_area"} and inside.groups == ("#/groups/0",)
    assert inside.parent == "#/pictures/0" and walk["#/pictures/0"].parent is None   # a group is no parent


def test_the_parent_is_the_nearest_item_through_groups():
    doc = F.docling_doc([F.A4], tables=[{"num_rows": 0, "num_cols": 0}],
                        texts=[{"label": "text", "orig": "T", "parent": ("tables", 0), "group": ("section", "s")},
                               {"label": "text", "orig": "B"}])
    walk = {v.item.get("orig", v.ref): v for v in DJ.traverse(doc).visits}
    assert (walk["T"].parent, walk["T"].group["label"]) == ("#/tables/0", "section")
    assert walk["B"].parent is None and walk["#/tables/0"].parent is None


@pytest.mark.parametrize("pointer,field", [
    ({"$ref": "#/texts/0"}, "body.children[1]"),        # reached twice
    ({"$ref": "#/body"}, "body.children[1]"),           # a cycle back to the root
    ({"$ref": "#/texts/9"}, "body.children[1]"),        # names no item
    ({"$ref": "texts/0"}, "body.children[1]"),          # not a ref
    ({"$ref": "#/groups/x"}, "body.children[1]"),
])
def test_a_malformed_tree_is_refused(pointer, field):
    doc = _texts({"orig": "A"})
    doc["body"]["children"].append(pointer)
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.traverse(doc)
    assert (caught.value.reason, caught.value.signals) == (
        "perception-unknown-field", {"input": "docling", "field": field, "declared": pointer["$ref"]})


def test_a_child_reached_twice_inside_an_item_names_its_pointer():
    doc = F.docling_doc([F.A4], tables=[{"num_rows": 0, "num_cols": 0}],
                        texts=[{"label": "text", "orig": "A"}])
    doc["tables"][0]["children"].append({"$ref": "#/texts/0"})
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.traverse(doc)
    assert caught.value.signals["field"] == "tables[0].children[0]"


@pytest.mark.parametrize("parent,reason,field,declared", [
    ("#/tables/0", "perception-schema-unsupported", "texts[0].parent", "#/tables/0"),
    ("#/body", "perception-unknown-field", "tables[0].children[0]", "#/texts/0"),
])
def test_an_item_listed_by_two_holders_fails_the_first_check_in_walk_order(parent, reason, field, declared):
    """GC26 (review N31, ruled P): per pointer, the ref's form and target, then reached twice
    (`perception-unknown-field`: the tree's pointers are wrong), then `self_ref` and `parent`
    (`perception-schema-unsupported`: the node's own declaration contradicts its place). The
    body lists the text before the table does: a `parent` naming the table fails at the body's
    pointer; one naming the body passes there and fails as reached twice at the table's."""
    doc = F.docling_doc([F.A4], texts=[{"label": "text", "orig": "A"}], tables=[{"num_rows": 0, "num_cols": 0}])
    assert [c["$ref"] for c in doc["body"]["children"]] == ["#/texts/0", "#/tables/0"]
    doc["tables"][0]["children"].append({"$ref": "#/texts/0"})
    doc["texts"][0]["parent"] = {"$ref": parent}
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.traverse(doc)
    assert (caught.value.reason, caught.value.signals) == (
        reason, {"input": "docling", "field": field, "declared": declared})


def _group_of_one(doc: dict) -> dict:
    """`doc` with its first text moved into a new `section` group under the body."""
    doc["groups"].append({"self_ref": "#/groups/0", "parent": {"$ref": "#/body"},
                          "children": [{"$ref": "#/texts/0"}], "content_layer": "body",
                          "name": "group", "label": "section"})
    doc["body"]["children"][0] = {"$ref": "#/groups/0"}
    doc["texts"][0]["parent"] = {"$ref": "#/groups/0"}
    return doc


@pytest.mark.parametrize("change,field,declared", [
    (lambda d: d["texts"][0].update(self_ref="#/texts/1"), "texts[0].self_ref", "#/texts/1"),
    (lambda d: d["texts"][1].update(self_ref=None), "texts[1].self_ref", None),
    (lambda d: d["texts"][0].update(parent={"$ref": "#/furniture"}), "texts[0].parent", "#/furniture"),
    (lambda d: d["texts"][1].update(parent=None), "texts[1].parent", None),
    (lambda d: d["texts"][1].pop("parent"), "texts[1].parent", None),          # absent: review N32
    (lambda d: _group_of_one(d)["groups"][0].update(self_ref="#/groups/3"), "groups[0].self_ref", "#/groups/3"),
    (lambda d: _group_of_one(d)["texts"][0].update(parent={"$ref": "#/body"}), "texts[0].parent", "#/body"),
])
def test_an_item_with_two_identifiers_is_refused(change, field, declared):
    doc = _texts({"orig": "A"}, {"orig": "B"})
    change(doc)
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.traverse(doc)
    assert (caught.value.reason, caught.value.signals) == (
        "perception-schema-unsupported", {"input": "docling", "field": field, "declared": declared})


def test_a_consistent_group_passes_the_identity_check():
    walk = DJ.traverse(_group_of_one(_texts({"orig": "A"}, {"orig": "B"})))
    assert [(v.ref, v.group and v.group["ref"]) for v in walk.visits] == [("#/texts/0", "#/groups/0"), ("#/texts/1", None)]


@pytest.mark.parametrize("name", LOADABLE)
def test_every_loadable_set_is_traversed_without_skips(built, name):
    walk = DJ.traverse(_sidecar(built[name], "docling"))
    assert walk.counts == {}, walk.trace


# --- labels and record kinds (draft §3.3; K10.7) ------------------------------------------------

def test_every_item_label_of_the_every_label_set_has_one_declared_outcome(built):
    doc = _every_label_doc(built)
    labels = {item["label"] for name in DJ.ITEM_LISTS for item in doc.get(name) or ()}
    assert {label for label in labels if DJ.record_kind(label) is None} == {"grading_scale"}
    assert set(DJ.RECORD_KIND) == labels - {"grading_scale"}           # no outcome left untested
    assert set(DJ.GROUP_LABELS) == set(F.GROUP_LABELS) == {g["label"] for g in doc["groups"]}


def test_record_kinds_are_the_labels_except_three_declared_cases():
    renamed = {label: kind for label, kind in DJ.RECORD_KIND.items() if label != kind}
    assert renamed == {"marker": "marker_text", "chart": "picture", "document_index": "table"}
    assert not set(DJ.RECORD_KIND.values()) & set(DJ.OTHER_RECORD_KINDS)
    assert "marker" not in DJ.RECORD_KIND.values()
    assert DJ.record_kind("grading_scale") is None and DJ.record_kind(None) is None


def test_the_label_table_matches_the_pinned_schemas_item_labels():
    allowed = {label for model in DJ.DOCLING_KEYS.values() if model["extra"] == "forbid"
               and "self_ref" in model["required"] for label in model.get("match", {}).get("label", ())}
    assert allowed - set(DJ.GROUP_LABELS) == set(DJ.RECORD_KIND)


# --- text records (draft §3.4; FREEZE_S2 :27-:28, K10.10; GC21; GC26; GC29) ----------------------

Q = 0.01


def _pset(doc: dict) -> DJ.PerceivedSet:
    """A loaded set around `doc`, for the record builders: one S1 page entry per Docling page.
    The records read only `page_box` and `rotation_applied` there, so every entry is A4."""
    pages = [F.manifest_page(int(n), F.A4) for n in sorted(doc["pages"], key=int)]
    return DJ.PerceivedSet(manifest={"pages": pages}, docling=doc, confidence={}, reading2=None, marks=None)


def _text_records(doc: dict) -> tuple[list, DJ.Traversal]:
    walk = DJ.traverse(doc)
    return DJ.text_records(_pset(doc), walk, Q), walk


def _loaded(built, name: str) -> DJ.PerceivedSet:
    return DJ.load_perceived_set(built[name], _source_sha(built[name]))


def _text_models() -> dict[str, dict]:
    """label -> model, for the forbid-extra item models of the pinned schema that hold `orig`."""
    return {label: model for model in DJ.DOCLING_KEYS.values()
            if model["extra"] == "forbid" and "orig" in model["keys"]
            for label in model.get("match", {}).get("label", ())}


def test_text_labels_are_the_pinned_item_labels_that_hold_orig():
    assert set(DJ.TEXT_LABELS) == set(_text_models()) and len(DJ.TEXT_LABELS) == 21
    assert set(DJ.TEXT_LABELS) <= set(DJ.RECORD_KIND)
    assert set(DJ.TEXT_FACT_SETS) == {DJ.RECORD_KIND[label] for label in DJ.TEXT_LABELS}


def test_every_key_of_a_text_model_is_a_fact_or_has_a_declared_use():
    derived = {"group", "groups", "charspan"}                     # from the path and the prov
    for label, model in _text_models().items():
        facts = set(DJ.TEXT_FACT_SETS[DJ.RECORD_KIND[label]])
        keys = set(model["keys"])
        assert keys - facts - set(DJ.TEXT_KEYS_USED) == set(), label
        assert facts - derived - keys == set(), label
    assert "level" not in DJ.TEXT_FACT_SETS["title"] and "level" in DJ.TEXT_FACT_SETS["section_header"]


@pytest.mark.parametrize("spans,orig,tiles", [
    ([[0, 5]], "abcde", True),
    ([[0, 0]], "", True),
    ([[0, 10], [10, 22]], "continued across pages", True),
    ([[0, 9], [10, 19]], "joined by one space", True),       # Docling's one-space gap (workspace run R7; GC29 (1))
    ([[0, 3], [5, 8]], "abc\t\nxyz", True),                 # any whitespace
    ([[0, 3], [4, 7], [8, 11]], "abc def ghi", True),
    ([[0, 10], [10, 23]], "continued across pages", False),  # past the end
    ([[0, 3], [8, 17]], "gap between parts", False),         # a gap that is not whitespace
    ([[0, 3], [5, 8]], "abc x xyz", False),                  # whitespace and more
    ([[0, 6], [4, 10]], "abcdefghij", False),                # an overlap
    ([[0, 5], [6, 9], [5, 6]], "abcde fgh", False),          # back
    ([[1, 5]], " abcd", False),                              # not from 0, even after whitespace
    ([[0, 4]], "abcd ", False),                              # not to the end, even before whitespace
    ([[0, 2], [1, 1]], "ab", False),
])
def test_charspans_tile_across_whitespace_only(spans, orig, tiles):
    assert DJ.charspans_tile(spans, orig) is tiles


def test_text_records_of_the_text_set(built):
    pset = _loaded(built, "docling_text")
    walk = DJ.traverse(pset.docling)
    records = DJ.text_records(pset, walk, Q)
    raw = pset.docling["texts"][0]
    assert raw["orig"] == "Raw  text\xa0as read" and raw["text"] == "Raw text as read"
    got = [(r.kind, r.locator.self_ref, r.locator.part, r.locator.page, r.text) for r in records]
    assert got == [
        ("text", "#/texts/0", 0, 1, raw["orig"]),
        ("text", "#/texts/1", 0, 1, "continued "),
        ("text", "#/texts/1", 1, 2, "across pages"),
        ("text", "#/texts/2", 0, 1, "gap between parts"),       # not tiling: all on part 0
        ("text", "#/texts/2", 1, 2, None),
        ("text", "#/texts/3", 0, 1, "Température 20 °C — révision β"),
        ("formula", "#/texts/4", 0, 1, ""),
        ("text", "#/texts/5", 0, 1, "joined by"),                # the joining space in no record
        ("text", "#/texts/5", 1, 2, "one space"),
        ("text", "#/texts/6", 0, 1, "inter-"),
        ("text", "#/texts/6", 1, 2, "national law"),
    ]
    assert walk.counts == {"charspan-not-tiling": 1, "empty-text": 1}
    assert walk.trace == [("charspan-not-tiling", "#/texts/2"), ("empty-text", "#/texts/4")]
    assert records[0].facts["text"] == "Raw text as read"
    assert all("text" not in r.facts for r in records[1:9])
    assert [r.facts["charspan"] for r in records[1:5]] == [[0, 10], [10, 22], [0, 3], [8, 17]]
    assert [r.facts["charspan"] for r in records[7:]] == [[0, 9], [10, 19], [0, 6], [7, 19]]
    first = records[1].locator
    assert (first.bbox, first.coord_origin, first.page_box, first.rotation_applied) == (
        (72.0, 100.0, 300.0, 80.0), "BOTTOMLEFT", "crop", 0)


def test_item_level_facts_go_on_every_part_whole(built):
    """Review N38: on a multi-part item, every fact but `charspan` is the item's and goes on each
    part whole, Docling's `text` included: it counts its own characters, not `orig`'s, so it
    cannot be cut by the parts' spans."""
    pset = _loaded(built, "docling_text")
    records = [r for r in DJ.text_records(pset, DJ.traverse(pset.docling), Q) if r.locator.self_ref == "#/texts/6"]
    assert [r.text for r in records] == ["inter-", "national law"]
    shared = [{k: v for k, v in r.facts.items() if k != "charspan"} for r in records]
    assert shared[0] == shared[1] and shared[0]["text"] == "international law"


def test_parts_and_gaps_rebuild_orig_exactly(built):
    """K10.10 (GC29 (1)): the parts' texts and the whitespace gaps between their charspans
    rebuild `orig`; a set that does not tile has the whole `orig` on part 0."""
    pset = _loaded(built, "docling_text")
    walk = DJ.traverse(pset.docling)
    records = DJ.text_records(pset, walk, Q)
    by_ref: dict[str, list] = {}
    for r in records:
        by_ref.setdefault(r.locator.self_ref, []).append(r)
    not_tiling = {ref for reason, ref in walk.trace if reason == "charspan-not-tiling"}
    assert not_tiling == {"#/texts/2"}
    for ref, parts in by_ref.items():
        item = pset.docling["texts"][int(ref.rsplit("/", 1)[1])]
        assert [p.locator.part for p in parts] == list(range(len(item["prov"])))
        if ref in not_tiling:
            assert [p.text for p in parts] == [item["orig"]] + [None] * (len(parts) - 1)
            continue
        spans = [p.facts["charspan"] for p in parts]
        gaps = [item["orig"][a[1]:b[0]] for a, b in zip(spans, spans[1:])] + [""]
        assert all(g == "" or g.isspace() for g in gaps)
        assert "".join(p.text + g for p, g in zip(parts, gaps)) == item["orig"]


@pytest.mark.parametrize("name", LOADABLE)
def test_text_facts_stay_within_their_kinds_set(built, name):
    pset = _loaded(built, name)
    for record in DJ.text_records(pset, DJ.traverse(pset.docling), Q):
        assert set(record.facts) <= set(DJ.TEXT_FACT_SETS[record.kind]), (name, record.kind)
        assert {"label", "content_layer", "charspan"} <= set(record.facts)
        assert record.locator.coord_origin == "BOTTOMLEFT" and record.locator.cell_id is None


def test_every_label_text_records_carry_their_facts_verbatim(built):
    pset = _loaded(built, "docling_every_label")
    walk = DJ.traverse(pset.docling)
    records = DJ.text_records(pset, walk, Q)
    assert walk.counts == {}
    by_label = {}
    for r in records:
        by_label.setdefault(r.facts["label"], r)
    assert set(by_label) == set(DJ.TEXT_LABELS)
    assert by_label["marker"].kind == "marker_text"
    texts = pset.docling["texts"]
    for label, r in by_label.items():
        item = texts[int(r.locator.self_ref.rsplit("/", 1)[1])]
        assert r.text == item["orig"] and r.facts["meta"] == item["meta"]
        assert r.facts["comments"] == [{"$ref": "#/texts/2", "range": [0, 1]}] == item["comments"]
        for name in DJ.TEXT_FACTS_BY_LABEL.get(label, ()):
            assert r.facts[name] == item[name], (label, name)
    assert "level" not in by_label["title"].facts
    assert by_label["section_header"].facts["level"] == 1
    assert (by_label["list_item"].facts["enumerated"], by_label["list_item"].facts["marker"]) == (False, "-")
    assert by_label["list_item"].facts["group"] == {"ref": "#/groups/0", "label": "list"}
    assert by_label["list_item"].facts["groups"] == ["#/groups/0"]
    assert by_label["code"].facts["captions"] == [{"$ref": "#/texts/6"}]
    first_text = by_label["text"]
    assert first_text.facts["formatting"]["bold"] is True and first_text.facts["hyperlink"] == "annex-1"
    rich = next(r for r in records if r.text == "RICH")
    assert rich.facts["parent"] == "#/tables/0"


def test_an_optional_fact_is_absent_when_null_or_empty():
    doc = _texts({"orig": "plain"})
    item = doc["texts"][0]
    item.update(formatting=None, hyperlink=None, meta=None, comments=[])
    records, walk = _text_records(doc)
    assert set(records[0].facts) == {"label", "content_layer", "charspan"}
    assert records[0].facts == {"label": "text", "content_layer": "body", "charspan": [0, 5]}


def test_an_item_without_provenance_gives_no_record_and_is_counted():
    records, walk = _text_records(_texts({"orig": "kept"}, {"orig": "no place", "prov": []}))
    assert [r.locator.self_ref for r in records] == ["#/texts/0"]
    assert walk.trace == [("item-without-provenance", "#/texts/1")]


def test_a_code_image_is_never_read_and_is_counted():
    doc = F.docling_doc([F.A4], texts=[{"label": "code", "orig": "x = 1"}])
    doc["texts"][0]["image"] = {"mimetype": "image/png", "dpi": 72, "size": {"width": 1, "height": 1},
                                "uri": "data:image/png;base64,AAAA"}
    records, walk = _text_records(doc)
    assert walk.trace == [("image-not-retained", "#/texts/0")]
    assert "image" not in records[0].facts and "data:" not in json.dumps(records[0].to_dict())


def test_a_box_of_zero_width_or_height_is_kept():
    records, walk = _text_records(_texts({"orig": "a", "bbox": (72.0, 700.0, 72.0, 700.0)}))
    assert records[0].locator.bbox == (72.0, 700.0, 72.0, 700.0) and walk.counts == {}


def test_the_page_edge_is_compared_on_the_quantum():
    """GC29 R3: the quantized box against the page size quantized the same way, no tolerance."""
    doc = _texts({"orig": "edge", "bbox": (0.0, 841.924, 595.2, 800.0)})
    doc["pages"]["1"]["size"]["height"] = 841.9249
    records, walk = _text_records(doc)
    assert records[0].locator.bbox[1] == 841.92 and walk.counts == {}
    doc["texts"][0]["prov"][0]["bbox"]["t"] = 841.926
    assert _text_records(doc)[1].trace == [("bbox-outside-page", "#/texts/0")]


def test_a_box_outside_its_page_is_kept_and_counted():
    records, walk = _text_records(_texts({"orig": "edge", "bbox": (-3.004, 850.0, 100.0, 830.0)}))
    assert records[0].locator.bbox == (-3.0, 850.0, 100.0, 830.0)          # quantized, not clamped
    assert walk.trace == [("bbox-outside-page", "#/texts/0")]


def test_a_topleft_item_box_is_flipped_with_the_page_height():
    doc = _texts({"orig": "top"})
    doc["texts"][0]["prov"][0]["bbox"] = {"l": 72.0, "t": 21.92, "r": 300.0, "b": 41.92,
                                          "coord_origin": "TOPLEFT"}
    records, walk = _text_records(doc)
    assert records[0].locator.bbox == (72.0, 820.0, 300.0, 800.0) and walk.counts == {}


@pytest.mark.parametrize("change,field", [
    (lambda p: p.update(page_no=2), "texts[0].prov[0].page_no"),
    (lambda p: p.update(page_no=0), "texts[0].prov[0].page_no"),
    (lambda p: p.update(page_no=True), "texts[0].prov[0].page_no"),
    (lambda p: p["bbox"].update(coord_origin="CENTER"), "texts[0].prov[0].bbox.coord_origin"),
    (lambda p: p["bbox"].update(t=10.0, b=20.0), "texts[0].prov[0].bbox"),
    (lambda p: p["bbox"].update(coord_origin="TOPLEFT", t=20.0, b=10.0), "texts[0].prov[0].bbox"),
    (lambda p: p["bbox"].update(l=300.0, r=72.0), "texts[0].prov[0].bbox"),
    (lambda p: p["bbox"].update(l="72"), "texts[0].prov[0].bbox"),
    (lambda p: p.update(charspan=[0]), "texts[0].prov[0].charspan"),
    (lambda p: p.update(charspan=[0, 2.0]), "texts[0].prov[0].charspan"),
])
def test_a_malformed_provenance_refuses_the_document(change, field):
    doc = _texts({"orig": "ab"})
    change(doc["texts"][0]["prov"][0])
    with pytest.raises(DJ.PerceptionRefused) as caught:
        _text_records(doc)
    assert (caught.value.reason, caught.value.signals["field"]) == ("perception-schema-unsupported", field)


@pytest.mark.parametrize("value", [None, 0.0, -1.0, "595.2"])
def test_a_page_without_a_usable_size_refuses_the_document(value):
    doc = _texts({"orig": "ab"})
    doc["pages"]["1"]["size"]["width"] = value
    with pytest.raises(DJ.PerceptionRefused) as caught:
        _text_records(doc)
    assert (caught.value.reason, caught.value.signals["field"]) == ("perception-schema-unsupported",
                                                                    "pages.1.size.width")


def test_text_records_of_the_geometry_set_keep_each_page_frame(built):
    pset = _loaded(built, "docling_geometry")
    walk = DJ.traverse(pset.docling)
    got = [(r.locator.page, r.locator.bbox, r.locator.page_box, r.locator.rotation_applied)
           for r in DJ.text_records(pset, walk, Q)]
    assert got == [
        (1, (72.0, 720.0, 300.0, 700.0), "crop", 0),
        (1, (72.0, 650.01, 300.0, 630.01), "crop", 0),       # off the grid: quantized
        (1, (72.0, 850.0, 300.0, 830.0), "crop", 0),         # above the page: kept
        (2, (72.0, 500.0, 700.0, 480.0), "crop", 0),
        (3, (72.0, 720.0, 300.0, 700.0), "crop", 90),        # /Rotate applied by Docling, recorded
    ]
    assert walk.trace == [("bbox-outside-page", "#/texts/2")]



# --- graph cells (draft §3.3; GC21 h; GC26; GC29 (2)) -------------------------------------------

def _kv(*cells, links=()) -> dict:
    return F.docling_doc([F.A4], key_value_items=[{"cells": list(cells), "links": list(links)}])


def _cell_records(doc: dict) -> tuple[list, DJ.Traversal]:
    walk = DJ.traverse(doc)
    return DJ.graph_cell_records(_pset(doc), walk, Q), walk


def test_graph_cell_facts_are_the_keys_a_graph_cell_holds():
    model = DJ.DOCLING_KEYS["GraphCell"]
    keys, facts = set(model["keys"]), set(DJ.GRAPH_CELL_FACTS)
    assert keys - facts - set(DJ.GRAPH_CELL_KEYS_USED) == set()
    assert facts - {"parent", "charspan"} <= keys
    assert not {"content_layer", "meta", "comments", "group", "groups"} & facts
    assert set(DJ.GRAPH_LABELS) == {label for name in ("KeyValueItem", "FormItem")
                                    for label in DJ.DOCLING_KEYS[name]["match"]["label"]}


def test_every_label_graph_cells_emit_every_declared_fact(built):
    pset = _loaded(built, "docling_every_label")
    walk = DJ.traverse(pset.docling)
    records = DJ.graph_cell_records(pset, walk, Q)
    got = [(r.kind, r.locator.self_ref, r.locator.cell_id, r.locator.part, r.text) for r in records]
    assert got == [("graph_cell", "#/key_value_items/0", 0, 0, "Ref"),
                   ("graph_cell", "#/key_value_items/0", 1, 0, "A- 1"),
                   ("graph_cell", "#/form_items/0", 0, 0, ""),
                   ("graph_cell", "#/form_items/1", 0, 0, "Signed"),
                   ("graph_cell", "#/form_items/1", 1, 0, "yes")]
    assert walk.trace == [("empty-text", "#/form_items/0", {"cell_id": 0})]
    assert set().union(*(r.facts for r in records)) == set(DJ.GRAPH_CELL_FACTS)
    assert records[1].facts == {"label": "value", "parent": "#/key_value_items/0", "charspan": [0, 4],
                                "text": "A-1", "item_ref": {"$ref": "#/texts/19"}}
    assert records[0].facts == {"label": "key", "parent": "#/key_value_items/0", "charspan": [0, 3]}
    item_ref = records[1].facts["item_ref"]["$ref"]
    assert pset.docling["texts"][int(item_ref.rsplit("/", 1)[1])]["label"] == "field_value"


@pytest.mark.parametrize("name", LOADABLE)
def test_graph_cell_facts_stay_within_their_set(built, name):
    pset = _loaded(built, name)
    for record in DJ.graph_cell_records(pset, DJ.traverse(pset.docling), Q):
        assert set(record.facts) <= set(DJ.GRAPH_CELL_FACTS) and record.locator.cell_id is not None


def test_a_cell_without_provenance_is_counted_once_with_its_cell_id():
    records, walk = _cell_records(_kv({"label": "key", "cell_id": 0, "text": "K", "page": 1},
                                      {"label": "value", "cell_id": 7, "text": "V"}))
    assert [r.locator.cell_id for r in records] == [0]
    assert walk.trace == [("item-without-provenance", "#/key_value_items/0", {"cell_id": 7})]


def test_a_topleft_cell_box_is_flipped_and_an_outside_one_counted():
    doc = _kv({"label": "key", "cell_id": 0, "text": "K", "page": 1},
              {"label": "value", "cell_id": 1, "text": "V", "page": 1, "bbox": (72.0, 850.0, 90.0, 830.0)})
    doc["key_value_items"][0]["graph"]["cells"][0]["prov"]["bbox"] = {
        "l": 72.0, "t": 21.92, "r": 90.0, "b": 41.92, "coord_origin": "TOPLEFT"}
    records, walk = _cell_records(doc)
    assert [r.locator.bbox for r in records] == [(72.0, 820.0, 90.0, 800.0), (72.0, 850.0, 90.0, 830.0)]
    assert walk.trace == [("bbox-outside-page", "#/key_value_items/0", {"cell_id": 1})]


def test_a_cell_charspan_that_does_not_tile_keeps_the_whole_text():
    records, walk = _cell_records(_kv({"label": "key", "cell_id": 3, "text": "Ref", "page": 1,
                                       "charspan": (0, 2)}))
    assert records[0].text == "Ref" and records[0].facts["charspan"] == [0, 2]
    assert walk.trace == [("charspan-not-tiling", "#/key_value_items/0", {"cell_id": 3})]


@pytest.mark.parametrize("change,field", [
    (lambda c: c.update(cell_id="0"), "key_value_items[0].graph.cells[0].cell_id"),
    (lambda c: c.update(cell_id=True), "key_value_items[0].graph.cells[0].cell_id"),
    (lambda c: c.update(orig=None), "key_value_items[0].graph.cells[0].orig"),
    (lambda c: c["prov"].update(charspan=[0]), "key_value_items[0].graph.cells[0].prov.charspan"),
    (lambda c: c["prov"].update(page_no=2), "key_value_items[0].graph.cells[0].prov.page_no"),
    (lambda c: c["prov"]["bbox"].update(l=90.0, r=72.0), "key_value_items[0].graph.cells[0].prov.bbox"),
    (lambda c: c.update(prov=[]), "key_value_items[0].graph.cells[0].prov"),
])
def test_a_malformed_cell_refuses_the_document(change, field):
    doc = _kv({"label": "key", "cell_id": 0, "text": "K", "page": 1})
    change(doc["key_value_items"][0]["graph"]["cells"][0])
    with pytest.raises(DJ.PerceptionRefused) as caught:
        _cell_records(doc)
    assert (caught.value.reason, caught.value.signals["field"]) == ("perception-schema-unsupported", field)


@pytest.mark.parametrize("change,field,declared", [
    (lambda g: g["cells"][1].update(cell_id=0), "key_value_items[0].graph.cells[1].cell_id", 0),
    (lambda g: g["links"][0].update(source_cell_id=5), "key_value_items[0].graph.links[0].source_cell_id", 5),
    (lambda g: g["links"][0].update(target_cell_id=9), "key_value_items[0].graph.links[0].target_cell_id", 9),
])
def test_a_duplicate_cell_id_or_a_link_naming_no_cell_refuses_the_document(change, field, declared):
    doc = _kv({"label": "key", "cell_id": 0, "text": "K", "page": 1},
              {"label": "value", "cell_id": 1, "text": "V", "page": 1}, links=[("to_value", 0, 1)])
    change(doc["key_value_items"][0]["graph"])
    for build in (_cell_records, _item_records):
        with pytest.raises(DJ.PerceptionRefused) as caught:
            build(doc)
        assert caught.value.reason == "perception-unknown-field"
        assert caught.value.signals == {"input": "docling", "field": field, "declared": declared}


def test_a_link_to_a_cell_of_another_graph_names_no_cell_of_its_own():
    doc = F.docling_doc([F.A4], key_value_items=[{"cells": [{"label": "key", "cell_id": 0, "page": 1}],
                                                  "links": [("to_value", 0, 5)]}],
                        form_items=[{"cells": [{"label": "value", "cell_id": 5, "page": 1}]}])
    with pytest.raises(DJ.PerceptionRefused) as caught:
        _cell_records(doc)
    assert (caught.value.reason, caught.value.signals["field"]) == (
        "perception-unknown-field", "key_value_items[0].graph.links[0].target_cell_id")


@pytest.mark.parametrize("value", ["1", True, None, 1.0])
def test_a_link_end_that_is_not_an_integer_is_a_wrong_kind(value):
    doc = _kv({"label": "key", "cell_id": 1, "text": "K", "page": 1}, links=[("to_value", 1, 1)])
    doc["key_value_items"][0]["graph"]["links"][0]["source_cell_id"] = value
    with pytest.raises(DJ.PerceptionRefused) as caught:
        _cell_records(doc)
    assert caught.value.reason == "perception-schema-unsupported"
    assert caught.value.signals == {"input": "docling", "declared": value,
                                    "field": "key_value_items[0].graph.links[0].source_cell_id"}


def test_one_cell_id_in_two_graphs_is_not_a_duplicate():
    doc = F.docling_doc([F.A4], key_value_items=[{"cells": [{"label": "key", "cell_id": 0, "page": 1}]}],
                        form_items=[{"cells": [{"label": "value", "cell_id": 0, "page": 1}]}])
    records, walk = _cell_records(doc)
    assert [(r.locator.self_ref, r.locator.cell_id) for r in records] == [
        ("#/key_value_items/0", 0), ("#/form_items/0", 0)]


# --- key-value, form and field items (draft §3.3; GC21 e, f, j; GC32 (1)) ------------------------

ITEM_MODELS = {"key_value_region": "KeyValueItem", "form": "FormItem",
               "field_region": "FieldRegionItem", "field_item": "FieldItem"}


def _item_records(doc: dict) -> tuple[list, DJ.Traversal]:
    walk = DJ.traverse(doc)
    return DJ.field_item_records(_pset(doc), walk, Q), walk


def _fields(doc: dict, region: dict | None = None, item: dict | None = None) -> dict:
    """`doc` with one field region holding one field item, read after its other body children."""
    doc["field_regions"] = [{"self_ref": "#/field_regions/0", "parent": {"$ref": "#/body"},
                             "children": [{"$ref": "#/field_items/0"}], "content_layer": "body",
                             "label": "field_region", "prov": [F._prov_entry(1, F.DEFAULT_BOX, (0, 0))],
                             **(region or {})}]
    doc["field_items"] = [{"self_ref": "#/field_items/0", "parent": {"$ref": "#/field_regions/0"},
                           "children": [], "content_layer": "body", "label": "field_item",
                           "prov": [F._prov_entry(1, F.DEFAULT_BOX, (0, 0))], **(item or {})}]
    doc["body"]["children"].append({"$ref": "#/field_regions/0"})
    return doc


def test_every_key_of_an_item_model_is_a_fact_or_has_a_declared_use():
    derived = {"group", "groups", "links"}                    # from the path, and from graph.links
    for label, name in ITEM_MODELS.items():
        model = DJ.DOCLING_KEYS[name]
        assert (model["extra"], list(model["match"]["label"])) == ("forbid", [label])
        facts, keys = set(DJ.ITEM_FACT_SETS[label]), set(model["keys"])
        assert keys - facts - set(DJ.ITEM_KEYS_USED) == set(), label
        assert facts - derived - keys == set(), label
        assert not {"charspan", "text", "orig"} & facts, label
    assert set(DJ.ITEM_FACT_SETS) == set(ITEM_MODELS) > set(DJ.GRAPH_LABELS)
    assert {DJ.RECORD_KIND[label] for label in ITEM_MODELS} == set(ITEM_MODELS)
    assert not set(ITEM_MODELS) & set(DJ.TEXT_LABELS)


def test_every_label_items_give_a_record_per_part_then_their_cells(built):
    pset = _loaded(built, "docling_every_label")
    walk = DJ.traverse(pset.docling)
    records = DJ.field_item_records(pset, walk, Q)
    got = [(r.kind, r.locator.self_ref, r.locator.part, r.locator.cell_id, r.text) for r in records]
    assert got == [("key_value_region", "#/key_value_items/0", 0, None, None),
                   ("graph_cell", "#/key_value_items/0", 0, 0, "Ref"),
                   ("graph_cell", "#/key_value_items/0", 0, 1, "A- 1"),
                   ("form", "#/form_items/0", 0, None, None),
                   ("graph_cell", "#/form_items/0", 0, 0, ""),
                   ("key_value_region", "#/key_value_items/1", 0, None, None),      # in form 0's group
                   ("form", "#/form_items/1", 0, None, None),
                   ("graph_cell", "#/form_items/1", 0, 0, "Signed"),
                   ("graph_cell", "#/form_items/1", 0, 1, "yes"),
                   ("field_region", "#/field_regions/1", 0, None, None),
                   ("field_item", "#/field_items/1", 0, None, None),
                   ("field_region", "#/field_regions/0", 0, None, None),
                   ("field_item", "#/field_items/0", 0, None, None)]
    assert walk.trace == [("empty-text", "#/form_items/0", {"cell_id": 0})]
    doc = pset.docling
    kv, form, region, field = (next(r for r in records if r.locator.self_ref == f"#/{name}/0")
                               for name in ("key_value_items", "form_items", "field_regions", "field_items"))
    for record, item in ((kv, doc["key_value_items"][0]), (form, doc["form_items"][0]),
                         (region, doc["field_regions"][0]), (field, doc["field_items"][0])):
        assert record.facts["meta"] == item["meta"] and record.facts["comments"] == item["comments"]
        assert record.facts["content_layer"] == "body" and record.locator.coord_origin == "BOTTOMLEFT"
        assert set(record.facts) <= set(DJ.ITEM_FACT_SETS[record.kind])
    assert kv.facts["links"] == doc["key_value_items"][0]["graph"]["links"] == [
        {"label": "to_value", "source_cell_id": 0, "target_cell_id": 1}]
    assert kv.facts["captions"] == doc["key_value_items"][0]["captions"]
    assert "links" not in form.facts                                   # an empty graph.links
    assert field.facts["parent"] == "#/field_regions/0"


@pytest.mark.parametrize("name", LOADABLE)
def test_item_facts_stay_within_their_kinds_set(built, name):
    pset = _loaded(built, name)
    for record in DJ.field_item_records(pset, DJ.traverse(pset.docling), Q):
        if record.kind != "graph_cell":
            assert set(record.facts) <= set(DJ.ITEM_FACT_SETS[record.kind]), (name, record.kind)
            assert record.text is None and record.locator.cell_id is None


def test_an_item_gives_one_record_per_part_with_the_same_facts():
    doc = F.docling_doc([F.A4, F.A4], key_value_items=[{"prov": [{"page": 1}, {"page": 2}]}])
    records, walk = _item_records(doc)
    assert [(r.locator.page, r.locator.part, r.text) for r in records] == [(1, 0, None), (2, 1, None)]
    assert records[0].facts == records[1].facts == {"label": "key_value_region", "content_layer": "body"}
    assert walk.trace == []


def test_an_item_without_provenance_is_counted_and_its_cells_still_read():
    doc = _fields(_kv({"label": "key", "cell_id": 0, "text": "K", "page": 1}), item={"prov": []})
    doc["key_value_items"][0]["prov"] = []
    records, walk = _item_records(doc)
    assert [(r.kind, r.locator.cell_id) for r in records] == [("graph_cell", 0), ("field_region", None)]
    assert walk.trace == [("item-without-provenance", "#/key_value_items/0"),
                          ("item-without-provenance", "#/field_items/0")]


def test_an_item_image_is_never_read_and_is_counted():
    doc = F.docling_doc([F.A4], form_items=[{}])
    doc["form_items"][0]["image"] = {"mimetype": "image/png", "dpi": 72, "size": {"width": 1, "height": 1},
                                     "uri": "data:image/png;base64,AAAA"}
    records, walk = _item_records(doc)
    assert walk.trace == [("image-not-retained", "#/form_items/0")]
    assert [r.kind for r in records] == ["form"] and "data:" not in json.dumps(records[0].to_dict())


def test_an_item_box_outside_its_page_is_kept_and_counted():
    records, walk = _item_records(_fields(F.docling_doc([F.A4]),
                                          item={"prov": [F._prov_entry(1, (72.0, 850.0, 90.0, 830.0), (0, 0))]}))
    assert [r.locator.bbox for r in records][1] == (72.0, 850.0, 90.0, 830.0)
    assert walk.trace == [("bbox-outside-page", "#/field_items/0")]


@pytest.mark.parametrize("change,field", [
    (lambda p: p.update(page_no=2), "field_items[0].prov[0].page_no"),
    (lambda p: p["bbox"].update(l=90.0, r=72.0), "field_items[0].prov[0].bbox"),
    (lambda p: p["bbox"].update(coord_origin="CENTRE"), "field_items[0].prov[0].bbox.coord_origin"),
])
def test_a_malformed_item_provenance_refuses_the_document(change, field):
    doc = _fields(F.docling_doc([F.A4]))
    change(doc["field_items"][0]["prov"][0])
    with pytest.raises(DJ.PerceptionRefused) as caught:
        _item_records(doc)
    assert (caught.value.reason, caught.value.signals["field"]) == ("perception-schema-unsupported", field)


# --- K10.7 in the reverse direction (GC29 R2; GC32) ----------------------------------------------

def _with_sidecar(path: Path, role: str, change) -> Path:
    """The set at `path`, a private copy, with its `role` sidecar edited by `change` and stored
    again under the hash of its new bytes; the manifest's artefact entry follows."""
    manifest = _load(path)
    entry = next(a for a in manifest["artefacts"] if a["role"] == role and a["status"] == "written")
    store = path.parent.parent
    held = store / f"{entry['sha256']}{F._ARTEFACT_SUFFIX[role]}"
    sidecar = _load(held)
    change(sidecar)
    data = F.canonical_json(sidecar).encode("utf-8")
    held.unlink()
    entry.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    (store / f"{entry['sha256']}{F._ARTEFACT_SUFFIX[role]}").write_bytes(data)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _with_reading2(path: Path, change) -> Path:
    return _with_sidecar(path, "reading2", change)


#: A reading2/1 word as S1 writes it (`perceive/reading2.py`), top-left px.
WORD = {"block": 1, "par": 1, "line": 1, "word": 1, "text": "Word", "conf": 90.0, "bbox": [100, 100, 200, 130]}


def _under_failed_osd_and_preoriented(built, name: str, tmp_path: Path) -> Path:
    """A copy of set `name` whose every page lies under one failed OSD region, the whole page, whose
    manifest is written after S1's pre-orientation (`pre_oriented` in the core, the three page keys
    on every entry; GC45 Q4), and whose reading2/1 reads one word on page 1: so that every item
    kind can carry `osd_region`, and a page and a word every fact their sets declare. The Docling
    JSON stays as built."""
    copy = _copy(built, name, tmp_path)
    manifest = _load(copy)
    manifest["pre_oriented"] = False
    for page in manifest["pages"]:
        whole = [0.0, 0.0, page["width_pt"], page["height_pt"]]
        page["osd"] = {**page["osd"], "regions": 1, "ok": 0, "failed": 1, "angles": {}, "osd_rotation": None,
                       "osd_resolved": False,
                       "calls": [{"region": 0, "box": whole, "image_px": [10, 10], "status": "failed"}]}
        page.update(pre_rotation=0, word_order_rotation=None, word_order_check=None)
    copy.write_text(json.dumps(manifest), encoding="utf-8")
    return _with_reading2(copy, lambda sidecar: sidecar["pages"][0]["words"].append(dict(WORD)))


def test_every_label_emits_every_declared_fact_of_each_kind(built, tmp_path):
    """Each fact a kind's set declares is emitted by at least one record of that kind, the pages'
    and `osd_region` included (GC45), on `docling_every_label` under a failed whole-page OSD region
    and with pre-orientation's page keys; and no record emits an undeclared fact."""
    path = _under_failed_osd_and_preoriented(built, "docling_every_label", tmp_path)
    pset = DJ.load_perceived_set(path, _source_sha(path))
    walk = DJ.traverse(pset.docling)
    records = DJ.perceived_records(pset, walk, Q)
    emitted: dict[str, set] = {}
    for record in records:
        emitted.setdefault(record.kind, set()).update(record.facts)
    declared = DJ.DoclingJsonAdapter.fact_sets
    assert {kind: set(facts) - emitted.get(kind, set()) for kind, facts in declared.items()} == {
        kind: set() for kind in declared}
    assert {kind: emitted[kind] - set(declared[kind]) for kind in emitted} == {kind: set() for kind in emitted}


def test_the_nested_items_of_every_label_carry_their_path_and_docling_text(built):
    pset = _loaded(built, "docling_every_label")
    walk = DJ.traverse(pset.docling)
    doc = pset.docling
    group = doc["form_items"][1]["parent"]["$ref"]
    listed = next(t for t in doc["texts"] if t["label"] == "list_item" and t["orig"] != "LIST_ITEM")
    nested = [r for r in (DJ.text_records(pset, walk, Q) + DJ.field_item_records(pset, walk, Q)
                          + DJ.table_records(pset, walk, Q) + DJ.picture_records(pset, walk, Q))
              if r.kind not in ("graph_cell", "cell") and r.facts.get("group", {}).get("ref") in (group, listed["parent"]["$ref"])]
    assert sorted(r.kind for r in nested) == sorted(
        [DJ.RECORD_KIND[label] for label in DJ.TEXT_LABELS] + ["key_value_region", "form",
                                                               "field_region", "field_item", "table", "picture"])
    for record in nested:
        parent = "#/field_regions/1" if record.kind == "field_item" else "#/form_items/0"
        inner = ({"ref": listed["parent"]["$ref"], "label": "list"} if record.kind == "list_item"
                 else {"ref": group, "label": "form_area"})
        assert record.facts["parent"] == parent and record.facts["group"] == inner, record.kind
        assert record.facts["groups"] == [inner["ref"]], record.kind
        if record.kind in DJ.TEXT_FACT_SETS:
            assert record.text.endswith(" co- operation") and record.facts["text"].endswith(" cooperation")
            assert record.facts["formatting"] == F.FORMATTING and record.facts["hyperlink"] == "annex-2"
    form = next(r for r in nested if r.kind == "form")
    assert form.facts["links"] == [{"label": "to_value", "source_cell_id": 0, "target_cell_id": 1}]


# --- every record, in reading order (draft §3.2-§3.3; K10.7, K10.8) -----------------------------

def _read(doc: dict) -> tuple[list, DJ.Traversal]:
    walk = DJ.traverse(doc)
    return DJ.read_records(_pset(doc), walk, Q), walk


def test_each_list_allows_the_labels_of_its_own_models():
    assert set(DJ.LIST_LABELS) == set(DJ.ITEM_LISTS)
    assert set(DJ.LIST_LABELS["texts"]) == set(DJ.TEXT_LABELS)
    assert {name: set(labels) for name, labels in DJ.LIST_LABELS.items() if name != "texts"} == {
        "pictures": {"picture", "chart"}, "tables": {"table", "document_index"},
        "key_value_items": {"key_value_region"}, "form_items": {"form"},
        "field_regions": {"field_region"}, "field_items": {"field_item"}}
    every = [label for labels in DJ.LIST_LABELS.values() for label in labels]
    assert len(every) == len(set(every)) and set(every) == set(DJ.RECORD_KIND)


@pytest.mark.parametrize("where,label", [
    ("texts", "grading_scale"), ("texts", "table"), ("texts", "key_value_region"),
    ("pictures", "text"), ("tables", "picture"), ("key_value_items", "form"),
    ("form_items", "key_value_region"), ("field_regions", "field_item"), ("field_items", "text"),
])
def test_a_label_its_own_list_does_not_allow_is_unmapped_and_read_by_no_builder(where, label):
    doc = _fields(F.docling_doc([F.A4], texts=[{"label": "text", "orig": "kept"}], pictures=[{}],
                                tables=[{"num_rows": 0, "num_cols": 0}], key_value_items=[{}], form_items=[{}]))
    item = doc[where][0]
    item["label"] = label
    DJ.check_docling_keys(doc)                                # not refused at load (GC22 (2))
    records, walk = _read(doc)
    assert item["self_ref"] not in {r.locator.self_ref for r in records}
    assert walk.trace == [("unmapped-label", item["self_ref"])]
    for build in (DJ.text_records, DJ.graph_cell_records, DJ.field_item_records, DJ.table_records,
                  DJ.picture_records):
        walk = DJ.traverse(doc)
        assert item["self_ref"] not in {r.locator.self_ref for r in build(_pset(doc), walk, Q)}


def test_a_text_without_a_label_is_unmapped_and_given_no_default():
    """Review N28 (a): the key check accepts it, since the pin gives seven text models a constant
    `label` with a default; no default is filled in (GC29 R2), so it is `unmapped-label`.
    docling-core reads the same item as a TitleItem, label `title` (workspace run R10)."""
    doc = F.docling_doc([F.A4], texts=[{"label": "text", "orig": "no label"}])
    del doc["texts"][0]["label"]
    DJ.check_docling_keys(doc)
    records, walk = _read(doc)
    assert records == [] and walk.trace == [("unmapped-label", "#/texts/0")]


def test_records_follow_reading_order_across_kinds_and_parts_precede_cells():
    doc = F.docling_doc([F.A4, F.A4],
                        texts=[{"label": "title", "orig": "T", "order": 1},
                               {"label": "text", "orig": "after the form", "order": 4}],
                        key_value_items=[{"order": 2, "prov": [{"page": 1}, {"page": 2}],
                                          "cells": [{"label": "key", "cell_id": 4, "text": "K", "page": 1}]}],
                        form_items=[{"order": 3, "cells": [{"label": "value", "cell_id": 0, "text": "V", "page": 2}]}])
    records, walk = _read(doc)
    got = [(r.kind, r.locator.self_ref, r.locator.part, r.locator.cell_id) for r in records]
    assert got == [("title", "#/texts/0", 0, None),
                   ("key_value_region", "#/key_value_items/0", 0, None),
                   ("key_value_region", "#/key_value_items/0", 1, None),
                   ("graph_cell", "#/key_value_items/0", 0, 4),
                   ("form", "#/form_items/0", 0, None),
                   ("graph_cell", "#/form_items/0", 0, 0),
                   ("text", "#/texts/1", 0, None)]
    assert walk.trace == []


def test_every_item_gives_records_or_a_counted_skip_and_none_is_emitted_twice():
    """K10.8 on what the builders read today: items = records + counted skips."""
    texts = [{"label": label, "orig": label} for label in DJ.TEXT_LABELS]
    texts += [{"label": "text", "orig": "no place", "prov": []}, {"label": "text", "orig": "lost", "orphan": True},
              {"label": "grading_scale", "orig": "G"}]
    doc = _fields(F.docling_doc([F.A4], texts=texts, form_items=[{"cells": [{"label": "key", "cell_id": 0, "page": 1}]}],
                                key_value_items=[{"prov": []}], pictures=[{"label": "chart"}, {"prov": []}],
                                tables=[{"num_rows": 1, "num_cols": 1, "cells": [
                                    {"row": 0, "col": 0, "text": "c", "bbox": F.topleft(F.DEFAULT_BOX, F.A4[1])}]}]))
    records, walk = _read(doc)
    emitted = {r.locator.self_ref for r in records}
    skipped = {entry[1] for entry in walk.trace}
    every = {item["self_ref"] for name in DJ.ITEM_LISTS for item in doc.get(name) or ()}
    assert every <= emitted | skipped
    assert walk.counts == {"item-without-provenance": 3, "orphan-item": 1, "unmapped-label": 1,
                           "empty-text": 1}                   # the form's cell has no text: kept, counted
    keys = [(r.kind, r.locator.self_ref, r.locator.part, r.locator.cell_id, r.locator.row, r.locator.col)
            for r in records]
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize("name", LOADABLE)
def test_the_dispatcher_gives_what_the_builders_give(built, name):
    pset = _loaded(built, name)
    records = DJ.read_records(pset, DJ.traverse(pset.docling), Q)
    alone = (DJ.text_records(pset, DJ.traverse(pset.docling), Q)
             + DJ.field_item_records(pset, DJ.traverse(pset.docling), Q)
             + DJ.table_records(pset, DJ.traverse(pset.docling), Q)
             + DJ.picture_records(pset, DJ.traverse(pset.docling), Q))
    dump = lambda rs: sorted(json.dumps(r.to_dict(), sort_keys=True) for r in rs)  # noqa: E731
    assert dump(records) == dump(alone) and records, name


# --- tables and their cells (draft §3.5; FREEZE_S2 :31, K10.11; GC21; GC35) ---------------------

def _table_records(doc: dict) -> tuple[list, DJ.Traversal]:
    walk = DJ.traverse(doc)
    return DJ.table_records(_pset(doc), walk, Q), walk


def _table(*cells, rows=2, cols=2, **spec) -> dict:
    """One table on an A4 page; each cell spec gets a TOPLEFT box inside the table unless it says."""
    box = F.topleft(F.DEFAULT_BOX, F.A4[1])
    return F.docling_doc([F.A4], tables=[{"num_rows": rows, "num_cols": cols, **spec,
                                          "cells": [{"bbox": box, **c} for c in cells]}])


def _two_by_two() -> dict:
    return _table({"row": 0, "col": 0, "text": "a"}, {"row": 1, "col": 1, "text": "b"})


def test_every_key_of_a_table_model_is_a_fact_or_has_a_declared_use():
    item, data = DJ.DOCLING_KEYS["TableItem"], DJ.DOCLING_KEYS["TableData"]
    derived = {"group", "groups", "num_rows", "num_cols", "orientation", "n_cells", "uncovered", "overcovered"}
    facts, keys = set(DJ.TABLE_FACTS), set(item["keys"])
    assert DJ.TABLE_FACTS[-3:] == ("n_cells", "uncovered", "overcovered") and len(set(DJ.TABLE_FACTS)) == 17
    assert keys - facts - set(DJ.TABLE_KEYS_USED) == set() and facts - derived - keys == set()
    assert set(data["keys"]) == {"num_rows", "num_cols", "orientation"} | set(DJ.TABLE_DATA_KEYS_USED)
    for name in ("TableCell", "RichTableCell"):
        assert set(DJ.DOCLING_KEYS[name]["keys"]) - set(DJ.CELL_FACTS) - set(DJ.CELL_KEYS_USED) == set(), name
    assert set(DJ.CELL_FACTS) == (set(DJ.DOCLING_KEYS["RichTableCell"]["keys"]) - set(DJ.CELL_KEYS_USED))
    assert set(DJ.TABLE_LABELS) == set(DJ.LIST_LABELS["tables"])
    assert {DJ.RECORD_KIND[label] for label in DJ.TABLE_LABELS} == {"table"}


def test_table_records_of_the_tables_set(built):
    pset = _loaded(built, "docling_tables")
    walk = DJ.traverse(pset.docling)
    records = DJ.table_records(pset, walk, Q)
    got = [(r.kind, r.locator.self_ref, r.locator.page, r.locator.part, r.locator.row, r.locator.col, r.text)
           for r in records]
    assert got == [("table", "#/tables/0", 1, 0, None, None, None),
                   ("cell", "#/tables/0", 1, 0, 0, 0, "Group"), ("cell", "#/tables/0", 1, 0, 0, 2, "Unit"),
                   ("cell", "#/tables/0", 1, 0, 1, 0, "Item"), ("cell", "#/tables/0", 1, 0, 1, 1, "12"),
                   ("cell", "#/tables/0", 1, 0, 1, 2, "mm"), ("cell", "#/tables/0", 1, 0, 2, 0, "Total"),
                   ("cell", "#/tables/0", 1, 0, 2, 2, "mm"),
                   ("table", "#/tables/1", 1, 0, None, None, None),
                   ("table", "#/tables/2", 2, 0, None, None, None), ("cell", "#/tables/2", 2, 0, 0, 0, "page two"),
                   ("table", "#/tables/3", 2, 0, None, None, None),
                   ("cell", "#/tables/3", 2, 0, 0, 0, "spans both"), ("cell", "#/tables/3", 2, 0, 0, 1, "second"),
                   ("table", "#/tables/4", 2, 0, None, None, None)]
    assert walk.trace == [("item-without-provenance", "#/tables/4",                    # N41: no box
                           {"row": 0, "col": 0, "ref": {"$ref": "#/groups/0"}})]
    first, empty, twice, rich = records[0], records[8], records[11], records[14]
    assert first.facts == {"label": "table", "content_layer": "body", "num_rows": 3, "num_cols": 3,
                           "orientation": "rot_0", "n_cells": 7, "uncovered": 1, "overcovered": 0}
    assert (empty.facts["n_cells"], empty.facts["uncovered"], empty.facts["overcovered"]) == (0, 4, 0)
    assert (twice.facts["n_cells"], twice.facts["uncovered"], twice.facts["overcovered"]) == (2, 0, 1)   # N40
    assert (rich.facts["n_cells"], rich.facts["uncovered"], rich.facts["overcovered"]) == (1, 0, 0)
    assert first.locator.bbox == (72.0, 720.0, 500.0, 600.0)
    assert records[1].locator.bbox == (72.0, 720.0, 350.0, 700.0)              # TOPLEFT, converted
    assert records[1].facts == {"row_span": 1, "col_span": 2, "end_row_offset_idx": 1, "end_col_offset_idx": 2,
                                "column_header": True, "row_header": False, "row_section": False,
                                "fillable": False}
    assert records[6].facts["row_section"] is True and records[3].facts["row_header"] is True


@pytest.mark.parametrize("name", LOADABLE)
def test_table_and_cell_facts_stay_within_their_sets(built, name):
    pset = _loaded(built, name)
    for record in DJ.table_records(pset, DJ.traverse(pset.docling), Q):
        allowed = DJ.TABLE_FACTS if record.kind == "table" else DJ.CELL_FACTS
        assert set(record.facts) <= set(allowed), (name, record.kind)
        assert record.locator.coord_origin == "BOTTOMLEFT" and record.locator.self_ref.startswith("#/tables/")
        assert (record.locator.row is None) == (record.kind == "table")


def test_every_label_tables_carry_their_facts_verbatim(built):
    pset = _loaded(built, "docling_every_label")
    walk = DJ.traverse(pset.docling)
    records = DJ.table_records(pset, walk, Q)
    doc = pset.docling
    tables = {r.locator.self_ref: r for r in records if r.kind == "table"}
    first, index = tables["#/tables/0"], tables["#/tables/1"]
    for name in ("captions", "references", "footnotes", "annotations", "meta", "comments"):
        assert first.facts[name] == doc["tables"][0][name], name
    assert (index.kind, index.facts["label"], index.facts["n_cells"]) == ("table", "document_index", 0)
    rich = next(r for r in records if r.kind == "cell" and "ref" in r.facts)
    assert rich.facts["ref"] == {"$ref": "#/texts/33"} and rich.text == "RICH"
    assert pset.docling["texts"][33]["orig"] == "RICH"
    assert walk.trace == [("deprecated-annotations", "#/tables/0")]


def test_a_table_without_provenance_is_counted_once_with_its_cells():
    doc = _table({"row": 0, "col": 0, "text": "a"}, {"row": 1, "col": 0, "text": "b", "bbox": None}, prov=[])
    records, walk = _table_records(doc)
    assert records == [] and walk.trace == [("item-without-provenance", "#/tables/0", {"n_cells": 2})]


def test_a_table_on_two_provenance_parts_refuses_the_document():
    doc = F.docling_doc([F.A4, F.A4], tables=[{"num_rows": 1, "num_cols": 1, "prov": [{"page": 1}, {"page": 2}]}])
    with pytest.raises(DJ.PerceptionRefused) as caught:
        _table_records(doc)
    assert (caught.value.reason, caught.value.signals["field"]) == ("perception-schema-unsupported", "tables[0].prov")


def test_a_cell_without_a_box_is_counted_and_an_empty_cell_is_kept():
    doc = _table({"row": 0, "col": 0, "text": ""}, {"row": 1, "col": 1, "text": "b", "bbox": None})
    records, walk = _table_records(doc)
    assert [(r.kind, r.locator.row, r.text) for r in records] == [("table", None, None), ("cell", 0, "")]
    assert walk.trace == [("item-without-provenance", "#/tables/0", {"row": 1, "col": 1, "ref": None})]
    assert records[0].facts["uncovered"] == 2                # covered by the boxless cell: it exists


def test_a_cell_box_outside_its_page_is_kept_and_counted_with_its_position():
    doc = _table({"row": 0, "col": 1, "text": "high", "bbox": (72.0, -9.0, 90.0, 0.0)}, rows=1)
    records, walk = _table_records(doc)
    assert records[1].locator.bbox == (72.0, 850.92, 90.0, 841.92)
    assert walk.trace == [("bbox-outside-page", "#/tables/0", {"row": 0, "col": 1})]


def test_a_span_that_is_not_written_is_not_checked():
    doc = _two_by_two()
    del doc["tables"][0]["data"]["table_cells"][0]["row_span"]
    records, walk = _table_records(doc)
    assert "row_span" not in records[1].facts and walk.trace == []


def test_a_table_image_is_never_read_and_is_counted():
    doc = _two_by_two()
    doc["tables"][0]["image"] = {"mimetype": "image/png", "dpi": 72, "size": {"width": 1, "height": 1},
                                 "uri": "data:image/png;base64,AAAA"}
    records, walk = _table_records(doc)
    assert walk.trace == [("image-not-retained", "#/tables/0")]
    assert "data:" not in json.dumps([r.to_dict() for r in records])


def _cell(doc: dict, index: int = 0) -> dict:
    return doc["tables"][0]["data"]["table_cells"][index]


@pytest.mark.parametrize("change,field,declared", [
    (lambda d: _cell(d).update(start_row_offset_idx=True), "table_cells[0].start_row_offset_idx", True),
    (lambda d: _cell(d).update(start_col_offset_idx="0"), "table_cells[0].start_col_offset_idx", "0"),
    (lambda d: _cell(d).update(start_row_offset_idx=-1), "table_cells[0].start_row_offset_idx", -1),
    (lambda d: _cell(d).update(end_row_offset_idx=0), "table_cells[0].end_row_offset_idx", 0),
    (lambda d: _cell(d, 1).update(end_col_offset_idx=3), "table_cells[1].end_col_offset_idx", 3),
    (lambda d: _cell(d).update(row_span=2), "table_cells[0].row_span", 2),
    (lambda d: _cell(d).update(col_span=1.0), "table_cells[0].col_span", 1.0),
    (lambda d: _cell(d).update(text=None), "table_cells[0].text", None),
    (lambda d: d["tables"][0]["data"].pop("num_rows"), "num_rows", None),
    (lambda d: d["tables"][0]["data"].update(num_cols=-1), "num_cols", -1),
    (lambda d: _cell(d)["bbox"].update(t=30.0, b=10.0), "table_cells[0].bbox", None),
    (lambda d: _cell(d)["bbox"].update(coord_origin="CENTRE"), "table_cells[0].bbox.coord_origin", "CENTRE"),
])
def test_a_malformed_table_refuses_the_document(change, field, declared):
    doc = _two_by_two()
    change(doc)
    with pytest.raises(DJ.PerceptionRefused) as caught:
        _table_records(doc)
    assert caught.value.reason == "perception-schema-unsupported"
    assert caught.value.signals["field"] == f"tables[0].data.{field}"
    if declared is not None:
        assert caught.value.signals["declared"] == declared


def test_a_malformed_cell_of_a_table_without_provenance_still_refuses():
    doc = _two_by_two()
    doc["tables"][0]["prov"] = []
    _cell(doc).update(end_row_offset_idx=5)
    with pytest.raises(DJ.PerceptionRefused):
        _table_records(doc)


# A table's shape in S1's scan output (review gc32_gc37 N40, run A): S4's `syn_S05s_office_s20`
# at seed 20, `tables[1]`, Docling artefact 25b44b519e0c2278. Offsets copied in Docling's order as
# (row, col, col_span); every row_span is 1; the texts are not copied. Position (4, 1) is covered
# by cell 0 (row 4, columns 0–1) and by cell 4; (1, 0) and (2, 4) are covered by none.
RUN_A_TABLE = [(4, 0, 2), (3, 0, 1), (2, 0, 1), (0, 0, 1), (4, 1, 1), (3, 1, 1), (2, 1, 1), (1, 1, 1),
               (0, 1, 1), *[(row, col, 1) for col in range(2, 9) for row in (4, 3, 2, 1, 0)
                            if (row, col) != (2, 4)]]


def test_a_scanned_tables_shape_with_a_position_covered_twice_is_read_whole():
    assert len(RUN_A_TABLE) == 43
    doc = _table(*({"row": r, "col": c, "col_span": s, "text": f"r{r}c{c}"} for r, c, s in RUN_A_TABLE),
                 rows=5, cols=9)
    records, walk = _table_records(doc)
    table, cells = records[0], records[1:]
    assert walk.trace == [] and len(cells) == 43                           # K10.11: one record per cell
    assert [(c.locator.row, c.locator.col) for c in cells] == [(r, c) for r, c, _ in RUN_A_TABLE]
    assert (table.facts["n_cells"], table.facts["uncovered"], table.facts["overcovered"]) == (43, 2, 1)
    assert cells[0].facts["end_col_offset_idx"] == 2 and cells[4].text == "r4c1"


@pytest.mark.parametrize("cells,uncovered,overcovered", [
    ([(0, 0, 1, 1), (0, 0, 1, 1)], 3, 1),                                  # two cells, one position
    ([(0, 0, 1, 1), (0, 0, 1, 1), (0, 0, 1, 1)], 3, 1),                    # three cells: counted once
    ([(0, 0, 2, 2), (1, 1, 1, 1), (0, 1, 1, 1)], 0, 2),                    # a 2 × 2 span over two cells
    ([(0, 0, 1, 2), (1, 0, 1, 2)], 0, 0),                                  # side by side: none
])
def test_overcovered_counts_each_position_two_or_more_cells_cover_once(cells, uncovered, overcovered):
    doc = _table(*({"row": r, "col": c, "row_span": rs, "col_span": cs} for r, c, rs, cs in cells))
    records, walk = _table_records(doc)
    assert len(records) == 1 + len(cells) and walk.trace == []
    assert (records[0].facts["uncovered"], records[0].facts["overcovered"]) == (uncovered, overcovered)
    assert DJ.check_table(doc["tables"][0]["data"], "tables[0]") == (uncovered, overcovered)


def test_a_rich_cell_without_a_box_gives_no_record_and_its_group_is_still_read(built):
    pset = _loaded(built, "docling_tables")
    walk = DJ.traverse(pset.docling)
    records = DJ.read_records(pset, walk, Q)
    doc = pset.docling
    assert doc["tables"][4]["data"]["table_cells"][0] == {**doc["tables"][4]["data"]["table_cells"][0],
                                                          "ref": {"$ref": "#/groups/0"}, "text": ""}
    assert "bbox" not in doc["tables"][4]["data"]["table_cells"][0]
    tail = [(r.kind, r.locator.self_ref, r.text, r.facts.get("parent"), r.facts.get("group")) for r in records[-3:]]
    group = {"ref": "#/groups/0", "label": "unspecified"}                  # the cell's content, read (T8)
    assert tail == [("table", "#/tables/4", None, None, None),
                    ("text", "#/texts/0", "Item", "#/tables/4", group),
                    ("text", "#/texts/1", "Code", "#/tables/4", group)]
    assert not any(r.kind == "cell" and r.locator.self_ref == "#/tables/4" for r in records)
    # N41, ruled: the count carries the cell's ref verbatim, the link from (row, col) to its group
    signals = {"row": 0, "col": 0, "ref": doc["tables"][4]["data"]["table_cells"][0]["ref"]}
    assert walk.trace == [("item-without-provenance", "#/tables/4", signals)]
    assert signals["ref"] == {"$ref": "#/groups/0"} and doc["groups"][0]["self_ref"] == "#/groups/0"


def test_cells_keep_doclings_order_and_the_rich_cells_item_follows_the_table():
    doc = F.docling_doc([F.A4], texts=[{"label": "text", "orig": "before"},
                                       {"label": "text", "orig": "in the cell", "parent": ("tables", 0)},
                                       {"label": "text", "orig": "after", "order": 9}],
                        tables=[{"num_rows": 2, "num_cols": 1, "cells": [
                            {"row": 1, "col": 0, "text": "second row", "bbox": F.topleft(F.DEFAULT_BOX, F.A4[1])},
                            {"row": 0, "col": 0, "text": "in the cell", "bbox": F.topleft(F.DEFAULT_BOX, F.A4[1])}]}])
    _cell(doc, 1)["ref"] = {"$ref": "#/texts/1"}
    records, walk = _read(doc)
    assert [(r.kind, r.text, r.locator.row) for r in records] == [
        ("text", "before", None), ("table", None, None), ("cell", "second row", 1), ("cell", "in the cell", 0),
        ("text", "in the cell", None), ("text", "after", None)]
    assert records[4].facts["parent"] == "#/tables/0" and records[3].facts["ref"] == {"$ref": "#/texts/1"}


# --- pictures (draft §3.6; FREEZE_S2 :30, :74; GC16 b; GC21 a, b, e; GC37) ------------------------

def _picture_records(doc: dict) -> tuple[list, DJ.Traversal]:
    walk = DJ.traverse(doc)
    return DJ.picture_records(_pset(doc), walk, Q), walk


def _picture(**spec) -> dict:
    """One picture on an A4 page, its box (72, 700, 400, 490) BOTTOMLEFT unless `spec` says."""
    return F.docling_doc([F.A4], pictures=[{"bbox": (72.0, 700.0, 400.0, 490.0), **spec}])


def _image(width, height, mimetype="image/png") -> dict:
    return {"mimetype": mimetype, "dpi": 144, "size": {"width": width, "height": height},
            "uri": "data:image/png;base64,AAAA"}


def test_every_key_of_a_picture_model_is_a_fact_or_has_a_declared_use():
    keys, facts = set(DJ.DOCLING_KEYS["PictureItem"]["keys"]), set(DJ.PICTURE_FACTS)
    derived = {"group", "groups"} | set(DJ.FIGURE_FACTS)
    assert keys - facts - set(DJ.PICTURE_KEYS_USED) == set() and facts - derived - keys == set()
    assert set(DJ.DOCLING_KEYS["ImageRef"]["keys"]) == {"mimetype", "size"} | set(DJ.IMAGE_KEYS_USED)
    assert len(DJ.PICTURE_FACTS) == len(set(DJ.PICTURE_FACTS)) == 23              # GC37 P1
    assert set(DJ.PICTURE_LABELS) == set(DJ.LIST_LABELS["pictures"])
    assert {DJ.RECORD_KIND[label] for label in DJ.PICTURE_LABELS} == {"picture"}


def test_picture_records_of_the_figures_set(built):
    pset = _loaded(built, "docling_figures")
    walk = DJ.traverse(pset.docling)
    records = DJ.read_records(pset, walk, Q)
    got = [(r.kind, r.locator.self_ref, r.locator.part, r.facts.get("parent")) for r in records]
    assert got == [("reference", "#/texts/1", 0, None), ("footnote", "#/texts/2", 0, None),
                   ("picture", "#/pictures/0", 0, None),
                   ("caption", "#/texts/0", 0, "#/pictures/0"), ("text", "#/texts/3", 0, "#/pictures/0"),
                   ("picture", "#/pictures/1", 0, None)]
    picture, chart = records[2], records[5]
    assert picture.text is None and picture.locator.bbox == (72.0, 700.0, 400.0, 490.0)
    assert picture.facts == {"label": "picture", "content_layer": "body", "asset": None, "source": "perceived",
                             "media_type": "image/png", "width": 328, "height": 210, "x": 72.0, "y": 490.0,
                             "w": 328.0, "h": 210.0, "colorspace": None, "bits": None, "smask": None,
                             "captions": [{"$ref": "#/texts/0"}]}
    assert type(picture.facts["width"]) is int and type(picture.facts["height"]) is int
    assert chart.facts == {"label": "chart", "content_layer": "body", "asset": None, "source": "perceived",
                           "media_type": None, "width": None, "height": None, "x": 72.0, "y": 310.0,
                           "w": 328.0, "h": 140.0, "colorspace": None, "bits": None, "smask": None,
                           "references": [{"$ref": "#/texts/1"}], "footnotes": [{"$ref": "#/texts/2"}]}
    assert walk.trace == [("image-not-retained", "#/pictures/0")]
    assert "data:" not in json.dumps([r.to_dict() for r in records])


@pytest.mark.parametrize("name", LOADABLE)
def test_picture_facts_stay_within_their_set_and_figure_facts_are_always_present(built, name):
    pset = _loaded(built, name)
    for record in DJ.picture_records(pset, DJ.traverse(pset.docling), Q):
        assert set(DJ.FIGURE_FACTS) <= set(record.facts) <= set(DJ.PICTURE_FACTS), name
        assert (record.facts["source"], record.facts["asset"]) == ("perceived", None)
        assert record.locator.coord_origin == "BOTTOMLEFT" and record.locator.self_ref.startswith("#/pictures/")


def test_every_label_pictures_carry_their_facts_verbatim(built):
    pset = _loaded(built, "docling_every_label")
    walk = DJ.traverse(pset.docling)
    records = DJ.picture_records(pset, walk, Q)
    doc = pset.docling
    assert [(r.locator.self_ref, r.facts["label"]) for r in records] == [
        ("#/pictures/0", "picture"), ("#/pictures/1", "chart"), ("#/pictures/2", "picture")]
    for name in ("captions", "references", "footnotes", "annotations", "meta", "comments"):
        assert records[0].facts[name] == doc["pictures"][0][name], name
    assert walk.trace == [("deprecated-annotations", "#/pictures/0")]


def test_a_picture_without_provenance_is_counted_and_its_children_are_still_read():
    doc = F.docling_doc([F.A4], texts=[{"label": "text", "orig": "inside", "parent": ("pictures", 0)}],
                        pictures=[{"prov": []}])
    records, walk = _read(doc)
    assert [(r.kind, r.locator.self_ref, r.facts["parent"]) for r in records] == [("text", "#/texts/0", "#/pictures/0")]
    assert walk.trace == [("item-without-provenance", "#/pictures/0")]


def test_a_picture_on_two_provenance_parts_refuses_the_document():
    doc = F.docling_doc([F.A4, F.A4], pictures=[{"prov": [{"page": 1}, {"page": 2}]}])
    with pytest.raises(DJ.PerceptionRefused) as caught:
        _picture_records(doc)
    assert (caught.value.reason, caught.value.signals["field"]) == ("perception-schema-unsupported", "pictures[0].prov")


def test_a_malformed_picture_box_refuses_as_a_provenance_box():
    doc = _picture()
    doc["pictures"][0]["prov"][0]["bbox"]["r"] = 10.0                     # r < l
    with pytest.raises(DJ.PerceptionRefused) as caught:
        _picture_records(doc)
    assert caught.value.signals["field"] == "pictures[0].prov[0].bbox"


def test_a_picture_box_outside_its_page_is_kept_and_counted():
    records, walk = _picture_records(_picture(bbox=(72.0, 900.0, 400.0, 490.0)))
    assert (records[0].facts["y"], records[0].facts["h"]) == (490.0, 410.0)
    assert walk.trace == [("bbox-outside-page", "#/pictures/0")]


def test_x_y_w_h_sit_on_the_quantum_with_no_float_residue():
    records, _ = _picture_records(_picture(bbox=(72.1, 700.3, 400.3, 490.1)))
    assert 400.3 - 72.1 != 328.2 and 700.3 - 490.1 != 210.2                 # the residue the rule removes
    facts = records[0].facts
    assert (facts["x"], facts["y"], facts["w"], facts["h"]) == (72.1, 490.1, 328.2, 210.2)


def test_image_size_is_an_int_when_whole_and_a_counted_float_otherwise():
    records, walk = _picture_records(_picture(extra={"image": _image(656.0, 420.0, "image/jpeg")}))
    facts = records[0].facts
    assert (facts["media_type"], facts["width"], facts["height"]) == ("image/jpeg", 656, 420)
    assert walk.trace == [("image-not-retained", "#/pictures/0")]
    records, walk = _picture_records(_picture(extra={"image": _image(656.5, 420.0)}))
    assert (records[0].facts["width"], records[0].facts["height"]) == (656.5, 420)
    assert walk.trace == [("image-not-retained", "#/pictures/0"),
                          ("image-size-not-whole", "#/pictures/0", {"width": 656.5, "height": 420.0})]


def test_an_image_size_that_is_not_written_gives_none_not_a_default():
    image = _image(1.0, 1.0)
    image["size"] = {}
    records, _ = _picture_records(_picture(extra={"image": image}))
    assert (records[0].facts["width"], records[0].facts["height"]) == (None, None)


# --- the bridge from S1's manifest (draft §2.2; FREEZE_S2 :9, :76, K10.1–K10.4; FREEZE_S1 :107) ------

def test_the_bridge_carries_the_manifest_and_the_checked_hashes_verbatim(built):
    pset = _loaded(built, "docling_full_set")
    bridge = DJ.perception_bridge(pset, Q, artifact_retained=True)
    manifest = pset.manifest
    written = {a["role"]: a["sha256"] for a in manifest["artefacts"] if a["status"] == "written"}
    assert (bridge.source_sha256, bridge.input_format) == (manifest["source"]["sha256"], "pdf")
    assert bridge.source_sha256 == _source_sha(built["docling_full_set"])
    assert (bridge.derived_sha256, bridge.marks_sha256, bridge.reading2_sha256) == (
        written["docling"], written["marks"], written["reading2"])
    assert (bridge.engine, bridge.engine_version) == (manifest["engine"]["name"], manifest["engine"]["version"])
    assert bridge.components == tuple(manifest["components"]) and bridge.models == tuple(manifest["models"])
    assert (bridge.ocr_engine, bridge.ocr_version, bridge.ocr_langs) == (
        manifest["ocr"]["engine"], manifest["ocr"]["version"], tuple(manifest["ocr"]["langs"]))
    assert (bridge.options_sha256, bridge.threads, bridge.device) == (
        manifest["options_sha256"], manifest["threads"], manifest["device"])
    assert (bridge.schema, bridge.quantum, bridge.artifact_retained) == ("DoclingDocument/1.11.0", Q, True)
    assert round_trip(bridge) == bridge and hash(bridge) == hash(round_trip(bridge))          # K10.2
    assert not hasattr(bridge, "page") and not hasattr(bridge, "bbox")                       # K10.4


def test_a_sidecar_that_was_not_written_gives_an_empty_hash(built):
    pset = _loaded(built, "docling_marks_failed")
    bridge = DJ.perception_bridge(pset, Q, artifact_retained=False)
    assert bridge.marks_sha256 == "" and pset.marks is None
    assert bridge.derived_sha256 == pset.hashes["docling"] and bridge.artifact_retained is False


@pytest.mark.parametrize("name", LOADABLE)
def test_every_loadable_set_gives_a_valid_bridge_for_its_own_scan(built, name):
    bridge = DJ.perception_bridge(_loaded(built, name), Q, artifact_retained=True)
    assert bridge.source_sha256 == _source_sha(built[name]) and bridge.rule == "perception/1"


@pytest.mark.parametrize("change,field", [
    (lambda m: m.update(threads=0), "threads"),
    (lambda m: m.update(threads=True), "threads"),
    (lambda m: m.update(device="tpu"), "device"),
    (lambda m: m["engine"].update(version=None), "engine_version"),
    (lambda m: m["ocr"].update(langs=["fra", "eng"]), "ocr_langs"),           # unsorted: never reordered
    (lambda m: m.update(components=list(reversed(m["components"]))), "components"),
    (lambda m: m["source"].update(input_format="tiff"), "input_format"),
    (lambda m: m.pop("options_sha256"), "options_sha256"),
])
def test_a_manifest_field_the_bridge_refuses_refuses_the_document_naming_it(built, tmp_path, change, field):
    """GC42 Q1: `perception-schema-unsupported` {input: "manifest", field: the bridge field}, no record."""
    path = _copy(built, "docling_minimal", tmp_path)
    manifest = _load(path)
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    reader, records = DJ.DoclingJsonAdapter(), []
    with pytest.raises(DJ.PerceptionRefused) as caught:
        records.extend(reader.read_perceived(path, _source_sha(path), artifact_retained=True))
    assert (caught.value.reason, caught.value.signals) == (
        "perception-schema-unsupported", {"input": "manifest", "field": field})
    assert records == [] and reader.skips == {}


def test_several_refused_fields_name_the_first_manifest_field_in_the_locators_order(built):
    pset = _loaded(built, "docling_minimal")
    manifest = json.loads(json.dumps(pset.manifest))
    manifest.update(device="tpu", threads=0)
    with pytest.raises(LocatorError, match="invalid perception provenance: threads, device, quantum$"):
        replace(DJ.perception_bridge(pset, Q, True), threads=0, device="tpu", quantum=0.0)
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.perception_bridge(replace(pset, manifest=manifest), 0.0, artifact_retained=True)
    assert caught.value.signals == {"input": "manifest", "field": "threads"}


@pytest.mark.parametrize("q,retained,field", [(0.0, True, "quantum"), (Q, "yes", "artifact_retained")])
def test_a_refused_value_of_the_callers_own_raises_its_locator_error(built, q, retained, field):
    """Not the manifest's fault, so not a document refusal: K10.1's error, as is."""
    with pytest.raises(LocatorError, match=f"invalid perception provenance: {field}$"):
        DJ.perception_bridge(_loaded(built, "docling_minimal"), q, artifact_retained=retained)


def test_a_locator_error_that_names_no_field_refuses_with_field_bridge(built, monkeypatch):
    def refuse(**_):
        raise LocatorError("a message without the locator's prefix")
    monkeypatch.setattr(DJ, "PerceptionLocator", refuse)
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.perception_bridge(_loaded(built, "docling_minimal"), Q, artifact_retained=True)
    assert (caught.value.reason, caught.value.signals) == (
        "perception-schema-unsupported", {"input": "manifest", "field": "bridge"})


def test_the_manifest_fields_of_the_bridge_are_the_locators_in_its_check_order():
    order = [f for f in PerceptionLocator.__dataclass_fields__ if f in DJ.MANIFEST_BRIDGE_FIELDS]
    assert tuple(order) == DJ.MANIFEST_BRIDGE_FIELDS and len(order) == 13
    assert "pre_oriented" in order and "preoriented_sha256" not in order    # the copy's hash is checked, not read
    assert DJ.refused_bridge_fields(LocatorError("invalid perception provenance: threads, device")) == (
        "threads", "device")
    assert DJ.refused_bridge_fields(LocatorError("invalid locator")) == ()


# --- the reader's entry (INTERFACES GC15, GC42) ---------------------------------------------------

import inspect  # noqa: E402

from ragix_kernels.saqqara.adapters.contract import register_adapter, registered_adapters  # noqa: E402


def test_the_reader_declares_its_format_and_version_and_claims_no_suffix():
    reader = DJ.DoclingJsonAdapter()
    assert (reader.format, reader.version, reader.extensions, reader.legacy_extensions) == ("docling", "0.1.0", (), ())
    assert reader.store is None and reader.skips == {}
    with pytest.raises(TypeError):
        DJ.DoclingJsonAdapter(object())                                       # GC42 Q3: no argument


def test_the_reader_is_never_registered_and_reading_by_path_names_gc15(tmp_path):
    reader = DJ.DoclingJsonAdapter()
    assert all(held.format != "docling" for held in registered_adapters().values())
    with pytest.raises(ValueError, match="declares no format or no extension"):
        register_adapter(reader)
    assert all(held.format != "docling" for held in registered_adapters().values())
    with pytest.raises(NotImplementedError, match=r"\(INTERFACES GC15\)"):
        reader.read(tmp_path / "document.json")


def test_fact_sets_hold_one_entry_per_emitted_kind_pinned_under_k10_7():
    """GC15's K2.5 twin: `version` and `fact_sets`, one entry per record kind; every item kind's set
    ends with `osd_region` and a cell's does not (GC45 Q3); `page` is `PAGE_FACTS` (GC45 P3, Q4);
    `reading2_word` is `READING2_WORD_FACTS` (GC45 P3); `page_mark` is `PAGE_MARK_FACTS` (GC15; GC47)."""
    osd = ("osd_region",)
    assert DJ.DoclingJsonAdapter.version == "0.1.0"
    assert DJ.DoclingJsonAdapter.fact_sets == {
        **{kind: facts + osd for kind, facts in DJ.TEXT_FACT_SETS.items()},
        **{kind: facts + osd for kind, facts in DJ.ITEM_FACT_SETS.items()}, "graph_cell": DJ.GRAPH_CELL_FACTS,
        "table": DJ.TABLE_FACTS + osd, "cell": DJ.CELL_FACTS, "picture": DJ.PICTURE_FACTS + osd,
        "page": DJ.PAGE_FACTS, "reading2_word": DJ.READING2_WORD_FACTS, "page_mark": DJ.PAGE_MARK_FACTS,
        "perception_meta": DJ.PERCEPTION_META_FACTS}
    assert DJ.PERCEPTION_META_FACTS == ("marks", "reading2")
    assert DJ.READING2_WORD_FACTS == ("block", "par", "line", "word", "text", "conf", "bbox")
    assert set(DJ.DoclingJsonAdapter.fact_sets) <= set(DJ.RECORD_KIND.values()) | set(DJ.OTHER_RECORD_KINDS)
    assert DJ.PAGE_FACTS == (
        "width", "height", "status", "page_box", "page_box_rect", "mediabox", "rotate", "rotation_applied",
        "confidence", "orientation", "orientation_agreement", "ocr_region_failed",
        "pre_rotation", "word_order_rotation", "word_order_check", "osd", "osd_regions", "reading2", "page_marks")


def test_skip_reasons_are_the_closed_list_and_every_count_in_the_reader_is_declared():
    """GC42 Q4: draft §3.9's reasons with GC37's; `page-not-perceived` is counted by the pages
    (§3.7; GC45 Q2), so every reason is counted somewhere in the reader."""
    assert DJ.DoclingJsonAdapter.skip_reasons == DJ.SKIP_REASONS == (
        "unmapped-label", "orphan-item", "item-without-provenance", "bbox-outside-page",
        "charspan-not-tiling", "empty-text", "empty-group", "image-not-retained",
        "image-size-not-whole", "page-not-perceived", "furniture-root-used", "deprecated-annotations")
    counted = set(re.findall(r'\.count\("([a-z-]+)"', inspect.getsource(DJ)))
    assert counted == set(DJ.SKIP_REASONS)


@pytest.mark.parametrize("name", LOADABLE)
def test_the_reader_yields_every_record_in_order_each_carrying_the_bridge(built, name):
    reader = DJ.DoclingJsonAdapter()
    records = list(reader.read_perceived(built[name], _source_sha(built[name]), artifact_retained=True))
    pset = _loaded(built, name)
    walk = DJ.traverse(pset.docling)
    assert records and [replace(r, conversion=None) for r in records] == DJ.perceived_records(pset, walk, Q)
    assert {r.conversion for r in records} == {DJ.perception_bridge(pset, Q, artifact_retained=True)}
    assert reader.skips == walk.counts
    for record in records:                                                    # K2.19's twin (K10.12)
        assert set(record.facts) <= set(reader.fact_sets[record.kind]), (name, record.kind)


def test_skips_are_the_counts_of_the_last_document_only(built):
    reader = DJ.DoclingJsonAdapter()
    for name in ("docling_every_label", "docling_text"):
        list(reader.read_perceived(built[name], _source_sha(built[name]), artifact_retained=True))
        pset = _loaded(built, name)
        walk = DJ.traverse(pset.docling)
        DJ.perceived_records(pset, walk, Q)
        assert reader.skips == walk.counts and reader.skips
    list(reader.read_perceived(built["docling_minimal"], _source_sha(built["docling_minimal"]), artifact_retained=True))
    assert reader.skips == {}
    reader.skips = {"empty-text": 1}
    with pytest.raises(DJ.PerceptionRefused):
        list(reader.read_perceived(built["docling_absent"], _source_sha(built["docling_absent"]), artifact_retained=True))
    assert reader.skips == {}


def test_artifact_retained_is_keyword_only_with_no_default_and_quantum_reaches_every_box(built):
    reader, path = DJ.DoclingJsonAdapter(), built["docling_full_set"]
    with pytest.raises(TypeError):
        reader.read_perceived(path, _source_sha(path))
    with pytest.raises(TypeError):
        reader.read_perceived(path, _source_sha(path), Q, True)
    records = list(reader.read_perceived(path, _source_sha(path), artifact_retained=False))
    assert {(r.conversion.quantum, r.conversion.artifact_retained) for r in records} == {(Q, False)}
    coarse = list(reader.read_perceived(path, _source_sha(path), quantum=0.5, artifact_retained=False))
    assert {r.conversion.quantum for r in coarse} == {0.5} and len(coarse) == len(records)
    boxes = [v for r in coarse if getattr(r.locator, "bbox", None) for v in r.locator.bbox]
    assert boxes and all(float(v * 2).is_integer() for v in boxes)


def test_a_records_bridge_round_trips_through_its_dict(built):
    path = built["docling_full_set"]
    records = list(DJ.DoclingJsonAdapter().read_perceived(path, _source_sha(path), artifact_retained=True))
    for record in records:
        out = json.loads(json.dumps(record.to_dict(), **CANONICAL_JSON))
        assert locator_from_dict(out["conversion"]) == record.conversion


# --- pages (draft §3.7; INTERFACES §5.2, GC45) ---------------------------------------------------

from copy import deepcopy  # noqa: E402

from ragix_kernels.saqqara.analyzers import contract as analyzer_contract  # noqa: E402

#: `docling_scores`' first paragraph (leaf convention), which its failed OSD region 0 covers exactly.
FIRST = (72.0, 720.0, 300.0, 700.0)


def _pages(records) -> list:
    return [r for r in records if r.kind == "page"]


def _read_all(path) -> tuple[list, DJ.DoclingJsonAdapter]:
    reader = DJ.DoclingJsonAdapter()
    return list(reader.read_perceived(path, _source_sha(path), artifact_retained=True)), reader


def _changed(built, name: str, tmp_path: Path, change) -> Path:
    """A copy of set `name` whose manifest `change` edits; the hashed artefacts stay as built."""
    copy = _copy(built, name, tmp_path)
    manifest = _load(copy)
    change(manifest)
    copy.write_text(json.dumps(manifest), encoding="utf-8")
    return copy


def _refusal(path) -> tuple[str, dict]:
    refusal = _refused(path, _source_sha(path))
    return refusal.reason, refusal.signals


def _preoriented(manifest: dict, **values) -> None:
    """The manifest as S1 writes it after pre-orientation (GC41 (10)): `pre_oriented` in the core and
    the three page keys on every entry, here with no page turned unless `values` say otherwise."""
    manifest["pre_oriented"] = False
    for page in manifest["pages"]:
        page.update(pre_rotation=0, word_order_rotation=None, word_order_check=None)
        page.update(values)


def _page_two_not_perceived(tmp_path: Path, status: str = "not-perceived") -> Path:
    """A two-page set as S1 writes it when Docling did not perceive page 2 (`perceive/runner.py`'s
    page entry; GC30 (j)): page 2, on which no item lies, leaves Docling's `pages`, and its entry
    gets `status` (`not-perceived` unless a test says otherwise), `size_pt` null, no OSD region and
    null scores; the event counts it (GC5). The sidecars still read the page."""
    doc = F.docling_doc([F.A4, F.A4], texts=[{"label": "text", "orig": "Page one", "bbox": FIRST}])
    path = F.write_perceived_set(tmp_path / "not_perceived", doc)
    manifest, store = _load(path), path.parent.parent
    entry = next(a for a in manifest["artefacts"] if a["role"] == "docling")
    held = store / f"{entry['sha256']}.json"
    doc = json.loads(held.read_text(encoding="utf-8"))
    del doc["pages"]["2"]
    data = F.canonical_json(doc).encode("utf-8")
    held.unlink()
    entry.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    (store / f"{entry['sha256']}.json").write_bytes(data)
    page = manifest["pages"][1]
    assert page["osd"]["calls"] == []
    page.update(status=status, size_pt=None, confidence=dict.fromkeys(page["confidence"]))
    manifest["events"]["page-not-perceived"] = sum(p["status"] == "not-perceived" for p in manifest["pages"])
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.mark.parametrize("name", LOADABLE)
def test_one_page_record_per_manifest_page_first_in_page_order(built, name):
    """GC45 P1: every page entry of S1's manifest gives one record; the page records come first, in
    page order, and none comes later."""
    records, _ = _read_all(built[name])
    numbers = [p["page"] for p in _load(built[name])["pages"]]
    assert numbers == list(range(1, len(numbers) + 1))
    assert [(r.kind, r.locator.page) for r in records[:len(numbers)]] == [("page", n) for n in numbers]
    assert [r.kind for r in records].count("page") == len(numbers)


@pytest.mark.parametrize("name", LOADABLE)
def test_a_page_locator_is_the_page_container_in_s1s_frame(built, name):
    """GC45 P2 (FREEZE_S2 :12): no box, no `self_ref`, part 0, no cell or mark, the leaf convention,
    and S1's `page_box` and `rotation_applied`."""
    entries = {p["page"]: p for p in _load(built[name])["pages"]}
    for record in _pages(_read_all(built[name])[0]):
        entry = entries[record.locator.page]
        assert record.locator == PerceivedLocator(
            page=record.locator.page, bbox=None, self_ref="", part=0, coord_origin="BOTTOMLEFT",
            page_box=entry["page_box"], rotation_applied=entry["rotation_applied"])
        assert record.text is None


def test_a_page_locator_copies_a_turned_media_frame(built):
    pset = _loaded(built, "docling_minimal")
    manifest = deepcopy(pset.manifest)
    manifest["pages"][0].update(page_box="media", rotation_applied=90)
    [page] = DJ.page_records(replace(pset, manifest=manifest), DJ.traverse(pset.docling), Q)
    assert (page.locator.page_box, page.locator.rotation_applied) == ("media", 90)


def test_page_facts_are_the_frozen_list_in_order_from_their_sources(built):
    """GC45 P3 on `docling_scores`: `width`, `height` = Docling's size; S1's ten fields verbatim, null
    kept; `osd` without `calls`; `reading2` without `page` and `orientation_ref` (Q5), `words: []` on
    a `read` page (the words are records); `page_marks` without `marks[]` and `page`, its undecided
    boxes converted."""
    pset = _loaded(built, "docling_scores")
    manifest = _load(built["docling_scores"])
    pages = _pages(DJ.perceived_records(pset, DJ.traverse(pset.docling), Q))
    assert len(pages) == 2
    for record in pages:
        n = record.locator.page
        entry = manifest["pages"][n - 1]
        size = pset.docling["pages"][str(n)]["size"]
        assert list(record.facts) == [f for f in DJ.PAGE_FACTS if f not in DJ.PREORIENT_PAGE_KEYS]
        assert (record.facts["width"], record.facts["height"]) == (size["width"], size["height"])
        assert {f: record.facts[f] for f in DJ.PAGE_VERBATIM} == {f: entry[f] for f in DJ.PAGE_VERBATIM}
        assert record.facts["osd"] == {k: v for k, v in entry["osd"].items() if k != "calls"}
        sidecar = next(p for p in pset.reading2["pages"] if p["page"] == n)
        assert {"page", "orientation_ref", "words"} <= set(sidecar)
        assert sidecar["status"] == "read"
        assert record.facts["reading2"] == {**{k: sidecar[k] for k in ("status", "frame", "tsv_sha256")}, "words": []}
        marks = next(p for p in pset.marks["pages"] if p["page"] == n)
        assert record.facts["page_marks"] == {
            "frame": marks["frame"], "examined": marks["examined"], "refusals": marks["refusals"],
            "undecided": [DJ.undecided_parts(u, marks["frame"]["origin"], entry["height_pt"], Q)
                          for u in marks["undecided"]]}
    assert pages[1].facts["confidence"] == dict.fromkeys(("layout_score", "ocr_score", "parse_score", "table_score"))


def test_undecided_candidates_reach_page_marks_in_the_leaf_convention(built):
    pset = _loaded(built, "docling_full_set")
    pages = _pages(DJ.page_records(pset, DJ.traverse(pset.docling), Q))
    found = [(p.locator.page, u) for p in pages for u in p.facts["page_marks"]["undecided"]]
    entries = {p["page"]: p for p in pset.marks["pages"]}
    expected = [(n, DJ.undecided_parts(u, entries[n]["frame"]["origin"], pset.manifest["pages"][n - 1]["height_pt"], Q))
                for n in sorted(entries) for u in entries[n]["undecided"]]
    assert found == expected


def test_osd_regions_are_the_calls_without_image_px_their_boxes_in_the_leaf_convention(built):
    """GC45 P3: one entry per call, in S1's order; `image_px` dropped; the optional
    `content_rotation`, `confidence` absent when the call lacks them; `[]` with no call."""
    pset = _loaded(built, "docling_scores")
    one, two = DJ.page_records(pset, DJ.traverse(pset.docling), Q)
    assert one.facts["osd_regions"] == [
        {"region": 0, "box": list(FIRST), "status": "failed"},
        {"region": 1, "box": [72.0, 300.0, 300.0, 280.0], "status": "ok", "content_rotation": 0, "confidence": 17.32}]
    calls = pset.manifest["pages"][0]["osd"]["calls"]
    assert all("image_px" in c for c in calls) and "content_rotation" not in calls[0]
    assert two.facts["osd_regions"] == []


def test_osd_region_boxes_flip_with_doclings_page_height_and_sizes_stay_verbatim(built):
    """FREEZE_S2 :17: an OSD box is flipped with Docling's page height, not S1's `height_pt`;
    `width`, `height` are Docling's, not quantized (GC45 P3)."""
    pset = _loaded(built, "docling_scores")
    doc = deepcopy(pset.docling)
    doc["pages"]["1"]["size"].update(width=595.276, height=800.0)
    one, _ = DJ.page_records(replace(pset, docling=doc), DJ.traverse(doc), Q)
    assert (one.facts["width"], one.facts["height"]) == (595.276, 800.0)
    left, top, right, bottom = pset.manifest["pages"][0]["osd"]["calls"][0]["box"]
    assert one.facts["osd_regions"][0]["box"] == [DJ.quantize(v, Q) for v in (left, 800.0 - top, right, 800.0 - bottom)]


def test_a_perceived_page_with_a_size_docling_did_not_give_is_refused(built):
    pset = _loaded(built, "docling_minimal")
    doc = deepcopy(pset.docling)
    doc["pages"]["1"]["size"]["width"] = 0.0
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.page_records(replace(pset, docling=doc), DJ.traverse(doc), Q)
    assert (caught.value.reason, caught.value.signals) == (
        "perception-schema-unsupported", {"input": "docling", "field": "pages.1.size.width", "declared": 0.0})


def test_page_facts_are_copies_of_the_perceived_set(built):
    pset = _loaded(built, "docling_scores")
    before = [json.dumps(part, sort_keys=True) for part in (pset.manifest, pset.reading2, pset.marks)]
    page = DJ.page_records(pset, DJ.traverse(pset.docling), Q)[0]
    page.facts["osd"]["regions"] = 99
    page.facts["confidence"]["ocr_score"] = 1.0
    page.facts["osd_regions"][1]["status"] = "failed"
    page.facts["reading2"]["frame"]["width_px"] = 1
    page.facts["page_marks"]["examined"].clear()
    assert [json.dumps(part, sort_keys=True) for part in (pset.manifest, pset.reading2, pset.marks)] == before


def test_reading2_keeps_its_reason_and_drops_page_orientation_ref_and_words():
    """GC45 P3, Q5; GC27 (g): a refused page has `reason`, a null `tsv_sha256`, and no words."""
    frame = {"origin": "top-left", "unit": "px"}
    entry = {"page": 1, "status": "refused", "reason": "resolution-guessed", "tsv_sha256": None, "frame": frame,
             "orientation_ref": {"argv_sha256": "0" * 64, "content_rotation": None, "status": "failed"}, "words": []}
    assert DJ.reading2_fact(entry, 1) == {"status": "refused", "reason": "resolution-guessed", "frame": frame,
                                          "tsv_sha256": None}


@pytest.mark.parametrize("missing", ["status", "frame", "tsv_sha256"])
def test_a_reading2_page_entry_without_a_kept_field_is_refused(built, missing):
    entry = dict(_loaded(built, "docling_scores").reading2["pages"][0])
    del entry[missing]
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.reading2_fact(entry, 1)
    assert (caught.value.reason, caught.value.signals) == (
        "perception-schema-unsupported", {"input": "reading2", "page": 1, "field": missing})


@pytest.mark.parametrize("missing", DJ.PAGE_MARKS_FIELDS)
def test_a_marks_page_entry_without_a_kept_field_is_refused(built, missing):
    entry = dict(_loaded(built, "docling_scores").marks["pages"][0])
    del entry[missing]
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.page_marks_fact(entry, 1, F.A4[1], Q)
    assert (caught.value.reason, caught.value.signals) == (
        "perception-schema-unsupported", {"input": "marks", "page": 1, "field": missing})


def test_a_fact_whose_source_is_absent_is_absent_not_null(built, tmp_path):
    """GC45 Q1 (GC29 (4) R2): no `page_marks` when marks/1 is not written, no `reading2` when
    reading2/1 is not; a page Docling did not perceive has no `width`, `height` (next test)."""
    pages = _pages(_read_all(built["docling_marks_failed"])[0])
    assert pages and all("page_marks" not in p.facts and "reading2" in p.facts for p in pages)
    doc = F.docling_doc([F.A4], texts=[{"label": "text", "orig": "One", "bbox": FIRST}])
    path = F.write_perceived_set(tmp_path / "no_reading2", doc,
                                 artefact_status={"reading2": {"status": "not-run", "reason": "disabled"}})
    pages = _pages(_read_all(path)[0])
    assert pages and all("reading2" not in p.facts and "page_marks" in p.facts for p in pages)


def test_a_page_docling_did_not_perceive_keeps_its_record_and_counts_once(tmp_path):
    """GC45 Q2: the record stays, `status` verbatim, no `width`/`height` (Q1), no OSD region, null
    scores; the sidecars still read the page (GC30 (j)); `page-not-perceived` is counted once,
    traced with its page, and equals S1's event (GC5)."""
    path = _page_two_not_perceived(tmp_path)
    records, reader = _read_all(path)
    one, two = _pages(records)
    assert one.facts["status"] == "perceived" and "width" in one.facts
    assert list(two.facts) == [f for f in DJ.PAGE_FACTS if f not in ("width", "height", *DJ.PREORIENT_PAGE_KEYS)]
    assert two.facts["status"] == "not-perceived" and two.facts["osd_regions"] == []
    assert set(two.facts["confidence"].values()) == {None}
    assert two.facts["reading2"]["status"] == "read" and two.facts["page_marks"]["frame"]
    assert reader.skips == {"page-not-perceived": _load(path)["events"]["page-not-perceived"]} == {"page-not-perceived": 1}
    pset = DJ.load_perceived_set(path, _source_sha(path))
    walk = DJ.traverse(pset.docling)
    DJ.page_records(pset, walk, Q)
    assert walk.trace == [("page-not-perceived", "", {"page": 2})]


def test_a_status_doclings_pages_contradict_is_refused_either_way(built, tmp_path):
    """GC45 Q2: `status` is `perceived` exactly when Docling's `pages` holds the page."""
    path = _page_two_not_perceived(tmp_path / "a", status="perceived")
    assert _refusal(path) == ("perception-frame-mismatch",
                              {"input": "docling", "field": "pages", "page": 2, "declared": "perceived"})
    path = _changed(built, "docling_minimal", tmp_path / "b",
                    lambda m: m["pages"][0].update(status="not-perceived"))
    assert _refusal(path) == ("perception-frame-mismatch",
                              {"input": "docling", "field": "pages", "page": 1, "declared": "not-perceived"})


def test_a_page_not_perceived_with_an_osd_call_is_refused(tmp_path):
    """GC45 (Coord, v1.0.74): no Docling page height could convert the call's box (GC30 (j))."""
    path = _page_two_not_perceived(tmp_path)
    manifest = _load(path)
    manifest["pages"][1]["osd"]["calls"] = [{"region": 0, "box": [0.0, 0.0, 10.0, 10.0], "image_px": [1, 1],
                                             "status": "failed"}]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert _refusal(path) == ("perception-frame-mismatch",
                              {"input": "osd", "page": 2, "field": "calls", "declared": 1, "expected": 0})


@pytest.mark.parametrize("key", [k for k in DJ.PAGE_ENTRY_KEYS if k != "page"])
def test_a_page_entry_without_a_placed_key_is_refused_by_name(built, tmp_path, key):
    """GC45 Q4 (ii): every placed key is on every entry."""
    path = _changed(built, "docling_minimal", tmp_path, lambda m: m["pages"][0].pop(key))
    assert _refusal(path) == ("perception-schema-unsupported", {"input": "manifest", "field": f"pages.1.{key}"})


@pytest.mark.parametrize(("value", "field", "declared"), [
    ("absent", "pages[0].page", None), ("1", "pages[0].page", "1"), (True, "pages[0].page", True),
    ("not-a-list", "pages", {}), ("entry", "pages[0].page", 3)])
def test_a_page_entry_without_an_int_page_is_refused(built, tmp_path, value, field, declared):
    def change(manifest):
        if value == "absent":
            del manifest["pages"][0]["page"]
        elif value == "not-a-list":
            manifest["pages"] = {}
        elif value == "entry":
            manifest["pages"][0] = 3
        else:
            manifest["pages"][0]["page"] = value
    path = _changed(built, "docling_minimal", tmp_path, change)
    assert _refusal(path) == ("perception-schema-unsupported", {"input": "manifest", "field": field, "declared": declared})


@pytest.mark.parametrize("key", ["extra", *DJ.PREORIENT_PAGE_KEYS])
def test_an_unplaced_page_key_is_refused_as_unknown(built, tmp_path, key):
    """GC45 Q4 (ii): a key §5.2 does not place, or a pre-orientation key on a manifest whose core
    has no `pre_oriented`, is `perception-unknown-field`."""
    path = _changed(built, "docling_minimal", tmp_path, lambda m: m["pages"][0].update({key: 0}))
    assert _refusal(path) == ("perception-unknown-field", {"input": "manifest", "field": f"pages.1.{key}", "declared": 0})


@pytest.mark.parametrize("key", DJ.PREORIENT_PAGE_KEYS)
def test_pre_orientation_keys_are_on_every_entry_when_the_core_says_pre_oriented(built, tmp_path, key):
    """GC45 Q4, S1's (a): the three keys are present exactly when the core has `pre_oriented`."""
    def change(manifest):
        _preoriented(manifest)
        del manifest["pages"][0][key]
    path = _changed(built, "docling_minimal", tmp_path, change)
    assert _refusal(path) == ("perception-schema-unsupported", {"input": "manifest", "field": f"pages.1.{key}"})


@pytest.mark.parametrize(("key", "value"), [
    ("status", "done"), ("status", None), ("page_box", "trim"), ("rotation_applied", 45),
    ("rotation_applied", 90.0), ("rotation_applied", True), ("pre_rotation", 45), ("pre_rotation", None),
    ("pre_rotation", False), ("word_order_rotation", "90"), ("word_order_rotation", 0.0),
    ("word_order_check", "maybe"), ("word_order_check", 0)])
def test_a_page_value_outside_its_vocabulary_is_refused(built, tmp_path, key, value):
    """GC45: the values the reader reads itself (FREEZE_S1 :45-46, :82) and pre-orientation's
    (S1's `perceive/preorient.py`), by type as well as value."""
    def change(manifest):
        _preoriented(manifest)
        manifest["pages"][0][key] = value
    path = _changed(built, "docling_minimal", tmp_path, change)
    assert _refusal(path) == ("perception-schema-unsupported",
                              {"input": "manifest", "field": f"pages.1.{key}", "declared": value})


def test_pre_orientation_keys_are_carried_verbatim_after_ocr_region_failed(built, tmp_path):
    """GC45 Q4 (i)."""
    path = _changed(built, "docling_scores", tmp_path, lambda m: _preoriented(
        m, pre_rotation=180, word_order_rotation=180, word_order_check="agree"))
    for page in _pages(_read_all(path)[0]):
        assert list(page.facts) == list(DJ.PAGE_FACTS)
        assert {k: page.facts[k] for k in DJ.PREORIENT_PAGE_KEYS} == {
            "pre_rotation": 180, "word_order_rotation": 180, "word_order_check": "agree"}
    path = _changed(built, "docling_scores", tmp_path / "null", _preoriented)
    assert {(p.facts["pre_rotation"], p.facts["word_order_rotation"], p.facts["word_order_check"])
            for p in _pages(_read_all(path)[0])} == {(0, None, None)}


@pytest.mark.parametrize(("name", "value"), [
    ("region", "1"), ("region", True), ("region", None), ("box", [0.0, 0.0, 10.0]),
    ("box", [10.0, 0.0, 0.0, 10.0]), ("box", [0.0, 10.0, 10.0, 0.0]), ("box", [0.0, 0.0, float("inf"), 10.0]),
    ("box", "0 0 10 10"), ("status", "unknown"), ("status", None)])
def test_an_osd_call_s1_would_not_write_is_refused_by_its_path(built, tmp_path, name, value):
    """GC45 (Coord, v1.0.74): as S1's `osd_block` writes a call; GC29 (3) for the box order."""
    path = _changed(built, "docling_scores", tmp_path,
                    lambda m: m["pages"][0]["osd"]["calls"][1].update({name: value}))
    assert _refusal(path) == ("perception-schema-unsupported",
                              {"input": "manifest", "field": f"pages.1.osd.calls[1].{name}", "declared": value})


@pytest.mark.parametrize(("osd", "field", "declared"), [
    ([], "pages.1.osd.calls", None), ({"regions": 0}, "pages.1.osd.calls", None),
    ({"calls": {}}, "pages.1.osd.calls", {}), ({"calls": [3]}, "pages.1.osd.calls[0]", 3)])
def test_an_osd_block_without_a_list_of_calls_is_refused(built, tmp_path, osd, field, declared):
    path = _changed(built, "docling_minimal", tmp_path, lambda m: m["pages"][0].update(osd=osd))
    assert _refusal(path) == ("perception-schema-unsupported", {"input": "manifest", "field": field, "declared": declared})


def test_an_osd_call_of_zero_width_or_height_is_kept(built, tmp_path):
    path = _changed(built, "docling_scores", tmp_path,
                    lambda m: m["pages"][0]["osd"]["calls"][1].update(box=[72.0, 541.92, 72.0, 561.92]))
    one = _pages(_read_all(path)[0])[0]
    assert one.facts["osd_regions"][1]["box"] == [72.0, 300.0, 72.0, 280.0]


def test_an_item_under_a_failed_osd_region_carries_its_region(built):
    """FREEZE_S2 :33; GC45 Q3 on `docling_scores`: the paragraph under the failed region 0 carries
    `osd_region` 0; the one under the `ok` region 1 and the one on page 2 carry none."""
    texts = [r for r in _read_all(built["docling_scores"])[0] if r.kind == "text"]
    assert [(r.text, r.facts.get("osd_region", "absent")) for r in texts] == [
        ("Under a failed OSD region", 0), ("Under a resolved OSD region", "absent"), ("Page two", "absent")]
    assert list(texts[0].facts)[-1] == "osd_region" and texts[0].locator.bbox == FIRST


def _region(number: int, box, status: str = "failed") -> dict:
    return {"region": number, "box": list(box), "status": status}


def test_osd_region_of_takes_the_largest_share_at_or_above_tau_and_ties_go_to_the_lowest_region():
    """GC45 Q3: share = area(box ∩ region) / area(box); ≥ τ; largest share, then lowest `region`;
    no share across an edge; none for a box of zero area."""
    box = (0.0, 10.0, 10.0, 0.0)
    left, right = (0.0, 10.0, 5.0, 0.0), (5.0, 10.0, 10.0, 0.0)
    assert DJ.osd_region_of(box, [_region(3, left)], 0.5) == 3
    assert DJ.osd_region_of(box, [_region(3, (0.0, 10.0, 4.99, 0.0))], 0.5) is None
    assert DJ.osd_region_of(box, [_region(5, right), _region(3, left)], 0.5) == 3
    assert DJ.osd_region_of(box, [_region(1, (0.0, 10.0, 3.0, 0.0)), _region(7, (0.0, 10.0, 8.0, 0.0))], 0.3) == 7
    assert DJ.osd_region_of(box, [_region(1, (10.0, 10.0, 20.0, 0.0))], 0.0) is None
    assert DJ.osd_region_of((5.0, 10.0, 5.0, 0.0), [_region(1, box)], 0.0) is None
    assert DJ.osd_region_of((0.0, 5.0, 10.0, 5.0), [_region(1, box)], 0.0) is None
    assert DJ.osd_region_of(box, [], 0.0) is None


def test_each_part_of_an_item_is_placed_on_its_own_page(built, tmp_path):
    """GC45 Q3, part by part: a failed region on page 2 over the second part of `#/texts/1`
    (`docling_text`) places that part only."""
    def change(manifest):
        manifest["pages"][1]["osd"] = {**manifest["pages"][1]["osd"], "regions": 1, "ok": 0, "failed": 1, "calls": [
            {"region": 4, "box": [70.0, 80.0, 302.0, 104.0], "image_px": [10, 10], "status": "failed"}]}
    records = _read_all(_changed(built, "docling_text", tmp_path, change))[0]
    placed = [(r.locator.self_ref, r.locator.part) for r in records if "osd_region" in r.facts]
    assert placed == [("#/texts/1", 1)]


def _independent_osd_region(box, regions, tau):
    """The rule of GC45 Q3, written again here so that the reader's arithmetic is not its own proof."""
    l, t, r, b = box
    area = (r - l) * (t - b)
    shares = []
    for region in regions:
        rl, rt, rr, rb = region["box"]
        w, h = min(r, rr) - max(l, rl), min(t, rt) - max(b, rb)
        if area > 0 and w > 0 and h > 0 and w * h / area >= tau:
            shares.append((-(w * h / area), region["region"]))
    return min(shares)[1] if shares else None


@pytest.mark.parametrize("name", ["docling_scores", "docling_every_label", "docling_tables"])
def test_osd_region_replays_from_the_boxes_the_tree_holds_on_items_only(built, tmp_path, name):
    """GC45 Q3 (Coord's addition): the fact follows from the leaf boxes and the `osd_regions` boxes
    as the records hold them; every item part carries it or not by that rule; no cell, page,
    reading2/1 word or page mark carries it."""
    path = built[name] if name == "docling_scores" else _under_failed_osd_and_preoriented(built, name, tmp_path)
    records = _read_all(path)[0]
    failed = {p.locator.page: [r for r in p.facts["osd_regions"] if r["status"] == "failed"] for p in _pages(records)}
    carried = 0
    for record in records:
        leaf = record.locator
        if record.kind in ("page", "cell", "graph_cell", "reading2_word", "page_mark", "perception_meta"):
            assert "osd_region" not in record.facts, record.kind
            continue
        expected = _independent_osd_region(leaf.bbox, failed[leaf.page], analyzer_contract.COVERAGE_TAU)
        assert record.facts.get("osd_region") == expected and ("osd_region" in record.facts) == (expected is not None)
        carried += expected is not None
    assert carried and any(r.kind in ("cell", "graph_cell") for r in records) == (name != "docling_scores")


def test_coverage_tau_is_one_constant_owned_by_the_analyzers_contract():
    """FREEZE_S2 :33 (F11): one constant in `analyzers/contract.py`, 0.5, frozen at G2 (INTERFACES
    GC50, v1.0.106), imported by the reader and never redefined there."""
    assert analyzer_contract.COVERAGE_TAU == 0.5 and DJ.COVERAGE_TAU is analyzer_contract.COVERAGE_TAU
    assert "COVERAGE_TAU =" not in inspect.getsource(DJ)
    assert inspect.signature(DJ.with_osd_region).parameters["tau"].default == 0.5


# --- reading2/1 words (draft §3.11; INTERFACES GC45 P3) ------------------------------------------

def _words(records) -> list:
    return [r for r in records if r.kind == "reading2_word"]


def _expected_word_box(word: dict, frame: dict, height_pt: float) -> list:
    """FREEZE_S2 :23 then :17, written again here: px → pt per axis by the frame, flipped with S1's
    `height_pt`, quantized."""
    sx, sy = frame["width_pt"] / frame["width_px"], frame["height_pt"] / frame["height_px"]
    left, top, right, bottom = word["bbox"]
    return [DJ.quantize(v, Q) for v in (left * sx, height_pt - top * sy, right * sx, height_pt - bottom * sy)]


def test_a_read_page_carries_words_empty_and_a_page_not_read_none():
    """FREEZE_S2 :32 ("words only when `status` = read") and GC45 P3: the words are records, so the
    page fact holds `words: []` on a `read` page, and no `words` key otherwise."""
    frame = {"origin": "top-left", "unit": "px"}
    read = {"page": 1, "status": "read", "tsv_sha256": "0" * 64, "frame": frame, "words": [dict(WORD)]}
    assert DJ.reading2_fact(read, 1) == {"status": "read", "frame": frame, "tsv_sha256": "0" * 64, "words": []}
    for status in ("refused", "failed"):
        entry = {"page": 1, "status": status, "reason": "r", "tsv_sha256": None, "frame": frame, "words": []}
        assert "words" not in DJ.reading2_fact(entry, 1)
        assert list(DJ.reading2_fact(entry, 1)) == ["status", "reason", "frame", "tsv_sha256"]


def test_reading2_words_are_records_after_the_pages_by_page_in_the_sidecars_order(built):
    """GC45 P3 on `docling_full_set` (three words on page 1, none on page 2): one `reading2_word`
    per word, right after the page records and before the items, with its page record's locator
    and the word's facts in FREEZE_S2 :32's order."""
    records, _ = _read_all(built["docling_full_set"])
    sidecar = _sidecar(built["docling_full_set"], "reading2")
    kinds = [r.kind for r in records]
    assert kinds[:5] == ["page", "page", "reading2_word", "reading2_word", "reading2_word"]
    assert "reading2_word" not in kinds[5:]
    one = records[0]
    words = _words(records)
    assert [w.facts["text"] for w in words] == [w["text"] for w in sidecar["pages"][0]["words"]] == [
        "Inspection", "report", "SYN-2026-0O42"]
    for record, word in zip(words, sidecar["pages"][0]["words"]):
        assert record.locator == one.locator and record.text is None
        assert list(record.facts) == list(DJ.READING2_WORD_FACTS)
        assert {k: record.facts[k] for k in ("block", "par", "line", "word", "text", "conf")} == {
            k: word[k] for k in ("block", "par", "line", "word", "text", "conf")}
        assert "osd_region" not in record.facts
    assert one.facts["reading2"]["words"] == [] == records[1].facts["reading2"]["words"]


def test_a_words_box_is_scaled_per_axis_by_its_frame_then_flipped_with_s1s_height(built):
    """FREEZE_S2 :23 (no dpi assumed) and :17 (S1's `height_pt` for the sidecars): replayed, and within
    a pixel of the points the fixture drew the words at."""
    pset = _loaded(built, "docling_full_set")
    words = _words(DJ.perceived_records(pset, DJ.traverse(pset.docling), Q))
    entry = pset.reading2["pages"][0]
    height_pt = pset.manifest["pages"][0]["height_pt"]
    assert [w.facts["bbox"] for w in words] == [_expected_word_box(w, entry["frame"], height_pt) for w in entry["words"]]
    pixel = entry["frame"]["width_pt"] / entry["frame"]["width_px"]
    for got, drawn in zip([w.facts["bbox"] for w in words][:2], [(72.0, 760.0, 200.0, 740.0), (205.0, 760.0, 300.0, 740.0)]):
        assert all(abs(a - b) <= pixel for a, b in zip(got, drawn))


def test_a_words_box_uses_s1s_height_not_the_frames_and_scales_each_axis_on_its_own(built):
    pset = _loaded(built, "docling_full_set")
    reading2, manifest = deepcopy(pset.reading2), deepcopy(pset.manifest)
    frame = reading2["pages"][0]["frame"]
    frame.update(width_px=1000, height_px=4000, width_pt=500.0, height_pt=1000.0)
    reading2["pages"][0]["words"] = [dict(WORD, bbox=[100, 200, 300, 400])]
    manifest["pages"][0]["height_pt"] = 800.0
    changed = replace(pset, reading2=reading2, manifest=manifest)
    [word] = DJ.reading2_word_records(changed, DJ.page_records(changed, DJ.traverse(pset.docling), Q), Q)
    assert word.facts["bbox"] == [50.0, 750.0, 150.0, 700.0]


def test_no_word_record_without_reading2_or_on_a_page_not_read(built, tmp_path):
    """No `reading2_word` when reading2/1 is not written (GC45 Q1), nor for a `refused` or `failed`
    page, whose words list is empty (GC27 (g))."""
    doc = F.docling_doc([F.A4], texts=[{"label": "text", "orig": "One", "bbox": FIRST}])
    path = F.write_perceived_set(tmp_path / "no_reading2", doc,
                                 artefact_status={"reading2": {"status": "not-run", "reason": "disabled"}})
    assert _words(_read_all(path)[0]) == []
    pset = _loaded(built, "docling_full_set")
    reading2 = deepcopy(pset.reading2)
    reading2["pages"][0].update(status="refused", reason="resolution-guessed", tsv_sha256=None, words=[])
    changed = replace(pset, reading2=reading2)
    pages = DJ.page_records(changed, DJ.traverse(pset.docling), Q)
    assert DJ.reading2_word_records(changed, pages, Q) == []
    assert "words" not in pages[0].facts["reading2"]


def test_a_word_record_holds_copies_and_leaves_the_sidecar_as_read(built):
    pset = _loaded(built, "docling_full_set")
    before = json.dumps(pset.reading2, sort_keys=True)
    words = DJ.reading2_word_records(pset, DJ.page_records(pset, DJ.traverse(pset.docling), Q), Q)
    words[0].facts["bbox"][0] = -1.0
    words[0].facts["text"] = "changed"
    assert json.dumps(pset.reading2, sort_keys=True) == before


def _word_refusal(built, tmp_path, change) -> tuple[str, dict]:
    return _refusal(_with_reading2(_copy(built, "docling_full_set", tmp_path), change))


def _first_word(change):
    def edit(sidecar):
        change(sidecar["pages"][0]["words"][0])
    return edit


@pytest.mark.parametrize(("change", "signals"), [
    (lambda p: p.pop("status"), {"field": "status"}),
    (lambda p: p.update(status="done"), {"field": "status", "declared": "done"}),
    (lambda p: p.pop("words"), {"field": "words"}),
    (lambda p: p.update(words={}), {"field": "words", "declared": {}}),
    (lambda p: p.update(status="refused", reason="resolution-guessed", tsv_sha256=None),
     {"field": "words", "declared": 3, "expected": 0}),
    (lambda p: p["words"].__setitem__(0, 3), {"field": "words[0]", "declared": 3})])
def test_a_reading2_page_s1_would_not_write_is_refused(built, tmp_path, change, signals):
    """`check_reading2_page`: a status of reading2/1's three, a list of words, empty unless `read`."""
    assert _word_refusal(built, tmp_path, lambda s: change(s["pages"][0])) == (
        "perception-schema-unsupported", {"input": "reading2", "page": 1, **signals})


@pytest.mark.parametrize("value", [0, -1, 10.0, True, "10"])
def test_a_frame_whose_pixels_cannot_scale_is_refused(built, tmp_path, value):
    """`scale_px` divides by the frame's pixels: ints > 0, once the frame agrees with its raster."""
    def change(sidecar):
        sidecar["pages"][0]["frame"]["width_px"] = value
    copy = _copy(built, "docling_full_set", tmp_path)
    manifest = _load(copy)
    raster = next(r for r in manifest["pages"][0]["rasters"] if r["role"] == "display-l")
    raster["width_px"] = value
    copy.write_text(json.dumps(manifest), encoding="utf-8")
    assert _refusal(_with_reading2(copy, change)) == (
        "perception-schema-unsupported", {"input": "reading2", "page": 1, "field": "frame.width_px", "declared": value})


@pytest.mark.parametrize("key", DJ.READING2_WORD_FACTS)
def test_a_word_without_a_field_is_refused_by_name(built, tmp_path, key):
    assert _word_refusal(built, tmp_path, _first_word(lambda w: w.pop(key))) == (
        "perception-schema-unsupported", {"input": "reading2", "page": 1, "field": f"words[0].{key}"})


def test_a_word_key_s1_does_not_write_is_refused_as_unknown(built, tmp_path):
    assert _word_refusal(built, tmp_path, _first_word(lambda w: w.update(extra=1))) == (
        "perception-unknown-field", {"input": "reading2", "page": 1, "field": "words[0].extra", "declared": 1})


@pytest.mark.parametrize(("name", "value"), [
    ("block", "1"), ("par", True), ("line", 1.0), ("word", None), ("text", None), ("text", 5),
    ("conf", "95"), ("conf", True), ("conf", None), ("bbox", [1, 2, 3]), ("bbox", [30, 0, 10, 10]),
    ("bbox", [0, 30, 10, 10]), ("bbox", "0 0 10 10"), ("bbox", [0, 0, 10, None])])
def test_a_word_value_s1_would_not_write_is_refused(built, tmp_path, name, value):
    assert _word_refusal(built, tmp_path, _first_word(lambda w: w.update({name: value}))) == (
        "perception-schema-unsupported", {"input": "reading2", "page": 1, "field": f"words[0].{name}", "declared": value})


def test_a_word_of_zero_width_and_an_empty_text_are_kept_verbatim(built, tmp_path):
    path = _with_reading2(_copy(built, "docling_full_set", tmp_path),
                          _first_word(lambda w: w.update(text="", conf=-1.0, bbox=[10, 10, 10, 20])))
    word = _words(_read_all(path)[0])[0]
    assert (word.facts["text"], word.facts["conf"], word.facts["bbox"][0] == word.facts["bbox"][2]) == ("", -1.0, True)


@pytest.mark.parametrize("text", [" ", "  ", " " * 10])
def test_a_whitespace_only_word_is_kept_verbatim_in_its_record_and_its_pages_reading2(built, tmp_path, text):
    """N70 (INTERFACES v1.0.110, v1.0.111; GC29 (3), R2): a whitespace-only `text`, the one case of
    the family that occurs (1429 of S1's 26 473 words on G2_A3, runs of ASCII spaces 1 to 10 long, at
    `conf` 95.0), is kept verbatim: the word stays a record with its text unchanged, and so does its
    entry in its page's `reading2.words` in the tree."""
    path = _with_reading2(_copy(built, "docling_full_set", tmp_path),
                          _first_word(lambda w: w.update(text=text, conf=95.0)))
    records, result = _tree_of(path)
    before, words = _words(_read_all(built["docling_full_set"])[0]), _words(records)
    assert len(words) == len(before) and (words[0].facts["text"], words[0].facts["conf"]) == (text, 95.0)
    assert [w.facts for w in words[1:]] == [w.facts for w in before[1:]]
    page = next(n for n in result.tree.root.children if n.kind == "page" and n.provenance.chain[-1].page == 1)
    assert page.facts["reading2"]["words"][0]["text"] == text


# --- the bridge after pre-orientation (INTERFACES GC41 (10); QB1–QB4, Olivier v1.0.85) -----------

#: The bytes of a pre-oriented copy: a PDF to S1, opaque to the reader, which hashes and never parses it.
COPY = b"%PDF-1.7\n% a pre-oriented copy: hashed, never parsed\n"


def _with_copy(path: Path, data: bytes = COPY, *, flag: object = True, store_file: bool = True) -> Path:
    """The set at `path`, a private copy, as S1 writes it after pre-orientation turned page 1 by
    180° (`perceive/runner.py`): the copy in the store as `<sha256>.pdf`, its `preoriented`
    artefact written before the rasters, `pre_oriented` = `flag` in the core (popped for "absent"),
    and the three page keys on every entry."""
    manifest = _load(path)
    digest = hashlib.sha256(data).hexdigest()
    if store_file:
        (path.parent.parent / f"{digest}.pdf").write_bytes(data)
    rasters = [i for i, a in enumerate(manifest["artefacts"]) if a["role"] == "raster"]
    manifest["artefacts"].insert(rasters[0] if rasters else len(manifest["artefacts"]),
                                 {"role": "preoriented", "status": "written", "sha256": digest, "bytes": len(data)})
    _preoriented(manifest)
    manifest["pages"][0].update(pre_rotation=180, word_order_rotation=180, word_order_check="agree")
    if flag == "absent":
        del manifest["pre_oriented"]
    else:
        manifest["pre_oriented"] = flag
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_a_pre_oriented_set_gives_every_record_a_bridge_with_its_flag_and_the_copys_hash(built, tmp_path):
    """QB1, QB2: the copy is hashed, never parsed (`COPY` is no JSON); its hash and the core's flag
    reach the bridge, which every record carries (GC42 Q4) and which round-trips (K10.2)."""
    path = _with_copy(_copy(built, "docling_full_set", tmp_path))
    records, _ = _read_all(path)
    digest = hashlib.sha256(COPY).hexdigest()
    bridges = {r.conversion for r in records}
    assert len(bridges) == 1
    [bridge] = bridges
    assert (bridge.pre_oriented, bridge.preoriented_sha256) == (True, digest)
    assert DJ.load_perceived_set(path, _source_sha(path)).hashes["preoriented"] == digest
    assert round_trip(bridge) == bridge and round_trip(bridge).key() == bridge.key()


@pytest.mark.parametrize("name", LOADABLE)
def test_a_manifest_written_before_pre_orientation_gives_false_and_no_hash(built, name):
    """QB3: no `pre_oriented` in the core reads as false, the copy's hash as ""."""
    assert "pre_oriented" not in _load(built[name])
    bridge = DJ.perception_bridge(_loaded(built, name), Q, artifact_retained=True)
    assert (bridge.pre_oriented, bridge.preoriented_sha256) == (False, "")


def test_a_manifest_after_pre_orientation_that_turned_nothing_gives_false_and_no_hash(built, tmp_path):
    def change(manifest):
        _preoriented(manifest)
        manifest["artefacts"].append({"role": "preoriented", "status": "not-run", "reason": "nothing-to-turn"})
    path = _changed(built, "docling_minimal", tmp_path, change)
    bridge = _read_all(path)[0][0].conversion
    assert (bridge.pre_oriented, bridge.preoriented_sha256) == (False, "")


def test_a_copy_missing_from_the_store_is_perception_absent(built, tmp_path):
    """QB4, as for the sidecars."""
    path = _with_copy(_copy(built, "docling_full_set", tmp_path), store_file=False)
    assert _refusal(path) == ("perception-absent", {"upstream": _load(path)["status"]})


def test_a_copy_whose_bytes_do_not_hash_to_its_name_is_refused(built, tmp_path):
    path = _with_copy(_copy(built, "docling_full_set", tmp_path))
    digest = hashlib.sha256(COPY).hexdigest()
    (path.parent.parent / f"{digest}.pdf").write_bytes(COPY + b"%")
    assert _refusal(path) == ("perception-hash-mismatch", {
        "input": "preoriented", "field": "sha256", "declared": digest,
        "expected": hashlib.sha256(COPY + b"%").hexdigest()})


@pytest.mark.parametrize("flag", [1, 0, "true", None])
def test_a_pre_oriented_flag_that_is_not_a_bool_is_refused(built, tmp_path, flag):
    path = _with_copy(_copy(built, "docling_full_set", tmp_path), flag=flag)
    assert _refusal(path) == ("perception-schema-unsupported",
                              {"input": "manifest", "field": "pre_oriented", "declared": flag})


def test_the_flag_is_true_exactly_when_the_copy_is_written(built, tmp_path):
    """QB3, QB4: S1's own invariant (`perceive/manifest.py`), both ways, the absent key reading as
    false."""
    def flag_without_copy(manifest):
        _preoriented(manifest)
        manifest["pre_oriented"] = True
    path = _changed(built, "docling_minimal", tmp_path / "a", flag_without_copy)
    assert _refusal(path) == ("perception-schema-unsupported",
                              {"input": "manifest", "field": "pre_oriented", "declared": True})
    for flag, declared in ((False, False), ("absent", None)):
        path = _with_copy(_copy(built, "docling_full_set", tmp_path / str(flag)), flag=flag)
        assert _refusal(path) == ("perception-schema-unsupported",
                                  {"input": "manifest", "field": "pre_oriented", "declared": declared})


def test_a_bridge_refusal_on_the_flag_names_the_manifest_field(built):
    """GC42 Q1 for the new manifest field, on a set the loader did not check."""
    pset = _loaded(built, "docling_minimal")
    with pytest.raises(DJ.PerceptionRefused) as caught:
        DJ.perception_bridge(replace(pset, manifest={**pset.manifest, "pre_oriented": 1}), Q, artifact_retained=True)
    assert (caught.value.reason, caught.value.signals) == (
        "perception-schema-unsupported", {"input": "manifest", "field": "pre_oriented"})


# --- page marks (draft §3.8; INTERFACES GC15, GC19, GC47) ---------------------------------------

def _marks(records) -> list:
    return [r for r in records if r.kind == "page_mark"]


def test_every_mark_is_a_record_after_the_items_by_page_in_the_sidecars_order(built):
    """GC47 M1, QM1 on `docling_every_label` (six marks on page 1): one `page_mark` per mark, none
    merged or dropped, in the sidecar's order, after every item record."""
    records, _ = _read_all(built["docling_every_label"])
    sidecar = _sidecar(built["docling_every_label"], "marks")
    marks = _marks(records)
    assert [m.locator.mark_id for m in marks] == [m["mark_id"] for p in sidecar["pages"] for m in p["marks"]]
    assert len(marks) == 6 and {m.facts["kind"] for m in marks} == set(DJ.MARK_FIELDS_BY_KIND)
    kinds = [r.kind for r in records]
    assert kinds[-7:] == ["page_mark"] * 6 + ["perception_meta"] and "page_mark" not in kinds[:-7]


def test_the_items_are_the_same_with_or_without_the_marks(built, tmp_path):
    """GC47 QM1: the marks only add to the end of the stream."""
    with_marks = _read_all(built["docling_every_label"])[0]
    path = _with_sidecar(_copy(built, "docling_every_label", tmp_path), "marks",
                         lambda sidecar: [p.update(marks=[]) for p in sidecar["pages"]])
    without = _read_all(path)[0]
    assert [r for r in with_marks if r.kind != "page_mark"] == [
        replace(r, conversion=with_marks[0].conversion) for r in without]


def test_a_marks_locator_is_its_pages_with_the_leaf_box_and_its_mark_id(built):
    """GC47 M2: the box from the sidecar's declared origin with S1's `height_pt`, quantized."""
    pset = _loaded(built, "docling_every_label")
    pages = DJ.page_records(pset, DJ.traverse(pset.docling), Q)
    entry = pset.marks["pages"][0]
    height_pt = pset.manifest["pages"][0]["height_pt"]
    for record, mark in zip(DJ.page_mark_records(pset, pages, Q), entry["marks"]):
        leaf, _ = DJ.page_mark_parts(mark, entry["frame"]["origin"], height_pt, Q)
        assert record.locator == replace(pages[0].locator, bbox=leaf, mark_id=mark["mark_id"])
        left, top, right, bottom = mark["bbox"]
        assert leaf == tuple(DJ.quantize(v, Q) for v in (left, height_pt - top, right, height_pt - bottom))
        assert (record.locator.self_ref, record.locator.part, record.text) == ("", 0, None)


def test_a_marks_facts_are_its_kinds_fields_converted_and_never_an_osd_region(built):
    """GC15, GC19, GC47 M3, QM4: the kind's own fields, `bbox` excepted, `polygon` and `segment`
    converted, `mark_id` and `confidence` included, the mark's `text` a fact only."""
    pset = _loaded(built, "docling_every_label")
    entry = pset.marks["pages"][0]
    records = DJ.page_mark_records(pset, DJ.page_records(pset, DJ.traverse(pset.docling), Q), Q)
    for record, mark in zip(records, entry["marks"]):
        _, facts = DJ.page_mark_parts(mark, entry["frame"]["origin"], pset.manifest["pages"][0]["height_pt"], Q)
        assert record.facts == facts
        assert list(record.facts) == [f for f in DJ.mark_fields(mark["kind"]) if f != "bbox"]
        assert record.facts["mark_id"] == record.locator.mark_id and record.facts["confidence"] == mark["confidence"]
        assert "osd_region" not in record.facts and record.text is None


def test_no_mark_record_without_marks(built):
    assert _marks(_read_all(built["docling_marks_failed"])[0]) == []


def test_a_page_docling_did_not_perceive_keeps_its_marks(tmp_path):
    """GC47 M1 (GC30 (j)): marks/1 reads every page; the mark sits under its page's record."""
    path = _page_two_not_perceived(tmp_path)
    page = _load(path)["pages"][1]
    stamp = F.stamp_mark(page, (300.0, 400.0))
    path = _with_sidecar(path, "marks", lambda sidecar: sidecar["pages"][1]["marks"].append(stamp))
    [mark] = _marks(_read_all(path)[0])
    assert (mark.locator.page, mark.locator.mark_id) == (2, stamp["mark_id"])


def _mark_refusal(built, tmp_path, change) -> tuple[str, dict]:
    def edit(sidecar):
        change(sidecar["pages"][0]["marks"])
    return _refusal(_with_sidecar(_copy(built, "docling_every_label", tmp_path), "marks", edit))


def _by_kind(kind: str):
    def pick(marks):
        return next(m for m in marks if m["kind"] == kind)
    return pick


@pytest.mark.parametrize("value", ["M1", "A" * 64, "a" * 63, 5, ["a" * 64]])
def test_a_mark_id_that_is_not_64_hex_is_refused(built, tmp_path, value):
    """GC47 QM2: S3's recipe is a SHA-256 hex; the reader checks the form, S3's validator the recipe."""
    assert _mark_refusal(built, tmp_path, lambda marks: marks[0].update(mark_id=value)) == (
        "perception-schema-unsupported", {"input": "marks", "page": 1, "field": "mark_id", "declared": value})


def test_a_mark_id_repeated_in_the_document_is_refused(built, tmp_path):
    """GC47 QM2: two leaves with one identity never reach the builder."""
    def repeat(marks):
        marks[1]["mark_id"] = marks[0]["mark_id"]
    sidecar = _sidecar(built["docling_every_label"], "marks")
    assert _mark_refusal(built, tmp_path, repeat) == ("perception-schema-unsupported", {
        "input": "marks", "page": 1, "field": "mark_id", "declared": sidecar["pages"][0]["marks"][0]["mark_id"]})


@pytest.mark.parametrize(("kind", "name", "value"), [
    ("stamp", "bbox", [1.0, 2.0, 3.0]), ("stamp", "bbox", [10.0, 0.0, 5.0, 10.0]),
    ("stamp", "bbox", [0.0, 10.0, 5.0, 0.0]), ("stamp", "bbox", [0.0, 0.0, None, 10.0]),
    ("stamp", "bbox", "0 0 5 10"), ("stamp", "bbox", [0.0, 0.0, True, 10.0]),
    ("stamp", "polygon", [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]), ("stamp", "polygon", [[0.0, 0.0, 0.0]] * 4),
    ("stamp", "polygon", [[0.0, "1"]] * 4), ("stamp", "polygon", "square"),
    ("strike_through", "segment", [350.0, 452.0, 500.0]), ("strike_through", "segment", [350.0, 452.0, 500.0, "x"])])
def test_a_marks_coordinates_the_reader_cannot_convert_are_refused(built, tmp_path, kind, name, value):
    """GC47 QM3 (GC29 (3)): no unnamed `GeometryError` reaches the caller."""
    assert _mark_refusal(built, tmp_path, lambda marks: _by_kind(kind)(marks).update({name: value})) == (
        "perception-schema-unsupported", {"input": "marks", "page": 1, "field": name, "declared": value})


def test_a_bottom_left_frame_orders_the_box_the_other_way_and_gives_the_same_leaf(built, tmp_path):
    """GC47 QM3: the order follows the page's declared origin; the leaf is the same box."""
    height_pt = _load(built["docling_every_label"])["pages"][0]["height_pt"]
    def flip(sidecar):
        page = sidecar["pages"][0]
        page["frame"]["origin"] = "bottom-left"
        for mark in page["marks"]:
            left, top, right, bottom = mark["bbox"]
            mark["bbox"] = [left, height_pt - top, right, height_pt - bottom]
            mark["polygon"] = [[x, height_pt - y] for x, y in mark["polygon"]]
            if "segment" in mark:
                x1, y1, x2, y2 = mark["segment"]
                mark["segment"] = [x1, height_pt - y1, x2, height_pt - y2]
    before = _marks(_read_all(built["docling_every_label"])[0])
    after = _marks(_read_all(_with_sidecar(_copy(built, "docling_every_label", tmp_path), "marks", flip))[0])
    assert [m.locator.bbox for m in after] == [m.locator.bbox for m in before]
    def unflipped(sidecar):
        sidecar["pages"][0]["frame"]["origin"] = "bottom-left"
    assert _refusal(_with_sidecar(_copy(built, "docling_every_label", tmp_path / "b"), "marks", unflipped))[1]["field"] == "bbox"


@pytest.mark.parametrize(("name", "value"), [
    ("bbox", [1.0, 2.0, 3.0]), ("bbox", [114.0, 200.0, 100.0, 214.0]), ("bbox", [100.0, 214.0, 114.0, 200.0]),
    ("bbox", [100.0, 200.0, None, 214.0]), ("bbox", "box"), ("bbox", [100.0, 200.0, True, 214.0]),
    ("polygon", [[100.0, 200.0]] * 3), ("polygon", [[100.0, 200.0, 0.0]] * 4), ("polygon", [[100.0, "2"]] * 4),
    ("polygon", "square")])
def test_an_undecided_entry_whose_coordinates_cannot_convert_is_refused(built, tmp_path, name, value):
    """GC47 M5, extended by Coord (v1.0.95) to `undecided[]`: `undecided_parts` converts `bbox` and
    `polygon`, so no unnamed `GeometryError` reaches the caller."""
    path = _with_sidecar(_copy(built, "docling_every_label", tmp_path), "marks",
                         lambda sidecar: sidecar["pages"][0]["undecided"].extend([_undecided(), _undecided(**{name: value})]))
    assert _refusal(path) == ("perception-schema-unsupported",
                              {"input": "marks", "page": 1, "field": f"undecided[1].{name}", "declared": value})


def test_a_bottom_left_undecided_box_is_ordered_the_other_way(built, tmp_path):
    def flip(sidecar):
        page = sidecar["pages"][0]
        page["frame"]["origin"] = "bottom-left"
        page["marks"] = []
        page["undecided"] = [_undecided(bbox=[100.0, 214.0, 114.0, 200.0])]
    path = _with_sidecar(_copy(built, "docling_every_label", tmp_path), "marks", flip)
    [entry] = _pages(_read_all(path)[0])[0].facts["page_marks"]["undecided"]
    assert entry["bbox"] == [100.0, 214.0, 114.0, 200.0]


# --- S3's angle guard (N56; INTERFACES GC41 (6), v1.0.112; S3 `857da12`) -------------------------

def _guard_set(tmp_path: Path, guard: bool) -> Path:
    """One A4 page on which the word-order check disagrees: orientation/1 ok at 0, and reading2/1's
    two words on one line in reverse order, so S1's direction is 180 (`reading2.word_order_rotation`);
    one checkbox, a mark S3 still types on such a page. With `guard` on, marks/1 withholds the angle
    and lists `content-rotation-unresolved`; off, it keeps the angle and records the check."""
    doc = F.docling_doc([F.A4], texts=[{"label": "text", "orig": "Page one", "bbox": FIRST}])
    page = F.manifest_page(1, F.A4)
    words = {1: [dict(WORD, word=1, text="one", bbox=[1200, 100, 1400, 130]),
                 dict(WORD, word=2, text="Page", bbox=[900, 100, 1100, 130])]}
    checkbox = F.axis_mark(page, "checkbox", (350.0, 400.0, 362.0, 412.0), "C1-inner-fill", bordered=True,
                           state="selected", fill_inner=0.62, fill_box=0.31)
    marks = F.marks_doc(F.sha256_hex(F.source_pdf([F.A4])), [page], {1: [checkbox]},
                        word_order={1: (180, "disagree")}, guard=guard)
    return F.write_perceived_set(tmp_path / ("guard_on" if guard else "guard_off"), doc, marks=marks, reading2=words)


def _apart_from_the_guard(records) -> list[dict]:
    """Each record as a dict without what the guard may change: `page_marks`' `frame` and `refusals`,
    and the bridge's `marks_sha256` (the sidecar's bytes differ)."""
    out = []
    for record in records:
        data = deepcopy(record.to_dict())
        data["conversion"].pop("marks_sha256")
        if record.kind == "page":
            for key in ("frame", "refusals"):
                data["facts"]["page_marks"].pop(key)
        out.append(data)
    return out


def test_a_guard_frame_reaches_page_marks_verbatim_and_changes_no_other_record(tmp_path):
    """N56 (S3 `857da12`; GC41 (6)): with the guard on, a check of `disagree` makes marks/1's
    `content_rotation` null, and the page lists `content-rotation-unresolved` with orientation/1's
    status, angle and confidence and the direction read. The reader checks the frame's named fields
    only (R-4, `check_sidecar_frames`) and copies the frame and the refusals into `page_marks`
    verbatim (`page_marks_fact`). It reads neither the angle nor the check, so every other record
    equals its guard-off twin's."""
    on, off = _guard_set(tmp_path, True), _guard_set(tmp_path, False)
    sidecar, twin = _sidecar(on, "marks")["pages"][0], _sidecar(off, "marks")["pages"][0]
    assert {k: sidecar["frame"][k] for k in ("content_rotation", "content_rotation_conf", "word_order_rotation",
                                            "word_order_source", "word_order_check")} == {
        "content_rotation": None, "content_rotation_conf": 17.32, "word_order_rotation": 180,
        "word_order_source": "reading2/1", "word_order_check": "disagree"}
    assert sidecar["refusals"] == [{"reason": "content-rotation-unresolved",
                                    "signals": {"orientation_status": "ok", "orientation_rotation": 0,
                                                "orientation_conf": 17.32, "word_order_rotation": 180}}]
    assert (twin["frame"]["content_rotation"], twin["frame"]["word_order_check"], twin["refusals"]) == (0, "disagree", [])
    records_on, records_off = _read_all(on)[0], _read_all(off)[0]
    for records, entry in ((records_on, sidecar), (records_off, twin)):
        [page] = _pages(records)
        assert page.facts["page_marks"]["frame"] == entry["frame"]
        assert page.facts["page_marks"]["refusals"] == entry["refusals"]
    assert [m.locator.mark_id for m in _marks(records_on)] == [entry["mark_id"] for entry in sidecar["marks"]]
    assert records_on[0].conversion.marks_sha256 != records_off[0].conversion.marks_sha256
    assert _apart_from_the_guard(records_on) == _apart_from_the_guard(records_off)


# --- the builder's docling plan (slice B; INTERFACES GC16, GC48) ------------------------------

from ragix_kernels.saqqara.builder import FORMAT_PLANS, PERCEIVED_CONFIDENCE, build_tree  # noqa: E402
from ragix_kernels.saqqara.model import DocumentLocator, Tree  # noqa: E402

PLAN = FORMAT_PLANS["docling"]


def _built_tree(records):
    return build_tree(records, "scan.pdf", "docling", "docling", DJ.DoclingJsonAdapter.version)


def _tree_of(path):
    records, _ = _read_all(path)
    return records, _built_tree(records)


def _parents(tree) -> dict:
    return {id(child): node for node in tree.walk() for child in node.children}


def test_the_docling_plan_names_a_node_kind_for_every_record_kind_the_reader_emits():
    """GC48 P1 (draft §3.3), GC49 T6: 2 containers, 29 node kinds and 2 attached kinds are the
    reader's 33 `FACT_SETS` keys, so no record kind reaches the builder unmapped."""
    kinds = [*PLAN.containers, *PLAN.node_kinds, *PLAN.attach]
    assert (len(PLAN.containers), len(PLAN.node_kinds), len(PLAN.attach)) == (2, 29, 2)
    assert len(kinds) == len(set(kinds)) == 33 and set(kinds) == set(DJ.FACT_SETS)
    by_node: dict[str, set] = {}
    for record_kind, node_kind in {**PLAN.containers, **PLAN.node_kinds}.items():
        by_node.setdefault(node_kind, set()).add(record_kind)
    assert by_node == {
        "page": {"page"}, "table": {"table"}, "cell": {"cell"}, "figure": {"picture"},
        "page_mark": {"page_mark"}, "caption": {"caption"}, "list_item": {"list_item"},
        "heading": {"title", "section_header"},
        "paragraph": {"text", "paragraph", "reference", "footnote", "code", "formula", "page_header",
                      "page_footer", "handwritten_text", "marker_text"},
        "marker": {"checkbox_selected", "checkbox_unselected"},
        "field": {"empty_value", "field_key", "field_hint", "field_heading", "field_value",
                  "field_region", "field_item", "key_value_region", "form", "graph_cell"}}
    assert PLAN.attach == {"reading2_word", "perception_meta"} and PLAN.container_key == "docling_key"
    assert (PLAN.origin, PLAN.confidence, PLAN.confidence_facts, PLAN.bridge_meta) == (
        "inferred", PERCEIVED_CONFIDENCE, {"page_mark": "confidence"}, "perception")
    assert PERCEIVED_CONFIDENCE == 0.5


def test_the_five_other_plans_keep_the_defaults_and_the_builder_its_version():
    """GC48 P3, P4, P9 (QS5): the new plan fields default to what the builder wrote before, so
    the five plans' nodes stay `read` at 1.0 and their bridge stays under `conversion`."""
    from ragix_kernels.saqqara.builder import BUILDER_VERSION
    assert BUILDER_VERSION == "0.2.0"
    for name in ("xlsx", "docx", "pdf", "pptx", "md"):
        plan = FORMAT_PLANS[name]
        assert (plan.origin, plan.confidence, plan.confidence_facts, plan.bridge_meta) == (
            "read", 1.0, {}, "conversion")


@pytest.mark.parametrize(("fixture", "suffix"), [
    ("mixed_workbook", ".xlsx"), ("docx_two_tier", ".docx"), ("docx_markers", ".docx"),
    ("pdf_outline", ".pdf"), ("pdf_caption_below", ".pdf"), ("slide_deck", ".pptx"),
    ("markdown_document", ".md")])
def test_a_native_tree_holds_only_read_nodes_and_no_perception_meta(tmp_path, fixture, suffix):
    """GC48 P9: the five plans build as before; byte identity of the whole run is K10.27's."""
    import generators as G
    from ragix_kernels.saqqara.adapters import adapter_for, read_path
    path = G.FIXTURES[fixture](tmp_path / f"{fixture}{suffix}")
    adapter = adapter_for(path)
    result = build_tree(read_path(path), str(path), adapter.format, adapter.format, adapter.version)
    assert {(n.origin, n.confidence) for n in result.tree.walk()} == {("read", 1.0)}
    assert "perception" not in result.tree.meta and result.reconciles


@pytest.mark.parametrize("name", LOADABLE)
def test_every_loadable_set_builds_and_reconciles_with_nothing_dropped(built, name):
    """K10.8 (GC48, GC49 T6): every record is a node, a word attached to its page, or the one
    `perception_meta` attached into the meta."""
    records, result = _tree_of(built[name])
    attached = sum(r.kind in ("reading2_word", "perception_meta") for r in records)
    assert result.reconciles and result.trace["dropped"] == 0
    assert (result.trace["observations"], result.trace["nodes"], result.trace["attached"]) == (
        len(records), len(records) - attached, attached)
    assert result.trace["format"] == "docling"


@pytest.mark.parametrize("name", LOADABLE)
def test_one_bridge_first_in_every_chain_and_copied_to_meta_perception(built, name):
    """K10.3 (GC48 P4): the root's chain is (bridge, DocumentLocator), every other node's
    (bridge, its leaf); `tree.meta.perception` is the bridge's dict; no `conversion` key."""
    records, result = _tree_of(built[name])
    tree, bridge = result.tree, records[0].conversion
    assert isinstance(bridge, PerceptionLocator)
    assert tree.root.provenance.chain == (bridge, DocumentLocator())
    for node in tree.walk():
        assert node.provenance.chain[0] == bridge and len(node.provenance.chain) == 2
        assert (node.provenance.source_sha256, node.provenance.source_format) == (bridge.source_sha256, "docling")
    assert tree.meta["perception"] == {**bridge.to_dict(), **records[-1].facts} and "conversion" not in tree.meta
    assert records[-1].kind == "perception_meta" and set(records[-1].facts).isdisjoint(bridge.to_dict())


def test_the_docling_plan_builds_only_with_one_bridge(built):
    """K10.3 (GC48 P4): records without the bridge, or with two bridges, never make a tree."""
    records, _ = _read_all(built["docling_minimal"])
    with pytest.raises(ValueError, match="perception bridge"):
        _built_tree([replace(r, conversion=None) for r in records])
    other = replace(records[0].conversion, threads=records[0].conversion.threads + 1)
    with pytest.raises(ValueError, match="inconsistent"):
        _built_tree([records[0], *[replace(r, conversion=other) for r in records[1:]]])


@pytest.mark.parametrize("name", LOADABLE)
def test_every_node_built_from_a_record_is_inferred_and_the_root_is_read(built, name):
    """K10.9 (FREEZE_S2 :15; GC48 P3, QS1): 0.5 on every node built from a record, a page mark's
    own declared confidence on its node, and the root, built from none, `read` at 1.0."""
    _, result = _tree_of(built[name])
    root = result.tree.root
    assert (root.origin, root.confidence) == ("read", 1.0)
    for node in result.tree.walk():
        if node is root:
            continue
        expected = node.facts["confidence"] if node.kind == "page_mark" else PERCEIVED_CONFIDENCE
        assert (node.origin, node.confidence) == ("inferred", expected)


@pytest.mark.parametrize("name", ["docling_every_label", "docling_full_set"])
def test_one_page_mark_node_per_mark_under_its_page_with_the_marks_confidence(built, name):
    """K10.18 (FREEZE_S2 :34; GC47 M2, GC48): the leaf box in the chain, the rest in facts,
    `Node.confidence` the mark's declared one, no text."""
    records, result = _tree_of(built[name])
    parents = _parents(result.tree)
    marks = [r for r in records if r.kind == "page_mark"]
    nodes = [n for n in result.tree.walk() if n.kind == "page_mark"]
    assert marks and len(nodes) == len(marks)
    for record, node in zip(marks, nodes):
        assert node.provenance.chain[-1] == record.locator and node.facts == record.facts
        assert node.confidence == record.facts["confidence"] < 1.0 and node.text is None
        page = parents[id(node)]
        assert page.kind == "page" and page.provenance.chain[-1].page == record.locator.page


@pytest.mark.parametrize("name", LOADABLE)
def test_the_words_sit_in_their_read_pages_reading2_and_the_records_keep_theirs(built, name):
    """K10.22 (draft §3.11; GC45 P3, GC48 P5): each read page's `reading2.words` holds its words'
    facts in the sidecar's order; the reader's page record still holds `words: []`."""
    records, result = _tree_of(built[name])
    pages = {n.provenance.chain[-1].page: n for n in result.tree.root.children if n.kind == "page"}
    for record in _pages(records):
        number, reading2 = record.locator.page, record.facts.get("reading2")
        words = [w.facts for w in records if w.kind == "reading2_word" and w.locator.page == number]
        node = pages[number].facts.get("reading2")
        if isinstance(reading2, dict) and "words" in reading2:
            assert reading2["words"] == [] and node["words"] == words
            assert (node is not reading2) == bool(words)              # copied before the first word
            assert {k: v for k, v in node.items() if k != "words"} == {
                k: v for k, v in reading2.items() if k != "words"}
        else:
            assert words == [] and node == reading2


def test_a_word_with_no_read_page_is_dropped_with_its_reason(built):
    """GC48 P5, QS3: the builder accounts for a word it cannot attach, as it does for ink."""
    records, _ = _read_all(built["docling_full_set"])
    words = [r for r in records if r.kind == "reading2_word"]
    first = next(r for r in records if r.kind == "page" and r.locator.page == words[0].locator.page)
    unread = replace(first, facts={**first.facts, "reading2": {
        k: v for k, v in first.facts["reading2"].items() if k != "words"}})
    result = _built_tree([unread if r is first else r for r in records])
    lost = [w for w in words if w.locator.page == first.locator.page]
    assert result.reconciles and result.trace["dropped"] == len(lost) > 0
    assert {d["reason"] for d in result.trace["drops"]} == {"reading2-word-without-a-read-page"}
    without_page = _built_tree([r for r in records if r is not first])
    assert [d["reason"] for d in without_page.trace["drops"]] == ["reading2-word-without-a-read-page"] * len(lost)


@pytest.mark.parametrize("name", ["docling_every_label", "docling_full_set", "docling_tables", "docling_figures"])
def test_pages_then_tables_at_the_root_items_under_their_page_cells_under_their_table(built, name):
    """GC48 P2 (Q-S2-9: tables at the root for G3; GC35 T3)."""
    records, result = _tree_of(built[name])
    tree, parents = result.tree, _parents(result.tree)
    kinds = [n.kind for n in tree.root.children]
    assert kinds == ["page"] * kinds.count("page") + ["table"] * kinds.count("table")
    assert [n.provenance.chain[-1].page for n in tree.root.children if n.kind == "page"] == [
        r.locator.page for r in _pages(records)]
    for node in tree.walk():
        if node is tree.root or node.kind in ("page", "table"):
            continue
        leaf, parent = node.provenance.chain[-1], parents[id(node)]
        if node.kind == "cell":
            assert parent.kind == "table" and parent.provenance.chain[-1].self_ref == leaf.self_ref
        else:
            assert parent.kind == "page"
        assert parent.provenance.chain[-1].page == leaf.page


@pytest.mark.parametrize("name", LOADABLE)
def test_each_node_has_its_record_kinds_node_kind(built, name):
    """GC48 P1: every node built from a record, by its leaf, has the plan's kind for the record's."""
    records, result = _tree_of(built[name])
    by_leaf = {r.locator: r.kind for r in records if r.kind not in PLAN.attach}
    assert len(by_leaf) == sum(r.kind not in PLAN.attach for r in records)
    mapping = {**PLAN.containers, **PLAN.node_kinds}
    nodes = [n for n in result.tree.walk() if n is not result.tree.root]
    assert len(nodes) == len(by_leaf)
    for node in nodes:
        assert node.kind == mapping[by_leaf[node.provenance.chain[-1]]]


@pytest.mark.parametrize("name", LOADABLE)
def test_a_perceived_tree_round_trips_through_json(built, name):
    """GC48: both locators restore from the tree's dict; the JSON is a fixed point."""
    _, result = _tree_of(built[name])
    once = result.tree.to_json()
    again = Tree.from_json(once)
    assert again.to_json() == once
    assert again.root.provenance.chain[0] == result.tree.root.provenance.chain[0]


@pytest.mark.parametrize("value", [1.0, 0, 0.0, -0.1, 1.5, "0.8", True])
def test_a_mark_confidence_no_inferred_node_may_hold_is_refused(built, tmp_path, value):
    """GC48 P8 (model.py:701-715): strictly between 0 and 1, a number, not a bool."""
    assert _mark_refusal(built, tmp_path, lambda marks: marks[0].update(confidence=value)) == (
        "perception-schema-unsupported", {"input": "marks", "page": 1, "field": "confidence", "declared": value})


# --- the perception tree source and tree.meta.perception (draft §3.10; INTERFACES GC49) --------

PERCEPTION_SOURCE = analyzer_contract.TREE_ABSTENTION_SOURCES["saqqara.perception"]


def _abstained(path) -> list:
    return PERCEPTION_SOURCE(_tree_of(path)[1].tree.to_dict())


def _with_entry(role: str, change):
    def edit(manifest):
        change(next(a for a in manifest["artefacts"] if a["role"] == role))
    return edit


def _two_pages(tmp_path, **statuses):
    doc = F.docling_doc([F.A4, F.A4], texts=[{"label": "text", "orig": "Page one", "bbox": FIRST}])
    return F.write_perceived_set(tmp_path / "two_pages", doc, artefact_status=statuses)


def test_the_source_is_registered_under_its_owner_beside_the_text_layer():
    """FREEZE_S2 :43-44 (option (i)): the key names the function's owner."""
    assert list(analyzer_contract.TREE_ABSTENTION_SOURCES) == ["saqqara.text_layer", "saqqara.perception"]


def test_marks_not_run_is_one_record_per_document_under_page_marks(built):
    """K10.13 (A5, D10; GC49 T2): S1's cause in the signals, counted once per page; no refusal,
    `marks_sha256` "", the reader's records as they are."""
    records, result = _tree_of(built["docling_marks_failed"])
    assert records and records[0].conversion.marks_sha256 == ""
    assert result.tree.meta["perception"]["marks"] == {"status": "failed", "reason": "invalid-output"}
    assert PERCEPTION_SOURCE(result.tree.to_dict()) == [{
        "analyzer": "saqqara.page_marks", "locator": {"artefact": "marks/1"}, "reason": "marks-not-run",
        "signals": {"status": "failed", "reason": "invalid-output"}, "count": 1}]


def test_marks_not_run_counts_every_page_and_names_a_pass_never_run(tmp_path):
    [record] = _abstained(_two_pages(tmp_path, marks={"status": "not-run", "reason": "disabled"}))
    assert (record["count"], record["signals"]) == (2, {"status": "not-run", "reason": "disabled"})


def test_written_marks_give_no_record(built):
    for name in ("docling_minimal", "docling_full_set", "docling_every_label"):
        assert all(r["reason"] != "marks-not-run" for r in _abstained(built[name]))


def test_orientation_unresolved_is_one_record_per_failed_region_with_its_items(built):
    """K10.13 (draft :475; GC49 T3, QS10): the region's entry without `region` and `status`, and
    the {`self_ref`, `part`} of each node under it on its page; an `ok` region gives none. The
    whole list: page 1's low `ocr_score` follows its failed region (GC52; GC49 T1's order)."""
    records, result = _tree_of(built["docling_scores"])
    [page] = [r for r in _pages(records) if r.locator.page == 1]
    [failed] = [r for r in page.facts["osd_regions"] if r["status"] == "failed"]
    assert any(r["status"] == "ok" for r in page.facts["osd_regions"])
    items = [{"self_ref": r.locator.self_ref, "part": r.locator.part} for r in records
             if r.facts.get("osd_region") == failed["region"] and r.locator.page == 1]
    assert items
    assert PERCEPTION_SOURCE(result.tree.to_dict()) == [{
        "analyzer": "saqqara.perception", "locator": {"page": 1, "region": failed["region"]},
        "reason": "orientation-unresolved",
        "signals": {**{k: v for k, v in failed.items() if k not in ("region", "status")}, "items": items},
        "count": 1}, {
        "analyzer": "saqqara.perception", "locator": {"page": 1}, "reason": "low-ocr-confidence",
        "signals": {"ocr_score": 0.21}, "count": 1}]


# `low-ocr-confidence` (FREEZE_S2 §7 M6; INTERFACES GC52, v1.0.115): the endpoints of the one
# interval with the fewest misclassified calibration pages under the clear-line label (17 of 123,
# G2_prep/S2_low_ocr_fit `fit.json` 76345155): syn_S05_office_s5 p2 (bad) and syn_S14_office_s14 p2.
_LOW_OCR_BAD, _LOW_OCR_GOOD = 0.9233496998161764, 0.9233746160504204


def test_low_ocr_threshold_is_the_midpoint_of_the_one_best_interval():
    """GC52 (v1.0.115): the midpoint of (bad, good], at full precision; one constant in
    `analyzers/contract.py`, never defined by the reader."""
    threshold = analyzer_contract.LOW_OCR_THRESHOLD
    assert threshold == 0.9233621579332985 == (_LOW_OCR_BAD + _LOW_OCR_GOOD) / 2
    assert _LOW_OCR_BAD < threshold <= _LOW_OCR_GOOD
    assert "LOW_OCR_THRESHOLD =" not in inspect.getsource(DJ)


def test_a_page_below_the_threshold_gets_one_low_ocr_confidence_record_and_a_null_score_none(built):
    """K10.13 (draft :473; GC52, QF5): the page's `confidence.ocr_score` as the reader copied it;
    locator the page, signals the score alone (QL2), count 1."""
    records, result = _tree_of(built["docling_scores"])
    assert {p.locator.page: p.facts["confidence"]["ocr_score"] for p in _pages(records)} == {1: 0.21, 2: None}
    assert [r for r in PERCEPTION_SOURCE(result.tree.to_dict()) if r["reason"] == "low-ocr-confidence"] == [{
        "analyzer": "saqqara.perception", "locator": {"page": 1}, "reason": "low-ocr-confidence",
        "signals": {"ocr_score": 0.21}, "count": 1}]


@pytest.mark.parametrize(("score", "flagged"), [
    (0.21, True), (_LOW_OCR_BAD, True), (math.nextafter(analyzer_contract.LOW_OCR_THRESHOLD, 0.0), True),
    (0, True), (analyzer_contract.LOW_OCR_THRESHOLD, False), (_LOW_OCR_GOOD, False), (0.95, False),
    (1.0, False), (None, False), (False, False), (True, False), (float("-inf"), False), ("0.5", False)])
def test_low_ocr_confidence_fires_only_on_a_finite_number_strictly_below_the_threshold(built, score, flagged):
    """GC52 (rule `ocr_score < t`), QL1: a finite number that is not a bool; anything else gives none."""
    tree = _tree_of(built["docling_scores"])[1].tree.to_dict()
    pages = [n for n in tree["root"]["children"] if n["kind"] == "page"]
    for page in pages:
        page["facts"]["confidence"]["ocr_score"] = None
    pages[-1]["facts"]["confidence"]["ocr_score"] = score
    number = pages[-1]["provenance"]["chain"][-1]["page"]
    low = [r for r in PERCEPTION_SOURCE(tree) if r["reason"] == "low-ocr-confidence"]
    assert low == ([{"analyzer": "saqqara.perception", "locator": {"page": number}, "reason": "low-ocr-confidence",
                     "signals": {"ocr_score": score}, "count": 1}] if flagged else [])


def test_table_structure_uncertain_for_no_cell_an_uncovered_or_an_overcovered_position(built):
    """GC49 T4, QS8: `n_cells` 0, `uncovered` > 0 or `overcovered` > 0; `table_score` not read."""
    records, result = _tree_of(built["docling_tables"])
    tables = [r for r in records if r.kind == "table"]
    expected = [{"analyzer": "saqqara.perception",
                 "locator": {"page": t.locator.page, "self_ref": t.locator.self_ref},
                 "reason": "table-structure-uncertain",
                 "signals": {k: t.facts[k] for k in ("num_rows", "num_cols", "n_cells", "uncovered", "overcovered")},
                 "count": 1}
                for t in tables if t.facts["n_cells"] == 0 or t.facts["uncovered"] or t.facts["overcovered"]]
    assert any(t.facts["overcovered"] and not t.facts["uncovered"] and t.facts["n_cells"] for t in tables)
    assert 0 < len(expected) < len(tables)
    assert PERCEPTION_SOURCE(result.tree.to_dict()) == expected


def test_the_records_go_by_page_regions_then_tables_then_marks_not_run(built):
    """GC49 T1: the order, on one tree carrying all four reasons; a page's low `ocr_score` follows
    its failed regions (GC52)."""
    tree = _tree_of(built["docling_tables"])[1].tree.to_dict()
    page = next(n for n in tree["root"]["children"] if n["kind"] == "page")
    page["facts"]["osd_regions"] = [{"region": 0, "box": [0.0, 10.0, 10.0, 0.0], "status": "failed"}]
    assert page["facts"]["confidence"]["ocr_score"] >= analyzer_contract.LOW_OCR_THRESHOLD
    page["facts"]["confidence"]["ocr_score"] = 0.5
    tree["meta"]["perception"]["marks"] = {"status": "failed", "reason": "library-error"}
    reasons = [r["reason"] for r in PERCEPTION_SOURCE(tree)]
    assert reasons[:2] == ["orientation-unresolved", "low-ocr-confidence"] and reasons[-1] == "marks-not-run"
    assert set(reasons[2:-1]) == {"table-structure-uncertain"} and len(reasons) > 4


@pytest.mark.parametrize(("fixture", "suffix"), [
    ("mixed_workbook", ".xlsx"), ("docx_two_tier", ".docx"), ("pdf_ink_no_text", ".pdf"),
    ("slide_deck", ".pptx"), ("markdown_document", ".md")])
def test_a_native_tree_gets_nothing_from_the_perception_source(tmp_path, fixture, suffix):
    """K10.27 (GC49 T1): no `meta.perception`, no record; the register's other sources unchanged."""
    import generators as G
    from ragix_kernels.saqqara.adapters import adapter_for, read_path
    path = G.FIXTURES[fixture](tmp_path / f"{fixture}{suffix}")
    adapter = adapter_for(path)
    tree = build_tree(read_path(path), str(path), adapter.format, adapter.format, adapter.version).tree.to_dict()
    assert PERCEPTION_SOURCE(tree) == []
    assert analyzer_contract.tree_abstention_records(tree) == \
        analyzer_contract.TREE_ABSTENTION_SOURCES["saqqara.text_layer"](tree)


def test_the_register_lists_each_record_with_its_path(built):
    """The kernel's register (`saqqara_run.py:212-237`) stores the record, never the key."""
    from ragix_kernels.saqqara.kernels.saqqara_run import SaqqaraKernel
    tree = _tree_of(built["docling_marks_failed"])[1].tree.to_dict()
    register = SaqqaraKernel._abstentions([{"path": "scan.pdf", "tree": tree, "traces": {}}])
    assert register == [{"path": "scan.pdf", **r} for r in PERCEPTION_SOURCE(tree)]
    assert [r["analyzer"] for r in register] == ["saqqara.page_marks"]


def test_the_meta_record_is_last_and_carries_the_marks_status_and_the_second_readings_engine(built):
    """GC49 T6: `marks` from S1's entry (`reason` None when written); `reading2` from the reading2/1
    sidecar's top level (the correction to draft :490)."""
    path = built["docling_full_set"]
    records, result = _tree_of(path)
    meta, sidecar = records[-1], _sidecar(path, "reading2")
    assert (meta.kind, meta.locator) == ("perception_meta", DocumentLocator())
    assert [r.kind for r in records].count("perception_meta") == 1
    assert meta.facts == {"marks": {"status": "written", "reason": None},
                          "reading2": {"engine": sidecar["engine"], "engine_version": sidecar["engine_version"],
                                       "raster_dpi": sidecar["raster"]["raster_dpi"], "psm": sidecar["psm"],
                                       "langs": sidecar["langs"]}}
    assert result.tree.meta["perception"] == {**records[0].conversion.to_dict(), **meta.facts}


def test_meta_perception_has_no_reading2_when_reading2_is_not_written(tmp_path):
    """GC49 QS11 (GC45 Q1): absent, not None; the bridge's `reading2_sha256` "" says so too."""
    records, result = _tree_of(_two_pages(tmp_path, reading2={"status": "failed", "reason": "library-error"}))
    assert records[-1].facts == {"marks": {"status": "written", "reason": None}}
    assert "reading2" not in result.tree.meta["perception"] and records[0].conversion.reading2_sha256 == ""


@pytest.mark.parametrize("role", ["marks", "reading2"])
def test_a_manifest_without_a_sidecars_entry_is_refused(built, tmp_path, role):
    """GC49 QS12: S1 lists both in every manifest it does not refuse (runner.py:567-576, :591-592)."""
    def drop(manifest):
        manifest["artefacts"] = [a for a in manifest["artefacts"] if a["role"] != role]
    assert _refusal(_changed(built, "docling_minimal", tmp_path, drop)) == (
        "perception-schema-unsupported", {"input": "manifest", "field": f"artefacts[role={role}]"})


@pytest.mark.parametrize(("role", "entry", "field", "declared"), [
    ("marks", {"status": "skipped"}, "status", "skipped"),
    ("marks", {"status": None}, "status", None),
    ("marks", {"status": "failed", "reason": "disabled"}, "reason", "disabled"),
    ("marks", {"status": "not-run"}, "reason", None),
    ("reading2", {"status": "not-run", "reason": "invalid-output"}, "reason", "invalid-output"),
    ("reading2", {"status": "written", "reason": "library-error"}, "reason", "library-error")])
def test_a_sidecar_entry_outside_f9_is_refused(built, tmp_path, role, entry, field, declared):
    """GC49 T7: F9's three statuses, each with its reasons; a written entry has none."""
    def change(found):
        if entry["status"] != "written":
            for name in ("sha256", "bytes", "schema"):
                found.pop(name, None)
        found.update(entry)
    assert _refusal(_changed(built, "docling_minimal", tmp_path, _with_entry(role, change))) == (
        "perception-schema-unsupported",
        {"input": "manifest", "field": f"artefacts[role={role}].{field}", "declared": declared})


@pytest.mark.parametrize(("field", "value"), [
    ("engine", ""), ("engine", 5), ("engine_version", ""), ("psm", True), ("psm", -1), ("psm", "1"),
    ("langs", []), ("langs", [""]), ("langs", "fra+eng"), ("raster", None), ("raster.raster_dpi", 0),
    ("raster.raster_dpi", "300"), ("raster.raster_dpi", 300.0)])
def test_a_second_reading_whose_engine_values_meta_cannot_carry_is_refused(built, tmp_path, field, value):
    """GC49 T7: what `tree.meta.perception.reading2` carries, checked at load."""
    def change(sidecar):
        if field == "raster.raster_dpi":
            sidecar["raster"]["raster_dpi"] = value
        else:
            sidecar[field] = value
    path = _with_sidecar(_copy(built, "docling_minimal", tmp_path), "reading2", change)
    assert _refusal(path) == ("perception-schema-unsupported", {"input": "reading2", "field": field, "declared": value})

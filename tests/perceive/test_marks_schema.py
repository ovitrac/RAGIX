"""Tests of marks/1: canonical bytes, identities, header, validator, fail-closed writer (WP-SCAN S3).

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

Standard library and pytest only: no raster, no OpenCV, no Tesseract. The reference is the canonical
marks/1 example of GC10 (S3 draft v0.6 §2): rebuilt here through the library, it must give the
recorded bytes, `options_sha256` and `mark_id`. Every hash that stands for bytes not produced here is
the SHA-256 of an ASCII label beginning "synthetic:", as in the example's generator.
"""

from __future__ import annotations

import copy
import hashlib
import math
import subprocess
import sys
from pathlib import Path

import pytest

from ragix_kernels.perceive import raster
from ragix_kernels.perceive.marks import (
    MarksSchemaError,
    canonical_bytes,
    default_limits,
    default_options,
    detector_versions,
    document_status,
    dumps,
    header,
    mark_id,
    mark_order,
    options_sha256,
    quantise_pt,
    undecided_order,
    validate,
)
from ragix_kernels.perceive.marks import schema as S

# The GC10 example (INTERFACES v1.0.16; S3 draft v0.6 §2), regenerated for the angle guard (GC41 (6);
# v0.7.2 §2.3): `orientation.word_order_guard` true and the frame's three word-order keys
# (`G2_prep/S3_marks_example_gc41/`). Before it: b5aad4cf…, 4570 bytes, options 1a681bb0…; mark_id unchanged.
EXAMPLE_SHA256 = "fc043f7356fb2fd7265604041c2940c2ee4ad8b141bf282264da58793198d556"
EXAMPLE_SIZE = 4678
EXAMPLE_OPTIONS_SHA256 = "bcafe3af7b3ee827551637bc800e52ee802792eab2bee7c522a4292be74c087d"
EXAMPLE_MARK_ID = "a0c48cc8b5d444fe45f360ed05e95e8e7a649142273138e700928258127a45bc"


def synthetic(label: str) -> str:
    return hashlib.sha256(("synthetic:" + label).encode("ascii")).hexdigest()


# S1's display-rgb record for the example page: the eight header keys, plus the per-page keys
# that `raster_header` drops.
RECORD = {"role": "display-rgb", "renderer": "pypdfium2", "renderer_version": "5.15.2",
          "pdfium": "159.0.8149.0@sourcebuild-toolchained", "raster_dpi": 300, "mode": "RGB",
          "frame": "display", "crop": "cropbox", "width_px": 2481, "height_px": 3508,
          "pixel_sha256": synthetic("display-rgb/page-1")}
DEPENDENCIES = {"opencv": "4.14.0", "numpy": "2.5.5", "tesseract": "5.3.4",
                "tessdata": {"eng": synthetic("tessdata/eng.traineddata")}}
W_PT, H_PT = 595.28, 841.89
SKEW = 0.8


def oriented(cx: float, cy: float, length: float, height: float, angle: float):
    """Polygon (TL, TR, BR, BL of the mark's own frame, clockwise on the page) and its envelope."""
    t = math.radians(angle)
    d, n = (math.cos(t), -math.sin(t)), (math.sin(t), math.cos(t))
    a, b = length / 2, height / 2
    poly = [[quantise_pt(cx + u * d[0] + v * n[0]), quantise_pt(cy + u * d[1] + v * n[1])]
            for u, v in ((-a, -b), (a, -b), (a, b), (-a, b))]
    return poly, [min(p[0] for p in poly), min(p[1] for p in poly), max(p[0] for p in poly), max(p[1] for p in poly)]


def zero_examined() -> dict:
    return {k: {"candidates": 0, "typed": 0, "undecided": 0, "dropped": {}} for k in S.EXAMINED_DETECTORS}


def frame(**overrides) -> dict:
    out = {"origin": "top-left", "unit": "pt", "width_pt": W_PT, "height_pt": H_PT,
           "width_px": RECORD["width_px"], "height_px": RECORD["height_px"], "raster_dpi": 300,
           "pixel_sha256": RECORD["pixel_sha256"], "rotation_applied": 0, "content_rotation": 0,
           "content_rotation_conf": 17.32, "content_rotation_source": "orientation/1", "skew_deg": SKEW,
           "word_order_rotation": 0, "word_order_source": "reading2/1", "word_order_check": "agree"}
    out.update(overrides)
    return out


def example_doc() -> dict:
    """The GC10 example, built through the library."""
    hdr = header(RECORD, dependencies=DEPENDENCIES)
    poly, bbox = oriented(400.0, 250.0, 160.0, 48.0, 25.0)
    version = hdr["detectors"]["stamp"]
    delta = (25.0 - SKEW) % 90.0
    mark = {
        "mark_id": mark_id(RECORD["pixel_sha256"], 1, "stamp", poly, "stamp", version),
        "kind": "stamp", "bbox": bbox, "polygon": poly, "angle_deg": 25.0, "layer": "colour",
        "colour": {"mean_rgb": [196.4, 52.1, 48.7], "mean_lab": [44.9, 56.34, 36.55], "chroma": 67.15},
        "contrast_dL": 52.65, "extent": round(160.0 / math.hypot(W_PT, H_PT), 4), "bordered": True,
        "text": "VALIDÉ", "text_source": "layer-crop", "text_engine": "tesseract", "text_conf": 71.5,
        "detector": "stamp", "detector_version": version, "rule": "ST2-colour-border-segments",
        "confidence": hdr["options"]["stamp"]["confidence"]["ST2-colour-border-segments"],
        "signals": {"region_area_px": 61234, "fill": 0.214, "border_segments": 4,
                    "pairs": {"parallel": 2, "perpendicular": 4},
                    "axis_deviation_deg": round(min(delta, 90.0 - delta), 2),
                    "fragments": 1, "read_flip_180": False, "read_alnum": 6,
                    "thresholds": {"min_segments": 2, "non_axis_deg": 8.0}},
    }
    examined = zero_examined()
    examined["stamp"] = {"candidates": 3, "typed": 1, "undecided": 0, "dropped": {"below-min-area": 2}}
    page = {"page": 1, "frame": frame(), "marks": [mark], "undecided": [], "examined": examined, "refusals": []}
    return {"schema": "marks/1", "source_sha256": synthetic("source/example.pdf"), **hdr,
            "pages": [page], "status": "MARKS"}


# ------------------------------------------------------------------ builders for the other kinds

GREY = {"mean_rgb": [30.0, 30.0, 30.0], "mean_lab": [12.5, 0.0, 0.0], "chroma": 0.0}
NO_TEXT = {"text": None, "text_source": None, "text_engine": None, "text_conf": None}
KIND_SPECS = {
    # kind: (rule, centre, length, height, layer, bordered, text, own fields)
    "checkbox": ("C1-inner-fill", (100.0, 600.0), 12.0, 12.0, "dark", True, NO_TEXT,
                 {"state": "selected", "fill_inner": 0.42, "fill_box": 0.18}),
    "strike_through": ("L2-ink-above-and-below", (180.0, 700.0), 200.0, 1.2, "dark", None, NO_TEXT,
                       {"segment": [80.0, 700.0, 280.0, 700.0], "ink_above": 0.55, "ink_below": 0.61}),
    "redaction_box": ("R3", (300.0, 500.0), 120.0, 14.0, "dark", None, NO_TEXT,
                      {"solidity_oriented": 0.98, "knockout_holes": 0}),
    "signature_zone": ("SG1-colour-stroke", (450.0, 760.0), 110.0, 30.0, "colour", None, NO_TEXT, {}),
    "page_counter": ("P1-labelled", (297.6, 820.0), 40.0, 9.0, "dark", None,
                     {"text": "Page 1/3", "text_source": "band", "text_engine": "tesseract", "text_conf": 88.0},
                     {"n": 1, "N": 3, "pattern": "Page {n}/{N}", "band": "foot", "raw": "Page 1/3"}),
}


def add_mark(doc: dict, kind: str) -> dict:
    """Add a valid mark of `kind` to page 1, keeping order, counts and status right."""
    rule, (cx, cy), length, height, layer, bordered, text, own = KIND_SPECS[kind]
    page, detector = doc["pages"][0], S.KIND_DETECTOR[kind]
    version = doc["detectors"][detector]
    poly, bbox = oriented(cx, cy, length, height, 0.0)
    mark = {"mark_id": mark_id(page["frame"]["pixel_sha256"], page["page"], kind, poly, detector, version),
            "kind": kind, "bbox": bbox, "polygon": poly, "angle_deg": 0.0, "layer": layer,
            "colour": dict(GREY), "contrast_dL": 70.0, "extent": round(length / math.hypot(W_PT, H_PT), 4),
            "bordered": bordered, **copy.deepcopy(text), "detector": detector, "detector_version": version,
            "rule": rule, "confidence": doc["options"][detector]["confidence"][rule], "signals": {},
            **copy.deepcopy(own)}
    page["marks"] = sorted(page["marks"] + [mark], key=mark_order)
    page["examined"][detector]["typed"] += 1
    page["examined"][detector]["candidates"] += 1
    doc["status"] = document_status(doc["pages"])
    return mark


def every_kind_doc() -> dict:
    doc = example_doc()
    for kind in KIND_SPECS:
        add_mark(doc, kind)
    return doc


def undecided_entry(doc: dict, reason="checkbox-state-undecided", detector="checkbox", cx=140.0) -> dict:
    poly, bbox = oriented(cx, 600.0, 12.0, 12.0, 0.0)
    return {"kind": None, "reason": reason, "detector": detector, "detector_version": doc["detectors"][detector],
            "bbox": bbox, "polygon": poly, "layer": "dark", "signals": {"fill_inner": 0.06, "fill_box": 0.05}}


def add_undecided(doc: dict, entry: dict) -> None:
    page = doc["pages"][0]
    page["undecided"] = sorted(page["undecided"] + [entry], key=undecided_order)
    page["examined"][entry["detector"]]["undecided"] += 1
    page["examined"][entry["detector"]]["candidates"] += 1


def find(doc: dict, kind: str) -> dict:
    return next(m for m in doc["pages"][0]["marks"] if m["kind"] == kind)


def rehash(doc: dict) -> None:
    doc["options_sha256"] = options_sha256(doc)


# ------------------------------------------------------------------------- the GC10 reference

def test_example_rebuilt_byte_for_byte():
    data = dumps(example_doc())
    assert hashlib.sha256(data).hexdigest() == EXAMPLE_SHA256
    assert len(data) == EXAMPLE_SIZE
    assert not data.endswith(b"\n")


def test_example_identities():
    doc = example_doc()
    assert doc["options_sha256"] == EXAMPLE_OPTIONS_SHA256
    assert doc["pages"][0]["marks"][0]["mark_id"] == EXAMPLE_MARK_ID


def test_two_builds_are_byte_identical():
    """P-S3.1 at the writer: same inputs, same bytes, same mark_id."""
    assert dumps(example_doc()) == dumps(example_doc())
    assert dumps(every_kind_doc()) == dumps(every_kind_doc())


def test_header_takes_s1_raster_header():
    hdr = header(RECORD, dependencies=DEPENDENCIES)
    assert S.raster_header is raster.raster_header  # imported, never re-implemented (F5)
    assert hdr["raster"] == raster.raster_header(RECORD)
    assert tuple(sorted(hdr["raster"])) == tuple(sorted(raster.HEADER_KEYS))
    assert not {"width_px", "height_px", "pixel_sha256"} & set(hdr["raster"])
    assert set(hdr) == set(S.HASHED_KEYS) | {"options_sha256"}


def test_header_shares_nothing_with_its_inputs():
    deps = copy.deepcopy(DEPENDENCIES)
    hdr = header(RECORD, dependencies=deps)
    deps["tessdata"]["eng"] = "0" * 64
    hdr["options"]["stamp"]["confidence"]["ST2-colour-border-segments"] = 0.1
    assert hdr["dependencies"]["tessdata"]["eng"] == DEPENDENCIES["tessdata"]["eng"]
    assert default_options()["stamp"]["confidence"]["ST2-colour-border-segments"] == 0.9


def test_defaults_are_fresh_copies():
    a, b = default_options(), default_options()
    a["ink"]["paper"]["scale"] = 9.0
    assert b["ink"]["paper"]["scale"] == 0.25
    assert default_limits() == {"max_pixels_per_page": 89478485, "max_components_per_page": 100000}
    assert set(detector_versions()) == {"layers", "stamp", "checkbox", "line", "redaction", "signature", "counter"}


def test_canonical_bytes_form():
    assert canonical_bytes({"b": 1, "a": "É"}) == '{"a":"É","b":1}'.encode("utf-8")
    with pytest.raises(ValueError):
        canonical_bytes({"x": float("nan")})


def test_options_hash_covers_five_fields():
    doc = example_doc()
    assert options_sha256(doc) == hashlib.sha256(canonical_bytes(
        {k: doc[k] for k in ("dependencies", "detectors", "limits", "options", "raster")})).hexdigest()
    for key in ("dependencies", "detectors", "limits", "options", "raster"):
        changed = copy.deepcopy(doc)
        changed[key] = {"changed": True}
        assert options_sha256(changed) != options_sha256(doc), key


def test_quantise_never_gives_negative_zero():
    assert math.copysign(1.0, quantise_pt(-0.004)) == 1.0
    assert quantise_pt(12.345678) == 12.35


# --------------------------------------------------------------------------- valid documents

def test_example_is_valid():
    assert validate(example_doc()) == []


def test_every_kind_is_valid_with_exactly_its_fields():
    doc = every_kind_doc()
    assert validate(doc) == []
    marks = doc["pages"][0]["marks"]
    assert sorted(m["kind"] for m in marks) == sorted(S.KINDS)
    for m in marks:
        assert len(m) == 19 + len(S.KIND_FIELDS[m["kind"]]), m["kind"]


def test_page_counter_N_may_be_null():
    doc = every_kind_doc()
    find(doc, "page_counter")["N"] = None
    assert validate(doc) == []


def test_undecided_entry_is_valid():
    doc = example_doc()
    add_undecided(doc, undecided_entry(doc))
    add_undecided(doc, undecided_entry(doc, "mark-kind-undecided", "signature", cx=500.0))
    assert validate(doc) == []
    assert len(doc["pages"][0]["undecided"][0]) == 8


def test_refused_page_is_valid_and_status_refused():
    """P-S3.23: a refused page is listed, and the document cannot be NO_MARKS_FOUND."""
    doc = example_doc()
    doc["pages"][0] = {"page": 1, "frame": frame(width_px=10000, height_px=10000), "marks": [], "undecided": [],
                       "examined": zero_examined(),
                       "refusals": [{"reason": "raster-over-limit", "signals": {"pixels": 100000000}}]}
    doc["status"] = "REFUSED"
    assert validate(doc) == []
    doc["status"] = "NO_MARKS_FOUND"
    assert any("the pages give 'REFUSED'" in problem for problem in validate(doc))


def test_rotation_unresolved_page_is_valid():
    doc = example_doc()
    page = doc["pages"][0]
    page["frame"].update(content_rotation=None, content_rotation_conf=None, word_order_check=None)
    page["refusals"] = [{"reason": "content-rotation-unresolved", "signals": {"orientation_status": "failed"}}]
    page["marks"][0].update(text=None, text_source=None, text_engine=None, text_conf=None)
    assert validate(doc) == []


GUARD_SIGNALS = {"orientation_status": "ok", "orientation_rotation": 0, "orientation_conf": 17.32,
                 "word_order_rotation": 180}


def withheld_doc() -> dict:
    """The example page with orientation/1 ok at 0 and reading2/1's words at 180: the guard (on by
    default) withholds the angle, so the page is refused `content-rotation-unresolved` (d3)."""
    doc = example_doc()
    page = doc["pages"][0]
    page["frame"].update(content_rotation=None, word_order_rotation=180, word_order_check="disagree")
    page["refusals"] = [{"reason": "content-rotation-unresolved", "signals": dict(GUARD_SIGNALS)}]
    page["marks"][0].update(text=None, text_source=None, text_engine=None, text_conf=None)
    return doc


def test_guard_withholds_a_disagreeing_angle():
    """GC41 (6), v0.7.2 §2.3: `disagree` with the guard on keeps no angle; S1's confidence stays."""
    doc = withheld_doc()
    assert validate(doc) == []
    assert _page(doc)["frame"]["content_rotation_conf"] == 17.32


def test_guard_off_records_the_check_and_keeps_the_angle():
    doc = example_doc()
    doc["options"]["orientation"]["word_order_guard"] = False
    rehash(doc)
    _page(doc)["frame"].update(word_order_rotation=180, word_order_check="disagree")
    assert validate(doc) == []
    _page(doc)["frame"]["word_order_rotation"] = 0  # a kept angle differs from a disagreeing direction
    assert validate(doc) == ["pages[0].frame.word_order_check: is 'disagree', but content_rotation equals "
                             "word_order_rotation"]


@pytest.mark.parametrize("signals, expected", [
    ({"orientation_status": "ok"}, "missing ['orientation_rotation', 'orientation_conf', 'word_order_rotation']"),
    ({**GUARD_SIGNALS, "word_order_rotation": 90}, "word_order_rotation differs from the frame's"),
])
def test_guard_refusal_names_its_signals(signals, expected):
    doc = withheld_doc()
    _page(doc)["refusals"][0]["signals"] = signals
    problems = validate(doc)
    assert len(problems) == 1 and expected in problems[0], problems


def test_unavailable_check_keeps_the_angle():
    """`unavailable`: no direction measured (reading2/1 absent or no line of two words): acted on."""
    doc = example_doc()
    _page(doc)["frame"].update(word_order_rotation=None, word_order_check="unavailable")
    assert validate(doc) == []


def test_word_order_checks_match_s1s():
    """marks/1's closed values are S1's (`preorient.WORD_ORDER_CHECKS`, null included)."""
    from ragix_kernels.perceive import preorient

    assert S.WORD_ORDER_CHECKS + (None,) == preorient.WORD_ORDER_CHECKS


def test_skew_is_null_on_a_page_without_dark_ink():
    """GC44 (a), (a′): no dark ink at the measuring scale, so `skew_deg` is null; the key stays (GC9)."""
    doc = example_doc()
    _page(doc)["frame"]["skew_deg"] = None
    assert validate(doc) == []
    _page(doc)["frame"].pop("skew_deg")
    assert validate(doc) == ["pages[0].frame: missing field(s) ['skew_deg']"]


def test_document_status_rule():
    marks = {"marks": [{}], "refusals": []}
    refused = {"marks": [], "refusals": [{}]}
    empty = {"marks": [], "refusals": []}
    assert document_status([empty]) == "NO_MARKS_FOUND"
    assert document_status([empty, refused]) == "REFUSED"
    assert document_status([marks, refused]) == "MARKS"


# ------------------------------------------------------------------------ invalid documents


def _set(path_fn, key, value):
    def mutate(doc):
        path_fn(doc)[key] = value
    return mutate


def _del(path_fn, key):
    def mutate(doc):
        del path_fn(doc)[key]
    return mutate


def _stamp(doc):
    return find(doc, "stamp")


def _page(doc):
    return doc["pages"][0]


def _swap_marks(doc):
    marks = _page(doc)["marks"]
    marks[0], marks[1] = marks[1], marks[0]


def _duplicate_stamp(doc):
    _page(doc)["marks"].append(copy.deepcopy(_stamp(doc)))


def _reverse_polygon(doc):
    _stamp(doc)["polygon"].reverse()


def _shift_bbox(doc):
    _stamp(doc)["bbox"][0] += 1.0


def _unrounded_vertex(doc):
    find(doc, "checkbox")["polygon"][0][0] = 94.123


def _signals_bbox(doc):
    _stamp(doc)["signals"]["bbox"] = [1.0, 2.0, 3.0, 4.0]


def _signals_nested_x(doc):
    _stamp(doc)["signals"]["pairs"]["x"] = 3


def _text_on_redaction(doc):
    find(doc, "redaction_box").update(text="XXXX", text_source="layer-crop", text_engine="tesseract", text_conf=90.0)


def _changed_option(doc):
    doc["options"]["stamp"]["merge"]["angle_tol_deg"] = 5.0


def _langs_without_tessdata(doc):
    doc["options"]["ocr"]["langs"] = ["fra", "eng"]
    rehash(doc)


def _raster_role_l(doc):
    doc["raster"].update(role="display-l", mode="L")
    rehash(doc)


def _drop_pdfium(doc):
    del doc["raster"]["pdfium"]


def _examined_off(doc):
    _page(doc)["examined"]["stamp"]["candidates"] += 1


def _drop_outside_list(doc):
    _page(doc)["examined"]["stamp"]["dropped"] = {"too-small": 2}


def _drop_zero(doc):
    _page(doc)["examined"]["stamp"]["dropped"] = {"below-min-area": 0, "on-axis": 2}


def _typed_off(doc):
    _page(doc)["examined"]["stamp"]["typed"] += 1
    _page(doc)["examined"]["stamp"]["candidates"] += 1


def _undecided_with(**fields):
    def mutate(doc):
        entry = undecided_entry(doc)
        entry.update(fields)
        _page(doc)["undecided"].append(entry)
        _page(doc)["examined"]["checkbox"]["undecided"] += 1
        _page(doc)["examined"]["checkbox"]["candidates"] += 1
    return mutate


def _undecided_without_signals(doc):
    entry = undecided_entry(doc)
    del entry["signals"]
    add_undecided(doc, entry)


def _undecided_swapped(doc):
    add_undecided(doc, undecided_entry(doc, cx=140.0))
    add_undecided(doc, undecided_entry(doc, cx=170.0))
    undecided = _page(doc)["undecided"]
    undecided[0], undecided[1] = undecided[1], undecided[0]


def _refusal(reason, **frame_fields):
    def mutate(doc):
        _page(doc)["refusals"] = [{"reason": reason, "signals": {}}]
        _page(doc)["frame"].update(frame_fields)
    return mutate


def _guard_option(value):
    """Set (or, with None, remove) `orientation.word_order_guard`, keeping `options_sha256` right."""
    def mutate(doc):
        if value is None:
            del doc["options"]["orientation"]["word_order_guard"]
        else:
            doc["options"]["orientation"]["word_order_guard"] = value
        rehash(doc)
    return mutate


def _pages_descending(doc):
    second = copy.deepcopy(_page(doc))
    second["page"] = 2
    for m in second["marks"]:
        m["mark_id"] = mark_id(second["frame"]["pixel_sha256"], 2, m["kind"], m["polygon"],
                               m["detector"], m["detector_version"])
    doc["pages"] = [second, _page(doc)]


INVALID = [
    ("schema", _set(lambda d: d, "schema", "marks/2"), "must be 'marks/1'"),
    ("missing common field", _del(_stamp, "layer"), "missing field(s) ['layer']"),
    ("foreign field", _set(_stamp, "state", "selected"), "foreign field(s) ['state']"),
    ("kind field missing", _del(lambda d: find(d, "checkbox"), "fill_box"), "missing field(s) ['fill_box']"),
    ("null outside the nullable set", _set(_stamp, "angle_deg", None), "angle_deg: is null"),
    ("text fields partly null", _set(_stamp, "text_conf", None), "the four text fields are null together"),
    ("text on a redaction box", _text_on_redaction, "carries no text"),
    ("counter text not from the band", _set(lambda d: find(d, "page_counter"), "text_source", "layer-crop"),
     "text_source"),
    ("layer vocabulary", _set(_stamp, "layer", "red"), "layer: 'red' is not one of"),
    ("state vocabulary", _set(lambda d: find(d, "checkbox"), "state", "ticked"), "state: 'ticked' is not one of"),
    ("band vocabulary", _set(lambda d: find(d, "page_counter"), "band", "middle"), "band: 'middle' is not one of"),
    ("counter page 0", _set(lambda d: find(d, "page_counter"), "n", 0), ".n: 0 is below 1"),
    ("counter total 0", _set(lambda d: find(d, "page_counter"), "N", 0), ".N: 0 is below 1"),
    ("colour keys", lambda d: _stamp(d)["colour"].update(hex="#c43430"), "foreign field(s) ['hex']"),
    ("chroma off hypot(a, b)", lambda d: _stamp(d)["colour"].update(chroma=10.0), "is not hypot(a*, b*)"),
    ("rule not declared", _set(_stamp, "rule", "ST9-made-up"), "is not declared in options.stamp.confidence"),
    ("confidence not the declared one", _set(_stamp, "confidence", 0.91), "is not the declared 0.9"),
    ("detector not the kind's", _set(lambda d: find(d, "checkbox"), "detector", "stamp"), "is typed by 'checkbox'"),
    ("detector version", _set(_stamp, "detector_version", "9.9.9"), "is not detectors.stamp"),
    ("signals with a box", _signals_bbox, "signals carry no coordinates"),
    ("signals with a nested coordinate", _signals_nested_x, "signals.pairs.x: signals carry no coordinates"),
    ("mark_id not recomputed", _set(_stamp, "mark_id", "0" * 64), "is not the recomputed"),
    ("bbox not the envelope", _shift_bbox, "is not the envelope of the polygon"),
    ("polygon counter-clockwise", _reverse_polygon, "is not clockwise on the page"),
    ("vertex off the 0.01 pt grid", _unrounded_vertex, "is not rounded to 2 decimals"),
    ("int where a float is declared", _set(_stamp, "angle_deg", 25), "must be a finite float"),
    ("negative zero", _set(lambda d: find(d, "checkbox"), "angle_deg", -0.0), "is -0.0"),
    ("angle out of (-90, 90]", _set(lambda d: find(d, "checkbox"), "angle_deg", -90.0), "is below the range"),
    ("extent not 4 decimals", _set(_stamp, "extent", 0.12345), "is not rounded to 4 decimals"),
    ("segment shape", _set(lambda d: find(d, "strike_through"), "segment", [1.0, 2.0, 3.0]),
     "must be a list of 4 floats"),
    ("options changed after hashing", _changed_option, "is not the hash of the five hashed fields"),
    ("options empty", _set(lambda d: d, "options", {}), "never {}"),
    ("raster without pdfium", _drop_pdfium, "missing field(s) ['pdfium']"),
    ("raster not display-rgb", _raster_role_l, "must be the display-rgb raster"),
    ("tessdata against ocr.langs", _langs_without_tessdata, "differ from options.ocr.langs"),
    ("examined identity", _examined_off, "candidates != typed + undecided + dropped"),
    ("drop reason outside the closed list", _drop_outside_list, "is not in the closed drop list of stamp"),
    ("drop count zero", _drop_zero, "is below 1"),
    ("typed against marks listed", _typed_off, "differs from the 1 mark(s) listed"),
    ("examined without a detector", _del(lambda d: _page(d)["examined"], "counter"), "missing field(s) ['counter']"),
    ("marks out of order", _swap_marks, "must be ordered by (kind, top, left, mark_id)"),
    ("mark listed twice", _duplicate_stamp, "appears twice in the document"),
    ("undecided kind not null", _undecided_with(kind="checkbox"), "is always null"),
    ("undecided page-level reason", _undecided_with(reason="raster-over-limit"), "reason: 'raster-over-limit' is not one of"),
    ("undecided reason from another detector", _undecided_with(reason="mark-kind-undecided"),
     "'mark-kind-undecided' comes from ['stamp', 'signature']"),
    ("undecided foreign field", _undecided_with(rule="C1-inner-fill"), "foreign field(s) ['rule']"),
    ("undecided without signals", _undecided_without_signals, "missing field(s) ['signals']"),
    ("undecided out of order", _undecided_swapped, "must be ordered by (detector, reason, top, left, polygon)"),
    ("refusal reason outside the list", _refusal("too-dark"), "reason: 'too-dark' is not one of"),
    ("not-looked page with marks", _refusal("component-limit"), "holds no mark and no undecided entry"),
    ("raster-over-limit on a small raster", _refusal("raster-over-limit"),
     "raster-over-limit must be listed exactly when"),
    ("counter under unresolved rotation", _refusal("content-rotation-unresolved", content_rotation=None),
     "no page_counter is typed under content-rotation-unresolved"),
    ("rotation kept under unresolved", _refusal("content-rotation-unresolved"),
     "content_rotation: must be null under content-rotation-unresolved"),
    ("null rotation without its reason", lambda d: _page(d)["frame"].update(content_rotation=None),
     "does not list content-rotation-unresolved"),
    ("skew off the step", lambda d: _page(d)["frame"].update(skew_deg=0.85), "is not a multiple of skew.step_deg"),
    ("skew out of range", lambda d: _page(d)["frame"].update(skew_deg=3.5), "is above the range"),
    ("frame raster_dpi", lambda d: _page(d)["frame"].update(raster_dpi=200), "is not raster.raster_dpi"),
    ("frame origin", lambda d: _page(d)["frame"].update(origin="bottom-left"), "top-left origin"),
    # the word-order check (GC41 (6); v1.0.67; v0.7.2 §2.3)
    ("word-order key missing", _del(lambda d: _page(d)["frame"], "word_order_check"),
     "missing field(s) ['word_order_check']"),
    ("word-order source", lambda d: _page(d)["frame"].update(word_order_source="reading1"), "must be 'reading2/1'"),
    ("word-order check value", lambda d: _page(d)["frame"].update(word_order_check="maybe"),
     "word_order_check: 'maybe' is not one of"),
    ("word-order direction", lambda d: _page(d)["frame"].update(word_order_rotation=45),
     "word_order_rotation: 45 is not one of"),
    ("unavailable with a direction", lambda d: _page(d)["frame"].update(word_order_check="unavailable"),
     "is 'unavailable', but word_order_rotation is not null"),
    ("agree without a direction", lambda d: _page(d)["frame"].update(word_order_rotation=None),
     "is 'agree', but word_order_rotation is null"),
    ("null check with a kept angle", lambda d: _page(d)["frame"].update(word_order_check=None),
     "is null (orientation/1 not ok), but content_rotation is kept"),
    ("agree with another angle", lambda d: _page(d)["frame"].update(word_order_rotation=90),
     "is 'agree', but content_rotation differs from word_order_rotation"),
    ("disagree with the same angle", lambda d: _page(d)["frame"].update(word_order_check="disagree"),
     "is 'disagree', but content_rotation equals word_order_rotation"),
    ("guard keeps a disagreeing angle",
     lambda d: _page(d)["frame"].update(word_order_rotation=180, word_order_check="disagree"),
     "must be null: the word-order check disagrees and orientation.word_order_guard is on"),
    ("guard option missing", _guard_option(None), "must declare orientation.min_conf, orientation.word_order_guard"),
    ("guard option not a boolean", _guard_option("yes"), "word_order_guard: must be a boolean"),
    ("status against the pages", _set(lambda d: d, "status", "NO_MARKS_FOUND"), "the pages give 'MARKS'"),
    ("tuple is not plain JSON", lambda d: _stamp(d).update(bbox=tuple(_stamp(d)["bbox"])), "is not plain JSON"),
    ("NaN", _set(_stamp, "contrast_dL", float("nan")), "has no canonical JSON form"),
    ("no pages", _set(lambda d: d, "pages", []), "must be a non-empty list"),
    ("pages out of order", _pages_descending, "must be in ascending page order"),
]


@pytest.mark.parametrize("name, mutate, expected", INVALID, ids=[case[0] for case in INVALID])
def test_invalid_document_is_refused(name, mutate, expected):
    doc = every_kind_doc()
    assert validate(doc) == []
    mutate(doc)
    problems = validate(doc)
    assert any(expected in problem for problem in problems), problems
    with pytest.raises(MarksSchemaError) as caught:
        dumps(doc)
    assert caught.value.problems == tuple(problems)


@pytest.mark.parametrize("doc", [None, [], {}, {"pages": "x"}, {"schema": "marks/1", "pages": [None]}])
def test_garbage_is_refused_without_a_crash(doc):
    assert validate(doc)
    with pytest.raises(MarksSchemaError):
        dumps(doc)


# --------------------------------------------------------------------------- import cost

def test_import_adds_only_the_standard_library():
    """The package must stay importable by kernel discovery and outside the scan environment."""
    code = (
        "import sys\n"
        "import ragix_kernels.perceive.raster\n"
        "before = set(sys.modules)\n"
        "import ragix_kernels.perceive.marks\n"
        "new = sorted(set(sys.modules) - before)\n"
        "bad = [n for n in new if not n.startswith('ragix_kernels.perceive.marks')\n"
        "       and n.split('.')[0] not in sys.stdlib_module_names]\n"
        "print(','.join(bad))\n"
    )
    root = Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "", out.stdout

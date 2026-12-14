"""The committed ground-truth files of WP-SCAN (lane S4): the two JSON Schemas,
the G2 set files, the split label and the expected hashes.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

FREEZE_S4 §1 (:17, :26-28), :101 (split); INTERFACES GC34 (10), (11). Every
input is SYNTHETIC. The full set (47 documents, 167 pages, about 85 s) runs
under SCAN_BASELINE=1; the default run checks a sample that covers every
element kind, mark kind, degradation step and text-layer case.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from tests.perceive import scan_generators as G

jsonschema = pytest.importorskip("jsonschema")

GT_DIR = G.GROUND_TRUTH_DIR
GT_SCHEMA = json.loads((GT_DIR / "scan_gt_v1.schema.json").read_text(encoding="utf-8"))
PRED_SCHEMA = json.loads((GT_DIR / "scan_pred_v1.schema.json").read_text(encoding="utf-8"))
GT_VALIDATOR = jsonschema.Draft202012Validator(GT_SCHEMA)
PRED_VALIDATOR = jsonschema.Draft202012Validator(PRED_SCHEMA)

# Documents other tests generate already (session cache), plus S04 (family),
# S08 fax (binarise) and S16 (pictures, paragraphs); together they hold every
# element kind.
SAMPLE = [("S01", "clean", 2), ("S04", "clean", 2), ("S05", "clean", 20), ("S06", "clean", 20),
          ("S07", "hard", 7), ("S08", "clean", 20), ("S08", "fax", 8), ("S09", "clean", 20), ("S10", "office", 10),
          ("S11", "clean", 20), ("S12", "clean", 20), ("S14", "office", 20), ("S15", "office", 20),
          ("S16", "clean", 16), ("S01r", "clean", 2), ("S08s", "clean", 20),
          ("S01r180", "clean", 2), ("S01r270", "clean", 2), ("S01crop", "clean", 2)] + [  # set_g3 L6
    (k, "office", 20) for k in ("S13a", "S13ap", "S13b", "S13bp", "S13c", "S13cp", "S13d", "S13e")] + [
    # The G4 stamp set's first test document per recipe (GC39), as test_scan_g4_stamps replays it.
    (k, G.g4_preset(k, G.G4_SEED0["test"]), G.G4_SEED0["test"]) for k in G.G4_CELLS]

# §7's set seeds (GC34 (10)): the rule the set files are checked against.
R17_KEYS = ("S13a", "S13ap", "S13b", "S13bp", "S13c", "S13cp", "S13d", "S13e")
BASE_SEEDS = {"S01": 1, "S02": 2, "S03": 2, "S04": 2, "S05": 5, "S06": 6, "S07": 7, "S08": 8, "S09": 9,
              "S10": 10, "S11": 11, "S12": 12, **{k: 130 + i for i, k in enumerate(R17_KEYS)},
              "S14": 14, "S15": 15, "S16": 16}
CALIBRATION = list(BASE_SEEDS) + ["S01r", "S05r", "S08r", "S09r", "S12r", "S01s", "S05s", "S08s", "S09s"]
TEST = list(R17_KEYS) + ["S07", "S01s", "S05s", "S01", "S05", "S08", "S11"]
# The recipe numbers of FREEZE_S4 §2 a document must exercise (P-S4.10).
FROZEN_RECIPES = {"R01", "R02", "R03a", "R03b", "R03c", "R03d", "R03e", "R04", "R04b", "R05", "R05b", "R05c",
                  "R05d", "R06", "R07", "R08", "R08b", "R09", "R10", "R10b", "R11", "R12", "R13", "R14", "R15",
                  "R16", "R17", "R18", "R19"}


def _errors(validator, obj) -> list[str]:
    errs = sorted(validator.iter_errors(obj), key=lambda e: [str(p) for p in e.absolute_path])
    return [f"{'/'.join(str(p) for p in e.absolute_path)}: {e.message[:160]}" for e in errs]


def _seed_of(key: str) -> int:
    spec = G.SCAN_RECIPES[key]
    return BASE_SEEDS[spec.twin_of or key]


# ----------------------------------------------------------------- the schemas


def test_both_schemas_are_draft_2020_12():
    for schema in (GT_SCHEMA, PRED_SCHEMA):
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        jsonschema.Draft202012Validator.check_schema(schema)
    assert GT_SCHEMA["properties"]["schema"]["const"] == G.GT_SCHEMA
    assert GT_SCHEMA["properties"]["label"]["const"] == G.LABEL


@pytest.mark.parametrize("recipe,preset,seed", SAMPLE, ids=[f"{r}-{p}-{s}" for r, p, s in SAMPLE])
def test_truth_matches_the_schema(scan_doc, recipe, preset, seed):
    errs = _errors(GT_VALIDATOR, scan_doc(recipe, preset, seed).gt)
    assert not errs, "\n".join(errs[:8])


def test_every_registry_key_matches_the_schema():
    """A recipe added to the registry cannot produce a truth the schema refuses: every key,
    S and G4, matches $defs/registryKey, and the pattern still refuses other keys (GC39)."""
    pattern = re.compile(GT_SCHEMA["$defs"]["registryKey"]["pattern"])
    assert set(G.G4_CELLS) <= set(G.SCAN_RECIPES)
    for key in G.SCAN_RECIPES:
        assert pattern.search(key), key
    for key in ("G4X", "G5L", "G4", "S1", "s01", "S01 ", "XS01", "S010", "S01R180"):
        assert not pattern.search(key), key


def test_the_sample_reaches_every_branch_of_the_schema(scan_doc):
    """Non-vacuity: the sample holds every mark kind, element list, degradation
    step, layer quality and injected-error type the generator writes today."""
    kinds, lists, steps, qualities, errors, styles = set(), set(), set(), set(), set(), set()
    storages, clipped, splits = set(), False, set()
    for recipe, preset, seed in SAMPLE:
        gt = scan_doc(recipe, preset, seed).gt
        splits.add(gt["document"]["split"])
        for p in gt["pages"]:
            storages.add(p["storage"])
            lists |= {k for k in ("lines", "identifiers", "tables", "pictures", "paragraphs", "marks",
                                  "distractors") if p[k]}
            steps |= {d["step"] for d in p["degradations"]}
            for m in p["marks"]:
                kinds.add(m["kind"])
                styles.add(m.get("glyph_style"))
                clipped |= bool(m.get("clipped"))
            tl = p["text_layer"]
            if tl["present"]:
                qualities.add(tl["quality"])
                errors |= {e["type"] for e in tl["injected_errors"]}
    assert kinds == {"stamp", "strike_through", "redaction_box", "checkbox", "signature_zone", "page_counter"}
    assert lists == {"lines", "identifiers", "tables", "pictures", "paragraphs", "marks", "distractors"}
    assert steps == {"resolution", "skew", "rotation", "greyscale", "blur", "noise", "binarise", "encoding",
                     "storage"}
    assert qualities == {"good", "poor", "misaligned", "native"}
    assert errors == {"substitution", "word_drop", "merge", "garble", "unstruck", "misplace"}
    assert {"solid", "outline"} <= styles and clipped
    assert storages == {"upright", "rot90key", "sideways90", "rot180key", "rot270key", "cropinset"}
    # S07 hard 7 and S10 office 10 are set documents; the G4 sample is the test split's.
    assert splits == {None, "calibration", "test"}


def _first(gt, pred):
    for p in gt["pages"]:
        for el in p["marks"] + p["lines"]:
            if pred(el):
                return el
    raise AssertionError("no element found")


def _add_key(gt):
    gt["pages"][0]["lines"][0]["undeclared"] = 1


def _redaction_text(gt):
    _first(gt, lambda el: el.get("kind") == "redaction_box")["text"] = "x"


def _bad_split(gt):
    gt["document"]["split"] = "train"


def _no_split(gt):
    del gt["document"]["split"]


def _identifier_on_line_and_mark(gt):
    for p in gt["pages"]:
        for it in p["identifiers"]:
            if it["line"]:
                it["mark"] = "p1-m1"
                return
    raise AssertionError("no identifier on a line")


def _bad_step(gt):
    gt["pages"][0]["degradations"].append({"step": "sharpen"})


def _unknown_mark_kind(gt):
    _first(gt, lambda el: el.get("kind") == "strike_through")["kind"] = "highlight"


def _null_content_rotation(gt):
    gt["pages"][0]["content_rotation"] = None


def _line_without_scan_box(gt):
    del gt["pages"][0]["lines"][0]["bbox_scan_pt"]


def _unknown_recipe_key(gt):
    gt["generator"]["recipe"] = "G4X"


def _unknown_twin_key(gt):
    gt["generator"]["twin_of"] = "G5L"


MUTATIONS = {"undeclared-key": _add_key, "redaction-with-text": _redaction_text, "split-train": _bad_split,
             "split-missing": _no_split, "identifier-line-and-mark": _identifier_on_line_and_mark,
             "unknown-step": _bad_step, "unknown-mark-kind": _unknown_mark_kind,
             "content-rotation-null": _null_content_rotation, "line-without-scan-box": _line_without_scan_box,
             "recipe-key-unknown": _unknown_recipe_key, "twin-key-unknown": _unknown_twin_key}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_the_truth_schema_refuses(scan_doc, name):
    # S11 holds the strike and the redaction; S01's cover holds identifiers.
    doc = ("S01", "clean", 2) if name == "identifier-line-and-mark" else ("S11", "clean", 20)
    gt = copy.deepcopy(scan_doc(*doc).gt)
    assert not _errors(GT_VALIDATOR, gt)
    MUTATIONS[name](gt)
    assert _errors(GT_VALIDATOR, gt), name


def test_the_truth_schema_refuses_layer_and_outline_breaches(scan_doc):
    gt = copy.deepcopy(scan_doc("S13a", "office", 20).gt)
    del gt["pages"][0]["text_layer"]["quality"]
    assert _errors(GT_VALIDATOR, gt)
    gt = copy.deepcopy(scan_doc("S15", "office", 20).gt)
    outline = _first(gt, lambda el: el.get("glyph_style") == "outline")
    del outline["stroke_px"]
    assert _errors(GT_VALIDATOR, gt)
    gt = copy.deepcopy(scan_doc("S10", "office", 10).gt)  # S15's stamps are all outline
    solid = _first(gt, lambda el: el.get("glyph_style") == "solid")
    solid["fill_ratio"] = 0.5
    assert _errors(GT_VALIDATOR, gt)


def _pred_from_truth(gt: dict) -> dict:
    """A perfect reading under scan-pred/1: each true line as one word."""
    pages = []
    for p in gt["pages"]:
        pages.append({"file_page": p["file_page"],
                      "frame": {"origin": "top-left", "unit": "pt", "width_pt": p["size_scan_pt"][0],
                                "height_pt": p["size_scan_pt"][1], "rotation_applied": p["rotate"],
                                "width_px": 2481, "height_px": 3508, "raster_dpi": 300},
                      "raster": {"role": "display-l", "mode": "L", "pixel_sha256": "0" * 64},
                      "words": [{"text": ln["text"], "polygon_scan_pt": ln["polygon_scan_pt"], "confidence": 96.0}
                                for ln in p["lines"]],
                      "tables": [{"bbox": t["bbox_scan_pt"],
                                  "cells": [{k: c[k] for k in ("row", "col", "rowspan", "colspan", "text")}
                                            for c in t["cells"]]} for t in p["tables"]],
                      "marks": [{"kind": m["kind"], "bbox": m["bbox_scan_pt"], "polygon": m["polygon_scan_pt"],
                                 "angle_deg": m["angle_deg"]} for m in p["marks"]]})
    return {"schema": "scan-pred/1", "synthetic": True, "doc_id": gt["document"]["doc_id"],
            "source": {"pdf_sha256": gt["source"]["pdf_sha256"]},
            "engine": {"adapter": "tesseract-tsv", "configuration": "ocr-direct/1", "fingerprint": {}},
            "pages": pages, "counters": [{"file_page": 1, "n": 1, "N": 3}], "missing_pages": [],
            "abstentions": [{"file_page": 1, "family": "checkbox", "reason": "checkbox-state-undecided"}]}


def _counter_mark(n, N) -> dict:
    return {"kind": "page_counter", "bbox": [270.0, 800.0, 330.0, 810.0],
            "polygon": [[270.0, 800.0], [330.0, 800.0], [330.0, 810.0], [270.0, 810.0]], "angle_deg": 0.0,
            "n": n, "N": N}


def test_prediction_schema_accepts_a_reading_and_undeclared_pages(scan_doc):
    pred = _pred_from_truth(scan_doc("S11", "clean", 20).gt)
    assert not _errors(PRED_VALIDATOR, pred)
    pred["pages"][0]["marks"] += [_counter_mark(1, 3), _counter_mark(2, None), _counter_mark(None, None)]
    assert not _errors(PRED_VALIDATOR, pred)
    # A page with no frame or raster is a per-page refusal in scan_eval, not schema-invalid.
    del pred["pages"][0]["raster"], pred["pages"][1]["frame"]
    assert not _errors(PRED_VALIDATOR, pred)


@pytest.mark.parametrize("breach", ["unknown-adapter", "word-without-polygon", "redaction-with-text", "bad-role",
                                    "extra-page-key", "mark-angle-out-of-range", "counter-mark-n-zero",
                                    "counter-mark-N-zero"])
def test_prediction_schema_refuses(scan_doc, breach):
    pred = _pred_from_truth(scan_doc("S11", "clean", 20).gt)
    page = pred["pages"][0]
    if breach == "unknown-adapter":
        pred["engine"]["adapter"] = "my-ocr"
    elif breach == "word-without-polygon":
        del page["words"][0]["polygon_scan_pt"]
    elif breach == "redaction-with-text":
        red = next(m for p in pred["pages"] for m in p["marks"] if m["kind"] == "redaction_box")
        red["text"] = "x"
    elif breach == "bad-role":
        page["raster"]["role"] = "display"
    elif breach == "extra-page-key":
        page["osd"] = {}
    elif breach == "mark-angle-out-of-range":
        page["marks"][0]["angle_deg"] = -90.0
    elif breach == "counter-mark-n-zero":  # GC43 Q6: a page counter starts at 1, as counters[] does
        page["marks"].append(_counter_mark(0, 3))
    elif breach == "counter-mark-N-zero":
        page["marks"].append(_counter_mark(1, 0))
    assert _errors(PRED_VALIDATOR, pred), breach


# ------------------------------------------------------------- the set files


def _expected_entry(key: str, name: str, seed: int) -> dict:
    spec = G.SCAN_RECIPES[key]
    return {"name": name, "recipe": key, "preset": spec.preset, "seed": seed,
            "doc_id": f"syn_{key}_{spec.preset}_s{seed}", "pages": spec.pages, "language": G.language_of(seed),
            "storage": spec.storage, "twin_of": spec.twin_of}


def test_calibration_split_follows_the_seed_rule(scan_set_g2):
    cal = scan_set_g2["calibration"]
    assert (cal["schema"], cal["set"], cal["split"], cal["synthetic"]) == ("scan-set/1", "g2", "calibration", True)
    assert cal["label"] == G.LABEL
    want = [_expected_entry(k, k, _seed_of(k)) for k in CALIBRATION]
    got = [{k: v for k, v in d.items() if k != "split"} for d in cal["documents"]]
    assert got == want
    assert cal["totals"] == {"documents": 32, "pages": 125}
    assert sum(d["pages"] for d in cal["documents"]) == 125
    base = [d for d in cal["documents"] if d["twin_of"] is None]
    assert sorted(d["language"] for d in base).count("en") == 13
    assert sorted(d["language"] for d in base).count("fr") == 10


def test_tau_layer_is_declared_once_and_equal(scan_set_g2):
    """FREEZE_S4 §2 (R17): tau_layer is declared in set_g2.json; GC34 (8)."""
    assert scan_set_g2["calibration"]["tau_layer"] == G.TAU_LAYER == 0.02
    assert "tau_layer" not in scan_set_g2["test"]


def test_test_split_is_seed_plus_1000(scan_set_g2):
    test = scan_set_g2["test"]
    assert (test["schema"], test["set"], test["split"]) == ("scan-set/1", "g2", "test")
    want = [_expected_entry(k, f"{k}-t", _seed_of(k) + 1000) for k in TEST]
    got = [{k: v for k, v in d.items() if k != "split"} for d in test["documents"]]
    assert got == want
    assert test["totals"] == {"documents": 15, "pages": 42}
    assert [d["name"] for d in test["documents"][:8]] == [f"{k}-t" for k in R17_KEYS]  # GC23 (9)


def test_splits_are_disjoint(scan_set_g2):
    """P-S4.32, its doc_id half: no shared doc_id, (recipe, preset, seed) or name.
    The pixel half (no shared display-l pixel_sha256) runs with S1's R-10
    function in the scan environment, a G2 measurement."""
    cal, test = scan_set_g2["calibration"]["documents"], scan_set_g2["test"]["documents"]
    for field in ("doc_id", "name"):
        assert not {d[field] for d in cal} & {d[field] for d in test}
    assert not {(d["recipe"], d["preset"], d["seed"]) for d in cal} & {(d["recipe"], d["preset"], d["seed"])
                                                                       for d in test}
    assert {d["split"] for d in cal} == {"calibration"} and {d["split"] for d in test} == {"test"}
    assert len(scan_set_g2["documents"]) == 47


def test_the_calibration_split_covers_the_vocabularies(scan_set_g2):
    """P-S4.10, as far as the set file shows it: every recipe number, preset,
    storage, language and R17 case."""
    docs = scan_set_g2["calibration"]["documents"]
    recipes = set()
    for d in docs:
        recipes |= set(G.SCAN_RECIPES[d["twin_of"] or d["recipe"]].recipes)
    assert FROZEN_RECIPES <= recipes
    assert {d["preset"] for d in docs} == {"clean", "office", "fax", "hard"}
    assert {d["storage"] for d in docs} == {"upright", "rot90key", "sideways90"}
    assert {d["language"] for d in docs} == {"en", "fr"}
    assert set(R17_KEYS) <= {d["recipe"] for d in docs}


def test_the_split_label_comes_from_the_set_file(scan_doc):
    """FREEZE_S4 :101, GC34 (11): calibration, test, or null outside a set."""
    assert scan_doc("S13ap", "office", 131).gt["document"]["split"] == "calibration"
    assert scan_doc("S13ap", "office", 1131).gt["document"]["split"] == "test"
    assert scan_doc("S13ap", "office", 20).gt["document"]["split"] is None
    assert scan_doc("S13ap", "office", 1131).manifest["split"] == "test"
    assert G.split_of("S07", "hard", 7) == "calibration" and G.split_of("S07", "hard", 1007) == "test"
    assert G.split_of("S07", "office", 7) is None


def test_load_set_refuses_a_document_without_a_split(tmp_path):
    path = tmp_path / "set.json"
    path.write_text(json.dumps({"documents": [{"name": "x", "recipe": "S01", "preset": "clean", "seed": 1}]}),
                    encoding="utf-8")
    with pytest.raises(G.ScanGenError, match="no split"):
        G.load_set(path)


def test_scan_doc_takes_a_doc_id_or_a_storage(scan_doc):
    """S4 draft §11: scan_doc(doc_id) or scan_doc(recipe, preset, seed, storage=...)."""
    assert scan_doc("syn_S01_clean_s2") is scan_doc("S01", "clean", 2)
    assert scan_doc("S01", "clean", 2, storage="rot90key") is scan_doc("S01r", "clean", 2)
    assert G.parse_doc_id("syn_S13ap_office_s1131") == ("S13ap", "office", 1131)
    with pytest.raises(G.ScanGenError):
        G.twin_key("S04", "rot90key")
    with pytest.raises(G.ScanGenError):
        G.parse_doc_id("S01_clean_s2")


# ---------------------------------------------------------- expected hashes


def _expected() -> dict:
    return json.loads(G.EXPECTED_SHA256.read_text(encoding="utf-8"))


def _this_toolchain(scan_fonts) -> dict:
    data = _expected()
    key = G.toolchain_key(G.toolchain_fingerprint(scan_fonts))
    if key not in data["toolchains"]:
        pytest.skip(f"no expected hashes for this toolchain fingerprint ({key[:16]}): "
                    "compare only under an equal fingerprint (Q-S4.10)")
    return data["toolchains"][key]


def test_expected_file_lists_exactly_the_set_documents(scan_set_g2):
    """Every toolchain entry holds the G2 documents, then the G4 stamp set's (GC39), then
    set_g3's, in set-file order, each once."""
    data = _expected()
    assert G.EXPECTED_SETS == G.G2_SETS + ("set_g4_stamps.json", "set_g3.json")
    assert (data["schema"], data["synthetic"], data["sets"]) == ("scan-expected-sha256/1", True,
                                                                  list(G.EXPECTED_SETS))
    want = [d["doc_id"] for d in scan_set_g2["documents"]] + \
        [d["doc_id"] for d in G.load_set(G.SET_G4_STAMPS)["documents"]] + \
        [d["doc_id"] for d in G.load_set(G.SET_G3)["documents"]]
    assert len(set(want)) == len(want)
    assert data["toolchains"]
    for key, entry in data["toolchains"].items():
        assert key == G.toolchain_key(entry["toolchain"])
        assert list(entry["documents"]) == want
        for h in entry["documents"].values():
            assert set(h) == {"pdf_sha256", "gt_sha256"} and all(len(v) == 64 for v in h.values())


@pytest.mark.parametrize("key", R17_KEYS + ("S01r", "S04"))
def test_expected_hashes_on_a_sample(scan_doc, scan_fonts, scan_set_g2, key):
    entry = _this_toolchain(scan_fonts)
    d = next(d for d in scan_set_g2["calibration"]["documents"] if d["recipe"] == key)
    doc = scan_doc(d["doc_id"])
    assert entry["documents"][d["doc_id"]] == {"pdf_sha256": doc.manifest["sha256"],
                                               "gt_sha256": doc.manifest["gt_sha256"]}


def test_full_g2_set_hashes_schema_and_labels(requires_scan_baseline, scan_fonts, tmp_path_factory, scan_set_g2):
    """Every G2 document: its hashes as recorded, its truth valid under the
    schema, its split label and page count as the set file says (SCAN_BASELINE=1)."""
    entry = _this_toolchain(scan_fonts)
    out = Path(tmp_path_factory.mktemp("g2_set"))
    for name, split in (("set_g2.json", "calibration"), ("set_g2_test.json", "test")):
        listed = {d["doc_id"]: d for d in G.load_set(GT_DIR / name)["documents"]}
        for doc in G.generate_set(GT_DIR / name, out, fonts=scan_fonts):
            assert entry["documents"][doc.doc_id] == {"pdf_sha256": doc.manifest["sha256"],
                                                      "gt_sha256": doc.manifest["gt_sha256"]}, doc.doc_id
            errs = _errors(GT_VALIDATOR, doc.gt)
            assert not errs, f"{doc.doc_id}: " + "\n".join(errs[:5])
            assert doc.gt["document"]["split"] == split
            assert doc.gt["source"]["pages_in_file"] == listed[doc.doc_id]["pages"]

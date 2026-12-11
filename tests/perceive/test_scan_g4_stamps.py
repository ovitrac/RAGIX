"""The G4 stamp set of WP-SCAN (lane S4): ``set_g4_stamps.json``, its sizing and
the seed rule of every test split.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-10

FREEZE_S4 :29; S4 draft §7.2; INTERFACES GC39 (3), (6), P-S4.33. Every input is
SYNTHETIC. The default run checks the recorded cells, the seed rule and a replay
of the first test document per recipe, with its recorded hashes; the full sizing
replay and every document's hashes, schema and labels (130 documents, 646 pages)
run under SCAN_BASELINE=1.
"""

from __future__ import annotations

import json

import pytest

from tests.perceive import scan_generators as G

GT_DIR = G.GROUND_TRUTH_DIR


@pytest.fixture(scope="module")
def g4_set() -> dict:
    return G.load_set(G.SET_G4_STAMPS)


def _docs(g4_set, split=None, recipe=None) -> list[dict]:
    return [d for d in g4_set["documents"]
            if (split is None or d["split"] == split) and (recipe is None or d["recipe"] == recipe)]


def _n(recipe: str, split: str) -> int:
    return (G.G4_N_GREY if recipe == "G4G" else G.G4_N)[split]


def _this_toolchain(fonts) -> dict:
    """This toolchain's entry of expected_sha256.json; hashes compare only under an
    equal fingerprint (Q-S4.10), so another toolchain skips."""
    data = json.loads(G.EXPECTED_SHA256.read_text(encoding="utf-8"))
    key = G.toolchain_key(G.toolchain_fingerprint(fonts))
    if key not in data["toolchains"]:
        pytest.skip(f"no expected hashes for this toolchain fingerprint ({key[:16]})")
    return data["toolchains"][key]


# ---------------------------------------------------------------- the seed rule


def test_every_test_split_uses_fresh_seeds(g4_set):
    """GC39 (3): a test split's seeds are at least TEST_SEED_MIN and never a reserved
    exploration seed (S15's bins at 20-25, S1's runs A and B)."""
    reserved = {s for seeds in G.RESERVED_EXPLORATION_SEEDS.values() for s in seeds}
    assert reserved >= set(range(20, 26))
    tests = G.load_set(GT_DIR / "set_g2_test.json")["documents"] + _docs(g4_set, "test")
    assert tests
    for d in tests:
        assert d["split"] == "test"
        assert d["seed"] >= G.TEST_SEED_MIN, d["name"]
        assert d["seed"] not in reserved, d["name"]


def test_the_g4_splits_are_disjoint_and_unlike_g2(g4_set):
    keys = {s: {(d["recipe"], d["preset"], d["seed"]) for d in _docs(g4_set, s)} for s in G.SPLITS}
    assert keys["calibration"] and keys["test"] and not keys["calibration"] & keys["test"]
    g2 = {d["recipe"] for name in G.G2_SETS for d in G.load_set(GT_DIR / name)["documents"]}
    assert not g2 & set(G.G4_CELLS)
    assert G.split_of("G4L", "office", G.G4_SEED0["test"]) == "test"
    assert G.split_of("G4C", "office", G.G4_SEED0["calibration"]) == "calibration"


# ---------------------------------------------------------- the file as recorded


def test_the_head_says_what_the_code_does(g4_set):
    assert (g4_set["schema"], g4_set["set"], g4_set["split"], g4_set["synthetic"]) == \
        ("scan-set/1", "g4_stamps", None, True)
    assert g4_set["label"] == G.LABEL and g4_set["author"].startswith("Olivier Vitrac, PhD, HDR")
    assert g4_set["n_per_cell"] == json.loads(json.dumps({"G4L, G4C, G4D": G.G4_N, "G4G": G.G4_N_GREY}))
    for k, seeds in G.RESERVED_EXPLORATION_SEEDS.items():
        assert f"{k} {list(seeds)}" in g4_set["seed_rule"]


def test_each_document_is_named_by_its_recipe_preset_and_seed(g4_set):
    for d in g4_set["documents"]:
        recipe = G.SCAN_RECIPES[d["recipe"]]
        assert d["name"] == f"{d['recipe']}-{'t' if d['split'] == 'test' else 'c'}{d['seed']}"
        assert d["doc_id"] == f"syn_{d['recipe']}_{d['preset']}_s{d['seed']}"
        assert G.parse_doc_id(d["doc_id"]) == (d["recipe"], d["preset"], d["seed"])
        assert d["preset"] == G.g4_preset(d["recipe"], d["seed"])
        assert d["language"] == G.language_of(d["seed"])
        assert (d["storage"], d["twin_of"]) == ("upright", None)
        # one mark per page, every page marked
        assert d["pages"] == recipe.pages == len(d["marks"])
        assert [m["file_page"] for m in d["marks"]] == list(range(1, d["pages"] + 1))


def test_p_s4_33_every_cell_holds_its_n_by_measured_contrast(g4_set):
    """P-S4.33: per split, every cell's count of recorded marks reaches n, and the
    totals are those counts. A cell is recomputed from the measured ΔL* bin."""
    edges = {b: (lo, hi) for b, lo, hi in (("0-10", 0, 10), ("10-20", 10, 20), ("20-30", 20, 30),
                                             ("30+", 30, float("inf")))}
    for split in G.SPLITS:
        counts: dict[str, int] = {}
        for d in _docs(g4_set, split):
            for m in d["marks"]:
                assert m["cell"] in G.G4_CELLS[d["recipe"]], (d["name"], m)
                lo, hi = edges[m["cell"].split("|")[1]]
                assert lo <= m["measured"] < hi, (d["name"], m)
                counts[m["cell"]] = counts.get(m["cell"], 0) + 1
        assert counts == g4_set["totals"]["cells"][split]
        for recipe, cells in G.G4_CELLS.items():
            for cell in cells:
                assert counts[cell] >= _n(recipe, split), (split, cell, counts[cell])
    assert g4_set["totals"]["documents"] == len(g4_set["documents"])
    assert g4_set["totals"]["pages"] == sum(d["pages"] for d in g4_set["documents"])


def test_the_sizing_stops_at_the_first_seed_that_fills_every_cell(g4_set):
    """Seeds run in increasing order from G4_SEED0, with no gap, and stop at the first
    seed at which every cell of the recipe holds its n (none sooner, none later)."""
    for split in G.SPLITS:
        for recipe, cells in G.G4_CELLS.items():
            docs = _docs(g4_set, split, recipe)
            seeds = [d["seed"] for d in docs]
            assert seeds == list(range(G.G4_SEED0[split], G.G4_SEED0[split] + len(seeds)))
            counts = dict.fromkeys(cells, 0)
            for i, d in enumerate(docs):
                assert min(counts.values()) < _n(recipe, split), (split, recipe, d["seed"])
                for m in d["marks"]:
                    counts[m["cell"]] += 1
            assert min(counts.values()) >= _n(recipe, split)


def test_g4c_is_rgb_and_g4g_grey_with_half_its_stamps_unbordered(g4_set):
    """G4C counts colour cells on RGB pages only (office); G4G, on hard pages (L),
    feeds both halves of "colour, lost to grey" equally."""
    for d in _docs(g4_set, recipe="G4C"):
        assert d["preset"] == "office" and {m["cell"].split("|")[0] for m in d["marks"]} == {"colour"}
    for d in _docs(g4_set, recipe="G4G"):
        kinds = [m["cell"].split("|")[0] for m in d["marks"]]
        assert d["preset"] == "hard"
        assert kinds.count("colour-lost-to-grey-bordered") == kinds.count("colour-lost-to-grey-unbordered") == 4


def test_the_preset_alternates_by_seed_pairs_not_by_language(g4_set):
    """Seed parity is the language (§7): G4L and G4D change preset every two seeds,
    so each split holds every preset × language pair."""
    assert [G.g4_preset("G4L", s) for s in range(3000, 3004)] == ["office", "office", "hard", "hard"]
    assert G.g4_preset("G4C", 3002) == "office" and G.g4_preset("G4G", 3000) == "hard"
    for split in G.SPLITS:
        pairs = {(d["preset"], d["language"]) for d in _docs(g4_set, split, "G4L")}
        assert pairs == {(p, lang) for p in ("office", "hard") for lang in ("en", "fr")}, split


# ------------------------------------------------------------ the design table


def test_every_design_target_is_within_its_ink_cap():
    """A target above the ink's contrast at α 255 is unreachable (GC39 (6)): grey 110
    caps at 53.56, red at 57.55; R08b is drawn in grey 110 at G4."""
    cap = {"grey": G.design_contrast(G.GREY_STAMP, 255),
           "colour": min(G.design_contrast(G.INK_RED, 255), G.design_contrast(G.INK_BLUE, 255))}
    assert round(cap["grey"], 2) == 53.56 and round(cap["colour"], 2) == 57.55
    for key, bins in G.G4_TARGETS.items():
        assert len(bins) == len(G.G4_BINS)
        for levels in bins:
            for t in levels:
                assert 0 < t <= cap["colour" if key == "colour" else "grey"], (key, t)
    assert set(G.G4_STROKES) <= set(G.G4_TARGETS)


@pytest.mark.parametrize("key", ("grey", "colour"))
def test_stamp_design_levels_sit_inside_their_bin(key):
    """A filled stamp's design level sits inside the bin it aims at; its cell is still
    counted by the measured ΔL* (R08b's thin strokes measure lower, so their levels are
    set per stroke and not checked here)."""
    for (lo, hi), levels in zip(((0, 10), (10, 20), (20, 30), (30, 100)), G.G4_TARGETS[key]):
        assert all(lo < t < hi for t in levels), (key, levels)


def test_g4_cell_reads_layer_bordered_and_the_measured_bin():
    grey = {"degradations": [{"step": "greyscale"}]}
    rgb = {"degradations": [{"step": "jpeg"}]}

    def stamp(layer, measured, bordered=True, kind="stamp"):
        return {"kind": kind, "layer": layer, "bordered": bordered, "contrast_dL_measured": measured}

    assert G.g4_cell(stamp("light", 9.99), rgb) == "light|0-10"
    assert G.g4_cell(stamp("light", 10.0), rgb) == "light|10-20"
    assert G.g4_cell(stamp("colour", 30.0), rgb) == "colour|30+"
    assert G.g4_cell(stamp("colour", 25.0), grey) == "colour-lost-to-grey-bordered|20-30"
    assert G.g4_cell(stamp("colour", 25.0, bordered=False), grey) == "colour-lost-to-grey-unbordered|20-30"
    assert G.g4_cell(stamp("dark", 84.0, bordered=False), grey) == "dark-unbordered|30+"
    assert G.g4_cell(stamp("light", None), rgb) is None
    assert G.g4_cell(stamp("light", 20.0, kind="signature"), rgb) is None


# -------------------------------------------------------------------- replays


@pytest.mark.parametrize("recipe", tuple(G.G4_CELLS))
def test_the_first_test_document_replays_as_recorded(scan_doc, g4_set, recipe):
    """The generator gives each recorded mark its design and measured ΔL* and its cell,
    and labels the document with its split."""
    d = _docs(g4_set, "test", recipe)[0]
    doc = scan_doc(d["doc_id"])
    assert doc.gt["document"]["split"] == "test" and len(doc.gt["pages"]) == d["pages"]
    got = [{"file_page": p["file_page"], "design": m["contrast_dL_design"], "measured": m["contrast_dL_measured"],
            "cell": G.g4_cell(m, p)} for p in doc.gt["pages"] for m in p["marks"]]
    assert got == d["marks"]


@pytest.mark.parametrize("recipe", tuple(G.G4_CELLS))
def test_the_first_test_document_hashes_as_recorded(scan_doc, scan_fonts, g4_set, recipe):
    """expected_sha256.json holds the same document's PDF and truth hashes (GC39)."""
    entry = _this_toolchain(scan_fonts)
    d = _docs(g4_set, "test", recipe)[0]
    doc = scan_doc(d["doc_id"])
    assert entry["documents"][d["doc_id"]] == {"pdf_sha256": doc.manifest["sha256"],
                                               "gt_sha256": doc.manifest["gt_sha256"]}


def test_the_full_sizing_replays_as_recorded(requires_scan_baseline, scan_fonts, g4_set):
    """size_g4_stamps() rebuilds every document of both splits and stops at the same seeds
    with the same marks (SCAN_BASELINE=1, about 6 min)."""
    got = json.loads(json.dumps(G.size_g4_stamps(fonts=scan_fonts), ensure_ascii=False))
    want = json.loads(G.SET_G4_STAMPS.read_text(encoding="utf-8"))
    assert got == want


def test_full_g4_set_hashes_schema_and_labels(requires_scan_baseline, scan_fonts, tmp_path_factory, g4_set):
    """Every G4 document: its hashes as recorded, its truth valid under the schema, its
    split label and page count as the set file says (SCAN_BASELINE=1, as G2's)."""
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(
        json.loads((GT_DIR / "scan_gt_v1.schema.json").read_text(encoding="utf-8")))
    entry = _this_toolchain(scan_fonts)
    listed = {d["doc_id"]: d for d in g4_set["documents"]}
    out = tmp_path_factory.mktemp("g4_set")
    for doc in G.generate_set(G.SET_G4_STAMPS, out, fonts=scan_fonts):
        assert entry["documents"][doc.doc_id] == {"pdf_sha256": doc.manifest["sha256"],
                                                  "gt_sha256": doc.manifest["gt_sha256"]}, doc.doc_id
        errs = [e.message[:160] for e in validator.iter_errors(doc.gt)]
        assert not errs, f"{doc.doc_id}: " + "\n".join(errs[:5])
        assert doc.gt["document"]["split"] == listed[doc.doc_id]["split"]
        assert doc.gt["source"]["pages_in_file"] == listed[doc.doc_id]["pages"]

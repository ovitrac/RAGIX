"""tools/scan_eval.py (WP-SCAN, lane S4): CER and identifier EM, refusals, the
report and the gate. Every input is SYNTHETIC.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

P-S4.12 (order), P-S4.13 (self-score, empty prediction), P-S4.14 (known
answers), P-S4.24 (scan_eval's own CER equals the generator's), P-S4.28 (a
180° frame difference is refused). Tests that call ``score`` need S1's
``ragix_kernels.perceive.raster`` (FRAME_TOL_PT, F5); they skip where it is not
importable and run on the integration branch; the marks1 tests (GC43) also need
S3's ``ragix_kernels.perceive.marks.schema`` (its helpers build the marks/1
documents, its validator judges them).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from tests.perceive import scan_generators as G
from tests.perceive.test_scan_text_layer import _route_a_words, _walk

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("scan_eval_under_test", ROOT / "tools" / "scan_eval.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)

pytest.importorskip("jsonschema")


def _needs_raster():
    pytest.importorskip("ragix_kernels.perceive.raster", reason="S1's raster.py (FRAME_TOL_PT) lands at integration")


def _self_pred(gt: dict, *, words_per_line: bool = True) -> dict:
    """A perfect reading: each true line as one word, frames as expected."""
    pages = []
    for p in gt["pages"]:
        fc = p["frame_check"]
        pages.append({"file_page": p["file_page"],
                      "frame": {"origin": "top-left", "unit": "pt", "width_pt": fc["size_expected_pt"][0],
                                "height_pt": fc["size_expected_pt"][1], "rotation_applied": fc["rotation_expected"],
                                "width_px": 2481, "height_px": 3508, "raster_dpi": 300},
                      "raster": {"role": "display-l", "mode": "L", "pixel_sha256": "0" * 64},
                      "words": [{"text": ln["text"], "polygon_scan_pt": ln["polygon_scan_pt"]} for ln in p["lines"]]
                      if words_per_line else [],
                      "tables": [], "marks": []})
    return {"schema": "scan-pred/1", "synthetic": True, "doc_id": gt["document"]["doc_id"],
            "source": {"pdf_sha256": gt["source"]["pdf_sha256"]},
            "engine": {"adapter": "tesseract-tsv", "configuration": "ocr-direct/1"},
            "pages": pages, "counters": [], "missing_pages": [], "abstentions": []}


def _write(folder: Path, name: str, obj: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _run(tmp_path, gts: list[dict], preds: list[dict], *extra: str) -> tuple[int, dict | None]:
    gt_dir, pred_dir, rep = tmp_path / "gt", tmp_path / "pred", tmp_path / "report"
    for i, gt in enumerate(gts):
        _write(gt_dir, f"{gt['document']['doc_id']}.gt.json", gt)
    for i, p in enumerate(preds):
        _write(pred_dir, f"p{i}.pred.json", p)
    gt_dir.mkdir(exist_ok=True)
    pred_dir.mkdir(exist_ok=True)
    code = E.main(["score", "--gt", str(gt_dir), "--pred", str(pred_dir), "--report", str(rep), *extra])
    report = json.loads((rep / "report.json").read_text(encoding="utf-8")) if (rep / "report.json").is_file() else None
    return code, report


# ------------------------------------------------------- no S1 module needed


def test_selftest_known_answers():
    """P-S4.12-14 on hand-built inputs."""
    assert E.main(["selftest"]) == 0


@pytest.mark.parametrize("recipe", ["S13a", "S13ap", "S13b", "S13d", "S13e"])
def test_p_s4_24_scan_eval_cer_equals_the_generators(scan_doc, recipe):
    """GC34 (2): scan_eval's own §5.2 CER of route A's words, over every true
    line, equals the generator's layer_cer_design."""
    doc = scan_doc(recipe, "office", 20)
    for wp, page in zip(_walk(doc.pdf_path), doc.gt["pages"]):
        if not page["text_layer"]["present"] or not page["lines"]:
            continue
        words = [{"text": t, "polygon_scan_pt": [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]}
                 for t, b in _route_a_words(wp)]
        assert E.cer_of(words, page["lines"]) == page["text_layer"]["layer_cer_design"]


def test_normalisation_and_wilson():
    assert E.norm_strict(" a   b \n") == "a b"
    assert E.norm_relaxed("« Révision » – OK !") == '" revision " - ok!'  # §5.2 drops only the space before : ; ! ?
    assert E.wilson(35, 35)[0] == pytest.approx(0.901, abs=5e-4)
    assert 0.8984 < E.wilson(34, 34)[0] < 0.8986  # 0.898485: below 0.90, so n = 35 is the smallest perfect run that clears it
    assert E.rate(0, 0) == {"k": 0, "n": 0, "value": None, "wilson95": None}


def test_output_inside_the_work_tree_is_refused():
    """§11: --out and --report outside the work tree, or under a git-ignored folder."""
    with pytest.raises(E.Refusal) as exc:
        E.check_output_path(ROOT / "tests" / "perceive" / "scan_report_here")
    assert exc.value.reason == "path-rule"


# ------------------------------------------------------- needs S1's raster.py


def test_p_s4_13_self_score_is_perfect_and_empty_is_defined(scan_doc, tmp_path):
    _needs_raster()
    gt = scan_doc("S01", "clean", 2).gt
    code, rep = _run(tmp_path / "a", [gt], [_self_pred(gt)])
    assert code == 0 and rep["synthetic"] is True
    assert rep["metrics"]["cer"]["strata"]["strict"]["all"]["all"]["cer"] == 0.0
    line_ids = rep["metrics"]["id"]["strata"]["host"]["line"]
    assert line_ids["k"] == line_ids["n"] > 0
    code, rep = _run(tmp_path / "b", [gt], [_self_pred(gt, words_per_line=False)])
    assert code == 0 and rep["metrics"]["cer"]["strata"]["strict"]["all"]["all"]["cer"] == 1.0
    assert rep["metrics"]["id"]["em"]["k"] == 0


def test_p_s4_12_reading_order_changes_nothing(scan_doc, tmp_path):
    _needs_raster()
    gt = scan_doc("S11", "clean", 20).gt
    pred = _self_pred(gt)
    for p in pred["pages"]:
        p["words"] = [{"text": w, "polygon_scan_pt": ln["polygon_scan_pt"]}
                      for ln, w in ((ln, ln["text"]) for ln in gt["pages"][p["file_page"] - 1]["lines"])]
    shuffled = copy.deepcopy(pred)
    for p in shuffled["pages"]:
        random.Random(7).shuffle(p["words"])
    _, a = _run(tmp_path / "a", [gt], [pred])
    _, b = _run(tmp_path / "b", [gt], [shuffled])
    assert a["metrics"] == b["metrics"]


def test_page_refusals_are_counted_never_scored(scan_doc, tmp_path):
    """raster-undeclared, frame-undeclared, and P-S4.28: S07's /Rotate 180 page
    declared at rotation 0 is refused (same size, so only rotation shows it)."""
    _needs_raster()
    gt = scan_doc("S07", "hard", 7).gt
    pred = _self_pred(gt)
    r180 = next(p for p in gt["pages"] if p["rotate"] == 180)["file_page"]
    pages = {p["file_page"]: p for p in pred["pages"]}
    pages[r180]["frame"]["rotation_applied"] = 0
    del pages[1]["raster"]
    del pages[2]["frame"]
    code, rep = _run(tmp_path, [gt], [pred])
    assert code == 0
    assert rep["refusals"] == {"perception-frame-mismatch": 1, "raster-undeclared": 1, "frame-undeclared": 1}
    assert rep["pages"]["scored"] == E.rate(len(gt["pages"]) - 3, len(gt["pages"]))
    assert {(r["file_page"], r["reason"]) for r in rep["refused_pages"]} >= {(r180, "perception-frame-mismatch")}


def test_whole_run_refusals_exit_2(scan_doc, tmp_path):
    _needs_raster()
    gt = scan_doc("S01", "clean", 2).gt
    bad = _self_pred(gt)
    bad["engine"]["adapter"] = "my-ocr"
    assert _run(tmp_path / "a", [gt], [bad]) == (2, None)  # schema-invalid
    other = copy.deepcopy(_self_pred(gt))
    other["engine"]["configuration"] = "ocr-direct/1@pdfium159"
    other["source"]["pdf_sha256"] = "1" * 64
    assert _run(tmp_path / "b", [gt], [_self_pred(gt), other]) == (2, None)  # config-mismatch


def test_report_md_is_rendered_from_report_json_and_the_gate_fails(scan_doc, tmp_path):
    _needs_raster()
    gt = scan_doc("S01", "clean", 2).gt
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"schema": "scan-gate/1", "rules": [
        {"path": "metrics.cer.strata.strict.all.all.cer", "max": -1.0}]}), encoding="utf-8")
    code, rep = _run(tmp_path, [gt], [_self_pred(gt)], "--gate", str(gate), "--metrics",
                     "cer,id,marks,checkbox,pages,orientation")
    assert code == 1 and rep["gate"]["failed"]
    assert rep["metrics_not_run"] == ["orientation"]
    assert rep["metrics_withheld"] == {"marks": "tesseract-tsv: tesseract-tsv emits no marks",
                                       "checkbox": "tesseract-tsv: tesseract-tsv emits no marks",
                                       "pages": "tesseract-tsv: tesseract-tsv emits no page counters"}
    assert not {"marks", "checkbox", "pages"} & set(rep["metrics"])
    md = (tmp_path / "report" / "report.md").read_text(encoding="utf-8")
    assert md == E.render_md(rep) and md.startswith("# SYNTHETIC")


# ------------------------------------------------- adapt --from tesseract-tsv


def _perception_folder(root: Path, gt: dict, *, mutate=None) -> Path:
    """An S1-shaped perception folder for ``gt``: a manifest and a reading2/1 sidecar whose words
    are the true lines, boxed in whole pixels of a raster sized as pdfium sizes it (ceil of
    W_pt x 300/72, not the nominal factor)."""
    import hashlib
    import math

    pages, r2_pages = [], []
    for p in gt["pages"]:
        w_pt, h_pt = p["frame_check"]["size_expected_pt"]
        w_px, h_px = math.ceil(w_pt * 300 / 72 + 1e-9) + 1, math.ceil(h_pt * 300 / 72 + 1e-9) + 1
        pix = hashlib.sha256(f"{gt['document']['doc_id']}/{p['file_page']}".encode()).hexdigest()
        rot = p["frame_check"]["rotation_expected"]
        pages.append({"page": p["file_page"], "width_pt": w_pt, "height_pt": h_pt, "rotation_applied": rot,
                      "rasters": [{"role": "display-l", "mode": "L", "width_px": w_px, "height_px": h_px,
                                   "raster_dpi": 300, "pixel_sha256": pix}]})
        words = []
        for ln in p["lines"]:
            xs = [q[0] for q in ln["polygon_scan_pt"]]
            ys = [q[1] for q in ln["polygon_scan_pt"]]
            box = [round(min(xs) * w_px / w_pt), round(min(ys) * h_px / h_pt),
                   round(max(xs) * w_px / w_pt), round(max(ys) * h_px / h_pt)]
            words.append({"text": ln["text"], "conf": 90.0, "bbox": box})
        words.append({"text": " ", "conf": 95.0, "bbox": [1, 1, 2, 2]})  # an empty level-5 row: dropped
        r2_pages.append({"page": p["file_page"], "status": "read", "tsv_sha256": "0" * 64,
                         "frame": {"origin": "top-left", "unit": "px", "raster_dpi": 300, "width_px": w_px,
                                   "height_px": h_px, "width_pt": w_pt, "height_pt": h_pt,
                                   "rotation_applied": rot, "pixel_sha256": pix},
                         "orientation_ref": None, "words": words})
    src = gt["source"]["pdf_sha256"]
    r2 = {"schema": "reading2/1", "source_sha256": src, "engine": "tesseract", "engine_version": "5.3.4",
          "psm": 1, "langs": ["fra", "eng"], "argv": list(E.OCR_DIRECT_1["argv"]), "argv_sha256": "0" * 64,
          "env": dict(E.OCR_DIRECT_1["env"]), "tessdata": {"eng": "a" * 64, "fra": "b" * 64, "osd": "c" * 64},
          "raster": {**E.OCR_DIRECT_1["raster"], "renderer": "pypdfium2", "renderer_version": "5.13.0",
                     "pdfium": "153.0.7999.0"},
          "options_sha256": "0" * 64, "pages": r2_pages}
    if mutate:
        mutate(r2)
    folder = root / "perception"
    (folder / "manifests").mkdir(parents=True)
    raw = json.dumps(r2).encode()
    sha = hashlib.sha256(raw).hexdigest()
    (folder / f"{sha}.reading2.json").write_bytes(raw)
    manifest = {"schema": "perception-manifest/1", "status": "ok", "source": {"sha256": src},
                "artefacts": [{"role": "reading2", "status": "written", "sha256": sha, "bytes": len(raw)}],
                "pages": pages}
    (folder / "manifests" / f"{src}.{'0' * 64}.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def _adapt_and_score(tmp_path, gt, **kw) -> tuple[int, int, dict | None]:
    folder = _perception_folder(tmp_path, gt, **kw)
    code_a = E.main(["adapt", "--from", "tesseract-tsv", "--inputs", str(folder), "--out", str(tmp_path / "pred")])
    if code_a:
        return code_a, -1, None
    gt_dir = tmp_path / "gt"
    _write(gt_dir, f"{gt['document']['doc_id']}.gt.json", gt)
    code = E.main(["score", "--gt", str(gt_dir), "--pred", str(tmp_path / "pred"), "--report", str(tmp_path / "rep")])
    return code_a, code, json.loads((tmp_path / "rep" / "report.json").read_text(encoding="utf-8"))


def test_tesseract_tsv_adapter_round_trip_is_perfect(scan_doc, tmp_path):
    """P-S4.13 through the adapter, on S07 (a /Rotate 270 and a /Rotate 180 page, a CropBox
    inset): pixels → pt per axis with the measured scale keeps every word on its line."""
    _needs_raster()
    gt = scan_doc("S07", "hard", 7).gt
    code_a, code, rep = _adapt_and_score(tmp_path, gt)
    assert (code_a, code) == (0, 0)
    assert rep["pages"]["scored"]["k"] == rep["pages"]["scored"]["n"] == len(gt["pages"])
    assert rep["metrics"]["cer"]["strata"]["strict"]["all"]["all"]["cer"] == 0.0
    assert rep["metrics"]["cer"]["spurious_char_rate"]["chars"] == 0
    pred = json.loads(next((tmp_path / "pred").glob("*.pred.json")).read_text(encoding="utf-8"))
    assert pred["engine"]["configuration"] == "ocr-direct/1" and pred["engine"]["adapter"] == "tesseract-tsv"


def test_tesseract_tsv_adapter_refuses_what_is_not_ocr_direct_1(scan_doc, tmp_path):
    _needs_raster()
    gt = scan_doc("S01", "clean", 2).gt

    def psm6(r2):
        r2["argv"][r2["argv"].index("--psm") + 1] = "6"

    assert _adapt_and_score(tmp_path / "a", gt, mutate=psm6)[0] == 2  # config-breach

    def no_omp(r2):
        r2["env"] = {"TESSDATA_PREFIX": None}

    assert _adapt_and_score(tmp_path / "b", gt, mutate=no_omp)[0] == 2  # config-breach


def test_tesseract_tsv_adapter_refuses_a_frame_and_counts_an_unread_page(scan_doc, tmp_path):
    """FREEZE_S4 :20-25: the sidecar's frame against S1's page entry, pixels exact; a page
    Tesseract refused is an abstention, never a page of misses."""
    _needs_raster()
    gt = scan_doc("S01", "clean", 2).gt

    def damage(r2):
        r2["pages"][0]["frame"]["width_px"] += 1
        r2["pages"][1].update(status="refused", reason="resolution-guessed", words=[])

    code_a, code, rep = _adapt_and_score(tmp_path, gt, mutate=damage)
    assert (code_a, code) == (0, 0)
    assert rep["refusals"] == {"perception-frame-mismatch": 1}
    assert rep["pages"]["abstained"] == 1 and rep["pages"]["scored"]["k"] == len(gt["pages"]) - 2


def test_adapt_refuses_an_artefact_whose_bytes_do_not_match(scan_doc, tmp_path):
    _needs_raster()
    gt = scan_doc("S01", "clean", 2).gt
    folder = _perception_folder(tmp_path, gt)
    sidecar = next(folder.glob("*.reading2.json"))
    sidecar.write_bytes(sidecar.read_bytes() + b" ")
    assert E.main(["adapt", "--from", "tesseract-tsv", "--inputs", str(folder), "--out", str(tmp_path / "p")]) == 2


# ------------------------------------------------ GC38: items that may be blocks


def _box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _line(lid, text, y):
    return {"id": lid, "text": text, "angle_deg": 0.0, "polygon_scan_pt": _box(50, y, 300, y + 10)}


def _item(text, box):
    return {"text": text, "polygon_scan_pt": _box(*box)}


LINES3 = [_line("p1-l1", "infor-", 100), _line("p1-l2", "mation is kept", 112), _line("p1-l3", "Ref JOH-8469", 124)]


def test_gc38_equals_5_2_when_every_item_is_a_line(scan_doc):
    """GC38 (2): with one item per line (texts damaged), a block adapter's counts are §5.2's."""
    page = next(p for p in scan_doc("S11", "clean", 20).gt["pages"] if len(p["lines"]) > 10)
    items = [{"text": ln["text"][::-1] if i % 3 else ln["text"], "polygon_scan_pt": ln["polygon_scan_pt"]}
             for i, ln in enumerate(page["lines"])]
    hyp, _ = E.hypotheses(items, page["lines"])
    for mode in ("strict", "relaxed"):
        counts = E.item_cer_counts(items, page["lines"], mode, E.CER_RULE)[0]
        assert counts == {ln["id"]: E.cer_counts(hyp, [ln], mode) for ln in page["lines"]}


def test_gc38_junction_accounting_is_exact():
    """Σ line edits + junction edits = d(item, joined reference), a de-hyphenation included."""
    item = _item("information is kcpt Ref J0H-8469", (48, 98, 302, 136))
    out, stats = E.item_cer([item], LINES3)
    counts, hyps = out["strict"]
    joined = " ".join(E.norm_strict(ln["text"]) for ln in LINES3)
    assert stats["blocks"] == 1 and stats["junction_edits"] >= 1
    assert sum(e for e, _ in counts.values()) + stats["junction_edits"] == E.levenshtein(E.norm_strict(item["text"]), joined)
    assert E.token_find("J0H-8469", hyps["p1-l3"]) >= 0  # the slice of a block line is its host for EM


def test_gc38_overlap_and_fallback():
    block = _item("infor- mation is kept", (48, 98, 302, 124))  # holds l1 and l2
    word = _item("mation", (60, 112, 100, 122))  # lands on l2, which the block owns
    tall = _item("Ref JOH-8469", (48, 123, 302, 160))  # holds l3's centre; its own centre on no line
    out, stats = E.item_cer([block, word, tall], LINES3)
    assert stats["overlap"] == 1 and stats["fallback"] == 1 and stats["blocks"] == 2
    assert out["strict"][0]["p1-l3"] == (0, len("Ref JOH-8469"))
    _, plain = E.item_cer([block, word, tall], LINES3, "hybrid")
    assert plain["fallback"] == 0 and plain["spurious_items"] == 2  # the tall item and the overlap


def test_gc38_is_free_of_the_items_order():
    """P-S4.12 under GC38: two blocks tied exactly on area and size, and any permutation."""
    a = _item("infor- mation", (48, 98, 302, 124))
    b = _item("inform ation", (48, 98, 302, 124))
    c = _item("Ref", (50, 124, 80, 134))
    d = _item("JOH-8469", (90, 124, 160, 134))
    ref = E.item_cer([a, b, c, d], LINES3)
    for perm in ([d, c, b, a], [b, a, d, c], [c, a, d, b]):
        assert E.item_cer(perm, LINES3) == ref


def test_a_word_adapter_never_makes_a_block():
    """GC38 (7): items of a word adapter are §5.2 words, whatever their boxes."""
    huge = _item("everything", (0, 0, 600, 800))
    items = [huge, _item("Ref", (50, 124, 80, 134)), _item("JOH-8469", (90, 124, 160, 134))]
    _, stats = E.item_cer(items, LINES3, E.ADAPTER_RULE["tesseract-tsv"])
    assert stats["blocks"] == 0 and stats["fallback"] == 0
    hyp, _ = E.hypotheses(items, LINES3)
    counts = E.item_cer_counts(items, LINES3, "strict", E.ADAPTER_RULE["tesseract-tsv"])[0]
    assert counts == {ln["id"]: E.cer_counts(hyp, [ln]) for ln in LINES3}


# ------------------------------------------------------------- §5.4 tables


def _grid(rows, cols, *, shift=0, span=None):
    cells = [{"row": r + shift, "col": c, "rowspan": 1, "colspan": 1, "text": f"r{r}c{c}"}
             for r in range(rows) for c in range(cols) if not (span and (r, c) in span[1])]
    if span:
        cells.append({"row": span[0][0] + shift, "col": span[0][1], "rowspan": span[0][2], "colspan": span[0][3],
                      "text": "span"})
    return cells


def test_table_cells_known_answers():
    merged = ((0, 0, 1, 2), {(0, 0), (0, 1)})
    gt = {"bbox_scan_pt": [0, 0, 100, 50], "cells": _grid(3, 3, span=merged)}
    titled = {"bbox": [0, 0, 100, 55], "cells": _grid(3, 3, shift=1, span=merged)
              + [{"row": 0, "col": 0, "rowspan": 1, "colspan": 3, "text": "Title"}]}
    assert E.table_cell_counts(gt, titled) == (8, 8, 1)  # a title row is forgiven by the offset
    counts = E.table_page_counts([gt], [titled])
    block = E.table_block(counts)
    assert block["struct"]["recall"]["value"] == 1.0 and block["struct"]["precision"] == E.rate(8, 9)
    assert block["span"]["precision"] == E.rate(1, 2) and block["span"]["f1"] == 0.666667  # the title row claims a span
    assert E.table_page_counts([gt], [{"bbox": [200, 200, 300, 250], "cells": titled["cells"]}])[:3] == [0, 0, 0]


# ------------------------------------------------- adapt --from docling-json


def _docling_folder(root: Path, gt: dict, *, size_delta: float = 0.0, split_items: bool = False) -> Path:
    import hashlib

    cell_lines = {lid for p in gt["pages"] for t in p["tables"] for c in t["cells"] for lid in c["line_ids"]}
    pages, d = [], {"pages": {}, "texts": [], "tables": []}
    for p in gt["pages"]:
        n, (w, h) = p["file_page"], p["frame_check"]["size_expected_pt"]
        d["pages"][str(n)] = {"size": {"width": w + size_delta, "height": h}, "page_no": n}
        pix = hashlib.sha256(f"{gt['document']['doc_id']}/{n}".encode()).hexdigest()
        pages.append({"page": n, "width_pt": w, "height_pt": h, "rotation_applied": p["frame_check"]["rotation_expected"],
                      "rasters": [{"role": "display-rgb", "mode": "RGB", "width_px": 2481, "height_px": 3508,
                                   "raster_dpi": 300, "pixel_sha256": pix}]})
        free = [ln for ln in p["lines"] if ln["id"] not in cell_lines]
        # split_items: two consecutive lines as one Docling text with two boxes and their charspans
        groups = [free[k:k + 2] for k in range(0, len(free), 2)] if split_items else [[ln] for ln in free]
        for group in groups:
            orig, prov = "", []
            for ln in group:
                start = len(orig) + (1 if orig else 0)
                orig = f"{orig} {ln['text']}" if orig else ln["text"]
                x0, y0, x1, y1 = E._bbox(ln["polygon_scan_pt"])
                box = {"page_no": n, "bbox": {"l": x0, "t": h - y0, "r": x1, "b": h - y1, "coord_origin": "BOTTOMLEFT"}}
                if split_items:
                    box["charspan"] = [start, len(orig)]
                prov.append(box)
            d["texts"].append({"text": orig, "orig": orig, "label": "text", "prov": prov})
        for t in p["tables"]:
            x0, y0, x1, y1 = t["bbox_scan_pt"]
            d["tables"].append({"prov": [{"page_no": n, "bbox": {"l": x0, "t": h - y0, "r": x1, "b": h - y1,
                                                                 "coord_origin": "BOTTOMLEFT"}}],
                                "data": {"table_cells": [
                                    {"bbox": dict(zip("ltrb", c["bbox_scan_pt"]), coord_origin="TOPLEFT"),
                                     "row_span": c["rowspan"], "col_span": c["colspan"], "text": c["text"],
                                     "start_row_offset_idx": c["row"], "start_col_offset_idx": c["col"]}
                                    for c in t["cells"]]}})
    folder = root / "perception"
    (folder / "manifests").mkdir(parents=True)
    raw = json.dumps(d).encode()
    sha = hashlib.sha256(raw).hexdigest()
    (folder / f"{sha}.json").write_bytes(raw)
    src = gt["source"]["pdf_sha256"]
    manifest = {"schema": "perception-manifest/1", "status": "ok", "source": {"sha256": src},
                "engine": {"name": "docling", "version": "2.150.1"}, "models": [], "ocr": {}, "options_sha256": "0" * 64,
                "artefacts": [{"role": "docling", "status": "written", "sha256": sha, "bytes": len(raw)}],
                "pages": pages}
    (folder / "manifests" / f"{src}.{'0' * 64}.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def _adapt_docling_and_score(tmp_path, gt, **kw):
    folder = _docling_folder(tmp_path, gt, **kw)
    assert E.main(["adapt", "--from", "docling-json", "--inputs", str(folder), "--out", str(tmp_path / "pred")]) == 0
    _write(tmp_path / "gt", f"{gt['document']['doc_id']}.gt.json", gt)
    code = E.main(["score", "--gt", str(tmp_path / "gt"), "--pred", str(tmp_path / "pred"), "--report",
                   str(tmp_path / "rep"), "--metrics", "cer,id,table"])
    return code, json.loads((tmp_path / "rep" / "report.json").read_text(encoding="utf-8"))


def test_docling_adapter_round_trip(scan_doc, tmp_path):
    """§5.1: BOTTOMLEFT flipped in y with the displayed height, TOPLEFT cells passed through:
    a Docling reading equal to the truth scores CER 0 and table F1 1.0, under the block rule."""
    _needs_raster()
    gt = scan_doc("S05", "clean", 5).gt
    code, rep = _adapt_docling_and_score(tmp_path, gt)
    assert code == 0 and rep["metrics_withheld"] == {}
    assert rep["metrics"]["cer"]["rule"] == {"docling-json": E.CER_RULE}
    assert rep["metrics"]["cer"]["strata"]["strict"]["all"]["all"]["cer"] == 0.0
    tab = rep["metrics"]["table"]["all"]
    assert tab["tables"]["matched"] == tab["tables"]["truth"] > 0 and tab["struct_text"]["f1"] == 1.0
    assert "not recorded" in rep["rasters"]["docling-json"]


def test_docling_adapter_splits_a_text_by_its_charspans(scan_doc, tmp_path):
    """A text Docling splits over two boxes gives each box its own part (K10.10, GC29 (1)):
    line pairs merged into two-box items still score CER 0. A whole-text copy on each box
    would not."""
    _needs_raster()
    gt = scan_doc("S05", "clean", 5).gt
    code, rep = _adapt_docling_and_score(tmp_path, gt, split_items=True)
    assert code == 0
    assert rep["metrics"]["cer"]["strata"]["strict"]["all"]["all"]["cer"] == 0.0


def test_docling_parts_follow_the_charspans():
    """K10.10 as amended by GC29 (1), as S2's reader applies it: orig[charspan] per box when the
    spans tile orig; otherwise the whole orig on the first box and nothing on the others."""
    orig = "Nominal value: 104.9 Nm Personal protective equipment is worn."
    item = lambda spans: {"text": orig, "orig": orig, "prov": [{"charspan": s} for s in spans]}  # noqa: E731
    assert E._docling_parts(item([[0, 23], [24, len(orig)]])) == ["Nominal value: 104.9 Nm",
                                                                 "Personal protective equipment is worn."]
    assert E._docling_parts(item([[0, len(orig)]])) == [orig]
    for bad in ([[0, 23], [20, len(orig)]],  # overlap
                [[1, 23], [24, len(orig)]],  # does not start at 0
                [[0, 23], [24, 30]],  # does not end at len(orig)
                [[0, 22], [24, len(orig)]],  # a non-space character between the spans
                [None, [24, len(orig)]]):  # malformed
        assert E._docling_parts(item(bad)) == [orig, ""]


def test_docling_adapter_refuses_a_frame(scan_doc, tmp_path):
    _needs_raster()
    gt = scan_doc("S01", "clean", 2).gt
    code, rep = _adapt_docling_and_score(tmp_path, gt, size_delta=0.5)
    assert code == 0 and rep["refusals"] == {"perception-frame-mismatch": len(gt["pages"])}


# ------------------------------------------- marks1: S3's marks/1 sidecar (GC43, Coord's Q1-Q4)

#: S1's display-rgb raster record, document-level keys (raster.HEADER_KEYS); synthetic values.
RGB_RECORD = {"role": "display-rgb", "renderer": "pypdfium2", "renderer_version": "5.15.2", "pdfium": "153.0.7999.0",
              "raster_dpi": 300, "mode": "RGB", "frame": "display", "crop": "cropbox"}


def _marks_schema():
    """S3's marks/1 module (helpers and validator), imported read-only; it lands at integration."""
    _needs_raster()
    return pytest.importorskip("ragix_kernels.perceive.marks.schema", reason="S3's marks/1 validator lands at integration")


def _pix(gt: dict, n: int) -> str:
    import hashlib

    return hashlib.sha256(f"{gt['document']['doc_id']}/{n}".encode()).hexdigest()


def _stamp(S, hdr, frame, n):
    x, y = 300.0, 200.0
    poly = [[x, y], [x + 100.0, y], [x + 100.0, y + 60.0], [x, y + 60.0]]
    rule = "ST2-colour-border-segments"
    return {"mark_id": S.mark_id(frame["pixel_sha256"], n, "stamp", poly, "stamp", hdr["detectors"]["stamp"]),
            "kind": "stamp", "bbox": [x, y, x + 100.0, y + 60.0], "polygon": poly, "angle_deg": 0.0, "layer": "colour",
            "colour": {"mean_rgb": [196.4, 52.1, 48.7], "mean_lab": [44.9, 56.34, 36.55], "chroma": 67.15},
            "contrast_dL": 52.65, "extent": 0.1552, "bordered": True,
            "text": None, "text_source": None, "text_engine": None, "text_conf": None,
            "detector": "stamp", "detector_version": hdr["detectors"]["stamp"], "rule": rule,
            "confidence": hdr["options"]["stamp"]["confidence"][rule], "signals": {}}


def _counter(value_n, value_N):
    def build(S, hdr, frame, n):
        x, y = 270.0, 800.0
        poly = [[x, y], [x + 60.0, y], [x + 60.0, y + 10.0], [x, y + 10.0]]
        rule = "P3-n-only" if value_N is None else "P1-labelled"
        raw = f"{value_n}" if value_N is None else f"Page {value_n} / {value_N}"
        return {"mark_id": S.mark_id(frame["pixel_sha256"], n, "page_counter", poly, "counter",
                                     hdr["detectors"]["counter"]),
                "kind": "page_counter", "bbox": [x, y, x + 60.0, y + 10.0], "polygon": poly, "angle_deg": 0.0,
                "layer": "dark", "colour": {"mean_rgb": [20.0, 20.0, 20.0], "mean_lab": [7.0, 0.0, 0.0], "chroma": 0.0},
                "contrast_dL": 90.0, "extent": 0.3, "bordered": None,
                "text": raw, "text_source": "band", "text_engine": "tesseract", "text_conf": 91.0,
                "detector": "counter", "detector_version": hdr["detectors"]["counter"], "rule": rule,
                "confidence": hdr["options"]["counter"]["confidence"][rule], "signals": {},
                "n": value_n, "N": value_N, "pattern": rule, "band": "foot", "raw": raw}
    return build


def _undecided_checkbox(S, hdr, frame, n):
    poly = [[100.0, 100.0], [112.0, 100.0], [112.0, 112.0], [100.0, 112.0]]
    return {"kind": None, "reason": "checkbox-state-undecided", "detector": "checkbox",
            "detector_version": hdr["detectors"]["checkbox"], "bbox": [100.0, 100.0, 112.0, 112.0], "polygon": poly,
            "layer": "dark", "signals": {}}


def _undecided_counter(S, hdr, frame, n):
    poly = [[270.0, 800.0], [330.0, 800.0], [330.0, 810.0], [270.0, 810.0]]
    return {"kind": None, "reason": "counter-unparsed", "detector": "counter",
            "detector_version": hdr["detectors"]["counter"], "bbox": [270.0, 800.0, 330.0, 810.0], "polygon": poly,
            "layer": "dark", "signals": {}}


def _marks_doc(S, gt: dict, *, marks=None, undecided=None, refusals=None) -> dict:
    """A marks/1 document for ``gt`` built with S3's helpers (header, mark_id, mark_order,
    document_status) and S3's default options; ``marks``, ``undecided`` and ``refusals`` map a
    page number to builders or reasons. S3's validator accepts it (asserted by the callers)."""
    hdr = S.header(RGB_RECORD, dependencies={"numpy": "2.5.5", "opencv": "4.14.0", "tessdata": {"eng": "a" * 64},
                                             "tesseract": "5.3.4"})
    pages = []
    for p in gt["pages"]:
        n, (w, h) = p["file_page"], p["frame_check"]["size_expected_pt"]
        reasons = sorted((refusals or {}).get(n, []))
        unresolved = "content-rotation-unresolved" in reasons
        frame = {"origin": "top-left", "unit": "pt", "width_pt": float(w), "height_pt": float(h), "width_px": 2481,
                 "height_px": 3508, "raster_dpi": 300, "pixel_sha256": _pix(gt, n),
                 "rotation_applied": p["frame_check"]["rotation_expected"],
                 "content_rotation": None if unresolved else 0, "content_rotation_conf": None if unresolved else 12.5,
                 "content_rotation_source": "orientation/1", "skew_deg": 0.0}
        if "word_order_check" in S.FRAME_KEYS:
            frame.update(word_order_rotation=None, word_order_source="reading2/1",
                         word_order_check=None if unresolved else "unavailable")
        page_marks = sorted((build(S, hdr, frame, n) for build in (marks or {}).get(n, [])), key=S.mark_order)
        held = sorted((build(S, hdr, frame, n) for build in (undecided or {}).get(n, [])), key=S.undecided_order)
        examined = {d: {"candidates": 0, "typed": 0, "undecided": 0, "dropped": {}} for d in S.EXAMINED_DETECTORS}
        for entry, key in [(mk, "typed") for mk in page_marks] + [(u, "undecided") for u in held]:
            examined[entry["detector"]][key] += 1
            examined[entry["detector"]]["candidates"] += 1
        pages.append({"page": n, "frame": frame, "marks": page_marks, "undecided": held, "examined": examined,
                      "refusals": [{"reason": r, "signals": {}} for r in reasons]})
    return {"schema": "marks/1", "source_sha256": gt["source"]["pdf_sha256"], **hdr, "pages": pages,
            "status": S.document_status(pages)}


def _marks_folder(root: Path, gt: dict, doc: dict, *, manifest_status="ok", artefact="written",
                  size_delta=0.0, record_mode="RGB", source=None) -> Path:
    """S1's perception folder around a marks/1 sidecar: a manifest whose pages carry S1's
    display-rgb record (the frame reference) and the sidecar as a written artefact, or not."""
    import hashlib

    pages = [{"page": p["file_page"], "width_pt": p["frame_check"]["size_expected_pt"][0] + size_delta,
              "height_pt": p["frame_check"]["size_expected_pt"][1],
              "rotation_applied": p["frame_check"]["rotation_expected"],
              "rasters": [{"role": "display-rgb", "mode": record_mode, "width_px": 2481, "height_px": 3508,
                           "raster_dpi": 300, "pixel_sha256": _pix(gt, p["file_page"])}]} for p in gt["pages"]]
    folder = root / "perception"
    (folder / "manifests").mkdir(parents=True)
    raw = json.dumps(doc, sort_keys=True).encode()
    sha = hashlib.sha256(raw).hexdigest()
    if artefact == "written":
        (folder / f"{sha}.marks.json").write_bytes(raw)
        art = {"role": "marks", "status": "written", "sha256": sha, "bytes": len(raw)}
    else:
        art = {"role": "marks", "status": artefact, "reason": "component-missing"}
    src = source or gt["source"]["pdf_sha256"]
    manifest = {"schema": "perception-manifest/1", "status": manifest_status, "source": {"sha256": src},
                "artefacts": [art], "pages": pages}
    (folder / "manifests" / f"{src}.{'0' * 64}.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def _adapt_marks(tmp_path, gt, doc, **kw) -> tuple[dict, dict]:
    folder = _marks_folder(tmp_path, gt, doc, **kw)
    assert E.main(["adapt", "--from", "marks1", "--inputs", str(folder), "--out", str(tmp_path / "pred")]) == 0
    pred = json.loads(next((tmp_path / "pred").glob("*.pred.json")).read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "pred" / "adapt_summary.json").read_text(encoding="utf-8"))
    return pred, summary


def test_marks1_adapter_copies_marks_and_counters(scan_doc, tmp_path):
    """GC43 Q1, Q4: a valid marks/1 → each page in S1's frame, its marks copied as written (S3's
    fields are scan-pred/1's mark), each page counter copied to counters[] with a null N kept
    null; no words, no tables, no abstention."""
    S = _marks_schema()
    gt = scan_doc("S07", "hard", 7).gt
    total = len(gt["pages"])
    doc = _marks_doc(S, gt, marks={1: [_stamp, _counter(1, total)], 2: [_counter(2, None)]})
    assert S.validate(doc) == []
    pred, summary = _adapt_marks(tmp_path, gt, doc)
    assert pred["abstentions"] == [] and pred["counters"] == [{"file_page": 1, "n": 1, "N": total},
                                                              {"file_page": 2, "n": 2, "N": None}]
    assert [p["file_page"] for p in pred["pages"]] == [p["page"] for p in doc["pages"]]
    for pp, mp in zip(pred["pages"], doc["pages"]):
        assert pp["marks"] == mp["marks"] and pp["words"] == [] and pp["tables"] == []
        assert pp["raster"] == {"role": "display-rgb", "mode": "RGB", "pixel_sha256": mp["frame"]["pixel_sha256"]}
        assert pp["frame"]["rotation_applied"] == mp["frame"]["rotation_applied"]
    assert pred["engine"]["configuration"] == f"marks/options-{doc['options_sha256'][:16]}"
    assert pred["engine"]["fingerprint"]["options_sha256"] == doc["options_sha256"]
    assert summary["undecided_total"] == {} and summary["synthetic"] is True
    # GC46 D8: counters[] is the page_counter marks' n and N, page by page
    assert pred["counters"] == [{"file_page": p["file_page"], "n": m["n"], "N": m["N"]}
                                for p in pred["pages"] for m in p["marks"] if m["kind"] == "page_counter"]


def test_marks1_adapter_abstains_where_s3_did_not_decide(scan_doc, tmp_path):
    """GC43 Q2: an undecided candidate is counted in adapt_summary.json (and, GC46 D1, copied to
    its page); a page S3 did not look at is absent and abstains with S3's reason; under
    content-rotation-unresolved the page keeps its marks and undecided entries, and abstains."""
    S = _marks_schema()
    gt = scan_doc("S07", "hard", 7).gt
    assert len(gt["pages"]) >= 2
    doc = _marks_doc(S, gt, marks={1: [_stamp]}, undecided={1: [_undecided_checkbox]},
                     refusals={1: ["content-rotation-unresolved"], 2: ["component-limit"]})
    assert S.validate(doc) == []
    pred, summary = _adapt_marks(tmp_path, gt, doc)
    assert sorted((a["file_page"], a["family"], a["reason"]) for a in pred["abstentions"]) == [
        (1, "marks", "content-rotation-unresolved"), (2, "marks", "component-limit")]
    pages = {p["file_page"]: p for p in pred["pages"]}
    assert 2 not in pages and pages[1]["marks"] == doc["pages"][0]["marks"]
    assert pred["counters"] == []
    sha = gt["source"]["pdf_sha256"]
    assert summary["undecided_per_page_and_detector"] == {sha: {"1": {"checkbox": 1}}}
    assert summary["undecided_total"] == {"checkbox": 1}
    assert pages[1]["undecided"] == doc["pages"][0]["undecided"] and len(pages[1]["undecided"]) == 1


def test_marks1_adapter_copies_undecided_in_marks1_order(scan_doc, tmp_path):
    """GC46 D1 (FREEZE_S4 :18 amended by Olivier): each page's undecided[] is copied as written, in
    marks/1's order, and still counted per page and detector in adapt_summary.json."""
    S = _marks_schema()
    gt = scan_doc("S07", "hard", 7).gt
    doc = _marks_doc(S, gt, marks={1: [_stamp]}, undecided={1: [_undecided_counter, _undecided_checkbox],
                                                              2: [_undecided_checkbox]})
    assert S.validate(doc) == []
    assert [u["detector"] for u in doc["pages"][0]["undecided"]] == ["checkbox", "counter"]  # S3's order
    pred, summary = _adapt_marks(tmp_path, gt, doc)
    assert pred["abstentions"] == []
    for pp, mp in zip(pred["pages"], doc["pages"]):
        assert pp["undecided"] == mp["undecided"]
    assert [len(p["undecided"]) for p in pred["pages"][:2]] == [2, 1]
    assert all(p["undecided"] == [] for p in pred["pages"][2:])
    sha = gt["source"]["pdf_sha256"]
    assert summary["undecided_per_page_and_detector"] == {sha: {"1": {"checkbox": 1, "counter": 1},
                                                                "2": {"checkbox": 1}}}


def test_scan_pred_undecided_has_marks1s_fields_both_ways():
    """GC46 D1: scan-pred/1's $defs/undecided is marks/1's UNDECIDED_FIELDS, neither more nor less,
    with S3's reasons and layers; the page field is optional."""
    S = _marks_schema()
    schema = json.loads((Path(__file__).parent / "ground_truth" / "scan_pred_v1.schema.json").read_text("utf-8"))
    d = schema["$defs"]["undecided"]
    assert tuple(d["required"]) == S.UNDECIDED_FIELDS and set(d["properties"]) == set(S.UNDECIDED_FIELDS)
    assert d["additionalProperties"] is False
    assert set(d["properties"]["reason"]["enum"]) == set(S.UNDECIDED_REASONS)
    assert tuple(d["properties"]["layer"]["enum"]) == S.LAYERS
    page = schema["$defs"]["page"]
    assert page["properties"]["undecided"]["items"] == {"$ref": "#/$defs/undecided"}
    assert "undecided" not in page["required"]


def test_scan_pred_mark_has_marks1s_fields_both_ways():
    """GC43 6a (GC46 follow-up): scan-pred/1's $defs/mark is the union of marks/1's fields over its
    kinds (S3's COMMON_FIELDS and KIND_FIELDS), neither more nor less, each kind's set included,
    with S3's enumerations. It requires only what scan_eval scores, which every kind carries."""
    S = _marks_schema()
    schema = json.loads((Path(__file__).parent / "ground_truth" / "scan_pred_v1.schema.json").read_text("utf-8"))
    d = schema["$defs"]["mark"]
    props = set(d["properties"])
    assert d["additionalProperties"] is False
    assert props == set(S.COMMON_FIELDS).union(*map(set, S.KIND_FIELDS.values()))
    assert set(S.KIND_FIELDS) == set(S.KINDS)
    for kind in S.KINDS:
        assert set(S.COMMON_FIELDS) | set(S.KIND_FIELDS[kind]) <= props, kind
    assert d["required"] == ["kind", "bbox", "polygon", "angle_deg"] and set(d["required"]) <= set(S.COMMON_FIELDS)
    enums = {k: v["enum"] for k, v in d["properties"].items() if "enum" in v}
    assert tuple(enums.pop("kind")) == S.KINDS and tuple(enums.pop("layer")) == S.LAYERS
    assert tuple(enums.pop("state")) == S.STATES and tuple(enums.pop("band")) == S.BANDS
    assert tuple(enums.pop("text_source")) == S.TEXT_SOURCES + (None,) and enums == {}


def test_scan_pred_undecided_entries_are_checked(scan_doc):
    """GC46 D1, without S3's module: a page without undecided[] stays valid; an entry is refused
    when its kind is not null, its reason is unknown, a field is missing or one is added."""
    validate = E._schema_validator("scan_pred_v1.schema.json")
    gt = scan_doc("S09", "clean", 20).gt
    pred = _marks_pred(gt)
    assert "undecided" not in pred["pages"][0] and not list(validate.iter_errors(pred))
    entry = {"kind": None, "reason": "checkbox-state-undecided", "detector": "checkbox", "detector_version": "1",
             "bbox": [1.0, 1.0, 9.0, 9.0], "polygon": [[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0]],
             "layer": "dark", "signals": {}}
    pred["pages"][0]["undecided"] = [entry]
    assert not list(validate.iter_errors(pred))
    for name, bad in [("kind", {**entry, "kind": "checkbox"}), ("reason", {**entry, "reason": "state-unclear"}),
                      ("missing", {k: v for k, v in entry.items() if k != "signals"}),
                      ("added", {**entry, "state": "selected"})]:
        pred["pages"][0]["undecided"] = [bad]
        assert list(validate.iter_errors(pred)), name


@pytest.mark.parametrize("case, expected", [
    ("size", "perception-frame-mismatch"), ("record-mode", "perception-frame-mismatch"),
    ("invalid", "schema-invalid"), ("source", "schema-invalid"),
    ("counter-n-zero", "schema-invalid"), ("counter-N-zero", "schema-invalid"),
    ("not-run", "marks-not-run: component-missing"), ("refused", "document-refused")])
def test_marks1_adapter_checks_the_sidecar_and_the_frame(scan_doc, tmp_path, case, expected):
    """GC43 Q1: S3's validator decides validity (a finding, or another PDF's sidecar, makes the
    document abstain with schema-invalid); each page is checked against S1's display-rgb record
    (FREEZE_S4 :20-25), the header's mode included; an unwritten sidecar abstains naming why.
    GC43 Q6: a page counter of 0, n or a printed N, is such a finding."""
    S = _marks_schema()
    gt = scan_doc("S01", "clean", 2).gt
    counter = {"counter-n-zero": [_counter(0, 12)], "counter-N-zero": [_counter(1, 0)]}.get(case, [])
    doc = _marks_doc(S, gt, marks={1: [_stamp] + counter})
    kw = {"size": {"size_delta": 0.5}, "record-mode": {"record_mode": "L"}, "source": {"source": "f" * 64},
          "not-run": {"artefact": "not-run"}, "refused": {"manifest_status": "refused"}}.get(case, {})
    if case == "invalid":
        doc["pages"][0]["marks"][0]["confidence"] = 0.5
    if case in ("invalid", "counter-n-zero", "counter-N-zero"):
        assert S.validate(doc)
    pred, _ = _adapt_marks(tmp_path, gt, doc, **kw)
    assert pred["pages"] == [] and pred["counters"] == []
    if expected == "perception-frame-mismatch":
        assert pred["abstentions"] == [{"file_page": p["file_page"], "family": "marks", "reason": expected}
                                       for p in gt["pages"]]
    else:
        assert pred["abstentions"] == [{"file_page": None, "family": "marks", "reason": expected}]


def test_marks1_contributes_no_words_and_is_never_scored_for_text_or_tables(scan_doc, tmp_path):
    """GC43 Q3: marks1 declares no CER granularity, and score withholds cer, id and table for it
    with the reason, instead of scoring an absence of words as misses."""
    S = _marks_schema()
    gt = scan_doc("S05", "clean", 5).gt
    assert "marks1" not in E.ADAPTER_RULE
    _adapt_marks(tmp_path, gt, _marks_doc(S, gt, marks={1: [_stamp]}))
    _write(tmp_path / "gt", f"{gt['document']['doc_id']}.gt.json", gt)
    code = E.main(["score", "--gt", str(tmp_path / "gt"), "--pred", str(tmp_path / "pred"), "--report",
                   str(tmp_path / "rep"), "--metrics", "cer,id,table"])
    rep = json.loads((tmp_path / "rep" / "report.json").read_text(encoding="utf-8"))
    assert code == 0 and sorted(rep["metrics_withheld"]) == ["cer", "id", "table"]
    assert all(why.startswith("marks1: ") for why in rep["metrics_withheld"].values())
    assert rep["metrics"] == {} and "display-rgb" in rep["rasters"]["marks1"]


# ----------------------------------------------------- 6b: the marks family (§5.5)


def _as_detection(m: dict) -> dict:
    """A detection that reads truth mark ``m`` exactly, under marks/1's field names."""
    d = {"kind": m["kind"], "bbox": list(m["bbox_scan_pt"]), "polygon": [list(q) for q in m["polygon_scan_pt"]],
         "angle_deg": m["angle_deg"]}
    if m["kind"] == "stamp":
        d["text"] = m["text"]
    if m["kind"] == "strike_through":
        d["segment"] = list(m["segment_pt"])
    if m["kind"] == "checkbox":
        d["state"] = m["state"]
    if m["kind"] == "page_counter":
        d["n"], d["N"] = m["n"], m["N"]
    return d


def _marks_pred(gt: dict) -> dict:
    """A marks1 prediction that finds every truth mark (SYNTHETIC)."""
    pred = _self_pred(gt, words_per_line=False)
    pred["engine"] = {"adapter": "marks1", "configuration": "marks/options-0000000000000000"}
    for pp, page in zip(pred["pages"], gt["pages"]):
        pp["raster"] = {"role": "display-rgb", "mode": "RGB", "pixel_sha256": "0" * 64}
        pp["marks"] = [_as_detection(m) for m in page["marks"]]
    return pred


def _scale(poly, f: float, dx: float = 0.0, dy: float = 0.0) -> list[list[float]]:
    cx, cy = sum(q[0] for q in poly) / len(poly), sum(q[1] for q in poly) / len(poly)
    return [[cx + f * (q[0] - cx) + dx, cy + f * (q[1] - cy) + dy] for q in poly]


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _truth_counts(gts) -> Counter:
    return Counter(m["kind"] for gt in gts for p in gt["pages"] for m in p["marks"])


def test_marks_geometry_known_answers():
    sq = _rect(0, 0, 10, 10)
    assert E.poly_intersection(sq, _rect(5, 5, 15, 15)) == pytest.approx(25.0)
    assert E.poly_intersection(sq[::-1], _rect(5, 5, 15, 15)[::-1]) == pytest.approx(25.0)
    assert E.poly_intersection(sq, _rect(20, 20, 30, 30)) == 0.0
    diamond = [(5, -2), (12, 5), (5, 12), (-2, 5)]  # |x-5| + |y-5| <= 7: the square less four corners of 4.5
    assert E.poly_intersection(sq, diamond) == pytest.approx(82.0)
    hull, taken = E._convex([(0, 0), (10, 10), (10, 0), (0, 10)])  # a bow-tie
    assert taken and abs(E._signed_area(hull)) == pytest.approx(100.0)
    assert E._convex(sq) == ([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)], False)
    assert [E.fold_angle(a) for a in (-90, 90, 135, -135, 180, 45)] == [90, 90, -45, 45, 0, 45]
    assert [E._bin(x, E.DL_BINS) for x in (None, 9.99, 10.0, 29.99, 30.0)] == \
        ["unmeasured", "0-10", "10-20", "20-30", "30+"]
    assert E._bin(50.0, E.DL_FINE) == "50+" and E._bin(45.0, E.ANGLE_BINS) == "45-90"
    # C5: one-to-one by decreasing key; the larger intersection wins the shared detection
    assert E._greedy([(1.0, 0, 0), (5.0, 1, 0), (3.0, 1, 1)]) == {1: 0}


def test_marks_strike_rule_is_symmetric():
    """C4: both endpoints within 2 pt of the truth line, projected overlap / the LONGER length ≥ 0.7."""
    truth = {"seg": [0.0, 0.0, 100.0, 0.0]}

    def ok(seg):
        return E.mark_pair("strike_through", truth, {"seg": seg}) is not None

    assert ok([0, 1, 75, 1]) and ok([100, -2, 25, -2])
    assert E.strike_overlap(truth["seg"], [0, 1, 150, 1])[1] == pytest.approx(100.0)
    assert not ok([0, 1, 150, 1])  # 100 / 150: refused (overlap / truth length would accept it)
    assert not ok([0, 2.5, 100, 2.5]) and not ok([0, 0, 60, 0])
    assert E.mark_pair("strike_through", {"seg": [5.0, 5.0, 5.0, 5.0]}, {"seg": [0, 0, 10, 0]}) is None


def test_marks_stamp_rule():
    """§5.5: coverage of the detection ≥ 0.5, of the truth ≥ 0.2, |Δα| ≤ 5° modulo 180°; a distractor
    (no angle) is hit without the angle condition (C7)."""
    hulls = Counter()

    def geom(poly, angle=None, truth=False):
        box = [min(q[0] for q in poly), min(q[1] for q in poly), max(q[0] for q in poly), max(q[1] for q in poly)]
        key = ("polygon_scan_pt", "bbox_scan_pt") if truth else ("polygon", "bbox")
        obj = {key[0]: poly, key[1]: box}
        if angle is not None:
            obj.update(kind="stamp", angle_deg=angle)
        return E._geom(obj, truth, hulls)

    t = geom(_rect(0, 0, 100, 40), 89.0, truth=True)
    assert E.mark_pair("stamp", t, geom(_rect(0, 0, 100, 40), -89.0)) == pytest.approx(4000.0)  # Δα = 2°
    assert E.mark_pair("stamp", t, geom(_rect(0, 0, 100, 40), 80.0)) is None
    assert E.mark_pair("stamp", t, geom(_rect(0, 0, 25, 40), 89.0)) == pytest.approx(1000.0)  # a fragment
    assert E.mark_pair("stamp", t, geom(_rect(0, 0, 15, 40), 89.0)) is None  # 0.15 of the truth
    assert E.mark_pair("stamp", t, geom(_rect(-100, -100, 200, 140), 89.0)) is None  # 4000 / 72000 of the detection
    distractor = geom(_rect(0, 0, 100, 40), truth=True)
    assert E.mark_pair("stamp", distractor, geom(_rect(0, 0, 100, 40), 37.0)) is not None
    assert not hulls


def test_marks_g4_cells_equal_the_generators(scan_doc):
    """C8: scan_eval's cells are its own code; they equal the generator's g4_cell on every layer,
    border, grey or colour page and bin edge, and on the G4 set's first documents."""
    for layer in ("light", "colour", "dark"):
        for bordered in (True, False):
            for grey in (True, False):
                page = {"degradations": [{"step": "greyscale"}] if grey else []}
                for dl in (None, 0.0, 9.99, 10.0, 19.99, 20.0, 29.99, 30.0, 84.0):
                    for kind in ("stamp", "signature_zone"):
                        mark = {"kind": kind, "layer": layer, "bordered": bordered, "contrast_dL_measured": dl}
                        assert E.g4_cell(mark, page) == G.g4_cell(mark, page), (layer, bordered, grey, dl, kind)
    seen = set()
    g4 = G.load_set(G.SET_G4_STAMPS)["documents"]
    for recipe in G.G4_CELLS:
        for split in G.SPLITS:
            d = next(d for d in g4 if d["recipe"] == recipe and d["split"] == split)
            for p in scan_doc(d["doc_id"]).gt["pages"]:
                for m in p["marks"]:
                    assert E.g4_cell(m, p) == G.g4_cell(m, p)
                    seen.add(E.g4_cell(m, p))
    assert {c.split("|")[0] for c in seen} >= {"light", "colour", "dark-bordered", "dark-unbordered",
                                                "colour-lost-to-grey-bordered", "colour-lost-to-grey-unbordered"}


MARK_DOCS = (("S11", "clean", 20), ("S09", "clean", 20), ("S08", "clean", 20), ("S10", "office", 10))


def test_marks_self_score_is_perfect(scan_doc):
    _needs_raster()
    gts = [scan_doc(*k).gt for k in MARK_DOCS]
    rep = E.score([("x", gt) for gt in gts], [("y", _marks_pred(gt)) for gt in gts], ["marks"])
    assert rep["metrics_not_run"] == [] and rep["metrics_withheld"] == {}
    mk = rep["metrics"]["marks"]
    want = _truth_counts(gts)
    # C1: recall for the four kinds; checkbox and page_counter are scored in their own families
    assert list(mk["kinds"]) == ["stamp", "redaction_box", "strike_through", "signature_zone"]
    assert set(mk["elsewhere"]) == {"checkbox", "page_counter"} and want["checkbox"] > 0
    assert {k for k in E.MARK_KINDS if want[k]} == set(E.MARK_KINDS)  # non-vacuous: every kind is drawn
    for kind in E.MARK_KINDS:
        b = mk["kinds"][kind]
        assert (b["recall"]["k"], b["recall"]["n"], b["scored_share"]["k"], b["scored_share"]["n"]) == (want[kind],) * 4
        assert b["abstained"] == {}
    st = mk["kinds"]["stamp"]
    assert st["recall_iou50"]["k"] == st["recall_iou30"]["k"] == want["stamp"] and st["duplicates"] == 0
    assert all(w["fp"] == 0 for ways in mk["false_positives"]["per_kind"].values() for w in ways.values())
    assert mk["false_positives"]["distractors"] and all(r["k"] == 0 for r in mk["false_positives"]["distractors"].values())
    t = mk["text_read"]
    assert t["em"]["k"] == t["em"]["n"] == want["stamp"] and t["cer"]["value"] == 0.0 and t["null_text"] == 0
    assert mk["confusion"]["matrix"] == {k: {k: want[k]} for k in want} and mk["confusion"]["unmatched_pred"] == {}
    assert mk["g4"]["pooled"]["n"] == 0 and mk["g4"]["n_below_35"] == list(E.G4_GATED)
    assert mk["under_page_mark"].startswith("not computed")
    assert mk["kinds"]["stamp"]["strata"]["mark_recipe"] and mk["kinds"]["stamp"]["strata"]["angle_bin"]


def test_marks_duplicate_is_neither_hit_nor_false_positive(scan_doc):
    """C6: a fragment inside a matched stamp is a duplicate; the same fragment elsewhere is a false positive."""
    _needs_raster()
    gt = scan_doc("S09", "clean", 20).gt
    n = _truth_counts([gt])["stamp"]
    for shift, dup, fp in ((0.0, 1, 0), (400.0, 0, 1)):
        pred = _marks_pred(gt)
        frag = copy.deepcopy(pred["pages"][0]["marks"][0])
        frag["polygon"] = _scale(frag["polygon"], 0.5, dy=shift)
        xs, ys = [q[0] for q in frag["polygon"]], [q[1] for q in frag["polygon"]]
        frag["bbox"] = [min(xs), min(ys), max(xs), max(ys)]
        pred["pages"][0]["marks"].append(frag)
        mk = E.score([("x", gt)], [("y", pred)], ["marks"])["metrics"]["marks"]
        st = mk["kinds"]["stamp"]
        assert (st["recall"]["k"], st["recall"]["n"], st["duplicates"]) == (n, n, dup), shift
        assert mk["false_positives"]["per_kind"]["stamp"]["all"]["fp"] == fp, shift
        assert sum(c["duplicates"] for c in st["strata"]["mark_recipe"].values()) == dup
    # C5: the IoU recalls are their own matchings: a fragment alone is a coverage hit, never an IoU hit
    pred = _marks_pred(gt)
    det = pred["pages"][0]["marks"][0]
    det["polygon"] = _scale(det["polygon"], 0.5)
    xs, ys = [q[0] for q in det["polygon"]], [q[1] for q in det["polygon"]]
    det["bbox"] = [min(xs), min(ys), max(xs), max(ys)]
    st = E.score([("x", gt)], [("y", pred)], ["marks"])["metrics"]["marks"]["kinds"]["stamp"]
    assert (st["recall"]["k"], st["recall_iou50"]["k"], st["recall_iou30"]["k"]) == (n, n - 1, n - 1)


def test_marks_abstentions_are_out_of_n_and_counted(scan_doc):
    """C3 and GC40 d3: a document or page abstention, a page absent from the prediction, and on
    content-rotation-unresolved the strike truth abstained while stamps are matched, their text apart."""
    _needs_raster()
    s11, s09, s10 = (scan_doc(*k).gt for k in (("S11", "clean", 20), ("S09", "clean", 20), ("S10", "office", 10)))
    strike_page = next(p["file_page"] for p in s11["pages"] if any(m["kind"] == "strike_through" for m in p["marks"]))
    p11 = _marks_pred(s11)
    p11["abstentions"].append({"file_page": strike_page, "family": "marks", "reason": E.ROTATION_UNRESOLVED})
    p09 = _marks_pred(s09)
    p09["abstentions"] += [{"file_page": 1, "family": "marks", "reason": E.ROTATION_UNRESOLVED},
                           {"file_page": 2, "family": "marks", "reason": "component-limit"}]
    p09["pages"] = [pp for pp in p09["pages"] if pp["file_page"] not in (2, 3)]
    p10 = _marks_pred(s10)
    p10["pages"] = []
    p10["abstentions"].append({"file_page": None, "family": "marks", "reason": "marks-not-run: component-missing"})
    rep = E.score([("a", s11), ("b", s09), ("c", s10)], [("x", p11), ("y", p09), ("z", p10)], ["marks"])
    mk = rep["metrics"]["marks"]

    def on(gt, n, kind):
        return sum(m["kind"] == kind for m in gt["pages"][n - 1]["marks"])

    stamp_abst = {"component-limit": on(s09, 2, "stamp"), "not-in-prediction": on(s09, 3, "stamp"),
                  "marks-not-run: component-missing": _truth_counts([s10])["stamp"]}
    assert mk["kinds"]["stamp"]["abstained"] == {k: v for k, v in stamp_abst.items() if v}
    scored = _truth_counts([s09])["stamp"] - on(s09, 2, "stamp") - on(s09, 3, "stamp")
    st = mk["kinds"]["stamp"]
    assert st["recall"]["k"] == st["recall"]["n"] == scored
    assert st["scored_share"]["n"] == scored + sum(stamp_abst.values())
    struck = on(s11, strike_page, "strike_through")
    sk = mk["kinds"]["strike_through"]
    assert sk["abstained"] == {E.ROTATION_UNRESOLVED: struck} and struck > 0
    assert sk["recall"]["n"] == _truth_counts([s11])["strike_through"] - struck
    assert mk["text_read"]["rotation_unresolved"] == on(s09, 1, "stamp") > 0
    assert mk["text_read"]["em"]["n"] == scored - on(s09, 1, "stamp")
    assert mk["false_positives"]["per_kind"]["strike_through"]["all"]["fp"] == 0


def test_marks_text_read_counts_empty_truth_and_null_apart(scan_doc):
    """C9: CER = Σ edits / Σ truth characters; a strict-empty truth text is left out and counted;
    a null predicted text is scored as empty and counted."""
    _needs_raster()
    gt = copy.deepcopy(scan_doc("S09", "clean", 20).gt)
    stamps = [m for p in gt["pages"] for m in p["marks"] if m["kind"] == "stamp"]
    assert len(stamps) >= 3
    stamps[0]["text"] = " \t "
    pred = _marks_pred(gt)
    dets = [m for pp in pred["pages"] for m in pp["marks"] if m["kind"] == "stamp"]
    dets[1]["text"] = None
    dets[2]["text"] = "#" + dets[2]["text"][1:]
    t = E.score([("x", gt)], [("y", pred)], ["marks"])["metrics"]["marks"]["text_read"]
    truths = [E.norm_strict(m["text"]) for m in stamps[1:]]
    assert (t["empty_truth"], t["null_text"]) == (1, 1)
    assert t["em"]["n"] == len(stamps) - 1 and t["em"]["k"] == len(stamps) - 3
    assert t["cer"]["chars"] == sum(len(x) for x in truths) and t["cer"]["edits"] == len(truths[0]) + 1


def test_marks_false_positives_are_attributed_in_the_truths_order(scan_doc):
    """C7: unmatched detections per kind on marked and unmarked pages; each attributed to the first
    distractor in the truth's order that it hits under its kind's rule (stamps without |Δα|), else none."""
    _needs_raster()
    gt = copy.deepcopy(scan_doc("S08", "clean", 20).gt)
    page = next(p for p in gt["pages"] if p["distractors"])
    d0 = page["distractors"][0]
    other = next(t for t in ("hatching", "punched_hole") if t != d0["distractor"])
    clone = {**copy.deepcopy(d0), "id": f"p{page['file_page']}-d99", "distractor": other}
    for order, expect in (("after", d0["distractor"]), ("before", other)):
        g = copy.deepcopy(gt)
        pg = next(p for p in g["pages"] if p["file_page"] == page["file_page"])
        pg["distractors"].insert(1 if order == "after" else 0, copy.deepcopy(clone))
        pred = _marks_pred(g)
        pp = next(p for p in pred["pages"] if p["file_page"] == page["file_page"])
        box, poly = d0["bbox_scan_pt"], d0["polygon_scan_pt"]
        pp["marks"] += [{"kind": "redaction_box", "bbox": list(box), "polygon": [list(q) for q in poly], "angle_deg": 0.0},
                        {"kind": "stamp", "bbox": list(box), "polygon": [list(q) for q in poly], "angle_deg": 37.0,
                         "text": "X"},
                        {"kind": "signature_zone", "bbox": [1.0, 1.0, 3.0, 3.0], "polygon": [[1, 1], [3, 1], [3, 3], [1, 3]],
                         "angle_deg": 0.0}]
        fpb = E.score([("x", g)], [("y", pred)], ["marks"])["metrics"]["marks"]["false_positives"]
        assert fpb["attribution"] == {"redaction_box": {expect: 1}, "stamp": {expect: 1},
                                      "signature_zone": {"none": 1}}, order
        assert fpb["distractors"][expect]["k"] == 1
        way = "marked" if pg["marks"] else "unmarked"
        assert fpb["per_kind"]["redaction_box"][way]["fp"] == fpb["per_kind"]["redaction_box"]["all"]["fp"] == 1


def test_marks_confusion_is_kind_agnostic(scan_doc):
    """C11: a redaction read as a stamp is a confusion pair, a redaction miss and a stamp false positive."""
    _needs_raster()
    gt = scan_doc("S11", "clean", 20).gt
    pred = _marks_pred(gt)
    det = next(m for pp in pred["pages"] for m in pp["marks"] if m["kind"] == "redaction_box")
    det.update(kind="stamp", text="X")
    mk = E.score([("x", gt)], [("y", pred)], ["marks"])["metrics"]["marks"]
    n = _truth_counts([gt])["redaction_box"]
    assert mk["confusion"]["matrix"]["redaction_box"] == {"redaction_box": n - 1, "stamp": 1}
    assert mk["kinds"]["redaction_box"]["recall"]["k"] == n - 1
    assert mk["false_positives"]["per_kind"]["stamp"]["all"]["fp"] == 1
    assert "seldom reach IoU 0.5" in mk["confusion"]["note"]


def test_marks_g4_block_counts_the_test_split_only(scan_doc):
    """C8 and Q7 (b): the G4 cells over the G4 set's test documents, scored marks only, pooled over
    the 7 gated cells; a calibration document stays out; a missed stamp lowers its cell."""
    _needs_raster()
    assert E.G4_GATED == ("light|10-20", "light|20-30", "light|30+", "colour|10-20", "colour|20-30", "colour|30+",
                          "dark-bordered|30+")  # FREEZE_S4 :29: 7 gated cells
    assert (E.G4_LIMITS, E.G4_NOT_GATED, E.G4_N_MIN) == (("light|0-10", "colour|0-10"), ("dark-unbordered|30+",), 35)
    g4 = G.load_set(G.SET_G4_STAMPS)["documents"]
    tests = [scan_doc(next(d for d in g4 if d["recipe"] == r and d["split"] == "test")["doc_id"]).gt for r in G.G4_CELLS]
    calib = scan_doc(next(d for d in g4 if d["recipe"] == "G4L" and d["split"] == "calibration")["doc_id"]).gt
    want = Counter(E.g4_cell(m, p) for gt in tests for p in gt["pages"] for m in p["marks"])
    preds = [_marks_pred(gt) for gt in tests + [calib]]
    cells = E.score([("x", gt) for gt in tests + [calib]], [("y", p) for p in preds], ["marks"])["metrics"]["marks"]["g4"]
    got = {c: r["n"] for c, r in cells["cells"].items() if r["n"]}
    assert got == dict(want) and all(cells["cells"][c]["k"] == n for c, n in want.items())
    gated = sum(n for c, n in want.items() if c in E.G4_GATED)
    assert (cells["pooled"]["k"], cells["pooled"]["n"]) == (gated, gated) and gated > 0
    assert set(cells["n_below_35"]) == set(E.G4_GATED)
    assert cells["cells"]["dark-unbordered|30+"]["status"] == "not gated (R10, Q1)"
    assert cells["cells"]["light|0-10"]["status"] == "limit"
    miss = next(c for c in want if c in E.G4_GATED)
    for gt, pred in zip(tests, preds):
        for pp, page in zip(pred["pages"], gt["pages"]):
            keep = [d for d, m in zip(pp["marks"], page["marks"]) if E.g4_cell(m, page) != miss]
            if len(keep) < len(pp["marks"]):
                pp["marks"] = keep
                break
        else:
            continue
        break
    cells = E.score([("x", gt) for gt in tests], [("y", p) for p in preds[:-1]], ["marks"])["metrics"]["marks"]["g4"]
    assert cells["cells"][miss]["k"] == want[miss] - 1 and cells["pooled"]["k"] == gated - 1


def test_marks_report_md_and_gate_paths(scan_doc, tmp_path):
    _needs_raster()
    gt = scan_doc("S09", "clean", 20).gt
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"schema": "scan-gate/1", "rules": [
        {"path": "metrics.marks.kinds.stamp.recall.value", "min": 0.95}]}), encoding="utf-8")
    code, rep = _run(tmp_path, [gt], [_marks_pred(gt)], "--metrics", "marks", "--gate", str(gate))
    assert code == 0 and rep["gate"]["failed"] == []
    md = (tmp_path / "report" / "report.md").read_text(encoding="utf-8")
    assert md == E.render_md(rep) and "## Marks (§5.5)" in md and "LONGER" in md
    gate.write_text(json.dumps({"schema": "scan-gate/1", "rules": [
        {"path": "metrics.marks.g4.pooled.value", "min": 0.95}]}), encoding="utf-8")
    code, rep = _run(tmp_path / "2", [gt], [_marks_pred(gt)], "--metrics", "marks", "--gate", str(gate))
    assert code == 1 and rep["gate"]["failed"] == ["metrics.marks.g4.pooled.value: no value"]


def test_marks_are_not_a_default_family(scan_doc, tmp_path):
    """C2: without --metrics, score runs cer, id and table only, even on a prediction that carries marks."""
    _needs_raster()
    assert E.DEFAULT_METRICS == ("cer", "id", "table")
    gt = scan_doc("S09", "clean", 20).gt
    code, rep = _run(tmp_path, [gt], [_marks_pred(gt)])
    assert code == 0 and rep["metrics_asked"] == ["cer", "id", "table"] and "marks" not in rep["metrics"]


# ------------------------------------------------- 6c: the checkbox family (§5.6)


def _held(m: dict, reason: str = "checkbox-state-undecided", detector: str = "checkbox") -> dict:
    """A scan-pred/1 undecided entry on truth mark ``m``'s box (GC46 D1)."""
    return {"kind": None, "reason": reason, "detector": detector, "detector_version": "1",
            "bbox": list(m["bbox_scan_pt"]), "polygon": [list(q) for q in m["polygon_scan_pt"]], "layer": "dark",
            "signals": {}}


def _shifted(d: dict, dx: float) -> dict:
    out = dict(d)
    out["bbox"] = [d["bbox"][0] + dx, d["bbox"][1], d["bbox"][2] + dx, d["bbox"][3]]
    out["polygon"] = [[q[0] + dx, q[1]] for q in d["polygon"]]
    return out


def _boxes_page(gt: dict) -> tuple[int, list[dict]]:
    page = next(p for p in gt["pages"] if sum(m["kind"] == "checkbox" for m in p["marks"]) >= 4)
    return page["file_page"], [m for m in page["marks"] if m["kind"] == "checkbox"]


def test_checkbox_two_pass_known_answers():
    """GC46 N58: the decided pass is the marks family's matching; undecided entries take the boxes still
    free, so an undecided entry in a box a decided mark holds is a duplicate, whatever its intersection."""
    def g(x0, y0, x1, y1):
        return {"box": [x0, y0, x1, y1], "centre": ((x0 + x1) / 2, (y0 + y1) / 2)}
    tg = [g(0, 0, 10, 10), g(20, 0, 30, 10), g(40, 0, 50, 10)]
    dg = [g(2, 2, 12, 12), g(21, 1, 29, 9), g(100, 0, 110, 10)]  # truth 0 (inter 64), truth 1 (64), none
    ug = [g(0, 0, 10, 10), g(40, 0, 50, 10), g(41, 1, 49, 9)]  # truth 0 (100, taken), truth 2 (100), truth 2 (64)
    dec, und = E.match_two_pass(tg, dg, ug, "checkbox")
    assert dec == {0: 0, 1: 1} and und == {2: 1}
    assert dec == E._greedy((k, i, j) for i in range(3) for j in range(3)
                            if (k := E.mark_pair("checkbox", tg[i], dg[j])) is not None)
    side = Counter()
    boxes = [tg[i]["box"] for i in (*dec, *und)]
    E._beside(side, "decided", dg, set(dec.values()), boxes)
    E._beside(side, "undecided", ug, set(und.values()), boxes)
    assert side == {"decided_unmatched": 1, "undecided_duplicate": 2}


def test_checkbox_self_score_is_perfect(scan_doc):
    _needs_raster()
    gts = [scan_doc(*k).gt for k in MARK_DOCS]
    rep = E.score([("x", gt) for gt in gts], [("y", _marks_pred(gt)) for gt in gts], ["checkbox"])
    cb = rep["metrics"]["checkbox"]
    n = _truth_counts(gts)["checkbox"]
    sel = sum(m["state"] == "selected" for gt in gts for p in gt["pages"] for m in p["marks"] if m["kind"] == "checkbox")
    assert n >= 16 and 0 < sel < n
    assert cb["detection_recall"] == E.rate(n, n) and cb["state_accuracy"] == E.rate(n, n) and cb["undecided"] == 0
    assert cb["scored_share"] == E.rate(n, n) and cb["abstained"] == {}
    assert cb["confusion"] == {"selected": {"selected": sel, "unselected": 0, "undecided": 0, "unmatched": 0},
                               "unselected": {"selected": 0, "unselected": n - sel, "undecided": 0, "unmatched": 0}}
    assert cb["beside"] == dict.fromkeys(E.CHECKBOX_BESIDE, 0)
    st = cb["strata"]
    assert sum(c["detection_recall"]["n"] for c in st["tick_style"].values()) == n
    assert set(st["tick_style"]) == {"check", "cross", "fill", "scribble", "none"}
    assert st["touching"]["touching"]["detection_recall"]["n"] >= 1 and st["truth_state"]["selected"]["detection_recall"]["n"] == sel


def test_checkbox_undecided_counts_as_detected_never_as_a_state(scan_doc):
    """D3 and N58: a box held only by an undecided entry is detected and undecided, out of the accuracy;
    a decided wrong state is scored even when an undecided entry sits in the same box (a duplicate);
    an undecided entry whose centre lies in no box is unmatched."""
    _needs_raster()
    gt = scan_doc("S08", "clean", 20).gt
    n_page, boxes = _boxes_page(gt)
    pred = _marks_pred(gt)
    pp = next(p for p in pred["pages"] if p["file_page"] == n_page)
    dets = [m for m in pp["marks"] if m["kind"] == "checkbox"]
    pp["marks"] = [m for m in pp["marks"] if m is not dets[0]]  # box 0: undecided only
    flip = {"selected": "unselected", "unselected": "selected"}
    dets[1]["state"] = flip[boxes[1]["state"]]  # box 1: decided, wrong, with an undecided entry beside
    far = _held(boxes[2])
    far["bbox"] = [b + 500.0 if k % 2 == 0 else b for k, b in enumerate(far["bbox"])]
    pp["undecided"] = [_held(boxes[0]), _held(boxes[1]), far, _held(boxes[3], "counter-unparsed", "counter")]
    rep = E.score([("x", gt)], [("y", pred)], ["checkbox"])
    cb = rep["metrics"]["checkbox"]
    n = _truth_counts([gt])["checkbox"]
    assert cb["detection_recall"] == E.rate(n, n) and cb["undecided"] == 1
    assert cb["state_accuracy"] == E.rate(n - 2, n - 1)
    assert cb["confusion"][boxes[0]["state"]]["undecided"] == 1
    assert cb["confusion"][boxes[1]["state"]][flip[boxes[1]["state"]]] == 1
    assert cb["beside"] == {"decided_unmatched": 0, "decided_duplicate": 0, "undecided_unmatched": 1,
                            "undecided_duplicate": 1}


def test_checkbox_abstentions_are_out_of_n_and_unresolved_is_matched(scan_doc):
    """D4: a page abstention and a page absent from the prediction leave the checkboxes out of n,
    counted by reason; on content-rotation-unresolved a checkbox is matched."""
    _needs_raster()
    gt = scan_doc("S08", "clean", 20).gt
    pages = [p["file_page"] for p in gt["pages"] if any(m["kind"] == "checkbox" for m in p["marks"])]
    assert len(pages) >= 2
    pred = _marks_pred(gt)
    pred["abstentions"] += [{"file_page": pages[0], "family": "marks", "reason": E.ROTATION_UNRESOLVED},
                            {"file_page": pages[1], "family": "marks", "reason": "component-limit"}]
    pred["pages"] = [p for p in pred["pages"] if p["file_page"] != pages[1]]
    on = {p["file_page"]: sum(m["kind"] == "checkbox" for m in p["marks"]) for p in gt["pages"]}
    cb = E.score([("x", gt)], [("y", pred)], ["checkbox"])["metrics"]["checkbox"]
    n = _truth_counts([gt])["checkbox"]
    assert cb["abstained"] == {"component-limit": on[pages[1]]}
    assert cb["detection_recall"] == E.rate(n - on[pages[1]], n - on[pages[1]])
    assert cb["scored_share"] == E.rate(n - on[pages[1]], n)


def test_checkbox_agrees_with_the_marks_false_positives(scan_doc):
    """GC46 N58: the decided pass is the marks family's matching, so the marks family's checkbox false
    positives = decided_unmatched + decided_duplicate, on every page way."""
    _needs_raster()
    gt = scan_doc("S08", "clean", 20).gt
    n_page, boxes = _boxes_page(gt)
    pred = _marks_pred(gt)
    pp = next(p for p in pred["pages"] if p["file_page"] == n_page)
    dets = [m for m in pp["marks"] if m["kind"] == "checkbox"]
    pp["marks"] += [_shifted(dets[0], 1.0), _shifted(dets[1], 0.5), _shifted(dets[2], 400.0)]
    pp["undecided"] = [_held(boxes[3])]
    rep = E.score([("x", gt)], [("y", pred)], ["marks", "checkbox"])
    fp = rep["metrics"]["marks"]["false_positives"]["per_kind"]["checkbox"]["all"]["fp"]
    beside = rep["metrics"]["checkbox"]["beside"]
    assert (beside["decided_duplicate"], beside["decided_unmatched"]) == (2, 1)
    assert fp == beside["decided_unmatched"] + beside["decided_duplicate"] == 3
    assert beside["undecided_duplicate"] == 1


def test_checkbox_report_md_and_gate_paths(scan_doc, tmp_path):
    _needs_raster()
    gt = scan_doc("S08", "clean", 20).gt
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"schema": "scan-gate/1", "rules": [
        {"path": "metrics.checkbox.detection_recall.value", "min": 0.95},
        {"path": "metrics.checkbox.state_accuracy.value", "min": 0.98}]}), encoding="utf-8")
    code, rep = _run(tmp_path, [gt], [_marks_pred(gt)], "--metrics", "marks,checkbox", "--gate", str(gate))
    assert code == 0 and rep["gate"]["failed"] == []
    md = (tmp_path / "report" / "report.md").read_text(encoding="utf-8")
    assert md == E.render_md(rep) and "## Checkboxes (§5.6)" in md and "N58" in md
    ref = rep["metrics"]["checkbox"]["reference"]
    assert (ref["detection_recall"], ref["state_accuracy"]) == (0.95, 0.98) and "no gate" in ref["note"]


# ---------------------------------------- 6c: the pages family, counters (§5.7)

# only S01-S04, S12 and S16 print page counters; S12 p1 holds the one R14 (unreadable) counter
COUNTER_DOCS = (("S01", "clean", 20), ("S12", "clean", 20), ("S16", "clean", 20))


def _counter_pages(gts, *, printed_N: bool = True):
    """(document index, file_page, truth counter) for every page whose counter prints N (or not)."""
    return [(x, p["file_page"], m) for x, gt in enumerate(gts) for p in gt["pages"] for m in p["marks"]
            if m["kind"] == "page_counter" and (m["N"] is not None) == printed_N and m["readable"]]


def _pred_page(pred: dict, n: int) -> dict:
    return next(p for p in pred["pages"] if p["file_page"] == n)


def _counter_det(pp: dict) -> dict:
    return next(m for m in pp["marks"] if m["kind"] == "page_counter")


def test_counter_outcome_known_answers():
    """GC46 N59: wrong, then abstained, then right; the four known answers first."""
    assert E.counter_outcome(3, 10, 8, None) == "wrong"
    assert E.counter_outcome(3, 10, 3, None) == "abstained"
    assert E.counter_outcome(3, None, 3, None) == "right"
    assert E.counter_outcome(3, None, 3, 10) == "wrong"
    assert E.counter_outcome(3, 10, 3, 10) == "right"
    assert E.counter_outcome(3, 10, None, 10) == "abstained"
    assert E.counter_outcome(3, 10, None, 9) == "wrong"
    assert E.counter_outcome(3, 10, None, None) == "abstained"


def test_pages_self_score_is_perfect_and_missing_pages_are_never_read(scan_doc):
    _needs_raster()
    gts = [scan_doc(*k).gt for k in COUNTER_DOCS]
    assert all(sum(m["kind"] == "page_counter" for m in p["marks"]) <= 1 for gt in gts for p in gt["pages"])
    preds = [_marks_pred(gt) for gt in gts]
    rep = E.score([("x", gt) for gt in gts], [("y", p) for p in preds], ["pages"])
    pg = rep["metrics"]["pages"]
    c = pg["counters"]
    n = _truth_counts(gts)["page_counter"]
    r14 = sum(not m["readable"] for gt in gts for p in gt["pages"] for m in p["marks"] if m["kind"] == "page_counter")
    assert n > 10 and r14 == 1
    assert c["accuracy"] == E.rate(n, n) and (c["right"], c["wrong"], c["missed"], c["abstained_reads"]) == (n, 0, 0, 0)
    assert c["accuracy_readable"] == E.rate(n - r14, n - r14) and c["r14_unreadable"]["right"] == r14
    assert c["abstained"] == {} and c["beside"] == dict.fromkeys(E.CHECKBOX_BESIDE, 0)
    assert "n-of-N" in c["strata"]["N_printed"] and set(c["strata"]["readable"]) == {"readable", "unreadable"}
    assert all(pg[k].startswith("not computed") for k in ("missing_pages", "operations", "continuation"))
    assert pg["supplied"] == {"marks1": ["counters"]}
    preds[0]["missing_pages"] = [{"sequence_id": "main", "n": 99}]
    again = E.score([("x", gt) for gt in gts], [("y", p) for p in preds], ["pages"])["metrics"]["pages"]
    assert again == pg  # an adapter's missing_pages[] is never read (D7)


def test_pages_outcomes_follow_the_ordered_clauses(scan_doc):
    """D8, D9 (N59): a wrong n, an N not read where printed, a counter not found (a checkbox's
    undecided entry over it is no counter candidate), a counter-unparsed entry alone, and a
    counter-unparsed entry beside a decided read (the read is scored)."""
    _needs_raster()
    gts = [scan_doc(*k).gt for k in COUNTER_DOCS]
    preds = [_marks_pred(gt) for gt in gts]
    cases = _counter_pages(gts)[:5]
    assert len(cases) == 5
    (x0, p0, t0), (x1, p1, t1), (x2, p2, t2), (x3, p3, t3), (x4, p4, t4) = cases
    _counter_det(_pred_page(preds[x0], p0))["n"] = t0["n"] + 1  # wrong
    _counter_det(_pred_page(preds[x1], p1))["N"] = None  # abstained
    for x, n in ((x2, p2), (x3, p3)):  # missed; abstained (unparsed only)
        pp = _pred_page(preds[x], n)
        pp["marks"] = [m for m in pp["marks"] if m["kind"] != "page_counter"]
    _pred_page(preds[x2], p2)["undecided"] = [_held(t2)]  # checkbox-state-undecided: not a counter candidate
    _pred_page(preds[x3], p3)["undecided"] = [_held(t3, "counter-unparsed", "counter")]
    pp4 = _pred_page(preds[x4], p4)
    _counter_det(pp4)["n"] = t4["n"] + 2  # wrong, with an unparsed entry in the same box: a duplicate
    pp4["undecided"] = [_held(t4, "counter-unparsed", "counter")]
    c = E.score([("x", gt) for gt in gts], [("y", p) for p in preds], ["pages"])["metrics"]["pages"]["counters"]
    n = _truth_counts(gts)["page_counter"]
    assert (c["wrong"], c["abstained_reads"], c["missed"], c["right"]) == (2, 2, 1, n - 5)
    assert c["accuracy"] == E.rate(n - 5, n - 2)
    assert c["beside"]["undecided_duplicate"] == 1 and c["beside"]["undecided_unmatched"] == 0


def test_pages_unresolved_abstains_on_both_sides(scan_doc):
    """D10: on content-rotation-unresolved the truth counter is abstained and a counter read there is
    not scored, in this family as in the marks family's false positives."""
    _needs_raster()
    gt = scan_doc("S01", "clean", 20).gt
    page = next(p for p in gt["pages"] if any(m["kind"] == "page_counter" for m in p["marks"]))
    pred = _marks_pred(gt)
    pp = _pred_page(pred, page["file_page"])
    pp["marks"].append(_shifted(_counter_det(pp), 300.0))
    pred["abstentions"].append({"file_page": page["file_page"], "family": "marks", "reason": E.ROTATION_UNRESOLVED})
    rep = E.score([("x", gt)], [("y", pred)], ["marks", "pages"])
    c = rep["metrics"]["pages"]["counters"]
    n = _truth_counts([gt])["page_counter"]
    assert c["abstained"] == {E.ROTATION_UNRESOLVED: 1} and c["accuracy"] == E.rate(n - 1, n - 1)
    assert c["beside"] == dict.fromkeys(E.CHECKBOX_BESIDE, 0)
    assert rep["metrics"]["marks"]["false_positives"]["per_kind"]["page_counter"]["all"]["fp"] == 0


def test_pages_agree_with_the_marks_false_positives(scan_doc):
    """GC46 N58 for counters: the marks family's page_counter false positives = decided_unmatched +
    decided_duplicate."""
    _needs_raster()
    gt = scan_doc("S01", "clean", 20).gt
    page = next(p for p in gt["pages"] if any(m["kind"] == "page_counter" for m in p["marks"]))
    pred = _marks_pred(gt)
    pp = _pred_page(pred, page["file_page"])
    det = _counter_det(pp)
    pp["marks"] += [_shifted(det, 1.0), _shifted(det, 300.0)]
    rep = E.score([("x", gt)], [("y", pred)], ["marks", "pages"])
    fp = rep["metrics"]["marks"]["false_positives"]["per_kind"]["page_counter"]["all"]["fp"]
    b = rep["metrics"]["pages"]["counters"]["beside"]
    assert (b["decided_duplicate"], b["decided_unmatched"]) == (1, 1)
    assert fp == b["decided_unmatched"] + b["decided_duplicate"] == 2


def test_pages_report_md_and_gate_paths(scan_doc, tmp_path):
    _needs_raster()
    gt = scan_doc("S12", "clean", 20).gt
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"schema": "scan-gate/1", "rules": [
        {"path": "metrics.pages.counters.accuracy.value", "min": 1.0},
        {"path": "metrics.pages.counters.accuracy_readable.value", "min": 1.0}]}), encoding="utf-8")
    code, rep = _run(tmp_path, [gt], [_marks_pred(gt)], "--metrics", "pages", "--gate", str(gate))
    assert code == 0 and rep["gate"]["failed"] == []
    md = (tmp_path / "report" / "report.md").read_text(encoding="utf-8")
    assert md == E.render_md(rep) and "## Pages (§5.7): counters" in md and "N59" in md and "R14 unreadable" in md

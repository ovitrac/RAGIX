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
from pathlib import Path

import pytest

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
    code, rep = _run(tmp_path, [gt], [_self_pred(gt)], "--gate", str(gate), "--metrics", "cer,id,marks")
    assert code == 1 and rep["gate"]["failed"]
    assert rep["metrics_not_run"] == ["marks"]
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


def test_marks1_adapter_abstains_where_s3_did_not_decide(scan_doc, tmp_path):
    """GC43 Q2: an undecided candidate is counted in adapt_summary.json, never in scan-pred/1; a
    page S3 did not look at is absent and abstains with S3's reason; under
    content-rotation-unresolved the page keeps its marks and abstains."""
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
    assert "undecided" not in json.dumps(pred)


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

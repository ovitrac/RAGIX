"""tools/scan_eval.py (WP-SCAN, lane S4): CER and identifier EM, refusals, the
report and the gate. Every input is SYNTHETIC.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

P-S4.12 (order), P-S4.13 (self-score, empty prediction), P-S4.14 (known
answers), P-S4.24 (scan_eval's own CER equals the generator's), P-S4.28 (a
180° frame difference is refused). Tests that call ``score`` need S1's
``ragix_kernels.perceive.raster`` (FRAME_TOL_PT, F5); they skip where it is not
importable and run on the integration branch.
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
    code, rep = _run(tmp_path, [gt], [_self_pred(gt)], "--gate", str(gate), "--metrics", "cer,id,table")
    assert code == 1 and rep["gate"]["failed"]
    assert rep["metrics_not_run"] == ["table"]
    md = (tmp_path / "report" / "report.md").read_text(encoding="utf-8")
    assert md == E.render_md(rep) and md.startswith("# SYNTHETIC")

"""
perceive_docling — the manifest: page facts, events, artefacts, refusals, core and run.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

FREEZE_S1 §1-§2, S1 draft §3.2-§3.4, INTERFACES GC4-GC7; P-S1.16, P-S1.17, P-S1.18.
Synthetic page facts only.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from ragix_kernels.perceive import manifest as M
from ragix_kernels.perceive.manifest import (
    artefact_entry,
    core_bytes,
    events,
    manifest_bytes,
    manifest_core,
    manifest_name,
    ocr_block,
    orientation_agreement,
    osd_block,
    redact,
    refusal,
    resolve_options,
    run_section,
    strict,
)

ROOT = Path(__file__).resolve().parents[2]
SHA = "0" * 64
OPTIONS = resolve_options({"ocr": {"langs": ["fra", "eng"]}})


def _call(region, status="ok", rotation=0):
    call = {"region": region, "box": [10.0 * region, 20.0, 10.0 * region + 5, 30.0],
            "image_px": [15, 30], "status": status}
    if status == "ok":
        call.update(content_rotation=rotation, confidence=1.5)
    return call


def _orientation(rotation=0, status="ok"):
    return {"schema": M.ORIENTATION_SCHEMA, "content_rotation": rotation if status == "ok" else None,
            "status": status}


def _page(n, calls=(), orientation=None, status="perceived", region_failed=0):
    osd = osd_block(calls)
    orientation = orientation or _orientation()
    return {"page": n, "status": status, "osd": osd, "orientation": orientation,
            "orientation_agreement": orientation_agreement(osd, orientation),
            "ocr_region_failed": region_failed}


# ------------------------------------------------------------------ osd and agreement (§3.3, GC7)

def test_osd_block_of_the_draft_example():
    osd = osd_block([_call(0), _call(1), _call(2), _call(3, "failed")])
    assert {k: osd[k] for k in ("regions", "ok", "failed", "angles", "osd_rotation", "osd_resolved")} == \
        {"regions": 4, "ok": 3, "failed": 1, "angles": {"0": 3}, "osd_rotation": 0, "osd_resolved": False}
    assert osd["region_frame"] == {"origin": "top-left", "unit": "pt", "frame": "docling-page (displayed)"}
    assert "content_rotation" not in osd["calls"][3] and "confidence" not in osd["calls"][3]


def test_gc7_a_page_without_region_is_not_resolved():
    osd = osd_block([])
    assert osd == {"regions": 0, "ok": 0, "failed": 0, "angles": {}, "osd_rotation": None,
                   "osd_resolved": False, "region_frame": dict(M.OSD_REGION_FRAME), "calls": []}


def test_osd_resolved_needs_every_region_ok_and_one_angle():
    assert osd_block([_call(0, rotation=90), _call(1, rotation=90)])["osd_resolved"] is True
    mixed = osd_block([_call(0, rotation=90), _call(1, rotation=0)])
    assert mixed["osd_rotation"] is None and mixed["osd_resolved"] is False
    assert mixed["angles"] == {"90": 1, "0": 1}


def test_osd_confidence_is_strict():
    assert osd_block([dict(_call(0), confidence=math.nan)])["calls"][0]["confidence"] is None


@pytest.mark.parametrize("calls,orientation,page,lists", [
    ([_call(0), _call(1), _call(2), _call(3, "failed")], _orientation(0), "unresolved", ([0, 1, 2], [], [3])),
    ([_call(0), _call(1)], _orientation(0), "agree", ([0, 1], [], [])),
    ([_call(0, rotation=90), _call(1, rotation=90)], _orientation(0), "disagree", ([], [0, 1], [])),
    ([_call(0, rotation=90), _call(1, rotation=0)], _orientation(0), "unresolved", ([1], [0], [])),
    ([_call(0), _call(1)], _orientation(status="failed"), "unresolved", ([], [0, 1], [])),
    ([_call(0)], _orientation(status="refused"), "unresolved", ([], [0], [])),
    ([], _orientation(0), None, ([], [], [])),
    ([], _orientation(status="failed"), None, ([], [], [])),
])
def test_orientation_agreement_is_complete_and_never_corrects(calls, orientation, page, lists):
    osd = osd_block(calls)
    agreement = orientation_agreement(osd, orientation)
    assert agreement == {"page": page, "agree": lists[0], "disagree": lists[1], "unresolved": lists[2]}
    assert agreement["page"] in M.AGREEMENT_PAGE
    assert sorted(lists[0] + lists[1] + lists[2]) == [c["region"] for c in calls]
    assert osd_block(calls) == osd, "the reading corrects nothing"


# ------------------------------------------------------------------ events (GC5)

def test_gc5_every_event_is_present_and_a_sum_over_pages():
    pages = [_page(1, [_call(0), _call(1, "failed")], region_failed=2),
             _page(2, [_call(0, "failed"), _call(1, "failed")], _orientation(status="refused")),
             {"page": 3, "status": "not-perceived"}]
    reading2 = [{"page": 1, "status": "read"}, {"page": 2, "status": "refused"},
                {"page": 3, "status": "failed"}]
    assert events(pages, reading2) == {"orientation-unresolved": 3, "ocr-region-failed": 2,
                                       "page-not-perceived": 1, "reading2-page-refused": 2,
                                       "orientation-refused": 1}
    assert events(pages)["reading2-page-refused"] == 0
    assert tuple(events([])) == M.EVENT_NAMES and set(events([]).values()) == {0}


# ------------------------------------------------------------------ artefacts (F9, E3)

def test_written_artefacts_carry_their_schema_or_none():
    for role, schema in (("docling", "DoclingDocument/1.11.0"), ("reading2", "reading2/1"),
                         ("marks", "marks/1")):
        assert artefact_entry(role, "written", sha256=SHA, size=3)["schema"] == schema
    assert "schema" not in artefact_entry("confidence", "written", sha256=SHA, size=3)
    facts = {"raster_role": "display-l", "page": 2, "pixel_sha256": "1" * 64}
    assert artefact_entry("raster", "written", sha256=SHA, size=3, raster=facts) == {
        "role": "raster", "status": "written", "sha256": SHA, "bytes": 3,
        "raster_role": "display-l", "page": 2, "pixel_sha256": "1" * 64}


@pytest.mark.parametrize("role,facts", [
    ("raster", None),
    ("docling", {"raster_role": "display-l", "page": 1, "pixel_sha256": "1" * 64}),
    ("raster", {"raster_role": "display-cmyk", "page": 1, "pixel_sha256": "1" * 64}),
    ("raster", {"raster_role": "display-l", "page": 1}),
])
def test_raster_facts_belong_to_a_written_raster_and_are_closed(role, facts):
    with pytest.raises(ValueError):
        artefact_entry(role, "written", sha256=SHA, size=3, raster=facts)


@pytest.mark.parametrize("status,reason", [("failed", "library-error"), ("failed", "invalid-output"),
                                           ("not-run", "disabled"), ("not-run", "component-missing")])
def test_failed_and_not_run_take_a_closed_reason(status, reason):
    entry = artefact_entry("marks", status, reason=reason, detail="boom in /opt/lib/x.py line 3")
    assert entry == {"role": "marks", "status": status, "reason": reason,
                     "detail": "boom in <path> line 3"}


@pytest.mark.parametrize("kwargs", [
    {"role": "marks", "status": "written"},
    {"role": "marks", "status": "failed", "reason": "disabled"},
    {"role": "marks", "status": "not-run", "reason": "library-error"},
    {"role": "marks", "status": "skipped", "reason": "disabled"},
    {"role": "thumbnail", "status": "written", "sha256": SHA, "size": 1},
    {"role": "marks", "status": "failed", "reason": "library-error", "sha256": SHA, "size": 1},
])
def test_artefact_entries_outside_the_vocabulary_are_refused(kwargs):
    with pytest.raises(ValueError):
        artefact_entry(kwargs.pop("role"), kwargs.pop("status"), **kwargs)


# ------------------------------------------------------------------ refusals (§3.4, P-S1.18)

REACHABLE = {
    "perception-unavailable": {"component": "docling", "missing": "opencv-python-headless"},
    "perception-model-mismatch": {"repo_id": "r/x", "file": "f", "expected": "e", "found": None},
    "perception-network-attempt": {"kind": "socket", "count": 1},
    "perception-timeout": {"timeout_s": 600},
    "perception-failed": {"status": "failure", "errors": ["cannot open /tmp/x/a.pdf"]},
    "unsupported-format": {"detected": "docx"},
    "unreadable-file": {"detail": "encrypted"},
}


def test_every_refusal_of_the_closed_set_is_reachable():
    assert set(REACHABLE) == set(M.REFUSALS)
    for reason, signals in REACHABLE.items():
        assert refusal(reason, **signals)["reason"] == reason
    by_reason = refusal("perception-unavailable", component="osd-trace", reason="wrap failed")
    assert by_reason["signals"] == {"component": "osd-trace", "reason": "wrap failed"}
    assert refusal("perception-failed", **REACHABLE["perception-failed"])["signals"]["errors"] == \
        ["cannot open <path>"]


@pytest.mark.parametrize("reason,signals", [
    ("perception-crashed", {}),
    ("perception-timeout", {}),
    ("perception-timeout", {"timeout_s": 1, "host": "x"}),
    ("perception-unavailable", {"component": "marks", "missing": "x"}),
    ("perception-unavailable", {"component": "docling"}),
    ("perception-unavailable", {"component": "docling", "missing": "a", "reason": "b"}),
])
def test_refusals_outside_the_closed_set_are_refused(reason, signals):
    with pytest.raises(ValueError):
        refusal(reason, **signals)


# ------------------------------------------------------------------ perception-failed (GC33, review N44 a, b)

def test_perception_failed_status_is_closed_at_seven():
    assert M.FAILED_STATUSES == ("exception", "failure", "skipped", "pending", "started",
                                 "invalid-output", "runner-exit")
    for status in M.FAILED_STATUSES:
        assert refusal("perception-failed", status=status, errors=[])["signals"]["status"] == status
    for status in ("FAILURE", "success", "partial_success", "crashed"):
        with pytest.raises(ValueError):
            refusal("perception-failed", status=status, errors=[])


def test_an_exception_keeps_its_class_in_the_core_and_its_message_in_run():
    error = RuntimeError("object at 0x7f3a2c1d9e80 in /home/someone/work/a.pdf")
    failed, raw = M.failed_exception(error)
    assert failed == {"reason": "perception-failed", "signals": {"errors": ["RuntimeError"], "status": "exception"}}
    assert raw == ["RuntimeError: object at 0x7f3a2c1d9e80 in /home/someone/work/a.pdf"]


@pytest.mark.parametrize("status", ["failure", "skipped", "pending", "started"])
def test_docling_failure_statuses_keep_no_text_in_the_core(status):
    failed, raw = M.failed_docling(status, ["Page 2: cannot parse", RuntimeError("pid 4242")])
    assert failed == {"reason": "perception-failed", "signals": {"errors": [], "status": status}}
    assert raw == ["Page 2: cannot parse", "pid 4242"]


@pytest.mark.parametrize("status", ["success", "partial_success", "aborted"])
def test_a_docling_status_outside_the_list_is_invalid_output(status):
    failed, raw = M.failed_docling(status, ["late"])
    assert failed == {"reason": "perception-failed",
                      "signals": {"errors": ["Docling's status is not in the closed list"],
                                  "status": "invalid-output"}}
    assert raw == [f"docling status: {status}", "late"]


@pytest.mark.parametrize("lines,errors", [
    (["RuntimeError: stopped at 0x7f00deadbeef, pid 4242"], ["exit 1", "RuntimeError"]),
    (["Traceback (most recent call last):", "json.decoder.JSONDecodeError: Expecting value"],
     ["exit 1", "json.decoder.JSONDecodeError"]),
    (["Segmentation fault (core dumped)"], ["exit 1"]),
    (["see ./private-1/x.log: details"], ["exit 1"]),
    ([], ["exit 1"]),
])
def test_a_runner_exit_keeps_the_code_and_the_class_only(lines, errors):
    failed, raw = M.failed_runner_exit(1, lines[-1:])
    assert failed == {"reason": "perception-failed", "signals": {"errors": errors, "status": "runner-exit"}}
    assert raw == lines[-1:]


def test_two_runner_exits_with_other_addresses_give_one_core():
    one = M.failed_runner_exit(-11, ["MemoryError: at 0x7f0000000001 (pid 101)"])
    two = M.failed_runner_exit(-11, ["MemoryError: at 0x7f0000000002 (pid 202)"])
    cores = [manifest_core(source={"sha256": SHA, "bytes": 1, "input_format": "pdf", "pages_in_file": None},
                           engine_version=None, components=[], models=[], model_files=[],
                           ocr=ocr_block(None, ["fra", "eng"], {}), options=OPTIONS, status="refused",
                           refusal_=failed, artefacts=[], pages=[]) for failed, _ in (one, two)]
    assert cores[0] == cores[1] and one[1] != two[1]


def test_errors_raw_is_redacted_and_cut_in_run():
    run = run_section(started_utc="t", finished_utc="t", timings_s={}, peak_rss_kib=None,
                      loadavg_1min_at_start=None, runner_exit=1, private_dirs_after=[],
                      errors_raw=["OSError: cannot read /home/someone/a.pdf", "x" * 400])
    assert run["errors_raw"] == ["OSError: cannot read <path>", "x" * 300]
    assert run_section(started_utc="t", finished_utc="t", timings_s={}, peak_rss_kib=None,
                       loadavg_1min_at_start=None, runner_exit=0, private_dirs_after=[])["errors_raw"] == []


@pytest.mark.parametrize("text,expected", [
    ("cannot read /home/someone/doc.pdf", "cannot read <path>"),
    ("in ~/x/y.py", "in <path>"),
    ("Page 1/2 and/or 3 / 4", "Page 1/2 and/or 3 / 4"),
    ("C:\\Users\\x\\a.pdf failed", "<path> failed"),
])
def test_redaction(text, expected):
    assert redact(text) == expected


def test_redaction_of_known_paths():
    assert redact("work dir relative/run1 is full", ["relative/run1"]) == "work dir <path> is full"


# ------------------------------------------------------------------ the core and the run section

SOURCE = {"sha256": SHA, "bytes": 10, "input_format": "pdf", "pages_in_file": 1}


def _core(**overrides):
    kwargs = dict(
        source=SOURCE, engine_version="2.150.1", components=["b==2", "a==1"],
        models=["r/y@" + "b" * 40, "r/x@" + "a" * 40],
        model_files=[{"repo_id": "r/y", "file": "w", "bytes": 1, "sha256": SHA},
                     {"repo_id": "r/x", "file": "w", "bytes": 1, "sha256": SHA}],
        ocr=ocr_block("5.3.4", ["fra", "eng"], {"osd": SHA, "eng": SHA, "fra": SHA}),
        options=OPTIONS, status="perceived", refusal_=None,
        artefacts=[artefact_entry("docling", "written", sha256=SHA, size=1),
                   artefact_entry("confidence", "written", sha256=SHA, size=1),
                   artefact_entry("marks", "not-run", reason="component-missing")],
        pages=[_page(1, [_call(0)])])
    kwargs.update(overrides)
    return manifest_core(**kwargs)


def test_the_core_has_exactly_its_keys_and_sorted_sets():
    core = _core()
    assert tuple(core) == M.CORE_KEYS
    assert core["schema"] == "perception-manifest/1"
    assert core["kernel"] == {"name": "perceive_docling", "version": "1.0.0"}
    assert core["components"] == ["a==1", "b==2"]
    assert [m["repo_id"] for m in core["model_files"]] == ["r/x", "r/y"]
    assert core["options_sha256"] == M.options_sha256(OPTIONS)
    assert (core["threads"], core["device"]) == (4, "cpu")


def test_the_two_langs_orders_are_deliberate():
    core = _core()
    assert core["ocr"]["langs"] == ["eng", "fra"], "a sorted set in the core"
    assert core["options"]["ocr"]["langs"] == ["fra", "eng"], "the order given, in the options"


def test_gc6_a_refused_manifest():
    signals = {"component": "docling", "missing": "opencv-python-headless"}
    core = _core(status="refused", refusal_=refusal("perception-unavailable", **signals),
                 artefacts=[], pages=[], engine_version=None)
    assert core["artefacts"] == [] and core["pages"] == []
    assert core["events"] == dict.fromkeys(M.EVENT_NAMES, 0)
    assert core["refusal"] == {"reason": "perception-unavailable", "signals": signals}
    assert core["engine"]["version"] is None
    assert {"options", "options_sha256", "threads", "device"} <= set(core)


@pytest.mark.parametrize("overrides", [
    {"status": "refused"},
    {"status": "perceived", "refusal_": {"reason": "perception-timeout", "signals": {"timeout_s": 1}}},
    {"status": "refused", "refusal_": {"reason": "perception-timeout", "signals": {"timeout_s": 1}}},
    {"status": "done"},
    {"artefacts": [artefact_entry("docling", "written", sha256=SHA, size=1)]},
])
def test_inconsistent_cores_are_refused(overrides):
    with pytest.raises(ValueError):
        _core(**overrides)


def test_gc4_run_is_beside_the_core_never_in_it():
    core = _core()
    run_a = run_section(started_utc="2026-12-08T10:00:00Z", finished_utc="2026-12-08T10:00:09Z",
                        timings_s={"convert": 8.5}, peak_rss_kib=1, loadavg_1min_at_start=0.5,
                        runner_exit=0, private_dirs_after=["b", "a"])
    run_b = dict(run_a, started_utc="2026-12-09T00:00:00Z", peak_rss_kib=2)
    a, b = json.loads(manifest_bytes(core, run_a)), json.loads(manifest_bytes(core, run_b))
    assert a["run"]["private_dirs_after"] == ["a", "b"]
    assert core_bytes(a) == core_bytes(b), "the core does not see the run"
    assert set(a["run"]) == set(M.RUN_KEYS)
    with pytest.raises(ValueError):
        manifest_bytes(dict(core, run=run_a), run_a)


def test_p_s1_16_strict_json():
    assert strict({"a": [math.nan, 1.0, {"b": math.inf}]}) == {"a": [None, 1.0, {"b": None}]}
    run = run_section(started_utc="t", finished_utc="t", timings_s={"x": math.nan}, peak_rss_kib=None,
                      loadavg_1min_at_start=math.nan, runner_exit=None, private_dirs_after=[])
    assert b"NaN" not in manifest_bytes(_core(), run)


def test_manifest_name():
    assert manifest_name(SHA, "1" * 64) == f"manifests/{SHA}.{'1' * 64}.json"
    with pytest.raises(ValueError):
        manifest_name("../x", SHA)


# ------------------------------------------------------------------ import hygiene (P-S1.2)

def test_importing_manifest_and_lock_loads_nothing_heavy():
    probe = ("import json, sys\n"
             "import ragix_kernels.perceive.manifest, ragix_kernels.perceive.lock\n"
             "heavy = ('docling', 'torch', 'cv2', 'PIL', 'pypdfium2', 'ragix_kernels.saqqara')\n"
             "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in heavy\n"
             "                        or m.startswith('ragix_kernels.saqqara'))))")
    done = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == []

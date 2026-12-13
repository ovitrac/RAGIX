"""Tests of marks/1's rotation fields: orientation/1's angle and the word-order check (WP-SCAN S3).

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-12

INTERFACES GC41 (6), a named amendment of FREEZE_S3 :11 and :89 (v1.0.63); v1.0.67's one definition;
the import of S1's `preorient.page_decision` ruled at v1.0.80, with N53 (a)'s equality test (v1.0.83).
S3 draft v0.7.2 §2.3. Standard library and pytest only; synthetic inputs, shaped as S1's
orientation/1 record and reading2/1 page entry.
"""

from __future__ import annotations

import itertools
import subprocess
import sys
from pathlib import Path

import pytest

from ragix_kernels.perceive import preorient as P
from ragix_kernels.perceive.marks import default_options, validate
from ragix_kernels.perceive.marks import schema as S
from ragix_kernels.perceive.marks.frame import rotation_fields
from tests.perceive.test_marks_schema import example_doc, rehash


def _words(*directions):
    """One line of three words per direction (the turn that makes it upright), 100 px steps."""
    out = []
    for line, direction in enumerate(directions, start=1):
        step = {0: (100, 0), 180: (-100, 0), 270: (0, 100), 90: (0, -100)}[direction]
        out += [{"block": 1, "par": 1, "line": line, "word": i, "text": "w", "conf": 90.0,
                 "bbox": [500 + i * step[0], 500 + i * step[1], 560 + i * step[0], 520 + i * step[1]]}
                for i in range(1, 4)]
    return out


def _read(*directions, status="read"):
    return {"page": 1, "status": status, "words": _words(*directions)}


def _ok(angle, conf=9.0):
    return {"status": "ok", "content_rotation": angle, "confidence": conf}


FAILED = {"status": "failed", "content_rotation": None, "confidence": None}
REFUSED = {"status": "refused", "content_rotation": None, "confidence": None}


def _options(guard=True, min_conf=0.0):
    options = default_options()
    options["orientation"].update(word_order_guard=guard, min_conf=min_conf)
    return options


# ------------------------------------------------------------------ known answers


def test_agree_keeps_the_angle():
    fields, refusal = rotation_fields(_ok(90), _read(90), _options())
    assert fields == {"content_rotation": 90, "content_rotation_conf": 9.0, "content_rotation_source": "orientation/1",
                      "word_order_rotation": 90, "word_order_source": "reading2/1", "word_order_check": "agree"}
    assert refusal is None


def test_disagree_with_the_guard_on_withholds_the_angle():
    fields, refusal = rotation_fields(_ok(90), _read(270), _options())
    assert (fields["content_rotation"], fields["content_rotation_conf"]) == (None, 9.0)
    assert (fields["word_order_rotation"], fields["word_order_check"]) == (270, "disagree")
    assert refusal == {"reason": "content-rotation-unresolved",
                       "signals": {"orientation_status": "ok", "orientation_rotation": 90, "orientation_conf": 9.0,
                                   "word_order_rotation": 270}}


def test_disagree_with_the_guard_off_is_recorded_and_the_angle_kept():
    fields, refusal = rotation_fields(_ok(90), _read(270), _options(guard=False))
    assert (fields["content_rotation"], fields["word_order_check"]) == (90, "disagree")
    assert refusal is None


def test_the_check_runs_at_0_too():
    fields, refusal = rotation_fields(_ok(0), _read(180), _options())
    assert (fields["content_rotation"], fields["word_order_rotation"], fields["word_order_check"]) == (None, 180, "disagree")
    assert refusal["signals"]["orientation_rotation"] == 0


@pytest.mark.parametrize("page", [None, _read(status="refused"), _read(), _read(0, 270)],
                         ids=["no reading2 page", "page not read", "no line of two words", "a tie"])
def test_unavailable_keeps_the_angle(page):
    fields, refusal = rotation_fields(_ok(90), page, _options())
    assert (fields["content_rotation"], fields["word_order_rotation"], fields["word_order_check"]) == (90, None, "unavailable")
    assert refusal is None


@pytest.mark.parametrize("orientation", [FAILED, REFUSED], ids=["failed", "refused"])
def test_orientation_not_ok_keeps_no_angle_and_no_check(orientation):
    fields, refusal = rotation_fields(orientation, _read(90), _options())
    assert fields["content_rotation"] is None and fields["content_rotation_conf"] is None
    assert (fields["word_order_rotation"], fields["word_order_check"]) == (90, None)  # recorded whatever S1 says
    assert refusal == {"reason": "content-rotation-unresolved", "signals": {"orientation_status": orientation["status"]}}


def test_below_min_conf_keeps_no_angle_and_names_no_direction():
    fields, refusal = rotation_fields(_ok(90, conf=3.5), _read(90), _options(min_conf=4.0))
    assert (fields["content_rotation"], fields["content_rotation_conf"], fields["word_order_check"]) == (None, 3.5, "agree")
    assert refusal["signals"] == {"orientation_status": "ok", "orientation_rotation": 90, "orientation_conf": 3.5}


def test_the_guard_option_is_a_boolean():
    with pytest.raises(ValueError, match="must be a boolean"):
        rotation_fields(_ok(90), _read(90), _options(guard=1))


def test_s1s_pre_orient_is_not_a_marks_option():
    """v1.0.64, v1.0.80 (3): marks/1's option is `word_order_guard` alone; S1's `pre_orient` never
    enters marks/1's options, so it never moves `options_sha256`."""
    assert sorted(default_options()["orientation"]) == ["min_conf", "word_order_guard"]
    assert default_options()["orientation"]["word_order_guard"] is True


# ------------------------------------------------------------------ N53 (a): the same fields as S1's

ORIENTATIONS = [_ok(a) for a in S.ROTATIONS] + [FAILED, REFUSED]
PAGES = [None, _read(status="refused"), _read(), _read(0, 270)] + [_read(d) for d in S.ROTATIONS]


@pytest.mark.parametrize("guard", [True, False])
@pytest.mark.parametrize("pre_orient", [True, False])
def test_word_order_fields_equal_s1s_page_fields(guard, pre_orient):
    """On every page both artefacts cover, marks/1's `word_order_rotation` and `word_order_check`
    equal S1's page fields of the same names, which S1's runner takes from `page_decision` with S1's
    own `pre_orient` (`runner.py:463`, `:552-553`), whatever either option; `word_order_source`, which
    has no counterpart, is "reading2/1" (N53 (a))."""
    for orientation, page in itertools.product(ORIENTATIONS, PAGES):
        s1 = P.page_decision(orientation, page, pre_orient=pre_orient)
        fields, _ = rotation_fields(orientation, page, _options(guard=guard))
        assert (fields["word_order_rotation"], fields["word_order_check"]) == \
            (s1["word_order_rotation"], s1["word_order_check"]), (orientation, page)
        assert fields["word_order_source"] == "reading2/1"


# ------------------------------------------------------------------ the fields pass the validator


@pytest.mark.parametrize("guard", [True, False])
def test_every_case_gives_a_valid_page(guard):
    """Each grid case, written into the example page (mark text dropped and the refusal listed where
    the angle is null, d3), is accepted by marks/1's validator."""
    for orientation, page in itertools.product(ORIENTATIONS, PAGES):
        doc = example_doc()
        doc["options"]["orientation"]["word_order_guard"] = guard
        rehash(doc)
        fields, refusal = rotation_fields(orientation, page, doc["options"])
        target = doc["pages"][0]
        target["frame"].update(fields)
        if refusal is not None:
            target["refusals"] = [refusal]
            target["marks"][0].update(text=None, text_source=None, text_engine=None, text_conf=None)
        assert validate(doc) == [], (orientation, page)


# ------------------------------------------------------------------ import cost


def test_import_adds_s1s_four_modules_and_the_standard_library():
    """Measured at v1.0.80: `preorient` adds `manifest`, `orientation`, `reading2` and itself."""
    code = (
        "import sys\n"
        "import ragix_kernels.perceive.marks\n"
        "before = set(sys.modules)\n"
        "import ragix_kernels.perceive.marks.frame\n"
        "new = sorted(set(sys.modules) - before)\n"
        "print(','.join(n for n in new if n.split('.')[0] not in sys.stdlib_module_names))\n"
    )
    root = Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().split(",") == [
        "ragix_kernels.perceive.manifest", "ragix_kernels.perceive.marks.frame",
        "ragix_kernels.perceive.orientation", "ragix_kernels.perceive.preorient", "ragix_kernels.perceive.reading2"]

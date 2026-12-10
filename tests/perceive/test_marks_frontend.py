"""
perceive.marks — the front end (slice 2): ink layers, page skew, axis deviation.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-10

WP-SCAN S3 draft v0.7.1 §3.0. The pure functions run here. The OpenCV ones run live in the scan
environment (``RAGIX_SCAN_PYTHON``), driven as S1's live tests drive its runner: the scan
interpreter, ``-I``, a driver passed as text, JSON back. Without that variable the live tests
skip, and ragix-env (no OpenCV) checks the missing-component error instead. Synthetic arrays only.
The parity tests compare with the G1 prototype (`G1/S3_proto/detect.py` `layers`, `detect2.py`
`page_skew`), copied verbatim into the driver as the reference.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from ragix_kernels.perceive.marks import default_options
from ragix_kernels.perceive.marks.frontend import (
    FrontEndUnavailable,
    axis_deviation,
    ink_layers,
    is_non_axis,
    page_skew,
)

ROOT = Path(__file__).resolve().parents[2]
SCAN_PYTHON = os.environ.get("RAGIX_SCAN_PYTHON")
requires_scan_python = pytest.mark.skipif(not SCAN_PYTHON,
                                          reason="RAGIX_SCAN_PYTHON names no scan environment")

# --------------------------------------------------------------------------- pure functions


@pytest.mark.parametrize("angle, skew, expected", [
    (0.0, 0.0, 0.0), (45.0, 0.0, 45.0), (90.0, 0.0, 0.0), (91.0, 0.0, 1.0), (-30.0, 0.0, 30.0),
    (30.5, 0.5, 30.0), (9.0, 1.0, 8.0), (-81.0, 1.0, 8.0), (179.0, -1.0, 0.0), (135.25, 0.25, 45.0),
])
def test_axis_deviation(angle, skew, expected):
    assert axis_deviation(angle, skew) == expected


def test_axis_deviation_is_never_negative_zero():
    for angle, skew in ((-0.0, 0.0), (0.0, -0.0), (-90.0, 0.0), (90.0, 90.0)):
        value = axis_deviation(angle, skew)
        assert value == 0.0 and math.copysign(1.0, value) == 1.0


def test_a_null_skew_enters_the_rules_as_zero():
    """GC44 (b): on a page with no dark ink the rule takes 0 as its input; nothing is written."""
    for angle in (0.0, 9.0, 45.0, -81.0, 135.25):
        assert axis_deviation(angle, None) == axis_deviation(angle, 0.0)
    assert is_non_axis(9.0, None, default_options()) and not is_non_axis(7.5, None, default_options())


def test_is_non_axis_reads_the_declared_bound():
    options = default_options()
    assert options["non_axis_deg"] == 8.0
    assert is_non_axis(9.0, 1.0, options)  # δ = 8.0: the bound itself is non-axis (≥)
    assert not is_non_axis(8.5, 1.0, options)
    assert is_non_axis(46.0, 1.0, options)
    options["non_axis_deg"] = 10.0
    assert not is_non_axis(9.0, 1.0, options)


def test_import_needs_the_standard_library_only():
    code = textwrap.dedent("""
        import sys
        import ragix_kernels.perceive.marks
        before = set(sys.modules)
        import ragix_kernels.perceive.marks.frontend
        new = sorted(set(sys.modules) - before)
        heavy = [m for m in new if m.split(".")[0] in ("cv2", "numpy")]
        print(repr((new, heavy, "cv2" in sys.modules)))
    """)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                          env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    new, heavy, cv2_loaded = eval(done.stdout.strip())  # noqa: S307 - our own repr
    assert new == ["ragix_kernels.perceive.marks.frontend"]
    assert heavy == [] and not cv2_loaded


@pytest.mark.skipif(importlib.util.find_spec("cv2") is not None, reason="OpenCV is installed here")
def test_without_opencv_the_front_end_says_so():
    with pytest.raises(FrontEndUnavailable, match="scan"):
        ink_layers(None, default_options())
    with pytest.raises(FrontEndUnavailable, match="scan"):
        page_skew(None, default_options())
    assert issubclass(FrontEndUnavailable, ImportError)


# --------------------------------------------------------------------------- live, in the scan env

DRIVER = r'''
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np, cv2
from ragix_kernels.perceive.marks import default_options
from ragix_kernels.perceive.marks.frontend import ink_layers, page_skew, FrontEndUnavailable

OPTIONS = default_options()

# ---- the G1 prototype, verbatim (G1/S3_proto/detect.py:20-34, detect2.py:22-34): the reference
def layers(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * 100 / 255.0
    C = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    small = cv2.resize(L, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.dilate(small, np.ones((15, 15), np.uint8))           # paper = local max lightness
    bg = cv2.resize(cv2.blur(bg, (15, 15)), (L.shape[1], L.shape[0]))
    dL = np.clip(bg - L, 0, 100)
    dLs = cv2.GaussianBlur(dL, (0, 0), 1.5)
    Cs = cv2.GaussianBlur(C, (0, 0), 1.5)
    dark = (dLs >= 35) & (Cs < 18)
    colour = (Cs >= 18) & (dLs >= 6)
    halo = cv2.dilate(dark.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    light = (dLs >= 3.0) & (dLs < 30) & (Cs < 12) & ~halo & ~cv2.dilate(colour.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return dict(L=L, dL=dL, dLs=dLs, C=Cs, dark=dark, colour=colour, light=light, bg=bg)

def proto_page_skew(ly):
    m = ly["dark"].astype(np.uint8)
    rows = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, 41), np.uint8))
    best, ba = -1, 0.0
    small = cv2.resize(rows * 255, None, fx=0.25, fy=0.25)
    for a10 in range(-30, 31):
        a = a10 / 10.0
        R = cv2.getRotationMatrix2D((small.shape[1] / 2, small.shape[0] / 2), -a, 1.0)
        r = cv2.warpAffine(small, R, small.shape[::-1])
        v = float(np.var(r.sum(1)))
        if v > best: best, ba = v, a
    return ba

# ---- synthetic pages
WHITE = (255, 255, 255)
STRIPES = {"faint": 250, "light": 212, "light_edge": 172, "gap": 165, "gap_edge": 160, "dark_edge": 150,
           "black": 0, "red": (220, 30, 30)}

def stripes_page():
    img = np.full((60 * len(STRIPES) + 60, 900, 3), 255, np.uint8)
    boxes = {}
    for i, (name, value) in enumerate(STRIPES.items()):
        y0 = 40 + 60 * i
        colour = value if isinstance(value, tuple) else (value,) * 3
        img[y0:y0 + 12, 100:600] = colour
        boxes[name] = (y0, 100)
    return img, boxes

def text_page(theta, H=1100, W=850):
    img = np.full((H, W, 3), 255, np.uint8)
    for y in range(120, H - 120, 34):
        for x0 in range(90, W - 160, 70):
            cv2.rectangle(img, (x0, y), (x0 + 52, y + 9), (0, 0, 0), -1)
    R = cv2.getRotationMatrix2D((W / 2, H / 2), theta, 1.0)
    return cv2.warpAffine(img, R, (W, H), flags=cv2.INTER_LINEAR, borderValue=WHITE)

def composite():
    img = text_page(0.8)
    img[60:72, 120:520] = (212, 212, 212)
    img[80:92, 120:520] = (165, 165, 165)
    img[1010:1060, 600:780] = (200, 40, 40)
    return img

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

out = {}

# 1. layer membership, measured on each stripe's centre (rows 4..8 of 12, columns 120..580)
img, boxes = stripes_page()
ly = ink_layers(img, OPTIONS)
out["stripes"] = {}
for name, (y0, x0) in boxes.items():
    sl = (slice(y0 + 4, y0 + 8), slice(x0 + 20, x0 + 480))
    n = ly.dark[sl].size
    out["stripes"][name] = {
        "dL": float(np.median(ly.dL_blur[sl])), "chroma": float(np.median(ly.chroma_blur[sl])),
        "dark": int(ly.dark[sl].sum()) / n, "colour": int(ly.colour[sl].sum()) / n,
        "light": int(ly.light[sl].sum()) / n,
        "none": int((~(ly.dark | ly.colour | ly.light))[sl].sum()) / n}
out["paper_range"] = [float(ly.paper.min()), float(ly.paper.max())]

# 2. the halo: dark bars alone leave no light pixel; without the exclusion their blurred edges would
bars = text_page(0.0)
lb = ink_layers(bars, OPTIONS)
ramp = (lb.dL_blur >= 3.0) & (lb.dL_blur < 30.0) & (lb.chroma_blur < 12.0)
out["halo"] = {"light": int(lb.light.sum()), "light_without_halo": int(ramp.sum()), "dark": int(lb.dark.sum())}

# 3. skew, library against the drawn angle and the prototype
out["skew"] = {}
for theta in (0.8, -1.2, 2.5, 0.0, -3.0):
    page = text_page(theta)
    lib = page_skew(ink_layers(page, OPTIONS).dark, OPTIONS)
    proto = proto_page_skew(layers(np.ascontiguousarray(page[..., ::-1])))
    out["skew"][repr(theta)] = {"library": lib, "prototype": proto, "repr": repr(lib)}
out["skew_blank"] = repr(page_skew(np.zeros((400, 300), bool), OPTIONS))
# a speck the reduction by skew.scale misses: with scale 0.25 and linear interpolation, output pixel d
# reads input pixels 4d+1 and 4d+2, so a pixel at row offset 0 (mod 4) vanishes (GC44 (a'))
speck = np.zeros((3508, 2481), bool); speck[1600, 1200] = True
out["skew_speck_vanishing"] = repr(page_skew(speck, OPTIONS))
out["skew_speck_vanishing_prototype"] = proto_page_skew({"dark": speck})
out["skew_blank_prototype"] = proto_page_skew(layers(np.full((400, 300, 3), 255, np.uint8)))

# 4. parity with the prototype on a composite page, array for array
page = composite()
lib, ref = ink_layers(page, OPTIONS), layers(np.ascontiguousarray(page[..., ::-1]))
out["parity"] = {mine: bool(np.array_equal(getattr(lib, mine), ref[theirs])) for mine, theirs in
                 (("L", "L"), ("paper", "bg"), ("dL", "dL"), ("dL_blur", "dLs"), ("chroma_blur", "C"),
                  ("dark", "dark"), ("colour", "colour"), ("light", "light"))}
out["parity_counts"] = {k: int(getattr(lib, k).sum()) for k in ("dark", "colour", "light")}

# 5. determinism: two runs, same bytes
runs = [ink_layers(page, OPTIONS) for _ in range(2)]
out["determinism"] = [[digest(getattr(r, k)) for k in ("dL_blur", "chroma_blur", "dark", "colour", "light")] for r in runs]
out["skew_twice"] = [page_skew(r.dark, OPTIONS) for r in runs]

# 6. inputs refused
errors = {}
for label, arg in (("float", page.astype(np.float32)), ("grey", page[..., 0]), ("rgba", np.dstack([page, page[..., :1]])),
                   ("tiny", page[:3, :3]), ("list", page.tolist())):
    try:
        ink_layers(arg, OPTIONS)
        errors[label] = None
    except ValueError as exc:
        errors[label] = str(exc)
bad = default_options(); bad["ink"]["lab"] = "cie-float"
try:
    ink_layers(page, bad); errors["lab"] = None
except ValueError as exc:
    errors["lab"] = str(exc)
out["errors"] = errors

# 7. the options are read, not constants: a stricter dark bound moves pixels out of dark
strict = default_options(); strict["ink"]["dark"]["min_dL"] = 60.0
out["strict_dark"] = int(ink_layers(page, strict).dark.sum())
out["versions"] = {"cv2": cv2.__version__, "numpy": np.__version__}
print(json.dumps(out))
'''


@pytest.fixture(scope="module")
def live():
    done = subprocess.run([SCAN_PYTHON, "-I", "-c", DRIVER, str(ROOT)], capture_output=True, text=True,
                          timeout=600, cwd=ROOT)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout)


@requires_scan_python
@pytest.mark.parametrize("name, layer, lo, hi", [
    ("faint", "none", 0.0, 3.0),
    ("light", "light", 3.0, 30.0),
    ("light_edge", "light", 3.0, 30.0),
    ("gap", "none", 30.0, 35.0),
    ("gap_edge", "none", 30.0, 35.0),
    ("dark_edge", "dark", 35.0, 100.0),
    ("black", "dark", 35.0, 100.0),
])
def test_grey_ink_lands_in_its_layer(live, name, layer, lo, hi):
    stripe = live["stripes"][name]
    assert lo <= stripe["dL"] < hi, stripe
    assert stripe[layer] == 1.0, stripe


@requires_scan_python
def test_the_light_dark_gap_holds_no_layer(live):
    """Grey ink with 30 ≤ ΔL* < 35 belongs to no layer (§3.0, the GC28 watch item; GC39 (3))."""
    for name in ("gap", "gap_edge"):
        stripe = live["stripes"][name]
        assert stripe["none"] == 1.0 and stripe["light"] == stripe["dark"] == stripe["colour"] == 0.0


@requires_scan_python
def test_red_ink_is_colour(live):
    stripe = live["stripes"]["red"]
    assert stripe["colour"] == 1.0 and stripe["chroma"] >= 18.0 and stripe["dark"] == 0.0


@requires_scan_python
def test_the_paper_estimate_is_the_paper(live):
    assert live["paper_range"] == [100.0, 100.0]


@requires_scan_python
def test_the_halo_keeps_text_edges_out_of_light(live):
    halo = live["halo"]
    assert halo["dark"] > 0 and halo["light"] == 0
    assert halo["light_without_halo"] > 0  # the exclusion is what removes them


@requires_scan_python
@pytest.mark.parametrize("theta", [0.8, -1.2, 2.5, 0.0, -3.0])
def test_page_skew_finds_the_drawn_angle(live, theta):
    found = live["skew"][repr(theta)]
    assert found["library"] == theta
    assert found["library"] == found["prototype"]
    assert found["repr"] == repr(theta) and "e" not in found["repr"]  # a decimal multiple of the step


@requires_scan_python
def test_page_skew_of_a_page_without_dark_ink_is_null(live):
    """GC44 (a): `skew_deg` is null, not the prototype's −range nor a level 0.0."""
    assert live["skew_blank"] == "None"
    assert live["skew_blank_prototype"] == -3.0  # the prototype's value, the stated departure


@requires_scan_python
def test_page_skew_of_a_speck_lost_at_the_measuring_scale_is_null(live):
    """GC44 (a′): one dark pixel the reduction misses leaves every angle tied: null, not −3.0."""
    assert live["skew_speck_vanishing"] == "None"
    assert live["skew_speck_vanishing_prototype"] == -3.0


@requires_scan_python
def test_parity_with_the_prototype(live):
    assert all(live["parity"].values()), live["parity"]
    counts = live["parity_counts"]
    assert counts["dark"] > 0 and counts["colour"] > 0 and counts["light"] > 0


@requires_scan_python
def test_two_runs_give_the_same_bytes(live):
    first, second = live["determinism"]
    assert first == second
    assert live["skew_twice"][0] == live["skew_twice"][1] == 0.8


@requires_scan_python
def test_bad_inputs_are_refused(live):
    errors = live["errors"]
    for label in ("float", "grey", "rgba", "list"):
        assert errors[label] and "uint8" in errors[label], label
    assert errors["tiny"] and "too small" in errors["tiny"]
    assert errors["lab"] and "opencv-u8" in errors["lab"]


@requires_scan_python
def test_the_bounds_are_read_from_the_options(live):
    assert live["strict_dark"] < live["parity_counts"]["dark"]

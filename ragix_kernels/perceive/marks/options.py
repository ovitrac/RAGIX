"""
perceive.marks.options — the declared defaults of the marks pass: options, limits, detector versions.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

Standard library only. Every value is a G1 prototype constant or a declared value; none is fitted
(WP-SCAN S3 draft v0.6 §2, GC9). The object is the one of the canonical marks/1 example (GC10,
`G2_prep/S3_marks_example/make_example.py`), so a sidecar written with these defaults hashes to
the example's `options_sha256` when its raster and dependencies are the example's.

`orientation.word_order_guard` (default true) is the angle guard of GC41 (6), a named amendment of
FREEZE_S3 :11 and :89 (INTERFACES v1.0.63, v1.0.67, v1.0.80, v1.0.83): with it on, a word-order
check of `disagree` withholds orientation/1's angle (`marks.frame.rotation_fields`). Adding it
changed `options_sha256` and the GC10 example, regenerated with it (S3 draft v0.7.2 §2.3).

Provisional points (v0.6 §2): `orientation.min_conf` 0.0 (S1 applies no threshold); `ocr.langs`
`["eng"]` (G2 measures `["fra", "eng"]`); `ink.lab` "opencv-u8" (OpenCV's 8-bit Lab, L* rescaled
to 0–100); `limits.max_components_per_page` a placeholder set at G2 from S4's set. ST5's options
enter with its code (v0.6 §3.1).

The functions return fresh copies: a caller that edits its options never edits the defaults.
"""

from __future__ import annotations

import copy
from typing import Any, Dict

#: Every detector of the marks pass. `layers` builds the ink layers and examines no candidate.
DETECTOR_NAMES = ("layers", "stamp", "checkbox", "line", "redaction", "signature", "counter")

_DETECTOR_VERSIONS = {name: "0.1.0" for name in DETECTOR_NAMES}

#: max_pixels_per_page: Pillow's decompression-bomb default. max_components_per_page: placeholder.
_LIMITS = {"max_pixels_per_page": 89478485, "max_components_per_page": 100000}

# Page-counter patterns (v0.6 §3.6). `unparsed` sorts band text into `counter-unparsed`.
_P1 = r"(?i)\b(?:page|p\.|folio|pg\.?)\s*(\d{1,4})\s*(?:/|of|sur|de)\s*(\d{1,4})\b"
_P2 = r"(?<![\d/])(\d{1,4})\s*/\s*(\d{1,4})(?![\d/])"
_P3 = r"(?<![\d/])(\d{1,4})(?![\d/])"
_UNPARSED = r"\d+\s*/\s*\d+"

_OPTIONS: Dict[str, Any] = {
    "ink": {
        "lab": "opencv-u8",
        "paper": {"scale": 0.25, "window_px": 15, "smooth_px": 15},
        "blur_sigma_px": 1.5,
        "dark": {"min_dL": 35.0, "max_chroma": 18.0},
        "colour": {"min_dL": 6.0, "min_chroma": 18.0},
        "light": {"min_dL": 3.0, "max_dL": 30.0, "max_chroma": 12.0, "halo_px": 7},
    },
    "text_height": {"min_px": 8, "max_px": 200},
    "skew": {"range_deg": 3.0, "step_deg": 0.1, "scale": 0.25, "row_close_px": 41},
    "non_axis_deg": 8.0,
    "orientation": {"min_conf": 0.0, "word_order_guard": True},
    "ocr": {"engine": "tesseract", "langs": ["eng"], "dpi": 300},
    "stamp": {
        "light": {"open_px": 3, "close_px": 41, "min_area_px": 60000},
        "colour": {"open_px": 3, "close_px": 25, "min_area_px": 4000},
        "border": {"canny": [50, 150], "hough_threshold": 80, "min_len_frac": 0.5, "min_len_add_px": 20,
                   "max_gap_px": 8, "min_segments": 2},
        "text_read": {"psm": 6, "min_alnum": 4, "min_mean_conf": 60.0, "try_flip_180": True},
        "dark_border": {"canny": [50, 150], "hough_threshold": 120, "min_len_px": 200, "max_gap_px": 12,
                        "pair_tol_deg": 2.0, "group_radius_px": 900, "min_segments": 2},
        "merge": {"angle_tol_deg": 4.0, "offset_frac": 0.5},
        "confidence": {"ST1-light-layer-region": 0.8, "ST2-colour-border-segments": 0.9,
                       "ST3-colour-text-read": 0.8, "ST4-dark-border-segments": 0.85},
    },
    "checkbox": {"size_pt": [8.0, 20.0], "aspect": [0.8, 1.25], "approx_eps": 0.06, "square_tol_deg": 3.0,
                 "inner_margin": 0.22, "solid_box_min": 0.85, "selected_min": 0.1, "unselected_max": 0.03,
                 "confidence": {"C1-inner-fill": 0.9, "C2-inner-empty": 0.9}},
    "line": {"kernel_h": 4.0, "max_thickness_h": 0.5, "text_dilate_px": 3, "band_h": 0.3,
             "above_min": 0.3, "below_min": 0.3, "underline_below_max": 0.1,
             "confidence": {"L2-ink-above-and-below": 0.8}},
    "redaction": {"open_h": 0.6, "min_height_h": 0.8, "min_width_h": 3.0, "solidity_min": 0.95,
                  "knockout_min_holes": 3, "confidence": {"R3": 0.85}},
    "signature": {"colour_fill_max": 0.2,
                  "dark": {"min_height_h": 1.5, "min_width_h": 3.0, "fill_max": 0.15},
                  "confidence": {"SG1-colour-stroke": 0.6, "SG2-dark-stroke": 0.5}},
    "counter": {"band_frac": 0.08, "psm": 6,
                "patterns": {"P1-labelled": _P1, "P2-bare": _P2, "P3-n-only": _P3, "unparsed": _UNPARSED},
                "confidence": {"P1-labelled": 0.95, "P2-bare": 0.85, "P3-n-only": 0.7}},
}


def default_options() -> Dict[str, Any]:
    """The declared options, nested, every key with its default (GC9): a fresh copy."""
    return copy.deepcopy(_OPTIONS)


def default_limits() -> Dict[str, int]:
    """The page limits, hashed beside the options (GC8): a fresh copy."""
    return dict(_LIMITS)


def detector_versions() -> Dict[str, str]:
    """The version of every detector, `layers` included: a fresh copy."""
    return dict(_DETECTOR_VERSIONS)

"""
perceive.marks.frontend — the common front end of the marks detectors: ink layers, page skew, axis deviation.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-10

WP-SCAN S3 draft v0.7.1 §3.0, items 2–4. A port of the G1 prototype (`G1/S3_proto/detect.py`,
`layers`; `detect2.py`, `page_skew` and `axis_dev`), with every constant read from the declared
options (`ink`, `skew`, `non_axis_deg`; `options.py`). Two departures, both stated:

- The input is S1's `display-rgb` raster as an H × W × 3 uint8 array in R, G, B order (PIL's
  order, INTERFACES R-10), so Lab comes from `COLOR_RGB2LAB`. The prototype read B, G, R files
  with `COLOR_BGR2LAB`: the same pixels give the same Lab.
- `page_skew` returns None for a page with no dark ink at the measuring scale (GC44 (a), (a′);
  INTERFACES v1.0.56, v1.0.58): when every candidate angle ties, nothing is measured, so
  `skew_deg` is null. That covers an empty dark mask and one whose few pixels vanish when it is
  reduced by `skew.scale`. The prototype returned −`range_deg` there (the first of the tied angles
  wins). A rule that needs the skew takes 0 on such a page, as its input (GC44 (b)).

OpenCV and numpy come from S1's `scan` extra and are imported inside the functions: importing
this module needs the standard library only (kernel discovery imports every module, and
ragix-env has no OpenCV). Without OpenCV, `ink_layers` and `page_skew` raise
`FrontEndUnavailable`, which the runner reports as `not-run`, `component-missing`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

#: The only Lab scale declared (`options.ink.lab`): OpenCV's 8-bit Lab, L* rescaled to 0–100.
LAB_SCALE = "opencv-u8"


class FrontEndUnavailable(ImportError):
    """OpenCV or numpy is missing: the marks front end cannot run (`component-missing`)."""


def _modules():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - exercised where OpenCV is absent
        raise FrontEndUnavailable(
            "the marks front end needs OpenCV and numpy (S1's `scan` extra); not found: "
            f"{exc.name or exc}") from exc
    return cv2, np


@dataclass(frozen=True)
class InkLayers:
    """The front end's arrays for one page, all H × W.

    `L` is L* (0–100), `paper` the local paper estimate, `dL` = clip(paper − L*, 0, 100) and
    `chroma` = √(a*² + b*²) on OpenCV's 8-bit scale; `dL_blur` and `chroma_blur` are those two
    after the Gaussian blur, and the three boolean masks are read from them (§3.0).
    """

    L: Any
    paper: Any
    dL: Any
    dL_blur: Any
    chroma_blur: Any
    dark: Any
    colour: Any
    light: Any


def _check_rgb(rgb: Any, np: Any, scale: float) -> None:
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("the front end reads an H x W x 3 uint8 array in R, G, B order")
    if min(rgb.shape[0], rgb.shape[1]) * scale < 1:
        raise ValueError(f"page too small for the paper estimate at scale {scale}: {rgb.shape[:2]}")


def ink_layers(rgb: Any, options: Mapping[str, Any]) -> InkLayers:
    """The dark, colour and light ink layers of one page (§3.0, item 2)."""
    cv2, np = _modules()
    ink = options["ink"]
    if ink["lab"] != LAB_SCALE:
        raise ValueError(f"ink.lab must be {LAB_SCALE!r}, not {ink['lab']!r}")
    paper_opt = ink["paper"]
    scale = float(paper_opt["scale"])
    _check_rgb(rgb, np, scale)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * 100 / 255.0
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    small = cv2.resize(L, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    window = int(paper_opt["window_px"])
    smooth = int(paper_opt["smooth_px"])
    paper = cv2.dilate(small, np.ones((window, window), np.uint8))  # paper = local maximum of L*
    paper = cv2.resize(cv2.blur(paper, (smooth, smooth)), (L.shape[1], L.shape[0]))
    dL = np.clip(paper - L, 0, 100)
    sigma = float(ink["blur_sigma_px"])
    dL_blur = cv2.GaussianBlur(dL, (0, 0), sigma)
    chroma_blur = cv2.GaussianBlur(chroma, (0, 0), sigma)

    dark_opt, colour_opt, light_opt = ink["dark"], ink["colour"], ink["light"]
    dark = (dL_blur >= dark_opt["min_dL"]) & (chroma_blur < dark_opt["max_chroma"])
    colour = (chroma_blur >= colour_opt["min_chroma"]) & (dL_blur >= colour_opt["min_dL"])
    halo = np.ones((int(light_opt["halo_px"]),) * 2, np.uint8)
    near_dark = cv2.dilate(dark.astype(np.uint8), halo).astype(bool)
    near_colour = cv2.dilate(colour.astype(np.uint8), halo).astype(bool)
    light = ((dL_blur >= light_opt["min_dL"]) & (dL_blur < light_opt["max_dL"])
             & (chroma_blur < light_opt["max_chroma"]) & ~near_dark & ~near_colour)
    return InkLayers(L=L, paper=paper, dL=dL, dL_blur=dL_blur, chroma_blur=chroma_blur,
                     dark=dark, colour=colour, light=light)


def page_skew(dark: Any, options: Mapping[str, Any]) -> Optional[float]:
    """The page skew in degrees, a multiple of `skew.step_deg` within ± `skew.range_deg` (§3.0, item 3).

    The variance of the row sums of the row-closed dark mask, reduced by `skew.scale`, is
    maximised over the candidate angles; the first maximum wins. The angle follows OpenCV's
    `getRotationMatrix2D` convention (positive turns the ink counter-clockwise as displayed): a
    page drawn turned by θ gives θ. With no dark ink at the measuring scale, no candidate angle
    scores above 0 (every angle ties): the result is None (GC44 (a), (a′)). That covers an empty
    mask and one whose few pixels vanish in the reduction.
    """
    cv2, np = _modules()
    skew = options["skew"]
    step, span = float(skew["step_deg"]), float(skew["range_deg"])
    mask = np.asarray(dark)
    if mask.ndim != 2:
        raise ValueError("page_skew reads a two-dimensional mask")
    if not mask.any():
        return None
    rows = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((1, int(skew["row_close_px"])), np.uint8))
    small = cv2.resize(rows * 255, None, fx=float(skew["scale"]), fy=float(skew["scale"]))
    centre = (small.shape[1] / 2, small.shape[0] / 2)
    n = round(span / step)
    best, best_angle = -1.0, 0.0
    for k in range(-n, n + 1):
        angle = round(k * step, 6)  # the decimal angle: k / 10.0 exactly for a 0.1° step
        turned = cv2.warpAffine(small, cv2.getRotationMatrix2D(centre, -angle, 1.0), small.shape[::-1])
        variance = float(np.var(turned.sum(1)))
        if variance > best:
            best, best_angle = variance, angle
    if best <= 0.0:  # every angle ties: nothing measured at this scale (GC44 (a′))
        return None
    return best_angle + 0.0


def axis_deviation(angle_deg: float, skew_deg: Optional[float]) -> float:
    """δ(α) = min((α − skew) mod 90, 90 − (α − skew) mod 90), in degrees (§3.0, item 4).

    A null skew (no dark ink at the measuring scale) enters as 0, the rule's input (GC44 (b)).
    """
    d = (angle_deg - (0.0 if skew_deg is None else skew_deg)) % 90.0
    return min(d, 90.0 - d) + 0.0


def is_non_axis(angle_deg: float, skew_deg: Optional[float], options: Mapping[str, Any]) -> bool:
    """True when δ(α) ≥ `non_axis_deg`: the direction is off the page's axes (§3.0, item 4)."""
    return axis_deviation(angle_deg, skew_deg) >= float(options["non_axis_deg"])

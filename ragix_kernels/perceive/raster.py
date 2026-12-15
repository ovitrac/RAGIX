"""
perceive.raster — page rasters, and the two definitions every scan lane shares.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

Shared definitions (WP-SCAN INTERFACES R-4 and R-10). The other lanes import them and
never re-implement them:

- `FRAME_TOL_PT`: the tolerance, in points, of every frame check against the perception
  manifest's page entry (`width_pt`, `height_pt`, `rotation_applied`). Pixel sizes, rotations and `raster_dpi`
  are compared exactly; only point sizes use this tolerance.
- `pixel_sha256(mode, width_px, height_px, data)`: the identity of a raster's pixels,
  independent of any file format. SHA-256 of the ASCII `mode`, NUL, `width_px` in decimal,
  NUL, `height_px` in decimal, NUL, then the pixel rows, row-major and packed
  (`width_px` x channels bytes per row, no stride padding), channels in the order the
  mode names. Callers pass `image.mode, image.width, image.height, image.tobytes()`.

Page rasters. Every page is rendered twice, by pdfium through pypdfium2, at 300 dpi, in
the display frame (the page's own `/Rotate` applied) over the crop box:

- `display-rgb` (mode RGB) for the marks library;
- `display-l` (mode L, pdfium's own grey conversion) for the second reading and the
  page-orientation reading, the same call as the `ocr-direct/1` baseline of the scan evaluation.

pdfium's native colour buffer is BGR; the RGB image here is in RGB order, and that is what
`pixel_sha256` hashes. The same pixels give the same hash whatever the file format, but
a different pdfium build may give other pixels: every record names its build.

Import cost: the standard library only. pypdfium2 is imported inside `renderer_info`, and
Pillow is used only through the images pypdfium2 returns, so kernel discovery and the
other lanes can import this module without the scan environment.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Any, Dict, Mapping

#: Tolerance (points) of every frame check against the manifest's page entry (R-4).
FRAME_TOL_PT: float = 0.01

#: Resolution of every page raster, and the dpi tag written into its PNG.
RASTER_DPI: int = 300

#: Raster roles and their image modes (X6).
ROLE_MODES: Mapping[str, str] = {"display-rgb": "RGB", "display-l": "L"}

#: Channels per pixel for the modes R-10 defines. Any other mode is refused rather than guessed.
_CHANNELS: Mapping[str, int] = {"L": 1, "RGB": 3}

#: Keys of a page's `rasters[]` entry in the perception manifest.
MANIFEST_KEYS = ("role", "mode", "width_px", "height_px", "raster_dpi", "pixel_sha256")

#: Keys of the document-level raster header of reading2/1 and marks/1 (GC11).
HEADER_KEYS = ("role", "renderer", "renderer_version", "pdfium", "raster_dpi", "mode", "frame", "crop")


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def pixel_sha256(mode: str, width_px: int, height_px: int, data: bytes) -> str:
    """Return the R-10 identity of a raster's pixels, as 64 lower-case hex digits.

    `data` holds the packed pixel rows: exactly `width_px * height_px * channels` bytes.
    A buffer of any other length (a stride-padded pdfium buffer, for instance) is refused,
    as is a mode R-10 does not define: a wrong hash would otherwise pass silently.
    """
    if mode not in _CHANNELS:
        raise ValueError(f"mode {mode!r} is not defined by R-10 (expected one of {sorted(_CHANNELS)})")
    _positive_int("width_px", width_px)
    _positive_int("height_px", height_px)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"data must be bytes-like, got {type(data).__name__}")
    expected = width_px * height_px * _CHANNELS[mode]
    if len(data) != expected:
        raise ValueError(
            f"data holds {len(data)} bytes; {mode} {width_px}x{height_px} packed rows need {expected} "
            "(no stride padding)"
        )
    digest = hashlib.sha256()
    digest.update(f"{mode}\0{width_px}\0{height_px}\0".encode("ascii"))
    digest.update(data)
    return digest.hexdigest()


def renderer_info() -> Dict[str, str]:
    """Name the renderer build: pypdfium2's version and the pdfium build it carries."""
    import pypdfium2.version as version  # lazy: the scan environment only

    return {
        "renderer": "pypdfium2",
        "renderer_version": str(version.PYPDFIUM_INFO),
        "pdfium": str(version.PDFIUM_INFO),
    }


@dataclass(frozen=True)
class Raster:
    """A rendered page: the image (a PIL image owning its pixels) and its record."""

    image: Any
    record: Mapping[str, Any]


def render_page(page: Any, role: str, raster_dpi: int = RASTER_DPI) -> Raster:
    """Render one page in the display frame for `role`, and describe it.

    `page` is a `pypdfium2.PdfPage`. The call is the `ocr-direct/1` baseline's call:
    `page.render(scale=raster_dpi / 72, grayscale=<role is display-l>, rotation=0)`.
    `rotation=0` adds no turn: pdfium applies the page's own `/Rotate`, so the raster is
    in the displayed frame. The image is copied out of pdfium's buffer, so it stays valid
    after the bitmap is released.

    The record holds `role`, the renderer build (`renderer`, `renderer_version`, `pdfium`),
    `raster_dpi`, `mode`, `frame` = "display", `crop` = "cropbox", `width_px`, `height_px`
    and `pixel_sha256` (R-10). A render whose mode is not the role's is refused, never converted.
    """
    if role not in ROLE_MODES:
        raise ValueError(f"unknown raster role {role!r} (expected one of {sorted(ROLE_MODES)})")
    _positive_int("raster_dpi", raster_dpi)
    mode = ROLE_MODES[role]

    bitmap = page.render(scale=raster_dpi / 72, grayscale=(mode == "L"), rotation=0)
    try:
        image = bitmap.to_pil().copy()
    finally:
        bitmap.close()
    if image.mode != mode:
        raise RuntimeError(f"pdfium returned a {image.mode} raster for role {role!r}; expected {mode}")

    width_px, height_px = image.size
    record = {
        "role": role,
        **renderer_info(),
        "raster_dpi": raster_dpi,
        "mode": mode,
        "frame": "display",
        "crop": "cropbox",
        "width_px": width_px,
        "height_px": height_px,
        "pixel_sha256": pixel_sha256(mode, width_px, height_px, image.tobytes()),
    }
    return Raster(image=image, record=record)


def manifest_entry(record: Mapping[str, Any]) -> Dict[str, Any]:
    """The page's `rasters[]` entry in the perception manifest (the build is in `components`)."""
    return {key: record[key] for key in MANIFEST_KEYS}


def raster_header(record: Mapping[str, Any]) -> Dict[str, Any]:
    """The document-level `raster` header of reading2/1 and marks/1 (GC11): no per-page fields."""
    return {key: record[key] for key in HEADER_KEYS}


def png_bytes(image: Any, raster_dpi: int = RASTER_DPI) -> bytes:
    """Encode `image` as PNG, tagged `raster_dpi` dpi.

    Tesseract's `--psm 0` ignores `--dpi` and reads this tag; an untagged PNG makes it guess
    ("Invalid resolution 0 dpi"), so every PNG handed to Tesseract comes from here. The bytes depend on
    the Pillow build as well as the pixels: a retained raster's file hash is compared within
    one environment only, its `pixel_sha256` across them.
    """
    _positive_int("raster_dpi", raster_dpi)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", dpi=(raster_dpi, raster_dpi))
    return buffer.getvalue()

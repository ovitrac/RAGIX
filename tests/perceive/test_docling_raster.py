"""
WP-SCAN perception stage — `perceive.raster`: the frame tolerance, the R-10 pixel hash, page rasters.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

Three groups:

1. The shared definitions, build-free: `FRAME_TOL_PT`, and `pixel_sha256` against its known
   answers, written out from the R-10 text so the recipe is checked, not just replayed.
2. The import cost: importing the module loads neither pypdfium2 nor Pillow (nor Docling,
   torch or OpenCV), since kernel discovery and the other lanes import it outside the scan
   environment.
3. Page rasters, rendered by whatever pypdfium2 build runs the tests. No render hash is
   hard-coded here: a different pdfium build may give other pixels. The tests assert what
   holds for every build: modes, sizes, the display frame, RGB channel order, two renders
   alike, and records that describe their images.

The PDFs are written byte by byte below: one page, one blue rectangle, optional /Rotate and
/CropBox. No file leaves the test.
"""

from __future__ import annotations

import hashlib
import io
import subprocess
import sys
from pathlib import Path

import pytest

from ragix_kernels.perceive import raster
from ragix_kernels.perceive.raster import (
    FRAME_TOL_PT,
    HEADER_KEYS,
    MANIFEST_KEYS,
    RASTER_DPI,
    ROLE_MODES,
    manifest_entry,
    pixel_sha256,
    png_bytes,
    raster_header,
    render_page,
)

ROOT = Path(__file__).resolve().parents[2]

# R-10 known answers, agreed 2026-12-07 and reproduced by a separate implementation.
KAT_L = ("L", 2, 2, bytes([0x00, 0x40, 0x80, 0xFF]),
         "62193a50e8e56eb4c90f16dd91dbf4819ba17063191e7f22555167e8ed1ccb30")
KAT_RGB = ("RGB", 2, 1, bytes([0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF]),
           "2e8a134a1a312f8fd10524e95a8241a0568a79d00695bab147dc2093d8cdeb21")

PAGE_W, PAGE_H = 595.2, 841.92          # points
RECT = (72.0, 72.0, 144.0, 216.0)       # x, y, w, h in user space (bottom-left origin), points
BLUE, WHITE = (0, 0, 255), (255, 255, 255)


# --------------------------------------------------------------------- shared definitions


def test_frame_tolerance_is_a_hundredth_of_a_point():
    assert FRAME_TOL_PT == 0.01
    assert isinstance(FRAME_TOL_PT, float)


@pytest.mark.parametrize("kat", [KAT_L, KAT_RGB], ids=["L-2x2", "RGB-2x1"])
def test_pixel_sha256_known_answers(kat):
    mode, width, height, data, expected = kat
    assert pixel_sha256(mode, width, height, data) == expected


@pytest.mark.parametrize("kat", [KAT_L, KAT_RGB], ids=["L-2x2", "RGB-2x1"])
def test_known_answers_follow_the_r10_text(kat):
    """ASCII mode, NUL, decimal width, NUL, decimal height, NUL, then the packed rows."""
    mode, width, height, data, expected = kat
    text = mode.encode("ascii") + b"\0" + str(width).encode("ascii") + b"\0" + str(height).encode("ascii") + b"\0"
    assert hashlib.sha256(text + data).hexdigest() == expected


def test_rgb_known_answer_through_pillow_tobytes():
    image_module = pytest.importorskip("PIL.Image")
    image = image_module.frombytes("RGB", (2, 1), KAT_RGB[3])
    assert pixel_sha256(image.mode, image.width, image.height, image.tobytes()) == KAT_RGB[4]


def test_channel_order_is_part_of_the_identity():
    """pdfium's native order is BGR; the same pixels in BGR order are another raster."""
    red_blue_as_bgr = bytes([0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00])
    assert pixel_sha256("RGB", 2, 1, red_blue_as_bgr) != KAT_RGB[4]


def test_bytes_like_inputs_agree():
    mode, width, height, data, expected = KAT_L
    assert pixel_sha256(mode, width, height, bytearray(data)) == expected
    assert pixel_sha256(mode, width, height, memoryview(data)) == expected


def test_padded_rows_are_refused():
    """A 3-pixel-wide L raster padded to a 4-byte stride is 8 bytes, not the packed 6."""
    with pytest.raises(ValueError, match="no stride padding"):
        pixel_sha256("L", 3, 2, bytes(8))


@pytest.mark.parametrize("mode", ["RGBA", "1", "BGR", "l", "P"])
def test_modes_outside_r10_are_refused(mode):
    with pytest.raises(ValueError, match="not defined by R-10"):
        pixel_sha256(mode, 1, 1, bytes(4))


@pytest.mark.parametrize("width,height", [(0, 1), (1, -1), (True, 1), (1, 2.0)])
def test_sizes_must_be_positive_ints(width, height):
    with pytest.raises(ValueError):
        pixel_sha256("L", width, height, b"\0")


def test_data_must_be_bytes_like():
    with pytest.raises(TypeError):
        pixel_sha256("L", 1, 1, "\0")


# --------------------------------------------------------------------------- import cost


def test_import_loads_no_scan_dependency():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import ragix_kernels.perceive.raster; "
        "heavy = [m for m in ('pypdfium2', 'PIL', 'docling', 'torch', 'cv2') if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT)], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == ""


# --------------------------------------------------------------------------- page rasters


def _pdf(rotate: int = 0, cropbox: tuple | None = None) -> bytes:
    """One page, one blue rectangle at RECT; optional /Rotate and /CropBox."""
    x, y, w, h = RECT
    content = f"0 0 1 rg {x} {y} {w} {h} re f".encode("ascii")
    page = f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] /Rotate {rotate}"
    if cropbox is not None:
        page += " /CropBox [{} {} {} {}]".format(*cropbox)
    page += " /Resources << >> /Contents 4 0 R >>"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        page.encode("ascii"),
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.7\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % number + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for offset in offsets:
        out.write(b"%010d 00000 n \n" % offset)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref))
    return out.getvalue()


@pytest.fixture
def pdfium():
    return pytest.importorskip("pypdfium2")


def _page(pdfium, **kwargs):
    document = pdfium.PdfDocument(_pdf(**kwargs))
    return document, document[0]


def _px(points: float) -> int:
    return int(points * RASTER_DPI / 72)


@pytest.mark.parametrize("role", sorted(ROLE_MODES))
def test_record_describes_its_image(pdfium, role):
    _document, page = _page(pdfium)
    result = render_page(page, role)
    image, record = result.image, result.record
    mode = ROLE_MODES[role]

    assert image.mode == mode
    assert set(record) == {"role", "renderer", "renderer_version", "pdfium", "raster_dpi", "mode",
                           "frame", "crop", "width_px", "height_px", "pixel_sha256"}
    assert record["role"] == role and record["mode"] == mode
    assert record["raster_dpi"] == RASTER_DPI
    assert record["frame"] == "display" and record["crop"] == "cropbox"
    assert (record["width_px"], record["height_px"]) == image.size
    assert record["pixel_sha256"] == pixel_sha256(mode, image.width, image.height, image.tobytes())
    assert {k: record[k] for k in ("renderer", "renderer_version", "pdfium")} == raster.renderer_info()


def test_size_comes_from_the_page_at_300_dpi(pdfium):
    _document, page = _page(pdfium)
    rgb, grey = render_page(page, "display-rgb"), render_page(page, "display-l")
    assert rgb.image.size == grey.image.size
    width_px, height_px = rgb.image.size
    assert abs(width_px - PAGE_W * RASTER_DPI / 72) <= 1
    assert abs(height_px - PAGE_H * RASTER_DPI / 72) <= 1


def test_rgb_raster_is_in_rgb_order(pdfium):
    """The blue rectangle reads (0, 0, 255): pdfium's BGR buffer is reordered, not hashed raw."""
    _document, page = _page(pdfium)
    image = render_page(page, "display-rgb").image
    x, y, w, h = RECT
    inside = (_px(x + w / 2), _px(PAGE_H - (y + h / 2)))     # top-left origin
    assert image.getpixel(inside) == BLUE
    assert image.getpixel((5, 5)) == WHITE


def test_grey_raster_is_pdfiums_own_conversion(pdfium):
    _document, page = _page(pdfium)
    image = render_page(page, "display-l").image
    x, y, w, h = RECT
    assert image.getpixel((_px(x + w / 2), _px(PAGE_H - (y + h / 2)))) < 255
    assert image.getpixel((5, 5)) == 255


def test_rotate_90_renders_the_displayed_frame(pdfium):
    """/Rotate 90 swaps the sizes, and a user-space point (x, y) lands at (y, x), top-left origin."""
    _document, upright = _page(pdfium)
    _document_90, turned = _page(pdfium, rotate=90)
    upright_size = render_page(upright, "display-rgb").image.size
    image = render_page(turned, "display-rgb").image
    assert image.size == (upright_size[1], upright_size[0])

    x, y, w, h = RECT
    assert image.getpixel((_px(y + h / 2), _px(x + w / 2))) == BLUE
    assert image.getpixel((5, 5)) == WHITE


def test_crop_box_bounds_the_raster(pdfium):
    inset = 36.0
    crop = (inset, inset, PAGE_W - inset, PAGE_H - inset)
    _document, page = _page(pdfium, cropbox=crop)
    image = render_page(page, "display-rgb").image
    assert abs(image.width - (PAGE_W - 2 * inset) * RASTER_DPI / 72) <= 1
    assert abs(image.height - (PAGE_H - 2 * inset) * RASTER_DPI / 72) <= 1

    x, y, w, h = RECT    # the rectangle's centre, now measured from the crop box's top-left corner
    assert image.getpixel((_px(x + w / 2 - inset), _px((PAGE_H - inset) - (y + h / 2)))) == BLUE


@pytest.mark.parametrize("role", sorted(ROLE_MODES))
def test_two_renders_are_the_same_raster(pdfium, role):
    _document, page = _page(pdfium, rotate=90)
    first, second = render_page(page, role), render_page(page, role)
    assert first.record == second.record
    assert first.image.tobytes() == second.image.tobytes()


def test_roles_and_resolution_are_checked_before_rendering(pdfium):
    _document, page = _page(pdfium)
    with pytest.raises(ValueError, match="unknown raster role"):
        render_page(page, "display-rgba")
    with pytest.raises(ValueError):
        render_page(page, "display-l", raster_dpi=0)


def test_manifest_entry_and_header_are_projections(pdfium):
    _document, page = _page(pdfium)
    record = render_page(page, "display-rgb").record
    entry, header = manifest_entry(record), raster_header(record)
    assert tuple(entry) == MANIFEST_KEYS
    assert tuple(header) == HEADER_KEYS
    assert "pdfium" in header                      # GC11: the marks header names the pdfium build
    assert not {"width_px", "height_px", "pixel_sha256"} & set(header)
    assert all(entry[k] == record[k] for k in entry) and all(header[k] == record[k] for k in header)


def test_png_is_tagged_and_keeps_the_pixels(pdfium):
    image_module = pytest.importorskip("PIL.Image")
    _document, page = _page(pdfium)
    result = render_page(page, "display-l")
    data = png_bytes(result.image)
    assert data == png_bytes(result.image)
    reread = image_module.open(io.BytesIO(data))
    assert tuple(round(v) for v in reread.info["dpi"]) == (RASTER_DPI, RASTER_DPI)
    reread.load()
    assert pixel_sha256(reread.mode, reread.width, reread.height, reread.tobytes()) == result.record["pixel_sha256"]

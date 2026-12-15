"""
reading2/1: the second reading of each page, by Tesseract directly, with S4's ``ocr-direct/1`` argv.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

Standard library only (S1 draft §3.5).

- argv ``tesseract <png> stdout --dpi 300 -l fra+eng --psm 1 tsv``, verbatim (GC1), on the page's
  ``display-l`` raster tagged 300 dpi; environment ``OMP_THREAD_LIMIT=1``, ``TESSDATA_PREFIX``
  unset, on the Tesseract subprocess only (X7, GC2).
- A stderr saying "Estimating resolution" or "Invalid resolution" refuses the page:
  ``status: "refused"``, ``reason: "resolution-guessed"``, no words. A Tesseract error fails it.
  Either is a counted ``reading2-page-refused`` event; the Docling outputs are unaffected.
- Word boxes are in the top-left pixel frame of the raster Tesseract was given; the page's
  ``frame`` declares both sizes, so a consumer converts px → pt per axis.
- ``options_sha256`` covers the top level minus ``source_sha256``, ``options_sha256`` and
  ``pages`` (GC3): a different pdfium build changes it, through ``raster``.
- ``orientation_ref`` is copied per page from the manifest's ``orientation``: recorded, never
  consumed, and never at the top level, where a result would enter the configuration hash.
- ``word_order_rotation`` gives a page's reading direction from its words (INTERFACES GC41 (6)).
  It never gives an angle to act on; a consumer uses it only to withhold ``orientation/1``'s.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ragix_kernels.perceive.manifest import (
    READING2_ARGV,
    READING2_SCHEMA,
    argv_sha256,
    canonical_json,
    sha256_hex,
)
from ragix_kernels.perceive.orientation import (
    TESSERACT_ENV,
    Runner,
    orientation_ref,
    resolution_guessed,
    run_tesseract,
)

ENGINE = "tesseract"
PSM = 1
#: The argv's ``-l``, in argv order. Fixed by ``ocr-direct/1``; it does not follow ``ocr.langs``.
LANGS = READING2_ARGV[READING2_ARGV.index("-l") + 1].split("+")
#: The traineddata files the reading depends on: its languages, and ``osd`` for psm 1's own OSD.
TESSDATA_LANGS = (*LANGS, "osd")
RASTER_KEYS = ("role", "renderer", "renderer_version", "pdfium", "raster_dpi", "mode", "frame", "crop")
FAILED_REASON = "tesseract-error"
REFUSED_REASON = "resolution-guessed"


def header(*, engine_version: str | None, tessdata: Mapping[str, str | None],
           raster: Mapping[str, Any]) -> dict[str, Any]:
    """Every top-level field but ``source_sha256`` and ``pages``, with its ``options_sha256``."""
    raster = {key: raster[key] for key in RASTER_KEYS}
    if raster["role"] != "display-l" or raster["mode"] != "L":
        raise ValueError("reading2/1 reads the display-l raster (mode L)")
    head: dict[str, Any] = {
        "schema": READING2_SCHEMA, "engine": ENGINE, "engine_version": engine_version, "psm": PSM,
        "langs": list(LANGS), "argv": list(READING2_ARGV), "argv_sha256": argv_sha256(READING2_ARGV),
        "tessdata": dict(sorted(tessdata.items())), "raster": raster, "env": dict(TESSERACT_ENV),
    }
    head["options_sha256"] = sha256_hex(canonical_json(head))  # GC3
    return head


def frame(page: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """The page's pixel frame: the raster's size and identity, the page's displayed size."""
    if record["role"] != "display-l":
        raise ValueError("reading2/1's frame is the display-l raster's")
    return {"origin": "top-left", "unit": "px", "raster_dpi": record["raster_dpi"],
            "width_px": record["width_px"], "height_px": record["height_px"],
            "width_pt": page["width_pt"], "height_pt": page["height_pt"],
            "rotation_applied": page["rotation_applied"], "pixel_sha256": record["pixel_sha256"]}


def parse_tsv(text: str) -> list[dict[str, Any]]:
    """Tesseract's TSV → its words (level 5 rows), box ``[left, top, right, bottom]`` in px."""
    lines = text.splitlines()
    if not lines or not lines[0].startswith("level\t"):
        raise ValueError("not a Tesseract TSV")
    columns = lines[0].split("\t")
    words = []
    for line in lines[1:]:
        if not line:
            continue
        row = dict(zip(columns, line.split("\t")))
        if len(row) != len(columns):
            raise ValueError(f"TSV row with {len(row)} of {len(columns)} columns")
        if row["level"] != "5":
            continue
        left, top = int(row["left"]), int(row["top"])
        words.append({"block": int(row["block_num"]), "par": int(row["par_num"]),
                      "line": int(row["line_num"]), "word": int(row["word_num"]),
                      "text": row["text"], "conf": float(row["conf"]),
                      "bbox": [left, top, left + int(row["width"]), top + int(row["height"])]})
    return words


def word_order_rotation(words: Sequence[Mapping[str, Any]]) -> int | None:
    """The reading direction of a page's psm 1 words, as ``content_rotation``, or ``None``.

    INTERFACES GC41 (6), measured as ``psm1_direction`` on G2 (``G2_prep/S1_g2_measure``).
    For each line, keyed by (``block``, ``par``, ``line``) and holding at least two words, the
    vector from the first word's box centre to the last's, in ``word`` order, is summed over the
    page. The box frame is ``parse_tsv``'s: px, top-left origin, y downwards. The dominant axis
    gives the clockwise turn that makes the text upright: +x 0, −x 180, +y 270, −y 90.
    ``None`` when no line holds two words, or when |sx| = |sy| (a tie, as in GC44 (a′)).
    Pure, with no threshold and nothing fitted.
    """
    lines: dict[tuple[int, int, int], list[Mapping[str, Any]]] = {}
    for w in words:
        lines.setdefault((w["block"], w["par"], w["line"]), []).append(w)
    sx = sy = 0.0
    for line in lines.values():
        if len(line) < 2:
            continue
        ordered = sorted(line, key=lambda w: w["word"])
        (x0, y0), (x1, y1) = (((w["bbox"][0] + w["bbox"][2]) / 2, (w["bbox"][1] + w["bbox"][3]) / 2)
                              for w in (ordered[0], ordered[-1]))
        sx += x1 - x0
        sy += y1 - y0
    if abs(sx) > abs(sy):
        return 0 if sx > 0 else 180
    if abs(sy) > abs(sx):
        return 270 if sy > 0 else 90
    return None


def read_page(png: bytes, *, page: Mapping[str, Any], record: Mapping[str, Any],
              orientation: Mapping[str, Any], run: Runner | None = None) -> dict[str, Any]:
    """One reading2/1 page entry from the page's tagged ``display-l`` PNG.

    ``page`` is the manifest's page entry (``page``, ``width_pt``, ``height_pt``,
    ``rotation_applied``), ``record`` its ``display-l`` raster record, ``orientation`` its
    orientation/1. ``tsv_sha256`` is the hash of the TSV bytes read; ``null`` when there is no
    reading (refused or failed).
    """
    done = (run or (lambda argv, data: run_tesseract(argv, data)))(READING2_ARGV, png)
    entry: dict[str, Any] = {"page": int(page["page"])}
    words: list[dict[str, Any]] = []
    if resolution_guessed(done.stderr):
        entry.update(status="refused", reason=REFUSED_REASON, tsv_sha256=None)
    elif done.returncode != 0:
        entry.update(status="failed", reason=FAILED_REASON, tsv_sha256=None)
    else:
        try:
            words = parse_tsv(done.stdout.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, KeyError):
            entry.update(status="failed", reason=FAILED_REASON, tsv_sha256=None)
        else:
            entry.update(status="read", tsv_sha256=sha256_hex(done.stdout))
    entry.update(frame=frame(page, record), orientation_ref=orientation_ref(orientation), words=words)
    return entry


def document(source_sha256: str, head: Mapping[str, Any], pages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {**head, "source_sha256": source_sha256, "pages": [dict(p) for p in pages]}


def document_bytes(doc: Mapping[str, Any]) -> bytes:
    """The sidecar's bytes (canonical form); its file is named by their SHA-256."""
    return canonical_json(doc).encode("utf-8")

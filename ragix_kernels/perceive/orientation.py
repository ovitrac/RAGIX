"""
orientation/1: one page-level Tesseract OSD reading, and the direct-Tesseract helpers both readings share.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

Standard library only. The runner calls it once per page, on the ``display-l`` raster tagged
300 dpi (``raster.png_bytes``), before Docling, marks and reading2 use the page (S1 draft §3.7).

- argv ``tesseract <png> stdout --dpi 300 --psm 0 -l osd``, fingerprinted by GC1. In ``--psm 0``
  Tesseract 5.3.4 ignores ``--dpi`` and reads the PNG's tag, so the resolution is declared twice.
- A stderr saying "Estimating resolution" or "Invalid resolution" refuses the reading
  (``status: "refused"``): a guessed resolution is never used, whatever it gave.
- ``content_rotation`` is Tesseract's "Rotate": the clockwise turn that makes the text upright in
  the display frame. It is ``null`` exactly when ``status`` is not ``ok``. No confidence threshold:
  ``confidence`` is recorded, never used to filter.
- The direct Tesseract calls run in ``ocr-direct/1``'s environment: ``OMP_THREAD_LIMIT=1`` and
  ``TESSDATA_PREFIX`` unset, on the Tesseract subprocess only (X7, GC2).
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ragix_kernels.perceive.manifest import ORIENTATION_ARGV, ORIENTATION_SCHEMA, argv_sha256

RESOLUTION_GUESSED = ("Estimating resolution", "Invalid resolution")
#: reading2/1's recorded ``env`` (GC2): a string, and the unset key kept present as ``null``.
TESSERACT_ENV = {"OMP_THREAD_LIMIT": "1", "TESSDATA_PREFIX": None}
ROTATIONS = (0, 90, 180, 270)
DEFAULT_TIMEOUT_S = 120


@dataclass(frozen=True)
class TesseractRun:
    returncode: int | None  # None: timed out or could not start
    stdout: bytes
    stderr: str


Runner = Callable[[Sequence[str], bytes], TesseractRun]


def tesseract_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment of a direct Tesseract call: ``base`` with ``TESSERACT_ENV`` applied."""
    env = dict(os.environ if base is None else base)
    for key, value in TESSERACT_ENV.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


def concrete_argv(argv: Sequence[str], cmd: str, png_path: str) -> list[str]:
    """The fingerprinted argv with its two literals resolved: the command and the image path."""
    out = list(argv)
    if out[0] != "tesseract" or out.count("<png>") != 1:
        raise ValueError("a fingerprinted argv starts with 'tesseract' and names '<png>' once")
    out[0] = cmd
    out[out.index("<png>")] = png_path
    return out


def run_tesseract(argv: Sequence[str], png: bytes, *, cmd: str = "tesseract",
                  workdir: str | Path | None = None, timeout_s: float = DEFAULT_TIMEOUT_S) -> TesseractRun:
    """Run one fingerprinted argv on ``png`` (written to a private file, removed after)."""
    with tempfile.TemporaryDirectory(dir=workdir, prefix="tess-") as tmp:
        image = Path(tmp) / "page.png"
        image.write_bytes(png)
        try:
            done = subprocess.run(concrete_argv(argv, cmd, str(image)), cwd=tmp, env=tesseract_env(),
                                  capture_output=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return TesseractRun(None, b"", f"timed out after {timeout_s} s")
        except OSError as error:
            return TesseractRun(None, b"", f"could not start: {error.strerror}")
        return TesseractRun(done.returncode, done.stdout,
                            done.stderr.decode("utf-8", errors="replace").replace(tmp, "<tmp>"))


def resolution_guessed(stderr: str) -> bool:
    return any(marker in stderr for marker in RESOLUTION_GUESSED)


# ------------------------------------------------------------------ versions and traineddata

def tesseract_version(cmd: str = "tesseract") -> str | None:
    """``"5.3.4"`` from ``tesseract --version``; ``None`` when it cannot be read."""
    try:
        done = subprocess.run([cmd, "--version"], env=tesseract_env(), capture_output=True,
                              timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (done.stdout + done.stderr).decode("utf-8", errors="replace")
    match = re.search(r"^tesseract\s+v?(\S+)", text, re.MULTILINE)
    return match.group(1) if match else None


def tessdata_dir(cmd: str = "tesseract") -> Path | None:
    """The directory Tesseract reads its languages from, in the direct-call environment."""
    try:
        done = subprocess.run([cmd, "--list-langs"], env=tesseract_env(), capture_output=True,
                              timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (done.stdout + done.stderr).decode("utf-8", errors="replace")
    match = re.search(r'List of available languages in "([^"]+)"', text)
    return Path(match.group(1)) if match else None


def tessdata_sha256(langs: Sequence[str], cmd: str = "tesseract") -> dict[str, str | None]:
    """SHA-256 of each ``<lang>.traineddata``; ``None`` for a language not installed."""
    root = tessdata_dir(cmd)
    out: dict[str, str | None] = {}
    for lang in sorted(set(langs)):
        path = root / f"{lang}.traineddata" if root else None
        out[lang] = hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None
    return out


# ------------------------------------------------------------------ the reading

_OSD_FIELDS = {"Orientation in degrees": "orientation_deg", "Rotate": "rotate",
               "Orientation confidence": "orientation_confidence", "Script": "script",
               "Script confidence": "script_confidence"}


def parse_osd(stdout: str) -> dict[str, Any]:
    """Tesseract's ``--psm 0`` report → its five raw fields; ``ValueError`` if one is missing."""
    found: dict[str, Any] = {}
    for line in stdout.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() in _OSD_FIELDS:
            found[_OSD_FIELDS[key.strip()]] = value.strip()
    missing = sorted(set(_OSD_FIELDS.values()) - set(found))
    if missing:
        raise ValueError(f"OSD report lacks {missing}")
    return {"orientation_deg": int(found["orientation_deg"]), "rotate": int(found["rotate"]),
            "orientation_confidence": float(found["orientation_confidence"]),
            "script": found["script"], "script_confidence": float(found["script_confidence"])}


def _record(status: str, osd: Mapping[str, Any] | None = None) -> dict[str, Any]:
    ok = status == "ok"
    return {"schema": ORIENTATION_SCHEMA,
            "content_rotation": osd["rotate"] if ok else None,
            "confidence": osd["orientation_confidence"] if ok else None,
            "tesseract": {key: (osd[key] if ok else None)
                          for key in ("orientation_deg", "rotate", "script", "script_confidence")},
            "argv_sha256": argv_sha256(ORIENTATION_ARGV),
            "status": status}


def read_orientation(png: bytes, *, run: Runner | None = None) -> dict[str, Any]:
    """orientation/1 of one page from its tagged ``display-l`` PNG.

    ``run(argv, png)`` defaults to ``run_tesseract``; a guessed resolution refuses the reading,
    a Tesseract error, an unreadable report or a "Rotate" outside {0, 90, 180, 270} fails it.
    """
    done = (run or (lambda argv, data: run_tesseract(argv, data)))(ORIENTATION_ARGV, png)
    if resolution_guessed(done.stderr):
        return _record("refused")
    if done.returncode != 0:
        return _record("failed")
    try:
        osd = parse_osd(done.stdout.decode("utf-8", errors="replace"))
    except ValueError:
        return _record("failed")
    if osd["rotate"] not in ROTATIONS:
        return _record("failed")
    return _record("ok", osd)


def orientation_ref(orientation: Mapping[str, Any]) -> dict[str, Any]:
    """reading2/1's per-page copy of the manifest's ``orientation`` (E3): recorded, not consumed."""
    return {"argv_sha256": orientation["argv_sha256"],
            "content_rotation": orientation["content_rotation"],
            "status": orientation["status"]}

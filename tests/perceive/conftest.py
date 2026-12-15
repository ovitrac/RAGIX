"""Fixtures for the synthetic scans of WP-SCAN (lane S4).

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-07

Every document is generated at test time under pytest's ``tmp_path_factory``:
no PDF, PNG or ground-truth body is committed. A missing pinned font, Pillow
older than 12 or a missing numpy skips with its reason; a font is never
substituted. Baseline tests (Tesseract, the G2 set) are opt-in with
``SCAN_BASELINE=1``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from tests.perceive import scan_generators as G

GROUND_TRUTH = Path(__file__).parent / "ground_truth"


@pytest.fixture(scope="session")
def scan_fonts() -> G.FontSet:
    try:
        G._require_deps()
        return G.find_fonts()
    except G.ScanGenUnavailable as exc:
        pytest.skip(f"synthetic scans unavailable: {exc}")


@pytest.fixture(scope="session")
def scan_doc(scan_fonts, tmp_path_factory):
    """``scan_doc(doc_id)`` or ``scan_doc(recipe, preset, seed, storage="upright")``
    -> GeneratedDoc, generated once per session (S4 draft §11)."""
    root = tmp_path_factory.mktemp("scan_docs")
    cache: dict[tuple[str, str, int], G.GeneratedDoc] = {}

    def make(recipe: str, preset: str | None = None, seed: int | None = None,
             storage: str = "upright") -> G.GeneratedDoc:
        if preset is None and seed is None:
            recipe, preset, seed = G.parse_doc_id(recipe)
        else:
            recipe = G.twin_key(recipe, storage)
        key = (recipe, preset, seed)
        if key not in cache:
            cache[key] = G.generate(recipe, preset, seed, root, fonts=scan_fonts)
        return cache[key]

    return make


@pytest.fixture(scope="session")
def scan_set_g2():
    """Both G2 splits, parsed, each document labelled with its ``split``:
    ``{"calibration": set, "test": set, "documents": calibration + test}``."""
    sets = {"calibration": G.load_set(GROUND_TRUTH / "set_g2.json"),
            "test": G.load_set(GROUND_TRUTH / "set_g2_test.json")}
    sets["documents"] = sets["calibration"]["documents"] + sets["test"]["documents"]
    return sets


@pytest.fixture(scope="session")
def requires_tesseract():
    if shutil.which("tesseract") is None:
        pytest.skip("tesseract is not on PATH")


@pytest.fixture(scope="session")
def requires_scan_baseline():
    if os.environ.get("SCAN_BASELINE") != "1":
        pytest.skip("baseline tests are opt-in: set SCAN_BASELINE=1")

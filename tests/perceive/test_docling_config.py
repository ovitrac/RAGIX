"""
perceive_docling — the configuration: hashed options, their canonical form, and what never enters.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

S1 draft §2.3 (E3), FREEZE_S1 §1, INTERFACES GC1 and GC13; P-S1.20.
"""

from __future__ import annotations

import json
import math

import pytest

from ragix_kernels.perceive import lock as model_lock
from ragix_kernels.perceive.manifest import (
    CANONICAL_JSON,
    ORIENTATION_ARGV,
    READING2_ARGV,
    OptionsError,
    argv_sha256,
    canonical_json,
    options_sha256,
    resolve_options,
    runtime_settings,
)

LANGS = ["fra", "eng"]
MINIMAL = {"ocr": {"langs": LANGS}}


def _with(path: str, value) -> dict:
    """MINIMAL with one key path set."""
    config = json.loads(json.dumps(MINIMAL))
    *parents, leaf = path.split(".")
    node = config
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value
    return config


# ------------------------------------------------------------------ the canonical form

def test_canonical_settings_are_saqqaras():
    from ragix_kernels.saqqara.model import CANONICAL_JSON as SAQQARA

    assert CANONICAL_JSON == SAQQARA


def test_canonical_json_is_compact_sorted_utf8_and_refuses_nan():
    assert canonical_json({"b": 1, "a": "é"}) == '{"a":"é","b":1}'
    with pytest.raises(ValueError):
        canonical_json({"x": math.nan})


def test_gc1_argv_known_answers():
    assert argv_sha256(ORIENTATION_ARGV) == \
        "986f71c913e291941888f542be7605166a5963489240317b5adc1c65c982e503"
    assert argv_sha256(READING2_ARGV) == \
        "e6d37b1d67190f366932d784200791f08edb277502bea41ebb5409654fbf3df7"


def test_gc1_argvs_name_no_path_and_a_literal_command():
    for argv in (ORIENTATION_ARGV, READING2_ARGV):
        assert argv[0] == "tesseract" and argv[1] == "<png>"


# ------------------------------------------------------------------ the options object

def test_defaults_fill_every_hashed_key_nested():
    options = resolve_options(MINIMAL)
    assert options == {
        "device": "cpu",
        "threads": 4,
        "marks": {"enabled": True},
        "models": {"lock": sorted((dict(e) for e in model_lock.DEFAULT_LOCK),
                                  key=lambda e: e["repo_id"])},
        "ocr": {"engine": "tesseract-cli", "langs": ["fra", "eng"],
                "mode": "pdf_aware_layout_regions", "psm": None,
                "replace_broken_text_layer": False, "scale": 3.0},
        "orientation": {"argv_sha256": argv_sha256(ORIENTATION_ARGV), "pre_orient": True},
        "pages": {"first": 1, "last": None},
        "reading2": {"argv_sha256": argv_sha256(READING2_ARGV), "enabled": True},
        "table": {"mode": "accurate"},
    }


def test_gc13_ocr_mode_is_explicit_and_never_default():
    options = resolve_options(MINIMAL)
    assert options["ocr"]["mode"] == "pdf_aware_layout_regions"
    assert options["ocr"]["replace_broken_text_layer"] is False
    with pytest.raises(OptionsError):
        resolve_options(_with("ocr.mode", "default"))
    with pytest.raises(OptionsError):
        resolve_options(_with("ocr.replace_broken_text_layer", True))


def test_ocr_langs_is_required_and_keeps_its_order():
    with pytest.raises(OptionsError, match="required"):
        resolve_options({})
    a = resolve_options(_with("ocr.langs", ["fra", "eng"]))
    b = resolve_options(_with("ocr.langs", ["eng", "fra"]))
    assert a["ocr"]["langs"] == ["fra", "eng"]
    assert options_sha256(a) != options_sha256(b), "a change of order is a change of options"


def test_scale_is_a_float():
    a = resolve_options(_with("ocr.scale", 3))
    assert a["ocr"]["scale"] == 3.0 and isinstance(a["ocr"]["scale"], float)
    assert canonical_json(a) == canonical_json(resolve_options(MINIMAL))


def test_the_lock_is_a_set_of_repositories():
    forward = [dict(e) for e in model_lock.DEFAULT_LOCK]
    a = resolve_options(_with("models.lock", forward))
    b = resolve_options(_with("models.lock", list(reversed(forward))))
    assert a == b
    assert [e["repo_id"] for e in a["models"]["lock"]] == sorted(e["repo_id"] for e in forward)


NOT_HASHED = [
    ("source.path", "/somewhere/a.pdf"), ("source.glob", "*.PDF"), ("models.path", "/models"),
    ("runtime.python", "/env/bin/python"), ("runtime.timeout_s", 30), ("retain.rasters", True),
    ("ocr.tesseract_cmd", "/opt/bin/tesseract"),
]


@pytest.mark.parametrize("path,value", NOT_HASHED)
def test_p_s1_20_paths_and_runtime_never_enter_the_hash(path, value):
    options = resolve_options(_with(path, value))
    assert options == resolve_options(MINIMAL)
    assert value not in json.loads(canonical_json(options)).values()


HASHED = [
    ("device", "cuda"), ("threads", 2), ("ocr.psm", 6), ("ocr.scale", 2.0),
    ("ocr.langs", ["fra"]), ("table.mode", "fast"), ("pages.first", 2), ("pages.last", 3),
    ("orientation.pre_orient", False), ("marks.enabled", False),
]


@pytest.mark.parametrize("path,value", HASHED)
def test_p_s1_20_every_hashed_key_changes_the_hash(path, value):
    assert options_sha256(resolve_options(_with(path, value))) != options_sha256(resolve_options(MINIMAL))


def test_p_s1_20_reading2_off_changes_the_hash():
    off = _with("reading2.enabled", False)
    off["orientation"] = {"pre_orient": False}
    assert options_sha256(resolve_options(off)) != options_sha256(resolve_options(_with("orientation.pre_orient", False)))


@pytest.mark.parametrize("pre_orient", [None, True])
def test_gc41_10_pre_orientation_needs_reading2(pre_orient):
    # Q2 (v1.0.66): the word-order check reads reading2/1, so pre_orient (true by default) with
    # reading2 off is refused, never resolved to a turn on orientation/1 alone.
    config = _with("reading2.enabled", False)
    if pre_orient is not None:
        config["orientation"] = {"pre_orient": pre_orient}
    with pytest.raises(OptionsError, match="pre_orient needs reading2"):
        resolve_options(config)


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_gc41_10_pre_orient_is_a_boolean(value):
    with pytest.raises(OptionsError):
        resolve_options(_with("orientation.pre_orient", value))


@pytest.mark.parametrize("config", [
    {"ocr": {"langs": LANGS}, "lang": "fra"},
    {"ocr": {"langs": LANGS, "lang": "fra"}},
    {"ocr": {"langs": LANGS}, "osd_trace": False},
    {"ocr": {"langs": LANGS}, "orientation": {"argv_sha256": "0" * 64}},
    {"ocr": {"langs": LANGS}, "runtime": {"threads": 2}},
])
def test_unknown_keys_are_refused_not_ignored(config):
    with pytest.raises(OptionsError, match="unknown"):
        resolve_options(config)


@pytest.mark.parametrize("path,value", [
    ("device", "gpu"), ("threads", 0), ("threads", True), ("threads", 4.0),
    ("ocr.engine", "easyocr"), ("ocr.psm", 14), ("ocr.psm", -1), ("ocr.scale", 0),
    ("ocr.scale", math.inf), ("ocr.scale", True), ("ocr.langs", []), ("ocr.langs", "fra"),
    ("ocr.langs", ["fra", "fra"]), ("ocr.langs", ["fra+eng"]), ("table.mode", "medium"),
    ("pages.first", 0), ("pages.last", 0), ("reading2.enabled", 1), ("marks.enabled", "yes"),
])
def test_values_outside_the_table_are_refused(path, value):
    with pytest.raises(OptionsError):
        resolve_options(_with(path, value))


def test_pages_last_may_not_precede_first():
    config = _with("pages.first", 3)
    config["pages"]["last"] = 2
    with pytest.raises(OptionsError):
        resolve_options(config)


@pytest.mark.parametrize("mutate", [
    lambda lock: lock[0].update(commit="main"),
    lambda lock: lock[0].update(commit="v2.3.0"),
    lambda lock: lock[0]["files"].update({"model.safetensors": "not-a-sha"}),
    lambda lock: lock[0]["files"].update({"../escape.bin": "0" * 64}),
    lambda lock: lock.append(dict(lock[0])),
    lambda lock: lock[0].update(extra=1),
])
def test_a_lock_names_commits_and_hashes_never_branches(mutate):
    lock = [json.loads(json.dumps(e)) for e in model_lock.DEFAULT_LOCK]
    mutate(lock)
    with pytest.raises(OptionsError):
        resolve_options(_with("models.lock", lock))


def test_the_table_mode_needs_its_weights_in_the_lock():
    accurate_only = [json.loads(json.dumps(e)) for e in model_lock.DEFAULT_LOCK]
    for entry in accurate_only:
        entry["files"] = {k: v for k, v in entry["files"].items() if "/fast/" not in k}
    resolve_options(_with("models.lock", accurate_only))
    config = _with("models.lock", accurate_only)
    config["table"] = {"mode": "fast"}
    with pytest.raises(OptionsError, match="fast"):
        resolve_options(config)


# ------------------------------------------------------------------ the unhashed settings

def test_runtime_settings_defaults_and_the_unconfigured_case():
    assert runtime_settings({}) == {
        "source_path": None, "source_glob": "*.pdf", "models_path": None, "python": None,
        "timeout_s": 600, "retain_rasters": False, "tesseract_cmd": "tesseract"}


@pytest.mark.parametrize("path,value", [
    ("runtime.timeout_s", 0), ("retain.rasters", "no"), ("source.glob", ""),
    ("ocr.tesseract_cmd", ""), ("runtime.python", 3),
])
def test_runtime_settings_are_checked_too(path, value):
    with pytest.raises(OptionsError):
        runtime_settings(_with(path, value))

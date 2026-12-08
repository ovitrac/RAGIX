"""
perceive_docling — the model lock: every locked file present, from its commit, of its bytes.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

S1 draft §2.4; P-S1.6. Synthetic model trees, laid out as the hub client lays out a
``local_dir`` download. The real weights are checked only when ``RAGIX_SCAN_MODELS`` names
a models directory; nothing is ever fetched.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from ragix_kernels.perceive import lock as model_lock
from ragix_kernels.perceive.lock import (
    DEFAULT_LOCK,
    ModelMismatch,
    ModelsUnavailable,
    models_list,
    verify,
)
from ragix_kernels.perceive.manifest import refusal

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


def _tree(root: Path, files: dict[str, dict[str, bytes]], commits: dict[str, str | None]) -> list[dict]:
    """Write a models tree and return its lock."""
    lock = []
    for repo_id, contents in files.items():
        repo = model_lock.repo_dir(root, repo_id)
        for name, data in contents.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_bytes(data)
            if commits[repo_id] is not None:
                meta = repo / model_lock.METADATA_DIR / f"{name}.metadata"
                meta.parent.mkdir(parents=True, exist_ok=True)
                meta.write_text(f"{commits[repo_id]}\n{hashlib.sha256(data).hexdigest()}\n1.0\n")
        lock.append({"repo_id": repo_id, "commit": commits[repo_id] or COMMIT_A,
                     "files": {n: hashlib.sha256(d).hexdigest() for n, d in contents.items()}})
    return lock


FILES = {"org/layout": {"model.safetensors": b"layout weights"},
         "org/tables": {"artifacts/accurate/w.safetensors": b"accurate", "artifacts/fast/w.safetensors": b"fast!"}}
COMMITS = {"org/layout": COMMIT_A, "org/tables": COMMIT_B}


def test_verify_returns_the_model_files_sorted(tmp_path):
    lock = _tree(tmp_path, FILES, COMMITS)
    files = verify(tmp_path, list(reversed(lock)))
    assert [(f["repo_id"], f["file"], f["bytes"]) for f in files] == [
        ("org/layout", "model.safetensors", 14),
        ("org/tables", "artifacts/accurate/w.safetensors", 8),
        ("org/tables", "artifacts/fast/w.safetensors", 5)]
    assert files[0]["sha256"] == hashlib.sha256(b"layout weights").hexdigest()


def test_an_absent_file_is_a_mismatch(tmp_path):
    lock = _tree(tmp_path, FILES, COMMITS)
    (model_lock.repo_dir(tmp_path, "org/tables") / "artifacts/fast/w.safetensors").unlink()
    with pytest.raises(ModelMismatch) as caught:
        verify(tmp_path, lock)
    assert caught.value.signals == {"repo_id": "org/tables", "file": "artifacts/fast/w.safetensors",
                                    "expected": lock[1]["files"]["artifacts/fast/w.safetensors"],
                                    "found": None}


def test_another_commit_is_a_mismatch(tmp_path):
    lock = _tree(tmp_path, FILES, COMMITS)
    lock[0]["commit"] = COMMIT_B
    with pytest.raises(ModelMismatch) as caught:
        verify(tmp_path, lock)
    assert caught.value.signals["expected"] == COMMIT_B
    assert caught.value.signals["found"] == COMMIT_A


def test_a_file_without_download_metadata_is_a_mismatch(tmp_path):
    lock = _tree(tmp_path, FILES, {"org/layout": None, "org/tables": COMMIT_B})
    with pytest.raises(ModelMismatch) as caught:
        verify(tmp_path, lock)
    assert caught.value.signals["repo_id"] == "org/layout" and caught.value.signals["found"] is None


def test_other_bytes_are_a_mismatch(tmp_path):
    lock = _tree(tmp_path, FILES, COMMITS)
    (model_lock.repo_dir(tmp_path, "org/layout") / "model.safetensors").write_bytes(b"layout weightz")
    with pytest.raises(ModelMismatch) as caught:
        verify(tmp_path, lock)
    assert caught.value.signals["found"] == hashlib.sha256(b"layout weightz").hexdigest()


def test_a_mismatch_is_the_closed_refusal(tmp_path):
    lock = _tree(tmp_path, FILES, COMMITS)
    lock[0]["commit"] = COMMIT_B
    with pytest.raises(ModelMismatch) as caught:
        verify(tmp_path, lock)
    assert refusal("perception-model-mismatch", **caught.value.signals)["reason"] == \
        "perception-model-mismatch"


def test_an_absent_models_directory_is_unavailable_and_names_no_path(tmp_path):
    with pytest.raises(ModelsUnavailable) as caught:
        verify(tmp_path / "nowhere", [])
    signals = caught.value.signals
    assert refusal("perception-unavailable", **signals)["signals"] == \
        {"component": "models", "missing": "models.path"}
    assert str(tmp_path) not in repr(signals)


def test_models_are_named_by_commit_never_by_branch():
    assert models_list(list(reversed(DEFAULT_LOCK))) == [
        "docling-project/docling-layout-heron@8f39ad3c0b4c58e9c2d2c84a38465abf757272d8",
        "docling-project/docling-models@fc0f2d45e2218ea24bce5045f58a389aed16dc23"]


def test_the_default_lock_holds_the_three_weights_of_the_draft():
    names = {(e["repo_id"], n) for e in DEFAULT_LOCK for n in e["files"]}
    assert names == {
        ("docling-project/docling-layout-heron", "model.safetensors"),
        ("docling-project/docling-models",
         "model_artifacts/tableformer/accurate/tableformer_accurate.safetensors"),
        ("docling-project/docling-models",
         "model_artifacts/tableformer/fast/tableformer_fast.safetensors")}
    for mode, (repo_id, name) in model_lock.TABLE_WEIGHTS.items():
        assert (repo_id, name) in names, mode


@pytest.mark.skipif(not os.environ.get("RAGIX_SCAN_MODELS"),
                    reason="RAGIX_SCAN_MODELS names no models directory")
def test_the_installed_weights_match_the_lock():
    files = verify(os.environ["RAGIX_SCAN_MODELS"], DEFAULT_LOCK)
    assert {f["file"]: f["bytes"] for f in files} == {
        "model.safetensors": 171_658_996,
        "model_artifacts/tableformer/accurate/tableformer_accurate.safetensors": 212_758_388,
        "model_artifacts/tableformer/fast/tableformer_fast.safetensors": 145_453_276}

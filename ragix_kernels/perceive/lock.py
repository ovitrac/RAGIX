"""
The model lock: the weights a run may use, verified at every run, never downloaded.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

Standard library only. ``models.path`` holds one directory per repository, named as Docling's
own downloader names it (``repo_id`` with ``/`` → ``--``). Each file was fetched at a pinned commit
and the hub client wrote its download metadata beside it, under
``.cache/huggingface/download/<file>.metadata``: line 1 the commit, line 2 the ETag, line 3 a time.

Before conversion the runner checks, for every file the lock names: present, fetched at the
locked commit, and hashing to the locked SHA-256. Any difference is
``perception-model-mismatch {repo_id, file, expected, found}`` (S1 draft §2.4; P-S1.6). The
resolved commit is recorded, never a branch: Docling itself asks for the layout model at
``revision="main"``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

from ragix_kernels.perceive.manifest import OptionsError

LAYOUT_REPO = "docling-project/docling-layout-heron"
TABLE_REPO = "docling-project/docling-models"

#: The weights of S1 draft §2.4 (Appendix A.2): the default ``models.lock``.
DEFAULT_LOCK: tuple[dict[str, Any], ...] = (
    {"repo_id": LAYOUT_REPO,
     "commit": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8",
     "files": {"model.safetensors":
               "00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c"}},
    {"repo_id": TABLE_REPO,
     "commit": "fc0f2d45e2218ea24bce5045f58a389aed16dc23",
     "files": {"model_artifacts/tableformer/accurate/tableformer_accurate.safetensors":
               "2a7d6c924b3cd12fb99a09280ca9c33a89c5d60b93253617d2e088c1a40374d9",
               "model_artifacts/tableformer/fast/tableformer_fast.safetensors":
               "3119563aab5a7c96fda4d621119b63fd8806272b86c30936d15507616422f718"}},
)

#: ``table.mode`` → the TableFormer weights the lock must name (§2.3).
TABLE_WEIGHTS = {
    "accurate": (TABLE_REPO, "model_artifacts/tableformer/accurate/tableformer_accurate.safetensors"),
    "fast": (TABLE_REPO, "model_artifacts/tableformer/fast/tableformer_fast.safetensors"),
}

METADATA_DIR = Path(".cache") / "huggingface" / "download"


class ModelMismatch(Exception):
    """A locked file absent, fetched at another commit, or hashing to other bytes."""

    def __init__(self, repo_id: str, file: str, expected: str, found: str | None):
        super().__init__(f"{repo_id}/{file}: expected {expected}, found {found}")
        self.signals = {"repo_id": repo_id, "file": file, "expected": expected, "found": found}


class ModelsUnavailable(Exception):
    """``models.path`` is not a directory: ``perception-unavailable {component: models}``."""

    signals = {"component": "models", "missing": "models.path"}


def require_table_weights(lock: Sequence[Mapping[str, Any]], table_mode: str) -> None:
    repo_id, name = TABLE_WEIGHTS[table_mode]
    for entry in lock:
        if entry["repo_id"] == repo_id and name in entry["files"]:
            return
    raise OptionsError(f"table.mode {table_mode!r} needs {repo_id}/{name} in models.lock")


def repo_dir(models_path: str | Path, repo_id: str) -> Path:
    return Path(models_path) / repo_id.replace("/", "--")


def metadata_commit(repo_root: Path, name: str) -> str | None:
    """The commit the hub client recorded for ``name``; ``None`` without metadata."""
    meta = repo_root / METADATA_DIR / f"{name}.metadata"
    try:
        first = meta.read_text(encoding="ascii").splitlines()[:1]
    except (OSError, UnicodeDecodeError):
        return None
    return first[0].strip() if first else None


def file_sha256(path: Path, chunk: int = 1 << 20) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def verify(models_path: str | Path, lock: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Check every locked file; return the manifest's ``model_files``, sorted.

    Raises ``ModelsUnavailable`` when ``models.path`` is not a directory, and ``ModelMismatch``
    on the first file that is absent, from another commit, or of other bytes.
    """
    if not Path(models_path).is_dir():
        raise ModelsUnavailable("models.path is not a directory")
    out = []
    for entry in sorted(lock, key=lambda e: e["repo_id"]):
        root = repo_dir(models_path, entry["repo_id"])
        for name, expected in sorted(entry["files"].items()):
            path = root / name
            if not path.is_file():
                raise ModelMismatch(entry["repo_id"], name, expected, None)
            commit = metadata_commit(root, name)
            if commit != entry["commit"]:
                raise ModelMismatch(entry["repo_id"], name, entry["commit"], commit)
            digest, size = file_sha256(path)
            if digest != expected:
                raise ModelMismatch(entry["repo_id"], name, expected, digest)
            out.append({"repo_id": entry["repo_id"], "file": name, "bytes": size, "sha256": digest})
    return out


def models_list(lock: Sequence[Mapping[str, Any]]) -> list[str]:
    """The core's ``models``: ``repo_id@commit``, sorted; never a branch."""
    return sorted(f"{e['repo_id']}@{e['commit']}" for e in lock)

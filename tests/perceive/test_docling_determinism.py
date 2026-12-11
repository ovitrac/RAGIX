"""
perceive_docling — determinism: two runs, two places, and a document after another: the same bytes.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

S1 draft §6, FREEZE_S1 §1; P-S1.9, P-S1.10, and P-S1.8 in two parts: the runner's (the directory does
not reach the bytes; the file name is the kernel's ``<source_sha256>.pdf``, so two source names
give one copy name) and the kernel's (two names, two workspaces, the same files and manifest core).
P-S1.7 and P-S1.17 on the kernel's workspace. CPU, 4 threads. Live tests need the scan environment
(``RAGIX_SCAN_PYTHON``, ``RAGIX_SCAN_MODELS``). Synthetic documents only.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "saqqara"))

from generators import _pdf_assemble, _pdf_escape, _pdf_stream  # noqa: E402

from ragix_kernels.perceive import manifest as M  # noqa: E402

# ------------------------------------------------------------------ live-run support (S1's own)

SCAN_PYTHON = os.environ.get("RAGIX_SCAN_PYTHON")
SCAN_MODELS = os.environ.get("RAGIX_SCAN_MODELS")
requires_scan_env = pytest.mark.skipif(not (SCAN_PYTHON and SCAN_MODELS),
                                       reason="RAGIX_SCAN_PYTHON and RAGIX_SCAN_MODELS name no scan environment")
RUNNER = ROOT / "ragix_kernels" / "perceive" / "runner.py"
LINES = ["Synthetic report for the perception stage, page one.",
         "The quick brown fox jumps over the lazy dog.",
         "Reference SYN-2026-0042 issued on 8 December 2026.",
         "Le rapport synthetique decrit une page de test.",
         "Totals: 1234 units, 56 items, 7 pallets, 89 boxes."] * 4
A4 = (595.2, 841.92)
OPTIONS = {"ocr": {"langs": ["fra", "eng"]}}


def _text_ops() -> bytes:
    return (b"BT /F1 12 Tf 72 760 Td 16 TL\n"
            + b"".join(b"(" + _pdf_escape(line) + b") Tj T*\n" for line in LINES) + b"ET\n")


def text_pdf(rotations=(0,), cropbox=None) -> bytes:
    """Upright text in user space, one page per /Rotate value, an optional CropBox on each."""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", None,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", _pdf_stream(_text_ops())]
    kids = []
    for rotate in rotations:
        crop = f"/CropBox [{' '.join(str(v) for v in cropbox)}] " if cropbox else ""
        turn = f"/Rotate {rotate} " if rotate else ""
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {A4[0]} {A4[1]}] {crop}{turn}"
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>".encode())
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()
    return _pdf_assemble(objs)


def scanned_pdf(pages=((0, 0),)) -> bytes:
    """Image-only pages: the text page rendered grey at 200 dpi, turned counter-clockwise by
    ``ccw``, filling a page with an optional /Rotate. Each page is ``(ccw, rotate)``."""
    pdfium = pytest.importorskip("pypdfium2")
    upright = pdfium.PdfDocument(text_pdf())[0].render(scale=200 / 72, grayscale=True).to_pil().convert("L")
    objs, kids = [b"<< /Type /Catalog /Pages 2 0 R >>", None], []
    for ccw, rotate in pages:
        image = upright.rotate(ccw, expand=True) if ccw else upright
        w, h = image.size
        pw, ph = A4 if h >= w else (A4[1], A4[0])
        n = len(objs) + 1
        turn = f"/Rotate {rotate} " if rotate else ""
        objs += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw} {ph}] {turn}"
                 f"/Resources << /XObject << /Im1 {n + 2} 0 R >> >> /Contents {n + 1} 0 R >>".encode(),
                 _pdf_stream(f"q {pw} 0 0 {ph} 0 0 cm /Im1 Do Q".encode()),
                 _pdf_stream(zlib.compress(image.tobytes()),
                             f" /Type /XObject /Subtype /Image /Width {w} /Height {h} "
                             f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode")]
        kids.append(f"{n} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()
    return _pdf_assemble(objs)


def place(folder: Path, data: bytes) -> dict:
    """The kernel's copy: ``<sha256>.pdf`` in ``folder``, and its document entry."""
    sha = hashlib.sha256(data).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{sha}.pdf").write_bytes(data)
    return {"source_sha256": sha, "path": str(folder / f"{sha}.pdf"), "out_dir": str(folder / "out" / sha)}


def run_runner(work: Path, documents, *, config=None, models=None, cmd="tesseract", retain=False,
               timeout=900):
    """Start the runner as the kernel does (scan interpreter, -I, by path); return its replies."""
    request = M.runner_request(options=M.resolve_options(config or OPTIONS),
                               models_path=models or SCAN_MODELS, private_root=str(work / "private"),
                               documents=documents, tesseract_cmd=cmd, retain_rasters=retain)
    done = subprocess.run([SCAN_PYTHON, "-I", str(RUNNER)], input=json.dumps(request), text=True,
                          capture_output=True, timeout=timeout, cwd=work)
    assert done.returncode == 0, done.stderr[-2000:]
    replies = M.runner_replies(done.stdout)
    assert [r["source_sha256"] for r in replies] == [d["source_sha256"] for d in documents]
    return replies




def _outputs(document, reply):
    """Per role, the SHA-256 of what was written; and the core's canonical bytes."""
    out = {f["role"]: f["sha256"] for f in reply["files"]}
    out["core"] = hashlib.sha256(M.canonical_json(reply["core"]).encode("utf-8")).hexdigest()
    return out


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    x, y = scanned_pdf(((0, 0), (90, 0))), text_pdf((0, 90))
    first = tmp_path_factory.mktemp("det_first")
    second = tmp_path_factory.mktemp("det_second")
    third = tmp_path_factory.mktemp("det_third")
    a = place(first / "in", x)
    b = place(second / "elsewhere", x)
    c_y, c_x = place(third / "in", y), place(third / "other" / "dir", x)
    ra = run_runner(first, [a])[0]
    rb = run_runner(second, [b])[0]
    rc = run_runner(third, [c_y, c_x])[1]
    return _outputs(a, ra), _outputs(b, rb), _outputs(c_x, rc)


@requires_scan_env
def test_the_outputs_are_the_hashed_ones(runs):
    # Page 2 displays sideways, so it is turned (GC41 (10)): the copy is hashed too, and P-S1.9 and
    # P-S1.10 cover its bytes.
    assert set(runs[0]) == {"docling", "confidence", "reading2", "preoriented", "core"}


@requires_scan_env
def test_p_s1_9_two_runs_give_the_same_bytes(runs):
    assert runs[0] == runs[1]


@requires_scan_env
def test_p_s1_10_a_document_after_another_gives_the_same_bytes(runs):
    assert runs[0] == runs[2]


# ------------------------------------------------------------------ through the kernel (P-S1.8, P-S1.7)

from ragix_kernels.base import KernelInput  # noqa: E402
from ragix_kernels.perceive.kernels.perceive_docling import ASSETS, WORK, PerceiveDoclingKernel  # noqa: E402


@pytest.fixture(scope="module")
def kernel_runs(tmp_path_factory):
    """One scan under two names in two workspaces, each perceived by the kernel end to end."""
    x = scanned_pdf(((0, 0), (90, 0)))
    out = []
    for label, name in (("k_one", "scan.pdf"), ("k_two", "renamed copy of the scan.pdf")):
        base = tmp_path_factory.mktemp(label)
        (base / "src").mkdir()
        (base / "src" / name).write_bytes(x)
        (base / "ws").mkdir()
        config = {**OPTIONS, "source": {"path": str(base / "src")}, "models": {"path": SCAN_MODELS},
                  "runtime": {"python": SCAN_PYTHON}}
        out.append((base / "ws", PerceiveDoclingKernel().run(KernelInput(workspace=base / "ws", config=config))))
    return out


def _tree(workspace: Path) -> dict:
    assets = workspace / ASSETS
    return {p.relative_to(assets).as_posix(): p.read_bytes() for p in sorted(assets.rglob("*")) if p.is_file()}


@requires_scan_env
def test_p_s1_8_two_names_give_one_document_and_the_same_bytes(kernel_runs):
    (one, first), (two, second) = kernel_runs
    assert first.success and second.success, (first.errors, second.errors)
    assert [d["status"] for d in first.data["documents"]] == ["perceived"]
    assert first.data["documents"][0]["source_sha256"] == second.data["documents"][0]["source_sha256"]
    a, b = _tree(one), _tree(two)
    assert set(a) == set(b), "the same file names under assets/perception/"
    for name in a:
        if name.startswith("manifests/"):
            assert M.core_bytes(json.loads(a[name])) == M.core_bytes(json.loads(b[name])), name
        else:
            assert a[name] == b[name], name


@requires_scan_env
def test_p_s1_7_p_s1_17_the_workspace_keeps_only_named_files(kernel_runs):
    import getpass

    user = getpass.getuser()
    for workspace, output in kernel_runs:
        assert not (workspace / WORK).exists(), "the work directory outlives the run"
        for path in workspace.rglob("*"):
            assert user not in path.name, path.relative_to(workspace)
        for name, data in _tree(workspace).items():
            if name.startswith("manifests/"):
                manifest = json.loads(data)
                assert manifest["run"]["private_dirs_after"] == [] and manifest["run"]["runner_exit"] == 0
                assert user not in M.core_bytes(manifest).decode("utf-8")
            else:
                assert hashlib.sha256(data).hexdigest() == Path(name).name.split(".")[0], name


CONFIDENCE_PROBE = r'''
import importlib.util, json, sys
import numpy as np
from docling.datamodel.base_models import ConfidenceReport, PageConfidenceScores

spec = importlib.util.spec_from_file_location("perceive_runner", sys.argv[1])
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def report(order):
    r = ConfidenceReport()
    for n in order:
        r.pages[n] = PageConfidenceScores(layout_score=n / 10, ocr_score=n / 10, table_score=n / 10,
                                          parse_score=n / 10)
    values = list(r.pages.values())  # the pipeline's aggregation, in insertion order
    r.layout_score = float(np.nanmean([c.layout_score for c in values]))
    r.parse_score = float(np.nanquantile([c.parse_score for c in values], q=0.1))
    r.table_score = float(np.nanmean([c.table_score for c in values]))
    r.ocr_score = float(np.nanmean([c.ocr_score for c in values]))
    return r


def dump(r):
    return json.dumps(r.model_dump(mode="json"), sort_keys=True)


a, b = report([1, 2, 3]), report([3, 2, 1])
before = [dump(a), dump(b)]
runner.page_ordered(a)
runner.page_ordered(b)
print(json.dumps({"differ_before": before[0] != before[1], "in_order_kept": dump(a) == before[0],
                  "equal_after": dump(a) == dump(b)}))
'''


@requires_scan_env
def test_p_s1_9_the_confidence_file_does_not_depend_on_completion_order():
    """Docling's own report: pages completed 3, 2, 1 dump as pages in order do (runner ``page_ordered``)."""
    done = subprocess.run([SCAN_PYTHON, "-I", "-c", CONFIDENCE_PROBE, str(RUNNER)], capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {
        "differ_before": True, "in_order_kept": True, "equal_after": True}

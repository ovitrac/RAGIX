"""
perceive_docling — the runner: its environment, its protocol, its refusals, and what it leaves behind.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

S1 draft §4.1-§4.3, FREEZE_S1 §1-§2, INTERFACES GC4, GC6; P-S1.4, P-S1.7, P-S1.16-P-S1.19.
The kernel's side of the boundary (the `<sha256>.pdf` copy, the per-document timeout, a runner that
ends early, replies checked against their files) runs a stub runner and needs nothing installed.
Synthetic documents only. The tests that run Docling need the scan environment, named by
``RAGIX_SCAN_PYTHON`` (its interpreter) and ``RAGIX_SCAN_MODELS`` (its models directory); nothing
is installed or fetched. The rest run anywhere.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import time
import warnings
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "saqqara"))

from generators import _pdf_assemble, _pdf_escape, _pdf_stream  # noqa: E402

from ragix_kernels.perceive import manifest as M  # noqa: E402
from ragix_kernels.perceive import runner as RUN  # noqa: E402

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


# ------------------------------------------------------------------ pure helpers

def test_the_protocol_is_the_manifests():
    assert (RUN.PROTOCOL, RUN.REPLY_PREFIX) == (M.RUNNER_PROTOCOL, M.REPLY_PREFIX)


def test_the_runner_environment():
    base = {"PATH": "/bin", "https_proxy": "http://proxy:3128", "NO_PROXY": "x", "OMP_THREAD_LIMIT": "1"}
    env = RUN.runner_environment(base, "/w/private", 4, "cpu")
    assert env["PATH"] == "/bin" and "OMP_THREAD_LIMIT" not in env, "it would cap torch's threads"
    assert all(env[k] == RUN.DEAD_PROXY for k in RUN.PROXY_KEYS)
    assert "NO_PROXY" not in env
    assert {k: env[k] for k in RUN.PRIVATE_DIRS} == {k: f"/w/private/{v}" for k, v in RUN.PRIVATE_DIRS.items()}
    assert {k: env[k] for k in RUN.OFFLINE} == RUN.OFFLINE
    assert (env["OMP_NUM_THREADS"], env["CUDA_VISIBLE_DEVICES"]) == ("4", "")
    assert "CUDA_VISIBLE_DEVICES" not in RUN.runner_environment({}, "/w", 2, "cuda")


def test_private_dirs_after(tmp_path):
    RUN.make_private_dirs(tmp_path)
    assert RUN.private_dirs_after(tmp_path) == []
    (tmp_path / "tmp" / "left").mkdir()
    (tmp_path / "hf" / "x.lock").write_text("")
    assert RUN.private_dirs_after(tmp_path) == ["hf/x.lock", "tmp/left"]


@pytest.mark.parametrize("data,kind", [(b"%PDF-1.7\n", "pdf"), (b"\n %PDF-1.4", "pdf"), (b"\x89PNG\r\n", "png"),
                                       (b"PK\x03\x04", "zip"), (b"\xff\xd8\xff\xe0", "jpeg"), (b"hello", "unknown")])
def test_sniff(data, kind):
    assert RUN.sniff(data) == kind


def test_page_boxes_are_read_as_written():
    assert (RUN.f32(595.2000122070312), RUN.f32(841.9199829101562), RUN.f32(36.0)) == (595.2, 841.92, 36.0)
    assert RUN.displayed((0.0, 0.0, 595.2, 841.92), 90) == (841.92, 595.2)
    assert RUN.displayed((36.0, 18.0, 559.2, 800.0), 0) == pytest.approx((523.2, 782.0))


def test_requests_and_replies_are_checked():
    with pytest.raises(ValueError):
        M.runner_request(options={}, models_path="m", private_root="p", documents=[{"path": "x"}])
    good = {"source_sha256": "a", "core": {}, "files": [], "run": {}}
    text = "noise\n" + M.REPLY_PREFIX + json.dumps(good) + "\n"
    assert M.runner_replies(text) == [good]
    with pytest.raises(ValueError):
        M.runner_replies(M.REPLY_PREFIX + json.dumps({"core": {}}))


def test_importing_the_runner_loads_nothing_heavy():
    probe = ("import json, sys\nimport ragix_kernels.perceive.runner\n"
             "heavy = ('docling', 'torch', 'cv2', 'PIL', 'pypdfium2')\n"
             "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in heavy)))")
    done = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == []


def test_the_network_guard_records_and_refuses():
    probe = f"""
import importlib.util, json, socket, tempfile, os
spec = importlib.util.spec_from_file_location("perceive_runner", {str(RUNNER)!r})
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
guard = runner.NetworkGuard(); guard.install()
refused = []
for attempt in (lambda: socket.create_connection(("127.0.0.1", 9)),
                lambda: socket.getaddrinfo("example.org", 443),
                lambda: socket.socket().connect(("127.0.0.1", 9)),
                lambda: socket.socket().connect_ex(("127.0.0.1", 9))):
    try:
        attempt()
    except OSError as error:
        refused.append("perception runner" in str(error))
path = os.path.join(tempfile.mkdtemp(), "s")
server = socket.socket(socket.AF_UNIX); server.bind(path); server.listen(1)
client = socket.socket(socket.AF_UNIX); client.connect(path)
print(json.dumps({{"refused": refused, "attempts": guard.take(), "unix": True}}))
"""
    done = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"refused": [True] * 4, "unix": True,
                                       "attempts": ["create_connection", "getaddrinfo", "connect", "connect_ex"]}


def test_an_unknown_protocol_is_refused_before_anything_runs(tmp_path):
    done = subprocess.run([sys.executable, "-I", str(RUNNER)], input=json.dumps({"protocol": "x"}),
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "unknown protocol" in done.stderr


# ------------------------------------------------------------------ live: one run, three documents

@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    work = tmp_path_factory.mktemp("runner_mixed")
    good = place(work / "in", scanned_pdf())
    png = place(work / "in", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    broken = place(work / "in", b"%PDF-1.4\nthis is not a PDF body\n%%EOF\n")
    replies = run_runner(work, [good, png, broken], retain=True)
    return work, dict(zip(("good", "png", "broken"), zip((good, png, broken), replies)))


def _no_private_facts(blob: str, work: Path) -> None:
    for needle in (str(work), str(Path.home()), getpass.getuser(), socket.gethostname()):
        assert needle not in blob, f"the core names {needle!r}"


@requires_scan_env
def test_a_perceived_document_and_its_files(mixed):
    work, docs = mixed
    document, reply = docs["good"]
    core = reply["core"]
    assert core["status"] == "perceived" and core["refusal"] is None
    out = Path(document["out_dir"])
    for f in reply["files"]:
        data = (out / f["name"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == f["sha256"] == Path(f["name"]).name.split(".")[0]
        assert len(data) == f["bytes"]
    roles = [a["role"] for a in core["artefacts"]]
    assert roles[:4] == ["docling", "confidence", "reading2", "marks"]
    assert core["artefacts"][3] == {"role": "marks", "status": "not-run", "reason": "component-missing",
                                    "detail": "the marks library is not installed"}
    rasters = [a for a in core["artefacts"] if a["role"] == "raster"]
    page = core["pages"][0]
    assert {(a["raster_role"], a["pixel_sha256"]) for a in rasters} == \
        {(r["role"], r["pixel_sha256"]) for r in page["rasters"]}, "retained rasters are the recorded ones"
    assert core["events"] == M.events(core["pages"], None) | {"reading2-page-refused": 0}


@requires_scan_env
def test_p_s1_16_p_s1_17_strict_and_free_of_places(mixed):
    work, docs = mixed
    _, reply = docs["good"]
    blob = M.canonical_json(reply["core"])
    _no_private_facts(blob, work)
    out = Path(docs["good"][0]["out_dir"])
    for f in reply["files"]:
        if f["name"].endswith(".json"):
            json.loads((out / f["name"]).read_text(encoding="utf-8"),
                       parse_constant=lambda c: pytest.fail(f"{f['name']} holds {c}"))


@requires_scan_env
def test_p_s1_7_the_private_homes_stay_empty_and_no_name_is_the_users(mixed):
    work, docs = mixed
    for _, reply in docs.values():
        assert reply["run"]["private_dirs_after"] == []
    user = getpass.getuser()
    assert not [p for p in work.rglob("*") if user in p.name]


@requires_scan_env
def test_gc4_the_run_section(mixed):
    _, docs = mixed
    run = docs["good"][1]["run"]
    assert set(run) == {"timings_s", "peak_rss_kib", "loadavg_1min_at_start", "private_dirs_after", "errors_raw"}
    assert run["errors_raw"] == []
    assert {"import", "init", "render", "orientation", "reading2", "convert", "marks", "pipeline"} <= set(run["timings_s"])
    assert "import" not in docs["broken"][1]["run"]["timings_s"], "process timings go with the first reply"


@requires_scan_env
@pytest.mark.parametrize("name,reason,signals", [
    ("png", "unsupported-format", {"detected": "png"}),
    ("broken", "unreadable-file", {"detail": "cannot be opened"}),
])
def test_gc6_refused_documents_keep_nothing(mixed, name, reason, signals):
    _, docs = mixed
    document, reply = docs[name]
    core = reply["core"]
    assert (core["status"], core["refusal"]) == ("refused", {"reason": reason, "signals": signals})
    assert (core["artefacts"], core["pages"], reply["files"]) == ([], [], [])
    assert core["events"] == dict.fromkeys(M.EVENT_NAMES, 0)
    assert {"options", "options_sha256", "threads", "device"} <= set(core)
    assert not list(Path(document["out_dir"]).rglob("*"))


# ------------------------------------------------------------------ live: refusals before any document

@requires_scan_env
def test_p_s1_6_a_lock_mismatch_refuses_every_document(tmp_path):
    from ragix_kernels.perceive.lock import DEFAULT_LOCK

    lock = json.loads(json.dumps(list(DEFAULT_LOCK)))
    lock[0]["files"]["model.safetensors"] = "f" * 64
    docs = [place(tmp_path / "in", text_pdf()), place(tmp_path / "in", text_pdf((90,)))]
    replies = run_runner(tmp_path, docs, config={**OPTIONS, "models": {"lock": lock}})
    for reply in replies:
        assert reply["core"]["refusal"]["reason"] == "perception-model-mismatch"
        assert reply["core"]["refusal"]["signals"]["expected"] == "f" * 64
        assert reply["files"] == []


@requires_scan_env
@pytest.mark.parametrize("kwargs,signals", [
    ({"models": "/nonexistent/models"}, {"component": "models", "missing": "models.path"}),
    ({"cmd": "/nonexistent/tesseract"}, {"component": "tesseract", "missing": "tesseract"}),
])
def test_p_s1_4_a_missing_component_is_unavailable(tmp_path, kwargs, signals):
    replies = run_runner(tmp_path, [place(tmp_path / "in", text_pdf())], **kwargs)
    assert replies[0]["core"]["refusal"] == {"reason": "perception-unavailable", "signals": signals}


@requires_scan_env
def test_disabled_readings_are_not_run(tmp_path):
    config = {**OPTIONS, "reading2": {"enabled": False}, "orientation": {"pre_orient": False},
              "marks": {"enabled": False}}
    reply = run_runner(tmp_path, [place(tmp_path / "in", text_pdf())], config=config)[0]
    artefacts = {a["role"]: a for a in reply["core"]["artefacts"]}
    assert artefacts["reading2"] == {"role": "reading2", "status": "not-run", "reason": "disabled"}
    assert artefacts["marks"] == {"role": "marks", "status": "not-run", "reason": "disabled"}
    assert reply["core"]["status"] == "perceived"
    assert [f["role"] for f in reply["files"]] == ["docling", "confidence"]


# ------------------------------------------------------------------ the kernel's side (a stub runner)
# The kernel starts whatever `K.RUNNER` names; here a stdlib script that follows a plan per document:
# reply (writing the files it names), hang (with a child, to see the whole group killed), or exit.

from ragix_kernels.base import KernelInput  # noqa: E402
from ragix_kernels.perceive.kernels import perceive_docling as K  # noqa: E402

STUB = r'''
import json, os, subprocess, sys, time
request = json.loads(sys.stdin.read())
plan = json.load(open(os.environ["PERCEIVE_STUB_PLAN"]))
with open(os.environ["PERCEIVE_STUB_LOG"], "a") as log:
    log.write(json.dumps(request) + "\n")
for document in request["documents"]:
    step = plan[document["source_sha256"]]
    if "hang" in step:
        child = subprocess.Popen(["sleep", "120"])
        open(step["hang"], "w").write(str(child.pid))
        time.sleep(120)
    if "raw" in step:
        print(step["raw"], flush=True)
        continue
    if "exit" in step:
        sys.stderr.write("RuntimeError: stub ended at 0x7f00deadbeef\n")
        sys.exit(step["exit"])
    for name, text in step.get("write", {}).items():
        path = os.path.join(document["out_dir"], name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").write(text)
    print("PERCEIVE-REPLY " + json.dumps(step["reply"]), flush=True)
'''
STUB_OPTIONS = {"ocr": {"langs": ["eng"]}}


def _stub_reply(data: bytes, options, texts: dict) -> dict:
    """A perceived document's reply whose files are ``texts`` (role → content)."""
    sha = hashlib.sha256(data).hexdigest()
    artefacts, files, write = [], [], {}
    for role, text in texts.items():
        raw = text.encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        artefacts.append(M.artefact_entry(role, "written", sha256=digest, size=len(raw)))
        files.append({"role": role, "name": K.file_name(role, digest), "sha256": digest, "bytes": len(raw)})
        write[K.file_name(role, digest)] = text
    core = M.manifest_core(source={"sha256": sha, "bytes": len(data), "input_format": "pdf", "pages_in_file": 1},
                           engine_version="2.150.1", components=[], models=[], model_files=[],
                           ocr=M.ocr_block("5.3.4", options["ocr"]["langs"], {}), options=options,
                           status="perceived", refusal_=None, artefacts=artefacts, pages=[])
    return {"reply": {"source_sha256": sha, "core": core, "files": files,
                      "run": {"timings_s": {"convert": 0.1}, "peak_rss_kib": 1, "loadavg_1min_at_start": 0.5,
                              "private_dirs_after": []}},
            "write": write}


@pytest.fixture
def stub(tmp_path, monkeypatch):
    """Sources, a plan and a stub runner; returns ``run(plan_of, **config)`` → (output, workspace)."""
    runner = tmp_path / "stub_runner.py"
    runner.write_text(STUB, encoding="utf-8")
    monkeypatch.setattr(K, "RUNNER", runner)
    monkeypatch.setenv("PERCEIVE_STUB_LOG", str(tmp_path / "requests.jsonl"))
    options = M.resolve_options(STUB_OPTIONS)
    source = tmp_path / "src"
    source.mkdir()

    def run(documents: dict, *, runtime=None, models=True, relative=False):
        here = Path(".") if relative else tmp_path  # relative: every path is given from tmp_path, the cwd
        plan = {}
        for name, (data, step) in documents.items():
            (source / name).write_bytes(data)
            plan[hashlib.sha256(data).hexdigest()] = step
        (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        monkeypatch.setenv("PERCEIVE_STUB_PLAN", str(tmp_path / "plan.json"))
        config = {**STUB_OPTIONS, "source": {"path": str(here / "src")}, "runtime": runtime or {}}
        if models:
            (tmp_path / "models").mkdir(exist_ok=True)
            config["models"] = {"path": str(here / "models")}
        workspace = here / "ws"
        (tmp_path / "ws").mkdir(exist_ok=True)
        return _kernel_run(workspace, config), workspace

    return run, options, tmp_path


def _kernel_run(workspace, config):
    return K.PerceiveDoclingKernel().run(KernelInput(workspace=workspace, config=config))


def _manifest(workspace: Path, entry: dict) -> dict:
    return json.loads((workspace / entry["manifest"]).read_text(encoding="utf-8"))


def _requests(tmp_path: Path) -> list:
    return [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]


def test_the_kernel_keeps_checked_files_and_one_manifest_per_source(stub):
    """Two names with the same bytes are one document, copied as ``<sha256>.pdf`` (P-S1.8)."""
    run, options, tmp_path = stub
    a, b = b"%PDF-1.4 a\n", b"%PDF-1.4 b\n"
    step_a = _stub_reply(a, options, {"docling": '{"a": 1}', "confidence": "{}", "reading2": '{"r": 2}'})
    step_b = _stub_reply(b, options, {"docling": '{"b": 1}', "confidence": "{}"})
    out, workspace = run({"a.pdf": (a, step_a), "a again.pdf": (a, step_a), "b.pdf": (b, step_b)})
    assert out.success, out.errors
    entries = out.data["documents"]
    assert [e["names"] for e in entries] == [["a again.pdf", "a.pdf"], ["b.pdf"]]
    assert out.data["counts"] == {"perceived": 2, "partial": 0, "refused": 0}

    (request,) = _requests(tmp_path)
    assert [Path(d["path"]).name for d in request["documents"]] == [
        f"{hashlib.sha256(x).hexdigest()}.pdf" for x in (a, b)], "the runner sees the sha256 name only"

    assets = workspace / K.ASSETS
    kept = sorted(p.relative_to(assets).as_posix() for p in assets.rglob("*") if p.is_file()
                  and p.parent.name != "manifests")
    assert kept == sorted({f["name"] for s in (step_a, step_b) for f in s["reply"]["files"]}), \
        "one file per distinct content: both confidence reports are {}"
    for path in assets.glob("*.json"):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == path.name.split(".")[0]
    for entry, step in zip(entries, (step_a, step_b)):
        manifest = _manifest(workspace, entry)
        assert M.core_of(manifest) == step["reply"]["core"]
        assert manifest["run"]["runner_exit"] == 0 and manifest["run"]["timings_s"] == {"convert": 0.1}
        assert manifest["run"]["started_utc"] <= manifest["run"]["finished_utc"]
    assert not (workspace / K.WORK).exists(), "the work directory outlives the run"


def _gone(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return True
    return state in ("Z", "X")


def test_relative_paths_reach_the_runner_absolute(stub, monkeypatch):
    """The runner starts in the work directory: a relative workspace, source or interpreter must not
    reach it as given, nor a relative path reach a manifest (found by the G2 measurements)."""
    run, options, tmp_path = stub
    monkeypatch.chdir(tmp_path)
    interpreter = tmp_path / "bin" / "python"  # a link, as a venv's interpreter is
    interpreter.parent.mkdir()
    interpreter.symlink_to(sys.executable)
    started, popen = [], K.subprocess.Popen

    def spy(args, **kwargs):
        started.append(args[0])
        return popen(args, **kwargs)

    monkeypatch.setattr(K.subprocess, "Popen", spy)
    a, b = b"%PDF-1.4 a\n", b"%PDF-1.4 b\n"
    out, workspace = run({"a.pdf": (a, _stub_reply(a, options, {"docling": "{}", "confidence": "{}"})),
                          "b.pdf": (b, {"exit": 3})}, runtime={"python": "bin/python"}, relative=True)
    assert out.success, out.errors
    assert [e["status"] for e in out.data["documents"]] == ["perceived", "refused"]
    assert started == [str(Path.cwd() / "bin" / "python")], "absolute, and the link is kept"
    (request,) = _requests(tmp_path)
    assert Path(request["private_root"]).is_absolute()
    for document in request["documents"]:
        assert Path(document["path"]).is_absolute() and Path(document["out_dir"]).is_absolute()
    refused = _manifest(workspace, out.data["documents"][1])
    assert refused["refusal"]["signals"]["errors"] == ["exit 3", "RuntimeError"]
    assert refused["run"]["errors_raw"] == ["RuntimeError: stub ended at 0x7f00deadbeef"]
    core = json.dumps(M.core_of(refused))
    assert "perceive_docling.work" not in core and str(tmp_path) not in core
    assert not (tmp_path / "ws" / K.WORK).exists()


def test_p_s1_19_a_timeout_kills_the_group_and_the_batch_continues(stub):
    run, options, tmp_path = stub
    a, b, c = b"%PDF-1.4 a\n", b"%PDF-1.4 b\n", b"%PDF-1.4 c\n"
    pid_file = tmp_path / "child.pid"
    out, workspace = run({"a.pdf": (a, _stub_reply(a, options, {"docling": "{}", "confidence": "{}"})),
                          "b.pdf": (b, {"hang": str(pid_file)}),
                          "c.pdf": (c, _stub_reply(c, options, {"docling": "[]", "confidence": "{}"}))},
                         runtime={"timeout_s": 2})
    assert out.success, out.errors
    a_entry, b_entry, c_entry = out.data["documents"]
    assert (a_entry["status"], b_entry["status"], c_entry["status"]) == ("perceived", "refused", "perceived")
    timed_out = _manifest(workspace, b_entry)
    assert timed_out["refusal"] == {"reason": "perception-timeout", "signals": {"timeout_s": 2}}
    assert timed_out["artefacts"] == [] and timed_out["pages"] == []
    assert timed_out["run"]["runner_exit"] == -9 == _manifest(workspace, a_entry)["run"]["runner_exit"]
    assert _manifest(workspace, c_entry)["run"]["runner_exit"] == 0, "a fresh runner took the rest"
    assert [len(r["documents"]) for r in _requests(tmp_path)] == [3, 1]
    pid = int(pid_file.read_text())
    for _ in range(50):
        if _gone(pid):
            break
        time.sleep(0.1)
    assert _gone(pid), "the runner's child outlived the kill"


def test_a_runner_that_ends_without_a_reply_refuses_that_document_only(stub):
    run, options, tmp_path = stub
    a, b, c = b"%PDF-1.4 a\n", b"%PDF-1.4 b\n", b"%PDF-1.4 c\n"
    out, workspace = run({"a.pdf": (a, _stub_reply(a, options, {"docling": "{}", "confidence": "{}"})),
                          "b.pdf": (b, {"exit": 3}),
                          "c.pdf": (c, _stub_reply(c, options, {"docling": "[]", "confidence": "{}"}))})
    statuses = [e["status"] for e in out.data["documents"]]
    assert statuses == ["perceived", "refused", "perceived"]
    ended = _manifest(workspace, out.data["documents"][1])
    assert ended["refusal"] == {"reason": "perception-failed",
                                "signals": {"errors": ["exit 3", "RuntimeError"], "status": "runner-exit"}}
    assert ended["run"]["errors_raw"] == ["RuntimeError: stub ended at 0x7f00deadbeef"], \
        "the free text is in run, outside every hash (N44 a)"
    assert _manifest(workspace, out.data["documents"][0])["run"]["errors_raw"] == []
    assert ended["run"]["runner_exit"] == 3
    assert ended["engine"]["version"] is None and ended["components"] == [] and ended["model_files"] == []


@pytest.mark.parametrize("spoil,text", [
    ("bytes", "a {role} file does not hash to its name"),
    ("name", "a {role} file is not named by its sha256"),
    ("unlisted", "the reply's files are not its written artefacts"),
    ("malformed", "the reply's files are not its written artefacts"),
    ("not-a-list", "the reply is malformed: TypeError"),
    ("core", "the reply's core does not have the manifest's keys"),
    ("source", "the reply names another source"),
    ("options", "the reply's options are not the request's"),
    ("unreadable", "unreadable reply: JSONDecodeError"),
])
def test_a_reply_that_does_not_match_its_files_is_refused(stub, spoil, text):
    """GC33 (r); each invalid-output text is a literal of the core (GC33 (q), review N44 a)."""
    run, options, _ = stub
    a = b"%PDF-1.4 a\n"
    step = _stub_reply(a, options, {"docling": "{}", "confidence": "{}"})
    name = next(iter(step["write"]))
    role = next(f["role"] for f in step["reply"]["files"] if f["name"] == name)
    if spoil == "bytes":
        step["write"][name] = '{"changed": true}'
    elif spoil == "name":
        step["reply"]["files"][0]["name"] = "../" + name
        role = step["reply"]["files"][0]["role"]
    elif spoil == "unlisted":
        step["reply"]["files"].pop()
    elif spoil == "malformed":
        step["reply"]["files"][0]["sha256"] = None
    elif spoil == "not-a-list":
        step["reply"]["files"] = None
    elif spoil == "core":
        del step["reply"]["core"]["schema"]
    elif spoil == "source":
        step["reply"]["source_sha256"] = "f" * 64
    elif spoil == "options":
        step["reply"]["core"]["options_sha256"] = "0" * 64
    else:
        step = {"raw": M.REPLY_PREFIX + "{"}
    out, workspace = run({"a.pdf": (a, step)})
    (entry,) = out.data["documents"]
    manifest = _manifest(workspace, entry)
    assert manifest["refusal"] == {"reason": "perception-failed",
                                   "signals": {"errors": [text.format(role=role)], "status": "invalid-output"}}
    assert manifest["run"]["errors_raw"] == []
    assert sorted(p.name for p in (workspace / K.ASSETS).iterdir()) == ["manifests"], "nothing unchecked is kept"


def test_no_interpreter_refuses_every_document_as_runtime(stub):
    run, options, tmp_path = stub
    a, b = b"%PDF-1.4 a\n", b"%PDF-1.4 b\n"
    out, workspace = run({"a.pdf": (a, {}), "b.pdf": (b, {})},
                         runtime={"python": str(tmp_path / "no-such-python")})
    for entry in out.data["documents"]:
        manifest = _manifest(workspace, entry)
        assert manifest["refusal"] == {"reason": "perception-unavailable",
                                       "signals": {"component": "runtime", "missing": "runtime.python"}}
        assert manifest["run"]["runner_exit"] is None
        assert manifest["options_sha256"] == M.options_sha256(options), "GC6: the options stay"


def test_no_models_path_refuses_without_a_runner(stub, monkeypatch):
    run, options, tmp_path = stub
    a = b"%PDF-1.4 a\n"

    def refuse(*args, **kwargs):
        raise AssertionError("a process was started")

    monkeypatch.setattr(K.subprocess, "Popen", refuse)
    out, workspace = run({"a.pdf": (a, {})}, models=False)
    (entry,) = out.data["documents"]
    assert _manifest(workspace, entry)["refusal"] == {
        "reason": "perception-unavailable", "signals": {"component": "models", "missing": "models.path"}}


def test_an_unreadable_source_is_listed_not_perceived(stub):
    run, options, tmp_path = stub
    a, b = b"%PDF-1.4 a\n", b"%PDF-1.4 b\n"
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "b.pdf").write_bytes(b)
    (tmp_path / "src" / "b.pdf").chmod(0)
    try:
        if os.access(tmp_path / "src" / "b.pdf", os.R_OK):
            pytest.skip("this user reads a file of mode 000")
        out, workspace = run({"a.pdf": (a, _stub_reply(a, options, {"docling": "{}", "confidence": "{}"}))})
    finally:
        (tmp_path / "src" / "b.pdf").chmod(0o644)
    assert [e["names"] for e in out.data["documents"]] == [["a.pdf"]]
    (unread,) = out.data["unread"]
    assert unread["name"] == "b.pdf" and "PermissionError" in unread["detail"]
    assert str(tmp_path) not in unread["detail"], "the detail is redacted of paths"
    assert ", 1 unread;" in out.summary and "unreadable" not in out.summary, "GC33 (v), review N44 c"
    assert out.data["counts"] == {"perceived": 1, "partial": 0, "refused": 0}, "unread is not counted"



# ------------------------------------------------------------------ confidence in page order (P-S1.9)

def _confidence(order: list) -> SimpleNamespace:
    """A report whose pages were inserted in `order`, with the pipeline's scores in that order."""
    import numpy as np

    pages = {n: SimpleNamespace(layout_score=n / 10, ocr_score=n / 10, table_score=n / 10, parse_score=n / 10)
             for n in order}
    values = list(pages.values())
    return SimpleNamespace(pages=pages, **{k: float(np.nanmean([getattr(c, k) for c in values]))
                                           for k in ("layout_score", "ocr_score", "table_score")},
                           parse_score=float(np.nanquantile([c.parse_score for c in values], q=0.1)))


def test_confidence_pages_in_completion_order_give_the_page_order_scores():
    in_order, completed = _confidence([1, 2, 3]), _confidence([3, 2, 1])
    assert in_order.layout_score != completed.layout_score, "the defect: the mean depends on the order"
    docling = {k: getattr(in_order, k) for k in ("layout_score", "ocr_score", "table_score", "parse_score")}
    RUN.page_ordered(in_order), RUN.page_ordered(completed)
    assert list(completed.pages) == [1, 2, 3]
    for key, value in docling.items():
        assert getattr(in_order, key) == value, "pages already in order keep Docling's values"
        assert getattr(completed, key) == value


def test_confidence_all_nan_stays_nan_without_a_warning():
    report = _confidence([2, 1])
    for page in report.pages.values():
        page.table_score = math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        RUN.page_ordered(report)
    assert math.isnan(report.table_score)


def test_confidence_without_pages_is_left_alone():
    report = SimpleNamespace(pages={}, layout_score=0.5)
    assert RUN.page_ordered(report) is report and report.layout_score == 0.5

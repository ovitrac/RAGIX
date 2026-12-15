"""
The perception runner: Docling, the rasters and the two Tesseract readings, in their own process.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

Executed by file path, never imported by the kernel::

    <runtime.python> -I <this file>   < request.json   > reply lines

Importing it is harmless: every Docling, torch, pypdfium2 and Pillow import is inside ``main()``
and the functions it calls (S1 draft §2.1, §4.1).

**Request** (one JSON object on stdin, protocol ``perceive-runner/1``): the canonical ``options``,
``models_path``, ``tesseract_cmd``, ``private_root``, ``retain_rasters``, and ``documents``, each
``{source_sha256, path, out_dir}``, where ``path`` is the kernel's copy ``<source_sha256>.pdf``.

**Replies** (one stdout line per document, prefixed ``PERCEIVE-REPLY``): ``{source_sha256, core,
files, run}``. ``core`` is the manifest core; ``files`` names, hashes and sizes what was written
under ``out_dir`` (hashes, never content); ``run`` holds the runner's part of the run section.
A refused document has no files: nothing partial is retained.

**Before any document** (fail closed, each a document refusal for every document of the run):
the pinned versions and OpenCV, the OSD trace's preconditions, the model lock, Tesseract and its
languages. **Environment** (draft §4.2): offline flags, dead proxies, private ``HF_HOME``,
``TORCH_HOME``, ``XDG_CACHE_HOME``, ``TMPDIR`` and ``TORCHINDUCTOR_CACHE_DIR`` under
``private_root`` (else torch names a directory after the OS user), ``OMP_NUM_THREADS = threads``,
``CUDA_VISIBLE_DEVICES=""`` on CPU, and no ``OMP_THREAD_LIMIT`` (it would cap torch). Every
non-Unix socket connection or name lookup is recorded and refused.

**Per document:** per page in ``options.pages``, the two rasters (``display-rgb``, ``display-l``),
orientation/1, and the reading2/1 page, all from the source; then pre-orientation (GC41 (10)): a page
turns when orientation/1 is ok, its angle is not 0 and the word-order check does not disagree, and
Docling reads a copy where only those pages' ``/Rotate`` changed; then Docling with the OSD trace,
its output mapped back to the source's display frame; then the page facts and the files, each named
by the SHA-256 of its own bytes.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

PROTOCOL = "perceive-runner/1"  # = manifest.RUNNER_PROTOCOL (pinned equal by a test)
REPLY_PREFIX = "PERCEIVE-REPLY "  # = manifest.REPLY_PREFIX
DEAD_PROXY = "http://127.0.0.1:9"
PROXY_KEYS = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
PRIVATE_DIRS = {"HF_HOME": "hf", "TORCH_HOME": "torch", "XDG_CACHE_HOME": "cache", "TMPDIR": "tmp",
                "TORCHINDUCTOR_CACHE_DIR": "inductor"}
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "DO_NOT_TRACK": "1"}
OCR_FAILED = "tesseract OCR failed"


# ------------------------------------------------------------------ pure helpers (no import cost)

def runner_environment(base: Mapping[str, str], private_root: str | Path, threads: int,
                       device: str) -> dict[str, str]:
    """The runner's environment: ``base`` scrubbed, offline, private, threads set (draft §4.2)."""
    env = {k: v for k, v in base.items() if not k.lower().endswith("_proxy")}
    env.pop("OMP_THREAD_LIMIT", None)
    env.update({key: str(Path(private_root) / name) for key, name in PRIVATE_DIRS.items()})
    env.update(OFFLINE)
    env.update(dict.fromkeys(PROXY_KEYS, DEAD_PROXY))
    env["OMP_NUM_THREADS"] = str(threads)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def make_private_dirs(private_root: str | Path) -> None:
    for name in PRIVATE_DIRS.values():
        (Path(private_root) / name).mkdir(parents=True, exist_ok=True)


def private_dirs_after(private_root: str | Path) -> list[str]:
    """What the run left in the private homes, relative to the root, sorted; ``[]`` when clean (GC4)."""
    root = Path(private_root)
    found = []
    for name in PRIVATE_DIRS.values():
        base = root / name
        if base.is_dir():
            found += [p.relative_to(root).as_posix() for p in base.rglob("*")]
    return sorted(found)


def sniff(data: bytes) -> str:
    """The format of a source by its first bytes: ``pdf`` or what it is instead."""
    for magic, name in ((b"%PDF-", "pdf"), (b"PK\x03\x04", "zip"), (b"\x89PNG", "png"),
                        (b"\xff\xd8\xff", "jpeg"), (b"II*\x00", "tiff"), (b"MM\x00*", "tiff"),
                        (b"\xd0\xcf\x11\xe0", "ole")):
        if data[:1024].lstrip(b"\x00\t\n\r ").startswith(magic) if name == "pdf" else data.startswith(magic):
            return name
    return "unknown"


def f32(value: float) -> float:
    """pdfium holds page boxes in float32: the shortest decimal that maps to the same float32.

    595.2 in a PDF comes back as 595.2000122070312; this gives 595.2 again, the value written.
    """
    import struct

    exact = struct.pack("<f", value)
    for digits in range(1, 10):
        candidate = float(f"{value:.{digits}g}")
        if struct.pack("<f", candidate) == exact:
            return candidate
    return float(value)


def displayed(box: tuple[float, float, float, float], rotate: int) -> tuple[float, float]:
    """The displayed (width, height) of a user-space box under ``/Rotate``."""
    left, bottom, right, top = box
    width, height = abs(right - left), abs(top - bottom)
    return (height, width) if rotate in (90, 270) else (width, height)


def page_ordered(confidence: Any) -> Any:
    """Docling's confidence report, its pages in page order and its document scores recomputed.

    Docling inserts a page's scores when the page completes (the threaded pipeline), then averages
    the pages in that order (pinned docling ``pipeline/standard_pdf_pipeline.py:1252-1280``), and the
    report's ``mean_score`` and ``low_score`` average ``pages.values()`` when dumped
    (``datamodel/base_models.py:836-860``). A float sum depends on its order: two runs of one document
    differed by one ulp (P-S1.9, G2: 6 of 32 documents). The pages are re-inserted by number and the
    four scores the pipeline sets are recomputed with its own formulas, in that order; pages already
    in order give Docling's values. Changed in place, and returned.
    """
    pages = getattr(confidence, "pages", None)
    if not pages:
        return confidence
    import warnings

    import numpy as np

    ordered = sorted(pages.items())
    pages.clear()
    pages.update(ordered)
    values = list(pages.values())
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning,
                                message="Mean of empty slice|All-NaN slice encountered")
        confidence.layout_score = float(np.nanmean([c.layout_score for c in values]))
        confidence.parse_score = float(np.nanquantile([c.parse_score for c in values], q=0.1))
        confidence.table_score = float(np.nanmean([c.table_score for c in values]))
        confidence.ocr_score = float(np.nanmean([c.ocr_score for c in values]))
    return confidence


def _load_siblings() -> None:
    """Make ``ragix_kernels.perceive.*`` importable without running ``ragix_kernels/__init__.py``.

    Under ``-I`` the script's directory is not on ``sys.path``, and the package's ``__init__``
    imports the whole of ``ragix_core``. A bare parent package pointing at the tree is enough.
    """
    import types

    here = Path(__file__).resolve().parent
    if "ragix_kernels" not in sys.modules:
        package = types.ModuleType("ragix_kernels")
        package.__path__ = [str(here.parent)]
        sys.modules["ragix_kernels"] = package


class NetworkGuard:
    """Records and refuses every non-Unix socket connection and name lookup in this process."""

    def __init__(self) -> None:
        self.attempts: list[str] = []

    def install(self) -> None:
        import socket

        guard, real_connect, real_connect_ex = self, socket.socket.connect, socket.socket.connect_ex

        def refuse(kind: str):
            guard.attempts.append(kind)
            raise OSError(f"network refused by the perception runner ({kind})")

        def connect(sock, address):
            if sock.family == getattr(socket, "AF_UNIX", None):
                return real_connect(sock, address)
            refuse("connect")

        def connect_ex(sock, address):
            if sock.family == getattr(socket, "AF_UNIX", None):
                return real_connect_ex(sock, address)
            refuse("connect_ex")

        socket.socket.connect, socket.socket.connect_ex = connect, connect_ex
        socket.getaddrinfo = lambda *a, **k: refuse("getaddrinfo")
        socket.create_connection = lambda *a, **k: refuse("create_connection")

    def take(self) -> list[str]:
        attempts, self.attempts = self.attempts, []
        return attempts


# ------------------------------------------------------------------ the session

class Session:
    """One runner process: the checks once, then the documents in order."""

    def __init__(self, request: Mapping[str, Any], guard: NetworkGuard, started: float) -> None:
        from ragix_kernels.perceive import lock, manifest, orientation, osd_trace, preorient, raster, reading2

        self.M, self.lock, self.raster, self.O, self.R, self.T = manifest, lock, raster, orientation, reading2, osd_trace
        self.P = preorient
        self.request, self.guard, self.started = request, guard, started
        self.options = request["options"]
        self.models_path = request["models_path"]
        self.cmd = request.get("tesseract_cmd", "tesseract")
        self.private_root = request["private_root"]
        self.retain_rasters = bool(request.get("retain_rasters", False))
        self.timings_process: dict[str, float] = {}
        self.refusal: dict[str, Any] | None = None
        self.versions: dict[str, str | None] = {}
        self.model_files: list[dict[str, Any]] = []
        self.tesseract_version: str | None = None
        self.tessdata: dict[str, str | None] = {}
        self.converter = None
        self.trace = None
        self.first_reply = True

    # -------------------------------------------------------------- checks, once

    def _versions(self) -> dict[str, str | None]:
        from importlib.metadata import PackageNotFoundError, version

        out: dict[str, str | None] = {}
        for name in self.M.COMPONENTS:
            try:
                out[name] = version(name)
            except PackageNotFoundError:
                out[name] = None
        return out

    def preflight(self) -> None:
        M = self.M
        self.versions = self._versions()
        try:
            for name in ("docling-slim", "docling-core", "docling-parse", "docling-ibm-models", "torch",
                         "pypdfium2", "pillow"):
                if self.versions.get(name) is None:
                    self.refusal = M.refusal("perception-unavailable", component="docling", missing=name)
                    return
            try:
                import cv2  # noqa: F401  (Docling's PDF pipeline and S3's marks need it)
            except ImportError:
                self.refusal = M.refusal("perception-unavailable", component="docling",
                                         missing="opencv-python-headless")
                return
            try:
                import docling.document_converter  # noqa: F401
            except ImportError as error:
                self.refusal = M.refusal("perception-unavailable", component="docling",
                                         missing=str(error.name or "docling"))
                return
            try:
                self.T.check_preconditions(self.versions)
            except self.T.TraceUnavailable as error:
                self.refusal = M.refusal("perception-unavailable", component="osd-trace", reason=error.reason)
                return
            try:
                self.model_files = self.lock.verify(self.models_path, self.options["models"]["lock"])
            except self.lock.ModelsUnavailable as error:
                self.refusal = M.refusal("perception-unavailable", **error.signals)
                return
            except self.lock.ModelMismatch as error:
                self.refusal = M.refusal("perception-model-mismatch", **error.signals)
                return
            self.tesseract_version = self.O.tesseract_version(self.cmd)
            if self.tesseract_version is None:
                self.refusal = M.refusal("perception-unavailable", component="tesseract", missing="tesseract")
                return
            langs = set(self.options["ocr"]["langs"]) | {"osd"}
            if self.options["reading2"]["enabled"]:
                langs |= set(self.R.TESSDATA_LANGS)
            self.tessdata = self.O.tessdata_sha256(sorted(langs), self.cmd)
            for lang, digest in self.tessdata.items():
                if digest is None:
                    self.refusal = M.refusal("perception-unavailable", component="tesseract",
                                             missing=f"{lang}.traineddata")
                    return
        finally:
            self._network_refusal()

    def _network_refusal(self) -> bool:
        attempts = self.guard.take()
        if attempts and self.refusal is None:
            self.refusal = self.M.refusal("perception-network-attempt", kind=attempts[0], count=len(attempts))
        return bool(attempts)

    def build(self) -> None:
        """Docling's converter, initialised once, with the trace installed and the log captured."""
        import logging

        import torch
        from docling.datamodel.accelerator_options import AcceleratorOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            OcrMode,
            PdfPipelineOptions,
            TableFormerMode,
            TableStructureOptions,
            TesseractCliOcrOptions,
        )
        from docling.datamodel.settings import settings
        from docling.document_converter import DocumentConverter, PdfFormatOption

        options = self.options
        threads = options["threads"]
        torch.set_num_threads(threads)
        settings.debug.profile_pipeline_timings = True
        self.trace = self.T.Trace()
        self.trace.install()
        trace = self.trace

        class Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                message = record.getMessage()
                trace.note_command(message)
                if record.levelno >= logging.ERROR and message.startswith(OCR_FAILED):
                    trace.note_region_failed()

        docling_log = logging.getLogger("docling")
        docling_log.setLevel(logging.INFO)
        docling_log.addHandler(Capture())
        docling_log.propagate = False
        self.timings_process["import"] = time.perf_counter() - self.started

        ocr = options["ocr"]
        ocr_options = TesseractCliOcrOptions(
            lang=list(ocr["langs"]), tesseract_cmd=self.cmd, psm=ocr["psm"], scale=ocr["scale"],
            mode=OcrMode(ocr["mode"]), replace_broken_text_layer=ocr["replace_broken_text_layer"])
        pipeline = PdfPipelineOptions(
            do_ocr=True, ocr_options=ocr_options, do_table_structure=True,
            table_structure_options=TableStructureOptions(mode=TableFormerMode(options["table"]["mode"])),
            artifacts_path=self.models_path,
            accelerator_options=AcceleratorOptions(num_threads=threads, device=options["device"]))
        self.converter = DocumentConverter(allowed_formats=[InputFormat.PDF],
                                           format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline)})
        begin = time.perf_counter()
        self.converter.initialize_pipeline(InputFormat.PDF)
        self.timings_process["init"] = time.perf_counter() - begin

    # -------------------------------------------------------------- one document

    def _core(self, source: Mapping[str, Any], status: str, refusal: Mapping[str, Any] | None,
              artefacts=(), pages=(), reading2_pages=None, pre_oriented=False) -> dict[str, Any]:
        M = self.M
        ocr_tessdata = {k: v for k, v in self.tessdata.items()
                        if k in set(self.options["ocr"]["langs"]) | {"osd"} and v is not None}
        components = [f"{k}=={v}" for k, v in self.versions.items() if v is not None]
        return M.manifest_core(
            source=source, engine_version=self.versions.get("docling-slim"), components=components,
            models=self.lock.models_list(self.options["models"]["lock"]), model_files=self.model_files,
            ocr=M.ocr_block(self.tesseract_version, self.options["ocr"]["langs"], ocr_tessdata),
            options=self.options, status=status, refusal_=refusal, artefacts=list(artefacts),
            pages=list(pages), reading2_pages=reading2_pages, pre_oriented=pre_oriented)

    def _reply(self, document: Mapping[str, Any], core: Mapping[str, Any], files: list,
               timings: Mapping[str, Any], load: float | None, raw: Sequence[str] = ()) -> dict[str, Any]:
        import resource

        if self.first_reply:
            timings = {**self.timings_process, **timings}
            self.first_reply = False
        return {"source_sha256": document["source_sha256"], "core": core, "files": files,
                "run": {"timings_s": self.M.strict(dict(timings)),
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        "loadavg_1min_at_start": load,
                        "private_dirs_after": private_dirs_after(self.private_root),
                        "errors_raw": [str(line) for line in raw]}}

    def refused(self, document: Mapping[str, Any], refusal: Mapping[str, Any],
                source: Mapping[str, Any] | None = None, out_dir: Path | None = None,
                timings: Mapping[str, Any] | None = None, load: float | None = None,
                raw: Sequence[str] = ()) -> dict[str, Any]:
        if out_dir is not None and out_dir.is_dir():
            for path in sorted(out_dir.rglob("*"), reverse=True):
                path.unlink() if path.is_file() else path.rmdir()
        if source is None:
            path = Path(document["path"])
            source = {"sha256": document["source_sha256"],
                      "bytes": path.stat().st_size if path.is_file() else None,
                      "input_format": "pdf", "pages_in_file": None}
        return self._reply(document, self._core(source, "refused", refusal), [], timings or {}, load, raw)

    def perceive(self, document: Mapping[str, Any]) -> dict[str, Any]:
        M, R = self.M, self.R
        load = round(os.getloadavg()[0], 2)
        timings: dict[str, Any] = {}
        out_dir = Path(document["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        data = Path(document["path"]).read_bytes()
        source = {"sha256": document["source_sha256"], "bytes": len(data), "input_format": "pdf",
                  "pages_in_file": None}
        if sniff(data) != "pdf":
            return self.refused(document, M.refusal("unsupported-format", detected=sniff(data)), source,
                                out_dir, timings, load)
        import pypdfium2 as pdfium

        try:
            pdf = pdfium.PdfDocument(data)
        except pdfium.PdfiumError as error:
            detail = "encrypted" if "password" in str(error).lower() else "cannot be opened"
            return self.refused(document, M.refusal("unreadable-file", detail=detail), source, out_dir,
                                timings, load)
        source["pages_in_file"] = len(pdf)
        first = self.options["pages"]["first"]
        last = min(self.options["pages"]["last"] or len(pdf), len(pdf))
        numbers = list(range(first, last + 1))
        files: list[dict[str, Any]] = []
        geometry, rasters, orientation, r2_pages, raster_artefacts = {}, {}, {}, [], []
        r2_raster = None
        for clock in ("render", "orientation", "reading2"):
            timings[clock] = 0.0
        for n in numbers:
            page = pdf[n - 1]
            rotate = int(page.get_rotation()) % 360
            crop = tuple(f32(v) for v in page.get_cropbox())
            media = tuple(f32(v) for v in page.get_mediabox())
            width, height = displayed(crop, rotate)
            geometry[n] = {"rotate": rotate, "page_box_rect": list(crop), "mediabox": list(media),
                           "width_pt": width, "height_pt": height}
            begin = time.perf_counter()
            rgb = self.raster.render_page(page, "display-rgb")
            grey = self.raster.render_page(page, "display-l")
            png = self.raster.png_bytes(grey.image)
            timings["render"] += time.perf_counter() - begin
            rasters[n] = [self.raster.manifest_entry(rgb.record), self.raster.manifest_entry(grey.record)]
            begin = time.perf_counter()
            orientation[n] = self.O.read_orientation(png, run=self._tesseract)
            timings["orientation"] += time.perf_counter() - begin
            if self.options["reading2"]["enabled"]:
                begin = time.perf_counter()
                facts = {"page": n, "width_pt": width, "height_pt": height, "rotation_applied": rotate}
                r2_pages.append(R.read_page(png, page=facts, record=grey.record, orientation=orientation[n],
                                            run=self._tesseract))
                r2_raster = r2_raster or self.raster.raster_header(grey.record)
                timings["reading2"] += time.perf_counter() - begin
            if self.retain_rasters:
                for r in (rgb, grey):
                    raw = self.raster.png_bytes(r.image)
                    entry = self._write(out_dir, raw, ".png", files, role="raster")
                    raster_artefacts.append(M.artefact_entry(
                        "raster", "written", sha256=entry["sha256"], size=entry["bytes"],
                        raster={"raster_role": r.record["role"], "page": n,
                                "pixel_sha256": r.record["pixel_sha256"]}))
            del rgb, grey, png
            page.close()
        pdf.close()

        # pre-orientation (GC41 (10)): decided on the source's readings; Docling reads the copy
        P = self.P
        pre_orient = self.options["orientation"]["pre_orient"]
        r2_by_page = {p["page"]: p for p in r2_pages}
        decisions = {n: P.page_decision(orientation[n], r2_by_page.get(n), pre_orient=pre_orient) for n in numbers}
        turns = {n: d["turn"] for n, d in decisions.items() if d["turn"]}
        convert_path, pre_oriented = Path(document["path"]), False
        if not pre_orient:
            pre_artefact = M.artefact_entry("preoriented", "not-run", reason="disabled")
        elif not turns:
            pre_artefact = M.artefact_entry("preoriented", "not-run", reason="nothing-to-turn")
        else:
            rotates = {n: (geometry[n]["rotate"] + turn) % 360 for n, turn in turns.items()}
            try:
                copy = P.build_copy(data, rotates)
                P.check_copy(data, copy, rotates)
            except P.CopyUnsupported as error:
                pre_artefact = M.artefact_entry("preoriented", "not-run", reason="copy-unsupported", detail=str(error))
                turns = {}
            except P.CopyInvalid as error:
                pre_artefact = M.artefact_entry("preoriented", "failed", reason="invalid-output", detail=str(error))
                turns = {}
            else:
                entry = self._write(out_dir, copy, ".pdf", files, role="preoriented")
                pre_artefact = M.artefact_entry("preoriented", "written", sha256=entry["sha256"], size=entry["bytes"])
                convert_path, pre_oriented = out_dir / entry["name"], True

        # Docling, with the trace
        self.trace.reset()
        self.guard.take()
        begin = time.perf_counter()
        try:
            result = self.converter.convert(convert_path, raises_on_error=False,
                                            page_range=(first, self.options["pages"]["last"] or sys.maxsize))
        except Exception as error:  # noqa: BLE001  (any crash of the library refuses the document)
            refusal, raw = M.failed_exception(error)
            return self.refused(document, refusal, source, out_dir, timings, load, raw=raw)
        timings["convert"] = time.perf_counter() - begin
        attempts = self.guard.take()
        if attempts:
            return self.refused(document, M.refusal("perception-network-attempt", kind=attempts[0],
                                                    count=len(attempts)), source, out_dir, timings, load)
        status = str(getattr(result.status, "value", result.status)).lower()
        if status not in ("success", "partial_success"):
            refusal, raw = M.failed_docling(status, [getattr(e, "error_message", e) for e in (result.errors or [])])
            return self.refused(document, refusal, source, out_dir, timings, load, raw=raw)
        try:
            self.trace.check()
        except self.T.TraceUnavailable as error:
            return self.refused(document, M.refusal("perception-unavailable", component="osd-trace",
                                                    reason=error.reason), source, out_dir, timings, load)
        timings["pipeline"] = {str(k): sum(getattr(v, "times", []) or [])
                               for k, v in sorted((getattr(result, "timings", None) or {}).items())}

        # the files: Docling's output in the source's display frame before it leaves the stage
        doc = result.document
        try:
            frames = P.map_document(doc, turns)
        except P.MapError as error:
            return self.refused(document, M.refusal("perception-failed", status="invalid-output",
                                                    errors=[f"pre-orientation: {error}"]), source, out_dir, timings, load)
        scratch = out_dir / "docling.json.part"
        doc.save_as_json(scratch)
        raw = scratch.read_bytes()
        scratch.unlink()
        docling_entry = self._write(out_dir, raw, ".json", files, role="docling")
        confidence = getattr(result, "confidence", None)
        report = page_ordered(confidence).model_dump(mode="json") if confidence else {}
        confidence_entry = self._write(out_dir, M.canonical_json(M.strict(report)).encode("utf-8"),
                                       ".confidence.json", files, role="confidence")
        scores = getattr(getattr(result, "confidence", None), "pages", None) or {}

        # the page facts
        pages = []
        for n in numbers:
            g = geometry[n]
            item = doc.pages.get(n)
            calls = self.trace.calls_for(n) if item is not None else []
            if n in frames:
                calls = P.map_osd_calls(calls, frames[n])
            osd = M.osd_block(calls)
            size_pt = [float(item.size.width), float(item.size.height)] if item is not None else None
            if size_pt is not None and (abs(size_pt[0] - g["width_pt"]) > self.raster.FRAME_TOL_PT
                                        or abs(size_pt[1] - g["height_pt"]) > self.raster.FRAME_TOL_PT):
                return self.refused(document, M.refusal(
                    "perception-failed", status="invalid-output",
                    errors=[f"page {n}: Docling's size {size_pt} is not the displayed size "
                            f"{[g['width_pt'], g['height_pt']]}"]), source, out_dir, timings, load)
            page_scores = scores.get(n)
            pages.append({
                "page": n, "status": "perceived" if item is not None else "not-perceived",
                "page_box": "crop", "page_box_rect": g["page_box_rect"], "mediabox": g["mediabox"],
                "rotate": g["rotate"], "rotation_applied": g["rotate"], "pre_rotation": turns.get(n, 0),
                "word_order_rotation": decisions[n]["word_order_rotation"],
                "word_order_check": decisions[n]["word_order_check"],
                "width_pt": g["width_pt"], "height_pt": g["height_pt"], "size_pt": size_pt,
                "rasters": rasters[n], "osd": osd, "orientation": orientation[n],
                "orientation_agreement": M.orientation_agreement(osd, orientation[n]),
                "ocr_region_failed": self.trace.region_failed(n),
                "confidence": {k: M.strict(getattr(page_scores, k, None))
                               for k in ("layout_score", "ocr_score", "parse_score", "table_score")}})

        # reading2/1 and marks/1
        artefacts = [M.artefact_entry("docling", "written", sha256=docling_entry["sha256"], size=docling_entry["bytes"]),
                     M.artefact_entry("confidence", "written", sha256=confidence_entry["sha256"],
                                      size=confidence_entry["bytes"])]
        reading2_pages = None
        if not self.options["reading2"]["enabled"]:
            artefacts.append(M.artefact_entry("reading2", "not-run", reason="disabled"))
        elif r2_raster is None:
            artefacts.append(M.artefact_entry("reading2", "not-run", reason="component-missing",
                                              detail="no page in the range"))
        else:
            head = R.header(engine_version=self.tesseract_version,
                            tessdata={k: self.tessdata[k] for k in R.TESSDATA_LANGS}, raster=r2_raster)
            entry = self._write(out_dir, R.document_bytes(R.document(document["source_sha256"], head, r2_pages)),
                                ".reading2.json", files, role="reading2")
            artefacts.append(M.artefact_entry("reading2", "written", sha256=entry["sha256"], size=entry["bytes"]))
            reading2_pages = r2_pages
        begin = time.perf_counter()
        artefacts.append(self._marks())
        timings["marks"] = time.perf_counter() - begin
        artefacts.append(pre_artefact)
        artefacts += raster_artefacts

        doc_status = "perceived" if status == "success" else "partial"
        core = self._core(source, doc_status, None, artefacts, pages, reading2_pages, pre_oriented)
        return self._reply(document, core, files, timings, load)

    def _marks(self) -> dict[str, Any]:
        """marks/1 is S3's library; until it lands the artefact is ``not-run {component-missing}``."""
        if not self.options["marks"]["enabled"]:
            return self.M.artefact_entry("marks", "not-run", reason="disabled")
        return self.M.artefact_entry("marks", "not-run", reason="component-missing",
                                     detail="the marks library is not installed")

    def _tesseract(self, argv, png):
        return self.O.run_tesseract(argv, png, cmd=self.cmd, workdir=os.environ.get("TMPDIR"))

    def _write(self, out_dir: Path, data: bytes, suffix: str, files: list, role: str) -> dict[str, Any]:
        """Write ``data`` as ``<sha256><suffix>`` (rasters under ``rasters/``); note it in ``files``."""
        digest = self.M.sha256_hex(data)
        name = f"rasters/{digest}{suffix}" if role == "raster" else f"{digest}{suffix}"
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        entry = {"role": role, "name": name, "sha256": digest, "bytes": len(data)}
        files.append(entry)
        return entry


# ------------------------------------------------------------------ main

def emit(reply: Mapping[str, Any], stream=None) -> None:
    stream = stream or sys.stdout
    stream.write(REPLY_PREFIX + json.dumps(reply, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    stream.flush()


def main() -> int:
    started = time.perf_counter()
    request = json.loads(sys.stdin.read())
    if request.get("protocol") != PROTOCOL:
        sys.stderr.write(f"unknown protocol {request.get('protocol')!r}\n")
        return 2
    options = request["options"]
    env = runner_environment(os.environ, request["private_root"], options["threads"], options["device"])
    os.environ.clear()
    os.environ.update(env)
    make_private_dirs(request["private_root"])
    import tempfile

    tempfile.tempdir = None  # re-read TMPDIR
    guard = NetworkGuard()
    guard.install()
    _load_siblings()
    session = Session(request, guard, started)
    session.preflight()
    if session.refusal is None:
        try:
            session.build()
        except Exception as error:  # noqa: BLE001  (an initialisation failure refuses every document)
            session.refusal = session.M.refusal("perception-unavailable", component="docling",
                                                reason=f"initialisation failed: {type(error).__name__}")
        session._network_refusal()
    for document in request["documents"]:
        if session.refusal is not None:
            emit(session.refused(document, session.refusal))
        else:
            emit(session.perceive(document))
    return 0


if __name__ == "__main__":
    sys.exit(main())

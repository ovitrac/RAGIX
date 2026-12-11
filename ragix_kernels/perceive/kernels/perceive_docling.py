"""
Kernel: perceive_docling
Stage: 1 (Collection)

Reads scanned PDFs with Docling in a separate process and keeps, per source, what Docling returned
and how: its JSON, its confidence report, a second direct Tesseract reading, and a manifest that
names every version, model weight, option and page fact behind them.

The kernel process never imports Docling, torch or OpenCV (P-S1.2). It hashes each source, copies
it into a private work directory as `<source_sha256>.pdf` (so two names of one file give one
input, P-S1.8), and starts `runner.py` by file path with `python -I`, under `runtime.python`. The
runner replies with hashes, never content. The kernel checks every file against its reply, moves
the files into `assets/perception/`, and writes one manifest per (source, options):
`assets/perception/manifests/<source_sha256>.<options_sha256>.json`.

- Without `source.path` the kernel returns `{"status": "not-configured"}`: no process, no file
  (P-S1.3).
- A configuration error (an unknown key, a value of the wrong type) raises `OptionsError`, before
  anything is read: no manifest, not `not-configured` (GC25 c).
- `runtime.timeout_s` is per document, counted from the previous reply. On expiry the runner's
  process group is killed, the document is refused with `perception-timeout`, and a fresh runner
  takes the remaining documents (draft §4.3, P-S1.19). A runner that ends without replying for a
  document is treated the same way, with `perception-failed {status: "runner-exit"}`.
- Every manifest carries `run`, refused ones included, outside every hash (GC4). Manifests are
  written once the runner has ended, so that `runner_exit` is its exit status.

S1 draft §2, §4; FREEZE_S1 §1-§3.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08
"""

from __future__ import annotations

import hashlib
import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from ragix_kernels.base import Kernel, KernelInput

from .. import lock as L
from .. import manifest as M

#: The runner, executed by file path and never imported (draft §2.1, §4.1).
RUNNER = Path(__file__).resolve().parents[1] / "runner.py"
#: Retained files, relative to the workspace (FREEZE_S1 §1).
ASSETS = Path("assets") / "perception"
#: The kernel's private work directory, relative to the workspace; removed after every run.
WORK = Path("stage1") / "perceive_docling.work"
#: The file name suffix of each artefact role (FREEZE_S1 §1); rasters go under `rasters/`.
SUFFIXES = {"docling": ".json", "confidence": ".confidence.json", "reading2": ".reading2.json",
            "marks": ".marks.json", "preoriented": ".pdf", "raster": ".png"}


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _left_in(private_root: Path) -> List[str]:
    """What a runner left in its private homes, as the runner reports it (GC4)."""
    if not private_root.is_dir():
        return []
    return sorted(p.relative_to(private_root).as_posix()
                  for home in private_root.iterdir() if home.is_dir() for p in home.rglob("*"))


def file_name(role: str, sha256: str) -> str:
    """The name of a retained file, relative to `assets/perception/`."""
    name = f"{sha256}{SUFFIXES[role]}"
    return f"rasters/{name}" if role == "raster" else name


class PerceiveDoclingKernel(Kernel):
    """
    Perceive scanned PDFs with Docling, in a subprocess, with provenance.

    Configuration options (S1 draft §2.3; the hashed ones enter `options_sha256`):
        source.path: file or directory (required; absent → not-configured)
        source.glob: pattern under a directory (default "*.pdf")
        models.path: the local model snapshot (required to perceive); models.lock: the weights
        ocr.langs (required), ocr.psm, ocr.scale, ocr.tesseract_cmd; table.mode; pages
        device, threads; reading2.enabled, marks.enabled; retain.rasters
        runtime.python (default: this interpreter), runtime.timeout_s (default 600, per document)

    Dependencies:
        None — reads source files directly.

    Output:
        documents: per source, its sha256, its names, its status and its manifest
        options_sha256: the configuration's hash, shared by every manifest of the run
    """

    name = "perceive_docling"
    version = M.KERNEL_VERSION
    category = "perceive"
    stage = 1
    description = "Perceive scanned PDFs with Docling in a subprocess, with a manifest per source"

    requires: List[str] = []
    provides = ["perception"]

    # ---------------------------------------------------------------- compute

    def compute(self, input: KernelInput) -> Dict[str, Any]:
        config = input.config or {}
        settings = M.runtime_settings(config)  # an unknown key raises OptionsError (GC25 c)
        if not settings["source_path"]:
            return {"status": "not-configured"}  # P-S1.3: nothing spawned, nothing written
        options = M.resolve_options(config)  # OptionsError propagates: no manifest (GC25 c)
        options_sha = M.options_sha256(options)
        sources, root = self._sources(settings)

        # Absolute: the runner starts in the work directory, and is given paths under it.
        workspace = Path(input.workspace).expanduser().resolve()
        work = workspace / WORK
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        try:
            documents, names, unread = self._stage(sources, root, work)
            outcomes = self._perceive(documents, options, settings, work) if documents else []
            assets = workspace / ASSETS
            entries = []
            for outcome in outcomes:
                sha = outcome["document"]["source_sha256"]
                relative = self._keep(assets, outcome, options_sha)
                core = outcome["core"]
                entries.append({"source_sha256": sha, "names": names[sha], "status": core["status"],
                                "refusal": (core["refusal"] or {}).get("reason"),
                                "manifest": (ASSETS / relative).as_posix()})
        finally:
            shutil.rmtree(work, ignore_errors=True)

        counts = {status: sum(e["status"] == status for e in entries) for status in M.DOCUMENT_STATUSES}
        return {"status": "ran", "options_sha256": options_sha, "documents": entries, "counts": counts,
                "unread": unread}

    def summarize(self, data: Dict[str, Any]) -> str:
        if data.get("status") == "not-configured":
            return "perceive_docling: not configured (no source.path); nothing run, nothing written"
        counts = data.get("counts", {})
        unread = len(data.get("unread", []))
        return (f"perceive_docling: {len(data.get('documents', []))} document(s), "
                f"{counts.get('perceived', 0)} perceived, {counts.get('partial', 0)} partial, "
                f"{counts.get('refused', 0)} refused" + (f", {unread} unread" if unread else "")
                + f"; options {data.get('options_sha256', '')[:12]}")

    # ---------------------------------------------------------------- sources

    @staticmethod
    def _sources(settings: Mapping[str, Any]) -> tuple[List[Path], Path]:
        root = Path(settings["source_path"]).expanduser().absolute()  # an error names an absolute path, redacted
        if root.is_file():
            return [root], root.parent
        if root.is_dir():
            return sorted(p for p in root.glob(settings["source_glob"]) if p.is_file()), root
        raise FileNotFoundError("source.path names no file or directory")

    @staticmethod
    def _stage(sources: Sequence[Path], root: Path, work: Path):
        """Copy each distinct source to `<sha256>.pdf` and hash the copy (draft §4.1, P-S1.8).

        Two names with the same bytes are one document. A source that cannot be read has no
        sha256 and so no manifest: it is listed under `unread`.
        """
        inbox = work / "in"
        inbox.mkdir()
        documents: List[Dict[str, str]] = []
        names: Dict[str, List[str]] = {}
        unread: List[Dict[str, str]] = []
        for path in sources:
            shown = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
            try:
                data = path.read_bytes()
            except OSError as error:
                unread.append({"name": shown, "detail": M.redact(f"{type(error).__name__}: {error}")})
                continue
            sha = _sha256(data)
            if sha in names:
                names[sha].append(shown)
                continue
            names[sha] = [shown]
            copy = inbox / f"{sha}.pdf"
            copy.write_bytes(data)
            if _sha256(copy.read_bytes()) != sha:
                raise RuntimeError("the copy of a source does not hash to its name")
            documents.append({"source_sha256": sha, "path": str(copy), "out_dir": str(work / "out" / sha)})
        return documents, names, unread

    # ---------------------------------------------------------------- the runner

    def _perceive(self, documents: Sequence[Mapping[str, str]], options: Mapping[str, Any],
                  settings: Mapping[str, Any], work: Path) -> List[Dict[str, Any]]:
        """Every document's outcome, in order: one runner, and a fresh one after a timeout or a crash."""
        if not settings["models_path"]:
            refusal = M.refusal("perception-unavailable", **L.ModelsUnavailable.signals)
            now = _utc()
            return [self._refused(d, options, refusal, started=now, finished=now, exit_=None, left=[])
                    for d in documents]
        python = str(Path(settings["python"]).expanduser()) if settings["python"] else sys.executable
        if os.sep in python:
            # A path, not a command looked up in PATH: absolute, as the runner starts in the work
            # directory; not resolved, as a venv's interpreter is a link to its base interpreter.
            python = str(Path(python).absolute())
        models = str(Path(settings["models_path"]).expanduser().resolve())
        outcomes: List[Dict[str, Any]] = []
        pending = list(documents)
        k = 0
        while pending:
            k += 1
            done, pending = self._runner(k, pending, python=python, models=models, options=options,
                                         settings=settings, work=work)
            outcomes += done
        return outcomes

    def _runner(self, k: int, documents: Sequence[Mapping[str, str]], *, python: str, models: str,
                options: Mapping[str, Any], settings: Mapping[str, Any], work: Path):
        """Run one runner over `documents`; return the outcomes it settled and the documents left."""
        private = work / f"private-{k}"
        request = M.runner_request(options=options, models_path=models, private_root=str(private),
                                   documents=documents, tesseract_cmd=settings["tesseract_cmd"],
                                   retain_rasters=settings["retain_rasters"])
        request_file = work / f"request-{k}.json"
        request_file.write_text(json.dumps(request), encoding="utf-8")
        stderr_file = work / f"runner-{k}.stderr"
        timeout_s = settings["timeout_s"]
        started = _utc()
        try:
            with open(request_file, "rb") as stdin, open(stderr_file, "wb") as stderr:
                process = subprocess.Popen([python, "-I", str(RUNNER)], stdin=stdin, stdout=subprocess.PIPE,
                                           stderr=stderr, cwd=work, start_new_session=True)
        except OSError:
            # No interpreter to run: every document is refused, and no runner would do better.
            refusal = M.refusal("perception-unavailable", component="runtime", missing="runtime.python")
            return [self._refused(d, options, refusal, started=started, finished=_utc(), exit_=None, left=[])
                    for d in documents], []

        replies, timed_out = self._read(process, len(documents), timeout_s)
        if timed_out:
            self._kill(process)
        process.stdout.close()
        try:
            exit_ = process.wait(timeout=timeout_s)  # a runner that hangs after its last reply
        except subprocess.TimeoutExpired:
            self._kill(process)
            exit_ = process.wait()
        ended = _utc()
        left = _left_in(private)

        outcomes = []
        for i, (reply, finished, error) in enumerate(replies):
            document = documents[i]
            begun = replies[i - 1][1] if i else started
            if error is None:
                error = self._check(reply, document, options)
            if error is not None:
                refusal = M.refusal("perception-failed", status="invalid-output", errors=[error])
                outcomes.append(self._refused(document, options, refusal, started=begun, finished=finished,
                                              exit_=exit_, left=left))
                continue
            run = reply["run"]
            outcomes.append({"document": document, "core": reply["core"], "files": reply["files"],
                             "run": M.run_section(started_utc=begun, finished_utc=finished,
                                                  timings_s=run.get("timings_s") or {},
                                                  peak_rss_kib=run.get("peak_rss_kib"),
                                                  loadavg_1min_at_start=run.get("loadavg_1min_at_start"),
                                                  runner_exit=exit_,
                                                  private_dirs_after=run.get("private_dirs_after") or [],
                                                  errors_raw=run.get("errors_raw") or [])})
        settled = len(replies)
        if settled < len(documents):
            # The document in flight: timed out, or the runner ended without its reply.
            document = documents[settled]
            begun = replies[-1][1] if replies else started
            if timed_out:
                refusal, raw = M.refusal("perception-timeout", timeout_s=timeout_s), []
            else:
                refusal, raw = M.failed_runner_exit(exit_, self._last_line(stderr_file))
            outcomes.append(self._refused(document, options, refusal, started=begun, finished=ended,
                                          exit_=exit_, left=left, raw=raw))
            settled += 1
        return outcomes, list(documents[settled:])

    @staticmethod
    def _kill(process: subprocess.Popen) -> None:
        """Kill the runner's whole session, so that no Tesseract child is orphaned (draft §4.3)."""
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # it ended on its own meanwhile

    @staticmethod
    def _read(process: subprocess.Popen, count: int, timeout_s: int):
        """The runner's replies as they arrive, each `(reply, utc, error)`; and whether time ran out.

        The clock restarts at every reply: `runtime.timeout_s` is per document (draft §4.3).
        """
        replies: List[tuple] = []
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        fd = process.stdout.fileno()
        buffer = b""
        deadline = time.monotonic() + timeout_s
        try:
            while len(replies) < count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return replies, True
                if not selector.select(remaining):
                    continue
                chunk = os.read(fd, 1 << 16)
                if not chunk:
                    return replies, False  # the runner closed its output: it has ended
                buffer += chunk
                *lines, buffer = buffer.split(b"\n")
                for line in lines:
                    if not line.startswith(M.REPLY_PREFIX.encode()):
                        continue
                    try:
                        reply, error = M.runner_replies(line.decode("utf-8"))[0], None
                    except (ValueError, UnicodeDecodeError) as exc:
                        reply, error = None, f"unreadable reply: {type(exc).__name__}"
                    replies.append((reply, _utc(), error))
                    deadline = time.monotonic() + timeout_s
            return replies, False
        finally:
            selector.close()

    @classmethod
    def _check(cls, reply: Mapping[str, Any], document: Mapping[str, str], options: Mapping[str, Any]) -> str | None:
        """Why a reply cannot be kept, or `None`: the bytes must be the ones the reply names."""
        try:
            return cls._mismatch(reply, document, options)
        except (KeyError, TypeError, AttributeError) as error:
            return f"the reply is malformed: {type(error).__name__}"

    @staticmethod
    def _mismatch(reply: Mapping[str, Any], document: Mapping[str, str], options: Mapping[str, Any]) -> str | None:
        sha = document["source_sha256"]
        core = reply["core"]
        if not isinstance(core, Mapping) or set(core) != set(M.CORE_KEYS):
            return "the reply's core does not have the manifest's keys"
        if reply["source_sha256"] != sha or (core.get("source") or {}).get("sha256") != sha:
            return "the reply names another source"
        if core.get("options") != options or core.get("options_sha256") != M.options_sha256(options):
            return "the reply's options are not the request's"
        written = sorted((a["role"], a["sha256"], a["bytes"]) for a in core.get("artefacts", [])
                         if a.get("status") == "written")
        files = reply["files"]
        listed = sorted((f.get("role"), f.get("sha256"), f.get("bytes")) for f in files)
        if written != listed:
            return "the reply's files are not its written artefacts"
        out_dir = Path(document["out_dir"])
        for f in files:
            if f["role"] not in SUFFIXES or f["name"] != file_name(f["role"], f["sha256"]):
                return f"a {f['role']} file is not named by its sha256"
            path = out_dir / f["name"]
            data = path.read_bytes() if path.is_file() else None
            if data is None or len(data) != f["bytes"] or _sha256(data) != f["sha256"]:
                return f"a {f['role']} file does not hash to its name"
        return None

    @staticmethod
    def _last_line(stderr_file: Path) -> List[str]:
        try:
            lines = stderr_file.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        except OSError:
            return []
        return [lines[-1][:300]] if lines else []

    @staticmethod
    def _refused(document: Mapping[str, str], options: Mapping[str, Any], refusal: Mapping[str, Any], *,
                 started: str, finished: str, exit_: int | None, left: Sequence[str],
                 raw: Sequence[str] = ()) -> Dict[str, Any]:
        """A refusal decided by the kernel, with no reply to take facts from (GC6).

        What only the runner reads (versions, model files, Tesseract) is null or empty; the lock's
        commits come from the options.
        """
        path = Path(document["path"])
        source = {"sha256": document["source_sha256"], "bytes": path.stat().st_size if path.is_file() else None,
                  "input_format": "pdf", "pages_in_file": None}
        core = M.manifest_core(source=source, engine_version=None, components=[],
                               models=L.models_list(options["models"]["lock"]), model_files=[],
                               ocr=M.ocr_block(None, options["ocr"]["langs"], {}), options=options,
                               status="refused", refusal_=refusal, artefacts=[], pages=[])
        run = M.run_section(started_utc=started, finished_utc=finished, timings_s={}, peak_rss_kib=None,
                            loadavg_1min_at_start=None, runner_exit=exit_, private_dirs_after=left,
                            errors_raw=raw)
        return {"document": document, "core": core, "files": [], "run": run}

    # ---------------------------------------------------------------- keeping

    @staticmethod
    def _keep(assets: Path, outcome: Mapping[str, Any], options_sha: str) -> str:
        """Move the checked files into `assets/perception/`, then write the manifest; return its name."""
        out_dir = Path(outcome["document"]["out_dir"])
        for f in outcome["files"]:
            target = assets / f["name"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file() and _sha256(target.read_bytes()) == f["sha256"]:
                continue  # content-addressed: the same bytes are already kept
            os.replace(out_dir / f["name"], target)
        relative = M.manifest_name(outcome["document"]["source_sha256"], options_sha)
        target = assets / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".part")
        partial.write_bytes(M.manifest_bytes(outcome["core"], outcome["run"]))
        os.replace(partial, target)
        return relative

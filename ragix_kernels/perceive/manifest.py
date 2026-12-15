"""
The perception manifest: canonical JSON, the hashed options, page facts, and the core and run sections.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

Standard library only: the kernel, S2's reader and the tests import it outside the scan
environment. What enters a hash is decided here and nowhere else.

- ``options`` holds every hashed key of S1's §2.3 table, nested, with its default when not
  configured, and no other key (E3; GC13 adds ``ocr.mode`` and ``ocr.replace_broken_text_layer``).
  ``options_sha256`` is the SHA-256 of its canonical JSON, so it follows the options and never a
  path (P-S1.20).
- The manifest **core** is every key but ``run``. Two runs on the same bytes and options give the
  same core (P-S1.9); it holds no path, user, host or time (P-S1.17).
- ``run`` is written in every manifest, refused ones included, outside every hash; readers neither
  require nor read it (GC4).

Canonical form: saqqara's ``CANONICAL_JSON`` (``ragix_kernels/saqqara/model.py:536``) plus
``allow_nan=False``, UTF-8, no trailing newline (E3). The settings are restated here rather than
imported, so that importing this module loads nothing of saqqara; a test pins them equal.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Iterable, Mapping, Sequence

# ------------------------------------------------------------------ identifiers (E3)

SCHEMA = "perception-manifest/1"
KERNEL_NAME = "perceive_docling"
KERNEL_VERSION = "1.0.0"
ORIENTATION_SCHEMA = "orientation/1"
READING2_SCHEMA = "reading2/1"
MARKS_SCHEMA = "marks/1"
DOCLING_SCHEMA = "DoclingDocument/1.11.0"

#: The schema each written artefact carries; ``confidence`` and ``raster`` carry none (E3).
ARTEFACT_SCHEMAS = {"docling": DOCLING_SCHEMA, "reading2": READING2_SCHEMA, "marks": MARKS_SCHEMA}

#: The two fixed Tesseract argvs. The image argument is the literal ``"<png>"`` and argv[0] the
#: literal ``"tesseract"``, whatever ``ocr.tesseract_cmd`` says (GC1).
ORIENTATION_ARGV = ("tesseract", "<png>", "stdout", "--dpi", "300", "--psm", "0", "-l", "osd")
READING2_ARGV = ("tesseract", "<png>", "stdout", "--dpi", "300", "-l", "fra+eng", "--psm", "1", "tsv")

#: Distributions whose versions enter ``components`` (draft §3.2), as ``name==version``, sorted.
COMPONENTS = ("docling-core", "docling-ibm-models", "docling-parse", "docling-slim",
              "opencv-python-headless", "pillow", "pypdfium2", "torch")

# ------------------------------------------------------------------ closed vocabularies (§3.4)

DOCUMENT_STATUSES = ("perceived", "partial", "refused")
PAGE_STATUSES = ("perceived", "not-perceived")
OSD_CALL_STATUSES = ("ok", "failed")
ORIENTATION_STATUSES = ("ok", "failed", "refused")
READING2_PAGE_STATUSES = ("read", "failed", "refused")
AGREEMENT_PAGE = ("agree", "disagree", "unresolved", None)  # null iff no OSD region (GC7)
KERNEL_RUN_STATUSES = ("not-configured", "ran")

ARTEFACT_ROLES = ("docling", "confidence", "reading2", "marks", "preoriented", "raster")
ARTEFACT_REASONS = {"failed": ("library-error", "invalid-output"),
                    "not-run": ("disabled", "component-missing", "nothing-to-turn", "copy-unsupported")}
RASTER_ROLES = ("display-rgb", "display-l")

#: The five page events, always all present (GC5).
EVENT_NAMES = ("orientation-unresolved", "ocr-region-failed", "page-not-perceived",
               "reading2-page-refused", "orientation-refused")

UNAVAILABLE_COMPONENTS = ("runtime", "docling", "tesseract", "models", "osd-trace")

#: Docling's ``ConversionStatus`` values that refuse a document: every value but ``success`` and
#: ``partial_success``, lower-cased (pinned docling ``datamodel/base_models.py:88-94``).
DOCLING_FAILED_STATUSES = ("failure", "skipped", "pending", "started")

#: ``perception-failed``'s ``status``, closed at seven (GC33, review N44 b): the runner's
#: ``exception``, Docling's failure statuses, the kernel's ``invalid-output`` and ``runner-exit``.
FAILED_STATUSES = ("exception", *DOCLING_FAILED_STATUSES, "invalid-output", "runner-exit")

#: ``invalid-output``'s fixed text for a Docling status outside the closed list (a malformed reply).
DOCLING_STATUS_OUTSIDE = "Docling's status is not in the closed list"

#: Document refusals: reason → (required signal keys, optional signal keys).
REFUSALS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "perception-unavailable": (frozenset({"component"}), frozenset({"missing", "reason"})),
    "perception-model-mismatch": (frozenset({"repo_id", "file", "expected", "found"}), frozenset()),
    "perception-network-attempt": (frozenset({"kind", "count"}), frozenset()),
    "perception-timeout": (frozenset({"timeout_s"}), frozenset()),
    "perception-failed": (frozenset({"status", "errors"}), frozenset()),
    "unsupported-format": (frozenset({"detected"}), frozenset()),
    "unreadable-file": (frozenset({"detail"}), frozenset()),
}

OSD_REGION_FRAME = {"origin": "top-left", "unit": "pt", "frame": "docling-page (displayed)"}

# ------------------------------------------------------------------ canonical JSON

#: saqqara's ``CANONICAL_JSON`` (model.py:536 @98711e7), restated; pinned equal by a test.
CANONICAL_JSON = {"sort_keys": True, "separators": (",", ":"), "ensure_ascii": False}


def canonical_json(value: Any) -> str:
    """The one serialisation of every hashed object: sorted keys, compact, UTF-8, no NaN."""
    return json.dumps(value, allow_nan=False, **CANONICAL_JSON)


def sha256_hex(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def argv_sha256(argv: Sequence[str]) -> str:
    """GC1: SHA-256 of the canonical JSON of the argv list."""
    return sha256_hex(canonical_json(list(argv)))


def strict(value: Any) -> Any:
    """``value`` with every non-finite float replaced by ``None`` (NaN → null, P-S1.16)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {k: strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict(v) for v in value]
    return value


# ------------------------------------------------------------------ options (§2.3, E3, GC13)

OCR_ENGINE = "tesseract-cli"
#: Written explicitly, never Docling's "default", whose wiring is documented as "currently" (GC13).
OCR_MODE = "pdf_aware_layout_regions"
TABLE_MODES = ("accurate", "fast")
DEVICES = ("cpu", "cuda")

#: Every key a configuration may hold; a key outside this map is refused, never ignored.
CONFIG_KEYS: dict[str, frozenset[str] | None] = {
    "source": frozenset({"path", "glob"}),
    "device": None,
    "threads": None,
    "ocr": frozenset({"engine", "langs", "psm", "scale", "mode", "replace_broken_text_layer",
                      "tesseract_cmd"}),
    "table": frozenset({"mode"}),
    "pages": frozenset({"first", "last"}),
    "models": frozenset({"path", "lock"}),
    "runtime": frozenset({"python", "timeout_s"}),
    "reading2": frozenset({"enabled"}),
    "orientation": frozenset({"pre_orient"}),
    "marks": frozenset({"enabled"}),
    "retain": frozenset({"rasters"}),
}

_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class OptionsError(ValueError):
    """A configuration outside S1's §2.3 table: refused before anything runs."""


def _section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = config.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise OptionsError(f"{name}: expected an object, got {type(value).__name__}")
    return value


def _check_keys(config: Mapping[str, Any]) -> None:
    for key, value in config.items():
        if key not in CONFIG_KEYS:
            raise OptionsError(f"unknown configuration key {key!r}")
        allowed = CONFIG_KEYS[key]
        if allowed is not None and isinstance(value, Mapping):
            extra = sorted(set(value) - allowed)
            if extra:
                raise OptionsError(f"unknown configuration key(s) under {key!r}: {extra}")


def _int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise OptionsError(f"{name}: expected an int >= {minimum}, got {value!r}")
    return value


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise OptionsError(f"{name}: expected a bool, got {value!r}")
    return value


def _one_of(value: Any, name: str, allowed: Sequence[Any]) -> Any:
    if value not in allowed:
        raise OptionsError(f"{name}: expected one of {list(allowed)}, got {value!r}")
    return value


def _langs(value: Any) -> list[str]:
    if value is None:
        raise OptionsError("ocr.langs is required and has no default (Docling's names "
                           "languages not installed here)")
    if not isinstance(value, (list, tuple)) or not value:
        raise OptionsError(f"ocr.langs: expected a non-empty list, got {value!r}")
    langs = list(value)
    for lang in langs:
        if not isinstance(lang, str) or not re.fullmatch(r"[A-Za-z0-9_]+", lang):
            raise OptionsError(f"ocr.langs: not a Tesseract language name: {lang!r}")
    if len(set(langs)) != len(langs):
        raise OptionsError(f"ocr.langs: repeated language in {langs}")
    return langs  # configured order kept: a change of order is a change of options


def _lock(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)) or not value:
        raise OptionsError("models.lock: expected a non-empty list")
    out: dict[str, dict[str, Any]] = {}
    for entry in value:
        if not isinstance(entry, Mapping) or set(entry) != {"repo_id", "commit", "files"}:
            raise OptionsError(f"models.lock: each entry is {{repo_id, commit, files}}, got {entry!r}")
        repo_id, commit, files = entry["repo_id"], entry["commit"], entry["files"]
        if not isinstance(repo_id, str) or repo_id.count("/") != 1:
            raise OptionsError(f"models.lock: not a repository id: {repo_id!r}")
        if repo_id in out:
            raise OptionsError(f"models.lock: {repo_id} appears twice")
        if not isinstance(commit, str) or not _HEX40.fullmatch(commit):
            raise OptionsError(f"models.lock: {repo_id}: a commit is 40 hex digits, never a "
                               f"branch or tag, got {commit!r}")
        if not isinstance(files, Mapping) or not files:
            raise OptionsError(f"models.lock: {repo_id}: files must name at least one file")
        for name, digest in files.items():
            if not isinstance(name, str) or not name or name.startswith("/") or ".." in name.split("/"):
                raise OptionsError(f"models.lock: {repo_id}: not a relative file name: {name!r}")
            if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
                raise OptionsError(f"models.lock: {repo_id}/{name}: not a sha256: {digest!r}")
        out[repo_id] = {"repo_id": repo_id, "commit": commit, "files": dict(sorted(files.items()))}
    return [out[k] for k in sorted(out)]  # a set of repositories: sorted by repo_id (E3)


def resolve_options(config: Mapping[str, Any]) -> dict[str, Any]:
    """The hashed options of ``config``: nested, every key present, defaults filled (E3).

    Raises ``OptionsError`` on any key or value outside S1's §2.3 table.
    """
    from ragix_kernels.perceive import lock as model_lock

    _check_keys(config)
    ocr, table, pages = _section(config, "ocr"), _section(config, "table"), _section(config, "pages")
    models, reading2, marks = _section(config, "models"), _section(config, "reading2"), _section(config, "marks")
    orientation = _section(config, "orientation")

    psm = ocr.get("psm")
    if psm is not None:
        psm = _int(psm, "ocr.psm", 0)
        if psm > 13:
            raise OptionsError(f"ocr.psm: Tesseract's modes are 0-13, got {psm}")
    scale = ocr.get("scale", 3.0)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise OptionsError(f"ocr.scale: expected a positive number, got {scale!r}")
    first = _int(pages.get("first", 1), "pages.first", 1)
    last = pages.get("last")
    if last is not None and _int(last, "pages.last", first) < first:
        raise OptionsError("pages.last precedes pages.first")
    table_mode = _one_of(table.get("mode", "accurate"), "table.mode", TABLE_MODES)
    reading2_enabled = _bool(reading2.get("enabled", True), "reading2.enabled")
    pre_orient = _bool(orientation.get("pre_orient", True), "orientation.pre_orient")
    if pre_orient and not reading2_enabled:  # GC41 (10) Q2: the word-order check reads reading2/1
        raise OptionsError("orientation.pre_orient needs reading2.enabled: set pre_orient false, or enable reading2")
    lock = _lock(models.get("lock", model_lock.DEFAULT_LOCK))
    model_lock.require_table_weights(lock, table_mode)

    return {
        "device": _one_of(config.get("device", "cpu"), "device", DEVICES),
        "threads": _int(config.get("threads", 4), "threads", 1),
        "marks": {"enabled": _bool(marks.get("enabled", True), "marks.enabled")},
        "models": {"lock": lock},
        "ocr": {
            "engine": _one_of(ocr.get("engine", OCR_ENGINE), "ocr.engine", (OCR_ENGINE,)),
            "langs": _langs(ocr.get("langs")),
            "mode": _one_of(ocr.get("mode", OCR_MODE), "ocr.mode", (OCR_MODE,)),  # GC13
            "psm": psm,
            "replace_broken_text_layer": _one_of(ocr.get("replace_broken_text_layer", False),
                                                 "ocr.replace_broken_text_layer", (False,)),  # GC13
            "scale": float(scale),
        },
        "orientation": {"argv_sha256": argv_sha256(ORIENTATION_ARGV), "pre_orient": pre_orient},
        "pages": {"first": first, "last": last},
        "reading2": {"argv_sha256": argv_sha256(READING2_ARGV), "enabled": reading2_enabled},
        "table": {"mode": table_mode},
    }


def options_sha256(options: Mapping[str, Any]) -> str:
    return sha256_hex(canonical_json(options))


def runtime_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """The configuration that never enters a hash: paths, the interpreter, the timeout.

    ``source_path`` is ``None`` when perception was never configured (the kernel's no-op,
    P-S1.3). ``python`` ``None`` means the kernel's own interpreter.
    """
    _check_keys(config)
    source, models = _section(config, "source"), _section(config, "models")
    runtime, retain, ocr = _section(config, "runtime"), _section(config, "retain"), _section(config, "ocr")
    glob, cmd = source.get("glob", "*.pdf"), ocr.get("tesseract_cmd", "tesseract")
    if not isinstance(glob, str) or not glob:
        raise OptionsError(f"source.glob: expected a pattern, got {glob!r}")
    if not isinstance(cmd, str) or not cmd:
        raise OptionsError(f"ocr.tesseract_cmd: expected a command, got {cmd!r}")
    python = runtime.get("python")
    if python is not None and (not isinstance(python, str) or not python):
        raise OptionsError(f"runtime.python: expected a path, got {python!r}")
    return {
        "source_path": source.get("path"),
        "source_glob": glob,
        "models_path": models.get("path"),
        "python": python,
        "timeout_s": _int(runtime.get("timeout_s", 600), "runtime.timeout_s", 1),
        "retain_rasters": _bool(retain.get("rasters", False), "retain.rasters"),
        "tesseract_cmd": cmd,
    }


# ------------------------------------------------------------------ page facts (§3.3, GC7)

def osd_block(calls: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """A page's ``osd`` from its per-region calls, in call order.

    ``osd_rotation``: the angle shared by every successful region; ``null`` when none succeeded
    or they disagree. ``osd_resolved`` = regions >= 1, every region ok, all angles equal (GC7:
    a page without regions is not resolved).
    """
    entries = []
    for call in calls:
        status = _one_of(call.get("status"), "osd call status", OSD_CALL_STATUSES)
        entry = {"region": int(call["region"]), "box": [float(v) for v in call["box"]],
                 "image_px": [int(v) for v in call["image_px"]], "status": status}
        if status == "ok":
            entry["content_rotation"] = _one_of(call.get("content_rotation"), "content_rotation",
                                                (0, 90, 180, 270))
            entry["confidence"] = strict(call.get("confidence"))
        entries.append(entry)
    ok = [e for e in entries if e["status"] == "ok"]
    angles: dict[str, int] = {}
    for e in ok:
        angles[str(e["content_rotation"])] = angles.get(str(e["content_rotation"]), 0) + 1
    shared = ok[0]["content_rotation"] if len(angles) == 1 else None
    return {"regions": len(entries), "ok": len(ok), "failed": len(entries) - len(ok),
            "angles": angles, "osd_rotation": shared,
            "osd_resolved": bool(entries) and len(ok) == len(entries) and shared is not None,
            "region_frame": dict(OSD_REGION_FRAME), "calls": entries}


def orientation_agreement(osd: Mapping[str, Any], orientation: Mapping[str, Any]) -> dict[str, Any]:
    """Each region against the page reading ``orientation/1``; recorded, never corrected.

    With regions >= 1 (FREEZE_S1 :86): ``unresolved`` if any region failed, the angles are mixed
    or ``orientation/1`` is not ``ok``; else ``agree`` iff every region agrees; else ``disagree``.
    With no region, ``page`` is ``null`` whatever ``orientation/1``'s status (GC7).
    """
    agree, disagree, unresolved = [], [], []
    page_rotation = orientation.get("content_rotation") if orientation.get("status") == "ok" else None
    for call in osd["calls"]:
        if call["status"] != "ok":
            unresolved.append(call["region"])
        elif page_rotation is not None and call["content_rotation"] == page_rotation:
            agree.append(call["region"])
        else:
            disagree.append(call["region"])
    if not osd["calls"]:
        page = None
    elif unresolved or len(osd["angles"]) > 1 or orientation.get("status") != "ok":
        page = "unresolved"
    elif disagree:
        page = "disagree"
    else:
        page = "agree"
    return {"page": page, "agree": agree, "disagree": disagree, "unresolved": unresolved}


def events(pages: Sequence[Mapping[str, Any]],
           reading2_pages: Sequence[Mapping[str, Any]] | None = None) -> dict[str, int]:
    """The five events, each a sum over page facts (GC5); 0 for a reading that did not run."""
    def osd_failed(p: Mapping[str, Any]) -> int:
        return int((p.get("osd") or {}).get("failed", 0))

    return {
        "orientation-unresolved": sum(osd_failed(p) for p in pages),
        "ocr-region-failed": sum(int(p.get("ocr_region_failed", 0)) for p in pages),
        "page-not-perceived": sum(1 for p in pages if p.get("status") == "not-perceived"),
        "reading2-page-refused": sum(1 for p in reading2_pages or ()
                                     if p.get("status") in ("refused", "failed")),
        "orientation-refused": sum(1 for p in pages
                                   if (p.get("orientation") or {}).get("status") in ("refused", "failed")),
    }


# ------------------------------------------------------------------ artefacts and refusals

_ABS_PATH = re.compile(r"(?<![\w.])(?:[A-Za-z]:\\|~/|/)(?:[^\s'\"():,;]+)")


def redact(text: str, known: Iterable[str] = ()) -> str:
    """``text`` with every given path, and anything shaped like an absolute path, replaced by
    ``<path>``: details and errors never carry a path into a manifest (F9, §3.4)."""
    for item in sorted((k for k in known if k), key=len, reverse=True):
        text = text.replace(item, "<path>")
    return _ABS_PATH.sub("<path>", text)


def artefact_entry(role: str, status: str, *, sha256: str | None = None, size: int | None = None,
                   reason: str | None = None, detail: str | None = None,
                   raster: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One ``artefacts[]`` entry (F9): ``written`` carries ``sha256`` and ``bytes`` (and the role's
    schema, E3); ``failed`` and ``not-run`` carry a closed ``reason`` and an optional ``detail``.

    A retained raster also carries ``raster_role``, ``page`` and ``pixel_sha256`` beside its file
    name (FREEZE_S1 §1), given as ``raster``.
    """
    _one_of(role, "artefact role", ARTEFACT_ROLES)
    if (raster is not None) != (role == "raster" and status == "written"):
        raise ValueError("raster facts are given for a written raster, and only for one")
    if status == "written":
        if sha256 is None or not _HEX64.fullmatch(sha256) or size is None or size < 0:
            raise ValueError(f"{role}: a written artefact needs sha256 and bytes")
        if reason is not None or detail is not None:
            raise ValueError(f"{role}: a written artefact has no reason")
        entry: dict[str, Any] = {"role": role, "status": status, "sha256": sha256, "bytes": int(size)}
        if role in ARTEFACT_SCHEMAS:
            entry["schema"] = ARTEFACT_SCHEMAS[role]
        if raster is not None:
            if set(raster) != {"raster_role", "page", "pixel_sha256"}:
                raise ValueError(f"raster facts are raster_role, page, pixel_sha256; got {sorted(raster)}")
            _one_of(raster["raster_role"], "raster_role", RASTER_ROLES)
            if not _HEX64.fullmatch(str(raster["pixel_sha256"])):
                raise ValueError("pixel_sha256: not a sha256")
            entry.update(raster_role=raster["raster_role"], page=int(raster["page"]),
                         pixel_sha256=raster["pixel_sha256"])
        return entry
    if status not in ARTEFACT_REASONS:
        raise ValueError(f"{role}: artefact status {status!r} is not one of written, failed, not-run")
    _one_of(reason, f"{role} {status} reason", ARTEFACT_REASONS[status])
    if sha256 is not None or size is not None:
        raise ValueError(f"{role}: only a written artefact has sha256 and bytes")
    entry = {"role": role, "status": status, "reason": reason}
    if detail is not None:
        entry["detail"] = redact(detail)
    return entry


def refusal(reason: str, /, **signals: Any) -> dict[str, Any]:
    """A document refusal ``{reason, signals}``, checked against the closed set (§3.4).

    ``reason`` is positional-only: ``perception-unavailable`` has a signal of that name.
    """
    if reason not in REFUSALS:
        raise ValueError(f"refusal reason {reason!r} is not in the closed set")
    required, optional = REFUSALS[reason]
    keys = set(signals)
    if not required <= keys or not keys <= required | optional:
        raise ValueError(f"{reason}: signals {sorted(keys)} do not match "
                         f"{sorted(required)} + optional {sorted(optional)}")
    if reason == "perception-unavailable":
        _one_of(signals["component"], "perception-unavailable component", UNAVAILABLE_COMPONENTS)
        if len(keys & {"missing", "reason"}) != 1:
            raise ValueError("perception-unavailable: exactly one of missing, reason")
    if reason == "perception-failed":
        _one_of(signals["status"], "perception-failed status", FAILED_STATUSES)
    for key in ("detail", "errors"):
        if key in signals:
            value = signals[key]
            signals[key] = ([redact(str(v)) for v in value] if isinstance(value, (list, tuple))
                            else redact(str(value)))
    return {"reason": reason, "signals": dict(sorted(signals.items()))}


# ``perception-failed``: stable tokens in the core, free text in ``run.errors_raw`` (GC33, review N44 a).
# Each returns the refusal and the raw lines; ``run_section`` redacts the lines.

#: The last stderr line of a Python process that ended on an exception: "Name: message".
_EXCEPTION_LINE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*): ")


def failed_exception(error: BaseException) -> tuple[dict[str, Any], list[str]]:
    """The library raised: its class in the core; "Class: message" in ``run``."""
    name = type(error).__name__
    return refusal("perception-failed", status="exception", errors=[name]), [f"{name}: {error}"]


def failed_docling(status: str, messages: Iterable[Any]) -> tuple[dict[str, Any], list[str]]:
    """Docling refused the conversion: its status in the core, its messages in ``run``.

    A status outside :data:`DOCLING_FAILED_STATUSES` is a malformed reply: ``invalid-output``, with
    the raw value in ``run`` (GC33, review N44 b).
    """
    lines = [str(m) for m in messages]
    if status in DOCLING_FAILED_STATUSES:
        return refusal("perception-failed", status=status, errors=[]), lines
    return (refusal("perception-failed", status="invalid-output", errors=[DOCLING_STATUS_OUTSIDE]),
            [f"docling status: {status}", *lines])


def failed_runner_exit(code: int | None, last_lines: Sequence[str]) -> tuple[dict[str, Any], list[str]]:
    """The runner ended without its reply: "exit <code>" in the core, and the exception's class when
    the last stderr line reads "Name: message"; the line itself in ``run``."""
    errors = [f"exit {code}"]
    if last_lines:
        match = _EXCEPTION_LINE.match(last_lines[-1])
        if match:
            errors.append(match.group(1))
    return refusal("perception-failed", status="runner-exit", errors=errors), list(last_lines)


# ------------------------------------------------------------------ the manifest

CORE_KEYS = ("schema", "kernel", "source", "engine", "components", "models", "model_files", "ocr",
             "options", "options_sha256", "threads", "device", "status", "refusal", "pre_oriented", "artefacts",
             "pages", "events")
RUN_KEYS = ("started_utc", "finished_utc", "timings_s", "peak_rss_kib", "loadavg_1min_at_start",
            "runner_exit", "private_dirs_after", "errors_raw")


def ocr_block(version: str | None, langs: Sequence[str], tessdata: Mapping[str, str]) -> dict[str, Any]:
    """The core's ``ocr``: engine, version, languages as a sorted set, traineddata hashes."""
    return {"engine": OCR_ENGINE, "version": version, "langs": sorted(langs),
            "tessdata": dict(sorted(tessdata.items()))}


def manifest_core(*, source: Mapping[str, Any], engine_version: str | None,
                  components: Sequence[str], models: Sequence[str],
                  model_files: Sequence[Mapping[str, Any]], ocr: Mapping[str, Any],
                  options: Mapping[str, Any], status: str, refusal_: Mapping[str, Any] | None,
                  artefacts: Sequence[Mapping[str, Any]], pages: Sequence[Mapping[str, Any]],
                  reading2_pages: Sequence[Mapping[str, Any]] | None = None,
                  pre_oriented: bool = False) -> dict[str, Any]:
    """The hashed core. A refused document has no artefacts, no pages and zero events (GC6).

    ``pre_oriented`` is true iff Docling read the pre-oriented copy, i.e. iff the ``preoriented``
    artefact is written (GC41 (10)).
    """
    _one_of(status, "document status", DOCUMENT_STATUSES)
    if (status == "refused") != (refusal_ is not None):
        raise ValueError("a refusal is given iff the status is refused")
    if status == "refused" and (artefacts or pages):
        raise ValueError("a refused document keeps no artefact and no page (GC6)")
    if status != "refused":
        written = {a["role"] for a in artefacts if a["status"] == "written"}
        if not {"docling", "confidence"} <= written:
            raise ValueError("docling and confidence are written unless the document is refused")
    if bool(pre_oriented) != ("preoriented" in {a["role"] for a in artefacts if a["status"] == "written"}):
        raise ValueError("pre_oriented is true iff the preoriented copy is written")
    source = dict(source)
    if set(source) != {"sha256", "bytes", "input_format", "pages_in_file"}:
        raise ValueError(f"source: expected sha256, bytes, input_format, pages_in_file; got {sorted(source)}")
    return {
        "schema": SCHEMA,
        "kernel": {"name": KERNEL_NAME, "version": KERNEL_VERSION},
        "source": source,
        "engine": {"name": "docling", "version": engine_version},
        "components": sorted(components),
        "models": sorted(models),
        "model_files": sorted((dict(m) for m in model_files), key=lambda m: (m["repo_id"], m["file"])),
        "ocr": dict(ocr),
        "options": dict(options),
        "options_sha256": options_sha256(options),
        "threads": options["threads"],
        "device": options["device"],
        "status": status,
        "refusal": dict(refusal_) if refusal_ is not None else None,
        "pre_oriented": bool(pre_oriented),
        "artefacts": [dict(a) for a in artefacts],
        "pages": [dict(p) for p in pages],
        "events": events(pages, reading2_pages) if status != "refused" else dict.fromkeys(EVENT_NAMES, 0),
    }


def run_section(*, started_utc: str, finished_utc: str, timings_s: Mapping[str, float],
                peak_rss_kib: int | None, loadavg_1min_at_start: float | None,
                runner_exit: int | None, private_dirs_after: Iterable[str],
                errors_raw: Iterable[str] = ()) -> dict[str, Any]:
    """``run``: outside every hash, in every manifest (GC4).

    ``errors_raw``: a refusal's free-text lines, in order, each redacted and cut to 300 characters;
    the core's ``errors`` keeps stable tokens only (GC33, review N44 a). Empty for a kept document.
    """
    return {"started_utc": started_utc, "finished_utc": finished_utc,
            "timings_s": strict(dict(timings_s)), "peak_rss_kib": peak_rss_kib,
            "loadavg_1min_at_start": strict(loadavg_1min_at_start), "runner_exit": runner_exit,
            "private_dirs_after": sorted(private_dirs_after),
            "errors_raw": [redact(str(line))[:300] for line in errors_raw]}


def manifest_bytes(core: Mapping[str, Any], run: Mapping[str, Any]) -> bytes:
    """The manifest file: the core and ``run``, in canonical form."""
    if "run" in core:
        raise ValueError("the core holds no run section")
    return canonical_json({**core, "run": dict(run)}).encode("utf-8")


def core_of(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in manifest.items() if k != "run"}


def core_bytes(manifest: Mapping[str, Any]) -> bytes:
    """What two runs must reproduce byte for byte (P-S1.9)."""
    return canonical_json(core_of(manifest)).encode("utf-8")


def manifest_name(source_sha256: str, options_sha: str) -> str:
    """``manifests/<source_sha256>.<options_sha256>.json``, relative to ``assets/perception/``."""
    for value in (source_sha256, options_sha):
        if not _HEX64.fullmatch(value):
            raise ValueError(f"not a sha256: {value!r}")
    return f"manifests/{source_sha256}.{options_sha}.json"


# ------------------------------------------------------------------ the runner protocol

#: The kernel and the runner share this module, never each other (the runner is not imported).
RUNNER_PROTOCOL = "perceive-runner/1"
REPLY_PREFIX = "PERCEIVE-REPLY "
REPLY_KEYS = ("source_sha256", "core", "files", "run")


def runner_request(*, options: Mapping[str, Any], models_path: str, private_root: str,
                   documents: Sequence[Mapping[str, str]], tesseract_cmd: str = "tesseract",
                   retain_rasters: bool = False) -> dict[str, Any]:
    """The runner's stdin: documents are ``{source_sha256, path, out_dir}``."""
    for document in documents:
        if set(document) != {"source_sha256", "path", "out_dir"}:
            raise ValueError(f"a document is source_sha256, path, out_dir; got {sorted(document)}")
    return {"protocol": RUNNER_PROTOCOL, "options": dict(options), "models_path": str(models_path),
            "private_root": str(private_root), "tesseract_cmd": tesseract_cmd,
            "retain_rasters": bool(retain_rasters), "documents": [dict(d) for d in documents]}


def runner_replies(stdout: str) -> list[dict[str, Any]]:
    """The reply lines of the runner's stdout, in order; anything else on stdout is ignored."""
    replies = []
    for line in stdout.splitlines():
        if line.startswith(REPLY_PREFIX):
            reply = json.loads(line[len(REPLY_PREFIX):])
            if set(reply) != set(REPLY_KEYS):
                raise ValueError(f"a reply is {list(REPLY_KEYS)}; got {sorted(reply)}")
            replies.append(reply)
    return replies

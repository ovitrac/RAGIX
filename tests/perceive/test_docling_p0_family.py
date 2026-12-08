"""
Gate P0 — the perceive family exists, is discovered, costs nothing unconfigured, and imports nothing heavy.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

S1 draft §2.1-§2.2, §4.5-§4.6; FREEZE_S1 §1, §3. P-S1.1 (the family's registration is exact and
foreign pins are untouched), P-S1.2 (no torch, Docling or OpenCV in the kernel process), P-S1.3
(not-configured is a cheap no-op), GC25 c (a configuration error propagates), and the `scan`
extra against `requirements-scan.txt`. No scan environment needed.
"""

from __future__ import annotations

import importlib
import json
import pkgutil
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

from ragix_kernels.base import Kernel, KernelInput  # noqa: E402
from ragix_kernels.perceive import manifest as M  # noqa: E402
from ragix_kernels.perceive.kernels import perceive_docling as K  # noqa: E402
from ragix_kernels.perceive.kernels.perceive_docling import PerceiveDoclingKernel  # noqa: E402

#: Every Kernel subclass this family defines, by the module that defines it. Pinned, and amended
#: deliberately at each addition, as saqqara's K0.3 and tender's T0.1 do.
DECLARED_KERNELS = ["ragix_kernels.perceive.kernels.perceive_docling.PerceiveDoclingKernel"]

HEAVY = ("torch", "docling", "docling_core", "docling_parse", "cv2", "transformers")


# ------------------------------------------------- P0.1 the family is discovered (P-S1.1)

def test_p0_1_the_package_defines_exactly_the_declared_kernels():
    """Falsified by: a Kernel under `ragix_kernels.perceive` that no line declares."""
    package = importlib.import_module("ragix_kernels.perceive")
    found = []
    for _, module_name, _ in pkgutil.walk_packages([str(Path(package.__file__).parent)],
                                                   prefix="ragix_kernels.perceive."):
        module = importlib.import_module(module_name)
        for attr in vars(module).values():
            if isinstance(attr, type) and issubclass(attr, Kernel) and attr is not Kernel:
                if attr.__module__ == module_name:
                    found.append(f"{module_name}.{attr.__name__}")
    assert sorted(found) == sorted(DECLARED_KERNELS), found
    assert package.__doc__, "the family package must document itself"


def test_p0_1_the_kernel_declares_its_place():
    assert PerceiveDoclingKernel.name == "perceive_docling" == M.KERNEL_NAME
    assert PerceiveDoclingKernel.version == "1.0.0" == M.KERNEL_VERSION, "it enters the manifest core"
    assert PerceiveDoclingKernel.category == "perceive"
    assert PerceiveDoclingKernel.stage == 1
    assert PerceiveDoclingKernel.requires == []
    assert PerceiveDoclingKernel.provides == ["perception"]


def test_p0_1_the_registry_holds_the_family_class_itself():
    """A second class under a registered name is kept out with a warning only (registry.py:125-132),
    so the class registered is asserted, not merely the name."""
    from ragix_kernels.registry import KernelRegistry

    KernelRegistry.discover()
    assert KernelRegistry.get("perceive_docling") is PerceiveDoclingKernel


def test_p0_1_foreign_pinned_lists_are_untouched_by_this_family():
    """T0.7's twin: saqqara's and tender's declared kernels do not move because perceive exists.

    The literals are the point: comparing a module against itself would pass whatever it holds.
    """
    sys.path.insert(0, str(ROOT / "tests" / "saqqara"))
    sys.path.insert(0, str(ROOT / "tests" / "tender"))
    import test_k0_spec as saqqara_spec
    import test_t0_family as tender_family

    assert saqqara_spec.DECLARED_KERNELS == [
        "ragix_kernels.saqqara.kernels.explorer.CensusKernel",
        "ragix_kernels.saqqara.kernels.explorer.ProfileKernel",
        "ragix_kernels.saqqara.kernels.explorer.ReadKernel",
        "ragix_kernels.saqqara.kernels.explorer.ReportKernel",
        "ragix_kernels.saqqara.kernels.saqqara_index.SaqqaraIndexKernel",
        "ragix_kernels.saqqara.kernels.saqqara_run.SaqqaraKernel",
    ]
    assert tender_family.DECLARED_KERNELS == ["ragix_kernels.tender.kernels.tender_probe.TenderProbeKernel"]


# ------------------------------------------------- P0.2 nothing heavy in the kernel process (P-S1.2)

def test_p0_2_a_kernel_run_loads_no_torch_docling_or_opencv(tmp_path):
    """A fresh interpreter imports the kernel and runs it to the runner and back.

    The runner is the real one under this interpreter, with an empty models directory: it refuses
    every document, whatever this environment holds, and the kernel writes the manifest. Falsified
    by: any of torch, Docling or OpenCV in the kernel's own `sys.modules` afterwards.
    """
    source = tmp_path / "src"
    source.mkdir()
    (source / "a.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (tmp_path / "models").mkdir()
    config = {"source": {"path": str(source)}, "models": {"path": str(tmp_path / "models")},
              "ocr": {"langs": ["eng"]}, "runtime": {"python": sys.executable, "timeout_s": 300}}
    script = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from pathlib import Path\n"
        "from ragix_kernels.base import KernelInput\n"
        "from ragix_kernels.perceive.kernels.perceive_docling import PerceiveDoclingKernel\n"
        f"out = PerceiveDoclingKernel().run(KernelInput(workspace=Path({str(tmp_path / 'ws')!r}), "
        f"config=json.loads({json.dumps(config)!r})))\n"
        f"heavy = sorted({{m.split('.')[0] for m in sys.modules}} & set({HEAVY!r}))\n"
        "print(json.dumps({'success': out.success, 'documents': out.data.get('documents'), 'heavy': heavy}))\n"
    )
    (tmp_path / "ws").mkdir()
    done = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["success"], result
    assert [d["status"] for d in result["documents"]] == ["refused"], result
    assert result["heavy"] == [], f"the kernel process imported {result['heavy']}"


# ------------------------------------------------- P0.3 not configured costs nothing (P-S1.3)

@pytest.mark.parametrize("config", [{}, {"source": {}}, {"source": {"path": ""}},
                                    {"ocr": {"langs": ["eng"]}, "models": {"path": "/nowhere"}}])
def test_p0_3_without_a_source_the_kernel_spawns_nothing_and_writes_nothing(tmp_path, monkeypatch, config):
    def refuse(*args, **kwargs):
        raise AssertionError("a process was started")

    monkeypatch.setattr(K.subprocess, "Popen", refuse)
    out = PerceiveDoclingKernel().run(KernelInput(workspace=tmp_path, config=config))
    assert out.success, out.errors
    assert out.data == {"status": "not-configured"}
    assert not (tmp_path / "assets").exists()
    assert not (tmp_path / K.WORK).exists()
    assert "not configured" in out.summary


# ------------------------------------------------- P0.4 a configuration error propagates (GC25 c)

@pytest.mark.parametrize("config, named", [
    ({"source": {"path": "x"}, "ocr": {"langs": ["eng"]}, "colour": True}, "colour"),
    ({"source": {"path": "x"}, "ocr": {"langs": ["eng"], "dpi": 300}}, "dpi"),
    ({"source": {"path": "x"}}, "ocr.langs"),
    ({"source": {"path": "x"}, "ocr": {"langs": ["eng"]}, "runtime": {"timeout_s": 0}}, "runtime.timeout_s"),
])
def test_p0_4_a_configuration_error_fails_the_run_with_no_manifest(tmp_path, monkeypatch, config, named):
    """Not `not-configured`, and no refused manifest either: the configuration is wrong, not the
    document (GC25 c). Falsified by: a manifest, or a process, for a configuration that names an
    unknown key or omits a required one."""
    def refuse(*args, **kwargs):
        raise AssertionError("a process was started")

    monkeypatch.setattr(K.subprocess, "Popen", refuse)
    out = PerceiveDoclingKernel().run(KernelInput(workspace=tmp_path, config=config))
    assert out.success is False
    assert out.data["error_type"] == "OptionsError" and named in out.data["error"], out.data
    assert not (tmp_path / "assets").exists()
    assert not (tmp_path / K.WORK).exists()


# ------------------------------------------------- P0.5 the extra and the requirements file agree (§4.5-§4.6)

PIN = re.compile(r"^([A-Za-z0-9_.\-]+)==(\S+) --hash=sha256:[0-9a-f]{64}$")


def _requirements() -> dict[str, str]:
    lines = (ROOT / "requirements-scan.txt").read_text(encoding="utf-8").splitlines()
    pins = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        if line.startswith("--"):
            assert line in ("--index-url https://pypi.org/simple",
                            "--extra-index-url https://download.pytorch.org/whl/cpu"), line
            continue
        match = PIN.match(line)
        assert match, f"not one pin with one hash: {line!r}"
        name = match.group(1).lower().replace("_", "-")
        assert name not in pins, f"pinned twice: {name}"
        pins[name] = match.group(2)
    return pins


def test_p0_5_every_file_of_the_scan_environment_is_pinned_with_its_hash():
    pins = _requirements()
    assert len(pins) == 73, "Appendix A's 73 files"
    assert pins["torch"] == "2.15.0+cpu" and pins["torchvision"].endswith("+cpu")
    for name, version in (("docling-slim", "2.150.1"), ("docling-core", "2.107.1"),
                          ("docling-parse", "7.26.0"), ("docling-ibm-models", "4.0.4"),
                          ("pillow", "13.0.0")):
        assert pins[name] == version, name


def test_p0_5_the_scan_extra_declares_the_requirements_files_versions():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    pins = _requirements()
    declared = {}
    for requirement in extras["scan"]:
        match = re.fullmatch(r"([A-Za-z0-9_.\-]+)(\[[^\]]*\])?==(\S+)", requirement)
        assert match, f"the extra pins exactly: {requirement!r}"
        declared[match.group(1).lower()] = match.group(3)
    assert declared == {"docling-slim": "2.150.1", "opencv-python-headless": "4.14.0.94", "pypdfium2": "5.15.2"}
    for name, version in declared.items():
        assert pins[name] == version, name
    assert "scan" not in extras["all"][0], "`all` must not pull the scan stack"

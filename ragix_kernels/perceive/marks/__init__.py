"""
perceive.marks — page marks and completeness (WP-SCAN lane S3): the marks/1 sidecar.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

This package imports the standard library only, as `perceive` requires: kernel discovery imports
every module under `ragix_kernels`. The detectors, which need OpenCV and numpy from the `scan`
extra, import them inside their functions.

- `schema`: canonical bytes, `options_sha256`, `mark_id`, the header, the validator and the
  fail-closed writer `dumps`.
- `options`: the declared defaults (options, limits, detector versions).
- `frontend`: the detectors' common front end (ink layers, page skew, axis deviation); OpenCV and
  numpy imported inside its functions. Import it as a module; it is not re-exported here.
- `frame`: the page frame's rotation fields, orientation/1's angle and the word-order check
  (GC41 (6)), from S1's `preorient.page_decision`, imported read-only. Import it as a module; it is
  not re-exported here, so importing this package adds nothing outside it.
"""

from ragix_kernels.perceive.marks.options import default_limits, default_options, detector_versions
from ragix_kernels.perceive.marks.schema import (
    SCHEMA,
    MarksSchemaError,
    canonical_bytes,
    document_status,
    dumps,
    header,
    mark_id,
    mark_order,
    options_sha256,
    quantise_pt,
    undecided_order,
    validate,
)

__all__ = [
    "SCHEMA",
    "MarksSchemaError",
    "canonical_bytes",
    "default_limits",
    "default_options",
    "detector_versions",
    "document_status",
    "dumps",
    "header",
    "mark_id",
    "mark_order",
    "options_sha256",
    "quantise_pt",
    "undecided_order",
    "validate",
]

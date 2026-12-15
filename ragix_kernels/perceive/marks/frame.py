"""
perceive.marks.frame — the page frame's rotation fields: orientation/1's angle and the word-order check.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-12

WP-SCAN S3 draft v0.7.2 §2 and §2.3; INTERFACES GC41 (6), a named amendment of FREEZE_S3 :11 and
:89 (v1.0.63), with v1.0.67's one definition for S1's manifest and marks/1, the import ruled at
v1.0.80 and N53 at v1.0.83.

`rotation_fields(orientation, reading2_page, options)` returns the six rotation keys of a marks/1
page `frame` and the page's `content-rotation-unresolved` refusal, or None:

- `word_order_rotation` and `word_order_check` are S1's, from `preorient.page_decision`, imported
  read-only so that marks/1 and S1's manifest share one definition by construction. It is called
  with `pre_orient=False`, and only those two fields are read: `turn` is S1's pre-orientation and is
  ignored here, and S1's option `pre_orient` never enters marks/1's options or `options_sha256`.
- `word_order_source` is "reading2/1".
- `content_rotation` is orientation/1's angle when its status is `ok`, its confidence is at least
  `orientation.min_conf`, and the guard does not withhold it; otherwise null. The guard
  (`orientation.word_order_guard`, default true) withholds it on a check of `disagree` only. With the
  guard off, the check is recorded and the angle kept. The check never gives an angle (C10).
- `content_rotation_conf` is orientation/1's confidence, verbatim, in every case.
- `content_rotation_source` is "orientation/1".

The refusal is listed when `content_rotation` is null, with signals that carry angles and a
confidence, never a coordinate. When orientation/1 is not `ok`, the signal is S1's status,
`orientation_status` (v0.7.2 §2.3). Otherwise the signals are `orientation_status`,
`orientation_rotation` and `orientation_conf`. When the guard withheld the angle, they also carry
`word_order_rotation`. The signals for a confidence below `min_conf` are S3's choice: v0.7.2 does
not list them, and `min_conf` 0.0 never withholds an angle.

Standard library only. Importing this module adds S1's `preorient`, `reading2`, `orientation` and
`manifest`, all standard library only. It is not imported by `ragix_kernels.perceive.marks`, whose
own import adds nothing outside the package.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

from ragix_kernels.perceive.marks.schema import CONTENT_ROTATION_SOURCE, ROTATION_UNRESOLVED, WORD_ORDER_SOURCE
from ragix_kernels.perceive.preorient import page_decision


def rotation_fields(orientation: Mapping[str, Any], reading2_page: Optional[Mapping[str, Any]],
                    options: Mapping[str, Any]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """The six rotation keys of a page `frame`, and the page's rotation refusal or None.

    `orientation` is S1's orientation/1 record for the page (`status`, `content_rotation`,
    `confidence`), as in the manifest's page entry. `reading2_page` is reading2/1's page entry
    (`status`, `words`), or None when reading2/1 did not run. `options` are marks/1's options:
    `orientation.min_conf` and `orientation.word_order_guard` are read.
    """
    opts = options["orientation"]
    min_conf, guard = opts["min_conf"], opts["word_order_guard"]
    if not isinstance(guard, bool):
        raise ValueError(f"orientation.word_order_guard must be a boolean, got {guard!r}")
    decision = page_decision(orientation, reading2_page, pre_orient=False)
    direction, check = decision["word_order_rotation"], decision["word_order_check"]  # `turn` ignored

    status = orientation.get("status")
    ok = status == "ok"
    angle = int(orientation["content_rotation"]) if ok else None
    conf = orientation.get("confidence")
    withheld = guard and check == "disagree"
    below = ok and conf is not None and conf < min_conf
    content = angle if ok and not below and not withheld else None

    fields = {"content_rotation": content, "content_rotation_conf": conf,
              "content_rotation_source": CONTENT_ROTATION_SOURCE,
              "word_order_rotation": direction, "word_order_source": WORD_ORDER_SOURCE,
              "word_order_check": check}
    if content is not None:
        return fields, None
    if not ok:
        signals: Dict[str, Any] = {"orientation_status": status}
    else:
        signals = {"orientation_status": status, "orientation_rotation": angle, "orientation_conf": conf}
        if withheld:
            signals["word_order_rotation"] = direction
    return fields, {"reason": ROTATION_UNRESOLVED, "signals": signals}

"""
saqqara.analyzers.contract — what an analyzer is, and how it is allowed to fail.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-08-27

Specified by K3 in SPEC.md.

An analyzer takes a tree and returns a tree plus a trace. Two rules shape everything below.

**Ordered hard rules, never a blended score.** Recognition applies declared rules in a declared
order, and the trace names every signal it looked at. A single number standing in for several
kinds of evidence is convenient and it hides exactly the disagreements worth seeing: a layout that
two rules read differently is interesting, and a weighted average of the two is not.

**Abstention is an object.** When the evidence does not decide, the analyzer says so, in a word
drawn from a closed list, and the abstention travels onward attached to the thing it is about. It
is never a default value, never a silent fallback to a simpler answer, and never absence. The
reason vocabulary is frozen precisely so that "I could not tell" cannot quietly become "there was
nothing there".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from ..model import Tree

__all__ = [
    "ABSTENTION_REASONS",
    "CAPTION_ABSTENTIONS",
    "Abstention",
    "Analyzer",
    "AnalyzerResult",
    "ABSTENTION_KEYS",
    "ABSTENTION_SOURCES",
    "AbstentionSource",
    "TREE_ABSTENTION_SOURCES",
    "tree_abstention_records",
    "TYPING_REASONS",
    "abstention_records",
    "reports_abstention",
    "count_reported",
]

#: Why a header band could not be read. Closed: a reason outside this list is a bug,
#: not a new case, and the gate refuses it.
ABSTENTION_REASONS = (
    "no-populated-region",
    "no-body-rows",
    "uniform-block",
    "band-too-deep",
    "non-laminar-band-merges",
    "no-column-evidence-within-cap",
)

#: Why a block could not be typed. Closed for the same reason.
TYPING_REASONS = (
    "single-column-with-header-evidence",
    "no-value-evidence",
)

#: Why a figure could not be given a caption. Closed for the same reason: a
#: reason outside this list is a bug, not a new case.
#:
#: `candidate-already-bound` is the one that is easy to leave out, and it is the
#: one that matters most: a figure whose only candidate went to a nearer figure
#: has NOT been examined and found wanting, and reporting it as though no line
#: was ever near would lose the competition that actually decided it.
CAPTION_ABSTENTIONS = (
    "ambiguous-candidates",
    "no-candidate-within-gap",
    "candidate-already-bound",
)


@dataclass(frozen=True)
class Abstention:
    """A decision not to decide, carried by the object it is about."""

    reason: str
    signals: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.reason not in ABSTENTION_REASONS + TYPING_REASONS + CAPTION_ABSTENTIONS:
            raise ValueError(
                f"abstention reason {self.reason!r} is outside the frozen vocabulary"
            )

    def to_dict(self) -> dict[str, Any]:
        return {"reason": self.reason, "signals": dict(self.signals)}


@dataclass
class AnalyzerResult:
    """A tree, and the decomposed account of how it was reached."""

    tree: Tree
    trace: dict[str, Any]


class Analyzer:
    """One recognition step. Composable, and testable on its own.

    **Options are declared, given at construction, and recorded.** `run(tree)` is
    unchanged: an analyzer is still a function of a tree, and what it was
    configured with is fixed before it runs. Before this, a rule like the header
    band's depth cap was a module constant with no way for a run to state it and
    no way for a reader to know what a run used — the number could be found only by
    reading the source of the version that produced the tree.

    `DEFAULTS` sits beside the analyzer that reads it, so the value and the code
    that uses it are read together. An option the analyzer does not declare is a
    **refusal, not a hint**: a mistyped key that silently does nothing is the
    defect this package has met three times in one day.
    """

    name: str = ""
    version: str = "0.0.0"

    #: Declared options and their defaults. Empty means the analyzer takes none.
    DEFAULTS: dict[str, Any] = {}

    def __init__(self, options: Optional[dict[str, Any]] = None) -> None:
        unknown = sorted(set(options or {}) - set(self.DEFAULTS))
        if unknown:
            raise ValueError(
                f"{self.name or type(self).__name__} does not take {unknown}; "
                f"it declares {sorted(self.DEFAULTS) or 'no options'}"
            )
        self.options = {**self.DEFAULTS, **(options or {})}

    def traced(self, trace: dict[str, Any]) -> dict[str, Any]:
        """The trace with the options this analyzer actually ran with.

        Defaults included, never only what a manifest overrode: a run that does not
        say what it ran with cannot be compared with another run.
        """
        return {**trace, "options": dict(self.options)}

    def run(self, tree: Tree) -> AnalyzerResult:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<Analyzer {self.name}@{self.version}>"


# --------------------------------------------------------------- counting them

#: The shapes an analyzer may report a count in. Closed, and the reason it is a
#: list rather than a convention is measured: `saqqara_run.summarize` cast every
#: one of them with `int(...)`, which is right for two of the four and raises for
#: a third — silently, until a document actually abstains.
REPORT_SHAPES = "None, an int, a list of records, a histogram of reason -> count, or one record"


def count_reported(value: Any) -> int:
    """How many things a trace field reports, whatever shape its producer chose.

    An analyzer reports what did not decide in the shape that suits what it saw,
    and four shapes are in use across this package — all of them legitimate, none
    of them interchangeable with the others:

    ================  ==========================================  ==============
    shape             producer                                    counts as
    ================  ==========================================  ==============
    ``None``          `format_headings`, nothing to report        0
    ``int``           `header_bands`, a running tally             itself
    ``list``          `grid_tables`, one record per table         its length
    ``dict[str,int]`` `caption_binding`, reason -> how many       the sum
    ``{}``            `caption_binding` with nothing to report    0
    ``dict``          `format_headings`, one abstention record    1
    ================  ==========================================  ==============

    A histogram and a single record are both mappings, so they are told apart by
    what they hold rather than by who wrote them: every value an int means the
    mapping counts things; anything else means the mapping *is* the thing.

    Two of those producers are in `PIPELINE` and two are run apart from it, so a
    run's traces carry the int and the list today. The counter takes all four
    because which analyzers the pipeline runs is a decision that has changed
    before, and a counter that only handles the current membership fails on the
    edit that changes it rather than in the gate.

    **Anything else raises**, with the type named. A fifth shape is a decision
    about how abstention is reported, and it is registered here in the same edit
    as the producer that introduces it — the alternative is a count that quietly
    means something else, which is the failure this function exists to end rather
    than to move somewhere quieter.
    """
    if value is None:
        return 0
    if isinstance(value, bool):
        # bool is an int in Python and would count as 1. Nothing reports a count
        # as a flag today, and a flag is not a count, so refuse rather than agree.
        raise TypeError(f"a report is a count, not a flag: got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, (list, tuple)):
        return len(value)
    if isinstance(value, dict):
        if not value:
            # `caption_binding` starts its histogram empty and a document that
            # binds every caption leaves it that way. An empty mapping reports
            # nothing; counting it as one record would put an abstention into
            # every document that had none.
            return 0
        values = list(value.values())
        if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            return sum(values)
        return 1
    raise TypeError(
        f"a trace reported a count as {type(value).__name__}; the declared shapes "
        f"are {REPORT_SHAPES}"
    )


# ------------------------------------------------------- the abstention register


@dataclass(frozen=True)
class AbstentionSource:
    """Where one analyzer keeps its abstentions, and how one of its records reads.

    Declared per analyzer, in one place. The alternative — a register that
    searches traces for likely key names — loses an analyzer silently the day it
    renames one, which is the failure mode this whole register exists to end.
    """

    #: trace key holding the records (or, for `caption_binding`, the histogram)
    records: str
    #: record key naming the reason; None where the shape carries reasons as keys
    reason: str | None = None
    #: record keys that address the thing abstained on; empty = document-level
    locator: tuple[str, ...] = ()
    #: trace key holding the count when the producer keeps it apart from its records
    tally: str | None = None
    #: record key holding the signals, where the producer nests them under one;
    #: None means everything the record holds beside reason and locator IS the signals
    signals: str | None = None


#: One entry per analyzer that reports an abstention. Measured 2026-09-05, not
#: assumed: `header_bands` keeps a tally in `abstained` and its records in
#: `abstentions`; `grid_tables` puts the records in `abstained` itself;
#: `format_headings` reports one record or None; `caption_binding` keeps a
#: histogram and no records, so its rows address nothing and say so.
#: The trace keys an analyzer says "I abstained" with. Two names, because two are
#: in use: a producer that keeps a tally writes `abstained` and its records under
#: `abstentions`, and one that keeps only records writes them under `abstained`.
#: A trace carrying neither is not abstaining — `builder` and `tables` report only
#: what they DROPPED, which is a different fact with its own count.
ABSTENTION_KEYS = ("abstained", "abstentions")


def reports_abstention(trace: dict[str, Any]) -> bool:
    """Whether this trace says anything about having abstained."""
    return any(key in trace for key in ABSTENTION_KEYS)


def _text_layer_abstentions(tree: dict[str, Any]) -> list[dict[str, Any]]:
    """Pages the reader could not read, from the facts the reader already wrote.

    The PDF adapter declares `has_text` and `needs_ocr` per page and counts a
    `no-text-layer` skip (K6.19) — but the count lives on the adapter, without the
    page it is about, and the register never saw it: its sources all read analyzer
    traces, and this producer is a reader. Five documents of the demo corpus are
    image-only, yield no chunk and no vector, and appeared in no register at all.

    Read from the tree rather than from the adapter's counter because the tree is
    what the run carries: the page node holds the locator and the signals, so the
    record can say **which** page, and how much ink was on it.
    """
    records: list[dict[str, Any]] = []

    def visit(node: dict[str, Any]) -> None:
        if node.get("kind") == "page":
            facts = node.get("facts") or {}
            if facts.get("has_text") is False:
                page = (node.get("provenance") or {}).get("chain") or [{}]
                records.append({
                    "analyzer": "saqqara.text_layer",
                    "locator": {"page": page[-1].get("page")},
                    "reason": "no-text-layer",
                    "signals": {"image_count": facts.get("image_count"),
                                "needs_ocr": facts.get("needs_ocr"),
                                "width": facts.get("width"),
                                "height": facts.get("height")},
                    "count": 1,
                })
        for child in node.get("children") or ():
            visit(child)

    visit(tree.get("root") or {})
    return records


def _perception_abstentions(tree: dict[str, Any]) -> list[dict[str, Any]]:
    """What a perceived document's reader recorded and could not resolve, listed from its tree
    (WP-SCAN draft §3.10; FREEZE_S2 :43-44; INTERFACES GC49). A tree without `meta.perception`
    gets nothing, so native trees are untouched.

    In order: per page, one `orientation-unresolved` per failed OSD region, whatever Docling's
    status, with the region's entry (its `region` and `status` aside) and the {`self_ref`, `part`}
    of every node under it, in tree order (a table carries `osd_region` too, at the root), and
    then one `low-ocr-confidence` when the page's `confidence.ocr_score` is a finite number below
    `LOW_OCR_THRESHOLD` (a null score, "not measured", gives none; GC52); then one
    `table-structure-uncertain` per table with no cell, an uncovered or an overcovered grid
    position (`table_score` is not read); then, when S1's marks artefact is not `written`, one
    `marks-not-run` for the document, listed under `saqqara.page_marks` (option (i)), counted
    once per page, with S1's `status` and `reason`.
    """
    perception = (tree.get("meta") or {}).get("perception")
    if not isinstance(perception, dict):
        return []
    root = tree.get("root") or {}
    nodes: list[dict[str, Any]] = []

    def visit(node: dict[str, Any]) -> None:
        nodes.append(node)
        for child in node.get("children") or ():
            visit(child)

    def leaf(node: dict[str, Any]) -> dict[str, Any]:
        return ((node.get("provenance") or {}).get("chain") or [{}])[-1]

    visit(root)
    pages = [n for n in root.get("children") or () if n.get("kind") == "page"]
    records: list[dict[str, Any]] = []
    for page in pages:
        number = leaf(page).get("page")
        for region in (page.get("facts") or {}).get("osd_regions") or ():
            if region.get("status") != "failed":
                continue
            items = [{"self_ref": leaf(n).get("self_ref"), "part": leaf(n).get("part")} for n in nodes
                     if "osd_region" in (n.get("facts") or {}) and n["facts"]["osd_region"] == region.get("region")
                     and leaf(n).get("page") == number]
            records.append({
                "analyzer": "saqqara.perception",
                "locator": {"page": number, "region": region.get("region")},
                "reason": "orientation-unresolved",
                "signals": {**{k: v for k, v in region.items() if k not in ("region", "status")}, "items": items},
                "count": 1,
            })
        confidence = (page.get("facts") or {}).get("confidence")
        score = confidence.get("ocr_score") if isinstance(confidence, dict) else None
        if (isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score)
                and score < LOW_OCR_THRESHOLD):
            records.append({
                "analyzer": "saqqara.perception",
                "locator": {"page": number},
                "reason": "low-ocr-confidence",
                "signals": {"ocr_score": score},
                "count": 1,
            })
    for node in nodes:
        facts = node.get("facts") or {}
        if node.get("kind") == "table" and (facts.get("n_cells") == 0 or (facts.get("uncovered") or 0) > 0
                                            or (facts.get("overcovered") or 0) > 0):
            records.append({
                "analyzer": "saqqara.perception",
                "locator": {"page": leaf(node).get("page"), "self_ref": leaf(node).get("self_ref")},
                "reason": "table-structure-uncertain",
                "signals": {name: facts.get(name) for name in ("num_rows", "num_cols", "n_cells", "uncovered",
                                                               "overcovered")},
                "count": 1,
            })
    marks = perception.get("marks")
    if isinstance(marks, dict) and marks.get("status") != "written":
        records.append({
            "analyzer": "saqqara.page_marks",
            "locator": {"artefact": "marks/1"},
            "reason": "marks-not-run",
            "signals": {"status": marks.get("status"), "reason": marks.get("reason")},
            "count": len(pages),
        })
    return records


#: Producers that leave an abstention in the **tree** rather than in a trace. The
#: register knows both kinds or it is not a register: a reader that declines a page
#: abstains exactly as an analyzer that declines a block does, and listing only one
#: of them makes the claim "everything is listed" false in silence. A key names the
#: function's owner; a record's `analyzer` names where the register lists it (WP-SCAN
#: FREEZE_S2 :44, option (i)).
TREE_ABSTENTION_SOURCES = {
    "saqqara.text_layer": _text_layer_abstentions,
    "saqqara.perception": _perception_abstentions,
}


def tree_abstention_records(tree: dict[str, Any]) -> list[dict[str, Any]]:
    """Every tree-borne abstention of one document, from every declared source."""
    records: list[dict[str, Any]] = []
    for source in TREE_ABSTENTION_SOURCES.values():
        records.extend(source(tree))
    return records


#: The share of a box that must lie inside a region for the box to count as under it:
#: area(box ∩ region) / area(box) ≥ COVERAGE_TAU. One constant for two uses (WP-SCAN,
#: INTERFACES F11): the perceived reader's item fact `osd_region` (an item under a failed
#: OSD region, GC45 Q3), and the join of a second reading's words to perceived items. 0.5 was
#: chosen from {0.3, 0.5, 0.7} on the calibration seeds and frozen at G2 (FREEZE_S2 §7 M4;
#: INTERFACES GC50, v1.0.106), then tested once on the disjoint test seeds (GC50, v1.0.114).
#: Owned by the reader's lane; imported, never redefined, by the analyzers that join on it.
COVERAGE_TAU = 0.5


#: The `ocr_score` below which a perceived page gets `low-ocr-confidence`: the rule is
#: `ocr_score < LOW_OCR_THRESHOLD`, and a null score ("not measured") gives none (FREEZE_S2 §7 M6;
#: INTERFACES GC52, v1.0.115). Fitted on the G2 calibration split, where a page is bad iff the
#: strict CER over its clear lines exceeds B = 0.02. The classes overlap; the fewest misclassified
#: pages, 17 of 123, are reached on one interval, (0.9233496998161764, 0.9233746160504204], and the
#: value is its midpoint. The interval is 0.0000249 wide, so the value is written at full precision.
LOW_OCR_THRESHOLD = 0.9233621579332985


#: The text-layer route's five thresholds (FREEZE_S2 1.6 and §7 M3; INTERFACES GC34 and GC54). A
#: page that shows characters goes to perception for `invisible-text-layer` iff its layer is hidden
#: by mode on an image (R1 and the on-image share) or by z-order under one large image (R1′ and
#: R2); failing that, for `undecodable-text-layer` iff R3. Each reads "value ≥ threshold":
#:
#: - R1, the share of codes shown in mode 3 (chars_invisible / chars_shown), and the share of those
#:   whose box lies inside the union of the page's image placements (chars_invisible_on_image /
#:   chars_invisible), so that a logo or a letterhead elsewhere on the page does not count;
#: - R1′, the share shown in a visible mode and covered by an image placed later (chars_covered /
#:   chars_shown), and R2, the largest share of the page box one image placement covers
#:   (full_page_image); never the union (images_cover, recorded only) while placement boxes are
#:   not cut to their clip path;
#: - R3, the share of codes the font maps to no Unicode value (chars_unmapped / chars_shown).
#:
#: All five are ruled (GC54), none refitted. R1, R1′ and R2 keep G2's values (S-2, the workspace
#: measurement's `out/fit.json` aba8663d8526d4e5: R1 and R1′ on (0.0, 1.0], R2 on
#: (0.12514247704569487, 1.0]): no row of the 181 calibration pages (set_g2 125, set_g3 56)
#: falsifies them, so GC34 v1.0.115's reopen rule is not met (`G2_prep/S2_route_fix/`). The
#: on-image threshold is the midpoint of its gap on those pages, (0.0, 1.0]: S13b′ at 0 against
#: S13a, S13b, S13e, S13f and S13h at 1.0. R3 is S13k's drawn lower bound, not a midpoint.
INVISIBLE_SHARE_THRESHOLD = 0.5
COVERED_SHARE_THRESHOLD = 0.5
IMAGE_COVER_THRESHOLD = 0.5625712385228474
INVISIBLE_ON_IMAGE_THRESHOLD = 0.5
UNMAPPED_SHARE_THRESHOLD = 0.25

#: The eight per-page keys the probe measures and the route record carries (FREEZE_S2 1.6;
#: INTERFACES GC34 and GC53), in the probe's order. The rule validates all eight and reads six.
_TEXT_LAYER_ROUTE_KEYS = ("chars_shown", "chars_invisible", "chars_covered", "chars_clip_only",
                          "full_page_image", "images_cover", "chars_invisible_on_image",
                          "chars_unmapped")
#: The keys validated as covers, finite numbers in [0, 1]; the others are counts.
_TEXT_LAYER_COVER_KEYS = ("full_page_image", "images_cover")


def text_layer_route(page_inputs: dict[str, Any]) -> Optional[str]:
    """The reason the text-layer rule gives one page: `"invisible-text-layer"`,
    `"undecodable-text-layer"`, or None.

    It reads only the keys the probe measures (`adapters/text_layer_probe.py`), never the layer's
    text. A page that shows no character gives None: it has no layer to distrust, and the route's
    other reason, no-text-layer, comes from the native reader. Otherwise the page gives
    `invisible-text-layer` iff its mode-3 share reaches INVISIBLE_SHARE_THRESHOLD and the share of
    its mode-3 codes lying on its images reaches INVISIBLE_ON_IMAGE_THRESHOLD, or its covered share
    reaches COVERED_SHARE_THRESHOLD and one image covers at least IMAGE_COVER_THRESHOLD of its page
    box; failing that, `undecodable-text-layer` iff its unmapped share reaches
    UNMAPPED_SHARE_THRESHOLD. The invisible reason is tested first (INTERFACES v1.0.120, P3
    amended): both send the page to perception, and the order fixes only the reason reported.
    `chars_clip_only` and `images_cover` are checked and never enter the rule: mode 7 is recorded
    only (FREEZE_S2 §7 M6), and so is the union of the placements (GC54).

    It never decides on a value it cannot trust (INTERFACES GC34, QS-3). A missing or null key, a
    bool, a count that is not a non-negative integer, or a cover that is not a finite number in
    [0, 1] raises ValueError naming the key. So a page the probe nulled never routes in silence:
    the kernel states that page's route before it calls this.
    """
    values: dict[str, Any] = {}
    for key in _TEXT_LAYER_ROUTE_KEYS:
        try:
            value = page_inputs[key]
        except KeyError:
            raise ValueError(f"text_layer_route: {key} is missing") from None
        if value is None:
            raise ValueError(f"text_layer_route: {key} is null")
        if isinstance(value, bool):
            raise ValueError(f"text_layer_route: {key} is a bool: {value!r}")
        if key in _TEXT_LAYER_COVER_KEYS:
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"text_layer_route: {key} is not a finite number in [0, 1]: {value!r}")
        elif not isinstance(value, int) or value < 0:
            raise ValueError(f"text_layer_route: {key} is not a non-negative integer: {value!r}")
        values[key] = value
    shown = values["chars_shown"]
    if shown == 0:
        return None
    invisible = values["chars_invisible"]
    by_mode = (invisible > 0 and invisible / shown >= INVISIBLE_SHARE_THRESHOLD
               and values["chars_invisible_on_image"] / invisible >= INVISIBLE_ON_IMAGE_THRESHOLD)
    by_order = (values["chars_covered"] / shown >= COVERED_SHARE_THRESHOLD
                and values["full_page_image"] >= IMAGE_COVER_THRESHOLD)
    if by_mode or by_order:
        return "invisible-text-layer"
    if values["chars_unmapped"] / shown >= UNMAPPED_SHARE_THRESHOLD:
        return "undecodable-text-layer"
    return None


ABSTENTION_SOURCES = {
    "grid_tables": AbstentionSource(
        records="abstained", reason="rule", locator=("flow", "table_index")),
    "header_bands": AbstentionSource(
        records="abstentions", reason="reason", locator=("range",), tally="abstained",
        signals="signals"),
    "format_headings": AbstentionSource(
        records="abstained", reason="reason", signals="signals"),
    "saqqara.caption_binding": AbstentionSource(records="abstained"),
}


def abstention_records(analyzer: str, trace: dict[str, Any]) -> list[dict[str, Any]]:
    """One register record per abstention this trace reports.

    Every record answers the three questions of the abstention contract: **who**
    abstained (the analyzer), **on what** (`locator`, `None` where the producer
    kept only a count — never invented), and **why** (`reason`, from the
    producer's own closed vocabulary), with the `signals` it saw.

    `count` is 1 for a record that stands for one abstention, and N for a
    histogram row that stands for N of them. Nothing in `PIPELINE` reports a
    histogram today, so a run's register has count 1 throughout and its length is
    its total; the field exists so that stays true if that changes.

    An analyzer with no entry in `ABSTENTION_SOURCES` raises. A register is a
    claim to list everything, and an analyzer this function does not know would
    make that claim false in silence.
    """
    if analyzer not in ABSTENTION_SOURCES:
        raise KeyError(
            f"analyzer {analyzer!r} reports an abstention and declares no source; "
            f"register it in ABSTENTION_SOURCES beside the producer that emits it"
        )
    source = ABSTENTION_SOURCES[analyzer]
    value = trace.get(source.records)

    def one(record: dict[str, Any], count: int = 1) -> dict[str, Any]:
        locator = {key: record[key] for key in source.locator if key in record}
        reason = record.get(source.reason) if source.reason else None
        if source.signals is not None:
            signals = dict(record.get(source.signals) or {})
        else:
            signals = {k: v for k, v in record.items()
                       if k != source.reason and k not in source.locator}
        return {"analyzer": analyzer, "locator": locator or None,
                "reason": reason, "signals": signals, "count": count}

    if value is None:
        return []
    if isinstance(value, list):
        records = [one(r) for r in value if isinstance(r, dict)]
    elif isinstance(value, dict) and not value:
        records = []
    elif isinstance(value, dict) and all(
            isinstance(v, int) and not isinstance(v, bool) for v in value.values()):
        # a histogram: the reasons are the keys, and each row stands for its count
        records = [{"analyzer": analyzer, "locator": None, "reason": reason,
                    "signals": {}, "count": count} for reason, count in value.items()]
    elif isinstance(value, dict):
        records = [one(value)]
    else:
        raise TypeError(
            f"{analyzer} reported abstentions as {type(value).__name__}; the "
            f"declared shapes are {REPORT_SHAPES}"
        )

    if source.tally is not None:
        tally = count_reported(trace.get(source.tally))
        if tally != sum(r["count"] for r in records):
            raise ValueError(
                f"{analyzer} counts {tally} abstention(s) in {source.tally!r} and "
                f"keeps {len(records)} in {source.records!r}: the tally and the "
                f"records disagree, and a register cannot choose between them"
            )
    return records

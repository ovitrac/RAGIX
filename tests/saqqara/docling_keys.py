"""The reader's closed key table of DoclingDocument 1.11.0, generated from docling-core's schema.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

Usage, with a Python that has the pinned docling-core (2.107.1), from the repository root:
    python tests/saqqara/docling_keys.py           prints the header line and the literal
                                                   `DOCLING_KEYS_SOURCE = ...`
    python tests/saqqara/docling_keys.py --check   compares them, and the parsed `DOCLING_KEYS`,
                                                   with the reader in this tree; exit 1 on a difference

The reader cannot import docling-core (K10.17), so it embeds this table; this script is how the
table is made and how it is checked against the pinned docling-core (INTERFACES GC42 (d)).
`test_k10_reader.py` runs the same comparison when docling-core is importable, and skips otherwise.

Reduction of the validation schema, per model with properties:
  "extra": "forbid" | "ignore" | "open"   (additionalProperties False | absent | True)
  "required": sorted required keys
  "match": {prop: [allowed values]} for a `label` or `kind` given as const or enum
  "keys": {key: spec}, spec = "v" (a value) | {"m": model} | {"l": spec} (list)
          | {"d": spec} (object of specs) | {"u": [spec, ...]} (union, null dropped)
          | {"by": prop, "map": {value: model}} (discriminated union)
  "nullable": sorted keys holding a model, list or object that may also be null (GC24)
Computed fields are added by name: TableData.grid = list of lists of TableCell. Models reachable
only through an open model are left out, and an open model keeps its `extra` only. Printed
compactly (pprint, width 100), per model: (extra, required, keys, {key: spec}, {prop: allowed}),
spec = Model | [S] | {S} | S|T | @prop:value=Model,..., with a trailing ? when null is allowed;
a key absent from the spec map holds a value.
"""

from __future__ import annotations

import pprint
import sys
from pathlib import Path
from typing import Any

#: The docling-core the reader's table is pinned to (FREEZE_S2; `DOCLING_SCHEMA` in the reader).
PINNED = "2.107.1"
#: This script, as the reader's header line cites it.
SCRIPT = "tests/saqqara/docling_keys.py"
ROOT = Path(__file__).resolve().parents[2]
READER = ROOT / "ragix_kernels" / "saqqara" / "adapters" / "docling_json.py"


def _name(ref: str) -> str:
    return ref.rsplit("/", 1)[1]


def _spec(p: dict, defs: dict) -> Any:
    if "$ref" in p:
        target = _name(p["$ref"])
        return {"m": target} if "properties" in defs[target] else "v"      # an enum is a value
    if "discriminator" in p:
        mapping = {k: _name(v) for k, v in sorted(p["discriminator"]["mapping"].items())}
        return {"by": p["discriminator"]["propertyName"], "map": mapping}
    for union in ("anyOf", "oneOf"):
        if union in p:
            parts = [_spec(q, defs) for q in p[union] if q.get("type") != "null"]
            parts = [q for q in parts if q != "v"] or ["v"]
            uniq: list = []
            for q in parts:
                if q not in uniq:
                    uniq.append(q)
            return uniq[0] if len(uniq) == 1 else {"u": uniq}
    if p.get("type") == "array" and "items" in p:
        inner = _spec(p["items"], defs)
        return "v" if inner == "v" else {"l": inner}
    if p.get("type") == "object" and isinstance(p.get("additionalProperties"), dict):
        inner = _spec(p["additionalProperties"], defs)
        return "v" if inner == "v" else {"d": inner}
    return "v"


def _allowed(p: dict, defs: dict) -> list | None:
    if "const" in p:
        return [p["const"]]
    if "enum" in p:
        return list(p["enum"])
    if "$ref" in p and "enum" in defs[_name(p["$ref"])]:
        return list(defs[_name(p["$ref"])]["enum"])
    return None


def _nullable(p: dict) -> bool:
    return any(q.get("type") == "null" for q in [*p.get("anyOf", ()), *p.get("oneOf", ())])


def _model(d: dict, defs: dict) -> dict:
    extra = {False: "forbid", None: "ignore", True: "open"}[d.get("additionalProperties")]
    out: dict[str, Any] = {"extra": extra, "required": sorted(d.get("required", [])),
                           "keys": {k: _spec(p, defs) for k, p in sorted(d["properties"].items())}}
    null = sorted(k for k, p in d["properties"].items() if out["keys"][k] != "v" and _nullable(p))
    if null:
        out["nullable"] = null
    match = {k: _allowed(d["properties"][k], defs) for k in ("label", "kind") if k in d["properties"]}
    match = {k: v for k, v in match.items() if v is not None}
    if match:
        out["match"] = match
    return out


def _models_in(s: Any) -> list:
    if isinstance(s, str):
        return []
    if "m" in s:
        return [s["m"]]
    if "by" in s:
        return list(s["map"].values())
    return [x for part in ([s["l"]] if "l" in s else [s["d"]] if "d" in s else s["u"]) for x in _models_in(part)]


def _text(s: dict) -> str:
    """The compact spec: Model, [S] list, {S} object, S|T union, @prop:value=Model,... discriminated."""
    if "m" in s:
        return s["m"]
    if "l" in s:
        return "[" + _text(s["l"]) + "]"
    if "d" in s:
        return "{" + _text(s["d"]) + "}"
    if "u" in s:
        return "|".join(_text(x) for x in s["u"])
    return "@" + s["by"] + ":" + ",".join(f"{k}={v}" for k, v in s["map"].items())


def _compact(t: dict) -> tuple:
    keys = " ".join(t["keys"])
    links = {k: _text(s) + ("?" if k in t.get("nullable", ()) else "") for k, s in t["keys"].items() if s != "v"}
    match = {k: " ".join(v) for k, v in t.get("match", {}).items()}
    return (t["extra"], " ".join(t["required"]), keys, links, match)


def generate() -> tuple[str, dict, dict]:
    """(header line, `DOCLING_KEYS_SOURCE`, `DOCLING_KEYS`) from the installed docling-core."""
    import importlib.metadata

    from docling_core.types.doc.document import DoclingDocument

    schema = DoclingDocument.model_json_schema()
    defs = schema["$defs"]
    full = {n: _model(d, defs) for n, d in sorted(defs.items()) if "properties" in d}
    full["DoclingDocument"] = _model({k: v for k, v in schema.items() if k != "$defs"}, defs)
    full["TableData"]["keys"]["grid"] = {"l": {"l": {"m": "TableCell"}}}          # a computed field

    # Keep what the reader can reach from the document without entering an open model: inside
    # one, the pinned schema declares no closed key set, so the walker stops at its boundary.
    table: dict[str, dict] = {}
    todo = ["DoclingDocument"]
    while todo:
        name = todo.pop()
        if name in table:
            continue
        if full[name]["extra"] == "open":
            table[name] = {"extra": "open", "required": [], "keys": {}}     # its keys are never checked
            continue
        table[name] = full[name]
        todo += [x for s in full[name]["keys"].values() for x in _models_in(s)]
    table = dict(sorted(table.items()))
    header = (f"# docling-core {importlib.metadata.version('docling-core')}, schema version "
              f"{schema['properties']['version'].get('default')}; generated by {SCRIPT}")
    return header, {n: _compact(t) for n, t in table.items()}, table


def literal(source: dict) -> str:
    """The Python text of the table, as the reader holds it."""
    return "DOCLING_KEYS_SOURCE = " + pprint.pformat(source, width=100, sort_dicts=False)


def check() -> list[str]:
    """What differs between the generated table and the reader in this tree; [] when nothing."""
    sys.path.insert(0, str(ROOT))
    from ragix_kernels.saqqara.adapters import docling_json as reader

    header, source, table = generate()
    text = READER.read_text(encoding="utf-8")
    found = []
    if reader.DOCLING_KEYS != table:
        found.append("DOCLING_KEYS differs from the generated table")
    if reader.DOCLING_KEYS_SOURCE != source:
        found.append("DOCLING_KEYS_SOURCE differs from the generated literal")
    if header + "\n" + literal(source) + "\n" not in text:
        found.append("the reader's text is not the generated header and literal")
    return found


def main(argv: list[str]) -> int:
    if argv == ["--check"]:
        found = check()
        print("\n".join(found) or f"the reader's key table is the one docling-core generates ({READER.name})")
        return 1 if found else 0
    if argv:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    header, source, _ = generate()
    print(header)
    print(literal(source))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""set_g3 S18 (GC56 (2); reviewer N102, N109-N113): pages that lose words or numbers to unmapped codes,
and pages that only look so (lane S4).

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-16

Calibration rows only (S18 has no test row; N81: nothing here builds a test document). The keys of
amendment set_g3-C are recomputed from the file, apart from the generator: the fonts' own dictionaries say
which code is unmapped, and the words and numbers are cut here without the generator's patterns.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

import pytest

from tests.perceive import scan_generators as G
from tests.perceive.test_scan_ground_truth import GT_VALIDATOR, _errors

K = {"S18a": 12, "S18b": 4, "S18c": 8, "S18d": 4, "S18e": 4, "S18f": 4, "S18g": 8}  # approved, S4_n102_proposal §1
IDS = [f"syn_{r}_office_s{5000 + i}" for r, k in K.items() for i in range(k)]
KEYS = {"unmapped_chars", "words_lost_share", "words_lost_all_share", "numbers_lost_share", "numbers_shown"}
STRATA = ((0.05, 0.0875), (0.0875, 0.125), (0.125, 0.1625), (0.1625, 0.20))
TAU3 = 0.25  # R3's threshold, provisional


# ------------------------------------------------------------------ the file, read here


def _font(obj) -> dict:
    """A font's own view of its codes: {code: character or None}, {code: advance in em}, bytes per code."""
    from pypdf._codecs import adobe_glyphs

    if obj["/Subtype"] == "/Type1":
        return {"map": {c: bytes([c]).decode("cp1252", "replace") for c in range(256)},
                "adv": dict.fromkeys(range(256), 0.6), "bytes": 1}
    if obj["/Subtype"] == "/Type3":
        assert "/ToUnicode" not in obj
        first, names = obj["/Encoding"]["/Differences"][0], [str(n) for n in obj["/Encoding"]["/Differences"][1:]]
        k = float(obj["/FontMatrix"][0])
        return {"map": {first + i: adobe_glyphs.get(n) for i, n in enumerate(names)},
                "adv": {first + i: float(w) * k for i, w in enumerate(obj["/Widths"])}, "bytes": 1,
                "unlisted": [n for n in names if n not in adobe_glyphs]}
    cmap = obj["/ToUnicode"].get_object().get_data().decode("ascii")
    entries = {int(a, 16): chr(int(b, 16)) for a, b in re.findall(r"^<([0-9a-f]{4})> <([0-9a-f]{4})>$", cmap, re.M)
               if a != "0000"}
    assert entries and f"{len(entries)} beginbfchar" in cmap
    w = obj["/DescendantFonts"][0].get_object()["/W"]
    adv = {int(w[i]): float(w[i + 1][0]) / 1000.0 for i in range(0, len(w), 2)}
    return {"map": {c: entries.get(c) for c in adv}, "adv": adv, "bytes": 2, "entries": entries}


def _strings(pdf_path) -> tuple[list[dict], dict]:
    """The page's strings in drawing order ({font, codes, x0, x1, y, size}), and its fonts."""
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import ContentStream

    reader = pypdf.PdfReader(str(pdf_path))
    (page,) = reader.pages
    fonts = {str(n): _font(f.get_object()) for n, f in page["/Resources"]["/Font"].items()}
    out, font, size, tz, tm = [], None, 0.0, 100.0, None
    for operands, op in ContentStream(page.get_contents(), reader).operations:
        op = op.decode() if isinstance(op, bytes) else op
        if op == "Tf":
            font, size = str(operands[0]), float(operands[1])
        elif op == "Tz":
            tz = float(operands[0])
        elif op == "Tm":
            tm = [float(v) for v in operands]
        elif op == "Tj":
            raw, f = operands[0].original_bytes, fonts[font]
            codes = [int.from_bytes(raw[i:i + f["bytes"]], "big") for i in range(0, len(raw), f["bytes"])]
            x1 = tm[4] + sum(f["adv"][c] for c in codes) * size * tz / 100.0
            out.append({"font": font, "codes": codes, "x0": tm[4], "x1": x1, "y": tm[5], "size": size})
        else:
            assert op in ("BT", "ET", "Tr", "q", "Q"), op
    return out, fonts


def _read(d) -> list[dict]:
    """Per true line, from the file: {text, lost (indices), gaps (em, inside a word), moved (spaces not shown)}.
    Every mapped code must read as the character drawn."""
    strings, fonts = _strings(d.pdf_path)
    out, todo = [], list(strings)
    for ln in d.gt["pages"][0]["lines"]:
        text, i, lost, gaps, moved, prev = ln["text"], 0, set(), [], 0, None
        while i < len(text):
            s = todo.pop(0)
            m = fonts[s["font"]]["map"]
            if prev is not None:
                gap = (s["x0"] - prev["x1"]) / s["size"]
                assert s["y"] == prev["y"]
                if text[i] == " " and m[s["codes"][0]] != " ":  # the line shows no space code
                    assert gap > 0.3
                    i, moved = i + 1, moved + 1
                elif " " not in (text[i - 1], text[i]):
                    gaps.append(gap)
            for c in s["codes"]:
                if m[c] is None:
                    lost.add(i)
                else:
                    assert m[c] == text[i], (ln["id"], i)
                i += 1
            prev = s
        assert i == len(text)
        out.append({"text": text, "lost": lost, "gaps": gaps, "moved": moved, "id": ln["id"]})
    assert not todo
    return out


def _spans(text: str, inside) -> list[tuple[int, int]]:
    """Maximal runs of the positions ``inside`` accepts."""
    out, a = [], None
    for i in range(len(text) + 1):
        ok = i < len(text) and inside(i)
        if ok and a is None:
            a = i
        elif not ok and a is not None:
            out.append((a, i))
            a = None
    return out


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _numbers(text: str) -> list[tuple[int, int]]:
    """Numbers of two digits or more; a separator joins when a digit stands on each side of it."""
    runs = _spans(text, lambda i: text[i].isdecimal() or (
        text[i] in ".,/:-" and 0 < i < len(text) - 1 and text[i - 1].isdecimal() and text[i + 1].isdecimal()))
    return [(a, b) for a, b in runs if sum(ch.isdecimal() for ch in text[a:b]) >= 2]


def _share(spans: list[tuple[set, int, int]], weight=lambda a, b: 1) -> float | None:
    total = sum(weight(a, b) for _l, a, b in spans)
    return G.q6(sum(weight(a, b) for lost, a, b in spans if lost & set(range(a, b))) / total) if total else None


# --------------------------------------------------------------- truth against the file


@pytest.mark.parametrize("doc_id", IDS)
def test_s18_keys_recomputed_from_the_file(scan_doc, doc_id):
    """u, C, the words and numbers lost, the unmapped characters and the layer's text: exact, at q6."""
    d = scan_doc(doc_id)
    (page,) = d.gt["pages"]
    read, ri, tl = _read(d), page["rule_inputs"], page["text_layer"]
    unmapped = sum(len(r["lost"]) for r in read)
    shown = sum(len(r["text"]) - r["moved"] for r in read)
    assert ri["undecodable_char_share"] == G.q6(unmapped / shown) < TAU3
    words = [(r["lost"], a, b) for r in read for a, b in _spans(r["text"], lambda i, t=r["text"]: _is_letter(t[i]))]
    assert tl["words_lost_all_share"] == _share(words)
    assert tl["words_lost_share"] == _share([w for w in words if w[2] - w[1] >= 4])
    c_words = [(r["lost"], a, b) for r in read for a, b in _spans(
        r["text"], lambda i, t=r["text"], lost=r["lost"]: i in lost or _is_letter(t[i])) if b - a >= 4]
    assert ri["hit_letter_share"] == _share(c_words, lambda a, b: b - a)
    numbers = [(r["lost"], a, b) for r in read for a, b in _numbers(r["text"])]
    assert (tl["numbers_lost_share"], tl["numbers_shown"]) == (_share(numbers), len(numbers))
    assert tl["unmapped_chars"] == "".join(sorted({r["text"][i] for r in read for i in r["lost"]}))
    by_line = {ll["claims_line"]: ll["text"] for ll in tl["layer_lines"]}
    assert by_line == {r["id"]: "".join("�" if i in r["lost"] else ch for i, ch in enumerate(r["text"])) for r in read}
    assert page["route_reference"] == G.s18_reference(tl)
    assert _errors(GT_VALIDATOR, d.gt) == []


@pytest.mark.parametrize("doc_id", IDS)
def test_s18_lost_words_and_numbers_are_absent_from_pypdfs_text(scan_doc, doc_id):
    """pypdf's text holds each word of 4 letters or more, and each number, as often as the page shows it
    with every code mapped: a lost one is missing, every other one is there."""
    pypdf = pytest.importorskip("pypdf")
    d = scan_doc(doc_id)
    got = pypdf.PdfReader(str(d.pdf_path)).pages[0].extract_text()
    for name in sorted(_strings(d.pdf_path)[1].get("/T1", {}).get("unlisted", ()), key=len, reverse=True):
        got = got.replace(name, "\ufffd")  # pypdf prints an unlisted glyph name as it stands: /five.taboldstyle
    for cut, size in ((lambda t: _spans(t, lambda i: _is_letter(t[i])), 4), (_numbers, 2)):
        kept, every = Counter(), set()
        for r in _read(d):
            for a, b in cut(r["text"]):
                if b - a >= size:
                    every.add(r["text"][a:b])
                    kept[r["text"][a:b]] += not r["lost"] & set(range(a, b))
        seen = Counter(got[a:b] for a, b in cut(got))
        assert {w: seen[w] for w in every} == {w: kept[w] for w in every}


def test_s18e_codes_read_as_wrong_letters(scan_doc):
    """S18e's Type0 font has a /ToUnicode with entries, none of them for a code the page shows, so pypdf reads
    each lost code as UTF-16BE: misread_char_share is the unmapped share. No other S18 page has the key."""
    for doc_id in IDS:
        d = scan_doc(doc_id)
        ri = d.gt["pages"][0]["rule_inputs"]
        if "S18e" not in doc_id:
            assert "misread_char_share" not in ri
            continue
        strings, fonts = _strings(d.pdf_path)
        t0 = fonts["/T0"]
        shown = {c for s in strings if s["font"] == "/T0" for c in s["codes"]}
        assert len(t0["entries"]) == G.TYPE0_ENTRIES and not shown & set(t0["entries"])
        assert ri["misread_char_share"] == ri["undecodable_char_share"]


# ------------------------------------------------------------------------- the design


def _page(scan_doc, recipe, seed):
    return scan_doc(recipe, "office", seed).gt["pages"][0]


def _u(page) -> float:
    return page["rule_inputs"]["undecodable_char_share"]


def test_s18_strata_and_shared_target(scan_doc):
    """S18a to S18e: each stratum holds its pages, and at one stratum they aim at the same u. Every page comes
    within 0.002 of it, but for S18a's whole cell: one to four lines lost whole reach few values of u, so two of
    its pages stay up to 0.007 away. S18a: each cell has the four strata, each stratum both languages."""
    at = {k: [] for k in range(4)}
    cells = set()
    for s in range(5000, 5012):
        i = s % 12
        k = (i + i // 4) % 4
        at[k].append(("S18a", s))
        cells.add((i // 4, k))
    for r in ("S18b", "S18c", "S18d", "S18e"):
        for i in range(K[r]):
            at[(5000 + i) % 4].append((r, 5000 + i))
    assert len(cells) == 12 and [len(v) for v in at.values()] == [8] * 4
    for k, pages in at.items():
        target = G.q6(G.Stream(50, f"content:S18:u{k}").uniform(*STRATA[k]))
        for r, s in pages:
            u = _u(_page(scan_doc, r, s))
            whole = r == "S18a" and (s % 12) // 4 == 2
            assert STRATA[k][0] <= u < STRATA[k][1] and abs(u - target) <= (0.007 if whole else 0.002), (r, s)
        assert {s % 2 for r, s in pages if r == "S18a"} == {0, 1}


def test_s18a_cells(scan_doc):
    """Spread: a few letters on (nearly) every body line. Dense: half of the body's letters on few lines.
    Whole: every letter of a few lines. One font per string, mapped and unmapped codes together."""
    for s in range(5000, 5012):
        d = scan_doc("S18a", "office", s)
        cell = (s % 12) // 4
        read, page = _read(d), d.gt["pages"][0]
        body = [r for r, ln in zip(read, page["lines"], strict=True) if ln["role"] == "body"]
        hit = [r for r in body if r["lost"]]
        assert all(not r["lost"] for r in read if r not in body) and not any(r["gaps"] or r["moved"] for r in read)
        letters = {ch for r in body for ch in r["text"] if _is_letter(ch)}
        n = len(page["text_layer"]["unmapped_chars"])
        if cell == 0:
            assert len(hit) >= len(body) - 2 and n <= len(letters) / 3
        elif cell == 1:
            assert len(hit) < len(body) and n <= round(len(letters) / 2) + 1
        else:
            assert all(r["lost"] == {i for i, ch in enumerate(r["text"]) if _is_letter(ch)} for r in hit)
            assert len(hit) <= len(body) / 2
        strings, _fonts = _strings(d.pdf_path)
        assert sum(x["font"] == "/T1" for x in strings) == len(hit)


def test_s18b_and_s18c_lose_no_word(scan_doc):
    """S18b: single symbols, so C is 0. S18c: runs of 4 to 10, one glyph repeated (seeds 5000-5003) or two or
    more different ones (5004-5007), so C is above 0 while no word is lost."""
    for r in ("S18b", "S18c"):
        for s in range(5000, 5000 + K[r]):
            d = scan_doc(r, "office", s)
            runs = [x["text"][a:b] for x in _read(d) for a, b in _spans(x["text"], lambda i, lost=x["lost"]: i in lost)]
            ri, tl = (d.gt["pages"][0][k] for k in ("rule_inputs", "text_layer"))
            assert runs and tl["words_lost_all_share"] == 0.0 and tl["numbers_shown"] == 0
            if r == "S18b":
                assert {len(x) for x in runs} == {1} and ri["hit_letter_share"] == 0.0
            else:
                assert all(4 <= len(x) <= 10 and (len(set(x)) == 1) is (s < 5004) for x in runs)
                assert ri["hit_letter_share"] > 0.0


def test_s18d_and_s18e_are_one_page_in_two_fonts(scan_doc):
    """Same text, same lost letters, in strings of their own; only the second font differs. Seeds 5001 and
    5003 show no space code on a damaged line; 5002 and 5003 draw gaps up to 0.15 em inside words."""
    for s in range(5000, 5004):
        a, b = (scan_doc(r, "office", s) for r in ("S18d", "S18e"))
        ra, rb = _read(a), _read(b)
        assert [(x["text"], x["lost"], x["moved"]) for x in ra] == [(x["text"], x["lost"], x["moved"]) for x in rb]
        hit = [x for x in ra if x["lost"]]
        assert all(x["moved"] == (x["text"].count(" ") if s % 2 else 0) for x in hit)
        wide = G.S18D_GAPS[s >= 5002]
        for r, d in ((ra, a), (rb, b)):
            g = [abs(v) for x in r for v in x["gaps"]]
            assert 0.8 * wide < max(g) <= wide + 1e-3
            strings, fonts = _strings(d.pdf_path)
            second = {"syn_S18d": "/T1", "syn_S18e": "/T0"}[d.doc_id[:8]]
            assert {x["font"] for x in strings} == {"/F1", second}
            assert not any(v for v in fonts[second]["map"].values())  # no code of the second font is mapped


def test_s18f_marks_attached_to_mapped_characters(scan_doc):
    """5000, 5001: a pair of marks around whole words. 5002, 5003: one-letter variables joined by operators.
    No word is lost, and C reads above 0.15 on all four."""
    for s, (lo, hi) in zip(range(5000, 5004), ((0.02, 0.05), (0.05, 0.0875), (0.05, 0.0875), (0.0875, 0.125)), strict=True):
        d = scan_doc("S18f", "office", s)
        page = d.gt["pages"][0]
        tl = page["text_layer"]
        assert lo <= _u(page) < hi and tl["words_lost_all_share"] == 0.0 and tl["numbers_shown"] == 0
        assert page["rule_inputs"]["hit_letter_share"] > 0.15
        for r in _read(d):
            for i in r["lost"]:
                left, right = r["text"][i - 1:i] if i else "", r["text"][i + 1:i + 2]
                if s >= 5002:
                    assert _is_letter(left) and _is_letter(right)
                else:
                    assert left.isalpha() != (r["text"][i] == tl["unmapped_chars"][0]) and (left + right).strip()
        if s < 5002:
            assert len(tl["unmapped_chars"]) == 2


def test_s18g_numbers(scan_doc):
    """5000-5003: every number lost, at four shares of unmapped codes. 5004-5007: 40 to 80 numbers, a share of
    them lost on each side of 0.15, 0.20 and 0.24. Lost digits only: separators and units stay mapped."""
    for i, (lo, hi) in enumerate(((0.02, 0.05), *STRATA[:3])):
        page = _page(scan_doc, "S18g", 5000 + i)
        assert lo <= _u(page) < hi and page["text_layer"]["numbers_lost_share"] == 1.0
    for i, (lo, hi) in enumerate(((0.10, 0.14), (0.16, 0.19), (0.21, 0.235), (0.25, 0.40))):
        tl = _page(scan_doc, "S18g", 5004 + i)["text_layer"]
        assert lo <= tl["numbers_lost_share"] <= hi and 40 <= tl["numbers_shown"] <= 80
    for s in range(5000, 5008):
        tl = _page(scan_doc, "S18g", s)["text_layer"]
        assert set(tl["unmapped_chars"]) <= set("0123456789") and tl["words_lost_all_share"] == 0.0


# ------------------------------------------------------------------------- the labels


def test_s18_reference_rule():
    """Ruled by Olivier, 2026-12-16 (provisional): perceive from 0.15 of the words, or from 0.15 of the numbers on
    a page that shows 5 or more. The 5 is a convention."""
    assert (G.S18_LAMBDA, G.S18_MIN_NUMBERS) == (0.15, 5)

    def ref(words, lost, shown, *a, **k):
        return G.s18_reference({"words_lost_share": words, "numbers_lost_share": lost, "numbers_shown": shown}, *a, **k)

    assert ref(0.15, None, 0) == "perceive" and ref(0.149999, None, 0) == "native"
    assert ref(0.0, 0.15, 5) == "perceive" and ref(0.0, 0.149999, 5) == "native"
    assert ref(0.0, 1.0, 4) == "native" and ref(0.15, 0.0, 4) == "perceive"
    assert ref(0.0, 1.0, 5, numbers=False) == "native" and ref(0.0, 1.0, 4, min_numbers=1) == "perceive"
    assert ref(0.19, None, 0, 0.20) == "native"


#: Pages of 44 whose reference is perceive, by (lambda, numbers counted).
PERCEIVE = {(0.15, False): 18, (0.15, True): 25, (0.20, False): 16, (0.20, True): 22, (0.24, False): 12, (0.24, True): 17}


def test_s18_labels_at_the_three_values(scan_doc):
    """The labels at 0.15 (the ruling), 0.20 and 0.24, with and without numbers. The minimum of 5 numbers
    changes no page at any of them: every page that shows numbers shows at least 7."""
    layers = [scan_doc(i).gt["pages"][0]["text_layer"] for i in IDS]
    got = {(lam, n): sum(G.s18_reference(tl, lam, numbers=n) == "perceive" for tl in layers) for lam, n in PERCEIVE}
    assert got == PERCEIVE
    assert min(tl["numbers_shown"] for tl in layers if tl["numbers_shown"]) == 7
    for lam in (0.15, 0.20, 0.24):
        assert all(G.s18_reference(tl, lam) == G.s18_reference(tl, lam, min_numbers=1) for tl in layers)


# -------------------------------------------------------------------- scope and refusals


def test_s18_rows_are_open_and_calibration_only(scan_doc):
    """"fit": "open" on every S18 row and on no other; no test row; the new keys on S18 pages only."""
    rows = G.load_set(G.SET_G3)["documents"]
    assert [d["doc_id"] for d in rows if d["recipe"].startswith("S18")] == IDS
    assert {d["doc_id"] for d in rows if d.get("fit") == "open"} == set(IDS)
    assert all(d["split"] == "calibration" for d in rows if d["recipe"].startswith("S18"))
    for i in IDS:
        page = scan_doc(i).gt["pages"][0]
        assert KEYS <= set(page["text_layer"]) and "hit_letter_share" in page["rule_inputs"]
        assert page["rule_inputs"]["images_cover"] == 0.0 and page["rule_inputs"]["mode3_char_share"] == 0.0
    for other in ("S13k", "S13l", "S13y", "S13p"):
        page = scan_doc(other, "office", 5000).gt["pages"][0]
        assert not KEYS & set(page["text_layer"]) and "hit_letter_share" not in page["rule_inputs"]


def test_s18_fonts_refuse_a_wrong_map(scan_fonts):
    """A glyph name of the list is taken only for the character it maps to; a character cannot be lost on one
    line and kept on another in the one-font way; a lost character cannot take a listed name."""
    names = G._agl_names("eé ")
    assert names["e"] == "/e" and names[" "] == "/space" and names["é"] == "/eacute"
    assert G.type3_font(scan_fonts, "eé", "g", names).names == ["/e", "/eacute"]
    with pytest.raises(G.ScanGenError, match="Adobe Glyph List"):
        G.type3_font(scan_fonts, "a", "g", {"a": "/b"})
    b = G.DocBuilder(scan_fonts, 5000, "S18a", "en")
    page = b.new_page()
    for k, lost in enumerate(({1}, {0})):
        page.text(60.0, 100.0 + 20 * k, "abca", size=10.0)["_lost"] = frozenset(lost)
    with pytest.raises(G.ScanGenError, match="both lost and kept"):
        G._s18_fonts(page, {"font": "one"})
    page.lines[1]["_lost"] = frozenset({0, 3})
    page.lines[0]["_lost"] = frozenset({0, 3})
    font, none = G._s18_fonts(page, {"font": "one"})
    assert none is None and font.names == ["/g1", "/b", "/c"]
    with pytest.raises(G.ScanGenError, match="lost character is shown by a mapped code"):
        G._s18_fonts(page, {"font": "type3", "names": {"a": "/a"}})


def test_s18_range_refusal(scan_fonts, monkeypatch):
    """Mutation: S18g's declared range of lost numbers, moved off the page, stops the build."""
    real = G._s18_close

    def moved(page, bounds, **s18):
        real(page, bounds, **{**s18, "numbers_range": (0.5, 0.6)})

    monkeypatch.setattr(G, "_s18_close", moved)
    with pytest.raises(G.ScanGenError, match="numbers lost"):
        G.build_document("S18g", "office", 5004, fonts=scan_fonts)

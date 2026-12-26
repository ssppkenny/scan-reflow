"""Check how pages read at phone width: half the page width, scale 1.

The other checks reflow at the page's own width, where nearly every word
and formula fits. A phone held in one hand shows about half of it, so
rows hold a few words and wide formulas do not fit.

Counts per page:
- loose: rows inside a paragraph (its last row, verse and captions are
  not justified) whose word spaces must grow to more than twice their
  natural width to fill the row. Breaking words at syllables is the cure.
- words: words wider than the screen, shrunk to fit (two words taken for
  one, or a long word that should be broken).
- formulas: formulas and tables shrunk to fit; `scale` is how much is left
  of their size. Pictures are not counted: they may shrink.
- outside: anything placed outside the screen (always a bug).
- missing: words whose glyphs are not all placed exactly once (always a
  bug: the pieces of words broken at syllables must add up).

Words are broken at syllables as in the app; the other checks run without
that, so that they compare the layout alone.

Usage: python tools/check_phone.py [--book dvurog.djvu] [--pages 1-50] [--jobs 1]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
OUT = ROOT / "reports" / "phone_check"
LOOSE = 2.0  # a space this many times its natural width shows as a hole


def measure(layout, res) -> dict:
    """The counts for one reflowed page."""
    from page_segmentation.reflow import GRAPHIC_KINDS, _flow, _page_pitch, _word_gaps, _word_space

    gaps = _word_gaps([ln for r in layout.regions for ln in r.lines])
    page_space = float(np.median(gaps)) if gaps else _page_pitch(layout) / 2
    par = {}  # (region, line) -> (paragraph, class, natural word space)
    for n, item in enumerate(_flow(layout, False, page_space)):
        if item[0] != "block":
            space = _word_space(layout.regions[item[2][0][0]], page_space)
            for ref in item[2]:
                par[tuple(ref)] = (n, item[1], space)
    margin = max(0, min(int(round(0.03 * res.width)), res.width // 4))
    right = res.width - margin
    out = {"rows": 0, "loose": [], "words": [], "formulas": [], "outside": 0, "missing": 0, "broken": 0}
    rows: list[list] = []
    placed: dict[tuple, list[int]] = {}
    counted: set[int] = set()
    for p in res.placements:
        x0, _, x1, _ = p.dst
        if p.hyphen_added:  # belongs to the word piece before it
            out["broken"] += 1
            out["outside"] += x1 > res.width
            rows[-1].append((p, rows[-1][-1][1]))
            continue
        if p.word >= 0:
            n = len(layout.regions[p.region].lines[p.line].words[p.word].glyphs)
            g0, g1 = p.glyphs or (0, n)
            placed.setdefault((p.region, p.line, p.word), []).extend(range(g0, g1))
        out["outside"] += x0 < 0 or x1 > res.width
        scale = (x1 - x0) / max(1, p.src[2] - p.src[0])
        # rounding moves each edge by half a pixel at most
        shrunk = (x1 - x0) + 1 < p.src[2] - p.src[0] and not p.hyphen_dropped
        if p.word < 0:
            # a formula broken into pieces counts once
            if shrunk and layout.regions[p.region].kind not in GRAPHIC_KINDS and p.region not in counted:
                counted.add(p.region)
                out["formulas"].append({"box": [int(v) for v in p.src], "scale": round(scale, 2)})
            rows.append([])
            continue
        if shrunk:
            out["words"].append({"box": [int(v) for v in p.src], "scale": round(scale, 2)})
        key = par.get((p.region, p.line))
        if rows and rows[-1] and rows[-1][-1][1] == key and x0 >= rows[-1][-1][0].dst[2] - 1:
            rows[-1].append((p, key))
        else:
            rows.append([(p, key)])
    for (ri, li), _ in par.items():
        for wi, wd in enumerate(layout.regions[ri].lines[li].words):
            shown = sorted(placed.get((ri, li, wi), []))
            # (a sign printed again after a line break is left out on purpose)
            out["missing"] += shown not in (list(range(len(wd.glyphs))),
                                            list(range(wd.repeated if wi == 0 else 0, len(wd.glyphs))))
    for row, after in zip(rows, rows[1:]):
        if not row or not after or row[0][1] is None or row[0][1] != after[0][1]:
            continue  # the paragraph's last row
        _, cls, space = row[0][1]
        if cls in ("verse", "caption"):
            continue
        out["rows"] += 1
        inner = [b[0].dst[0] - a[0].dst[2] for a, b in zip(row, row[1:])]
        spaces = sum(g > space / 2 for g in inner)  # not the joint of a hyphenated word
        left = right - row[-1][0].dst[2] + sum(g for g in inner if g > space / 2)
        need = left / (spaces * space) if spaces else None
        if need is None and left <= space:
            continue  # one word filling the row
        if need is None or need > LOOSE:
            out["loose"].append({"line": [int(row[0][0].region), int(row[0][0].line)],
                                 "y": int(row[0][0].dst[1]), "stretch": need and round(need, 1)})
    return out


_SESSION = None


def check_page(book: str, i: int) -> dict:
    global _SESSION
    from page_segmentation.book import BookSession
    from page_segmentation.documents import open_document

    if _SESSION is None or _SESSION[0] != book:
        _SESSION = (book, BookSession(open_document(book), BookSession.default_detector(),
                                      syllables=True))
    s = _SESSION[1]
    a = s.segment(i)
    res, _ = s.reflow(a, max(1, a.image.shape[1] // 2), 1.0)
    return {"page": i + 1, **measure(a.layout, res)}


def _work(args):
    try:
        return check_page(*args)
    except Exception as e:  # one bad page must not stop the run
        return {"page": args[1] + 1, "error": repr(e), "rows": 0, "loose": [], "words": [],
                "formulas": [], "outside": 0, "missing": 0, "broken": 0}


def main() -> None:
    from check_lost import _pages
    from page_segmentation.documents import open_document

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--book", default=str(ROOT / "dvurog.djvu"))
    ap.add_argument("--pages")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pages = _pages(args.pages, len(open_document(args.book)))
    work = [(args.book, i) for i in pages]
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as ex:
            results = list(ex.map(_work, work))
    else:
        results = [_work(w) for w in work]
    results.sort(key=lambda r: r["page"])
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    n = {k: sum(len(r[k]) for r in results) for k in ("loose", "words", "formulas")}
    rows = sum(r["rows"] for r in results)
    lines = ["# Phone-width check", "", f"{Path(args.book).name}: {len(results)} pages at half width.",
             f"Loose rows: {n['loose']} of {rows} ({100 * n['loose'] / max(1, rows):.0f}%); words shrunk: "
             f"{n['words']}; formulas shrunk: {n['formulas']}; placed outside: {sum(r['outside'] for r in results)}; "
             f"words not placed whole: {sum(r['missing'] for r in results)}; words broken at syllables: "
             f"{sum(r['broken'] for r in results)}; errors: {sum('error' in r for r in results)}.", ""]
    for k in ("words", "formulas"):
        worst = sorted(((e["scale"], r["page"], e["box"]) for r in results for e in r[k]))[:20]
        lines += [f"## {k}, smallest scale first", ""] + [f"- page {p}: {s} {b}" for s, p, b in worst] + [""]
    for r in results:
        if "error" in r:
            lines.append(f"- page {r['page']}: ERROR {r['error']}")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[2:4]))


if __name__ == "__main__":
    main()

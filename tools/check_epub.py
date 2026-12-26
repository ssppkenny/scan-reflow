"""Check the reflow of a DjVu book against an OCRed EPUB of the same book.

Each page is segmented and reflowed (scale 1, page width) exactly as the
app does it; every reflowed paragraph is cropped from the rendered output
and OCRed with Tesseract. The OCR words are aligned with the EPUB's words
(EPUB has no page breaks: a page is located by voting with word 3-grams,
then aligned with difflib). Per page the report lists

- lost text: EPUB words inside the page's span that we do not produce,
- extra text: our words that match nothing (picture pieces reflowed as
  text, OCR of garbage), out of order (found elsewhere on the page's
  span), or moved (found elsewhere in the book: the EPUB puts footnotes
  and some captions in other places; not counted),
- false breaks: a paragraph break of ours inside one EPUB paragraph (not
  explained by a picture or formula between the two parts),
- missing breaks: an EPUB dialogue paragraph (starting with a dash) flowed
  into the paragraph before it (the EPUB's other breaks are unreliable: it
  also breaks paragraphs at page breaks),
- caption mix-ups: our caption is EPUB body text or the reverse.

Only words of two letters or more are compared (formulas are MathML in the
EPUB and unreadable to OCR). OCR results are cached per page in
``<out>/cache``; ``--fresh`` recomputes them.

Usage::

    pixi run check-epub [--pages 100-150] [--jobs 8] [--fresh]
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

XHTML = "{http://www.w3.org/1999/xhtml}"
BLOCK_TAGS = {"p", "div", "figure", "h1", "h2", "h3", "h4", "h5", "h6", "section", "table", "ul", "ol"}
WORD = re.compile(r"[а-яёa-z]{2,}")
HYPHEN = re.compile(r"(\w)[-‐­]\s+(\w)")


def tokens(text: str) -> list[str]:
    text = HYPHEN.sub(r"\1\2", text.lower()).replace("ё", "е")
    return WORD.findall(text)


# ------------------------------------------------------------------ EPUB


def epub_units(path: Path) -> list[dict]:
    """Units in reading order: {"type": p|heading|caption|formula|figure, "text"}."""
    z = zipfile.ZipFile(path)
    opf_name = next(n for n in z.namelist() if n.endswith(".opf"))
    opf = ET.fromstring(z.read(opf_name))
    ns = {"o": "http://www.idpf.org/2007/opf"}
    items = {i.get("id"): i.get("href") for i in opf.iterfind(".//o:manifest/o:item", ns)}
    base = os.path.dirname(opf_name)
    units: list[dict] = []

    def text_of(el) -> str:
        out = []

        def walk(e):
            if e.tag == "{http://www.w3.org/1998/Math/MathML}math" or e.tag.endswith("}math"):
                out.append(" ")
            else:
                out.append(e.text or "")
                for c in e:
                    walk(c)
            out.append(e.tail or "") if e is not el else None

        walk(el)
        return "".join(out)

    def visit(el, kind):
        tag = el.tag.replace(XHTML, "")
        cls = el.get("class", "")
        if tag == "figure":
            units.append({"type": "figure", "text": ""})
            for c in el:  # its caption, if any
                visit(c, "caption")
            return
        if tag == "div" and cls in ("caption", "formula"):
            kind = cls
        if tag in ("p", "h1", "h2", "h3", "h4", "h5", "h6"):
            t = "heading" if tag.startswith("h") else (kind or "p")
            # the EPUB's markup is not always valid: a <p> left open holds
            # a formula <div> and the paragraphs after it; split it there
            chunk = [el.text or ""]
            for c in el:
                ctag = c.tag.replace(XHTML, "")
                if ctag in BLOCK_TAGS:
                    units.append({"type": t, "text": "".join(chunk)})
                    visit(c, kind)
                    chunk = [c.tail or ""]
                else:
                    chunk.append(text_of(c) + (c.tail or ""))
            units.append({"type": t, "text": "".join(chunk)})
            return
        if tag == "div" and cls in ("caption", "formula") and not any(
                c.tag.replace(XHTML, "") in ("p",) for c in el):
            units.append({"type": cls, "text": text_of(el)})
            return
        # text loose in a container (outside any <p>) is a paragraph too
        if (el.text or "").strip():
            units.append({"type": kind or "p", "text": el.text})
        for c in el:
            visit(c, kind)
            if (c.tail or "").strip():
                units.append({"type": kind or "p", "text": c.tail})

    for ref in opf.iterfind(".//o:spine/o:itemref", ns):
        href = items[ref.get("idref")]
        doc = ET.fromstring(z.read(os.path.join(base, href).replace("\\", "/")))
        body = doc.find(f"{XHTML}body")
        if body is not None:
            visit(body, None)
    return units


# ------------------------------------------------------------- our pages


_SESSION = None


def _session(book: str):
    global _SESSION
    if _SESSION is None:
        from page_segmentation.book import BookSession
        from page_segmentation.documents import open_document
        _SESSION = BookSession(open_document(book), BookSession.default_detector())
    return _SESSION


def ocr(img) -> str:
    import cv2
    ok, png = cv2.imencode(".png", img)
    r = subprocess.run(["tesseract", "stdin", "stdout", "-l", "rus", "--psm", "6"],
                       input=png.tobytes(), capture_output=True,
                       env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    return r.stdout.decode("utf-8", "replace")


def page_units(book: str, i: int) -> list[dict]:
    """Our reflowed page as units: {"type": para|block, "cls"/"kind", "text"}."""
    import numpy as np
    from page_segmentation import reflow as rf

    s = _session(book)
    a = s.segment(i)
    width = a.image.shape[1]
    res, img = s.reflow(a, width, 1.0)
    layout = a.layout
    gaps = rf._word_gaps([ln for r in layout.regions for ln in r.lines])
    page_space = float(np.median(gaps)) if gaps else rf._page_pitch(layout) / 2
    dst: dict[tuple[int, int], list] = {}
    for p in res.placements:
        dst.setdefault((p.region, p.line), []).append(p.dst)
    units = []
    for item in rf._flow(layout, False, page_space):
        if item[0] == "block":
            units.append({"type": "block", "kind": layout.regions[item[1]].kind, "text": ""})
            continue
        _, cls, lines = item
        boxes = [b for key in lines for b in dst.get(key, [])]
        if not boxes:
            continue
        x0 = max(0, min(b[0] for b in boxes) - 4)
        y0 = max(0, min(b[1] for b in boxes) - 4)
        x1 = min(img.shape[1], max(b[2] for b in boxes) + 4)
        y1 = min(img.shape[0], max(b[3] for b in boxes) + 4)
        units.append({"type": "para", "cls": cls, "text": ocr(img[y0:y1, x0:x1])})
    return units


def _work(args):
    book, i, cache = args
    f = cache / f"p{i + 1:04d}.json"
    if f.exists():
        return i, json.loads(f.read_text())
    try:
        units = page_units(book, i)
    except Exception as e:  # noqa: BLE001 - one bad page must not stop the run
        units = [{"type": "error", "text": repr(e)}]
    f.write_text(json.dumps(units, ensure_ascii=False))
    return i, units


# --------------------------------------------------------------- compare


class Book:
    def __init__(self, units: list[dict]):
        self.units = units
        self.words: list[str] = []
        self.unit_of: list[int] = []
        for k, u in enumerate(units):
            for w in tokens(u["text"]):
                self.words.append(w)
                self.unit_of.append(k)
        self.grams: dict[tuple, list[int]] = {}
        for j in range(len(self.words) - 2):
            self.grams.setdefault(tuple(self.words[j:j + 3]), []).append(j)

    def locate(self, ws: list[str]) -> int | None:
        votes: Counter = Counter()
        for j in range(len(ws) - 2):
            for pos in self.grams.get(tuple(ws[j:j + 3]), [])[:20]:
                votes[(pos - j) // 25] += 1
        if not votes:
            return None
        return votes.most_common(1)[0][0] * 25


def compare(book: Book, units: list[dict]) -> dict:
    ws, para_of = [], []
    for k, u in enumerate(units):
        if u["type"] == "para":
            for w in tokens(u["text"]):
                ws.append(w)
                para_of.append(k)
    out = {"words": len(ws), "issues": []}
    if len(ws) < 3:
        return out
    start = book.locate(ws)
    if start is None:
        out["issues"].append({"kind": "unlocated", "text": " ".join(ws[:12])})
        out["score"] = 0
        return out
    lo = max(0, start - 40)
    hi = min(len(book.words), start + len(ws) + 60)
    win = book.words[lo:hi]
    sm = difflib.SequenceMatcher(None, ws, win, autojunk=False)
    match: dict[int, int] = {}
    for a, b, n in sm.get_matching_blocks():
        if n < 3:
            continue  # a stray common word ("что", "мне") is no evidence
        for t in range(n):
            match[a + t] = lo + b + t
    if not match:
        return out
    out["matched"] = len(match) / len(ws)
    e0, e1 = min(match.values()), max(match.values())
    out["epub_span"] = [e0, e1]
    issues = out["issues"]
    # OCR errors: between two matched anchors, our unmatched words and the
    # EPUB's unmatched words that read alike (character similarity) are the
    # same text misread, not lost plus extra
    fuzzy_ours: set[int] = set()
    fuzzy_epub: set[int] = set()
    anchors = sorted(match.items())
    edges = [(-1, e0 - 1 - (anchors[0][0]))] + anchors + [(len(ws), e1 + 1 + (len(ws) - 1 - anchors[-1][0]))]
    for (ta, ea), (tb, eb) in zip(edges, edges[1:]):
        ours = list(range(ta + 1, tb))
        theirs = [j for j in range(max(ea + 1, 0), min(eb, len(book.words)))]
        if not ours or not theirs:
            continue
        a = " ".join(ws[t] for t in ours)
        b = " ".join(book.words[j] for j in theirs)
        if difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.6:
            fuzzy_ours.update(ours)
            fuzzy_epub.update(theirs)
    # lost EPUB text inside the span
    got = set(match.values()) | fuzzy_epub
    run: list[int] = []
    for j in range(e0, e1 + 1):
        if j not in got:
            run.append(j)
        else:
            seq = book.words[run[0]:run[-1] + 1] if run else []
            # the EPUB repeats some text (OCR of overlapping pages): a "lost"
            # run that is in our page after all is such a duplicate
            dup = seq and any(ws[q:q + len(seq)] == seq for q in range(len(ws) - len(seq) + 1))
            if len(run) >= 3 and not dup:
                issues.append({"kind": "lost", "n": len(run), "text": " ".join(seq)[:200]})
            run = []
    # extra text of ours (unmatched runs); out of order if found nearby
    run = []
    for t in range(len(ws) + 1):
        if t < len(ws) and t not in match and t not in fuzzy_ours:
            run.append(t)
            continue
        if len(run) >= 3:
            seq = ws[run[0]:run[-1] + 1]
            found = any(win[q:q + len(seq)] == seq for q in range(len(win) - len(seq) + 1))
            grams = [tuple(seq[q:q + 3]) for q in range(len(seq) - 2)]
            elsewhere = grams and 2 * sum(g in book.grams for g in grams) >= len(grams)
            kind = "order" if found else "moved" if elsewhere else "extra"
            if kind == "extra" and all(units[para_of[t]].get("cls") == "caption" for t in run):
                kind = "caption_not_in_epub"  # the EPUB drops most captions
            issues.append({"kind": kind, "n": len(run), "text": " ".join(seq)[:200]})
        run = []
    # paragraph structure and captions
    first_last: dict[int, tuple[int, int]] = {}
    for t, e in sorted(match.items()):
        k = para_of[t]
        f, l = first_last.get(k, (e, e))
        first_last[k] = (min(f, e), max(l, e))
    paras = [k for k, u in enumerate(units) if u["type"] == "para" and k in first_last]
    for k1, k2 in zip(paras, paras[1:]):
        blocks_between = any(units[m]["type"] == "block" for m in range(k1 + 1, k2))
        u1 = book.unit_of[first_last[k1][1]]
        u2 = book.unit_of[first_last[k2][0]]
        if u1 == u2 and not blocks_between:
            issues.append({"kind": "false_break",
                           "text": " ".join(book.words[first_last[k2][0]:first_last[k2][0] + 8])})
    for k in paras:
        es = sorted(e for t, e in match.items() if para_of[t] == k)
        us = [book.unit_of[e] for e in es]
        for a, b, ea in zip(us, us[1:], es[1:]):
            # the EPUB also breaks paragraphs at page breaks and elsewhere;
            # only a dialogue line (starting with a dash) is a sure start
            if (a != b and book.units[a]["type"] == "p" and book.units[b]["type"] == "p"
                    and book.units[b]["text"].lstrip()[:1] in ("—", "–", "-")):
                issues.append({"kind": "missing_break",
                               "text": " ".join(book.words[ea:ea + 8])})
        types = Counter(book.units[u]["type"] for u in us)
        main = types.most_common(1)[0][0] if types else None
        cls = units[k].get("cls")
        if cls == "caption" and main in ("p",) and len(us) >= 3:
            issues.append({"kind": "caption_is_text", "text": " ".join(book.words[es[0]:es[0] + 8])})
        if cls != "caption" and main == "caption" and len(us) >= 3:
            issues.append({"kind": "text_is_caption", "text": " ".join(book.words[es[0]:es[0] + 8])})
    weight = {"lost": 1, "extra": 1, "order": 2, "moved": 0, "caption_not_in_epub": 0, "false_break": 3, "missing_break": 3,
              "caption_is_text": 5, "text_is_caption": 5, "unlocated": 0}
    out["score"] = sum(weight[i["kind"]] * i.get("n", 1) if "n" in i
                       else weight[i["kind"]] for i in issues)
    return out


# ------------------------------------------------------------------ main


def parse_pages(spec: str | None, n: int) -> list[int]:
    if not spec:
        return list(range(n))
    pages = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        pages.extend(range(int(a) - 1, int(b or a)))
    return [p for p in pages if 0 <= p < n]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--book", default=str(ROOT / "dvurog.djvu"))
    ap.add_argument("--epub", default=str(ROOT / "dvurog.epub"))
    ap.add_argument("--pages", help="1-based, e.g. 100-150,200")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=str(ROOT / "reports" / "epub_check"))
    ap.add_argument("--fresh", action="store_true", help="recompute cached OCR")
    args = ap.parse_args(argv)

    out = Path(args.out)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    from page_segmentation.documents import open_document
    n = len(open_document(args.book))
    pages = parse_pages(args.pages, n)
    if args.fresh:
        for i in pages:
            (cache / f"p{i + 1:04d}.json").unlink(missing_ok=True)
    book = Book(epub_units(Path(args.epub)))

    results: dict[int, dict] = {}
    with ProcessPoolExecutor(args.jobs) as ex:
        for done, (i, units) in enumerate(ex.map(_work, [(args.book, i, cache) for i in pages]), 1):
            results[i] = compare(book, units)
            print(f"\r{done}/{len(pages)} pages", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    (out / "results.json").write_text(json.dumps({i + 1: r for i, r in results.items()},
                                                 ensure_ascii=False, indent=1))
    ranked = sorted(results.items(), key=lambda kv: -kv[1].get("score", 0))
    lines = ["# EPUB check", "", f"{len(results)} pages; sorted by score (worst first).", ""]
    totals: Counter = Counter(i["kind"] for r in results.values() for i in r["issues"])
    lines.append("Totals: " + ", ".join(f"{k} {v}" for k, v in totals.most_common()))
    lines.append("")
    for i, r in ranked:
        if not r["issues"]:
            continue
        lines.append(f"## page {i + 1} — score {r.get('score', 0)}, matched {r.get('matched', 0):.0%}")
        for it in r["issues"]:
            n_ = f" ({it['n']} words)" if "n" in it else ""
            lines.append(f"- {it['kind']}{n_}: {it['text']}")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines))
    clean = sum(1 for r in results.values() if not r["issues"])
    print(f"{clean}/{len(results)} pages clean; report: {out / 'report.md'}")


if __name__ == "__main__":
    main()

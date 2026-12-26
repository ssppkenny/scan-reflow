"""Check the reading order and the paragraphs against an independent reader.

Tesseract reads the same (straightened) page image with its own layout
analysis. Every text line of ours is matched with the words Tesseract
found in it. Then
- moved: lines that must be taken out so that the rest comes in the same
  order in both readings (all lines minus the longest common increasing
  sequence); neighbouring ones are one block.
- parted: we start a paragraph inside a sentence: the line begins with a
  small letter and the line before it does not end a sentence (nothing
  stands between them; after a formula a sentence may go on).
- joined: we go on where a paragraph starts: Tesseract starts one, the line
  before ends a sentence, and this one begins with a capital, a digit or a
  dash. Tesseract's paragraphs alone are too often wrong to be counted.

Captions stand beside the text, so their place is a matter of taste: they
are left out, and so are lines Tesseract did not read. Tesseract makes
mistakes too: a difference means "look at this page", not "this is wrong";
what counts is the change against the baseline.

Tesseract's reading is kept in reports/order_check/ocr/ under a hash of the
page image, so later runs are quick and a changed image is read again.

Usage: pixi run check-order [--book dvurog.djvu] [--pages 1-50] [--jobs 1]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "reports" / "order_check"


def read_words(gray) -> list[dict]:
    """Tesseract's words in its reading order: box and paragraph."""
    import cv2
    from page_segmentation.syllables import TESSERACT_LANGUAGES

    key = hashlib.sha256(repr(gray.shape).encode() + gray.tobytes()).hexdigest()[:32]
    cache = OUT / "ocr" / f"{key}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    png = cv2.imencode(".png", gray)[1]
    done = subprocess.run(["tesseract", "stdin", "stdout", "-l", TESSERACT_LANGUAGES, "--psm", "3", "tsv"],
                          input=png.tobytes(), capture_output=True, check=True,
                          env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    words = []
    for row in done.stdout.decode("utf-8", "replace").splitlines()[1:]:
        f = row.split("\t")
        if len(f) == 12 and f[0] == "5" and f[11].strip():
            x, y, w, h = map(int, f[6:10])
            words.append({"box": [x, y, x + w, y + h], "par": [int(f[2]), int(f[3])], "text": f[11]})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(words, ensure_ascii=False))
    return words


def kept_in_order(ranks: list[int]) -> set[int]:
    """Indices of a longest non-decreasing subsequence."""
    tails, last, prev = [], [], []
    for i, r in enumerate(ranks):
        k = bisect_left(tails, r + 1)
        prev.append(last[k - 1] if k else -1)
        if k == len(tails):
            tails.append(r)
            last.append(i)
        else:
            tails[k], last[k] = r, i
    keep, i = set(), last[-1] if last else -1
    while i >= 0:
        keep.add(i)
        i = prev[i]
    return keep


def compare(lines: list[dict], words: list[dict]) -> dict:
    """`lines`: ours in reading order, {"box", "para"}; `words`: see read_words."""
    seen, owner = [], [[] for _ in lines]
    for k, w in enumerate(words):
        x0, y0, x1, y1 = w["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        # the line whose middle is nearest among those the word's centre lies in
        hit = [i for i, l in enumerate(lines)
               if l["box"][0] <= cx <= l["box"][2] and l["box"][1] <= cy <= l["box"][3]]
        if hit:
            owner[min(hit, key=lambda i: abs(cy - (lines[i]["box"][1] + lines[i]["box"][3]) / 2))].append(k)
    for i, own in enumerate(owner):
        if own:
            seen.append((i, own[len(own) // 2], own[0], own[-1]))
    keep = kept_in_order([m for _i, m, _a, _b in seen])
    moved, run = [], []
    for n, (i, *_r) in enumerate(seen):
        if n in keep:
            run = []
            continue
        if not run:
            moved.append(run)
        run.append(i)
    joined, parted = [], []
    rank = {n: r for r, n in enumerate(sorted(range(len(seen)), key=lambda n: seen[n][1]))}
    for n in range(1, len(seen)):
        (i, _m, _a, last), (j, _m2, first, _b) = seen[n - 1], seen[n]
        if j != i + 1 or rank[n] != rank[n - 1] + 1:
            continue
        before, start = words[last]["text"], words[first]["text"].lstrip("«„“\"'([")[:1]
        ended = before.rstrip("»“”\"')]")[-1:] in tuple(".!?…:;")
        step = lines[j]["para"] - lines[i]["para"]
        if step == 1 and start.islower() and not ended:
            parted.append(j)
        elif step == 0 and ended and words[last]["par"] != words[first]["par"] and (
                start.isupper() or start.isdigit() or start in tuple("—–-")):
            joined.append(j)
    say = lambda i: {"box": [int(v) for v in lines[i]["box"]],
                     "text": " ".join(words[k]["text"] for k in owner[i])[:60]}
    return {"lines": len(lines), "read": len(seen),
            "moved": [{**say(m[0]), "lines": len(m)} for m in moved],
            "joined": [say(i) for i in joined], "parted": [say(i) for i in parted]}


def check_page(book: str, i: int) -> dict:
    import numpy as np
    from check_neighbours import _session
    from page_segmentation import reflow as rf
    from page_segmentation.textlayout import CAPTION_KINDS

    a = _session(book).segment(i)
    regions = a.layout.regions
    gaps = rf._word_gaps([ln for r in regions for ln in r.lines])
    lines = []
    for n, item in enumerate(rf._flow(a.layout, False, float(np.median(gaps)) if len(gaps) else 0.0)):
        if item[0] == "para":
            lines += [{"box": regions[ri].lines[li].box, "para": n} for ri, li in item[2]
                      if regions[ri].kind not in CAPTION_KINDS]
    return {"page": i + 1, **compare(lines, read_words(a.image))}


def _work(args) -> dict:
    book, i = args
    try:
        return check_page(book, i)
    except Exception as e:  # noqa: BLE001 - one bad page must not stop the check
        return {"page": i + 1, "error": f"{type(e).__name__}: {e}"}


def main() -> None:
    from check_neighbours import _pages
    from page_segmentation.documents import open_document

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--book", default=str(ROOT / "dvurog.djvu"))
    ap.add_argument("--pages")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pages = _pages(args.pages, len(open_document(args.book)))
    with ProcessPoolExecutor(args.jobs) as ex:
        results = list(ex.map(_work, [(args.book, i) for i in pages]))
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    n = {k: sum(len(r.get(k, [])) for r in results) for k in ("moved", "joined", "parted")}
    lines = ["# Reading-order check", "",
             f"{Path(args.book).name}: {len(results)} pages, {sum(r.get('read', 0) for r in results)} of "
             f"{sum(r.get('lines', 0) for r in results)} lines read by Tesseract.",
             f"Blocks in another place: {n['moved']}; paragraph starts missed: {n['joined']}; "
             f"paragraphs started inside a sentence: {n['parted']}. Pages that failed: {sum('error' in r for r in results)}.", ""]
    for r in results:
        if r.get("error"):
            lines.append(f"- page {r['page']}: ERROR {r['error']}")
        for kind in ("moved", "joined", "parted"):
            for e in r.get(kind, []):
                more = f" ({e['lines']} lines)" if kind == "moved" else ""
                lines.append(f"- page {r['page']} {kind}{more} {e['box']}: {e['text']}")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[2:4]) + f"\nreport: {OUT / 'report.md'}")


if __name__ == "__main__":
    main()

"""Check that the reflow keeps every piece of ink of a DjVu book.

Each page is segmented and reflowed exactly as the app does it (page
width, scale 1). Every connected component of the page's ink must reach
the reflowed page: as part of a placed word (its component labels) or
inside the source box of a placed block (picture, formula, table).

Ignored, and counted apart:
- furniture: components of page numbers and running heads, which the
  reflow leaves out by design;
- specks: components smaller both ways than letters (the Otsu split of
  the log sizes of the page's text glyphs: dots and commas below),
  scan dust, and 1-pixel slivers;
- edge: components touching the page border (scan borders);
- margin: components wholly outside the horizontal span of all regions
  (scan marks along the page edge).

Everything else is "lost". Lost components closer than a line pitch are
grouped; each group is reported with its box, and its crop is saved in
reports/lost_check/crops/ to look at.

Usage: pixi run check-lost [--book dvurog.djvu] [--pages 1-50,77] [--jobs N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "lost_check"

_SESSION = None


def _session(book: str):
    global _SESSION
    if _SESSION is None:
        from page_segmentation.book import BookSession
        from page_segmentation.documents import open_document

        _SESSION = BookSession(open_document(book), BookSession.default_detector())
    return _SESSION


def check_page(book: str, i: int) -> dict:
    import cv2
    import numpy as np
    from page_segmentation import reflow as rf
    from page_segmentation.layout import FURNITURE_KINDS

    s = _session(book)
    a = s.segment(i)
    layout, labels, img = a.layout, a.labels, a.image
    h, w = labels.shape
    n = int(labels.max())
    if n == 0:
        return {"page": i + 1, "lost": [], "furniture": 0, "margin": 0}
    res, _ = s.reflow(a, w, 1.0)

    # component boxes from the label map (label k -> component k - 1)
    boxes = np.zeros((n, 4), dtype=np.int64)
    found = np.zeros(n, dtype=bool)
    ys, xs = np.nonzero(labels)
    lab = labels[ys, xs].astype(np.int64) - 1
    boxes[:, 0] = w
    boxes[:, 1] = h
    np.minimum.at(boxes[:, 0], lab, xs)
    np.minimum.at(boxes[:, 1], lab, ys)
    np.maximum.at(boxes[:, 2], lab, xs + 1)
    np.maximum.at(boxes[:, 3], lab, ys + 1)
    found[np.unique(lab)] = True

    kept = np.zeros(n, dtype=bool)
    furniture = np.zeros(n, dtype=bool)
    for r in layout.regions:
        comps = [c for ln in r.lines for wd in ln.words for g in wd.glyphs for c in g.components]
        if r.kind in FURNITURE_KINDS and comps:
            furniture[np.asarray(comps)] = True
    for r in layout.regions:  # left out on purpose: the sign repeated at a line start
        for ln in r.lines:
            for g in ln.words[0].glyphs[:ln.words[0].repeated] if ln.words else ():
                kept[np.asarray(g.components, dtype=np.int64)] = True
    for p in res.placements:
        if p.word >= 0:
            # a word shows the ink inside the box cut from the page: a piece
            # that belongs to it but lies outside is not seen
            ids = np.asarray(rf._word_components(layout, p), dtype=np.int64)
            x0, y0, x1, y1 = p.src
            seen = ((boxes[ids, 0] >= x0 - 1) & (boxes[ids, 1] >= y0 - 1)
                    & (boxes[ids, 2] <= x1 + 1) & (boxes[ids, 3] <= y1 + 1))
            kept[ids[seen]] = True
            if p.hyphen_dropped:  # left out on purpose: the word is joined
                wd = layout.regions[p.region].lines[p.line].words[p.word]
                kept[np.asarray(wd.glyphs[-1].components, dtype=np.int64)] = True
        else:
            x0, y0, x1, y1 = p.src
            inside = ((boxes[:, 0] >= x0 - 1) & (boxes[:, 1] >= y0 - 1)
                      & (boxes[:, 2] <= x1 + 1) & (boxes[:, 3] <= y1 + 1))
            kept |= inside

    from page_segmentation.metrics import otsu_threshold

    xh = [ln.x_height for r in layout.regions for ln in r.lines if ln.x_height > 0]
    letter_h = float(np.median(xh)) if xh else 0.0
    # a speck is smaller both ways than letters: the Otsu split of the log
    # sizes (longer side) of all glyphs in the page's text lines separates dots and
    # commas from letters of any size (a label set smaller than the body)
    gm = np.asarray([max(g.box[2] - g.box[0], g.box[3] - g.box[1]) for r in layout.regions
                     for ln in r.lines for wd in ln.words for g in wd.glyphs], dtype=np.float64)
    t = otsu_threshold(np.log(gm[gm > 0])) if len(gm) >= 4 else float("nan")
    letter = float(np.exp(t)) if np.isfinite(t) else letter_h
    pitches = [r.line_pitch for r in layout.regions if r.line_pitch > 0]
    pitch = float(np.median(pitches)) if pitches else 2 * letter_h
    bw, bh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    # dust, and 1-pixel slivers (the measurement floor: a scan line)
    speck = ((bw < letter) & (bh < letter)) | (np.minimum(bw, bh) <= 1)
    edge = (boxes[:, 0] <= 0) | (boxes[:, 1] <= 0) | (boxes[:, 2] >= w) | (boxes[:, 3] >= h)
    # ink beside the page number or running head (a digit its box missed)
    # is furniture too
    for r in layout.regions:
        if r.kind in FURNITURE_KINDS:
            x0, y0, x1, y1 = r.box
            gap = np.maximum.reduce([boxes[:, 0] - x1, x0 - boxes[:, 2], boxes[:, 1] - y1, y0 - boxes[:, 3]])
            furniture |= gap <= pitch
    # margin: ink wholly outside the horizontal span of all regions (scan
    # marks along the page edge)
    if layout.regions:
        ex0 = min(r.box[0] for r in layout.regions)
        ex1 = max(r.box[2] for r in layout.regions)
        margin = (boxes[:, 2] <= ex0) | (boxes[:, 0] >= ex1)
        # but not a letter beside a letter shown, in its row ("[" before "10]")
        shown = boxes[kept & (bh >= letter_h / 2)]
        for c in np.nonzero(margin & found & (bh >= letter_h) & (bh <= pitch) & (bw <= 2 * letter_h))[0]:
            b = boxes[c]
            row = 2 * (np.minimum(shown[:, 3], b[3]) - np.maximum(shown[:, 1], b[1])) > shown[:, 3] - shown[:, 1]
            margin[c] = not (row & (np.maximum(shown[:, 0] - b[2], b[0] - shown[:, 2]) <= letter_h)).any()
    else:
        margin = np.zeros(n, dtype=bool)
    if not layout.regions:
        # nothing found on the page (blank, only paper texture): no letter
        # size to tell dust from ink, so flag the page once, to be looked at
        return {"page": i + 1, "lost": [{"box": [0, 0, w, h], "components": n, "crop": ""}],
                "empty": True, "furniture": 0, "margin": 0}
    rest = found & ~kept & ~furniture & ~speck & ~edge
    n_margin = int((rest & margin).sum())
    lost = np.nonzero(rest & ~margin)[0]

    # group lost components closer than a line pitch
    groups: list[list[int]] = []
    for c in lost.tolist():
        b = boxes[c]
        hit = [g for g in groups if any(
            max(boxes[o][0] - b[2], b[0] - boxes[o][2], boxes[o][1] - b[3], b[1] - boxes[o][3]) <= pitch
            for o in g)]
        merged = [c] + [o for g in hit for o in g]
        groups = [g for g in groups if g not in hit] + [merged]
    out = []
    crops = OUT / "crops"
    for k, g in enumerate(sorted(groups, key=lambda g: min(boxes[o][1] for o in g))):
        gb = boxes[np.asarray(g)]
        box = [int(gb[:, 0].min()), int(gb[:, 1].min()), int(gb[:, 2].max()), int(gb[:, 3].max())]
        name = f"p{i + 1:04d}_{k}.png"
        pad = int(pitch)
        y0, y1 = max(0, box[1] - pad), min(h, box[3] + pad)
        x0, x1 = max(0, box[0] - pad), min(w, box[2] + pad)
        crop = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        cv2.rectangle(crop, (box[0] - x0, box[1] - y0), (box[2] - x0, box[3] - y0), (0, 0, 255), 2)
        cv2.imwrite(str(crops / name), crop)
        out.append({"box": box, "components": len(g), "crop": name})
    return {"page": i + 1, "lost": out, "furniture": int(furniture.sum()), "margin": n_margin}


def _pages(spec: str | None, count: int) -> list[int]:
    if not spec:
        return list(range(count))
    pages = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            pages.extend(range(int(a) - 1, int(b)))
        else:
            pages.append(int(part) - 1)
    return [p for p in pages if 0 <= p < count]


def _work(args):
    book, i = args
    try:
        return check_page(book, i)
    except Exception as e:  # report, do not stop the run
        return {"page": i + 1, "error": repr(e), "lost": []}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--book", default=str(ROOT / "dvurog.djvu"))
    ap.add_argument("--pages")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    for f in (OUT / "crops").glob("*.png"):
        f.unlink()
    from page_segmentation.documents import open_document

    count = len(open_document(args.book))
    pages = _pages(args.pages, count)
    with ProcessPoolExecutor(args.jobs) as ex:
        results = list(ex.map(_work, [(args.book, i) for i in pages]))
    results.sort(key=lambda r: r["page"])
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    bad = [r for r in results if r["lost"] or r.get("error")]
    lines = ["# Lost ink check", "",
             f"{Path(args.book).name}: {len(results)} pages; {len(results) - len(bad)} keep all their ink.",
             f"Not counted: {sum(r.get('margin', 0) for r in results)} margin marks outside all "
             f"regions, {sum(r.get('furniture', 0) for r in results)} pieces of page numbers/heads.", ""]
    for r in bad:
        if r.get("error"):
            lines.append(f"- page {r['page']}: ERROR {r['error']}")
            continue
        parts = ", ".join(f"{g['box']} ({g['components']}) crops/{g['crop']}" for g in r["lost"])
        lines.append(f"- page {r['page']}: {len(r['lost'])} lost group(s): {parts}")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print(f"{len(results) - len(bad)}/{len(results)} pages keep all their ink; report: {OUT / 'report.md'}")


if __name__ == "__main__":
    main()

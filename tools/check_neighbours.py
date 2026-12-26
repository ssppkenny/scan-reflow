"""Check that ink close together on the page stays close together in the reflow.

Each page is segmented and reflowed exactly as the app does it (page
width, scale 1). Neighbours are taken from the area Voronoi diagram of
the page's connected components (Kise, Sato, Iwata, CVIU 1998): every
background pixel belongs to its nearest component, and two components are
neighbours where their territories touch. Their gap d is the shortest
border-to-border distance through that boundary.

Units come from the page, as in Kise et al.: the histogram of neighbour
gaps (1-px bins, smoothed) has its two largest peaks at the character gap
v1 and the line gap v2; T_d1 = v1, and T_d2 is where the histogram falls
to t * f(v2) beyond v2 (t = 0.34, the paper's value; results were the same
for 0.13..0.75).

Checks, per pair of components that the reflow placed in different units
(a unit is one placed word or one placed block):
- tight: d <= T_d1 on the page (pieces as close as letters in a word: a
  fraction and its bar, a letter and its accent, a label touching its
  picture, two parts of one drawing). Their output gap, measured back in
  page pixels, must stay within T_d2. Otherwise the pair was torn apart.
- stacked: a fraction bar (a rule thinner than a letter, at least a letter
  wide, with ink right above and right below it whose words fit within its
  span: numerator and denominator, not a word of the line above a root's
  bar) and a piece over or under
  it, overlapping by half the narrower width, with d < (v1 + v2) / 2
  (nearer the character gap than the line gap): the same rule.
  Across two text lines only a fraction bar binds: a descender touching a
  capital or an accent of the line below (tight leading) is not bound,
  lines re-wrap.
- overlap: two units whose source boxes did not overlap must not overlap
  in the output (things far apart that became one).
- split / merge, counted apart (Shafait, Keysers, Breuel, TPAMI 2008: one
  score for both hides one behind the other): the gaps between
  neighbouring pieces of ink in a row, in letter heights, fall into letter
  gaps and word gaps (Otsu on log gaps, straight from the components, not
  the layout's own threshold). A split is a word boundary placed at a gap
  within the lower three quarters of the letter gaps; a merge is a word
  holding a gap within the upper three quarters of the word gaps. Gaps in between are
  doubtful and not counted. Letter-spaced words (most of their gaps are
  word gaps) are no merges, nor are quotes, stops and footnote marks set
  off from their word by a thin space.

A page fails on any violation; the report lists the worst pairs with
crops of the source and of the output.

Usage: pixi run check-neighbours [--book dvurog.djvu] [--pages 1-50] [--jobs N]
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
OUT = ROOT / "reports" / "neighbour_check"
T_KISE = 0.34  # Kise et al. (1998), Eq. 11; insensitive over 0.13..0.75

_SESSION = None


def _session(book: str):
    global _SESSION
    if _SESSION is None:
        from page_segmentation.book import BookSession
        from page_segmentation.documents import open_document

        _SESSION = BookSession(open_document(book), BookSession.default_detector())
    return _SESSION


def voronoi_pairs(labels):
    """Neighbouring components of the area Voronoi diagram and their gaps.

    Returns (a, b, d): component indices (label - 1, a < b) and the
    border-to-border gap in pixels."""
    import cv2
    import numpy as np

    ink = labels > 0
    # distance of every pixel to the nearest ink pixel, and which ink
    # connected component that pixel belongs to
    dist, vlab = cv2.distanceTransformWithLabels(
        (~ink).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL)
    # map the transform's pixel labels to our component labels
    n_l = int(vlab.max()) + 1
    owner = np.zeros(n_l, dtype=np.int64)
    owner[vlab[ink]] = labels[ink]
    terr = owner[vlab]  # territory: component label of the nearest ink pixel
    a_list, b_list, d_list = [], [], []
    for sl_a, sl_b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                       ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        ta, tb = terr[sl_a], terr[sl_b]
        m = (ta != tb) & (ta > 0) & (tb > 0)
        a_list.append(np.minimum(ta[m], tb[m]))
        b_list.append(np.maximum(ta[m], tb[m]))
        d_list.append(dist[sl_a][m] + dist[sl_b][m])
    a = np.concatenate(a_list)
    b = np.concatenate(b_list)
    d = np.concatenate(d_list).astype(np.float64)
    if len(a) == 0:
        return a, b, d
    key = a * (int(labels.max()) + 1) + b
    order = np.lexsort((d, key))
    key, a, b, d = key[order], a[order], b[order], d[order]
    first = np.ones(len(key), dtype=bool)
    first[1:] = key[1:] != key[:-1]
    # gap: distances of the two boundary pixels to their components, minus
    # the one pixel step between them counted twice
    return a[first] - 1, b[first] - 1, np.maximum(d[first] - 1.0, 0.0)


def kise_units(d):
    """v1, v2, T_d1, T_d2 from the histogram of neighbour gaps (Kise et al.)."""
    import numpy as np

    if len(d) < 10:
        return None
    top = int(np.ceil(np.percentile(d, 99))) + 2
    h = np.bincount(np.clip(np.round(d).astype(int), 0, top), minlength=top + 1).astype(np.float64)
    # smoothing: moving average over 2w+1 bins, w = 2 at 300 dpi (Eq. 10)
    k = np.ones(5) / 5.0
    f = np.convolve(h, k, mode="same")
    peaks = [i for i in range(1, len(f) - 1) if f[i] > f[i - 1] and f[i] >= f[i + 1]]
    if len(peaks) < 2:
        return None
    p1, p2 = sorted(sorted(peaks, key=lambda i: -f[i])[:2])
    v1, v2 = float(p1), float(p2)
    target = T_KISE * f[p2]
    td2 = float(len(f) - 1)
    for i in range(p2, len(f) - 1):
        if f[i + 1] <= target:
            # linear interpolation between bins i and i+1 (Eq. 12)
            td2 = i + (f[i] - target) / max(f[i] - f[i + 1], 1e-9)
            break
    return v1, v2, v1, td2


def ink_gaps(boxes, text, line_id):
    """Upper quartile of the letter gaps and lower quartile of the word gaps
    of the page's text ink, in letter heights; None when the gaps do not form two groups."""
    import numpy as np
    from page_segmentation.metrics import otsu_threshold, row_neighbour_gaps

    rel = []
    for l in np.unique(line_id[text]):
        b = boxes[text & (line_id == l)]
        h = float(np.median(b[:, 3] - b[:, 1]))
        b = b[b[:, 3] - b[:, 1] >= h / 2]  # majority size: no dots, commas
        g = row_neighbour_gaps(b)
        rel.append(g[g > 0] / h)
    rel = np.concatenate(rel) if rel else np.empty(0)
    t = otsu_threshold(np.log(rel)) if len(rel) >= 4 else float("nan")
    if not np.isfinite(t):
        return None
    low = rel <= np.exp(t)
    return float(np.percentile(rel[low], 75)), float(np.percentile(rel[~low], 25))


def word_errors(layout, boxes, typical, skip_kinds):
    """(splits, merges) of the layout's words against the ink's own gaps."""
    import numpy as np

    from page_segmentation.textlayout import _mark_kind

    letter, word = typical
    splits, merges = [], []
    for r in layout.regions:
        if r.kind in skip_kinds:
            continue
        for ln in r.lines:
            comps = [c for wd in ln.words for g in wd.glyphs for c in g.components]
            h = float(np.median(boxes[comps, 3] - boxes[comps, 1]))
            for a, b in zip(ln.words, ln.words[1:]):
                gap = (b.box[0] - a.box[2]) / h
                if gap <= letter:
                    splits.append({"gap": round(gap, 2), "box": [int(v) for v in (
                        a.box[0], min(a.box[1], b.box[1]), b.box[2], max(a.box[3], b.box[3]))]})
            for wd in ln.words:
                glyphs = list(wd.glyphs)
                for end in (0, -1):
                    while glyphs and _mark_kind(glyphs[end], ln.baseline, ln.x_height):
                        glyphs.pop(end)
                gb = np.array([g.box for g in glyphs], dtype=np.float64)
                if len(gb) < 2:
                    continue
                gaps = (gb[1:, 0] - np.maximum.accumulate(gb[:, 2])[:-1]) / h
                wide = gaps >= word
                if wide.any() and 2 * int(wide.sum()) <= len(gaps):
                    merges.append({"gap": round(float(gaps.max()), 2), "box": [int(v) for v in wd.box]})
    return splits, merges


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
        return {"page": i + 1, "units": None, "tight": [], "overlap": []}
    res, out_img = s.reflow(a, w, 1.0)

    ys, xs = np.nonzero(labels)
    lab = labels[ys, xs].astype(np.int64) - 1
    boxes = np.zeros((n, 4), dtype=np.float64)
    boxes[:, 0] = w
    boxes[:, 1] = h
    np.minimum.at(boxes[:, 0], lab, xs)
    np.minimum.at(boxes[:, 1], lab, ys)
    np.maximum.at(boxes[:, 2], lab, xs + 1)
    np.maximum.at(boxes[:, 3], lab, ys + 1)

    # placement unit of every component and its destination box
    unit = np.full(n, -1, dtype=np.int64)
    dst = np.zeros((n, 4), dtype=np.float64)
    scale = np.ones(n, dtype=np.float64)
    text_comps = np.zeros(n, dtype=bool)
    for r in layout.regions:
        for ln in r.lines:
            for wd in ln.words:
                for g in wd.glyphs:
                    text_comps[np.asarray(g.components, dtype=np.int64)] = True
    for k, p in enumerate(res.placements):
        sx0, sy0, sx1, sy1 = p.src
        dx0, dy0, dx1, dy1 = p.dst
        fx = (dx1 - dx0) / max(sx1 - sx0, 1)
        fy = (dy1 - dy0) / max(sy1 - sy0, 1)
        if p.word >= 0:
            comps = np.asarray(rf._word_components(layout, p), dtype=np.int64)
        else:
            inside = ((boxes[:, 0] >= sx0 - 1) & (boxes[:, 1] >= sy0 - 1)
                      & (boxes[:, 2] <= sx1 + 1) & (boxes[:, 3] <= sy1 + 1) & ~text_comps)
            comps = np.nonzero(inside & (unit < 0))[0]
        if len(comps) == 0:
            continue
        unit[comps] = k
        b = boxes[comps]
        dst[comps] = np.stack([dx0 + (b[:, 0] - sx0) * fx, dy0 + (b[:, 1] - sy0) * fy,
                               dx0 + (b[:, 2] - sx0) * fx, dy0 + (b[:, 3] - sy0) * fy], axis=1)
        scale[comps] = (fx + fy) / 2.0

    pa, pb, d = voronoi_pairs(labels)
    units = kise_units(d)
    result = {"page": i + 1, "units": None, "tight": [], "overlap": []}
    if units is None:
        return result
    v1, v2, td1, td2 = units
    result["units"] = [round(float(v), 1) for v in (v1, v2, td1, td2)]

    # source line of every text component, and the page's letter size: the
    # Otsu split of the log sizes (longer side) of the glyphs in its lines
    from page_segmentation.metrics import otsu_threshold

    line_id = np.full(n, -1, dtype=np.int64)
    sizes = []
    lid = 0
    for r in layout.regions:
        for ln in r.lines:
            for wd in ln.words:
                for g in wd.glyphs:
                    line_id[np.asarray(g.components, dtype=np.int64)] = lid
                    sizes.append(max(g.box[2] - g.box[0], g.box[3] - g.box[1]))
            lid += 1
    gs = np.asarray(sizes, dtype=np.float64)
    t = otsu_threshold(np.log(gs[gs > 0])) if len(gs) >= 4 else float("nan")
    letter = float(np.exp(t)) if np.isfinite(t) else v2
    bh = boxes[:, 3] - boxes[:, 1]

    furniture = np.zeros(n, dtype=bool)
    for r in layout.regions:
        if r.kind in FURNITURE_KINDS:
            for ln in r.lines:
                for wd in ln.words:
                    for g in wd.glyphs:
                        furniture[np.asarray(g.components, dtype=np.int64)] = True

    # tight pairs placed in different units
    # stacked pairs: one piece thinner than a letter (a fraction bar, an
    # accent, a dot) over or under the other, overlapping it horizontally
    # by half the narrower width, nearer the character gap than the line
    # gap (d < (v1 + v2) / 2): the parts of a fraction, a letter and its
    # mark. They bind as tight pairs do.
    ova = np.minimum(boxes[pa, 2], boxes[pb, 2]) - np.maximum(boxes[pa, 0], boxes[pb, 0])
    narrow = np.minimum(boxes[pa, 2] - boxes[pa, 0], boxes[pb, 2] - boxes[pb, 0])
    # the thin piece is a rule at least as wide as its partner (a fraction
    # bar over its digits); a period or a superscript over the next line's
    # letter is narrower than that letter, and an accent sits on its own
    # letter (same word: same unit)
    # A fraction bar is a rule (thinner than a letter, at least a letter
    # wide) with ink both above and below it (numerator and denominator):
    # a footnote rule has text on one side only, a breve or a comma is
    # narrower than a letter.
    bw = boxes[:, 2] - boxes[:, 0]
    near = (ova >= 0.5 * narrow) & (d < (v1 + v2) / 2.0)
    rule = (bh < letter) & (bw >= letter)
    cya = (boxes[:, 1] + boxes[:, 3]) / 2.0
    above = np.zeros(n, dtype=bool)
    below = np.zeros(n, dtype=bool)
    # the numerator and the denominator fit within the bar's span (plus a
    # letter); a word of the line above a root's bar runs past its ends
    usrc = np.array([p.src for p in res.placements], dtype=np.float64) \
        if res.placements else np.zeros((0, 4))
    ux0 = np.where(unit >= 0, usrc[np.maximum(unit, 0), 0] if len(usrc) else 0, boxes[:, 0])
    ux1 = np.where(unit >= 0, usrc[np.maximum(unit, 0), 2] if len(usrc) else 0, boxes[:, 2])
    for x, y in ((pa, pb), (pb, pa)):
        fits = (ux0[y] >= boxes[x, 0] - letter) & (ux1[y] <= boxes[x, 2] + letter)
        m = near & rule[x] & fits
        np.logical_or.at(above, x[m & (cya[y] < cya[x])], True)
        np.logical_or.at(below, x[m & (cya[y] > cya[x])], True)
    bar = rule & above & below
    stack = near & (bar[pa] | bar[pb])
    sel = ((d <= td1) | stack) & (unit[pa] >= 0) & (unit[pb] >= 0) & (unit[pa] != unit[pb]) \
        & ~furniture[pa] & ~furniture[pb]
    # across two text lines only a fraction bar binds: a descender touching
    # a capital or an accent of the line below (tight leading) is not
    # bound, lines re-wrap
    cross = (line_id[pa] >= 0) & (line_id[pb] >= 0) & (line_id[pa] != line_id[pb])
    sel &= ~(cross & ~stack)
    ta, tb, td = pa[sel], pb[sel], d[sel]
    A, B = dst[ta], dst[tb]
    z = (scale[ta] + scale[tb]) / 2.0
    gx = np.maximum(np.maximum(A[:, 0] - B[:, 2], B[:, 0] - A[:, 2]), 0)
    gy = np.maximum(np.maximum(A[:, 1] - B[:, 3], B[:, 1] - A[:, 3]), 0)
    out_gap = np.hypot(gx, gy) / z
    bad = out_gap > td2
    tight = sorted(
        ({"a": int(x), "b": int(y), "gap": float(g0), "out_gap": float(g1)}
         for x, y, g0, g1 in zip(ta[bad], tb[bad], td[bad], out_gap[bad])),
        key=lambda e: -e["out_gap"])

    typical = ink_gaps(boxes, line_id >= 0, line_id)
    if typical is not None:
        result["split"], result["merge"] = word_errors(layout, boxes, typical, FURNITURE_KINDS)

    # units that overlap in the output but not on the page
    pl = res.placements
    overlap = []
    for k1 in range(len(pl)):
        for k2 in range(k1 + 1, len(pl)):
            d1, d2 = pl[k1].dst, pl[k2].dst
            ix = min(d1[2], d2[2]) - max(d1[0], d2[0])
            iy = min(d1[3], d2[3]) - max(d1[1], d2[1])
            if ix <= 1 or iy <= 1:
                continue
            s1, s2 = pl[k1].src, pl[k2].src
            if min(s1[2], s2[2]) > max(s1[0], s2[0]) and min(s1[3], s2[3]) > max(s1[1], s2[1]):
                continue  # overlapped on the page already
            overlap.append({"u1": k1, "u2": k2, "area": int(ix * iy)})
    overlap.sort(key=lambda e: -e["area"])

    # crops of the worst tight pairs: page (red pair) | output (red boxes)
    crops = OUT / "crops"
    pad = int(round(v2 * 2 + 20))
    for k, e in enumerate(tight[:5]):
        sb = np.vstack([boxes[e["a"]], boxes[e["b"]]])
        x0, y0 = int(max(0, sb[:, 0].min() - pad)), int(max(0, sb[:, 1].min() - pad))
        x1, y1 = int(min(w, sb[:, 2].max() + pad)), int(min(h, sb[:, 3].max() + pad))
        src = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        for c in (e["a"], e["b"]):
            bx = boxes[c].astype(int)
            cv2.rectangle(src, (bx[0] - x0, bx[1] - y0), (bx[2] - x0, bx[3] - y0), (0, 0, 255), 1)
        db = np.vstack([dst[e["a"]], dst[e["b"]]])
        oh, ow = out_img.shape[:2]
        X0, Y0 = int(max(0, db[:, 0].min() - pad)), int(max(0, db[:, 1].min() - pad))
        X1, Y1 = int(min(ow, db[:, 2].max() + pad)), int(min(oh, db[:, 3].max() + pad))
        dsti = cv2.cvtColor(out_img[Y0:Y1, X0:X1], cv2.COLOR_GRAY2BGR) if Y1 > Y0 and X1 > X0 \
            else np.full((10, 10, 3), 255, np.uint8)
        for c in (e["a"], e["b"]):
            bx = dst[c].astype(int)
            cv2.rectangle(dsti, (bx[0] - X0, bx[1] - Y0), (bx[2] - X0, bx[3] - Y0), (0, 0, 255), 1)
        hh = max(src.shape[0], dsti.shape[0])
        canvas = np.full((hh, src.shape[1] + dsti.shape[1] + 10, 3), 255, np.uint8)
        canvas[:src.shape[0], :src.shape[1]] = src
        canvas[:dsti.shape[0], src.shape[1] + 10:] = dsti
        name = f"p{i + 1:04d}_{k}.png"
        cv2.imwrite(str(crops / name), canvas)
        e["crop"] = name
        e["box"] = [int(v) for v in sb.min(axis=0)[:2]] + [int(v) for v in sb.max(axis=0)[2:]]
    result["tight"] = tight
    result["overlap"] = overlap
    return result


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
        import traceback
        return {"page": i + 1, "error": repr(e) + traceback.format_exc()[-400:], "tight": [], "overlap": []}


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
    bad = [r for r in results if r["tight"] or r["overlap"] or r.get("error")]
    bad.sort(key=lambda r: -(len(r["tight"]) + len(r["overlap"])))
    lines = ["# Neighbour check", "",
             f"{Path(args.book).name}: {len(results)} pages; {len(results) - len(bad)} keep their neighbours.",
             f"Torn tight pairs: {sum(len(r['tight']) for r in results)}; "
             f"overlapping units: {sum(len(r['overlap']) for r in results)}.",
             f"Words split inside: {sum(len(r.get('split', [])) for r in results)}; "
             f"words merged: {sum(len(r.get('merge', [])) for r in results)}.", ""]
    for kind in ("split", "merge"):
        worst = sorted((r for r in results if r.get(kind)), key=lambda r: -len(r[kind]))
        lines.append(f"- {kind}s on {len(worst)} pages, most: "
                     + ", ".join(f"{r['page']} ({len(r[kind])})" for r in worst[:20]))
    lines.append("")
    for r in bad:
        if r.get("error"):
            lines.append(f"- page {r['page']}: ERROR {r['error']}")
            continue
        worst = ", ".join(f"{e.get('box')} gap {e['gap']:.0f}->{e['out_gap']:.0f} crops/{e.get('crop')}"
                          for e in r["tight"][:3])
        lines.append(f"- page {r['page']} (units v1,v2,Td1,Td2 = {r['units']}): "
                     f"{len(r['tight'])} torn, {len(r['overlap'])} overlaps. {worst}")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print(f"{len(results) - len(bad)}/{len(results)} pages keep their neighbours; report: {OUT / 'report.md'}")


if __name__ == "__main__":
    main()

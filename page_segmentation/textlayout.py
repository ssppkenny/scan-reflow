"""Text structure of a page: regions -> lines -> words -> glyphs, in reading order.

Input is a straightened grayscale page and its layout regions (from
:mod:`page_segmentation.layout`). Every ink connected component of the
page is assigned to at most one region. In text regions components are
grouped into text lines (horizontal smearing plus a same-row closure),
small marks (dots, accents, sub/superscripts, fraction parts) are
attached to their line, stacked pieces are merged into glyphs (``i`` +
dot, ``ё``, ``й``, a fraction), and glyphs are split into words.

Every threshold comes from statistics measured on the page and on each
region (:mod:`page_segmentation.metrics`): character-size range, the
letter/word gap split, the word-gap fence, the line pitch, the line
height and the whitespace between lines. Each text region is measured
on its own, because captions, footnotes and headings use other fonts.

Boxes are ``(x0, y0, x1, y1)`` in page pixels with exclusive ``x1``/``y1``.
Glyphs keep the connected-component label ids of the page label map
returned by :func:`analyze_page`, so a renderer can copy exactly the
pixels of a word without pieces of neighbouring lines.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from page_segmentation.layout import Region
from page_segmentation.metrics import (
    PageMetrics,
    line_pitch_from_profile,
    otsu_threshold,
    page_metrics,
)

__all__ = [
    "Glyph", "Word", "Line", "RegionLayout", "PageLayout",
    "analyze_page", "xy_cut_order", "word_gap_threshold", "line_pitch_from_profile",
]

Box = tuple[int, int, int, int]


@dataclass
class Glyph:
    box: Box
    components: list[int]  # label ids in the page label map


@dataclass
class Word:
    box: Box
    glyphs: list[Glyph]


@dataclass
class Line:
    box: Box
    baseline: tuple[float, float]  # (slope, intercept): y = slope * x + intercept
    x_height: float
    words: list[Word]

    def baseline_at(self, x: float) -> float:
        return self.baseline[0] * x + self.baseline[1]


@dataclass
class RegionLayout:
    box: Box
    kind: str
    score: float
    is_text: bool
    lines: list[Line] = field(default_factory=list)
    line_pitch: float = 0.0  # baseline-to-baseline distance (0 if unknown)


@dataclass
class PageLayout:
    width: int
    height: int
    regions: list[RegionLayout]  # in reading order

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "PageLayout":
        def box(b):
            return tuple(int(v) for v in b)

        regions = []
        for r in d["regions"]:
            lines = [
                Line(
                    box(ln["box"]), tuple(float(v) for v in ln["baseline"]),
                    float(ln["x_height"]),
                    [
                        Word(box(w["box"]), [Glyph(box(g["box"]), [int(c) for c in g["components"]])
                                             for g in w["glyphs"]])
                        for w in ln["words"]
                    ],
                )
                for ln in r["lines"]
            ]
            regions.append(RegionLayout(box(r["box"]), r["kind"], float(r["score"]),
                                        bool(r["is_text"]), lines,
                                        float(r.get("line_pitch", 0.0))))
        return cls(int(d["width"]), int(d["height"]), regions)

    @classmethod
    def from_json(cls, s: str) -> "PageLayout":
        return cls.from_dict(json.loads(s))

    def glyphs_in_order(self):
        """Yield ``(region_index, line_index, word_index, glyph)`` in reading order."""
        for ri, r in enumerate(self.regions):
            for li, ln in enumerate(r.lines):
                for wi, w in enumerate(ln.words):
                    for g in w.glyphs:
                        yield ri, li, wi, g


# --------------------------------------------------------------------------
# small helpers

def _union(boxes) -> Box:
    b = np.asarray(boxes)
    return (int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max()))


def _stats_boxes(stats: np.ndarray) -> np.ndarray:
    """cv2 stats rows -> (x0, y0, x1, y1) int array."""
    x, y, w, h = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
    return np.stack([x, y, x + w, y + h], axis=1).astype(np.int64)


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


# --------------------------------------------------------------------------
# reading order of regions

def xy_cut_order(boxes: list[Box]) -> list[int]:
    """Reading order of boxes (Breuel 2003, "High performance document
    layout analysis"), by topological sort of two rules:

    1. If ``a`` and ``b`` overlap horizontally, the upper one comes first.
    2. If ``a`` is entirely left of ``b`` and they are side by side, ``a``
       comes first unless some ``c`` lies vertically between them and
       overlaps both horizontally (a full-width line between a column and
       the next block).
    3. If the left box lies entirely below the right one, it comes first
       only with column evidence: other content of its own column between
       them (a figure above its caption). Otherwise the page is one
       column there and the upper box comes first (a centred formula
       above a short line).

    Unlike a recursive XY-cut it needs no clean whitespace cuts, so boxes
    that overlap by a descender still order correctly. Ties (and any
    cycle) are broken top to bottom, left to right. The name is kept for
    compatibility.
    """
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    b = [tuple(float(v) for v in bx) for bx in boxes]
    cy = [(bx[1] + bx[3]) / 2 for bx in b]

    def xov(i, j):
        return min(b[i][2], b[j][2]) - max(b[i][0], b[j][0]) > 0

    def left_first(a, r):
        """Order of `a` (entirely left) and `r` (entirely right)."""
        if b[a][3] <= b[r][1]:  # the left box is also higher: it comes first
            return True
        if b[r][3] <= b[a][1]:
            # the right box is higher: columns only if the left box's column
            # holds other content between them (a figure above a caption);
            # otherwise one column, read top to bottom
            lo, hi = b[r][3], b[a][1]

            def beside(k, m):
                """vertically overlapping, but not on one row (overlap less
                than half of the taller box: a figure beside a text block,
                not a label beside its formula)"""
                ov = min(b[k][3], b[m][3]) - max(b[k][1], b[m][1])
                return 0 < ov < 0.5 * max(b[k][3] - b[k][1], b[m][3] - b[m][1])

            return any(xov(k, a) and not xov(k, r) and (lo <= cy[k] <= hi or beside(k, r))
                       for k in range(n) if k not in (a, r))
        # side by side (Breuel's rule 2): left first unless some box
        # between them vertically spans both
        lo, hi = min(cy[a], cy[r]), max(cy[a], cy[r])
        return not any(lo < cy[k] < hi and xov(k, a) and xov(k, r)
                       for k in range(n) if k not in (a, r))

    def before(i, j):
        if xov(i, j):
            return cy[i] < cy[j]
        if b[i][2] <= b[j][0]:
            return left_first(i, j)
        if b[j][2] <= b[i][0]:
            return not left_first(j, i)
        return False

    succ = [[j for j in range(n) if j != i and before(i, j)] for i in range(n)]
    indeg = [0] * n
    for i in range(n):
        for j in succ[i]:
            indeg[j] += 1
    key = lambda i: (b[i][1], b[i][0])  # noqa: E731
    done, order = [False] * n, []
    while len(order) < n:
        ready = [i for i in range(n) if not done[i] and indeg[i] == 0]
        if not ready:  # cycle: take the top-left remaining box
            ready = [i for i in range(n) if not done[i]]
        i = min(ready, key=key)
        done[i] = True
        order.append(i)
        for j in succ[i]:
            indeg[j] -= 1
    return order


# --------------------------------------------------------------------------
# words

def word_gap_threshold(rel_gaps) -> float:
    """Word-gap threshold in x-height units from pooled glyph gaps.

    `rel_gaps` are gaps between neighbouring glyphs of each line divided
    by that line's x-height (so different fonts can be pooled). The split
    is Otsu's threshold of log(1 + gap): the log compresses the long tail
    of stretched justified spaces, the 1 + keeps near-zero letter gaps
    from forming a tail of their own. Non-positive gaps (touching or
    kerned letters) are letter gaps. NaN with fewer than two positive gaps.
    """
    g = np.asarray(rel_gaps, dtype=np.float64)
    g = g[g > 0]
    if len(g) < 2:
        return float("nan")
    t = otsu_threshold(np.log1p(g))
    return float(np.expm1(t)) if np.isfinite(t) else float("nan")


# --------------------------------------------------------------------------
# measuring

def _profile(labels: np.ndarray, ids: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Ink per row of the given components, over their vertical extent."""
    if len(ids) == 0:
        return np.zeros(0)
    y0, y1 = int(boxes[ids, 1].min()), int(boxes[ids, 3].max())
    x0, x1 = int(boxes[ids, 0].min()), int(boxes[ids, 2].max())
    return np.isin(labels[y0:y1, x0:x1], ids + 1).sum(axis=1)


def _measure(ids: np.ndarray, boxes: np.ndarray, labels: np.ndarray, groups=None) -> PageMetrics | None:
    """Two-pass metrics: size and gaps first, then the pitch from the
    row profile of the character-sized components."""
    if len(ids) == 0:
        return None
    g = None if groups is None else np.asarray(groups)
    m0 = page_metrics(boxes[ids], g)
    if m0 is None:
        return None
    hs = boxes[ids, 3] - boxes[ids, 1]
    chars = ids[m0.is_char(hs)]
    return page_metrics(boxes[ids], g, _profile(labels, chars, boxes))


@dataclass(frozen=True)
class _LineGeometry:
    pitch: float        # line pitch (0 if unknown)
    height: float       # typical line height (top of ascenders to bottom of descenders)

    @property
    def accent_limit(self) -> float:
        """Largest vertical gap between a mark and its own line: half the
        whitespace between lines (a mark belongs to the nearer line). With
        a single line there is no neighbour to confuse it with."""
        if self.pitch > self.height:
            return (self.pitch - self.height) / 2
        return float("inf") if self.pitch <= 0 else 0.0


# --------------------------------------------------------------------------
# the analysis

def _fit_baseline(glyph_boxes: np.ndarray, is_char: np.ndarray) -> tuple[float, float]:
    """Baseline through the bottoms of character glyphs, descenders excluded.

    Descenders are always a minority of a line's letters, so the glyphs
    whose bottoms are at or above the median bottom rest on the baseline.
    Slope by Theil–Sen (median of pairwise slopes), intercept by median.
    """
    gb = glyph_boxes[is_char] if is_char.any() else glyph_boxes
    xs = (gb[:, 0] + gb[:, 2]) / 2.0
    ys = gb[:, 3].astype(np.float64)
    keep = ys <= np.median(ys)
    xs, ys = xs[keep], ys[keep]
    a = 0.0
    if len(xs) >= 2:
        dx = xs[None, :] - xs[:, None]
        dy = ys[None, :] - ys[:, None]
        ok = dx > 0
        if ok.any():
            a = float(np.median(dy[ok] / dx[ok]))
    b = float(np.median(ys - a * xs))
    return a, b


def _x_height(glyph_boxes: np.ndarray, is_char: np.ndarray, base) -> float:
    """x-height: the lower of the two height classes above the baseline
    (x-height letters vs. letters with ascenders), split by Otsu."""
    gb = glyph_boxes[is_char] if is_char.any() else glyph_boxes
    cx = (gb[:, 0] + gb[:, 2]) / 2.0
    d = (base[0] * cx + base[1]) - gb[:, 1]
    d = d[d > 0]
    if len(d) == 0:
        return float(np.median(gb[:, 3] - gb[:, 1]))
    t = otsu_threshold(d)
    low = d[d <= t] if np.isfinite(t) else d
    return float(np.median(low))


def _assign_components(boxes: np.ndarray, regions: list[Region]) -> np.ndarray:
    """Region index for every component (centre inside; smallest region wins), -1 if none."""
    n = len(boxes)
    owner = np.full(n, -1, dtype=np.int64)
    if n == 0 or not regions:
        return owner
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    best_area = np.full(n, np.inf)
    for ri, r in enumerate(regions):
        x0, y0, x1, y1 = r.box
        inside = (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1) & (r.area < best_area)
        owner[inside] = ri
        best_area[inside] = r.area
    return owner


def _odd(v: float) -> int:
    return max(1, int(round(v))) | 1


def _recover_missed_text(ink_labels, boxes, owner, pm: PageMetrics):
    """Text regions for text the detector did not cover (a missed
    footnote, last line, or a lone short word between two boxes).

    Unassigned components no taller than a character are smeared by the
    word-gap fence horizontally and by the line pitch vertically, so a
    paragraph becomes one blob; blobs holding at least one character-
    sized component become text regions. Returns ``(regions, members)``.
    """
    hs = boxes[:, 3] - boxes[:, 1]
    cand = np.nonzero((owner < 0) & (hs <= pm.char_hi))[0]
    if len(cand) == 0:
        return [], []
    mask = np.isin(ink_labels, cand + 1)
    ky = _odd(pm.pitch) if pm.pitch > 0 else _odd(pm.char_h)
    merged = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((ky, _odd(pm.word_gap_hi)), np.uint8))
    _n, blab, _st, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    pairs = np.unique(np.stack([blab[mask], ink_labels[mask] - 1], axis=1), axis=0)
    groups: dict[int, list[int]] = {}
    for b, c in pairs.tolist():
        groups.setdefault(b, []).append(c)
    text_owned = boxes[owner >= 0]
    regions, members = [], []
    for comps in groups.values():
        ids = np.array(sorted(comps))
        if not pm.is_char(hs[ids]).any():
            continue  # specks and dots with no letter: noise
        letters = ids[pm.is_char(hs[ids])]
        in_text_row = any(_same_row(boxes[c], t) for c in letters for t in text_owned)
        has_word = any(_same_row(boxes[a], boxes[b]) for k, a in enumerate(letters)
                       for b in letters[k + 1:])
        if not (in_text_row or has_word):
            # a lone mark is text only in a row of text (the short word "с"
            # between two detector boxes); alone in a margin or corner, a
            # group needs at least two letters side by side (a word)
            continue
        regions.append(Region(_union(boxes[ids]), "text", 0.0))
        members.append(ids)
    return regions, members


def _split_merged_blob(comps: list[int], boxes: np.ndarray, rows: np.ndarray,
                       y_offset: int, geo: _LineGeometry) -> list[list[int]]:
    """Split the components of a blob that spans several text lines
    (a descender touching the next line's ascender) at the emptiest rows
    of its projection profile, one cut per extra line."""
    h = len(rows)
    k = 1 + int(round((h - geo.height) / geo.pitch))
    if k < 2:
        return [comps]
    win = _odd(geo.pitch - geo.height) if geo.pitch > geo.height else 1
    prof = np.convolve(rows, np.ones(win) / win, mode="same")
    cuts = []
    for j in range(1, k):
        c = geo.height / 2 + (j - 0.5) * geo.pitch  # between line j-1 and j
        lo, hi = int(max(1, c - geo.pitch / 2)), int(min(h - 1, c + geo.pitch / 2))
        if hi > lo:
            cuts.append(lo + int(np.argmin(prof[lo:hi])))
    cuts = sorted(set(cuts))
    if not cuts:
        return [comps]
    parts: list[list[int]] = [[] for _ in range(len(cuts) + 1)]
    for c in comps:
        cy = (boxes[c][1] + boxes[c][3]) / 2.0 - y_offset
        parts[int(np.searchsorted(cuts, cy))].append(c)
    return [p for p in parts if p]


def _same_row(a, b) -> bool:
    return min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(a[3] - a[1], b[3] - b[1])


def _region_lines(comp_ids: np.ndarray, boxes: np.ndarray, ink_labels: np.ndarray,
                  rm: PageMetrics, page_geo: _LineGeometry) -> tuple[list[list[int]], _LineGeometry]:
    """Group the components of one text region into lines.

    1. Smear by the region's word-gap fence; blobs holding a character-
       sized component are line pieces, the others are marks.
    2. Pieces in the same row are one line (a region is one column, so
       even very wide justified gaps do not separate lines).
    3. A line taller than one line height plus half a pitch holds several
       touching lines: split at profile valleys.
    4. Rows closer than half a pitch cannot be separate lines: they are
       fraction parts, sub- or superscripts of the nearer full line.
    5. Marks join the nearest line within the accent limit. Farther
       marks are specks when smaller than a letter both ways, otherwise
       content of their own (a footnote rule): a separate line.
    """
    x0, y0, x1, y1 = _union(boxes[comp_ids])
    crop = ink_labels[y0:y1, x0:x1]
    mask = np.isin(crop, comp_ids + 1)
    merged = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((1, _odd(rm.word_gap_hi)), np.uint8))
    _nb, blab, bst, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    pairs = np.unique(np.stack([blab[mask], crop[mask] - 1], axis=1), axis=0)
    members: dict[int, list[int]] = {}
    for b, c in pairs.tolist():
        members.setdefault(b, []).append(c)
    if not members:
        return [], page_geo
    bb = {b: tuple(int(v) for v in (bst[b, 0] + x0, bst[b, 1] + y0,
                                     bst[b, 0] + bst[b, 2] + x0, bst[b, 1] + bst[b, 3] + y0))
          for b in members}
    hs = boxes[:, 3] - boxes[:, 1]
    pieces = [b for b in members if (hs[members[b]] >= rm.char_lo).any()] or list(members)

    # 2. same-row closure
    pieces.sort(key=lambda b: bb[b][0])
    uf = _UnionFind(len(pieces))
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            if _same_row(bb[pieces[i]], bb[pieces[j]]):
                uf.union(i, j)
    rows: dict[int, list[int]] = {}
    for i, b in enumerate(pieces):
        rows.setdefault(uf.find(i), []).append(b)
    lines = [[c for b in g for c in members[b]] for g in rows.values()]

    def lbox(comps):
        return _union(boxes[comps])

    # geometry of this region (fall back to the page's)
    heights = [lbox(c)[3] - lbox(c)[1] for c in lines]
    # line spacing belongs to the block: always measured on this region,
    # as the fundamental period at a lag of at least one line height
    # (the median height of its rows)
    row_h = float(np.median(heights)) if heights else page_geo.height
    rows = mask.sum(axis=1) if (hs[comp_ids] >= rm.char_lo).any() else np.zeros(0)
    pitch = line_pitch_from_profile(rows, row_h) if len(rows) else 0.0
    if pitch <= 0:
        pitch = page_geo.pitch
    height = row_h
    if pitch > 0 and len(heights) > 1:
        # median line height must come from single lines: drop rows that span more
        single = [hh for hh in heights if hh <= height + pitch / 2]
        height = float(np.median(single)) if single else height
    geo = _LineGeometry(pitch, height)

    # 3. split touching lines
    if geo.pitch > 0:
        split = []
        for comps in lines:
            bx0, by0, bx1, by1 = lbox(comps)
            if by1 - by0 > geo.height + geo.pitch / 2:
                r = np.isin(ink_labels[by0:by1, bx0:bx1], np.asarray(comps) + 1).sum(axis=1)
                split.extend(_split_merged_blob(comps, boxes, r.astype(np.float64), by0, geo))
            else:
                split.append(comps)
        lines = split

    # 4. rows closer than half a pitch: fraction parts / sub- and superscripts
    if geo.pitch > 0 and len(lines) > 1:
        def centre(comps):
            b = lbox(comps)
            return (b[1] + b[3]) / 2

        def weight(comps):
            return int(pm_chars(comps).sum())

        def pm_chars(comps):
            return hs[comps] >= rm.char_lo

        changed = True
        while changed and len(lines) > 1:
            changed = False
            lines.sort(key=centre)
            for i in range(len(lines) - 1):
                a, b = lines[i], lines[i + 1]
                if centre(b) - centre(a) < geo.pitch / 2:
                    ba, bb2 = lbox(a), lbox(b)
                    if min(ba[2], bb2[2]) > max(ba[0], bb2[0]) or weight(a) == 0 or weight(b) == 0:
                        lines[i] = a + b
                        del lines[i + 1]
                        changed = True
                        break

    # 5. marks
    line_boxes = [lbox(c) for c in lines]
    extra: list[list[int]] = []
    for b in members:
        if b in pieces:
            continue
        mb = bb[b]
        mcx, mcy = (mb[0] + mb[2]) / 2, (mb[1] + mb[3]) / 2

        def cost(i):
            lx0, ly0, lx1, ly1 = line_boxes[i]
            dy = max(ly0 - mcy, mcy - ly1, 0)
            dx = max(lx0 - mcx, mcx - lx1, 0)
            return (dx > 0, dy + dx)

        if not lines:
            break
        t = min(range(len(lines)), key=cost)
        lx0, ly0, lx1, ly1 = line_boxes[t]
        dy = max(ly0 - mb[3], mb[1] - ly1, 0)
        if dy > geo.accent_limit:
            ink = lbox(members[b])  # the real ink, not the smeared blob
            if max(ink[2] - ink[0], ink[3] - ink[1]) < rm.char_lo:
                continue  # a speck between lines: smaller than a letter both ways
            extra.append(list(members[b]))  # a rule or other mark of its own
            continue
        lines[t] = lines[t] + members[b]

    # 6. A line needs a letter. Splitting or closure can leave a line of
    # marks only (a speck at the margin): give it the treatment of marks.
    lettered = [c for c in lines if (hs[c] >= rm.char_lo).any()]
    if lettered and len(lettered) < len(lines):
        lboxes = [lbox(c) for c in lettered]
        for c in lines:
            if (hs[c] >= rm.char_lo).any():
                continue
            mb = lbox(c)
            mcy = (mb[1] + mb[3]) / 2
            t = min(range(len(lettered)),
                    key=lambda i: max(lboxes[i][1] - mcy, mcy - lboxes[i][3], 0))
            dy = max(lboxes[t][1] - mb[3], mb[1] - lboxes[t][3], 0)
            if dy <= geo.accent_limit:
                lettered[t] = lettered[t] + list(c)
            elif max(mb[2] - mb[0], mb[3] - mb[1]) >= rm.char_lo:
                extra.append(list(c))  # a rule: content of its own
        lines = lettered
    return lines + extra, geo


def _line_glyphs(comps: list[int], boxes: np.ndarray, accent_limit: float) -> list[Glyph]:
    """Merge stacked pieces of one line into glyphs, ordered left to right.

    Pieces are stacked when one overlaps the other horizontally by at
    least half of the narrower width (a dot over ``i``, the parts of a
    fraction); they join when their vertical gap is within the accent
    limit.
    """
    comps = sorted(comps, key=lambda c: boxes[c][0])
    uf = _UnionFind(len(comps))
    for i in range(len(comps)):
        ax0, ay0, ax1, ay1 = boxes[comps[i]]
        for j in range(i + 1, len(comps)):
            bx0, by0, bx1, by1 = boxes[comps[j]]
            if bx0 >= ax1:
                break
            ov = min(ax1, bx1) - max(ax0, bx0)
            if ov < 0.5 * min(ax1 - ax0, bx1 - bx0):
                continue
            if max(by0 - ay1, ay0 - by1, 0) > accent_limit:
                continue
            uf.union(i, j)
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(comps):
        groups.setdefault(uf.find(i), []).append(c)
    glyphs = [Glyph(_union(boxes[g]), sorted(g)) for g in groups.values()]
    glyphs.sort(key=lambda g: (g.box[0] + g.box[2]) / 2)
    return glyphs


def _drop_floating_marks(glyphs: list[Glyph], is_char: np.ndarray, accent_limit: float,
                         char_lo: float) -> list[Glyph]:
    """Drop specks: glyphs without a letter, smaller than a letter in both
    directions, floating farther than the accent limit from the band of
    the line's letters. Anything larger (an index row, a limit, a rule)
    is content and stays."""
    if not is_char.any() or not np.isfinite(accent_limit):
        return glyphs
    top = min(g.box[1] for g, c in zip(glyphs, is_char) if c)
    bot = max(g.box[3] for g, c in zip(glyphs, is_char) if c)

    def speck(g):
        x0, y0, x1, y1 = g.box
        return max(x1 - x0, y1 - y0) < char_lo and max(top - y1, y0 - bot, 0) > accent_limit

    out = [g for g, c in zip(glyphs, is_char) if c or not speck(g)]
    return out or glyphs


def _merge_regions_sharing_lines(regions, owner, ink_labels, boxes, pm: PageMetrics):
    """Merge text regions that hold pieces of the same text line.

    The detector sometimes cuts one line into several boxes, and the
    recovery step adds the leftovers. Regions merge only when they are
    of the same kind or one of them was recovered (a caption is never
    merged into the body text beside it). Line pieces are words smeared
    by the word-gap fence; pieces of one smeared blob join directly. Two
    pieces in the same row with a wider gap join unless the gap is a
    gutter: whitespace that the other lines shared by the two regions do
    not cross (majority of those lines), or, when the regions share no
    other line, whitespace with no text right above and below it.
    """
    text = [i for i, r in enumerate(regions) if r.is_text]
    if len(text) < 2:
        return regions, owner

    def compatible(i, j):
        a, b = regions[i], regions[j]
        return a.kind == b.kind or a.score == 0.0 or b.score == 0.0

    hs = boxes[:, 3] - boxes[:, 1]
    sel = np.nonzero(np.isin(owner, text) & (hs <= pm.char_hi))[0]
    if len(sel) == 0:
        return regions, owner
    mask = np.isin(ink_labels, sel + 1)
    merged = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((1, _odd(pm.word_gap_hi)), np.uint8))
    _n, blab, bst, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    bboxes = _stats_boxes(bst)
    uf = _UnionFind(len(regions))
    piece_regions: dict[int, set[int]] = {}
    pairs = np.unique(np.stack([blab[mask], ink_labels[mask] - 1], axis=1), axis=0)
    for b, c in pairs.tolist():
        piece_regions.setdefault(b, set()).add(int(owner[c]))
    for rs in piece_regions.values():
        rs = sorted(rs)
        for r in rs[1:]:
            if compatible(rs[0], r):
                uf.union(rs[0], r)
    pieces = sorted(piece_regions, key=lambda b: bboxes[b][1])
    integral = cv2.integral(mask.astype(np.uint8))
    H, W = mask.shape

    def ink(x0, y0, x1, y1):
        x0, x1 = max(0, x0), min(W, x1)
        y0, y1 = max(0, y0), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            return 0
        return int(integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0])

    reach = int(round(pm.pitch)) if pm.pitch > 0 else int(round(pm.char_hi))
    # rows of pieces; only horizontally adjacent pieces of a row are tested
    puf = _UnionFind(len(pieces))
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            if bboxes[pieces[j]][1] >= bboxes[pieces[i]][3]:
                break
            if _same_row(bboxes[pieces[i]], bboxes[pieces[j]]):
                puf.union(i, j)
    rows: dict[int, list[int]] = {}
    for i, pc in enumerate(pieces):
        rows.setdefault(puf.find(i), []).append(pc)
    for row in rows.values():
        row.sort(key=lambda pc: bboxes[pc][0])
        for a, b in zip(row, row[1:]):
            ab, bbx = bboxes[a], bboxes[b]
            ra, rb = min(piece_regions[a]), min(piece_regions[b])
            if uf.find(ra) == uf.find(rb) or not compatible(ra, rb):
                continue
            gx0, gx1 = ab[2], bbx[0]
            if gx1 <= gx0:
                uf.union(ra, rb)
                continue
            top, bot = min(ab[1], bbx[1]), max(ab[3], bbx[3])
            # other rows of the two regions in the band they share
            band0 = max(regions[ra].box[1], regions[rb].box[1])
            band1 = min(regions[ra].box[3], regions[rb].box[3])
            votes = []
            for other in rows.values():
                if other is row:
                    continue
                oy0 = min(bboxes[pc][1] for pc in other)
                oy1 = max(bboxes[pc][3] for pc in other)
                if oy0 < band0 or oy1 > band1:
                    continue
                if not any(piece_regions[pc] & {ra, rb} for pc in other):
                    continue
                votes.append(ink(gx0, oy0, gx1, oy1) > 0)
            if votes:
                if 2 * sum(votes) > len(votes):
                    uf.union(ra, rb)
            elif ink(gx0, top - reach, gx1, top) > 0 and ink(gx0, bot, gx1, bot + reach) > 0:
                uf.union(ra, rb)
    groups: dict[int, list[int]] = {}
    for i in range(len(regions)):
        groups.setdefault(uf.find(i), []).append(i)
    if all(len(g) == 1 for g in groups.values()):
        return regions, owner
    new_regions, remap = [], np.zeros(len(regions), dtype=np.int64)
    for g in groups.values():
        best = max(g, key=lambda i: regions[i].score)
        box = _union([regions[i].box for i in g])
        new_regions.append(Region(box, regions[best].kind, regions[best].score))
        remap[g] = len(new_regions) - 1
    new_owner = np.where(owner >= 0, remap[np.maximum(owner, 0)], -1)
    return new_regions, new_owner


def _absorb_inline_blocks(regions, owner, ink_labels, boxes, pm: PageMetrics):
    """Give text lines back to text regions.

    Components are first assigned to the smallest region containing their
    centre, so a picture or formula box can take pieces of a text line (a
    letter at its edge, or an inline formula the detector boxed inside a
    paragraph). A text line belongs to one region: components smeared
    into the same row (by the word-gap fence) as components owned mostly
    by text regions join the text region with most of that row (from
    formula and table boxes only: a picture never holds text). A
    non-text region left without components is dropped; a display
    formula on its own row stays a block.
    """
    from page_segmentation.reflow import GRAPHIC_KINDS

    is_text = np.array([r.is_text for r in regions], dtype=bool)
    graphic = np.array([r.kind in GRAPHIC_KINDS for r in regions], dtype=bool)
    if not is_text.any() or is_text.all():
        return regions, owner
    hs = boxes[:, 3] - boxes[:, 1]
    sel = np.nonzero((owner >= 0) & (hs <= pm.char_hi))[0]
    if len(sel) == 0:
        return regions, owner
    mask = np.isin(ink_labels, sel + 1)
    merged = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((1, _odd(pm.word_gap_hi)), np.uint8))
    _n, blab, _st, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    pairs = np.unique(np.stack([blab[mask], ink_labels[mask] - 1], axis=1), axis=0)
    rows: dict[int, list[int]] = {}
    for b, c in pairs.tolist():
        rows.setdefault(b, []).append(c)
    owner = owner.copy()
    for comps in rows.values():
        comps = np.asarray(comps)
        own = owner[comps]
        text_c = comps[is_text[own]]
        # pictures never hold pieces of a text line; formulas and tables can
        other = comps[~is_text[own] & ~graphic[own]]
        if len(other) == 0 or 2 * len(text_c) <= len(comps):
            continue
        target = int(np.bincount(owner[text_c]).argmax())
        owner[other] = target
    keep = [i for i, r in enumerate(regions) if r.is_text or (owner == i).any()]
    if len(keep) == len(regions):
        return regions, owner
    remap = np.full(len(regions), -1, dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    new_owner = np.where(owner >= 0, remap[np.maximum(owner, 0)], -1)
    return [regions[i] for i in keep], new_owner


def _page_geometry(labels, boxes, ids, pm: PageMetrics) -> _LineGeometry:
    """Page-level line height: height of smeared rows of character components."""
    if pm.pitch <= 0 or len(ids) == 0:
        return _LineGeometry(pm.pitch, pm.char_hi)
    x0, y0, x1, y1 = _union(boxes[ids])
    m = np.isin(labels[y0:y1, x0:x1], ids + 1).astype(np.uint8) * 255
    merged = cv2.dilate(m, np.ones((1, _odd(pm.word_gap_hi)), np.uint8))
    _n, _l, st, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    hh = st[1:, 3]
    hh = hh[hh <= pm.pitch]  # rows taller than a pitch span several lines
    return _LineGeometry(pm.pitch, float(np.median(hh)) if len(hh) else pm.char_hi)


def _inside_column(lines_tmp, fence: float):
    """Keep each line inside its region's column.

    The column edges are the medians of the lower half of line starts and
    of the upper half of line ends (the lines that reach the margins). Glyphs lying entirely outside it by more than
    the word-gap fence, and detached from the line by a gap wider than
    that fence, are not part of the text: a dark scan border or a piece
    joined by the same-row closure. They are dropped as noise.
    """
    if len(lines_tmp) < 2:
        return lines_tmp
    starts = np.array([t[1][:, 0].min() for t in lines_tmp], dtype=np.float64)
    ends = np.array([t[1][:, 2].max() for t in lines_tmp], dtype=np.float64)
    # the median of the upper half of line ends (lower half of starts):
    # short last lines and indents must not pull the edge inwards, and a
    # few lines reaching out (a scan border) must not push it outwards
    left = float(np.median(starts[starts <= np.median(starts)]))
    right = float(np.median(ends[ends >= np.median(ends)]))
    out = []
    for glyphs, gb, base, xh, gaps in lines_tmp:
        inside = (gb[:, 2] >= left - fence) & (gb[:, 0] <= right + fence)
        if inside.all():
            out.append((glyphs, gb, base, xh, gaps))
            continue
        if not inside.any():
            continue
        # Walk outwards from the inside part: glyphs beyond the column are
        # dropped only after a gap wider than the word-gap fence (a detached
        # piece). Letters that simply continue the line past a poorly
        # estimated edge (few lines, a detector box cut mid-line) stay.
        keep = inside.copy()
        first, last = int(np.nonzero(inside)[0][0]), int(np.nonzero(inside)[0][-1])
        for i in range(last + 1, len(gb)):
            if gb[i, 0] - gb[i - 1, 2] > fence:
                break
            keep[i] = True
        for i in range(first - 1, -1, -1):
            if gb[i + 1, 0] - gb[i, 2] > fence:
                break
            keep[i] = True
        if keep.all():
            out.append((glyphs, gb, base, xh, gaps))
            continue
        idx = np.nonzero(keep)[0]
        g2 = [glyphs[i] for i in idx]
        b2 = gb[idx]
        right_acc = np.maximum.accumulate(b2[:, 2])
        gaps2 = (b2[1:, 0] - right_acc[:-1]).astype(np.float64)
        out.append((g2, b2, base, xh, gaps2))
    return out


def _spaced_gap_fence(lines_words_gaps) -> float:
    """Lower Tukey fence of word gaps relative to their line's median gap.

    A justified line spreads its spaces evenly, so word gaps cluster around
    the line's median (ratio near 1). Letter-spaced emphasis (Russian
    "разрядка": с л о в о) puts gaps of about half a space between the
    letters: low outliers of that ratio. Lines with fewer than three gaps
    have no meaningful median and do not vote.
    """
    ratios = []
    for gaps in lines_words_gaps:
        if len(gaps) >= 3:
            med = float(np.median(gaps))
            if med > 0:
                ratios.extend(g / med for g in gaps)
    if len(ratios) < 4:
        return 0.0
    q1, q3 = np.percentile(ratios, [25, 75])
    return float(q1 - 1.5 * (q3 - q1))


def _join_letter_spaced(words: list[list[Glyph]], gaps: list[float], fence: float) -> list[list[Glyph]]:
    """Join words separated by letter-spacing gaps: runs of at least two
    consecutive gaps below `fence` times the line's median word gap (see
    :func:`_spaced_gap_fence`)."""
    if len(gaps) < 3 or fence <= 0:
        return words
    med = float(np.median(gaps))
    small = [g < fence * med for g in gaps]
    # a spaced word has at least three pieces: its small gaps come in runs
    # of two or more; a single small gap is just a tight word space
    join = [False] * len(gaps)
    i = 0
    while i < len(gaps):
        if small[i]:
            j = i
            while j + 1 < len(gaps) and small[j + 1]:
                j += 1
            if j > i:
                for k in range(i, j + 1):
                    join[k] = True
            i = j + 1
        else:
            i += 1
    out = [list(words[0])]
    for w, jn in zip(words[1:], join):
        if jn:
            out[-1].extend(w)
        else:
            out.append(list(w))
    return out


def analyze_page(gray: np.ndarray, regions: list[Region]) -> tuple[PageLayout, np.ndarray]:
    """Build the :class:`PageLayout` of a (straightened) page.

    Returns ``(layout, labels)``; ``labels`` is the ``int32`` connected-
    component label map of the page ink (0 = background, component id
    ``c`` has label ``c + 1``).
    """
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("gray must be a 2-D uint8 array")
    h, w = gray.shape
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    boxes = _stats_boxes(stats[1:])
    if len(boxes) == 0:
        return PageLayout(w, h, []), labels
    hs = boxes[:, 3] - boxes[:, 1]

    regions = list(regions)
    owner = _assign_components(boxes, regions)
    in_text = np.array([owner[i] >= 0 and regions[owner[i]].is_text for i in range(len(boxes))])
    basis = np.nonzero(in_text)[0] if in_text.any() else np.arange(len(boxes))
    pm = _measure(basis, boxes, labels, owner[basis])
    if pm is None:
        return PageLayout(w, h, []), labels

    # Recovery catches text next to text the detector found (a missed
    # footnote, a lone word between two boxes). On a page where it found
    # no text at all (a blank or picture page) there is nothing to
    # complete: Otsu would turn paper texture into "letters".
    has_text = any(r.is_text for r in regions)
    extra, extra_members = (_recover_missed_text(labels, boxes, owner, pm)
                            if has_text else ([], []))
    for r, ids in zip(extra, extra_members):
        owner[ids] = len(regions)
        regions.append(r)
    regions, owner = _merge_regions_sharing_lines(regions, owner, labels, boxes, pm)
    regions, owner = _absorb_inline_blocks(regions, owner, labels, boxes, pm)
    page_geo = _page_geometry(labels, boxes, basis[pm.is_char(hs[basis])], pm)

    staged = []  # (region, [(glyphs, gb, is_char, base, xh, gaps)], geo)
    geo_fence: dict[int, tuple[float, float]] = {}
    all_rel = []
    for ri, r in enumerate(regions):
        comp_ids = np.nonzero(owner == ri)[0]
        if not r.is_text:
            staged.append((r, None, ri))
            continue
        if len(comp_ids) == 0:
            continue
        # A region gets its own statistics only when it is set in another
        # font: most of its components are outside the page's character
        # range (a smaller caption or footnote, a larger heading). Otherwise
        # the page's statistics, measured on far more letters, are better.
        rm = pm
        if 2 * int(pm.is_char(hs[comp_ids]).sum()) < len(comp_ids):
            own = _measure(comp_ids, boxes, labels)
            if own is not None and np.isfinite(own.letter_gap) and own.char_lo > 0:
                rm = own
        # Text is made of letters: if most components are not letter-sized
        # (for this region's font), the box is a picture the detector took
        # for text (a texture breaks into specks and blobs).
        if 2 * int(rm.is_char(hs[comp_ids]).sum()) <= len(comp_ids):
            staged.append((Region(r.box, "image", r.score), None, ri))
            continue
        comp_ids = comp_ids[hs[comp_ids] <= max(rm.char_hi, pm.char_hi)]  # frames, rules, blots
        if len(comp_ids) == 0:
            continue
        line_comps, geo = _region_lines(comp_ids, boxes, labels, rm, page_geo)
        lines_tmp = []
        for comps in line_comps:
            glyphs = _line_glyphs(comps, boxes, geo.accent_limit)
            is_char = np.array([(hs[g.components] >= rm.char_lo).any() for g in glyphs])
            glyphs = _drop_floating_marks(glyphs, is_char, geo.accent_limit, rm.char_lo)
            gb = np.array([g.box for g in glyphs])
            is_char = np.array([(hs[g.components] >= rm.char_lo).any() for g in glyphs])
            base = _fit_baseline(gb, is_char)
            xh = max(_x_height(gb, is_char, base), 1.0)
            right = np.maximum.accumulate(gb[:, 2])
            gaps = (gb[1:, 0] - right[:-1]).astype(np.float64)
            all_rel.extend((gaps / xh).tolist())
            lines_tmp.append((glyphs, gb, base, xh, gaps))
        if lines_tmp:
            geo_fence[id(lines_tmp)] = (rm.word_gap_hi, rm.char_lo)
            staged.append((r, lines_tmp, geo))

    rel = word_gap_threshold(all_rel)
    if not np.isfinite(rel):  # no gaps at all: every line is one word
        rel = float("inf")

    def split_words(glyphs, gaps, thr):
        words, cur, wg = [], [glyphs[0]], []
        for g, gap in zip(glyphs[1:], gaps):
            if gap > thr:
                words.append(cur)
                wg.append(float(gap))
                cur = [g]
            else:
                cur.append(g)
        words.append(cur)
        return words, wg

    spaced_fence = _spaced_gap_fence(
        split_words(t[0], t[4], rel * t[3])[1]
        for _r, lt, _g in staged if lt is not None for t in lt)
    out: list[RegionLayout] = []
    for r, lines_tmp, geo in staged:
        if lines_tmp is None:
            own = np.nonzero(owner == geo)[0]  # for blocks the slot holds the region index
            box = _union(np.vstack([boxes[own], [r.box]])) if len(own) else r.box
            out.append(RegionLayout(box, r.kind, r.score, False))
            continue
        lines: list[Line] = []
        fence, _char_lo = geo_fence[id(lines_tmp)]
        for glyphs, gb, base, xh, gaps in _inside_column(lines_tmp, fence):
            words, word_gaps = split_words(glyphs, gaps, rel * xh)
            words = _join_letter_spaced(words, word_gaps, spaced_fence)
            wl = [Word(_union([g.box for g in ws]), ws) for ws in words]
            lines.append(Line(_union([g.box for ws in words for g in ws]), base, xh, wl))
        if not lines:
            continue
        cxr = (r.box[0] + r.box[2]) / 2
        lines.sort(key=lambda ln: ln.baseline_at(cxr))
        rbox = _union([ln.box for ln in lines])
        bl = [ln.baseline_at(cxr) for ln in lines]
        pitch = float(np.median(np.diff(bl))) if len(bl) >= 2 else geo.pitch
        out.append(RegionLayout(rbox, r.kind, r.score, True, lines, pitch))

    order = xy_cut_order([r.box for r in out])
    return PageLayout(w, h, [out[i] for i in order]), labels

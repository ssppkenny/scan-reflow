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
from dataclasses import asdict, dataclass, field, replace

import cv2
import numpy as np

from page_segmentation.layout import Region
from page_segmentation.metrics import (
    PageMetrics,
    line_pitch_from_profile,
    otsu_threshold,
    page_metrics,
    tukey_lower,
    tukey_upper,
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
    breaks: tuple[int, ...] = ()  # glyph counts before which it may be broken (syllables.py)
    hyphen_breaks: tuple[int, ...] = ()  # those of them right after the word's own hyphen ("so-called")
    flush_right: bool = False  # the page number of a contents entry
    own_hyphen: bool = False  # the hyphen it ends with at a line end is part of the word ("что-то")
    repeated: int = 0  # so many first glyphs repeat the sign the printed line above ends with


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
    rows: list = field(default_factory=list)  # a formula's rows with their break places (formulas.py)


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

def xy_cut_order(boxes: list[Box], first: list[bool | None] | None = None,
                 columns: list[Box] | None = None) -> list[int]:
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

    4. Beside a display formula (``first`` is None) in text of the full
       width there are no columns: of the short words left of centred
       formulas ("then", "and since") each is read in its own height.
       `columns` are the text blocks; the text is of the full width when
       those reaching over both boxes hold most of the height.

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

    def one_column(a, r):
        if first is None or not columns or first[a] is not False or first[r] is not None:
            return False
        ca, cr = (b[a][0] + b[a][2]) / 2, (b[r][0] + b[r][2]) / 2
        over = sum(k[3] - k[1] for k in columns if k[0] <= ca and k[2] >= cr)
        return 2 * over > sum(k[3] - k[1] for k in columns)

    def left_first(a, r):
        """Order of `a` (entirely left) and `r` (entirely right)."""
        if one_column(a, r):
            return _same_row(b[a], b[r]) or cy[a] < cy[r]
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

            return any(xov(k, a) and not xov(k, r) and (lo <= cy[k] <= hi or beside(k, r)
                                                        or 2 * (min(b[k][3], hi) - max(b[k][1], lo)) > hi - lo)
                       for k in range(n) if k not in (a, r))
        # side by side (Breuel's rule 2): left first unless some box
        # between them vertically spans both
        lo, hi = min(cy[a], cy[r]), max(cy[a], cy[r])
        return not any(lo < cy[k] < hi and xov(k, a) and xov(k, r)
                       for k in range(n) if k not in (a, r))

    def side_by_side(i, j):
        return not xov(i, j) and min(b[i][3], b[j][3]) > max(b[i][1], b[j][1])

    def before(i, j):
        # a picture (first: True) beside text (False) comes before it, never
        # inside a sentence; None (a formula) takes no part in this rule
        if first is not None and {first[i], first[j]} == {True, False} and side_by_side(i, j):
            return first[i]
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
    by that line's x-height (so different fonts can be pooled). Otsu's
    threshold of log(1 + gap) separates the two groups: the log compresses
    the long tail of stretched justified spaces, the 1 + keeps near-zero
    letter gaps from forming a tail of their own. Non-positive gaps
    (touching or kerned letters) are letter gaps. Otsu's threshold sits
    inside the word group, the more spread out of the two, so the boundary
    is the sparsest place between the typical (median) letter gap and it:
    the minimum of a Gaussian kernel density with Silverman's bandwidth.
    (The widest empty stretch between the groups is no substitute: on a
    full page no stretch is really empty, and one stray mark moved it.)
    NaN with fewer than two positive gaps.
    """
    g = np.asarray(rel_gaps, dtype=np.float64)
    g = g[g > 0]
    if len(g) < 2:
        return float("nan")
    v = np.log1p(g)
    t = otsu_threshold(v)
    if not np.isfinite(t):
        return float("nan")

    def bandwidth(x):  # Silverman's rule
        iqr = float(np.subtract(*np.percentile(x, [75, 25]))) / 1.349
        sd = float(x.std())
        return 0.9 * (min(sd, iqr) if iqr > 0 else sd) * len(x) ** -0.2

    letters, words = v[v <= t], v[v > t]
    h = max(bandwidth(letters), bandwidth(words))
    if h > 0:
        x = np.linspace(float(np.median(letters)), t, 200)
        density = np.exp(-0.5 * ((x[:, None] - v[None]) / h) ** 2).sum(axis=1)
        t = float(x[int(np.argmin(density))])
    return float(np.expm1(t))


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
    core: float = 0.0   # typical character height (the letters' core band), 0 if unknown

    @property
    def accent_limit(self) -> float:
        """Largest vertical gap between a mark and its own line: half the
        whitespace between lines (a mark belongs to the nearer line). With
        a single line there is no neighbour to confuse it with."""
        if self.pitch > self.height:
            return (self.pitch - self.height) / 2
        return float("inf") if self.pitch <= 0 else 0.0

    @property
    def diacritic_limit(self) -> float:
        """Largest vertical gap between a diacritic and the letter right
        below it: half the space between the letters' core bands of
        adjacent lines. Measured from the core, not from the ascenders: a
        line without ascenders (Cyrillic lowercase) has its box at the
        core's top, and the breve of "й" floats above it, in the ascender
        zone, farther than the accent limit when lines are set tight."""
        band = self.core if 0 < self.core < self.height else self.height
        if self.pitch > band:
            return max((self.pitch - band) / 2, self.accent_limit)
        return self.accent_limit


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
    # The page is already straightened: keep a slope only when the letter
    # bottoms support it (BIC, flat vs. sloped). A short line of a few
    # letters otherwise gets a slope from noise.
    n = len(xs)
    if n >= 3 and a != 0.0:
        b0 = float(np.median(ys))
        rss0 = max(float(((ys - b0) ** 2).sum()), 1e-9 * n)
        rss1 = max(float(((ys - (a * xs + b)) ** 2).sum()), 1e-9 * n)
        if n * np.log(rss1 / n) + 2 * np.log(n) >= n * np.log(rss0 / n) + np.log(n):
            return 0.0, b0
    elif n < 3:
        return 0.0, float(np.median(ys))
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


def _release_oversized(regions, owner, boxes, pm: PageMetrics, size):
    """A drawing a text box only partly covers becomes a picture.

    A component owned by a text region that is taller than any letter and
    reaches out of the region's box by more than a line pitch is not part
    of its lines (in a title, than twice its own letters): it is a drawing the detector missed (a chart whose empty
    corner holds wrapped text). Such components closer than a pitch form
    one picture; free components inside its box (its labels) join it. Text
    inside the box stays text, set on the picture.
    """
    if pm.pitch <= 0:
        return regions, owner
    W, H = size
    hs = boxes[:, 3] - boxes[:, 1]
    # a box mostly of ink taller than any letter is a line of large letters (a
    # title): they are measured by each other
    ids = np.nonzero(owner >= 0)[0]
    tallest = {}
    for k in np.unique(owner[ids]):
        own = hs[ids[owner[ids] == k]]
        big = own[own > pm.char_hi]
        tallest[k] = 2 * float(np.median(big)) if 2 * len(big) > len(own) else pm.char_hi
    seeds = []
    for c in ids:
        r = regions[owner[c]]
        if not r.is_text or hs[c] <= tallest[owner[c]]:
            continue
        if boxes[c][0] <= 0 or boxes[c][1] <= 0 or boxes[c][2] >= W or boxes[c][3] >= H:
            continue  # a scan border, not a drawing
        b, rb = boxes[c], r.box
        out_by = max(rb[0] - b[0], b[2] - rb[2], rb[1] - b[1], b[3] - rb[3])
        if out_by > pm.pitch:
            seeds.append(int(c))
    if not seeds:
        return regions, owner
    clusters = [[c] for c in seeds]
    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                a, b = _union(boxes[clusters[i]]), _union(boxes[clusters[j]])
                if max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3]) <= pm.pitch:
                    clusters[i] += clusters[j]
                    del clusters[j]
                    changed = True
                    break
            if changed:
                break
    regions = list(regions)
    owner = owner.copy()
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    for cl in clusters:
        x0, y0, x1, y1 = _union(boxes[cl])
        inside = (owner < 0) & (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
        regions.append(Region((int(x0), int(y0), int(x1), int(y1)), "image", 0.0))
        owner[np.asarray(cl)] = len(regions) - 1
        owner[inside] = len(regions) - 1
    return regions, owner


def _row_ends(b: np.ndarray, left: bool) -> np.ndarray:
    """Start (left=True) or end of every row of these letter boxes."""
    order = np.argsort((b[:, 1] + b[:, 3]) / 2.0)
    rows: list[list[np.ndarray]] = []
    for k in order:
        for row in rows:
            if _same_row(row[0], b[k]):
                row.append(b[k])
                break
        else:
            rows.append([b[k]])
    if left:
        return np.array([min(x[0] for x in r) for r in rows], dtype=np.float64)
    return np.array([max(x[2] for x in r) for r in rows], dtype=np.float64)


def _give_overlap_to_pictures(regions, owner, boxes, pm: PageMetrics) -> np.ndarray:
    """Ink where a text box overlaps a picture box belongs to the picture
    unless it continues the text's rows.

    Components go to the smaller box: a text box laid over the edge of a
    drawing takes the drawing's strokes, arrows and dots. A component of
    a text region inside a picture box stays text only when it is linked
    to the region's text outside the picture by a chain of components in
    the same row, each closer to the next than a word gap, or when it is
    part of a row of several words of its own (a caption line the picture
    box reaches over). A text box lying mostly inside the picture is text
    set on it and keeps its ink. And a text column continues into a
    picture box: rows of words within its width, a line pitch from its
    end, are its next lines.
    """
    from page_segmentation.layout import FURNITURE_KINDS
    from page_segmentation.reflow import GRAPHIC_KINDS

    owner = owner.copy()
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    for pi, p in enumerate(regions):
        if p.kind not in GRAPHIC_KINDS:
            continue
        x0, y0, x1, y1 = p.box
        in_p = (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)
        for ti, t in enumerate(regions):
            if not t.is_text:
                continue
            tb = t.box
            ov = (max(0, min(tb[2], x1) - max(tb[0], x0)) * max(0, min(tb[3], y1) - max(tb[1], y0)))
            if 2 * ov >= (tb[2] - tb[0]) * (tb[3] - tb[1]):
                continue  # text set on the picture (a verse over a drawing)
            mine = owner == ti
            cand = np.nonzero(mine & in_p)[0]
            if len(cand) == 0:
                continue
            kept = list(np.nonzero(mine & ~in_p)[0])
            todo = set(cand.tolist())
            # the column's edge toward the picture, from the block's rows
            # wholly above or below the picture: a piece wholly beyond it is
            # not text (a dashed curve's dashes beside the column)
            free_rows = boxes[np.nonzero(mine & ((boxes[:, 3] <= y0) | (boxes[:, 1] >= y1)))[0]]
            hs_r = free_rows[:, 3] - free_rows[:, 1]
            free_rows = free_rows[(hs_r >= pm.char_lo) & (hs_r <= pm.char_hi)]
            if len(free_rows):
                if x1 <= tb[0] + (tb[2] - tb[0]) / 2.0:  # picture on the left
                    st = _row_ends(free_rows, left=True)
                    edge = float(np.median(st[st <= np.median(st)]))
                    beyond = [c for c in todo if boxes[c][2] < edge]
                elif x0 >= tb[0] + (tb[2] - tb[0]) / 2.0:  # picture on the right
                    en = _row_ends(free_rows, left=False)
                    edge = float(np.median(en[en >= np.median(en)]))
                    beyond = [c for c in todo if boxes[c][0] > edge]
                else:
                    beyond = []
                for c in beyond:
                    owner[c] = pi
                todo.difference_update(beyond)
            while kept and todo:
                k = boxes[np.asarray(kept)]
                add = []
                for c in todo:
                    b = boxes[c]
                    ov = np.minimum(k[:, 3], b[3]) - np.maximum(k[:, 1], b[1])
                    row = ov >= 0.5 * np.minimum(k[:, 3] - k[:, 1], b[3] - b[1])
                    gap = np.maximum(k[:, 0] - b[2], b[0] - k[:, 2])
                    if (row & (gap <= pm.word_gap_hi)).any():
                        add.append(c)
                if not add:
                    break
                kept.extend(add)
                todo.difference_update(add)
            # a row of words of its own inside the picture box (a caption
            # line the box reaches over) is text too
            for g in _row_groups(sorted(todo), boxes, pm):
                if not _word_row(g, boxes, pm):
                    owner[np.asarray(g)] = pi
    # a text column continues into a picture box laid over its end: a row
    # of words of the picture's within the column's width, closer than a
    # line pitch to its first or last row, is the column's next line. If
    # letters of the picture still follow the column after that, the text
    # is set inside the picture's shape (lines narrowing along a curve):
    # it stays with the picture, whole.
    hs = boxes[:, 3] - boxes[:, 1]
    letter = (hs >= pm.char_lo) & (hs <= pm.char_hi)
    for pi, p in enumerate(regions):
        if p.kind not in GRAPHIC_KINDS:
            continue
        for ti, t in enumerate(regions):
            if not t.is_text or t.kind in FURNITURE_KINDS:
                continue
            moved: list[int] = []
            while True:
                mine = np.nonzero(owner == ti)[0]
                ours = np.nonzero(owner == pi)[0]
                if len(mine) == 0 or len(ours) == 0:
                    break
                tx0, ty0, tx1, ty1 = _union(boxes[mine])
                near = ours[(cx[ours] >= tx0) & (cx[ours] <= tx1)
                            & (((cy[ours] > ty1) & (cy[ours] - ty1 <= pm.pitch))
                               | ((cy[ours] < ty0) & (ty0 - cy[ours] <= pm.pitch)))]
                rows = [g for g in _row_groups(sorted(near.tolist()), boxes, pm)
                        if _word_row(g, boxes, pm)]
                if not rows:
                    if moved and letter[near].any():
                        owner[np.asarray(moved)] = pi
                    break
                for g in rows:
                    owner[np.asarray(g)] = ti
                    moved.extend(g)
    return owner


def _row_groups(ids, boxes, pm: PageMetrics) -> list[list[int]]:
    """Components chained along rows: same row, closer than a word gap.
    A component taller than any letter (a drawing's stroke spanning the
    row) is a group of its own."""
    uf = _UnionFind(len(ids))
    tall = [boxes[c][3] - boxes[c][1] > pm.char_hi for c in ids]
    for i in range(len(ids)):
        if tall[i]:
            continue
        a = boxes[ids[i]]
        for j in range(i + 1, len(ids)):
            b = boxes[ids[j]]
            if not tall[j] and _same_row(a, b) and max(b[0] - a[2], a[0] - b[2]) <= pm.word_gap_hi:
                uf.union(i, j)
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(ids):
        groups.setdefault(uf.find(i), []).append(c)
    return list(groups.values())


def _word_row(g, boxes, pm: PageMetrics) -> bool:
    """Do these components hold a row of several words of letters?"""
    gb = boxes[np.asarray(g)]
    gh = gb[:, 3] - gb[:, 1]
    letters = gb[(gh >= pm.char_lo) & (gh <= pm.char_hi)]
    return len(letters) >= 2 and _multiword_rows(letters, pm)


def _join_fractions_across_regions(regions, owner, boxes, pm: PageMetrics) -> np.ndarray:
    """Pieces of an inline fraction go to the region of its bar.

    The detector can box a row of numerators apart from the line holding
    the bars and denominators (several fractions in one line). A fraction
    bar (wider than tall, thinner than a letter) of a text region with
    pieces stacked directly above and below it, inside its width, within
    one letter height (as in _bind_fractions), takes those pieces from
    other regions, or from none, so that the fraction is bound in one line.
    """
    owner = owner.copy()
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    text = np.array([r.is_text for r in regions] + [False], dtype=bool)
    bars = np.nonzero((owner >= 0) & (w > h) & (h < pm.char_lo))[0]
    for f in bars:
        if not text[owner[f]]:
            continue
        x0, y0, x1, y1 = boxes[f]
        inside = (boxes[:, 0] >= x0) & (boxes[:, 2] <= x1)
        above = inside & (y0 - boxes[:, 3] >= 0) & (y0 - boxes[:, 3] <= pm.char_h)
        below = inside & (boxes[:, 1] - y1 >= 0) & (boxes[:, 1] - y1 <= pm.char_h)
        if not (above.any() and below.any()):
            continue
        close = np.nonzero((boxes[:, 3] >= y0 - 2 * pm.char_h) & (boxes[:, 1] <= y1 + 2 * pm.char_h))[0].tolist()
        if any(_inside_word(np.nonzero(side)[0].tolist(), f, close, boxes, pm) for side in (above, below)):
            continue  # a word of the line above over an overlined symbol
        other = (above | below) & (owner != owner[f]) & ((owner < 0) | text[np.maximum(owner, 0)])
        owner[other] = owner[f]
    return owner


def _odd(v: float) -> int:
    return max(1, int(round(v))) | 1


def _grow_along_rows(regions, owner, boxes, pm: PageMetrics) -> np.ndarray:
    """Extend text regions to the rest of their lines.

    A detector box can end in the middle of a line (a decorative title
    whose last letters fall outside it). A component without a region that
    sits in the same row as a text region's component, and closer to it
    than a word gap, continues that line. The word gap is the page's
    word-gap fence scaled by the region's own letter size (a large title
    has proportionally larger gaps). A line does not grow past its box
    into another text region's column (a piece right above or below that
    region, within its width, continues that column, not this line);
    within that column's width itself (a formula under a paragraph) it
    does. Nothing grows into the page margin, outside all text boxes, nor
    past its box onto a picture's box (a dashed curve's dashes).
    Repeated until nothing changes.
    """
    from page_segmentation.layout import FURNITURE_KINDS
    from page_segmentation.reflow import GRAPHIC_KINDS

    owner = owner.copy()
    hs = boxes[:, 3] - boxes[:, 1]
    # text, and formula/table blocks (a formula box cut before its last
    # symbol); pictures do not grow
    text = [i for i, r in enumerate(regions) if r.kind not in GRAPHIC_KINDS]
    if not text or pm.char_h <= 0:
        return owner
    scale = pm.word_gap_hi / pm.char_h
    # lines continue within the text column: ink in the page margin (scan
    # specks along the page edge) is never the rest of a line
    # (a running head alone does not show the column)
    tx = [r.box for r in regions if r.is_text]
    if all(r.kind in FURNITURE_KINDS for r in regions if r.is_text):
        tx = []
        text = [i for i in text if not regions[i].is_text]  # nor has it a line to complete
    ex0, ex1 = (min(b[0] for b in tx), max(b[2] for b in tx)) if tx else (0, int(boxes[:, 2].max()))
    cxs = (boxes[:, 0] + boxes[:, 2]) / 2.0
    # (a letter right at the column's edge is not in the margin: the "[" of "[10]")
    slack = np.where((hs >= pm.char_lo) & (hs <= 2 * pm.char_hi) & (boxes[:, 2] - boxes[:, 0] <= 2 * pm.char_h), pm.char_h, 0)
    free = set(np.nonzero((owner < 0) & (cxs >= ex0 - slack) & (cxs <= ex1 + slack))[0].tolist())

    def beyond(c, ri):
        """Is piece `c` outside the box of region `ri`, in another text
        column or on a picture (its strokes)?"""
        b, box = boxes[c], regions[ri].box
        ccx = (b[0] + b[2]) / 2.0
        if box[0] <= ccx <= box[2]:
            return False
        rcx = (box[0] + box[2]) / 2.0
        return any(k != ri and regions[k].is_text
                   and regions[k].box[0] <= ccx <= regions[k].box[2]
                   and not regions[k].box[0] <= rcx <= regions[k].box[2]
                   and max(regions[k].box[1] - b[3], b[1] - regions[k].box[3]) <= pm.pitch
                   for k in text) or any(
            r.kind in GRAPHIC_KINDS and min(b[2], r.box[2]) > max(b[0], r.box[0])
            and min(b[3], r.box[3]) > max(b[1], r.box[1]) for r in regions)

    changed = True
    while changed and free:
        changed = False
        lines = []  # (region, its ink, the widest gap its lines have)
        for ri in text:
            members = np.nonzero(owner == ri)[0]
            if len(members):
                mh = hs[members].astype(np.float64)
                # (dots between letters must not shrink the letter size)
                lines.append((ri, boxes[members], float(np.median(mh[mh >= np.median(mh)])) * scale))
        for c in list(free):
            b = boxes[c]
            near = []
            for ri, mb, fence in lines:
                ov = np.minimum(mb[:, 3], b[3]) - np.maximum(mb[:, 1], b[1])
                row = ov >= 0.5 * np.minimum(mb[:, 3] - mb[:, 1], b[3] - b[1])
                if row.any():
                    gap = np.maximum(mb[row, 0] - b[2], b[0] - mb[row, 2]).min()
                    if gap <= fence and not beyond(c, ri):
                        near.append((gap, ri))
            if near:  # the nearest line: the comma between two columns ends the left one
                owner[c] = min(near)[1]
                free.discard(c)
                changed = True
    return owner


def _larger_letters(owner, boxes, pm: PageMetrics) -> np.ndarray:
    """Which free components are letters of a larger font than the page's.

    Where most of a page is set small (a contents page with descriptions),
    the capitals of its titles and the digits of its page number are taller
    than the tallest letter measured. They stand in a row of letters: at
    least two others within a word gap of the next, on the same foot and
    between half and twice as tall.
    """
    h, w = boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]
    out = np.zeros(len(boxes), dtype=bool)
    free = owner < 0
    for i in np.nonzero(free & (h > pm.char_hi) & (h <= 2 * pm.char_hi) & (w <= 2 * h))[0]:
        like = np.nonzero(free & (2 * h >= h[i]) & (h <= 2 * h[i]) & (w <= 2 * h)
                          & (np.abs(boxes[:, 3] - boxes[i, 3]) <= h[i] / 4))[0]
        like = like[np.argsort(boxes[like, 0])]
        at = int(np.nonzero(like == i)[0][0])
        gaps = boxes[like[1:], 0] - boxes[like[:-1], 2]
        near = (gaps <= pm.word_gap_hi) & (gaps >= -pm.letter_gap)
        a = b = at
        while a > 0 and near[a - 1]:
            a -= 1
        while b < len(like) - 1 and near[b]:
            b += 1
        out[i] = b - a >= 2
    return out


def _spaced_rows(blobs: list[list[int]], boxes, letter, extent, pm: PageMetrics) -> list[list[int]]:
    """Join lone letters that together make one centred row (a heading set
    with wide spaces, "Г л а в а"): more than three letters on one foot, evenly
    centred in the column, no gap over three times the typical one."""
    if extent is None:
        return blobs
    def spaced(g):
        """One to three letters, or more of them all set far apart."""
        b = boxes[[c for c in g if letter[c]]]
        if len(b) <= 3:
            return len(b) > 0
        b = b[np.argsort(b[:, 0])]
        return bool((b[1:, 0] - b[:-1, 2]).min() > 2 * pm.letter_gap and np.ptp(b[:, 3]) <= pm.char_h / 2)

    lone = [k for k, g in enumerate(blobs) if spaced(g)]
    box = {k: _union(boxes[[c for c in blobs[k] if letter[c]]]) for k in lone}
    gone, joined = set(), []
    for k in lone:
        if k in gone:
            continue
        row = sorted((j for j in lone if j not in gone and _same_row(box[j], box[k])
                      and extent[0] <= box[j][0] and box[j][2] <= extent[1]
                      and abs(box[j][3] - box[k][3]) <= pm.char_h / 2), key=lambda j: box[j][0])
        if len(row) < 2 or sum(bool(letter[c]) for j in row for c in blobs[j]) <= 3:
            continue
        # nothing else stands in the row (a running head: "§ 3", the title, the page number)
        y0, y1 = box[k][1], box[k][3]
        mid = (boxes[:, 1] + boxes[:, 3]) / 2
        own = {c for j in row for c in blobs[j]}
        between = np.nonzero(letter & (mid > y0) & (mid < y1) & (boxes[:, 0] > box[row[0]][0])
                             & (boxes[:, 2] < box[row[-1]][2]))[0]
        if any(c not in own for c in between.tolist()):
            continue
        gaps = [box[b][0] - box[a][2] for a, b in zip(row, row[1:])]
        middle = (box[row[0]][0] + box[row[-1]][2] - extent[0] - extent[1]) / 2.0
        if max(gaps) > 3 * float(np.median(gaps)) or abs(middle) > pm.word_gap_hi:
            continue
        gone.update(row)
        joined.append([c for j in row for c in blobs[j]])
    return [g for k, g in enumerate(blobs) if k not in gone] + joined


def _after_dots(box, boxes, letters, pm: PageMetrics) -> bool:
    """Is `box` a page number at the end of a row of dots (set outside the
    text column)? Six marks at even steps lead to it, nothing between."""
    foot = float(np.median(boxes[letters, 3]))
    row = boxes[(boxes[:, 2] <= box[0]) & (np.abs(boxes[:, 3] - foot) <= pm.char_h / 2)]
    row = row[np.argsort(row[:, 2])][-6:]
    if len(row) < 6 or (np.maximum(row[:, 2] - row[:, 0], row[:, 3] - row[:, 1]) >= pm.char_lo).any():
        return False
    steps = np.diff(row[:, 2])
    return bool(steps.max() <= 2 * np.median(steps))


def _recover_missed_text(ink_labels, boxes, owner, pm: PageMetrics, text_extent=None,
                         pictures=(), formulas=()):
    """Text regions for text the detector did not cover (a missed
    footnote, last line, or a lone short word between two boxes).

    Unassigned components no taller than a character are smeared by the
    word-gap fence horizontally and by the line pitch vertically, so a
    paragraph becomes one blob; blobs holding at least one character-
    sized component become text regions; blobs without a word (two
    letters side by side) on a box of `pictures` or within a word gap of
    it are the picture's. A single letter ("и") is a word where the text
    begins, above or below one of the display `formulas`.
    Returns ``(regions, members)``.
    """
    hs = boxes[:, 3] - boxes[:, 1]
    larger = _larger_letters(owner, boxes, pm)
    letter = pm.is_char(hs) | larger
    cand = np.nonzero((owner < 0) & ((hs <= pm.char_hi) | larger))[0]
    if len(cand) == 0:
        return [], []
    mask = np.isin(ink_labels, cand + 1)
    ky = _odd(pm.pitch) if pm.pitch > 0 else _odd(pm.char_h)
    merged = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((ky, _odd(pm.word_gap_hi)), np.uint8))
    _n, blab, _st, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    pairs = _blob_pairs(blab, ink_labels, mask)
    groups: dict[int, list[int]] = {}
    for b, c in pairs.tolist():
        groups.setdefault(b, []).append(c)
    text_owned = boxes[owner >= 0]
    regions, members = [], []
    for comps in _spaced_rows(list(groups.values()), boxes, letter, text_extent, pm):
        ids = np.array(sorted(comps))
        letters = ids[letter[ids]]
        if not len(letters):
            # specks and dots with no letter are noise, but a faint digit can
            # be printed in pieces that together have the size of a letter
            # (its full stop is no piece: it stands beside the largest one)
            top = boxes[ids[np.argmax(hs[ids])]]
            size = (hs[ids] >= pm.char_lo / 4) & (np.minimum(boxes[ids, 2], top[2]) >= np.maximum(boxes[ids, 0], top[0]))
            b = _union(boxes[ids[size]]) if size.sum() > 1 else (0, 0, 0, 0)
            if not (pm.is_char(np.array([b[3] - b[1]])).all() and (b[3] - b[1]) / 3 <= b[2] - b[0] <= b[3] - b[1]):
                continue
            letters = ids[size]
        in_text_row = any(_same_row(boxes[c], t) for c in letters for t in text_owned)
        has_word = any(_same_row(boxes[a], boxes[b]) for k, a in enumerate(letters)
                       for b in letters[k + 1:])
        box = _union(boxes[ids])
        # a digit printed in pieces: the pieces lie in the box of its letters
        lb = _union(boxes[letters])
        # (and its full stop, which stands within a letter's height of it)
        side = max(pm.char_h, pm.letter_gap)
        whole = bool(((boxes[ids, 0] >= lb[0] - side) & (boxes[ids, 2] <= lb[2] + side)
                      & (boxes[ids, 1] >= lb[1] - pm.letter_gap) & (boxes[ids, 3] <= lb[3] + pm.letter_gap)).all())
        centred = (text_extent is not None and whole
                   and text_extent[0] <= box[0] and box[2] <= text_extent[1]
                   and abs((box[0] + box[2]) - (text_extent[0] + text_extent[1])) / 2.0 <= pm.word_gap_hi)
        joins = (text_extent is not None and whole and pm.pitch > 0
                 and -pm.char_h <= box[0] - text_extent[0] <= 2 * pm.char_h
                 and len(letters) == 1 and boxes[letters[0], 3] - boxes[letters[0], 1] <= boxes[letters[0], 2]
                 - boxes[letters[0], 0] + pm.letter_gap
                 # (the limit of an integral stands right under it)
                 and not ((np.minimum(text_owned[:, 2], box[2]) > np.maximum(text_owned[:, 0], box[0]))
                          & (np.maximum(text_owned[:, 1] - box[3], box[1] - text_owned[:, 3]) < pm.char_lo / 2)).any()
                 and any(max(box[1] - f[3], f[1] - box[3]) <= 2 * pm.pitch
                         and (max(box[1] - f[3], f[1] - box[3]) >= -pm.char_h or f[0] - box[2] > pm.word_gap_hi)
                         for f in formulas))
        led = text_extent is not None and box[0] >= text_extent[1] and _after_dots(box, boxes, letters, pm)
        if not (in_text_row or has_word or centred or joins or led):
            # a lone mark is text only in a row of text (the short word "с"
            # between two detector boxes) or centred in the text column (a
            # section number); alone in a margin or corner, a group needs
            # at least two letters side by side (a word)
            continue
        if not has_word and any(max(pb[0] - box[2], box[0] - pb[2], pb[1] - box[3], box[1] - pb[3])
                                <= pm.word_gap_hi for pb in pictures):
            continue  # on or next to a picture's box with no word: its strokes or label marks
        if text_extent is not None:
            # text the detector missed lies among the text it found, not in
            # the margins (where scan borders and shadows are)
            cx = (box[0] + box[2]) / 2
            beside = has_word and len(text_owned) and any(
                (np.maximum(text_owned[:, 0] - boxes[c, 2], boxes[c, 0] - text_owned[:, 2])[
                    (np.abs(text_owned[:, 3] - boxes[c, 3]) <= pm.char_h / 4)
                    & (text_owned[:, 3] - text_owned[:, 1] >= pm.char_lo)] <= pm.char_h / 2).any() for c in letters)
            if not text_extent[0] <= cx <= text_extent[1] and not (beside or led):
                continue  # (the rest of a number whose first digit was found is no margin)
        regions.append(Region(box, "text", 0.0))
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


def _split_bands(comps: list[int], boxes: np.ndarray, rm: PageMetrics) -> list[list[int]]:
    """Split a row that holds two printed lines (a tail touching the line
    below), whatever its height.

    The letters of one line share a band of heights; those of two lines
    leave a height between that few of them cross. A line is a quarter of
    its neighbour's letters or more, or starts at the row's left edge (the
    short last line of a paragraph): limits and indices do neither. Letters
    over or under a fraction bar do not count.
    """
    b = boxes[comps]
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    bars = b[(w > h) & (h < rm.char_lo)]
    letters = b[h >= rm.char_lo]
    if len(bars) and len(letters):
        cx = (letters[:, 0] + letters[:, 2])[:, None] / 2
        gap = np.maximum(bars[None, :, 1] - letters[:, None, 3], letters[:, None, 1] - bars[None, :, 3])
        letters = letters[~((cx >= bars[:, 0]) & (cx <= bars[:, 2]) & (gap >= 0) & (gap <= rm.char_h)).any(axis=1)]
    if len(letters) < 6:
        return [comps]
    top = int(letters[:, 1].min())
    cover = np.zeros(int(letters[:, 3].max()) - top + 1, dtype=int)
    np.add.at(cover, letters[:, 1] - top, 1)
    np.add.at(cover, letters[:, 3] - top, -1)
    cover = np.cumsum(cover)[:-1]
    above, below = np.maximum.accumulate(cover), np.maximum.accumulate(cover[::-1])[::-1]
    depth = np.minimum(above, below) - cover
    v = int(np.argmax(depth))
    few, many = sorted((int(above[v]), int(below[v])))
    if few < 3 or 2 * cover[v] > few:
        return [comps]
    lowest = np.nonzero(depth == depth[v])[0]
    cut = top + float(np.median(lowest))
    cy = (letters[:, 1] + letters[:, 3]) / 2
    smaller = letters[cy < cut] if above[v] < below[v] else letters[cy >= cut]
    if 4 * few < many and (len(smaller) == 0 or smaller[:, 0].min() - letters[:, 0].min() > rm.char_h):
        return [comps]
    upper = (b[:, 1] + b[:, 3]) / 2 < cut
    parts = [[c for c, u in zip(comps, upper) if u], [c for c, u in zip(comps, upper) if not u]]
    if not all(parts):
        return [comps]
    return [q for p in parts for q in _split_bands(p, boxes, rm)]


def _blob_pairs(blobs: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The distinct rows (blob, component) of the ink in `mask`, sorted.

    A component is connected, so it lies in one blob: one look-up per
    component does for the sorting of all ink pixels."""
    b, c = blobs[mask], labels[mask]
    if len(c) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    home = np.full(int(c.max()) + 1, -1, dtype=np.int64)
    home[c] = b
    if not np.array_equal(home[c], b):  # a component in several blobs
        return np.unique(np.stack([b, c - 1], axis=1), axis=0)
    comps = np.nonzero(home >= 0)[0]
    order = np.argsort(home[comps], kind="stable")
    return np.stack([home[comps], comps - 1], axis=1)[order]


def _same_row(a, b) -> bool:
    return min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(a[3] - a[1], b[3] - b[1])


def _bind_fractions(members: dict, bb: dict, boxes: np.ndarray, rm: PageMetrics) -> None:
    """Keep inline fractions in their line (in place on `members`/`bb`).

    A fraction is a flat bar (wider than tall, thinner than a letter) with
    numerator and denominator stacked directly above and below it, inside
    the bar's width. Row pieces that lie entirely within a bar's width and
    within one letter height above or below it are merged into the bar's
    piece, before rows are formed: otherwise "355" over "113" would become
    two lines of their own. Prose lines above and below an em dash extend
    far beyond it and are never taken.
    """
    for b in list(members):
        if b not in members:
            continue
        for f in list(members[b]):
            x0, y0, x1, y1 = (int(v) for v in boxes[f])
            w, h = x1 - x0, y1 - y0
            if not (w > h and h < rm.char_lo):
                continue
            stacked = []
            for o in list(bb):
                if o == b or o not in members:
                    continue
                # the real ink, not the blob smeared by the word gap
                ob = _union(boxes[members[o]])
                if ob[0] < x0 or ob[2] > x1:
                    continue  # not inside the bar's width
                above = 0 <= y0 - ob[3] <= rm.char_h
                below = 0 <= ob[1] - y1 <= rm.char_h
                if above or below:
                    stacked.append((o, above))
            # the other side may be in the bar's own blob (the denominator
            # smeared into the line that holds the bar)
            own = [c for c in members[b] if c != f
                   and min(boxes[c][2], x1) - max(boxes[c][0], x0) >= 0.5 * (boxes[c][2] - boxes[c][0])]
            own_above = any(0 <= y0 - boxes[c][3] <= rm.char_h for c in own)
            own_below = any(0 <= boxes[c][1] - y1 <= rm.char_h for c in own)
            has_above = own_above or any(a for _, a in stacked)
            has_below = own_below or any(not a for _, a in stacked)
            if stacked and has_above and has_below:
                for o, _ in stacked:
                    members[b].extend(members.pop(o))
                    bb[b] = _union([bb[b], bb[o]])


def _inside_word(part: list[int], f: int, line: list[int], boxes: np.ndarray, rm: PageMetrics) -> bool:
    """Are the letters `part` of a line, over or under the bar `f`, the middle
    or an end of a longer word? Such a word is prose of the neighbour line;
    a numerator, or the symbol under its bar, stands apart. (A bracket that
    reaches past the bar encloses the fraction.) A letter mostly over or under
    the bar belongs to the part, though its end sticks out."""
    x0, y0, x1, y1 = _union(boxes[part])
    part = list(part) + [c for c in line if c != f and c not in part
                         and boxes[f][0] <= (boxes[c][0] + boxes[c][2]) / 2 <= boxes[f][2]
                         and (boxes[c][0] < boxes[f][0] or boxes[c][2] > boxes[f][2])
                         and min(boxes[c][3], y1) > max(boxes[c][1], y0)]
    x0, y0, x1, y1 = _union(boxes[part])
    for c in line:
        b = boxes[c]
        if (c == f or c in part or b[3] - b[1] < rm.char_lo or min(b[3], y1) <= max(b[1], y0)
                or (b[1] < boxes[f][3] and b[3] > boxes[f][1])):
            continue
        if max(b[0] - x1, x0 - b[2]) <= rm.letter_gap:
            return True
    return False


def _rejoin_fraction_parts(lines: list[list[int]], boxes: np.ndarray, rm: PageMetrics) -> list[list[int]]:
    """Merge a line lying entirely within the width of a fraction bar of
    another line, directly above or below the bar (within one letter
    height), into that line. A bar is a flat component (at least a letter
    wide, thinner than a letter). A line of numerators of several fractions
    gives each bar the pieces within its width, when the bar's own line
    holds the other part of the fraction."""
    moved: set[int] = set()  # a piece joins a bar's line once (no ping-pong)
    changed = True
    while changed and len(lines) > 1:
        changed = False
        lb = [_union(boxes[c]) for c in lines]
        for i, comps in enumerate(lines):
            for f in comps:
                x0, y0, x1, y1 = (int(v) for v in boxes[f])
                # at least a letter wide: the breve of a "й" is flat too
                if not (x1 - x0 >= rm.char_h and y1 - y0 < rm.char_lo):
                    continue
                for j, ob in enumerate(lb):
                    if j == i or ob[0] < x0 or ob[2] > x1:
                        continue
                    if 0 <= y0 - ob[3] <= rm.char_h or 0 <= ob[1] - y1 <= rm.char_h:
                        lines[i] = lines[i] + lines[j]
                        del lines[j]
                        changed = True
                        break
                if changed:
                    break
                # a line of several numerators (or denominators) spans more
                # than one bar: its pieces within this bar's width, directly
                # on the side opposite to the bar's own denominator (or
                # numerator), join the bar's line
                def within(c):  # over or under the bar by half its own width at least
                    w = boxes[c][2] - boxes[c][0]
                    ov = min(boxes[c][2], x1) - max(boxes[c][0], x0)
                    return ov >= 0.5 * w

                def spanned(c):  # no wider than the bar: a fraction bar spans its
                    # numerator; a breve or dot does not span the word glyph
                    # of the line above
                    return boxes[c][2] - boxes[c][0] <= x1 - x0

                def stroke(c):  # the other stroke of "=": no numerator, no denominator
                    w, h = boxes[c][2] - boxes[c][0], boxes[c][3] - boxes[c][1]
                    return h < rm.char_lo / 2 and 2 * w > x1 - x0

                inside = [c for c in comps if c != f and within(c) and not stroke(c)]
                has_above = any(0 <= y0 - boxes[c][3] <= rm.char_h for c in inside)
                has_below = any(0 <= boxes[c][1] - y1 <= rm.char_h for c in inside)
                if has_above == has_below:
                    continue
                if _inside_word([c for c in inside if boxes[c][3] - boxes[c][1] >= rm.char_lo] or inside,
                                f, comps, boxes, rm):
                    continue
                for j, other in enumerate(lines):
                    if j == i:
                        continue
                    take = [c for c in other if within(c) and spanned(c) and c not in moved
                            and (0 <= y0 - boxes[c][3] <= rm.char_h if has_below
                                 else 0 <= boxes[c][1] - y1 <= rm.char_h)]
                    if take:
                        # a numerator stands apart in its line; a piece of
                        # a word of the line above (over a broken letter
                        # top taken for a bar) has letters right beside it
                        tb_ = _union(boxes[take])
                        beside = [c for c in other if c not in take
                                  and min(boxes[c][3], tb_[3]) > max(boxes[c][1], tb_[1])
                                  and max(boxes[c][0] - tb_[2], tb_[0] - boxes[c][2]) <= rm.letter_gap]
                        if beside:
                            continue
                    if take:
                        moved.update(take)
                        lines[i] = lines[i] + take
                        rest = [c for c in other if c not in take]
                        if rest:
                            lines[j] = rest
                        else:
                            del lines[j]
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
    return lines


def _line_of_bar(c: int, t: int, lines: list[list[int]], boxes: np.ndarray, rm: PageMetrics) -> int:
    """The line that the mark `c`, nearest to line `t`, belongs to.

    A bar over a symbol (or a rule under a word) can lie inside the box of
    the neighbour line, whose descenders and brackets reach down to it. A
    dash has a free place in its own row; a bar with letters of line `t`
    right above or below it is not in that row. It belongs to the line where
    it covers a whole symbol or word, not the middle of one; else to the line
    whose letters are nearest to it. A numerator that is still a line of its
    own does not take the bar away from the text line.
    """
    x0, y0, x1, y1 = (int(v) for v in boxes[c])
    if not (x1 - x0 >= rm.char_h and y1 - y0 < rm.char_lo):
        return t  # not a bar

    def facing(i):
        """The letters of a line over or under the bar."""
        return [k for k in lines[i] if boxes[k][3] - boxes[k][1] >= rm.char_lo
                and min(boxes[k][2], x1) > max(boxes[k][0], x0)]

    def covers(i):
        """Does the bar cover a whole word of the line, within a letter's height?"""
        return gap(i) <= rm.char_h and not _inside_word(facing(i), c, lines[i], boxes, rm)

    def gap(i):
        """White space between the bar and the letters over or under it."""
        part = facing(i)
        if not part:
            return np.inf
        lb = boxes[part]
        return float(np.maximum(np.maximum(lb[:, 1] - y1, y0 - lb[:, 3]), 0).min())

    def alone(i):
        """Is the line nothing but the letters over or under the bar?"""
        return len(facing(i)) == sum(boxes[k][3] - boxes[k][1] >= rm.char_lo for k in lines[i])

    if not np.isfinite(gap(t)):
        return t
    # the numerator of a fraction in line `t`, still a line of its own
    rows = [i for i in range(len(lines)) if i == t or not (covers(t) and alone(i))]
    return min(rows, key=lambda i: (not covers(i), gap(i), i != t))


def _region_lines(comp_ids: np.ndarray, boxes: np.ndarray, ink_labels: np.ndarray,
                  rm: PageMetrics, page_geo: _LineGeometry,
                  same_font: bool = False) -> tuple[list[list[int]], _LineGeometry]:
    """Group the components of one text region into lines.

    1. Smear by the region's word-gap fence; blobs holding a character-
       sized component are line pieces, the others are marks.
    2. Pieces in the same row are one line (a region is one column, so
       even very wide justified gaps do not separate lines).
    3. A row with two bands of letters, or one taller than a line height plus
       half a pitch, holds several touching lines: split.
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
    pairs = _blob_pairs(blab, crop, mask)
    members: dict[int, list[int]] = {}
    for b, c in pairs.tolist():
        members.setdefault(b, []).append(c)
    if not members:
        return [], page_geo
    bb = {b: tuple(int(v) for v in (bst[b, 0] + x0, bst[b, 1] + y0,
                                     bst[b, 0] + bst[b, 2] + x0, bst[b, 1] + bst[b, 3] + y0))
          for b in members}
    hs = boxes[:, 3] - boxes[:, 1]
    _bind_fractions(members, bb, boxes, rm)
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
    lines = [q for l in lines for q in _split_bands(l, boxes, rm)]

    def lbox(comps):
        return _union(boxes[comps])

    # geometry of this region (fall back to the page's)
    heights = [lbox(c)[3] - lbox(c)[1] for c in lines]
    # line spacing belongs to the block: always measured on this region,
    # as the fundamental period at a lag of at least one line height
    # (the median height of its rows)
    # merged rows (touching lines) are the taller ones: the line height is
    # the median of the lower half of row heights
    if heights:
        hh = np.asarray(heights, dtype=np.float64)
        row_h = float(np.median(hh[hh <= np.median(hh)]))
    else:
        row_h = page_geo.height
    if same_font and page_geo.height > 0:
        # set in the page's font: the page's line height, measured on many
        # lines, beats a median over a few rows (two touching lines can be
        # the region's only "row")
        row_h = page_geo.height
    rows = mask.sum(axis=1) if (hs[comp_ids] >= rm.char_lo).any() else np.zeros(0)
    pitch = line_pitch_from_profile(rows, row_h) if len(rows) else 0.0
    if pitch <= 0 or (same_font and page_geo.pitch > 0):
        # in the page's font the page's pitch, measured on many lines, is
        # the reliable one (a period from three lines is not)
        pitch = page_geo.pitch
    height = row_h
    if pitch > 0 and len(heights) > 1:
        # median line height must come from single lines: drop rows that span more
        single = [hh for hh in heights if hh <= height + pitch / 2]
        height = float(np.median(single)) if single else height
    geo = _LineGeometry(pitch, height, rm.char_h)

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

    # 3b. a split can cut through an inline fraction (its numerator and
    # denominator make the row tall): stacked parts go back to the bar
    lines = _rejoin_fraction_parts(lines, boxes, rm)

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
                    if len(_split_bands(a + b, boxes, rm)) > 1:
                        continue  # two printed lines: the pitch is wrong (twice the true one)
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
            # a mark within a line's row, closer to its ends than a word
            # gap (a dash before a word set apart by a justified space),
            # belongs to that row
            gap = max(lx0 - mb[2], mb[0] - lx1, 0)
            return (dy > 0 or gap > rm.word_gap_hi, dx > 0, dy + dx)

        if not lines:
            break
        t = min(range(len(lines)), key=cost)
        lx0, ly0, lx1, ly1 = line_boxes[t]
        dy = max(ly0 - mb[3], mb[1] - ly1, 0)
        limit = geo.accent_limit
        if dy > limit:
            # a diacritic right over a letter of the line (the breve of
            # "й") may float farther, up to the diacritic limit
            ink = lbox(members[b])
            lb = boxes[lines[t]]
            ov = np.minimum(lb[:, 2], ink[2]) - np.maximum(lb[:, 0], ink[0])
            if ((ov >= 0.5 * (ink[2] - ink[0])) & (hs[lines[t]] >= rm.char_lo)).any():
                limit = geo.diacritic_limit
        if dy > limit:
            ink = lbox(members[b])  # the real ink, not the smeared blob
            if max(ink[2] - ink[0], ink[3] - ink[1]) < rm.char_lo:
                continue  # a speck between lines: smaller than a letter both ways
            extra.append(list(members[b]))  # a rule or other mark of its own
            continue
        for c in members[b]:
            k = _line_of_bar(c, t, lines, boxes, rm)
            lines[k] = lines[k] + [c]

    # 5b. a fraction bar thinner than a letter is a mark: it has reached its
    # line only now, and its numerator may still be a line of its own
    lines = _rejoin_fraction_parts(lines, boxes, rm)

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


def _rescue_marks(built, owner, boxes, hs, pm: PageMetrics) -> None:
    """Give small marks left out of every line to the line they belong to
    (in place), across all text regions of the page.

    - A diacritic (the breve of "й") goes to the line whose letter is right
      below it, overlapping it by half the mark's width, within that line's
      diacritic limit. In tightly set lines it can fall inside the box of
      the line above, or of another region, and be dropped.
    - A comma or period hanging below the baseline, outside every region
      box, goes to the line whose letter it follows within a letter gap,
      its top within the line's height.
    """
    placed = {c for _r, _ids, _rm, lc, _g in built for l in lc for c in l}
    owned = {c for _r, ids, _rm, _lc, _g in built for c in ids.tolist()}
    small = lambda c: max(boxes[c][2] - boxes[c][0], hs[c]) < pm.char_lo
    cand = [c for c in owned if c not in placed and small(c)]
    cand += [c for c in np.nonzero(owner < 0)[0].tolist() if small(c)]
    # marks put in a line whose letters' band they float outside (beyond
    # the accent limit: they would be dropped as specks) may belong to a
    # letter of another line
    for _r, _ids, rm, lc, geo in built:
        for li, l in enumerate(lc):
            lb = boxes[l]
            letter = hs[l] >= rm.char_lo
            if not letter.any():
                continue
            top, bottom = lb[letter, 1].min(), lb[letter, 3].max()
            out = [c for c in l if small(c)
                   and max(top - boxes[c][3], boxes[c][1] - bottom, 0) > geo.accent_limit]
            if out:
                lc[li] = [c for c in l if c not in out]
                cand += out
    if not cand:
        return
    for c in cand:
        mb = boxes[c]
        best, best_gap = None, None
        for bi, (_r, _ids, rm, lc, geo) in enumerate(built):
            for li, l in enumerate(lc):
                lb = boxes[l]
                letter = hs[l] >= rm.char_lo
                if not letter.any():
                    continue
                ov = np.minimum(lb[:, 2], mb[2]) - np.maximum(lb[:, 0], mb[0])
                # the letter below may be in pieces (a broken "и"): their
                # overlaps add up
                below = letter & (ov > 0) & (lb[:, 1] >= mb[3]) & (lb[:, 1] - mb[3] <= geo.diacritic_limit)
                if below.any() and ov[below].sum() >= 0.5 * (mb[2] - mb[0]):
                    gap = float((lb[below, 1] - mb[3]).min())
                    if best_gap is None or gap < best_gap:
                        best, best_gap = (bi, li), gap
                    continue
                if owner[c] >= 0:
                    continue  # trailing punctuation: only ink of no region
                top, bottom = lb[letter, 1].min(), lb[letter, 3].max()
                follows = letter & (mb[0] - lb[:, 2] >= 0) & (mb[0] - lb[:, 2] <= rm.letter_gap)
                if follows.any() and top <= mb[1] <= bottom:
                    gap = float((mb[0] - lb[follows, 2]).min())
                    if best_gap is None or gap < best_gap:
                        best, best_gap = (bi, li), gap
        if best is not None:
            bi, li = best
            built[bi][3][li] = built[bi][3][li] + [c]


def _attach_dashes(built, regions, owner, boxes, hs, pm: PageMetrics) -> None:
    """Give dashes left out of every line to their line (in place): in
    "— ...yes" only dots stand beside the dash, and at the end of a line the
    dash can lie in the detector's box of a picture, outside the drawing.

    A dash is long and thin, stands half-way up the letters of its line,
    beside it by no more than a word gap or in a gap of it.
    """
    placed = {c for _r, _ids, _rm, lc, _g in built for l in lc for c in l}
    ws = boxes[:, 2] - boxes[:, 0]
    for c in np.nonzero((ws >= pm.char_h) & (ws <= 4 * pm.char_h) & (ws > 3 * hs) & (hs < pm.char_lo / 2))[0].tolist():
        if c in placed:
            continue
        x0, y0, x1, y1 = boxes[c]
        if owner[c] >= 0:
            r = regions[owner[c]]
            if r.is_text or r.kind != "image" or min(x1, r.box[2]) > max(x0, r.box[0]) and min(
                    y1, r.box[3]) > max(y0, r.box[1]):
                continue
        best = None
        for bi, (_r, _ids, rm, lc, _geo) in enumerate(built):
            for li, l in enumerate(lc):
                lb = boxes[l]
                tall = pm.is_char(hs[l]) & (rm is pm)
                if tall.sum() < 3 or not (lb[:, 1].min() < y0 and y1 < lb[:, 3].max()):
                    continue
                gap = np.maximum(lb[:, 0] - x1, x0 - lb[:, 2])
                within = (lb[tall, 2] <= x0).any() and (lb[tall, 0] >= x1).any()
                if gap.min() < 0 or gap.min() > pm.word_gap_hi and not within:
                    continue
                # the small letters nearest to it: their middle
                near = lb[tall][np.argsort(gap[tall])[:6]]
                foot = float(np.median(near[:, 3]))
                off = abs((y0 + y1) / 2 - (foot - pm.char_h / 2))
                if off <= pm.char_h / 3 and (best is None or off < best[0]):
                    best = (off, bi, li)
        if best is not None:
            _, bi, li = best
            built[bi][3][li] = list(built[bi][3][li]) + [c]


def _attach_limits(built, owner, boxes, hs, pm: PageMetrics) -> set[int]:
    """Give the small letters under or over a line's ink to that line (in
    place): the index of a sum or union, "n -> oo" under "lim". Returns them.

    They are smaller than a letter and farther from the line than an accent,
    so they were left out as specks; a speck is smaller than half a letter.
    The nearest line wins, within its diacritic limit; what stands beside
    an attached mark in the same row comes along.
    """
    placed = {c for _r, _ids, _rm, lc, _g in built for l in lc for c in l}
    owned = {int(c) for _r, ids, _rm, _lc, _g in built for c in ids}
    size = np.maximum(boxes[:, 2] - boxes[:, 0], hs)
    cand = [c for c in range(len(boxes)) if c not in placed and (c in owned or owner[c] < 0)
            and pm.char_lo / 2 <= size[c] < pm.char_lo]
    lines = [(bi, li, boxes[l], geo) for bi, (_r, _ids, _rm, lc, geo) in enumerate(built)
             for li, l in enumerate(lc) if (hs[l] >= pm.char_lo).any()]
    home: dict[int, tuple[int, int]] = {}
    gaps: dict[int, float] = {}
    for c in cand:
        x0, y0, x1, y1 = boxes[c]
        best = None
        for bi, li, lb, geo in lines:
            over = np.minimum(lb[:, 2], x1) - np.maximum(lb[:, 0], x0) >= (x1 - x0) / 2
            near = over & (lb[:, 3] - lb[:, 1] >= pm.char_lo)
            if not near.any():
                continue
            gap = float(np.maximum(np.maximum(lb[near, 1] - y1, y0 - lb[near, 3]), 0).min())
            if gap <= geo.diacritic_limit and (best is None or gap < best):
                best, home[c] = gap, (bi, li)
                gaps[c] = gap
    # the signs of one row ("n + 1") go together, to the line nearest to one of them
    changed = True
    while changed:
        changed = False
        for c in home:
            for d in home:
                a, b = boxes[c], boxes[d]
                if gaps[d] < gaps[c] and home[c] != home[d] and _same_row(a, b) and max(
                        a[0] - b[2], b[0] - a[2]) <= pm.letter_gap:
                    home[c], gaps[c], changed = home[d], gaps[d], True
    grown = True
    while grown:
        grown = False
        for c in cand:
            if c in home:
                continue
            for d in home:
                a, b = boxes[c], boxes[d]
                if _same_row(a, b) and max(a[0] - b[2], b[0] - a[2]) <= pm.letter_gap:
                    home[c], grown = home[d], True
                    break
    for c, (bi, li) in home.items():
        built[bi][3][li] = list(built[bi][3][li]) + [c]
    return set(home)


def _attach_brackets(built, regions, owner, boxes, hs, labels, pm: PageMetrics) -> None:
    """Give a large bracket in a text line ("m(U A)" around a union with its
    limits) to that line (in place): it is taller than a line and was left
    out as a frame. The line runs through its middle, with a letter next to
    it on its inner side.
    """
    from page_segmentation.formulas import _bracket

    placed = {int(c) for _r, _ids, _rm, lc, _g in built for l in lc for c in l}
    reach = max(pm.word_gap_hi, pm.char_h)
    for c in np.nonzero(hs > pm.char_hi)[0]:
        c = int(c)
        x0, y0, x1, y1 = (int(v) for v in boxes[c])
        if c in placed or owner[c] >= 0 and not regions[owner[c]].is_text or 2 * (x1 - x0) > y1 - y0:
            continue
        side = _bracket(labels[y0:y1, x0:x1] == c + 1, pm.char_h)
        if not side:
            continue
        mid, best = (y0 + y1) / 2, None
        for _r, _ids, rm, lc, _geo in built:
            for l in lc:
                lb = boxes[l]
                gap = lb[:, 0] - x1 if side > 0 else x0 - lb[:, 2]
                beside = (gap >= -(x1 - x0) / 2) & (gap <= reach) & (hs[l] >= rm.char_lo)
                if not beside.any():
                    continue
                off = abs(float(np.median((lb[beside, 1] + lb[beside, 3]) / 2)) - mid)
                if off <= pm.char_h and (best is None or off < best[0]):
                    best = off, l, lc
        if best is not None:
            _off, l, lc = best
            lc[next(i for i, q in enumerate(lc) if q is l)] = list(l) + [c]


def _attach_tall_signs(built, dropped, boxes, hs, pm: PageMetrics) -> None:
    """Give tall ink within a text line (a root over a fraction, a brace) to
    that line (in place). It was left out as a frame or a blot, but most
    letters at a frame are not of one line, and a blot at the edge of the
    page stands outside the block.
    """
    placed = {int(c) for _r, _ids, _rm, lc, _g in built for l in lc for c in l}
    reach = max(pm.word_gap_hi, pm.char_h)
    for c in dropped:
        if c in placed:
            continue
        x0, y0, x1, y1 = (int(v) for v in boxes[c])
        mid, found = (y0 + y1) / 2, []
        for _r, _ids, rm, lc, _geo in built:
            for i, l in enumerate(lc):
                lb = boxes[l]
                near = ((lb[:, 1] + lb[:, 3] > 2 * y0) & (lb[:, 1] + lb[:, 3] < 2 * y1)
                        & (lb[:, 2] >= x0 - reach) & (lb[:, 0] <= x1 + reach))
                letters = near & (hs[l] >= rm.char_lo)
                if letters.any():
                    found.append((int(letters.sum()), lc, i, lb[near], lb[letters]))
        if not found:
            continue
        # (a numerator can still be a line of its own)
        n, lc, i, near, letters = max(found, key=lambda f: f[0])
        if 2 * n <= sum(f[0] for f in found):
            continue
        off = abs(float(np.median((letters[:, 1] + letters[:, 3]) / 2)) - mid)
        # (at the start or end of its line it stands among the lines of the block)
        column = _union(boxes[np.concatenate([np.asarray(l) for l in lc])])
        if off <= pm.char_h and (near[:, 0].min() < x0 or x0 >= column[0] - pm.char_h) and (
                near[:, 2].max() > x1 or x1 <= column[2] + pm.char_h):
            lc[i] = list(lc[i]) + [c]


def _loose_rows(built, owner, boxes, hs, pm: PageMetrics) -> list[np.ndarray]:
    """Rows of signs that belong to no region and are too small for letters
    of the text: the "E ∋ x → a" under a "lim" may be one."""
    placed = {int(c) for _r, _ids, _rm, lc, _g in built for l in lc for c in l}
    size = np.maximum(hs, boxes[:, 2] - boxes[:, 0])
    ids = [int(c) for c in np.nonzero((owner < 0) & (size >= pm.char_lo / 2) & (hs <= pm.char_hi)
                                      & (size <= 2 * pm.char_h))[0] if int(c) not in placed]
    rows: list[list[int]] = []
    for c in sorted(ids, key=lambda c: int(boxes[c, 0])):
        for row in rows:
            last = boxes[row[-1]]
            if boxes[c, 0] - last[2] <= pm.char_h and any(_same_row(boxes[c], boxes[d]) for d in row):
                row.append(c)
                break
        else:
            rows.append([c])
    # (a lone piece much lower than a letter is a speck or a dash)
    return [np.array(r) for r in rows if hs[r].max() >= pm.char_lo * (1 / 2 if len(r) > 1 else 2 / 3)]


def _limit_lines(built, boxes, hs, pm: PageMetrics, loose=()) -> set[int]:
    """Give lines that hold nothing but limits to the line of their signs (in
    place). Returns the components moved.

    The "k=1" under a sum is as large as small letters, so it makes a line of
    its own. Every piece of such a line (parted by more than a letter is high)
    stands centred close under or over a sign taller than letters; or, under
    a word like "lim", it is lower than letters with a stem and nearer to the
    word than the lines of the page are to each other. The `loose` rows of
    signs no region has are tried as well, and stay out if they fit nowhere.
    """
    extra = len(built)
    built = [*built, *((None, r, pm, [r], None) for r in loose)]
    lines = [(bi, li, np.asarray(l, dtype=np.int64)) for bi, (_r, _ids, _rm, lc, _g) in enumerate(built)
             for li, l in enumerate(lc) if len(l)]
    sure = sum(bi < extra for bi, *_ in lines)  # the lines of the text come first
    letters = np.concatenate([hs[l] for *_, l in lines[:sure]]) if sure else np.zeros(0)
    letters = letters[letters >= pm.char_lo]
    if len(letters) == 0 or pm.pitch <= 0:
        return set()
    x = float(np.median(letters))
    moves = []
    for bi, li, l in lines:
        lb = boxes[l]
        if lb[:, 3].max() - lb[:, 1].min() > 2 * x or hs[l].max() > 1.4 * x:
            continue
        pieces = []
        for k in np.argsort(lb[:, 0]):
            if pieces and lb[k, 0] - pieces[-1][2] <= x:
                pieces[-1] = _union([pieces[-1], lb[k]])
            else:
                pieces.append(tuple(lb[k]))
        best = None
        for bj, lj, t in lines[:sure]:
            if (bj, lj) == (bi, li):
                continue
            tb = boxes[t]
            total, stem = 0.0, False
            for x0, y0, x1, y1 in pieces:
                mid, near = (x0 + x1) / 2, None
                over = np.minimum(tb[:, 2], x1) - np.maximum(tb[:, 0], x0) > 0
                gap = np.maximum(tb[:, 1] - y1, y0 - tb[:, 3])
                for k in np.nonzero(over & (hs[t] >= 1.5 * x))[0]:
                    w = tb[k, 2] - tb[k, 0]
                    # (a last line of text centred under a "ф" is far wider than it; limits are
                    # at most 2.5 times as wide as their sign in the books seen)
                    # What is wider than its sign is centred on it; the 3 of a cube root is not.
                    off = abs((tb[k, 0] + tb[k, 2]) / 2 - mid)
                    if x1 - x0 <= 3 * min(w, hs[t][k]) and hs[t][k] >= 1.8 * x \
                            and off <= max(w, x) / (2 if x1 - x0 <= w else 4) \
                            and -x / 2 <= gap[k] <= x and w >= x / 2:
                        near = float(gap[k]) if near is None else min(near, float(gap[k]))
                if near is None:
                    break
                total += max(near, 0.0)
            else:
                if best is None or total < best[0]:
                    best = (total, bj, lj)
        # (a footnote rule is wider than any limit)
        if best is None and len(pieces) == 1 and hs[l].max() <= 1.05 * x and (
                pieces[0][2] - pieces[0][0] <= 6 * x or bi >= extra and len(l) > 1):
            best = _under_word(pieces[0], l, lines[:sure], (bi, li), boxes, hs, x, pm, 0.8 if bi < extra else 1.0)
        if best is not None:
            moves.append((bi, li, best[1], best[2]))
    gone = {(bi, li) for bi, li, *_ in moves}
    moved: set[int] = set()
    for bi, li, bj, lj in moves:
        if (bj, lj) in gone:
            continue
        moved.update(int(c) for c in built[bi][3][li])
        built[bj][3][lj] = list(built[bj][3][lj]) + [int(c) for c in built[bi][3][li]]
        built[bi][3][li] = []
    for _r, _ids, _rm, lc, _g in built:
        lc[:] = [l for l in lc if len(l)]
    return moved


def _adopt_small_ink(out: list, boxes: np.ndarray, pm: PageMetrics) -> None:
    """Small signs that no line and no block has, given to what they stand at
    (in place, when the layout is finished).

    - A piece of a row ("n" of "n = 1") goes with the small signs beside it.
    - Limits over and under a sum, an integral or "lim", the numerator of a
      small fraction: to the nearest word or formula above or below, not
      farther than a letter is high.
    - A bar goes to the one word it covers.
    - A letter beside a picture is its label.
    What is farther off, or as small as a speck, is left alone."""
    # a letter that touches a formula is its first or last one
    for r in [r for r in out if r.is_text and len(r.lines) == 1 and len(r.lines[0].words) == 1
              and len(r.lines[0].words[0].glyphs) <= 2]:
        for f in out:
            if f.kind == "formula" and not f.is_text and f.box[1] <= r.box[1] and r.box[3] <= f.box[3] and max(
                    f.box[0] - r.box[2], r.box[0] - f.box[2]) <= pm.letter_gap:
                f.box = _union([f.box, r.box])
                out[:] = [q for q in out if q is not r]
                break
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    words = [(ln, wd) for r in out for ln in r.lines for wd in ln.words]
    blocks = [r for r in out if not r.is_text]
    placed = np.zeros(len(boxes), dtype=bool)
    for _ln, wd in words:
        for g in wd.glyphs:
            placed[g.components] = True
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    for r in blocks:
        x0, y0, x1, y1 = r.box
        placed |= (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
    size = np.maximum(w, h)
    bar = (w >= 4 * h) & (w >= pm.char_lo)
    free = np.nonzero(~placed & (size >= pm.char_lo / 2) & (h <= pm.char_hi) & ((w <= 2 * pm.char_hi) | bar))[0]
    if not len(free) or not words and not blocks:
        return

    # rows of signs: "n -> oo", "i = 1"
    group = {int(c): {int(c)} for c in free}
    for i, a in enumerate(free):
        for b in free[i + 1:]:
            if _same_row(boxes[a], boxes[b]) and max(
                    boxes[a][0] - boxes[b][2], boxes[b][0] - boxes[a][2]) <= pm.letter_gap + pm.char_lo / 2:
                both = group[int(a)] | group[int(b)]
                for c in both:
                    group[c] = both
    groups = list({min(g): sorted(g) for g in group.values()}.values())
    wb = np.array([wd.box for _ln, wd in words], dtype=np.float64).reshape(-1, 4)

    def glyphs_at(k, box, slack=0.0):
        return [g for g in words[k][1].glyphs if min(g.box[2], box[2]) - max(g.box[0], box[0]) > -slack]

    def beside(box):
        """The word whose small signs go on in the row of `box`."""
        for k in np.nonzero((wb[:, 1] < box[3]) & (wb[:, 3] > box[1]) & (wb[:, 0] <= box[2] + pm.char_lo)
                            & (wb[:, 2] >= box[0] - pm.char_lo))[0]:
            base = words[k][0].baseline_at((box[0] + box[2]) / 2)
            for q in (boxes[c] for g in words[k][1].glyphs for c in g.components if c < len(boxes)):
                # signs off the line of text: over it or under it
                off = q[3] <= base - pm.char_lo or q[1] >= base
                if off and _same_row(q, box) and q[3] - q[1] <= pm.char_h and max(
                        q[0] - box[2], box[0] - q[2]) <= pm.letter_gap + pm.char_lo / 2:
                    return int(k)
        return None

    def takes_limits(k, near, box):
        """Can the word have a sign over or under it at these glyphs? 2: a sum,
        a union, a fraction bar; 1: "lim", a word with mathematical signs; 0: prose."""
        middle = (box[0] + box[2]) / 2
        for q in (boxes[c] for g in near for c in g.components if c < len(boxes)):
            wide, high = q[2] - q[0], q[3] - q[1]
            at = abs((q[0] + q[2]) / 2 - middle) <= pm.char_lo / 2
            if at and (high > 1.2 * pm.char_h and wide >= pm.char_lo and high > 1.3 * words[k][0].x_height
                       and len(words[k][1].glyphs) <= 2 or wide >= 4 * high and wide >= box[2] - box[0]):
                return 2
        parts = [boxes[c] for g in words[k][1].glyphs for c in g.components if c < len(boxes)]
        letters = [q for q in parts if q[3] - q[1] >= pm.char_lo]
        if len(letters) <= 4 and abs((words[k][1].box[0] + words[k][1].box[2]) / 2 - middle) <= pm.char_lo:
            return 1
        return int(any(q[2] - q[0] >= max(4 * (q[3] - q[1]), pm.char_lo)
                       or q[3] - q[1] >= max(4 * (q[2] - q[0]), 1.2 * pm.char_h) for q in parts))

    def over_or_under(box, limit, share, prose=False):
        """The word (its index) or block nearest above or below `box`; a sum or
        a fraction bar before others. Prose has only bars over it."""
        best = None
        width = box[2] - box[0]
        for k in np.nonzero((wb[:, 0] < box[2]) & (wb[:, 2] > box[0])
                            & (wb[:, 1] - box[3] <= limit) & (box[1] - wb[:, 3] <= limit))[0]:
            near = glyphs_at(k, box)
            near = [g for g in near if g.box[3] - g.box[1] >= pm.char_lo / 2 or g.box[2] - g.box[0] >= pm.char_lo / 2]
            if not near:
                continue
            u = _union([g.box for g in near])
            if min(u[2], box[2]) - max(u[0], box[0]) < share * width:
                continue
            gap = max(min(max(g.box[1] - box[3], box[1] - g.box[3]) for g in near), 0)
            rank = 1 if prose else takes_limits(k, near, box)
            if gap <= limit and rank and size_of(box) >= words[k][0].x_height / 2 and (
                    best is None or (-rank, gap) < best[:2]):
                best = -rank, gap, int(k)
        for r in blocks:
            if r.kind == "formula":
                x0, y0, x1, y1 = r.box
                gap = max(y0 - box[3], box[1] - y1, 0)
                if min(x1, box[2]) - max(x0, box[0]) >= share * width and gap <= limit and (
                        best is None or (-1, gap) < best[:2]):
                    best = -1, gap, r
        return best and best[2]

    def size_of(box):
        return max(box[2] - box[0], box[3] - box[1])

    for ids in groups:
        box = _union(boxes[ids])
        home = None
        if box[2] - box[0] >= 4 * (box[3] - box[1]) and box[3] - box[1] <= pm.char_lo / 2:
            home = over_or_under(box, pm.char_h / 2, 0.8, prose=True)
            if box[2] - box[0] > pm.char_hi and isinstance(home, int) and box[1] > words[home][1].box[1]:
                home = None  # a long rule under a word parts the footnotes
        elif max(size[c] for c in ids) >= pm.char_h / 2:
            home = beside(box)
            if home is None:
                home = over_or_under(box, pm.char_h, 0.5)
            if home is None and max(h[c] for c in ids) >= pm.char_lo:  # a picture's label
                for r in blocks:
                    if r.kind in ("image", "chart") and max(r.box[0] - box[2], box[0] - r.box[2]) <= pm.word_gap_hi \
                            and min(r.box[3], box[3]) - max(r.box[1], box[1]) >= (box[3] - box[1]) / 2:
                        home = r
                        break
        if home is None:
            continue
        if not isinstance(home, int):
            grown = _union([home.box, box])
            if not any(_box_overlap(grown, q.box) > _box_overlap(home.box, q.box) for q in out if q is not home):
                home.box = grown
            continue
        ln, wd = words[home]
        # one glyph with the signs they belong to: never parted
        own = glyphs_at(home, box) or [min(wd.glyphs, key=lambda g: max(g.box[0] - box[2], box[0] - g.box[2]))]
        own[0].components = [c for g in own for c in g.components] + [int(c) for c in ids]
        own[0].box = tuple(int(v) for v in _union([g.box for g in own] + [box]))
        wd.glyphs = [g for g in wd.glyphs if not any(g is q for q in own[1:])]
        wd.box = tuple(int(v) for v in _union([g.box for g in wd.glyphs]))
        wb[home] = wd.box
        ln.box = _union([q.box for q in ln.words])
    for r in out:
        if r.is_text and r.lines:
            r.box = _union([r.box] + [ln.box for ln in r.lines])


def _box_overlap(a, b) -> float:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _under_word(piece, own, lines, me, boxes, hs, x: float, pm: PageMetrics, reach: float = 0.8):
    """The line with the word ("lim") that `piece` is centred under, or None.
    Its letters are smaller than those of that line."""
    x0, y0, x1, y1 = piece
    for bj, lj, t in lines:
        if (bj, lj) == me:
            continue
        tb = boxes[t]
        high = hs[t] >= pm.char_lo
        over = high & (np.minimum(tb[:, 2], x1) - np.maximum(tb[:, 0], x0) > 0)
        rest = tb[high & ~over]
        if not over.any() or not len(rest):
            continue
        # one word is over it, not a stretch of the line
        word = tb[over][np.argsort(tb[over, 0])]
        if (word[1:, 0] - np.maximum.accumulate(word[:, 2])[:-1] > pm.letter_gap).any():
            continue
        if np.median(hs[own]) > 0.9 * np.percentile(hs[t][high], 25):
            continue
        foot = float(np.median(tb[over, 3]))
        # nearer than the next line of text would be
        if not 0 <= y0 - foot <= x or y1 - foot > reach * pm.pitch:
            continue
        # the letters over it are a word of their own, with it in the middle
        a, b = float(tb[over, 0].min()), float(tb[over, 2].max())
        clear = min([a - q for q in rest[:, 2] if q <= a] + [q - b for q in rest[:, 0] if q >= b] + [pm.pitch])
        if abs((a + b) / 2 - (x0 + x1) / 2) <= x / 2 and clear > pm.letter_gap:
            return 0.0, bj, lj
    return None


def _line_glyphs(comps: list[int], boxes: np.ndarray, accent_limit: float,
                 diacritic_limit: float | None = None, char_lo: float = 0.0) -> list[Glyph]:
    """Merge stacked pieces of one line into glyphs, ordered left to right.

    Pieces are stacked when one overlaps the other horizontally by at
    least half of the narrower width (a dot over ``i``, the parts of a
    fraction); they join when their vertical gap is within the accent
    limit, or, for a diacritic (a piece smaller than a letter both ways
    above a letter-high one, the breve of "й"), within the diacritic limit.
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
            gap = max(by0 - ay1, ay0 - by1, 0)
            if gap > accent_limit:
                if diacritic_limit is None or gap > diacritic_limit:
                    continue
                # a small mark over a letter (not the dots of a colon or
                # the bars of "=", both small)
                (ux0, uy0, ux1, uy1), (lx0, ly0, lx1, ly1) = (
                    ((ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1)) if ay1 <= by0
                    else ((bx0, by0, bx1, by1), (ax0, ay0, ax1, ay1)))
                if max(ux1 - ux0, uy1 - uy0) >= char_lo or ly1 - ly0 < char_lo:
                    continue
            uf.union(i, j)
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(comps):
        groups.setdefault(uf.find(i), []).append(c)
    # a smaller piece within another glyph's horizontal span (a speck
    # between the strokes of a "й" whose breve joined them, dust under a
    # letter) belongs to that glyph: on its own it would sort before the
    # wider glyph and open a false word gap
    gl = [list(g) for g in groups.values()]
    gb = [_union(boxes[g]) for g in gl]
    order = sorted(range(len(gl)), key=lambda i: -(gb[i][2] - gb[i][0]) * (gb[i][3] - gb[i][1]))
    merged = [False] * len(gl)
    for i in order:
        if merged[i]:
            continue
        for j in range(len(gl)):
            if j == i or merged[j]:
                continue
            smaller = (gb[j][2] - gb[j][0] < gb[i][2] - gb[i][0]
                       and gb[j][3] - gb[j][1] < gb[i][3] - gb[i][1])
            if gb[i][0] <= gb[j][0] and gb[j][2] <= gb[i][2] and smaller:
                gl[i] += gl[j]
                gb[i] = _union([gb[i], gb[j]])  # the box is what gets cut from the page
                merged[j] = True
    glyphs = [Glyph(gb[i], sorted(gl[i])) for i in range(len(gl)) if not merged[i]]
    glyphs.sort(key=lambda g: (g.box[0] + g.box[2]) / 2)
    return glyphs


def _drop_floating_marks(glyphs: list[Glyph], is_char: np.ndarray, accent_limit: float,
                         char_lo: float, keep=frozenset()) -> list[Glyph]:
    """Drop specks: glyphs without a letter, smaller than a letter in both
    directions, floating farther than the accent limit from the band of
    the line's letters. Anything larger (an index row, a limit, a rule)
    is content and stays, and so do the components in `keep`."""
    if not is_char.any() or not np.isfinite(accent_limit):
        return glyphs
    top = min(g.box[1] for g, c in zip(glyphs, is_char) if c)
    bot = max(g.box[3] for g, c in zip(glyphs, is_char) if c)

    def speck(g):
        x0, y0, x1, y1 = g.box
        return max(x1 - x0, y1 - y0) < char_lo and max(top - y1, y0 - bot, 0) > accent_limit

    out = [g for g, c in zip(glyphs, is_char) if c or not speck(g) or not keep.isdisjoint(g.components)]
    return out or glyphs


def _median_word_space(b: np.ndarray, pm: PageMetrics) -> float:
    """Median space between words (gaps wider than a letter gap) in rows."""
    order = np.argsort((b[:, 1] + b[:, 3]) / 2.0)
    rows: list[list[np.ndarray]] = []
    for k in order:
        for row in rows:
            if _same_row(row[0], b[k]):
                row.append(b[k])
                break
        else:
            rows.append([b[k]])
    gaps = []
    for row in rows:
        r = np.array(row)
        r = r[np.argsort(r[:, 0])]
        right = np.maximum.accumulate(r[:, 2])
        g = r[1:, 0] - right[:-1]
        gaps.extend(g[g > pm.letter_gap].tolist())
    return float(np.median(gaps)) if gaps else pm.letter_gap


def _multiword_rows(b: np.ndarray, pm: PageMetrics) -> bool:
    """Do most rows of these component boxes hold several words?

    A text column holds lines of words; a column of single tokens (list
    numbers, page numbers in a table of contents) does not.
    """
    if len(b) == 0:
        return False
    order = np.argsort((b[:, 1] + b[:, 3]) / 2.0)
    rows: list[list[np.ndarray]] = []
    for k in order:
        for row in rows:
            if _same_row(row[0], b[k]):
                row.append(b[k])
                break
        else:
            rows.append([b[k]])
    multi = 0
    for row in rows:
        r = np.array(row)
        r = r[np.argsort(r[:, 0])]
        right = np.maximum.accumulate(r[:, 2])
        if len(r) > 1 and (r[1:, 0] - right[:-1] > pm.letter_gap).any():
            multi += 1
    return 2 * multi > len(rows)


def _split_at_gutters(regions, owner, boxes, pm: PageMetrics):
    """Split text regions that span two columns.

    The detector sometimes draws one box over a caption and the text column
    beside it. Such a box has a gutter: an empty vertical strip, wider than
    a letter gap, running through all its rows, with text on both sides in
    at least two rows when it is wider than the word-gap fence, else in
    three (stretched word spaces of justified lines never line up through
    three lines).
    Each part takes the kind of the text region it continues vertically
    (directly above or below, overlapping it horizontally), else keeps the
    original kind.
    """
    hs = boxes[:, 3] - boxes[:, 1]
    mid_x, mid_y = (boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0
    out = list(regions)
    owner = owner.copy()
    for ri in range(len(regions)):
        r = regions[ri]
        if not r.is_text:
            continue
        comps = np.nonzero(owner == ri)[0]
        if len(comps) < 2:
            continue
        b = boxes[comps]
        # rows of the region: two rows at least
        ys = sorted(set(int(v) for v in (b[:, 1] + b[:, 3]) // 2))
        if ys[-1] - ys[0] < pm.char_hi:
            continue
        order = np.argsort(b[:, 0])
        # candidate gutters: empty vertical strips through all the rows,
        # wider than a letter gap
        # (narrower than the word-gap fence, a gutter must still be wider
        # than the block's ordinary word space: word spaces that happen to
        # line up overlap in a strip narrower than one space)
        space = _median_word_space(b, pm)
        # (a formula in the middle of the lines is a block of its own: the
        # strip it leaves in the text is not empty)
        others = (owner >= 0) & (owner != ri) & (mid_y > b[:, 1].min()) & (mid_y < b[:, 3].max())
        cands = []
        right = b[order[0], 2]
        for k in order[1:]:
            if b[k, 0] - right > space and not (
                    others & (mid_x > right) & (mid_x < b[k, 0])).any():
                cands.append(((right + b[k, 0]) / 2, b[k, 0] - right))
            right = max(right, b[k, 2])
        allc = np.nonzero(owner == ri)[0]
        cx = (boxes[allc, 0] + boxes[allc, 2]) / 2.0
        parts = None
        for cut, width in cands:
            ps = [allc[cx < cut], allc[cx >= cut]]
            if any(len(p) == 0 for p in ps):
                continue
            # a gutter separates two columns: text on both sides of it in
            # several different rows (a short centred last line of a
            # caption leaves an empty strip on one side, which is no
            # gutter). Wider than the word-gap fence, two rows prove it;
            # narrower, it must run through three (justified word spaces
            # never line up through three lines)
            rows_both = []
            for lc in ps[0]:
                if any(_same_row(boxes[lc], boxes[rc]) for rc in ps[1]):
                    cy = (boxes[lc, 1] + boxes[lc, 3]) / 2.0
                    if all(abs(cy - y) >= pm.char_h for y in rows_both):
                        rows_both.append(cy)
            need = 2 if width > pm.word_gap_hi else 3
            # (the numerators of fractions are no row of their own: that many
            # rows reach over that many line pitches, less a half)
            if len(rows_both) < need or max(rows_both) - min(rows_both) < (need - 1.5) * pm.pitch:
                continue
            if width <= pm.word_gap_hi and not all(_multiword_rows(boxes[p], pm) for p in ps):
                continue  # a list's number column, not a text column
            parts = ps
            break
        if parts is None:
            continue
        new_ids = []
        for p in parts:
            pb = _union(boxes[p])
            kind = r.kind
            for k, o in enumerate(regions):
                if k == ri or not o.is_text:
                    continue
                if min(pb[2], o.box[2]) <= max(pb[0], o.box[0]):
                    continue
                if max(o.box[1] - pb[3], pb[1] - o.box[3], 0) <= pm.pitch:
                    kind = o.kind
                    break
            out.append(Region(pb, kind, r.score))
            new_ids.append(len(out) - 1)
            owner[p] = len(out) - 1
    keep = [i for i in range(len(out)) if (owner == i).any() or not out[i].is_text]
    remap = np.full(len(out), -1, dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    new_owner = np.where(owner >= 0, remap[np.maximum(owner, 0)], -1)
    return [out[i] for i in keep], new_owner


def _merge_regions_sharing_lines(regions, owner, ink_labels, boxes, pm: PageMetrics):
    """Merge text regions that hold pieces of the same text line.

    The detector sometimes cuts one line into several boxes, and the
    recovery step adds the leftovers. Regions merge only when they are
    of the same kind or one of them was recovered (a caption is never
    merged into the body text beside it). Line pieces are words smeared
    by the word-gap fence; pieces of one smeared blob join directly. Two
    pieces in the same row with a wider gap join unless the gap is a
    gutter: whitespace that the other lines shared by the two regions do
    not cross (majority of those lines; a line crosses when no empty run
    wider than a word gap overlaps the gap), or, when the regions share
    no other line, whitespace with no text right above it nor below it.
    """
    text = [i for i, r in enumerate(regions) if r.is_text]
    if len(text) < 2:
        return regions, owner

    # the detected kinds in each group: a recovered region (score 0) may
    # join any group, but a group never holds two different detected kinds
    # (a recovered scan border next to a caption and a text column must
    # not chain them together)
    uf = _UnionFind(len(regions))
    kinds = [({r.kind} if r.score > 0.0 else set()) for r in regions]

    def compatible(i, j):
        ki, kj = kinds[uf.find(i)], kinds[uf.find(j)]
        return not ki or not kj or ki == kj

    def join(i, j):
        ri, rj = uf.find(i), uf.find(j)
        if ri != rj:
            merged = kinds[ri] | kinds[rj]
            uf.union(ri, rj)
            kinds[uf.find(ri)] = merged

    hs = boxes[:, 3] - boxes[:, 1]
    sel = np.nonzero(np.isin(owner, text) & (hs <= pm.char_hi))[0]
    if len(sel) == 0:
        return regions, owner
    mask = np.isin(ink_labels, sel + 1)
    merged = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((1, _odd(pm.word_gap_hi)), np.uint8))
    _n, blab, bst, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    bboxes = _stats_boxes(bst)
    piece_regions: dict[int, set[int]] = {}
    pairs = _blob_pairs(blab, ink_labels, mask)
    for b, c in pairs.tolist():
        piece_regions.setdefault(b, set()).add(int(owner[c]))

    col_cache: dict[tuple[int, int], bool] = {}

    def columns(i, j):
        """Are regions i and j two columns side by side?

        In the band where both have text, all of one lies left of all of
        the other with an empty strip wider than a letter gap between them.
        Through the height of the shorter of the two, that strip is a
        gutter: no text (of any region) crosses it, and text lies on both
        sides of it in at least three rows, holding several words in most
        rows (word spaces never line up through three lines; a line the
        detector cut in two always has a letter straddling the cut
        somewhere; a list's numbers are single tokens).
        """
        key = (min(i, j), max(i, j))
        if key in col_cache:
            return col_cache[key]
        bi, bj = boxes[sel[owner[sel] == i]], boxes[sel[owner[sel] == j]]
        res = False
        if len(bi) and len(bj):
            y0 = max(bi[:, 1].min(), bj[:, 1].min())
            y1 = min(bi[:, 3].max(), bj[:, 3].max())
            ci = bi[((bi[:, 1] + bi[:, 3]) / 2 >= y0) & ((bi[:, 1] + bi[:, 3]) / 2 <= y1)]
            cj = bj[((bj[:, 1] + bj[:, 3]) / 2 >= y0) & ((bj[:, 1] + bj[:, 3]) / 2 <= y1)]
            # only rows where both have text (a full-width line at the edge
            # of the band belongs to neither column)
            if len(ci) and len(cj):
                ci2 = ci[[any(_same_row(a, c) for c in cj) for a in ci]]
                cj2 = cj[[any(_same_row(a, c) for c in ci) for a in cj]]
                ci, cj = ci2, cj2
            if len(ci) and len(cj):
                if ci[:, 2].max() + pm.letter_gap < cj[:, 0].min():
                    gx0, gx1 = ci[:, 2].max(), cj[:, 0].min()
                elif cj[:, 2].max() + pm.letter_gap < ci[:, 0].min():
                    gx0, gx1 = cj[:, 2].max(), ci[:, 0].min()
                else:
                    gx0 = gx1 = None
                if gx0 is not None:
                    short = bi if bi[:, 3].max() - bi[:, 1].min() <= bj[:, 3].max() - bj[:, 1].min() else bj
                    sb = boxes[sel]
                    cy = (sb[:, 1] + sb[:, 3]) / 2.0
                    strip = sb[(cy >= short[:, 1].min()) & (cy <= short[:, 3].max())]
                    crossing = ((strip[:, 0] < gx1) & (strip[:, 2] > gx0)).any()
                    left = strip[strip[:, 2] <= gx0]
                    right = strip[strip[:, 0] >= gx1]
                    if not crossing and len(left) and len(right):
                        rows: list[float] = []
                        for a in left:
                            if any(_same_row(a, c) for c in right):
                                ay = (a[1] + a[3]) / 2.0
                                if all(abs(ay - y) >= pm.char_h for y in rows):
                                    rows.append(ay)
                        res = (len(rows) >= 3 and _multiword_rows(left, pm)
                               and _multiword_rows(right, pm))
        col_cache[key] = res
        return res

    for rs in piece_regions.values():
        rs = sorted(rs)
        for r in rs[1:]:
            if compatible(rs[0], r) and not columns(rs[0], r):
                join(rs[0], r)
    pieces = sorted(piece_regions, key=lambda b: bboxes[b][1])
    integral = cv2.integral(mask.astype(np.uint8))
    H, W = mask.shape

    def ink(x0, y0, x1, y1):
        x0, x1 = max(0, x0), min(W, x1)
        y0, y1 = max(0, y0), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            return 0
        return int(integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0])

    def spans_gap(gx0, gx1, y0, y1):
        """Text in rows y0..y1 near both ends of the gap gx0..gx1 (within
        a word gap of each: a text line has ink in any stretch that wide)."""
        wg = int(round(pm.word_gap_hi))
        if gx1 - gx0 <= 2 * wg:
            return ink(gx0, y0, gx1, y1) > 0
        return ink(gx0, y0, gx0 + wg, y1) > 0 and ink(gx1 - wg, y0, gx1, y1) > 0

    def crosses(gx0, gx1, y0, y1):
        """Does the text of rows y0..y1 run across the gap gx0..gx1?

        It does unless an empty run wider than a word gap (measured over
        the whole row, not clipped to the gap) overlaps the gap: a longer
        line of a caption reaching into the gap is not text crossing it.
        """
        prof = mask[max(0, y0):min(H, y1)].any(axis=0)
        if not prof[max(0, gx0):min(W, gx1)].any():
            return False
        xs = np.nonzero(prof)[0]
        gaps = np.diff(xs)
        wide = np.nonzero(gaps > pm.word_gap_hi)[0]
        for k in wide:
            e0, e1 = xs[k], xs[k + 1]
            if e0 < gx1 and e1 > gx0:
                return False
        return True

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
        row_gaps = [bboxes[b][0] - bboxes[a][2] for a, b in zip(row, row[1:])]
        for gi, (a, b) in enumerate(zip(row, row[1:])):
            ab, bbx = bboxes[a], bboxes[b]
            ra, rb = min(piece_regions[a]), min(piece_regions[b])
            if uf.find(ra) == uf.find(rb) or not compatible(ra, rb) or columns(ra, rb):
                continue
            gx0, gx1 = ab[2], bbx[0]
            if gx1 <= gx0:
                join(ra, rb)
                continue
            # a caption never reaches across more than a word gap: a body
            # line beside it is not a piece of it
            if (kinds[uf.find(ra)] | kinds[uf.find(rb)]) & CAPTION_KINDS:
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
                votes.append(crosses(gx0, gx1, oy0, oy1))
            if votes:
                if 2 * sum(votes) > len(votes):
                    join(ra, rb)
            elif (spans_gap(gx0, gx1, top - reach, top) or spans_gap(gx0, gx1, bot, bot + reach)
                  or (regions[ra].score == 0.0 and regions[rb].score == 0.0 and len(row_gaps) > 1
                      and row_gaps[gi] <= max(g for k, g in enumerate(row_gaps) if k != gi))):
                # (or, for two recovered pieces, the gap is no wider than
                # the line's other gaps: a stretched line recovered piece
                # by piece, spaced evenly; boxes the detector drew apart
                # were separated on purpose)
                # text right above or below the gap, at both of its ends:
                # it lies inside a paragraph (the last line of one has
                # nothing below it); a gutter has whitespace both above and
                # below, and text above only one end (a column ending
                # there, a label beside it) is not across the gap
                join(ra, rb)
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


def _box_inter(a, b) -> int:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h)


def _box_area(a) -> int:
    return max(0, a[2] - a[0]) * max(0, a[3] - a[1])


def _formula_lines_to_text(regions, owner, boxes, pm: PageMetrics) -> np.ndarray:
    """A one-line "formula" box that is a line of the text column.

    Display formulas are centred. A formula box of one line (less than one
    and a half line pitches tall) that starts no further from the column's left edge
    than the page's paragraph indent (plus a word gap), or that hugs one
    side of the column (its left and right insets differ by more than its
    own width), is a text line the detector misread (a short dialogue
    line); its components join the nearest text region above or below.
    The same holds for a one-line paragraph title.
    """
    text = [i for i, r in enumerate(regions) if r.is_text and r.kind not in CAPTION_KINDS
            and r.kind != "paragraph_title"]
    if not text or pm.pitch <= 0:
        return owner
    starts = np.array([regions[i].box[0] for i in text], dtype=np.float64)
    col_left = float(np.median(starts[starts <= np.median(starts)]))
    # paragraph indent: where each block's first row starts, right of the
    # column edge (the leftmost letter of a whole block is the edge itself)
    indents = []
    for i in text:
        b = boxes[owner == i]
        if len(b) == 0:
            continue
        first = b[b[:, 1] < b[:, 1].min() + pm.pitch / 2.0]
        indents.append(float(first[:, 0].min()) - col_left)
    indents = [v for v in indents if v > pm.letter_gap]
    indent = float(np.median(indents)) if indents else 0.0
    owner = owner.copy()
    # one line boxed in pieces, a word gap apart, is judged and moved as a
    # whole: its halves would go to the paragraphs above and below it
    line_of = {}
    for k, r in enumerate(regions):
        if r.kind == "formula" and (owner == k).any():
            box = _union(boxes[owner == k])
            if box[3] - box[1] <= 1.5 * pm.pitch:
                line_of[k] = box
    pieces = _UnionFind(len(regions))
    for i, a in line_of.items():
        for j, b in line_of.items():
            if a[0] < b[0] and b[0] - a[2] <= pm.word_gap_hi and _same_row(a, b):
                pieces.union(i, j)
    for k, r in enumerate(regions):
        # a section heading is centred too: a one-line "title" at the
        # paragraph indent is a dialogue line the detector misread
        if r.kind not in ("formula", "paragraph_title"):
            continue
        together = [k]
        if k in line_of:
            together = [i for i in line_of if pieces.find(i) == pieces.find(k)]
        comps = np.nonzero(np.isin(owner, together))[0]
        if len(comps) == 0 or not (owner == k).any():
            continue
        x0, y0, x1, y1 = _union(boxes[comps])
        # one line, not two: an accent above and a descender below can
        # make one line's ink a little taller than the pitch
        if y1 - y0 > 1.5 * pm.pitch:
            continue
        # the column it stands in: the nearest block above or below that
        # overlaps it horizontally (a caption column under a picture, not
        # the page's full width)
        cols = [i for i in range(len(regions))
                if i not in together and regions[i].is_text and regions[i].kind != "paragraph_title"
                and min(regions[i].box[2], x1) > max(regions[i].box[0], x0)]
        cols = [i for i in cols if i in text or regions[i].kind in CAPTION_KINDS]
        if not cols:
            continue
        near = min(cols, key=lambda i: max(regions[i].box[1] - y1, y0 - regions[i].box[3], 0))
        # a line across two columns side by side is a line of neither (only
        # the block it would join counts: elsewhere on the page a formula
        # may stand beside its number)
        if any(max(regions[i].box[0], regions[near].box[0]) > min(regions[i].box[2], regions[near].box[2])
               and min(regions[i].box[3], regions[near].box[3]) > max(regions[i].box[1], regions[near].box[1])
               for i in cols):
            continue
        nb = regions[near].box
        left_inset, right_inset = x0 - nb[0], nb[2] - x1
        # text-like: starts at the paragraph indent, or hugs one side (its
        # insets differ by more than its own width); a display formula is
        # centred
        hugs = abs(left_inset - right_inset) > (x1 - x0)
        if not hugs and left_inset > indent + pm.word_gap_hi:
            continue
        owner[comps] = near
    # rows of prose in a formula box (several lines, a line with a fraction, a
    # line right under a heading) that start or end where the column's lines do;
    # none may pass what stays in the box: the formula would precede its sentence
    for k, r in enumerate(regions):
        if r.kind != "formula":
            continue
        block = np.nonzero(owner == k)[0]
        moves = []  # (row, text region)
        for row in _rows_of(block, boxes, pm):
            x0, y0, x1, y1 = _union(boxes[row])
            if y1 - y0 > 2 * pm.pitch or not _is_prose(row, block, boxes, pm):
                continue
            cols = [i for i in text if min(regions[i].box[2], x1) > max(regions[i].box[0], x0)]
            if not cols:
                continue
            near = min(cols, key=lambda i: max(regions[i].box[1] - y1, y0 - regions[i].box[3], 0))
            left = min((regions[i].box[0] for i in cols if regions[i].box[0] >= col_left - pm.word_gap_hi),
                       default=regions[near].box[0])
            right = max(regions[i].box[2] for i in cols)
            if x0 - left <= indent + pm.word_gap_hi or right - x1 <= pm.word_gap_hi:
                moves.append((row, near))
        while moves:
            stay = np.setdiff1d(block, np.concatenate([row for row, _ in moves]))
            cy = (boxes[stay, 1] + boxes[stay, 3]) / 2.0
            free = []
            for row, near in moves:
                _, y0, _, y1 = _union(boxes[row])
                below = regions[near].box[1] + regions[near].box[3] > y0 + y1
                if not (cy > y1 if below else cy < y0).any():
                    free.append((row, near))
            if len(free) == len(moves):
                break
            moves = free
        for row, near in moves:
            owner[row] = near
    return owner


def _formulas_inside_lines(regions, owner, boxes, pm: PageMetrics) -> np.ndarray:
    """A formula with pieces of one text line on both sides stands in that line.

    A tall exponent or a fraction makes the formula of a line look like a
    display ("n! = c n^... e^..., where ..."). Its neighbours, a word gap away
    on the left and on the right, are letters of one row of one text region,
    and the row has no letters over or under the formula (a display formula
    between two lines has)."""
    owner = owner.copy()
    text = np.array([r.is_text and r.kind not in CAPTION_KINDS for r in regions] + [False], dtype=bool)
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0
    for k, r in enumerate(regions):
        mine = owner == k
        if r.kind != "formula" or not mine.any():
            continue
        # the bars of a norm, a large root: a line of text drops ink that tall
        # (the formula need not own it: its box has it all the same)
        held = mine | (owner < 0) & (cx >= r.box[0]) & (cx <= r.box[2]) & (cy >= r.box[1]) & (cy <= r.box[3])
        if (boxes[held, 3] - boxes[held, 1]).max() > pm.pitch + pm.char_hi:
            continue
        box = _union(boxes[mine])
        ends = _line_around(box, mine, text[owner], boxes, pm) if box[3] - box[1] <= 3 * pm.pitch else None
        if ends and owner[ends[0]] == owner[ends[1]]:
            owner[mine] = owner[ends[0]]
    return owner


def _rows_of(comps, boxes, pm: PageMetrics) -> list[np.ndarray]:
    """Components in rows parted by clear paper; marks go with the nearest row."""
    b = boxes[comps]
    letter = b[:, 3] - b[:, 1] >= pm.char_lo
    if not letter.any():
        return []
    rows: list[list[int]] = []  # [top, bottom]
    for y0, y1 in sorted((int(q[1]), int(q[3])) for q in b[letter]):
        if rows and y0 < rows[-1][1]:
            rows[-1][1] = max(rows[-1][1], y1)
        else:
            rows.append([y0, y1])
    cy = (b[:, 1] + b[:, 3]) / 2.0
    at = np.argmin([np.maximum(np.maximum(t - cy, cy - u), 0) for t, u in rows], axis=0)
    return [comps[at == i] for i in range(len(rows))]


def _is_prose(row, block, boxes, pm: PageMetrics) -> bool:
    """Do most letters of a row stand in words of four letters or more, most
    of them on the base line? (Tightly set symbols have indices and brackets.)
    A row with an "=" is a formula; so are words over or under a bar of the
    `block` the row is from."""
    def strokes(b):
        return b[(b[:, 2] - b[:, 0] >= 2.5 * (b[:, 3] - b[:, 1])) & (b[:, 2] - b[:, 0] >= pm.char_h / 2)]

    b, flat = boxes[row], strokes(boxes[row])
    for p in flat:
        w = p[2] - p[0]
        both = np.minimum(flat[:, 2], p[2]) - np.maximum(flat[:, 0], p[0]) >= 0.8 * np.maximum(flat[:, 2] - flat[:, 0], w)
        if (both & (flat[:, 1] >= p[3]) & (flat[:, 3] - p[1] <= w)).any():
            return False
    b = b[b[:, 3] - b[:, 1] >= pm.char_lo]
    b = b[np.argsort(b[:, 0])]
    if len(b) < 2:
        return False
    ends = np.maximum.accumulate(b[:, 2])
    word = np.concatenate([[0], np.cumsum(b[1:, 0] - ends[:-1] > pm.letter_gap)])
    size = np.bincount(word)
    base = np.sort(b[:, 3])[(len(b) - 1) // 2]  # some letter's foot
    on_line = np.abs(b[:, 3] - base) <= pm.char_h / 5
    for x0, y0, x1, y1 in strokes(boxes[block]):
        near = np.maximum(b[:, 1] - y1, y0 - b[:, 3])
        on_line &= ~((b[:, 0] < x1) & (b[:, 2] > x0) & (near >= 0) & (near <= pm.char_h))
    on_line = np.bincount(word, on_line)
    return bool(2 * size[(on_line >= 4) & (2 * on_line > size)].sum() > len(b))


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
    # a block holding three rows (a picture, a table, a multi-line display
    # formula) cannot sit inside one text line; a fraction holds two. The
    # ink counts, not the detector's box, which has a margin around it.
    def rows3(i):
        ink = boxes[owner == i]
        if pm.pitch <= 0 or not len(ink):
            return False
        return ink[:, 3].max() - ink[:, 1].min() >= 2 * pm.pitch + pm.char_lo

    graphic = np.array([r.kind in GRAPHIC_KINDS or rows3(i) for i, r in enumerate(regions)], dtype=bool)
    if not is_text.any() or is_text.all():
        return regions, owner
    hs = boxes[:, 3] - boxes[:, 1]
    sel = np.nonzero((owner >= 0) & (hs <= pm.char_hi))[0]
    if len(sel) == 0:
        return regions, owner
    mask = np.isin(ink_labels, sel + 1)
    merged = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((1, _odd(pm.word_gap_hi)), np.uint8))
    _n, blab, _st, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    pairs = _blob_pairs(blab, ink_labels, mask)
    rows: dict[int, list[int]] = {}
    for b, c in pairs.tolist():
        rows.setdefault(b, []).append(c)
    before = owner
    owner = owner.copy()
    for comps in rows.values():
        comps = np.asarray(comps)
        own = owner[comps]
        text_c = comps[is_text[own]]
        # pictures never hold pieces of a text line; formulas and tables can
        other = comps[~is_text[own] & ~graphic[own]]
        if len(other) == 0 or len(text_c) == 0:
            continue
        target = int(np.bincount(owner[text_c]).argmax())
        # The row is text if most of it is text, or if the block lies mostly
        # inside the text region it shares the row with (an inline formula
        # boxed inside a paragraph, however many symbols it has). A display
        # formula has its own row, with no text in it, and stays a block.
        inside = all(2 * _box_inter(regions[o].box, regions[target].box) > _box_area(regions[o].box)
                     for o in np.unique(owner[other]))
        if 2 * len(text_c) <= len(comps) and not inside:
            continue
        # only pieces within the text region's extent belong to its line
        # (an inline formula inside a paragraph), not a label in a picture
        # or table beside the column that happens to share the row
        tx0, _ty0, tx1, _ty1 = regions[target].box
        cx = (boxes[other, 0] + boxes[other, 2]) / 2.0
        owner[other[(cx >= tx0) & (cx <= tx1)]] = target
    # a formula box mostly inside a text box, in a row of that text, is
    # inline (even when separated from the words by more than a word gap)
    for o, r in enumerate(regions):
        if r.is_text or graphic[o]:
            continue
        mine = np.nonzero(owner == o)[0]
        if len(mine) == 0:
            continue
        for t, tr in enumerate(regions):
            if not tr.is_text or 2 * _box_inter(r.box, tr.box) <= _box_area(r.box):
                continue
            tcomps = boxes[owner == t]
            ob = _union(boxes[mine])
            if any(_same_row(ob, tb) for tb in tcomps):
                owner[mine] = t
                break
    # the bars over the symbols of an inline formula go where its letters went
    for o, r in enumerate(regions):
        left, gone = np.nonzero(owner == o)[0], np.nonzero((before == o) & (owner != o) & (hs >= pm.char_lo))[0]
        if not r.is_text and len(left) and len(gone) and (hs[left] < pm.char_lo).all():
            owner[left] = int(np.bincount(owner[gone]).argmax())
    keep = [i for i, r in enumerate(regions) if r.is_text or (owner == i).any()]
    if len(keep) == len(regions):
        return regions, owner
    remap = np.full(len(regions), -1, dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    new_owner = np.where(owner >= 0, remap[np.maximum(owner, 0)], -1)
    return [regions[i] for i in keep], new_owner


def _follow_dashes(own: np.ndarray, box, pm: PageMetrics):
    """Grow a picture's box along its own dashed lines.

    `own` are the picture's components. The dashes of a curve can be shorter
    than a letter (not under half of one: those are specks). What tells them
    from dust is their row: the gap to the next dash is no longer than a dash.
    The row starts at a dash inside the box or at its edge.
    """
    size = np.maximum(own[:, 2] - own[:, 0], own[:, 3] - own[:, 1])
    thick = np.minimum(own[:, 2] - own[:, 0], own[:, 3] - own[:, 1])
    ok = (size >= pm.char_h / 2) & (size <= pm.char_hi) & (thick > 1)
    d, size = own[ok], size[ok]

    def gap(bb, b):
        return np.maximum.reduce([bb[:, 0] - b[2], b[0] - bb[:, 2], bb[:, 1] - b[3], b[1] - bb[:, 3]])

    outside = (d[:, 0] < box[0]) | (d[:, 1] < box[1]) | (d[:, 2] > box[2]) | (d[:, 3] > box[3])
    reached = outside & (gap(d, box) <= size)
    todo = np.nonzero(reached)[0].tolist()
    while todo:
        i = todo.pop()
        new = outside & ~reached & (gap(d, d[i]) <= np.maximum(size, size[i]))
        reached |= new
        todo.extend(np.nonzero(new)[0].tolist())
    return _union(np.vstack([np.asarray([box]), d[reached]])) if reached.any() else box


def _like_marks(ob: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Which boxes `ob` belong to a pattern of marks (the dots of a diagram):
    at least two marks of `others` of nearly the same size stand in their row
    or column? Specks have neither size nor place in common."""
    size, other = ob[:, 2:] - ob[:, :2], others[:, 2:] - others[:, :2]
    centre, middle = (ob[:, 2:] + ob[:, :2]) / 2.0, (others[:, 2:] + others[:, :2]) / 2.0
    out = np.zeros(len(ob), dtype=bool)
    for i, (s, c) in enumerate(zip(size, centre)):
        if s.min() <= 1:
            continue  # a scan sliver
        alike = (4 * np.abs(other - s) <= s).all(axis=1)
        aligned = (2 * np.abs(middle - c) <= s).sum(axis=1) == 1  # not the mark itself
        out[i] = (alike & aligned).sum() >= 2
    return out


def _shrink_pictures(regions, owner, boxes, pm: PageMetrics, size):
    """A picture's box is its own ink.

    The detector's box can be far too big (a whole page around a small
    drawing), which makes everything inside it look like part of the
    picture or its caption. The box shrinks to the components the picture
    owns that are at least letter-sized both ways: dust specks, slivers of
    a scan border and components touching the page edge do not count.
    Long thin rules (a table's grid) within a line pitch of it, leftover
    ink within a word gap (its labels), and chains of dashes running out
    of it (a dashed curve), join it.
    """
    from page_segmentation.reflow import GRAPHIC_KINDS

    out = list(regions)
    W, H = size
    ex0 = min(r.box[0] for r in regions)
    ex1 = max(r.box[2] for r in regions)
    for k, r in enumerate(regions):
        if r.kind not in GRAPHIC_KINDS:
            continue
        ob = boxes[owner == k]
        # scan borders (components touching the page edge) are not drawing
        inner = (ob[:, 0] > 0) & (ob[:, 1] > 0) & (ob[:, 2] < W) & (ob[:, 3] < H)
        # nor are specks and slivers: the extent comes from components at
        # least letter-sized both ways (a drawing's strokes connect into
        # large components; its labels are letters)
        big = ob[inner & ((ob[:, 2] - ob[:, 0]) >= pm.char_lo) & ((ob[:, 3] - ob[:, 1]) >= pm.char_lo)]
        if not len(big):
            continue
        # but marks set in a pattern are drawing, however small
        small = ob[inner & (np.maximum(ob[:, 2] - ob[:, 0], ob[:, 3] - ob[:, 1]) < pm.char_lo)]
        box = _union(np.vstack([big, small[_like_marks(small, small)]]))
        # rules (a table's grid and frame, an axis) are thin but long: one
        # within a line pitch of the drawing belongs to it, a scan border
        # sliver far from it does not
        # (its own, or ink of no region: a frame just outside the detector's box)
        cand = boxes[(owner == k) | (owner < 0)]
        ok = (cand[:, 0] > 0) & (cand[:, 1] > 0) & (cand[:, 2] < W) & (cand[:, 3] < H)
        long = cand[ok & (np.maximum(cand[:, 2] - cand[:, 0], cand[:, 3] - cand[:, 1]) > pm.pitch)
                    & (np.minimum(cand[:, 2] - cand[:, 0], cand[:, 3] - cand[:, 1]) < pm.char_lo)]
        # letter-sized ink of its own or of no region (text recovery has run)
        # within a word gap of the drawing is its label (an axis name past
        # the arrowhead; narrow letters are not letter-sized both ways)
        left = boxes[(owner < 0) | (owner == k)]
        lh = left[:, 3] - left[:, 1]
        left = left[(left[:, 0] > 0) & (left[:, 1] > 0) & (left[:, 2] < W) & (left[:, 3] < H)
                    & (lh >= pm.char_lo) & (lh <= pm.char_hi)]

        def gap_to(bb, box):
            return np.maximum.reduce([bb[:, 0] - box[2], box[0] - bb[:, 2],
                                      bb[:, 1] - box[3], box[1] - bb[:, 3]])

        grew = True
        while grew and len(long):
            grew = False
            near = long[gap_to(long, box) <= pm.pitch]
            nb = _union(np.vstack([np.asarray([box]), near])) if len(near) else box
            if tuple(nb) != tuple(box):
                box, grew = nb, True
        # labels: letter-sized, next to the drawing itself (no chaining)
        if len(left):
            near = left[gap_to(left, box) <= pm.word_gap_hi]
            if len(near):
                box = _union(np.vstack([np.asarray([box]), near]))
        # letters the detector gave to the picture, a line below or above the
        # drawing (the numbers under its parts), nearer than two lines
        mh = ob[:, 3] - ob[:, 1]
        named = ob[inner & (mh >= pm.char_lo) & (mh <= pm.char_hi)]
        named = named[2 * gap_to(named, box) <= 3 * pm.pitch] if len(named) else named
        if len(named):
            box = _union(np.vstack([np.asarray([box]), named]))
        # a dashed curve running out of the box: leftover pieces at least
        # letter-long and thicker than a pixel (scan slivers are one pixel
        # wide), each within a word gap of the previous, starting at the
        # drawing, inside the page's regions' span (not the margin)
        dw, dh = cand[:, 2] - cand[:, 0], cand[:, 3] - cand[:, 1]
        dash = cand[ok & (np.maximum(dw, dh) >= pm.char_lo) & (np.minimum(dw, dh) > 1)
                    & (cand[:, 0] >= ex0) & (cand[:, 2] <= ex1)]
        if len(dash):
            chain = np.zeros(len(dash), dtype=bool)
            front = gap_to(dash, box) <= pm.word_gap_hi
            while front.any():
                chain |= front
                cur = dash[front]
                front = np.zeros(len(dash), dtype=bool)
                for b in cur:
                    g = np.maximum.reduce([dash[:, 0] - b[2], b[0] - dash[:, 2],
                                           dash[:, 1] - b[3], b[1] - dash[:, 3]])
                    front |= (g <= pm.word_gap_hi) & ~chain
            if chain.any():
                box = _union(np.vstack([np.asarray([box]), dash[chain]]))
        box = _follow_dashes(ob[inner], box, pm)
        out[k] = Region(tuple(int(v) for v in box), r.kind, r.score)
    return out


def _recover_missed_pictures(regions, owner, boxes, pm: PageMetrics, extent, size):
    """Ink of no region with parts larger than any letter is a picture.

    The detector sometimes misses a drawing (a framed figure, a diagram).
    Its strokes are components taller than the page's tallest letter
    (char_hi), or long thin strokes (a rule, a line drawing): touching
    letters are wide but letter-high. They do not touch the page edge and
    lie within the text column's width.
    Seeds closer than a line pitch, or side by side in one row with no
    text between them, join one picture; the unowned pieces inside it
    (its letter labels) and within a word gap of it belong to it.
    A fraction inside a line that has no region either is no picture: it is
    returned as (its ink, a letter left of it, a letter right of it).
    """
    in_lines: list[tuple] = []
    if extent is None or pm.pitch <= 0:
        return regions, owner, in_lines
    W, H = size
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    free = owner < 0
    # taller than any letter, or a long thin stroke; touching letters (a
    # word set solid) are wide but letter-high
    tall_or_thin = (h > pm.char_hi) | ((h < pm.char_lo) & (w > pm.char_hi))
    seed = (free & tall_or_thin & ~_larger_letters(owner, boxes, pm) & (np.maximum(w, h) > pm.char_hi)
            & (boxes[:, 0] > 0) & (boxes[:, 1] > 0) & (boxes[:, 2] < W) & (boxes[:, 3] < H)
            & (cx >= extent[0]) & (cx <= extent[1]))
    # a thin stroke set in a text row (a dash beside a word, closer to a
    # letter than a word gap) is punctuation, not a rule
    letter = (h >= pm.char_lo) & (h <= pm.char_hi)
    for i in np.nonzero(seed & (h < pm.char_lo))[0]:
        b = boxes[i]
        row = letter & (boxes[:, 1] <= cy[i]) & (boxes[:, 3] >= cy[i])
        gap = np.maximum(boxes[:, 0] - b[2], b[0] - boxes[:, 2])
        if (row & (gap <= pm.word_gap_hi)).any():
            seed[i] = False
    if not seed.any():
        return regions, owner, in_lines
    clusters = [list(b) for b in boxes[seed]]
    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                a, b = clusters[i], clusters[j]
                gap = max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])
                u = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                # side by side in one row with no text between them: one
                # drawing (the parts of a symbol formula "a = 10")
                ov = min(a[3], b[3]) - max(a[1], b[1])
                row = ov >= 0.5 * min(a[3] - a[1], b[3] - b[1])
                between = ((owner >= 0) & (cx >= u[0]) & (cx <= u[2])
                           & (cy >= u[1]) & (cy <= u[3])).any()
                if gap <= pm.pitch or (row and not between):
                    clusters[i] = u
                    del clusters[j]
                    changed = True
                    break
            if changed:
                break
    regions = list(regions)
    owner = owner.copy()
    for c in clusters:
        inside = free & (cx >= c[0]) & (cx <= c[2]) & (cy >= c[1]) & (cy <= c[3])
        # a picture does not hold body text: text owned by a region inside
        # the box means it is not a free-standing drawing
        owned = (owner >= 0) & (cx >= c[0]) & (cx <= c[2]) & (cy >= c[1]) & (cy <= c[3])
        if owned.any():
            continue
        # lone marks of no region right next to it (within a word gap, no
        # other ink within a letter gap in their row, no chaining) are part
        # of it: the crosses around a symbol; letters of words nearby are
        # text still to be recovered
        box = _union(boxes[inside])
        gap = np.maximum.reduce([boxes[:, 0] - box[2], box[0] - boxes[:, 2],
                                 boxes[:, 1] - box[3], box[1] - boxes[:, 3]])
        for k in np.nonzero(free & (owner < 0) & (gap <= pm.word_gap_hi) & ~inside)[0]:
            b = boxes[k]
            ov = np.minimum(boxes[:, 3], b[3]) - np.maximum(boxes[:, 1], b[1])
            hg = np.maximum(boxes[:, 0] - b[2], b[0] - boxes[:, 2])
            near = (ov > 0) & (hg <= pm.letter_gap) & ~inside  # the drawing's own ink is no neighbour
            near[k] = False
            # (a "+" with ink on both sides within a word gap stands in a line of text)
            row = (ov > 0) & (hg > 0) & (hg <= pm.word_gap_hi) & ~inside
            if (row & (cx < cx[k])).any() and (row & (cx > cx[k])).any():
                continue
            if not near.any():
                inside[k] = True
        kind = "image"
        parts = _fraction_parts(np.nonzero(seed & inside)[0], boxes, free, pm)
        if len(parts):
            inside[parts] = True
            ends = _line_around(_union(boxes[inside]), inside, free & (owner < 0), boxes, pm)
            if ends:  # an exponent or a fraction of a line still to be recovered
                in_lines.append((np.nonzero(inside)[0], *ends))
                continue
            kind = "formula"
        regions.append(Region(_union(boxes[inside]), kind, 0.0))
        owner[inside] = len(regions) - 1
    return regions, owner, in_lines


def _line_around(box, inside, among, boxes, pm: PageMetrics) -> tuple[int, int] | None:
    """The letters (of `among`) of one row that stand left and right of `box`,
    a word gap away, with none of that row over or under it; or None."""
    x0, y0, x1, y1 = box
    # (small type too: half the page's usual letter; an exponent ends a
    # little above the small letters of its line)
    letter = among & ~inside & (boxes[:, 3] - boxes[:, 1] >= pm.char_lo / 2)
    level = letter & (boxes[:, 1] <= y1 + pm.letter_gap) & (boxes[:, 3] >= y0 - pm.letter_gap)
    left = np.nonzero(level & (boxes[:, 2] <= x0 + pm.letter_gap) & (x0 - boxes[:, 2] <= pm.word_gap_hi))[0]
    right = np.nonzero(level & (boxes[:, 0] >= x1 - pm.letter_gap) & (boxes[:, 0] - x1 <= pm.word_gap_hi))[0]
    if not len(left) or not len(right):
        return None
    a, b = left[np.argmax(boxes[left, 2])], right[np.argmin(boxes[right, 0])]
    between = np.nonzero(letter & (boxes[:, 0] < x1) & (boxes[:, 2] > x0))[0]
    if not _same_row(boxes[a], boxes[b]) or any(_same_row(boxes[c], boxes[a]) for c in between if c not in (a, b)):
        return None
    return int(a), int(b)


def _fraction_parts(bars, boxes, free, pm: PageMetrics) -> np.ndarray:
    """Numerators and denominators of the display fractions with these
    `bars`; empty when the strokes are no fraction bars.

    Every bar has one row of letters right above and one right below it (within
    a letter height), no wider than the bar, and no more text follows within a
    line pitch: under the rule of a table there are more rows. (A bar no more
    than a letter wider than what stands over or under it is no such rule; the
    text beyond is the next line of the page.)
    """
    h = boxes[:, 3] - boxes[:, 1]
    letter = (h >= pm.char_lo) & (h <= pm.char_hi)
    parts: list[int] = []
    for f in bars:
        x0, y0, x1, y1 = boxes[f]
        if h[f] >= pm.char_lo:
            return np.zeros(0, dtype=np.int64)
        over = np.minimum(boxes[:, 2], x1) - np.maximum(boxes[:, 0], x0) > 0
        close = over & (h >= pm.char_lo / 2) & (h <= pm.char_hi) & (np.maximum(y0 - boxes[:, 3], boxes[:, 1] - y1) <= pm.char_h)
        fits = close.any() and (x1 - x0) - (boxes[close, 2].max() - boxes[close, 0].min()) <= pm.char_h
        for gap, far in ((y0 - boxes[:, 3], y0 - boxes[:, 1]), (boxes[:, 1] - y1, boxes[:, 3] - y1)):
            row = over & letter & (gap >= 0) & (gap <= pm.char_h)
            if not row.any() or not free[row].all():
                return np.zeros(0, dtype=np.int64)
            b = _union(boxes[row])
            tol = pm.letter_gap
            more = over & letter & (gap > pm.char_h) & (gap - far[row].max() <= pm.pitch)
            if b[0] < x0 - tol or b[2] > x1 + tol or (more.any() and not fits):
                return np.zeros(0, dtype=np.int64)
            # with the dots and commas of the row
            parts.extend(np.nonzero(free & over & (gap >= 0) & (far <= far[row].max()))[0].tolist())
    return np.array(sorted(set(parts)), dtype=np.int64)


def _weighted_median(values, weights) -> float:
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(v)
    cw = np.cumsum(w[order])
    return float(v[order][int(np.searchsorted(cw, cw[-1] / 2.0))])


def _extract_picture_captions(regions, owner, boxes, pm: PageMetrics):
    """Take caption lines out of body text regions.

    A caption above or below a picture is a stack of rows inside the
    picture's width, contiguous with it (each row within one line pitch of
    the next, starting at the picture's edge), whose letters are separated
    from any text beside them by more than a word gap. The detector can
    leave such a caption inside a body text box, its first line glued to
    the body line beside it. Rows are collected from the picture's edge
    outwards until a row joins text outside the picture's width or spans
    the page's text column (a body line under or over a full-width picture).
    """
    from page_segmentation.reflow import GRAPHIC_KINDS

    if pm.pitch <= 0:
        return regions, owner
    from page_segmentation.layout import FURNITURE_KINDS

    regions = list(regions)
    owner = owner.copy()
    # body text only: page numbers, headers and footers are never captions
    text_ids = [i for i, r in enumerate(regions) if r.is_text and r.kind not in FURNITURE_KINDS]
    tb_all = boxes[np.isin(owner, text_ids)]
    if len(tb_all) == 0:
        return regions, owner
    # the page's text column (from the text regions' boxes, weighted by
    # their heights so that body text outweighs short captions, titles and
    # page numbers): a row reaching both of its edges is a body line,
    # never a caption
    rx0 = np.array([regions[i].box[0] for i in text_ids], dtype=np.float64)
    rx1 = np.array([regions[i].box[2] for i in text_ids], dtype=np.float64)
    rh = np.array([regions[i].box[3] - regions[i].box[1] for i in text_ids], dtype=np.float64)
    col_left = _weighted_median(rx0, rh)
    col_right = _weighted_median(rx1, rh)
    for pi, p in enumerate(list(regions)):
        if p.kind not in GRAPHIC_KINDS or p.kind in ("header_image", "footer_image"):
            continue
        px0, py0, px1, py1 = p.box
        tcomps = np.nonzero(np.isin(owner, text_ids))[0]
        if len(tcomps) == 0:
            continue
        tb = boxes[tcomps]
        cx = (tb[:, 0] + tb[:, 2]) / 2.0
        inside = (cx >= px0) & (cx <= px1)
        for above in (True, False):
            edge = py0 if above else py1
            taken: list[int] = []
            while True:
                if above:
                    cand = inside & (tb[:, 3] <= edge) & (tb[:, 3] >= edge - pm.pitch)
                else:
                    cand = inside & (tb[:, 1] >= edge) & (tb[:, 1] <= edge + pm.pitch)
                cand &= ~np.isin(tcomps, taken)
                if not cand.any():
                    break
                # the row: everything in the same row as the nearest
                # letter-sized candidate (a comma or a descender alone would
                # anchor a "row" of its own neighbours only)
                k = np.nonzero(cand)[0]
                letters = k[pm.is_char(tb[k, 3] - tb[k, 1])]
                if len(letters):
                    k = letters
                    cy = (tb[k, 1] + tb[k, 3]) / 2.0
                    nearest = k[np.argmax(cy)] if above else k[np.argmin(cy)]
                else:
                    nearest = k[np.argmax(tb[k, 3])] if above else k[np.argmin(tb[k, 1])]
                row = np.array([j for j in range(len(tcomps)) if _same_row(tb[j], tb[nearest])])
                row_in = row[inside[row]]
                row_out = row[~inside[row]]
                rb_in = _union(tb[row_in])
                if rb_in[0] <= col_left + pm.word_gap_hi and rb_in[2] >= col_right - pm.word_gap_hi:
                    break  # a full-width body line
                if len(row_out):
                    gaps = [max(tb[a, 0] - tb[b, 2], tb[b, 0] - tb[a, 2]) for a in row_in for b in row_out]
                    if min(gaps) <= pm.word_gap_hi:
                        break  # the row continues into text beside the picture
                # the row's text block goes on inside the picture's box (text
                # wrapped beside the drawing): body text, not a caption
                blocks = np.unique(owner[tcomps[row_in]])
                tcy = (tb[:, 1] + tb[:, 3]) / 2.0
                if (np.isin(owner[tcomps], blocks) & inside
                        & (tcy > py0) & (tcy < py1)).any():
                    break
                taken.extend(tcomps[row_in].tolist())
                rb = _union(tb[row_in])
                edge = rb[1] if above else rb[3]
            if taken:
                # everything inside the caption's area belongs to it (dots,
                # initials and commas the row test may have missed)
                cb = _union(boxes[np.array(taken)])
                ccx = (tb[:, 0] + tb[:, 2]) / 2.0
                ccy = (tb[:, 1] + tb[:, 3]) / 2.0
                within = (ccx >= cb[0]) & (ccx <= cb[2]) & (ccy >= cb[1]) & (ccy <= cb[3])
                ids = np.unique(np.concatenate([np.array(taken), tcomps[within]]))
                # a block that is a caption already, all of it within the
                # picture's width, is not split: taken whole or not at all
                whole = [i for i in np.unique(owner[ids]) if regions[i].kind in CAPTION_KINDS
                         and inside[owner[tcomps] == i].all()
                         and not np.isin(tcomps[owner[tcomps] == i], ids).all()]
                ids = ids[~np.isin(owner[ids], whole)]
                if len(ids) == 0:
                    continue
                regions.append(Region(_union(boxes[ids]), "figure_title", p.score))
                owner[ids] = len(regions) - 1
    return regions, owner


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


def _clear_gaps(gb: np.ndarray) -> np.ndarray:
    """Width of the empty strip before each glyph but the first: from the
    right end of everything before it to the left end of everything from it
    on. The glyphs are ordered by their middles, so the bar of a root or
    fraction comes after the first digits under it; the strip between the
    root sign and its bar is what separates them, not the one before the
    digit."""
    right = np.maximum.accumulate(gb[:, 2])
    left = np.minimum.accumulate(gb[::-1, 0])[::-1]
    return (left[1:] - right[:-1]).astype(np.float64)


def _inside_column(lines_tmp, fence: float, pm: PageMetrics | None = None):
    """Keep each line inside its region's column.

    The column edges are the medians of the lower half of line starts and
    of the upper half of line ends (the lines that reach the margins). Glyphs lying entirely outside it by more than
    the word-gap fence, and detached from the line by a gap wider than
    that fence, are not part of the text: a dark scan border or a piece
    joined by the same-row closure. They are dropped as noise, unless a
    detached run holds two letters or more: a word, returned apart (the
    second list) to become text of its own. A whole line outside the
    column stays if most of its glyphs are letter-sized.
    """
    if len(lines_tmp) < 2:
        return lines_tmp, []
    starts = np.array([t[1][:, 0].min() for t in lines_tmp], dtype=np.float64)
    ends = np.array([t[1][:, 2].max() for t in lines_tmp], dtype=np.float64)
    # the median of the upper half of line ends (lower half of starts):
    # short last lines and indents must not pull the edge inwards, and a
    # few lines reaching out (a scan border) must not push it outwards
    left = float(np.median(starts[starts <= np.median(starts)]))
    right = float(np.median(ends[ends >= np.median(ends)]))
    out, detached = [], []

    def piece(idx, base, xh):
        g2 = [glyphs[i] for i in idx]
        b2 = gb[idx]
        return (g2, b2, base, xh, _clear_gaps(b2))

    for glyphs, gb, base, xh, gaps in lines_tmp:
        inside = (gb[:, 2] >= left - fence) & (gb[:, 0] <= right + fence)
        if inside.all():
            out.append((glyphs, gb, base, xh, gaps))
            continue
        if not inside.any():
            # a whole line outside the column: noise (a scan border) unless
            # it is made of letters (a short prose line beside a verse that
            # sets the block's column)
            hs = gb[:, 3] - gb[:, 1]
            if pm is not None and len(gb) >= 2 and 2 * int(pm.is_char(hs).sum()) > len(gb):
                out.append((glyphs, gb, base, xh, gaps))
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
        out.append(piece(np.nonzero(keep)[0], base, xh))
        # a detached run holding a word (two letters or more) is text of
        # its own (a label set in the row of a column), not noise
        k0, k1 = int(np.nonzero(keep)[0][0]), int(np.nonzero(keep)[0][-1])
        for run in (np.arange(0, k0), np.arange(k1 + 1, len(gb))):
            if len(run) == 0 or pm is None:
                continue
            if int(pm.is_char(gb[run, 3] - gb[run, 1]).sum()) >= 2:
                detached.append(piece(run, base, xh))
    return out, detached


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


def _join_letter_spaced(words: list[list[Glyph]], gaps: list[float], fence: float,
                        x_height: float = 0.0) -> list[list[Glyph]]:
    """Join the letters of letter-spaced words (Russian "разрядка").

    Otsu splits the line's own gaps into letter spaces and word spaces (a
    whole line can be letter-spaced, so its median gap may be either).
    Letter spaces are gaps below `fence` times the typical word space (see
    :func:`_spaced_gap_fence`). A run of two or more of them joins when
    at least half of its pieces are single glyphs (a letter such as "ы" is
    two). A line of nothing but single glyphs without wider spaces is one
    letter-spaced word.

    With an `x_height`, dashes and pieces too wide for a letter or two are
    no part of a run (unless nearly all others are single letters): after a wide sentence space the spaces of ordinary text
    look small ("I wasted a", "Илюша. — А"). The dots of an ellipsis, set as
    loosely, stay with the word before them."""
    if len(gaps) < 2 or fence <= 0:
        return words
    g = np.asarray(gaps, dtype=np.float64)
    t = otsu_threshold(np.log(g)) if (g > 0).all() else float("nan")
    small = np.zeros(len(g), dtype=bool)
    if np.isfinite(t):
        space = float(np.median(g[np.log(g) > t]))
        small = (np.log(g) <= t) & (g < fence * space)
    if not small.any() and all(len(w) == 1 for w in words):
        # nothing but single letters: one word, or several where some gaps are
        # over twice as wide as the others ("Г л а в а   п я т а я")
        low = np.log(g) <= t if np.isfinite(t) else np.ones(len(g), dtype=bool)
        parted = low.any() and not low.all() and np.median(g[~low]) > 2 * np.median(g[low])
        small[:] = low if parted else True
    join = [False] * len(gaps)
    if x_height > 0:
        def size(glyphs):
            b = _union([q.box for q in glyphs])
            return b[2] - b[0], b[3] - b[1]

        def wide(w):
            return size([q for q in w if min(size([q])) >= x_height / 3] or w)[0] > 2.2 * x_height

        def dash(w):
            width, height = size(w)
            return width >= x_height and width > 2 * height

        dots = [len(w) == 1 and max(size(w)) < x_height / 2 for w in words]
        i = 1
        while i < len(words):
            j = i
            while j < len(words) and dots[j] and small[j - 1]:
                j += 1
            if 2 <= j - i <= 3:  # (more are a dotted line)
                join[i - 1:j - 1] = [True] * (j - i)
            i = max(j, i + 1)
        off = np.array([dash(w) for w in words])
        small &= ~(off[:-1] | off[1:])
        off = np.array([wide(w) for w in words])
        i = 0
        while i < len(words):
            j = i
            while j < len(gaps) and small[j]:
                j += 1
            single = sum(len(w) == 1 for w in words[i:j + 1])
            if j - i >= 3 and 4 * single >= 3 * (j - i + 1):
                off[i:j + 1] = False  # nearly all single letters: a wide piece is two that touch
            i = j + 1
        small &= ~(off[:-1] | off[1:])
    # a spaced word has at least three pieces: its small gaps come in runs
    # of two or more; a single small gap is just a tight word space
    i = 0
    while i < len(gaps):
        if small[i]:
            j = i
            while j + 1 < len(gaps) and small[j + 1]:
                j += 1
            pieces = words[i:j + 2]
            if j > i and 2 * sum(len(w) == 1 for w in pieces) >= len(pieces):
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


def _join_numbers(words: list[list[Glyph]], gaps: list[float], space: float, base,
                  x_height: float) -> tuple[list[list[Glyph]], list[float]]:
    """Join the digits of a number that a "1" parts: it is as wide as the other
    digits but its ink is narrow ("1 ,942", "1 1"). The gap after it is smaller
    than the word spaces: `space` is their lower fence relative to the median
    one of a line, `gaps` those of this line."""
    if len(gaps) < 3:  # no usual word space to compare with
        return words, gaps

    def one(g):
        x0, y0, x1, y1 = g.box
        # (one piece of ink: an "i" has its dot)
        return (len(g.components) == 1 and y1 - y0 > 1.2 * x_height and 2 * (x1 - x0) < y1 - y0
                and abs(y1 - (base[0] * (x0 + x1) / 2 + base[1])) < x_height / 4)

    def number(w):
        """Does `w` end with digits, that is not with a word ("of", "all")?"""
        for g in reversed(w):
            height = g.box[3] - g.box[1]
            if height <= 1.2 * x_height:
                return height < 0.8 * x_height  # a sign before the number, no letter
        return True

    limit = space * float(np.median(gaps))
    out, left = [list(words[0])], []
    for w, gap in zip(words[1:], gaps):
        if gap < limit and one(out[-1][-1]) and number(out[-1]) and (
                one(w[0]) or len(w) > 1 and _mark_kind(w[0], base, x_height) == "low"
                and _mark_kind(w[1], base, x_height) is None):
            out[-1].extend(w)
        else:
            out.append(list(w))
            left.append(gap)
    return out, left


def _mark_kind(g: Glyph, base, x_height: float) -> str | None:
    """"low" (full stop, comma), "high" (quote, footnote mark) or "stacked"
    (";", ":", "?", "!": a dot or comma on the base line, ink above it)."""
    x0, y0, x1, y1 = g.box
    line = base[0] * (x0 + x1) / 2 + base[1]
    if x1 - x0 < x_height / 2 and y0 > line - x_height / 2:
        return "low"
    if x1 - x0 >= x_height or x1 - x0 >= y1 - y0:
        return None
    if y1 <= line - x_height / 2:
        return "high"
    if len(g.components) == 2 and abs(y1 - line) <= x_height / 2:
        return "stacked"
    return None


def _join_punctuation(words: list[list[Glyph]], base, x_height: float, boxes=None, labels=None) -> list[list[Glyph]]:
    """Punctuation set loosely goes with the word it belongs to.

    A full stop or comma ends the word before it. Such a mark stands alone in
    its "word", reaches no higher than half the x-height, and is nearer to
    the word before it than to the next one (at a line's end: no farther than
    the line's words are apart). The dots of an ellipsis or a dotted line
    stand beside others and stay as they are.
    Colons, semicolons, question and exclamation marks set off by a thin
    space end the word before them. Quotes and footnote marks go with the
    nearer neighbour, at a line's end with the word before, at its start with
    the word after. Where the two gaps are much alike, the quote's shape
    tells: an opening one is heavier at its foot, a closing one at its top."""
    def lower_part_is_a_dot(g):  # and not the stem of an "i"
        if boxes is None:
            return False
        low = max((boxes[c] for c in g.components), key=lambda q: q[3])
        return low[3] - low[1] < 0.8 * x_height  # (a comma with a long tail)

    def kind(w):
        kinds = [_mark_kind(g, base, x_height) for g in w]
        if None in kinds or len(w) > 3 or any(
                k == "stacked" and not lower_part_is_a_dot(g) for k, g in zip(kinds, w)):
            return None
        return "low" if kinds == ["low"] else kinds[0] if kinds[0] != "low" else None

    def opens(w, before, after):
        if _mark_kind(w[-1], base, x_height) == "low":
            return False  # a stop or comma after it
        if min(before, after) > 0.6 * max(before, after) and labels is not None:
            x0, y0, x1, y1 = w[0].box
            ink = np.isin(labels[y0:y1, x0:x1], np.asarray(w[0].components) + 1).sum(axis=1)
            foot = float(ink[len(ink) // 2:].sum()) / max(1, int(ink.sum()))
            if abs(foot - 0.5) > 0.05:
                return foot > 0.5
        return after < before

    ends = [(min(g.box[0] for g in w), max(g.box[2] for g in w)) for w in words]
    gaps = [b[0] - a[1] for a, b in zip(ends, ends[1:])]
    marks = [kind(w) for w in words]
    middle = float(np.median(gaps)) if gaps else 0.0
    join = [False] * len(gaps)  # word i with word i + 1
    for i, m in enumerate(marks):
        last = i + 1 == len(words)
        if m == "low" and i and marks[i - 1] != "low" and not (not last and marks[i + 1] == "low"):
            join[i - 1] |= gaps[i - 1] <= middle if last else gaps[i - 1] < gaps[i]
        elif m == "stacked" and i:
            join[i - 1] |= gaps[i - 1] <= 1.5 * middle
        elif m == "high" and len(words) > 1:
            if not last and (i == 0 or marks[i + 1] == "low" and _mark_kind(words[i][-1], base, x_height) == "low"
                             or opens(words[i], gaps[i - 1], gaps[i])):  # (a quote that opens with an ellipsis)
                join[i] |= gaps[i] <= 1.5 * middle
            elif i:
                join[i - 1] |= gaps[i - 1] <= 1.5 * middle
    out = [list(words[0])] if words else []
    for w, jn in zip(words[1:], join):
        if jn:
            out[-1].extend(w)
        else:
            out.append(list(w))
    return out


CAPTION_KINDS = frozenset({"figure_title", "table_title", "chart_title"})


def _small_font(r, body) -> bool:
    """Is block r set smaller than the body text?

    Its median line x-height lies below the Tukey lower fence (spread at
    least one pixel) of the x-heights of the other body blocks' lines (r itself left out, so that
    a long small-font block does not drag the fence down to itself).
    """
    xh = np.array([l.x_height for b in body if b is not r for l in b.lines], dtype=np.float64)
    if not len(xh) or not r.lines:
        return False
    # x-heights are measured in whole pixels: a spread below one pixel is
    # the measurement's resolution, not the font's
    q1, q3 = np.percentile(xh, [25, 75])
    fence = q1 - 1.5 * max(q3 - q1, 1.0)
    return float(np.median([l.x_height for l in r.lines])) < fence


def _furniture_to_text(out: list, height: int) -> None:
    """Text the detector took for page furniture goes back to the text.

    - Page furniture is one line, two at most (a running head over a rule):
      three lines or more are text (a table of contents labelled as a page
      number).
    - A page number is one row, the outermost of its box: the row before it
      is the page's last line or a footnote.
    - A running foot stands beside the page number or below it. Above it, or
      on a page with its number at the top, a "footer" is a footnote or the
      caption of a figure.
    """
    from page_segmentation.layout import FURNITURE_KINDS

    def text(r, lines):
        return RegionLayout(_union([ln.box for ln in lines]), "text", r.score, True, lines, r.line_pitch)

    more = []
    # a row of dots leads to a page number: a contents line, no running head
    dotted = _dotted_lines(out)
    if len(dotted) > 2:
        rows = [ln.box for r in out for ln in r.lines if id(ln) in dotted]
        for k, r in enumerate(out):
            if not r.is_text or not r.lines:
                continue
            if any(id(ln) in dotted for ln in r.lines):
                out[k] = RegionLayout(r.box, "content", r.score, True, r.lines, r.line_pitch)
                continue
            # (its page number may have come to the block below)
            ends = [ln for ln in r.lines if any(_same_row(ln.box, b) and ln.box[0] >= b[2] for b in rows)]
            rest = [ln for ln in r.lines if not any(ln is e for e in ends)]
            if ends:
                out[k] = RegionLayout(_union([ln.box for ln in ends]), "content", r.score, True, ends, r.line_pitch)
                if rest:
                    more.append(RegionLayout(_union([ln.box for ln in rest]), r.kind, r.score, True, rest, r.line_pitch))
    for k, r in enumerate(out):
        if not (r.is_text and r.kind in FURNITURE_KINDS):
            continue
        if len(r.lines) >= 3:
            out[k] = RegionLayout(r.box, "text", r.score, True, r.lines, r.line_pitch)
        elif r.kind == "number" and len(r.lines) == 2 and not _same_row(r.lines[0].box, r.lines[1].box):
            rows = sorted(r.lines, key=lambda ln: ln.box[1])
            number = rows.pop(0 if r.box[1] + r.box[3] < height else -1)
            out[k] = RegionLayout(number.box, "number", r.score, True, [number], r.line_pitch)
            more.append(text(r, rows))
    heads = [r.box for r in out if r.is_text and r.kind in ("number", "header")]
    for k, r in enumerate(out):
        if r.is_text and r.kind == "footer" and heads and r.lines and not any(
                2 * b[3] > r.box[1] + r.box[3] - (b[3] - b[1]) and b[1] + b[3] > height
                and 2 * r.box[3] > b[1] + b[3] for b in heads):
            out[k] = text(r, r.lines)
    out.extend(more)


def _between_dashes(glyphs: list[Glyph]) -> list[Glyph]:
    """The glyphs between a first and a last dash ("- 53 -"), if there are these."""
    tall = max((g.box[3] - g.box[1] for g in glyphs), default=0)

    def dash(g):
        w, h = g.box[2] - g.box[0], g.box[3] - g.box[1]
        return w > 2 * h and 3 * h < tall and w > tall / 2

    row = sorted(glyphs, key=lambda g: g.box[0])
    return row[1:-1] if len(row) > 2 and dash(row[0]) and dash(row[-1]) else []


def _is_page_number(glyphs: list[Glyph], x_height: float) -> bool:
    """One to four glyphs on one line, all of one height, taller than "x"
    (specks beside them do not count), also between two dashes ("- 53 -")."""
    tall = max((g.box[3] - g.box[1] for g in glyphs), default=0)
    glyphs = _between_dashes(glyphs) or glyphs
    glyphs = [g for g in glyphs if 4 * max(g.box[3] - g.box[1], g.box[2] - g.box[0]) > tall]
    if not 1 <= len(glyphs) <= 4:
        return False
    top, foot = [g.box[1] for g in glyphs], [g.box[3] for g in glyphs]
    height = float(np.median(np.subtract(foot, top)))
    # (two digits can touch)
    return (height > 1.1 * x_height and max(top) - min(top) <= height / 5 and max(foot) - min(foot) <= height / 5
            and all(g.box[2] - g.box[0] < 1.5 * height for g in glyphs))


def _text_to_furniture(out: list) -> None:
    """Running heads and page numbers the detector took for text.

    - In the page's first row, a line beside a running head or a page number
      is furniture too; a piece of it may be labelled a formula ("[Ch. I").
    - So is a first row of three parted pieces, a line of text between two
      narrower ones ("§ 1]", the title, the page number in any state).
    - A first line with a page number at one end, parted from the rest by
      the line's widest gap (over twice the others), is a running head, also
      when the detector boxed it with the paragraph below.
    - A page number alone in the page's last row is a page number, also when
      boxed with the text above it (then between dashes or in the middle of
      the column); so is a sheet mark ("13*") beside it.
    """
    from page_segmentation.layout import FURNITURE_KINDS

    text = [k for k, r in enumerate(out) if r.is_text and r.lines]
    if not text or len(text) < 2 and len(out[text[0]].lines) < 2:
        return
    x_height = float(np.median([ln.x_height for k in text for ln in out[k].lines]))
    first = min((ln.box for k in text for ln in out[k].lines), key=lambda b: b[1] + b[3])
    last = max((ln.box for k in text for ln in out[k].lines), key=lambda b: b[1] + b[3])
    # pieces of the first row the detector took for formulas
    pieces = [k for k, r in enumerate(out) if not r.is_text and r.kind in ("formula", "formula_number")
              and _same_row(r.box, first)
              and r.box[3] - r.box[1] <= 2 * (first[3] - first[1])]
    if any(not r.is_text and r.box[1] < first[1] and k not in pieces for k, r in enumerate(out)):
        first = None  # under a picture
    if any(not r.is_text and r.box[3] > last[3] and min(r.box[2], last[2]) > max(r.box[0], last[0]) for r in out):
        last = None  # over a picture (one beside it can reach lower)

    def furniture(r, lines, kind):
        return RegionLayout(_union([ln.box for ln in lines]), kind, r.score, True, lines, r.line_pitch)

    def numbered(ln):
        ws = ln.words
        if len(ws) < 2:
            return False
        gaps = [b.box[0] - a.box[2] for a, b in zip(ws, ws[1:])]
        for number, gap, rest in ((ws[0], gaps[0], gaps[1:]), (ws[-1], gaps[-1], gaps[:-1])):
            if _is_page_number(number.glyphs, x_height) and gap > 2 * max(rest, default=2 * x_height):
                return True
        return False

    if first is not None and any(out[k].kind == "content" and _same_row(out[k].lines[0].box, first) for k in text):
        first = None  # a contents line ends with a page number too
    if first is not None:
        row = [k for k in text if _same_row(out[k].lines[0].box, first)]
        ends = sorted(row + pieces, key=lambda k: out[k].box[0])
        known = any(out[k].kind in FURNITURE_KINDS for k in row) or len(ends) > 1 and any(
            out[k].is_text and len(out[k].lines) == 1 and _is_page_number(
                [g for w in out[k].lines[0].words for g in w.glyphs], x_height) for k in (ends[0], ends[-1]))
        if len(ends) == 3 and out[ends[1]].is_text and all(len(out[k].lines) == 1 for k in row):
            (a0, _, a1, _), (m0, _, m1, _), (b0, _, b1, _) = (out[k].box for k in ends)
            known = known or min(m0 - a1, b0 - m1) > 2 * x_height and max(a1 - a0, b1 - b0) < m1 - m0
        if known and all(len(out[k].lines) == 1 for k in row):
            for k in pieces:
                out[k] = RegionLayout(out[k].box, "header", out[k].score, False)
        for k in row:
            r = out[k]
            if r.kind in FURNITURE_KINDS:
                continue
            head, rest = r.lines[0], r.lines[1:]
            if not rest and known and len(ends) > 1:
                out[k] = furniture(r, [head], "number" if _is_page_number(
                    [g for w in head.words for g in w.glyphs], x_height) else "header")
            elif len(row) == 1 and numbered(head):
                out[k] = furniture(r, [head], "header")
                if rest:
                    out.append(RegionLayout(_union([ln.box for ln in rest]), r.kind, r.score, True, rest, r.line_pitch))
    if last is not None:
        row = [k for k in text if _same_row(out[k].lines[-1].box, last)]
        left, right = min(r.box[0] for r in out), max(r.box[2] for r in out)

        def signs(k):
            return [g for w in out[k].lines[-1].words for g in w.glyphs]

        def middle(k):
            b = out[k].lines[-1].box
            return abs((b[0] + b[2]) - (left + right)) / 2 <= 3 * x_height

        if len(row) > 1:
            main = [k for k in row if middle(k) and _is_page_number(signs(k), x_height)]
            marks = [k for k in row if k not in main]
            if len(main) == 1 and all(len(out[k].lines) == 1 and len(signs(k)) <= 4 for k in marks):
                for k in marks:
                    if out[k].kind not in FURNITURE_KINDS:
                        out[k] = furniture(out[k], out[k].lines, "footer")
                row = main
        r = out[row[0]] if len(row) == 1 else None
        if r is not None and any(q.kind in ("formula", "formula_number") and not q.is_text and min(
                q.box[3], last[3]) > max(q.box[1], last[1]) for q in out):
            r = None  # the number of a formula, a sign beside it
        if r is not None and r.kind == "content" and len(r.lines) > 1:
            # below the entries, away from the column of their page numbers
            foot, rest = r.lines[-1], r.lines[:-1]
            if r.box[2] - foot.box[2] > foot.box[2] - foot.box[0] and _is_page_number(
                    [g for w in foot.words for g in w.glyphs], x_height):
                out[row[0]] = furniture(r, [foot], "number")
                out.append(RegionLayout(_union([ln.box for ln in rest]), r.kind, r.score, True, rest, r.line_pitch))
                return
        if r is not None and r.kind in ("text", "footnote") and len(r.lines) > 1:
            # boxed with the text above it
            foot, rest = r.lines[-1], r.lines[:-1]
            glyphs = [g for w in foot.words for g in w.glyphs]
            if (_between_dashes(glyphs) or len(foot.words) == 1 and middle(row[0])) and _is_page_number(
                    glyphs, x_height):
                out[row[0]] = furniture(r, [foot], "number")
                out.append(RegionLayout(_union([ln.box for ln in rest]), r.kind, r.score, True, rest, r.line_pitch))
                return
        if r is not None and r.kind in ("text", "figure_title") and len(r.lines) == 1 and len(r.lines[0].words) in (1, 3) \
                and _is_page_number([g for w in r.lines[0].words for g in w.glyphs], x_height):
            out[row[0]] = furniture(r, r.lines, "number")


def _text_to_footnotes(out: list) -> None:
    """Footnotes the detector took for text, or boxed with the text above.

    The small print at the foot of the page, from a line that starts with a
    raised mark on: whole blocks, or the last lines of a block. Its paragraphs
    never go on from the text above it.
    """
    def marked(ln):
        """Does the line start with a raised mark: higher than its small
        letters, with room under it? (All letters stand on the baseline.)"""
        if len(ln.words) + len(ln.words[0].glyphs) <= 2:
            return False
        x0, y0, x1, y1 = ln.words[0].glyphs[0].box
        base = ln.baseline_at((x0 + x1) / 2)
        above, over = base - y1, base - ln.x_height - y0  # room under it; how far it rises over the small letters
        return over > 0 and 3 * above >= ln.x_height and 2 * (y1 - y0) >= ln.x_height

    # a "caption" right under a rule, with no text or picture between them, is
    # a footnote: the detector took the rule for a picture
    for k, r in enumerate(out):
        if r.kind not in CAPTION_KINDS or not r.lines:
            continue
        above = [q for q in out if q is not r and q.box[3] <= r.box[1] and min(q.box[2], r.box[2]) > max(q.box[0], r.box[0])]
        rule = max(above, key=lambda q: q.box[3], default=None)
        if rule is None or rule.is_text or 2 * (rule.box[3] - rule.box[1]) > r.lines[0].x_height \
                or r.box[1] - rule.box[3] > 3 * r.lines[0].x_height:
            continue
        for j, q in enumerate(out):
            if j == k or q.is_text and q.kind == "text" and q.box[3] > r.box[1]:
                out[j] = RegionLayout(q.box, "footnote", q.score, True, q.lines, q.line_pitch)
        # the detector's box can end inside the note's line: its halves are one line
        for j, q in enumerate(out):
            if j != k and q.kind == "footnote" and q.lines and len(r.lines) == 1 \
                    and _same_row(r.lines[0].box, q.lines[0].box) and r.box[2] <= q.lines[0].box[0]:
                a, b = r.lines[0], q.lines[0]
                words = list(a.words) + list(b.words)
                n = len(a.words)
                gaps = [v.box[0] - u.box[2] for u, v in zip(words, words[1:])]
                if 2 * gaps[n - 1] < np.median(gaps):  # the box ended inside a word
                    u, v = words[n - 1:n + 1]
                    words[n - 1:n + 1] = [replace(v, box=_union([u.box, v.box]), glyphs=list(u.glyphs) + list(v.glyphs))]
                whole = replace(b, box=_union([a.box, b.box]), words=words)
                out[j] = RegionLayout(_union([r.box, q.box]), "footnote", q.score, True,
                                      [whole] + list(q.lines[1:]), q.line_pitch)
                del out[k]
                break
        break

    text = sorted((k for k, r in enumerate(out) if r.is_text and r.kind in ("text", "footnote") and r.lines),
                  key=lambda k: out[k].box[3], reverse=True)
    lines = [(k, i) for k in text for i in range(len(out[k].lines) - 1, -1, -1)]  # from the foot up
    if len(lines) < 3:
        return
    xh = np.array([out[k].lines[i].x_height for k, i in lines])
    large = xh[xh >= np.median(xh)]  # most lines are the text's
    q1, q3 = np.percentile(large, [25, 75])
    fence = float(np.median(large)) - max(1.5 * (q3 - q1), 0.1 * float(np.median(large)))
    start = None
    for (k, i), x in zip(lines, xh):
        if x >= fence:
            break
        if marked(out[k].lines[i]):
            start = k, i
    if start is None or start == lines[-1]:
        return
    k0, i0 = start
    for k in text[:text.index(k0)]:
        out[k] = RegionLayout(out[k].box, "footnote", out[k].score, True, out[k].lines, out[k].line_pitch)
    r = out[k0]
    note = RegionLayout(_union([ln.box for ln in r.lines[i0:]]), "footnote", r.score, True, r.lines[i0:], r.line_pitch)
    if i0 == 0:
        out[k0] = note
    else:
        # lines as large as the text were no part of the detector's footnote
        kind = "text" if np.median([ln.x_height for ln in r.lines[:i0]]) >= fence else r.kind
        out[k0] = RegionLayout(_union([ln.box for ln in r.lines[:i0]]), kind, r.score, True, r.lines[:i0], r.line_pitch)
        out.append(note)


def _merge_nested_text(out: list) -> None:
    """A body text block inside another body text block's box joins it.

    Reading order cannot interleave a block nested in another: the small
    one (a one-line dialogue paragraph the detector boxed apart) would be
    read after the whole big one. Its lines join the big block, ordered
    top to bottom.
    """
    changed = True
    while changed:
        changed = False
        for k, small in enumerate(out):
            if not (small.is_text and small.kind == "text" and small.lines):
                continue
            for j, big in enumerate(out):
                if j == k or not (big.is_text and big.kind == "text" and big.lines):
                    continue
                b, sb = big.box, small.box
                if b[0] <= sb[0] and b[1] <= sb[1] and sb[2] <= b[2] and sb[3] <= b[3]:
                    lines = sorted(big.lines + small.lines, key=lambda l: (l.box[1] + l.box[3]) / 2.0)
                    out[j] = RegionLayout(big.box, big.kind, big.score, True, lines, big.line_pitch)
                    del out[k]
                    changed = True
                    break
            if changed:
                break


def _verify_captions(out: list, pm: PageMetrics) -> None:
    """Check detected captions against the page's body text (in place).

    Captions are set apart from the body: in a smaller font, or narrower
    than the text column. A "caption" whose letters are the body's size
    (its median x-height is not below the Tukey lower fence of the body
    lines' x-heights) whose lines reach both edges of the text column is
    body text the detector (or the caption walk) mislabelled: captions are
    set apart, and one in the body font as wide as the column cannot be
    told from the body.
    """
    body = [r for r in out if r.is_text and r.kind == "text" and len(r.lines) >= 2]
    if not body or pm.pitch <= 0:
        return
    xh = np.array([l.x_height for r in body for l in r.lines], dtype=np.float64)
    small = tukey_lower(xh)
    starts = np.array([l.box[0] for r in body for l in r.lines], dtype=np.float64)
    ends = np.array([l.box[2] for r in body for l in r.lines], dtype=np.float64)
    col_left = float(np.median(starts[starts <= np.median(starts)]))
    col_right = float(np.median(ends[ends >= np.median(ends)]))
    tol = pm.word_gap_hi
    for k, r in enumerate(out):
        if r.kind not in CAPTION_KINDS or len(r.lines) < 2:
            continue
        spans = (min(l.box[0] for l in r.lines) <= col_left + tol
                 and max(l.box[2] for l in r.lines) >= col_right - tol)
        if spans and not _small_font(r, body):
            out[k] = RegionLayout(r.box, "text", r.score, True, r.lines, r.line_pitch)
    # A "caption" in the body font that starts at the column's left edge
    # (not centred) right under a body paragraph, closer than a line pitch,
    # is that paragraph's last lines (a short last line looks like a
    # caption to the detector).
    for k, r in enumerate(out):
        if r.kind in CAPTION_KINDS and _paragraph_tail(r, out, body, col_left, pm):
            out[k] = RegionLayout(r.box, "text", r.score, True, r.lines, r.line_pitch)


def _paragraph_tail(r, out: list, body: list, col_left: float, pm: PageMetrics) -> bool:
    """Is block `r` the last lines of the body paragraph right above it?

    In the body font, starting at the column's left edge (a caption is
    centred), closer than a line pitch under a body text block.
    """
    if not r.lines or _small_font(r, body):
        return False
    if abs(min(l.box[0] for l in r.lines) - col_left) > pm.word_gap_hi:
        return False
    return any(b is not r and b.is_text and b.kind == "text" and b.lines
               and 0 <= r.box[1] - b.box[3] < pm.pitch
               and min(b.box[2], r.box[2]) > max(b.box[0], r.box[0])
               for b in out)


def _extend_captions(out: list, pm: PageMetrics) -> None:
    """Join the rest of a caption to it (in place).

    A text block in a font smaller than the body (median x-height below
    the Tukey lower fence of the body lines' x-heights), directly above or
    below a caption (closer than two line pitches: a display formula inside
    the caption leaves a wider gap than a line), overlapping it
    horizontally, is the rest of that caption.
    """
    body = [r for r in out if r.is_text and r.kind == "text" and len(r.lines) >= 2]
    if not body or pm.pitch <= 0:
        return
    changed = True
    while changed:
        changed = False
        for k, c in enumerate(out):
            if c.kind not in CAPTION_KINDS or not c.lines:
                continue
            for j, t in enumerate(out):
                if j == k or not t.is_text or t.kind != "text" or not t.lines:
                    continue
                gap = max(t.box[1] - c.box[3], c.box[1] - t.box[3])
                overlap = min(t.box[2], c.box[2]) - max(t.box[0], c.box[0])
                if gap >= 2 * pm.pitch or overlap <= 0:
                    continue
                if not _small_font(t, body):
                    continue
                lines = sorted(c.lines + t.lines, key=lambda l: l.box[1])
                out[k] = RegionLayout(_union([c.box, t.box]), c.kind, c.score, True, lines, c.line_pitch)
                del out[j]
                changed = True
                break
            if changed:
                break


def _split_framed_lines(out: list, pm: PageMetrics) -> None:
    """A line holding a frame is a framed formula, a block (in place).

    A frame is a glyph whose box encloses the centres of at least two other
    glyphs of its line (a boxed formula). Reflowing it as words would tear
    the frame from its contents; it is taken out of its text block as a
    formula block, and the block's lines above and below it stay text. A
    rule (a line that is a single thin stroke longer than a line pitch)
    is no word either and becomes a block the same way.
    """
    for k in range(len(out) - 1, -1, -1):
        r = out[k]
        if not (r.is_text and r.lines):
            continue
        framed = []
        for l in r.lines:
            gs = [g.box for w in l.words for g in w.glyphs]
            cs = [((g[0] + g[2]) / 2.0, (g[1] + g[3]) / 2.0) for g in gs]
            # (a frame is taller than any letter and longer than a pitch:
            # touching letters or a scan stroke can enclose a dot or two)
            frame = any(
                f[3] - f[1] > pm.char_hi and f[2] - f[0] > pm.pitch
                and sum(1 for j, (cx, cy) in enumerate(cs) if j != i and f[0] < cx < f[2] and f[1] < cy < f[3]) >= 2
                for i, f in enumerate(gs))
            # a rule: a line that is one thin stroke, longer than a pitch
            rule = (len(gs) == 1 and gs[0][3] - gs[0][1] < pm.char_lo
                    and gs[0][2] - gs[0][0] > pm.pitch)
            framed.append("frame" if frame else "rule" if rule else "")
        if not any(framed):
            continue
        del out[k]
        run: list = []
        if all(fr != "frame" for fr in framed):
            # rules only: drop them, the text stays one block
            lines = [l for l, fr in zip(r.lines, framed) if not fr]
            if lines:
                out.append(RegionLayout(_union([x.box for x in lines]), r.kind, r.score, True,
                                        lines, r.line_pitch))
            continue
        for l, fr in zip(r.lines, framed):
            if fr == "frame":
                if run:
                    out.append(RegionLayout(_union([x.box for x in run]), r.kind, r.score, True, run, r.line_pitch))
                    run = []
                out.append(RegionLayout(l.box, "formula", r.score, False))
            elif fr == "":
                run.append(l)
        if run:
            out.append(RegionLayout(_union([x.box for x in run]), r.kind, r.score, True, run, r.line_pitch))


def _split_verse_runs(out: list, pm: PageMetrics) -> None:
    """Separate verse lines from prose (in place).

    A verse line starts further in than the page's paragraph indent (plus
    a word gap) and ends short of the column's right edge by more than a
    word gap. The detector often boxes a verse together with the prose line
    that introduces it, or cuts a verse into several boxes; text blocks are
    split into runs of verse and prose lines, and verse runs directly below
    one another (closer than two line pitches) that start at the same
    position join into one block.
    """
    body = [r for r in out if r.is_text and r.kind == "text" and r.lines]
    if not body or pm.pitch <= 0:
        return
    starts = np.array([l.box[0] for r in body for l in r.lines], dtype=np.float64)
    ends = np.array([l.box[2] for r in body for l in r.lines], dtype=np.float64)
    col_left = float(np.median(starts[starts <= np.median(starts)]))
    col_right = float(np.median(ends[ends >= np.median(ends)]))
    firsts = np.array([r.lines[0].box[0] - col_left for r in body], dtype=np.float64)
    firsts = firsts[firsts > pm.letter_gap]
    indent = float(np.median(firsts)) if len(firsts) else 0.0
    tol = pm.word_gap_hi

    def verse_like(l):
        return l.box[0] - col_left > indent + tol and col_right - l.box[2] > tol

    pieces = []  # (region, is_verse)
    for k in range(len(out) - 1, -1, -1):
        r = out[k]
        if not (r.is_text and r.kind == "text" and r.lines):
            continue
        flags = [verse_like(l) for l in r.lines]
        if not any(flags):
            continue
        runs, cur = [], [0]
        for i in range(1, len(r.lines)):
            same = flags[i] == flags[cur[-1]] and (
                not flags[i] or abs(r.lines[i].box[0] - r.lines[cur[0]].box[0]) <= tol)
            if same:
                cur.append(i)
            else:
                runs.append(cur)
                cur = [i]
        runs.append(cur)
        del out[k]
        for run in runs:
            ls = [r.lines[i] for i in run]
            out.append(RegionLayout(_union([l.box for l in ls]), r.kind, r.score, True, ls, r.line_pitch))
            pieces.append((out[-1], flags[run[0]]))
    verse = sorted([p for p, v in pieces if v], key=lambda r: r.box[1])
    merged = True
    while merged:
        merged = False
        for a in verse:
            for b in verse:
                if a is b or b.box[1] < a.box[3]:
                    continue
                if (b.box[1] - a.box[3] < 2 * pm.pitch
                        and abs(a.lines[0].box[0] - b.lines[0].box[0]) <= tol
                        and not any(o is not a and o is not b and o.is_text
                                    and o.box[1] >= a.box[3] and o.box[3] <= b.box[1] for o in out)):
                    m = RegionLayout(_union([a.box, b.box]), a.kind, a.score, True,
                                     a.lines + b.lines, a.line_pitch)
                    out.remove(a)
                    out.remove(b)
                    out.append(m)
                    verse.remove(a)
                    verse.remove(b)
                    verse.append(m)
                    verse.sort(key=lambda r: r.box[1])
                    merged = True
                    break
            if merged:
                break


def _infer_display_lines(out: list, pm: PageMetrics) -> None:
    """Mark centred one-line text blocks as display blocks (in place).

    A display formula the detector missed is recovered as a text block of
    one line. It stands between paragraphs (body text above and below),
    centred in the text column:
    its left and right insets differ by less than either inset, and both
    exceed the paragraph indent plus a word gap. A body line is never like that: a paragraph's last
    line starts at the column's left edge, a short dialogue line at the
    paragraph indent with a wide right inset. Such a block keeps its look
    as a block. Being centred is not enough (a verse line or a short
    one-line paragraph can be): a formula also has many symbols lifted off
    the baseline (exponents, "+", "=", raised by more than half the
    x-height), while a text line has few (a dash, quotes). The line's share
    of raised glyphs must lie beyond the Tukey upper fence of the shares of
    the page's body lines.
    """
    from page_segmentation.layout import FURNITURE_KINDS

    def raised_share(line):
        gs = [g.box for w in line.words for g in w.glyphs]
        # (digits only: the line's own "x-height" is that of capitals)
        small = min(line.x_height, x_height)
        up = sum(1 for g in gs
                 if line.baseline_at((g[0] + g[2]) / 2.0) - g[3] > small / 2.0)
        return up / max(1, len(gs))

    body = [r for r in out if r.is_text and r.kind == "text" and len(r.lines) >= 2]
    if not body:
        return
    x_height = float(np.median([l.x_height for r in body for l in r.lines]))
    fence = tukey_upper(np.array([raised_share(l) for r in body for l in r.lines]))
    starts = np.array([l.box[0] for r in body for l in r.lines], dtype=np.float64)
    ends = np.array([l.box[2] for r in body for l in r.lines], dtype=np.float64)
    col_left = float(np.median(starts[starts <= np.median(starts)]))
    col_right = float(np.median(ends[ends >= np.median(ends)]))
    # paragraph indent: lines starting right of the column edge by more
    # than a letter gap (justified lines start at the edge)
    offs = starts - col_left
    offs = offs[offs > pm.letter_gap]
    indent = float(np.median(offs)) if len(offs) else 0.0
    for k, r in enumerate(out):
        if not r.is_text or r.kind != "text" or len(r.lines) != 1:
            continue
        if r.kind in CAPTION_KINDS or r.kind in FURNITURE_KINDS:
            continue
        x0, y0, x1, y1 = r.lines[0].box
        # between paragraphs: body text above and text below (not a page number)
        if not (any(b.box[3] <= y0 for b in body)
                and any(b.box[1] >= y1 for b in out if b.is_text and b.kind in ("text", "footnote")
                        and len(b.lines) >= 2)):
            continue
        left, right = x0 - col_left, col_right - x1
        if not (min(left, right) > indent + pm.word_gap_hi and abs(left - right) < min(left, right)):
            continue
        if raised_share(r.lines[0]) > fence:
            out[k] = RegionLayout(r.box, "formula", r.score, False)


def _infer_captions(out: list, pm: PageMetrics) -> None:
    """Mark text blocks that are captions by their position (in place).

    A text block above or below a picture with no other text between
    them, lying inside the picture's width and centred under it (the two
    insets differ by less than either inset) or set in a smaller font than
    the body (median x-height below the Tukey lower fence of the body
    lines' x-heights), none of whose lines spans
    the page's text column, is that picture's caption: body text under a
    full-width picture has full-width lines, and a short body line starts
    at the paragraph indent, far from centred.
    """
    from page_segmentation.layout import FURNITURE_KINDS

    body = [r for r in out if r.is_text and r.kind == "text" and len(r.lines) >= 2]
    # pictures, and formula blocks set beside the text like pictures (a symbol
    # drawn as a formula, labelled under it); under a formula between the
    # lines stand the next formula, a heading or the page number
    pics = [r for r in out if not r.is_text and (r.kind in ("image", "chart") or r.kind == "formula" and any(
        min(b.box[3], r.box[3]) > max(b.box[1], r.box[1]) and min(b.box[2], r.box[2]) <= max(b.box[0], r.box[0])
        for b in body))]
    if not pics or not body or pm.pitch <= 0:
        return
    starts = np.array([l.box[0] for r in body for l in r.lines], dtype=np.float64)
    ends = np.array([l.box[2] for r in body for l in r.lines], dtype=np.float64)
    col_left = float(np.median(starts[starts <= np.median(starts)]))
    col_right = float(np.median(ends[ends >= np.median(ends)]))
    tol = pm.word_gap_hi
    for k, r in enumerate(out):
        if not r.is_text or r.kind in CAPTION_KINDS or r.kind in FURNITURE_KINDS or not r.lines:
            continue
        if any(l.box[0] <= col_left + tol and l.box[2] >= col_right - tol for l in r.lines):
            continue  # a full-width line: body text
        if _paragraph_tail(r, out, body, col_left, pm):
            continue
        small_font = _small_font(r, body)
        for p in pics:
            if r.box[0] < p.box[0] - tol or r.box[2] > p.box[2] + tol:
                continue
            li, ri_ = r.box[0] - p.box[0], p.box[2] - r.box[2]
            if abs(li - ri_) >= min(li, ri_) and not small_font:
                continue  # neither centred under the picture nor set smaller
            spans = r.box[0] <= col_left + tol and r.box[2] >= col_right - tol
            if spans and not small_font:
                continue  # as wide as the column: body text looks "centred" too
            lo, hi = (p.box[3], r.box[1]) if r.box[1] >= p.box[3] else (r.box[3], p.box[1])
            between = any(o is not r and o.is_text and o.box[1] >= lo and o.box[3] <= hi
                          and min(o.box[2], r.box[2]) > max(o.box[0], r.box[0]) for o in out)
            if not between:
                out[k] = RegionLayout(r.box, "figure_title", r.score, True, r.lines, r.line_pitch)
                break


def _formula_numbers(out: list) -> dict[int, int]:
    """The formula each formula number belongs to (both as indices).

    A number ("(1.2)") stands in the row of its formula, beside it and
    narrower than it, at the edge of the text column. The detector mostly
    calls it a formula too, sometimes text (then only a single word at the
    right edge counts: at the left stand words like "or"); it becomes a
    "formula_number" here.
    """
    kinds = ("formula", "formula_number")
    text = [ln for r in out if r.is_text and _region_kind_is_body(r) for ln in r.lines]
    if not text:
        return {}
    left, right = min(ln.box[0] for ln in text), max(ln.box[2] for ln in text)
    xh = float(np.median([ln.x_height for ln in text]))
    of = {}
    for i, r in enumerate(out):
        word = r.is_text and r.kind == "text" and len(r.lines) == 1 and len(r.lines[0].words) == 1
        if not word and (r.kind not in kinds or r.is_text) or word and abs(r.box[2] - right) > xh:
            continue
        if min(abs(r.box[2] - right), abs(r.box[0] - left)) > xh:
            continue
        cy, w = (r.box[1] + r.box[3]) / 2, r.box[2] - r.box[0]
        beside = [j for j, f in enumerate(out)
                  if j != i and f.kind == "formula" and not f.is_text and f.box[1] <= cy <= f.box[3]
                  and (f.box[2] <= r.box[0] or f.box[0] >= r.box[2]) and f.box[2] - f.box[0] > w]
        if beside:
            of[i] = min(beside, key=lambda j: abs((out[j].box[1] + out[j].box[3]) / 2 - cy))
    of = {i: j for i, j in of.items() if j not in of}
    for i in of:
        out[i] = RegionLayout(out[i].box, "formula_number", out[i].score, False)
    return of


def _region_kind_is_body(r) -> bool:
    from page_segmentation.layout import FURNITURE_KINDS

    return r.kind not in FURNITURE_KINDS and r.kind not in CAPTION_KINDS


def _split_around_formulas(out: list) -> None:
    """A text block with a display formula between two of its lines becomes
    two blocks, one above and one below it (in place). Not so with a picture:
    its place is before the text wrapped around it."""
    k = 0
    while k < len(out):
        r = out[k]
        for f in out if r.is_text and len(r.lines) > 1 else ():
            if f.kind != "formula" or f.is_text or not (r.box[1] < f.box[1] and f.box[3] < r.box[3]) or \
                    min(r.box[2], f.box[2]) <= max(r.box[0], f.box[0]):
                continue
            if any(_same_row(ln.box, f.box) for ln in r.lines):
                continue  # beside its lines
            mid = f.box[1] + f.box[3]
            above = [ln for ln in r.lines if ln.box[1] + ln.box[3] < mid]
            below = [ln for ln in r.lines if ln.box[1] + ln.box[3] >= mid]
            if above and below:
                out[k:k + 1] = [RegionLayout(_union([ln.box for ln in part]), r.kind, r.score, True, part, r.line_pitch)
                                for part in (above, below)]
                break
        else:
            k += 1


def _order_with_captions(out: list) -> list[int]:
    """Reading order in which every caption directly follows its picture.

    Each caption is attached to a block (picture, table, chart, formula)
    that overlaps it horizontally: a caption between two blocks takes the
    side the page's other captions use (below or above their block), else
    the nearest block. A block and
    its captions are ordered as one unit (the union of their boxes) and
    then emitted top to bottom inside the unit.
    """
    n = len(out)
    owner_of = {}
    candidates = {}  # caption -> {"below": (gap, block), "above": (gap, block)}
    for i, r in enumerate(out):
        if r.kind not in CAPTION_KINDS:
            continue
        sides = {}
        for j, b in enumerate(out):
            if b.is_text or j == i:
                continue
            if min(r.box[2], b.box[2]) <= max(r.box[0], b.box[0]):
                continue  # no horizontal overlap
            # "below": the caption is below the block
            side = "below" if (r.box[1] + r.box[3]) > (b.box[1] + b.box[3]) else "above"
            gap = max(b.box[1] - r.box[3], r.box[1] - b.box[3], 0)
            if side not in sides or gap < sides[side][0]:
                sides[side] = (gap, j)
        if sides:
            candidates[i] = sides
    # A book places captions consistently (below or above the picture):
    # captions with a block on one side only show which side; a caption
    # between two blocks goes to that side, by distance only without votes.
    votes = {"below": 0, "above": 0}
    for sides in candidates.values():
        if len(sides) == 1:
            votes[next(iter(sides))] += 1
    preferred = None
    if votes["below"] != votes["above"]:
        preferred = "below" if votes["below"] > votes["above"] else "above"
    for i, sides in candidates.items():
        if preferred in sides:
            owner_of[i] = sides[preferred][1]
        else:
            owner_of[i] = min(sides.values())[1]
    numbers = _formula_numbers(out)
    for i, j in numbers.items():
        owner_of[i] = owner_of.get(j, j)
    units: dict[int, list[int]] = {}
    for i in range(n):
        units.setdefault(owner_of.get(i, i), []).append(i)
    heads = list(units)
    unit_boxes = [_union([out[k].box for k in units[hd]]) for hd in heads]
    # (a display formula is part of the sentence around it: a word left of
    # it is read before it)
    is_block = [None if out[hd].kind in ("formula", "formula_number") else not out[hd].is_text for hd in heads]
    order = []

    def place(k):  # a formula number follows its formula
        f = numbers.get(k, k)
        return out[f].box[1], out[f].box[0], f, k in numbers, out[k].box[1]

    columns = [r.box for r in out if r.is_text and r.kind == "text"]
    for u in xy_cut_order(unit_boxes, is_block, columns):
        order.extend(sorted(units[heads[u]], key=place))
    return order


def _page_pitch_from_regions(pm: PageMetrics, regions, owner, boxes, labels) -> PageMetrics:
    """The page's line pitch as the median of its text regions' own pitches,
    weighted by their number of letters.

    One profile over the whole page mixes the rhythms of differently set
    blocks (body text and a long footnote) into a period of neither.
    Measured per block, the body text dominates the median weighted by
    the height each block covers (not by letter count: a footnote in a
    small font packs more letters into less of the page).
    """
    from dataclasses import replace

    hs = boxes[:, 3] - boxes[:, 1]
    pitches, weights = [], []
    for i, r in enumerate(regions):
        if not r.is_text:
            continue
        ids = np.nonzero((owner == i) & pm.is_char(hs))[0]
        if len(ids) < 2:
            continue
        # search from one letter height: lines cannot repeat closer. (Not
        # from char_hi: it is capped at the page pitch, and a block set a
        # pixel tighter would skip its own period and report twice it; a
        # footnote in a smaller font repeats below the page pitch anyway.)
        p = line_pitch_from_profile(_profile(labels, ids, boxes), pm.char_h)
        extent = float(boxes[ids, 3].max() - boxes[ids, 1].min())
        # a period needs repeating: at least three lines (two periods)
        if p > 0 and 2 * p <= extent:
            pitches.append(p)
            weights.append(extent)
    if not pitches:
        return pm
    order = np.argsort(pitches)
    cw = np.cumsum(np.asarray(weights, dtype=np.float64)[order])
    pitch = float(np.asarray(pitches)[order][int(np.searchsorted(cw, cw[-1] / 2))])
    return replace(pm, pitch=pitch, char_hi=max(pm.char_hi, pitch))


def _unite_blocks(out: list, pm: PageMetrics) -> None:
    """Blocks that are pieces of one thing become one block (in place).

    A block is shown as an image of its box, so ink in two boxes is shown
    twice and a drawing in two boxes is cut. Two blocks are one when their
    boxes share at least half of the smaller one, two pictures already when
    they reach into each other by a letter's height both ways (side by side in
    one row: by more than a letter gap).

    A sum or a long division comes as formula blocks, strips (a rule with
    its marks: a "picture" lower than two lines) and short text, one number
    to a line. A formula or strip also takes the short text it shares half
    a box with; the column begun this way goes on with the pieces above and
    below that are nearer than a letter's height. Text beside or inside a
    real picture stays text.
    """
    def setting(r):  # a formula or a strip, not a drawing
        return r.kind == "formula" or (not r.is_text and r.box[3] - r.box[1] <= pm.pitch + pm.char_hi)

    def short(r):
        return r.is_text and all(len(ln.words) == 1 for ln in r.lines)

    def shared(a, b):
        ix = min(a[2], b[2]) - max(a[0], b[0])
        iy = min(a[3], b[3]) - max(a[1], b[1])
        small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
        return ix > 0 and iy > 0 and 2 * ix * iy >= small

    def cut(a, b):
        """Two pictures reaching into each other by a letter both ways, or
        side by side in one row and overlapping by more than a letter gap."""
        ix, iy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        return min(ix, iy) >= pm.char_h or ix > pm.letter_gap and _same_row(a, b)

    def follows(a, b):
        return min(a[2], b[2]) > max(a[0], b[0]) and max(a[1] - b[3], b[1] - a[3]) < pm.char_h

    columns: list = []  # blocks begun as a column of numbers

    def is_column(r):
        return any(r is c for c in columns)

    def one(a, b):
        if not a.is_text and not b.is_text and shared(a.box, b.box):
            return True
        if a.kind in ("image", "chart") and b.kind in ("image", "chart") and cut(a.box, b.box):
            return True
        for x, y in ((a, b), (b, a)):
            if short(y) and (setting(x) or is_column(x)) and shared(x.box, y.box):
                return True
            if is_column(x) and (short(y) or setting(y) or is_column(y)) and follows(x.box, y.box):
                return True
        return False

    i = 0
    while i < len(out):
        j = next((j for j in range(len(out)) if j != i and one(out[i], out[j])), None)
        if j is None:
            i += 1
            continue
        a, b = out[i], out[j]
        size = [0 if r.is_text else (r.box[2] - r.box[0]) * (r.box[3] - r.box[1]) for r in (a, b)]
        big = a if size[0] >= size[1] else b
        column = a.is_text or b.is_text or is_column(a) or is_column(b)
        new = RegionLayout(_union([a.box, b.box]), "formula" if column else big.kind, big.score, False)
        if column:
            columns.append(new)
        out[min(i, j)] = new
        del out[max(i, j)]
        i = 0  # the grown block may reach others


def _missed_drawings(comps: list[int], boxes, labels, pm: PageMetrics) -> list[Region]:
    """Picture regions for drawings that ended up in text regions.

    `comps` are components too tall for the lines of the text region that
    owns them: the strokes of a drawing the detector missed. Those letter-
    sized both ways count, closer than a line pitch they are one drawing.
    A frame around text (no ink farther from its edges than a letter) and
    a scan border (touching the page edge) are no drawings.
    """
    H, W = labels.shape
    m = int(round(pm.char_lo))
    out: list[list[int]] = []
    for c in comps:
        x0, y0, x1, y1 = (int(v) for v in boxes[c])
        if x0 <= 0 or y0 <= 0 or x1 >= W or y1 >= H or min(x1 - x0, y1 - y0) < pm.char_lo:
            continue
        inner = labels[y0 + m:y1 - m, x0 + m:x1 - m]
        if x1 - x0 > 2 * m and y1 - y0 > 2 * m and not (inner == c + 1).any():
            continue
        out.append([x0, y0, x1, y1])
    i = 0
    while i < len(out):
        a = out[i]
        j = next((j for j in range(len(out)) if j != i and max(
            out[j][0] - a[2], a[0] - out[j][2], out[j][1] - a[3], a[1] - out[j][3]) <= pm.pitch), None)
        if j is None:
            i += 1
            continue
        b = out[j]
        out[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
        del out[j]
        i = 0
    # lower than three rows it may be a crease or a stroke joining letters
    return [Region(tuple(b), "image", 0.0) for b in out
            if b[3] - b[1] >= 2 * pm.pitch + pm.char_lo]


def _accents_to_their_letters(regions, owner, ink_labels, boxes, pm: PageMetrics) -> np.ndarray:
    """A picture's small mark sitting on a letter of the text is its accent.

    A picture's box can reach over a text line. The letters stay with the
    text, but the breve of a "й" is a component of its own. It goes to the
    letter right under it when no other ink of the picture is as near.
    """
    from page_segmentation.reflow import GRAPHIC_KINDS

    graphic = np.array([r.kind in GRAPHIC_KINDS for r in regions] + [False])
    text = np.array([r.is_text for r in regions] + [False])
    hs, ws = boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]
    marks = np.nonzero(graphic[owner] & (np.maximum(hs, ws) < pm.char_lo))[0]
    letters = np.nonzero(text[owner] & pm.is_char(hs))[0]
    if len(marks) == 0 or len(letters) == 0:
        return owner
    out = owner.copy()
    lb = boxes[letters]
    for c in marks:
        b = boxes[c]
        drop = lb[:, 1] - b[3]
        under = ((b[0] + b[2]) / 2 > lb[:, 0]) & ((b[0] + b[2]) / 2 < lb[:, 2]) & (lb[:, 1] > b[1])
        near = np.nonzero(under & (drop <= pm.letter_gap))[0]
        if len(near) == 0:
            continue
        k = near[np.argmin(drop[near])]
        # the ink itself, not boxes: the box of a large drawing covers a lot
        # of empty paper
        g = max(int(drop[k]), 1)
        around = ink_labels[max(0, b[1] - g):b[3] + g, max(0, b[0] - g):b[2] + g]
        others = np.unique(around[around > 0]) - 1
        if ((owner[others] == owner[c]) & (others != c)).any():
            continue
        out[c] = owner[letters[k]]
    return out


def _rows_back_to_text(regions, owner, ink_labels, boxes, pm: PageMetrics) -> np.ndarray:
    """Text set around a recovered drawing stays text.

    Only for drawings found by :func:`_missed_drawings` (score 0): beside a
    picture the detector found, labels level with a line cannot be told from
    line ends by their spacing. The drawing's box also covers the ends of text lines set in its empty
    corner. Letters whose row (smeared by the word gap) goes on outside the
    box in a text region, with most of its letters there, belong to that
    row; a label of the drawing stands alone.
    """
    from page_segmentation.reflow import GRAPHIC_KINDS

    hs = boxes[:, 3] - boxes[:, 1]
    # only letters link a row: the dashes of a drawing would chain its
    # labels to the text beside it
    sel = np.nonzero(pm.is_char(hs))[0]
    if len(sel) == 0:
        return owner
    mask = np.isin(ink_labels, sel + 1)
    merged = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((1, _odd(pm.word_gap_hi)), np.uint8))
    _n, blab, _st, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    pairs = _blob_pairs(blab, ink_labels, mask)
    rows: dict[int, list[int]] = {}
    for b, c in pairs.tolist():
        rows.setdefault(b, []).append(c)
    is_text = np.array([r.is_text for r in regions] + [False])
    drawn = np.array([r.kind in GRAPHIC_KINDS and r.score == 0.0 for r in regions] + [False])
    owner = owner.copy()
    for comps in rows.values():
        comps = np.asarray(comps)
        own = owner[comps]
        mine, text = comps[drawn[own]], comps[is_text[own]]
        if len(mine) and len(text) >= max(2, len(mine)):  # a word at least
            # the end of a line stands on the line: its letters share their
            # feet (or tops, letters with descenders) with the text; a label
            # that happens to be level with a line is a single letter
            off = np.min([np.abs(boxes[mine, k] - np.median(boxes[text, k])) for k in (1, 3)], axis=0)
            on_line = int((off <= pm.letter_gap / 2).sum())
            if on_line < 2 or 2 * on_line <= len(mine):
                continue
            t = int(np.bincount(owner[text]).argmax())
            owner[mine] = t
            # their commas, dots and breves go with them
            for c in mine:
                b = boxes[c]
                g = np.maximum.reduce([boxes[:, 0] - b[2], b[0] - boxes[:, 2],
                                       boxes[:, 1] - b[3], b[1] - boxes[:, 3]])
                small = np.maximum(hs, boxes[:, 2] - boxes[:, 0]) < pm.char_lo
                owner[small & (g <= pm.letter_gap) & drawn[owner]] = t
    return owner


def _moved(row, dx: int, dy: int):
    """A formula row found in a crop, at its place on the page."""
    b = row.box
    return type(row)((b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy), tuple((x + dx, k) for x, k in row.cuts))


def _title_initials(b: np.ndarray, tall: np.ndarray, m: PageMetrics) -> np.ndarray:
    """Which of the ``tall`` boxes are decorated initials of a one-line title.

    The title's other letters are no higher together than one line (the limit
    of ``tall``), and an initial stands on their line: it shares their feet.
    """
    letters = b[~tall & (b[:, 3] - b[:, 1] >= m.char_lo)]
    if len(letters) < 2 or letters[:, 3].max() - letters[:, 1].min() > m.pitch + m.char_hi:
        return np.zeros(len(b), dtype=bool)
    return tall & (np.abs(b[:, 3] - np.median(letters[:, 3])) <= m.letter_gap)


def _leaders(glyphs: list[Glyph], size: float) -> np.ndarray:
    """Which glyphs are the row of dots of a contents line: at least four
    marks smaller than `size` side by side (an ellipsis has three)."""
    dot = np.array([max(g.box[2] - g.box[0], g.box[3] - g.box[1]) < size for g in glyphs])
    out = np.zeros(len(glyphs), bool)
    k = 0
    while k < len(dot):
        n = k
        while n < len(dot) and dot[n]:
            n += 1
        if n - k > 3:
            out[k:n] = True
        k = max(n, k + 1)
    return out


def _dotted_lines(out: list[RegionLayout]) -> set[int]:
    """The lines (their ids) with a row of dots that leads to a page number."""
    lines = [ln for r in out if r.is_text for ln in r.lines]
    if not lines:
        return set()
    xh = float(np.median([ln.x_height for ln in lines]))
    out = set()
    for ln in lines:
        gl = [g for w in ln.words for g in w.glyphs]
        size = np.array([max(g.box[2] - g.box[0], g.box[3] - g.box[1]) for g in gl])
        split = xh / 2 + 1  # half a letter, measured in whole pixels
        dots = np.nonzero(_leaders(gl, split))[0]
        # more marks than an ellipsis between two commas ("x1, ..., xn"), and
        # nothing but the page number after them
        if len(dots) > 5 and (size[dots[-1] + 1:] >= split).sum() <= 4:
            out.add(id(ln))
    if out:
        # page numbers stand in a column of their own: where more full lines
        # of text end there too, the dots are part of the text
        rows = [ln.box for ln in lines if id(ln) in out]
        column = max(ln.box[2] for ln in lines if any(ln.box[0] >= b[0] and _same_row(ln.box, b) for b in rows))
        if sum(abs(ln.box[2] - column) <= xh for ln in lines if id(ln) not in out) > len(out):
            return set()
    return out


def _contents_entries(out: list[RegionLayout], spaced_fence: float = float("inf")) -> None:
    """Make every entry of a table of contents a region of its own.

    The detector finds the contents ("content") but often as columns: the
    chapter numbers, the titles, the page numbers. All their lines are put
    back into rows; a row that does not end at the column of page numbers
    goes on in the next one, unless that one starts further left. The dots leading to the page number only guide
    the eye across a wide page and are left out; without them the gaps
    between the words can be measured.
    """
    parts = [r for r in out if r.kind == "content" and r.is_text and r.lines]
    if not parts:
        return
    top, bottom = min(r.box[1] for r in parts), max(r.box[3] for r in parts)
    own = [ln.box for r in parts for ln in r.lines]
    for r in out:  # a column of numbers beside it
        if r.is_text and r.lines and not any(r is q for q in parts) and top <= (r.box[1] + r.box[3]) / 2 <= bottom:
            beside = [any(min(ln.box[3], b[3]) > max(ln.box[1], b[1]) and (ln.box[0] >= b[2] or ln.box[2] <= b[0])
                          for b in own) for ln in r.lines]
            if 2 * sum(beside) > len(beside):
                parts.append(r)
    # dots and letters: the Otsu split of the sizes of all marks
    size = np.array([max(g.box[2] - g.box[0], g.box[3] - g.box[1])
                     for r in parts for ln in r.lines for wd in ln.words for g in wd.glyphs], dtype=np.float64)
    split = float(np.exp(otsu_threshold(np.log(np.maximum(size, 1.0)))))
    if not np.isfinite(split):
        return
    if 2 * float(np.median(size[size < split])) > float(np.median(size[size >= split])):
        split = 0.0  # no dots: the split falls among the letters (small and large capitals)
    xh = float(np.median(size[size >= split]))  # a typical letter
    lines = sorted((ln for r in parts for ln in r.lines), key=lambda ln: ln.box[1] + ln.box[3])
    rows: list[list[Line]] = []
    for ln in lines:
        if rows:
            y0, y1 = min(q.box[1] for q in rows[-1]), max(q.box[3] for q in rows[-1])
            shared = min(y1, ln.box[3]) - max(y0, ln.box[1])
            # (lines one below the other can overlap where their letters touch)
            over = any(min(q.box[2], ln.box[2]) - max(q.box[0], ln.box[0]) > xh for q in rows[-1])
            if 2 * shared > min(y1 - y0, ln.box[3] - ln.box[1]) and not over:
                rows[-1].append(ln)
                continue
        rows.append([ln])

    pieces, rel = [], []  # per row: its line data and the glyph runs between leaders
    for row in rows:
        body = max(row, key=lambda ln: ln.box[2] - ln.box[0])
        runs, whole, dotted = [], False, False  # whole: the last run follows dots, a page number
        for ln in sorted(row, key=lambda ln: ln.box[0]):
            gl = [g for wd in ln.words for g in wd.glyphs]
            lead = _leaders(gl, split)
            cur: list[Glyph] = []
            for g, dot in zip(gl, lead):
                if dot:
                    runs.append(cur)
                    cur = []
                else:
                    cur.append(g)
            runs.append(cur)
            dotted |= bool(lead.any())
            whole = bool(cur) and dotted
        runs = [r for r in runs if r]
        if not runs:
            continue
        gaps = np.sort(np.concatenate([_clear_gaps(np.array([g.box for g in r])) for r in runs])) / xh
        # the gaps after the chapter number and before the page number are
        # no word spaces: the two widest of a row do not vote
        rel.extend(gaps[:-2].tolist())
        # the line again without its dots, which pull the baseline down
        gb = np.array([g.box for r in runs for g in r])
        letter = np.maximum(gb[:, 2] - gb[:, 0], gb[:, 3] - gb[:, 1]) >= split
        base, height = body.baseline, body.x_height
        if letter.any():
            base = _fit_baseline(gb, letter)
            height = max(_x_height(gb, letter, base), 1.0)
        pieces.append((base, height, runs, whole, dotted))
    thr = word_gap_threshold(rel)
    if not pieces or not np.isfinite(thr):
        return

    made: list[Line] = []
    for base, height, runs, whole, _dotted in pieces:
        words = []
        k = 1
        while k < len(runs):  # a page number found in two pieces
            if runs[k][0].box[0] - max(g.box[2] for g in runs[k - 1]) <= thr * xh:
                runs[k - 1:k + 1] = [runs[k - 1] + runs[k]]
            else:
                k += 1
        for r in runs:
            if whole and r is runs[-1]:
                words.append(r)
                continue
            cur, own, between = [r[0]], [], []
            for g, gap in zip(r[1:], _clear_gaps(np.array([g.box for g in r]))):
                if gap > thr * xh:
                    own.append(cur)
                    between.append(float(gap))
                    cur = []
                cur.append(g)
            words.extend(_join_letter_spaced(own + [cur], between, spaced_fence, height))
        wl = [Word(_union([g.box for g in w]), w) for w in words]
        made.append(Line(_union([w.box for w in wl]), base, height, wl))

    # the column of page numbers: where the rows with dots end most (there
    # may be more rows of descriptions than of titles), without dots all rows
    led = [ln for ln, piece in zip(made, pieces) if piece[4]] or made
    ends = np.array([ln.box[2] for ln in led], dtype=np.float64)
    column = max(ends, key=lambda e: ((np.abs(ends - e) <= xh).sum(), e))
    pitch = float(np.median([r.line_pitch for r in parts]))
    entries: list[list[Line]] = [[]]
    others = [(r.box[1] + r.box[3]) / 2 for r in out if r.is_text and r.lines and not any(r is q for q in parts)]
    starts = [ln.box[0] for ln in led]
    for ln, piece in zip(made, pieces):
        # a row set further left than the one before is a new title (the
        # description of the last one has no page number at its end), if
        # titles start there; so is a row below another region (a heading)
        if entries[-1]:
            above = entries[-1][-1].box
            title = ln.box[0] <= min(starts) + xh or any(abs(x - ln.box[0]) <= xh for x in starts)
            if (above[0] - ln.box[0] > xh and title) or any(
                    above[1] + above[3] < 2 * y < ln.box[1] + ln.box[3] for y in others):
                entries.append([])
        entries[-1].append(ln)
        if abs(ln.box[2] - column) <= xh:
            # (dots with no number after them: the last word is the title's)
            ln.words[-1].flush_right = len(ln.words) > 1 and (piece[3] or not piece[4])
            entries.append([])
    at = next(i for i, r in enumerate(out) if any(r is q for q in parts))
    new = [RegionLayout(_union([ln.box for ln in e]), "content", parts[0].score, True, e, pitch)
           for e in entries if e]
    rest = [r for r in out[at:] if not any(r is q for q in parts)]
    out[at:] = new + rest


def cut_glyph(word: Word, k: int, x: int, labels: np.ndarray) -> None:
    """Cut glyph `k` of `word` in two at the page column `x`; the right part
    gets a new label in `labels`."""
    g = word.glyphs[k]
    x0, y0, x1, y1 = (int(v) for v in g.box)
    crop = labels[y0:y1, x0:x1]
    mask = np.isin(crop, [c + 1 for c in g.components])
    new = int(labels.max()) + 1
    parts = []
    for lo, hi in ((0, x - x0), (x - x0, x1 - x0)):
        ys, xs = np.nonzero(mask[:, lo:hi])
        parts.append((x0 + lo + int(xs.min()), y0 + int(ys.min()), x0 + lo + int(xs.max()) + 1, y0 + int(ys.max()) + 1))
    right = crop[:, x - x0:]
    right[mask[:, x - x0:]] = new
    left = [c for c in g.components if (crop == c + 1).any()]
    word.glyphs[k:k + 1] = [Glyph(parts[0], left), Glyph(parts[1], [new - 1])]


def _part_touching_hyphens(out: list[RegionLayout], labels: np.ndarray) -> None:
    """Separate a line-end hyphen that touches the letter before it ("б-").

    In small or heavy print both are one component, and the hyphen would
    stay inside the word when its halves are joined. The free-standing
    line-end hyphens of the page say how long and how thick one is; without
    any there is nothing to compare with. The hyphen's pixels get a new
    label in `labels`.
    """
    from page_segmentation.reflow import ends_with_hyphen

    lines = [ln for r in out if r.is_text for ln in r.lines if ln.words]
    known = [(ln.words[-1].glyphs[-1].box, ln.x_height) for ln in lines if ends_with_hyphen(ln)]
    if not known:
        return
    length = float(np.median([(b[2] - b[0]) / xh for b, xh in known]))
    thick = float(np.median([(b[3] - b[1]) / xh for b, xh in known]))
    for ln in lines:
        wd = ln.words[-1]
        g = wd.glyphs[-1]
        x0, y0, x1, y1 = (int(v) for v in g.box)
        # a letter and a hyphen: wider than the hyphen by half an x-height
        if x1 - x0 < (length + 0.5) * ln.x_height:
            continue
        crop = labels[y0:y1, x0:x1]
        mask = np.isin(crop, [c + 1 for c in g.components])
        cols = mask.any(axis=0)
        top = mask.argmax(axis=0) + y0
        bottom = y1 - mask[::-1].argmax(axis=0)
        x = np.arange(x0, x1)
        middle = (ln.baseline_at(x) - (top + bottom) / 2) / ln.x_height
        # columns that hold nothing but a mark as thick as a hyphen, at its height
        flat = cols & (bottom - top < (thick + length) / 2 * ln.x_height) & (middle >= 0.25) & (middle <= 0.75)

        def run(f):  # length of the flat run at the end
            return len(f) if f.all() else int((~f[::-1]).argmax())

        n = run(flat)
        # the letter hides a part of the hyphen, but less than half; a sign
        # with the same arm on its other side is a plus or an arrow
        if not length / 2 <= n / ln.x_height <= 1.5 * length or run(flat[::-1]) >= n / 2:
            continue
        cut_glyph(wd, len(wd.glyphs) - 1, x1 - n, labels)


def _repeated_signs(out: list[RegionLayout], labels: np.ndarray) -> None:
    """Mark the signs printed twice where a formula goes on in the next line.

    Russian books end the line with "=" and start the next one with it again;
    set in one row there must be one. A flat sign ("=", a minus), longer than
    a hyphen, is known by its size and strokes of nearly full length
    (0.95 of its width in 169 of 170 signs; an "n=1" under a sum: 0.90). Any other sign must look the same, be
    wider than the one-letter words ("и" before "и", at most 1.2 x-heights;
    signs from 1.4 on, in five books), and be a word by itself in one line.
    """
    from page_segmentation.layout import FURNITURE_KINDS

    def sign(glyphs):
        """The strokes one above the other at the start of `glyphs`: their box and number."""
        box, n = glyphs[0].box, 1
        for g in glyphs[1:]:
            if 2 * (min(box[2], g.box[2]) - max(box[0], g.box[0])) <= max(box[2] - box[0], g.box[2] - g.box[0]):
                break
            box, n = _union([box, g.box]), n + 1
        return tuple(int(v) for v in box), n

    def ink(box, glyphs):
        x0, y0, x1, y1 = box
        return np.isin(labels[y0:y1, x0:x1], [c + 1 for g in glyphs for c in g.components])

    def picture(box, glyphs):
        m = ink(box, glyphs)
        return cv2.resize(m.astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA).ravel()

    lines = [ln for r in out if r.is_text and r.kind not in FURNITURE_KINDS for ln in r.lines if ln.words]
    if not lines:
        return
    xh = float(np.median([ln.x_height for ln in lines]))
    for prev, ln in zip(lines, lines[1:]):
        end, start = prev.words[-1].glyphs, ln.words[0].glyphs
        (a, na), (b, nb) = sign(end[::-1]), sign(start)
        aw, ah, bw, bh = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
        if min(aw, bw) < xh or max(abs(aw - bw), abs(ah - bh)) > 0.15 * max(aw, bw) + 1:
            continue
        if len(prev.words) == 1 and na == len(end) or len(ln.words) == 1 and nb == len(start):
            continue  # a line of nothing else: a stroke of a drawing, dirt
        if 2 * max(ah, bh) <= min(aw, bw):
            if min(ink(a, end[-na:]).mean(axis=1).max(), ink(b, start[:nb]).mean(axis=1).max()) < 0.92:
                continue
        else:
            alone = na == len(end) or nb == len(start)
            if not alone or min(aw, bw) < 1.3 * xh:
                continue
            pa, pb = picture(a, end[-na:]), picture(b, start[:nb])
            if not (pa.std() > 0 and pb.std() > 0 and np.corrcoef(pa, pb)[0, 1] > 0.75):
                continue
        ln.words[0].repeated = nb


def _specks_beside_text(out: list[RegionLayout]) -> None:
    """Drop dirt in the margin that was read as the first or last word of a
    line (in place): marks smaller than a third of a small letter, apart from
    the words, outside the edge at which the block's lines start (end). Dots of a
    dotted row stay."""
    for r in out:
        if r.kind not in ("text", "footnote") or len(r.lines) < 4:
            continue

        def small(g, ln):
            return 3 * max(g.box[2] - g.box[0], g.box[3] - g.box[1]) < ln.x_height

        def clean(ln):
            # (a dot beside another one belongs to a dotted row)
            ws, n = ln.words, len(ln.words)
            if n < 2:
                return 0, n
            first = all(small(g, ln) for g in ws[0].glyphs) and not small(ws[1].glyphs[0], ln)
            last = all(small(g, ln) for g in ws[-1].glyphs) and not small(ws[-2].glyphs[-1], ln)
            return (1, n) if first and n == 2 else (int(first), n - int(last))

        ends = [clean(ln) for ln in r.lines]
        left = float(np.percentile([ln.words[a].box[0] for ln, (a, _) in zip(r.lines, ends)], 25))
        right = float(np.percentile([ln.words[b - 1].box[2] for ln, (_, b) in zip(r.lines, ends)], 75))
        for n, (ln, (a, b)) in enumerate(zip(r.lines, ends)):
            words = [w for k, w in enumerate(ln.words) if a <= k < b
                     or k < a and w.box[2] > left or k >= b and w.box[0] < right]
            if len(words) < len(ln.words):
                r.lines[n] = replace(ln, box=_union([w.box for w in words]), words=words)


def _specks_before_lines(out: list[RegionLayout]) -> None:
    """Drop dirt before the first letter of a line (in place): the line would
    seem to start there, as a new paragraph.

    Nothing smaller than a third of a small letter is printed before the
    first letter, but the dots of an ellipsis (another one follows) and marks
    over the letter itself; before a dash or a fraction it can be a piece of
    their bar. (Behind the last word such a mark can be the full stop after a
    bracket with an exponent: there it stays.)"""
    for r in out:
        if not r.is_text:
            continue
        for n, ln in enumerate(r.lines):
            row = [g for w in ln.words[:2] for g in w.glyphs][:2]
            if len(row) < 2:
                continue
            (a, b), xh = (g.box for g in row), ln.x_height
            if 3 * max(a[2] - a[0], a[3] - a[1]) >= xh or a[2] >= b[0]:
                continue
            if not xh / 3 <= b[3] - b[1] <= 2.5 * xh:
                continue
            w = ln.words[0]
            rest = w.glyphs[1:]
            words = ([replace(w, box=_union([g.box for g in rest]), glyphs=rest)] if rest else []) + list(ln.words[1:])
            r.lines[n] = replace(ln, box=_union([w.box for w in words]), words=words)


def _specks_after_hyphens(out: list[RegionLayout]) -> None:
    """Drop specks behind a hyphen at the end of a line (in place): with a
    speck of dirt after it the word would not go on in the next line. A speck
    is smaller than the hyphen is wide."""
    from page_segmentation.reflow import ends_with_hyphen

    # a hyphen printed in two pieces is one mark
    for ln in (ln for r in out if r.is_text for ln in r.lines):
        w, xh = ln.words[-1], ln.x_height
        if len(w.glyphs) < 3:
            continue
        a, b = w.glyphs[-2:]
        flat = all(g.box[3] - g.box[1] <= xh / 2 for g in (a, b))
        if flat and 0 <= b.box[0] - a.box[2] <= xh / 4 and abs(a.box[1] + a.box[3] - b.box[1] - b.box[3]) <= xh / 2:
            one = Glyph(_union([a.box, b.box]), [*a.components, *b.components])
            whole = replace(w, glyphs=[*w.glyphs[:-2], one])
            if ends_with_hyphen(replace(ln, words=[*ln.words[:-1], whole])):
                w.glyphs = whole.glyphs

    for r in out:
        if not r.is_text:
            continue
        for n, ln in enumerate(r.lines[:-1]):
            row = [(k, g) for k, w in enumerate(ln.words) for g in w.glyphs]
            for m in (1, 2):
                if len(row) < m + 2 or len(ln.words[row[-m - 1][0]].glyphs) < 2:
                    break
                k, hyphen = row[-m - 1]
                size = hyphen.box[2] - hyphen.box[0]
                # (the second stroke of "=" lies under the first, not behind it)
                if any(max(g.box[2] - g.box[0], g.box[3] - g.box[1]) >= size
                       or 2 * g.box[0] < hyphen.box[0] + hyphen.box[2] for _, g in row[-m:]):
                    break
                w = ln.words[k]
                keep = w.glyphs[:next(i for i, g in enumerate(w.glyphs) if g is hyphen) + 1]
                words = list(ln.words[:k]) + [replace(w, box=_union([g.box for g in keep]), glyphs=keep)]
                cut = replace(ln, box=_union([v.box for v in words]), words=words)
                if ends_with_hyphen(cut):
                    r.lines[n] = cut
                    break


def _touching_lines(out: list[RegionLayout], labels: np.ndarray) -> list[tuple[int, int]]:
    """Ink pieces made of two letters, one of each of two neighbouring lines
    (the tail of a "p" on the letter below): (component, row to cut at).

    The piece covers the letter bodies of both lines, stands beside other
    letters in both, and is thin between them: a stroke, no wider than half
    a letter, at the thinnest row between the upper line's baseline and the
    lower line's letters. Brackets over two lines are one sign.
    An exponent touched by the tail above it is parted too.
    """
    from page_segmentation.formulas import _bracket

    lines = [ln for r in out if r.is_text for ln in r.lines]
    pitches = [r.line_pitch for r in out if r.is_text for ln in r.lines]
    boxes = np.array([ln.box for ln in lines]).reshape(-1, 4)
    glyphs = [np.array([g.box for w in ln.words for g in w.glyphs]) for ln in lines]
    cuts = []
    for k, ln in enumerate(lines):
        xh = ln.x_height
        for w in ln.words:
            for g in w.glyphs:
                x0, y0, x1, y1 = (int(v) for v in g.box)
                if y1 - y0 < 2 * xh or x1 - x0 > 3 * xh:
                    continue
                cx = (x0 + x1) / 2
                near = np.nonzero((boxes[:, 1] < y1) & (boxes[:, 3] > y0)
                                  & (boxes[:, 0] <= x1 + 2 * xh) & (boxes[:, 2] >= x0 - 2 * xh))[0]
                for j in near:
                    other = lines[j]
                    if j == k or not xh / 1.5 <= other.x_height <= 1.5 * xh:
                        continue
                    up, low = sorted((ln, other), key=lambda q: q.baseline_at(cx))
                    foot, top = up.baseline_at(cx), low.baseline_at(cx) - low.x_height
                    # both letter bodies lie in the piece, or one and an exponent
                    # (index) of the other line
                    whole = y0 <= foot - 0.8 * up.x_height, y1 >= top + 0.8 * low.x_height
                    if not (foot < top and any(whole) and y0 < foot and y1 > top):
                        continue
                    # it is no taller than letters are (an integral), and the
                    # lines are a line spacing apart (a limit is nearer)
                    if y0 < foot - 2 * up.x_height or abs(
                            low.baseline_at(cx) - foot - pitches[k]) > pitches[k] / 4:
                        continue

                    def beside(line):
                        b = glyphs[line]
                        tall = (b[:, 3] - b[:, 1] >= lines[line].x_height / 1.5) & (b[:, 3] - b[:, 1] < 2 * xh)
                        gap = np.maximum(b[:, 0] - x1, x0 - b[:, 2])
                        return bool((tall & (gap <= 1.5 * xh)).any())

                    if not (beside(k) and beside(j)):
                        continue
                    for c in g.components:
                        crop = labels[y0:y1, x0:x1] == c + 1
                        if crop.any(axis=1).sum() < y1 - y0 - xh / 2 or _bracket(crop, xh):
                            continue
                        rows = np.arange(int(np.ceil(foot)), int(top) + 1)
                        ink = crop[rows - y0].sum(axis=1)
                        if ink.min() > xh / 2:
                            continue
                        # an exponent is no whole letter: it only touches, far
                        # thinner than the strokes of the two signs
                        if not all(whole) and 2 * ink.min() >= np.percentile(crop.sum(axis=1), 10):
                            continue
                        # the thinnest rows: cut in their middle
                        thin = rows[ink == ink.min()]
                        cuts.append((c, int(thin[len(thin) // 2])))
                    break
    return cuts


def analyze_page(gray: np.ndarray, regions: list[Region],
                 second_pass: bool = False, cut: bool = False) -> tuple[PageLayout, np.ndarray]:
    """Build the :class:`PageLayout` of a (straightened) page.

    Returns ``(layout, labels)``; ``labels`` is the ``int32`` connected-
    component label map of the page ink (0 = background, component id
    ``c`` has label ``c + 1``). When drawings turn up in the text regions
    the page is analysed once more with them as pictures (`second_pass`),
    and so it is after letters of two lines that touch were parted (`cut`).
    """
    found = list(regions)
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
    from page_segmentation.layout import FURNITURE_KINDS
    from page_segmentation.reflow import GRAPHIC_KINDS

    # body text measures the page (a page number alone is too few letters)
    in_text = np.array([owner[i] >= 0 and regions[owner[i]].is_text
                        and regions[owner[i]].kind not in FURNITURE_KINDS for i in range(len(boxes))])
    basis = np.nonzero(in_text)[0] if in_text.any() else np.arange(len(boxes))
    pm = _measure(basis, boxes, labels, owner[basis])
    if pm is None:
        return PageLayout(w, h, []), labels
    pm = _page_pitch_from_regions(pm, regions, owner, boxes, labels)
    regions, owner = _release_oversized(regions, owner, boxes, pm, (w, h))
    owner = _give_overlap_to_pictures(regions, owner, boxes, pm)
    owner = _accents_to_their_letters(regions, owner, labels, boxes, pm)
    if second_pass:
        owner = _rows_back_to_text(regions, owner, labels, boxes, pm)

    # Recovery catches text next to text the detector found (a missed
    # footnote, a lone word between two boxes). On a page where it found
    # no text at all (a blank or picture page) there is nothing to
    # complete: Otsu would turn paper texture into "letters".
    has_text = any(r.is_text and r.kind not in FURNITURE_KINDS for r in regions)
    in_lines = []
    if not has_text and any(not r.is_text and r.kind not in GRAPHIC_KINDS for r in regions):
        # a page of one large formula or diagram: its rows go on past its box too
        owner = _grow_along_rows(regions, owner, boxes, pm)
    if has_text:
        owner = _grow_along_rows(regions, owner, boxes, pm)
        # pieces inside a formula/table box belong to it (a numerator
        # stacked above the formula's row is not reached by row growing)
        free = np.nonzero(owner < 0)[0]
        if len(free):
            fcx = (boxes[free, 0] + boxes[free, 2]) / 2.0
            fcy = (boxes[free, 1] + boxes[free, 3]) / 2.0
            for k, r in enumerate(regions):
                if r.is_text or r.kind in ("image", "chart", "seal", "header_image", "footer_image"):
                    continue
                mine = np.nonzero(owner == k)[0]
                bx = _union(boxes[mine]) if len(mine) else r.box
                bx = _union([bx, r.box])
                inside = (fcx >= bx[0]) & (fcx <= bx[2]) & (fcy >= bx[1]) & (fcy <= bx[3]) & (owner[free] < 0)
                owner[free[inside]] = k
    extent = None
    if has_text:
        tx = [r.box for r in regions if r.is_text]
        extent = (min(b[0] for b in tx), max(b[2] for b in tx))
    if has_text:
        regions, owner, in_lines = _recover_missed_pictures(regions, owner, boxes, pm, extent, (w, h))
    pics = [r.box for r in regions if r.kind in GRAPHIC_KINDS]
    displays = [r.box for r in regions if r.kind == "formula"]
    extra, extra_members = (_recover_missed_text(labels, boxes, owner, pm, extent, pics, displays)
                            if has_text else ([], []))
    if not has_text:
        # The detector found no text: accept only recovered blocks that are
        # plainly text, rows of several words (two rows at least), which
        # paper texture and hatching never form (a contents page the
        # detector took for a picture page).
        extra, extra_members = _recover_missed_text(labels, boxes, owner, pm, (0, w))
        sure = []
        for r, ids in zip(extra, extra_members):
            b = boxes[ids]
            cy = np.sort((b[:, 1] + b[:, 3]) / 2.0)
            rows = 1 + int((np.diff(cy) > pm.char_h).sum()) if len(cy) else 0
            # (one long row is enough: the caption on a page of figures)
            long = len(b) and 2 * (b[:, 2].max() - b[:, 0].min()) >= w
            if (rows >= 2 or long) and _multiword_rows(b, pm):
                sure.append((r, ids))
        extra = [r for r, _ in sure]
        extra_members = [ids for _, ids in sure]
    for r, ids in zip(extra, extra_members):
        owner[ids] = len(regions)
        regions.append(r)
    for ids, a, b in in_lines:  # fractions of recovered lines, which they had cut in two
        left, right = owner[a], owner[b]
        if left < 0 or right < 0 or not (regions[left].is_text and regions[right].is_text):
            continue
        if left != right and regions[right].score == 0.0:
            owner[owner == right] = left
            regions[left] = replace(regions[left], box=_union([regions[left].box, regions[right].box]))
        owner[ids] = left
    if extra and second_pass:  # rows found only now
        owner = _rows_back_to_text(regions, owner, labels, boxes, pm)
    if not regions:  # a blank page: only specks
        return PageLayout(w, h, []), labels
    regions, owner = _split_at_gutters(regions, owner, boxes, pm)
    regions, owner = _merge_regions_sharing_lines(regions, owner, labels, boxes, pm)
    regions, owner = _absorb_inline_blocks(regions, owner, labels, boxes, pm)
    owner = _formula_lines_to_text(regions, owner, boxes, pm)
    owner = _formulas_inside_lines(regions, owner, boxes, pm)
    keep = [i for i in range(len(regions)) if (owner == i).any()]
    if len(keep) < len(regions):
        remap = np.full(len(regions), -1, dtype=np.int64)
        remap[keep] = np.arange(len(keep))
        owner = np.where(owner >= 0, remap[np.maximum(owner, 0)], -1)
        regions = [regions[i] for i in keep]
    regions = _shrink_pictures(regions, owner, boxes, pm, (w, h))
    regions, owner = _extract_picture_captions(regions, owner, boxes, pm)
    owner = _join_fractions_across_regions(regions, owner, boxes, pm)
    page_geo = _page_geometry(labels, boxes, basis[pm.is_char(hs[basis])], pm)

    staged = []  # (region, [(glyphs, gb, is_char, base, xh, gaps)], geo)
    geo_fence: dict[int, tuple[float, float]] = {}
    all_rel = []
    built = []  # (region, comp_ids, metrics, line components, geometry)
    dropped: list[int] = []  # ink too tall for the text region that owns it
    for ri, r in enumerate(regions):
        comp_ids = np.nonzero(owner == ri)[0]
        if r.kind in ("image", "chart") and len(comp_ids) and pm.pitch > 0:
            # a picture box holding one line of letters is a text line (a
            # caption the detector took for a picture)
            cb = _union(boxes[comp_ids])
            if cb[3] - cb[1] <= pm.pitch and 2 * int(pm.is_char(hs[comp_ids]).sum()) > len(comp_ids):
                r = Region(r.box, "text", r.score)
                regions[ri] = r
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
        # Marks under half the typical letter height do not vote: the dots of
        # a contents line outnumber its letters.
        sized = comp_ids[hs[comp_ids] >= pm.char_h / 2]
        if len(sized) == 0:
            sized = comp_ids
        if 2 * int(pm.is_char(hs[sized]).sum()) < len(sized):
            own = _measure(comp_ids, boxes, labels)
            if own is not None and np.isfinite(own.letter_gap) and own.char_lo > 0:
                rm = own
        # frames and blots span more than one line (a one-line region,
        # e.g. a decorative title, has no pitch and nothing is removed)
        one_line = False
        if rm.pitch > 0:
            # spanning two lines = taller than a pitch plus a letter (tall
            # letters and brackets, ascender to descender, stay)
            tall = hs[comp_ids] > rm.pitch + rm.char_hi
            if r.kind in ("doc_title", "paragraph_title"):
                initials = _title_initials(boxes[comp_ids], tall, rm)
                one_line = bool(initials.any())
                tall &= ~initials
            dropped.extend(int(c) for c in comp_ids[tall])
            comp_ids = comp_ids[~tall]
        if len(comp_ids) == 0:
            continue
        line_comps, geo = _region_lines(comp_ids, boxes, labels, rm, page_geo, rm is pm)
        if one_line and len(line_comps) > 1:  # the initials would make a line of their own
            line_comps = [np.concatenate([np.asarray(c) for c in line_comps])]
        built.append((r, comp_ids, rm, line_comps, geo))

    if not second_pass:
        missed = _missed_drawings(dropped, boxes, labels, pm)
        if missed:
            return analyze_page(gray, found + missed, second_pass=True, cut=cut)
    _rescue_marks(built, owner, boxes, hs, pm)
    _attach_dashes(built, regions, owner, boxes, hs, pm)
    limits = _limit_lines(built, boxes, hs, pm, _loose_rows(built, owner, boxes, hs, pm))
    _attach_brackets(built, regions, owner, boxes, hs, labels, pm)
    _attach_tall_signs(built, dropped, boxes, hs, pm)
    limits |= _attach_limits(built, owner, boxes, hs, pm)

    for r, comp_ids, rm, line_comps, geo in built:
        lines_tmp = []
        for comps in line_comps:
            glyphs = _line_glyphs(comps, boxes, geo.accent_limit, geo.diacritic_limit, rm.char_lo)
            is_char = np.array([(hs[g.components] >= rm.char_lo).any() for g in glyphs])
            glyphs = _drop_floating_marks(glyphs, is_char, geo.accent_limit, rm.char_lo, limits)
            gb = np.array([g.box for g in glyphs])
            is_char = np.array([(hs[g.components] >= rm.char_lo).any() for g in glyphs])
            # baseline and x-height from the letters' own bodies: a
            # diacritic stacked on a letter (the breve of "й") would make it
            # look like a letter with an ascender
            core = np.array([_union(boxes[[c for c in g.components if hs[c] >= rm.char_lo]])
                             if ch else g.box for g, ch in zip(glyphs, is_char)])
            base = _fit_baseline(core, is_char)
            # a line of letters has an x-height of a letter at least (a line
            # mixed with formula pieces can fool the estimate)
            # marks under half the typical letter height are no letters (the
            # dots of a contents line can outnumber its letters)
            tall = is_char & (core[:, 3] - core[:, 1] >= rm.char_h / 2)
            xh = max(_x_height(core, tall if tall.any() else is_char, base),
                     rm.char_lo if is_char.any() else 1.0, 1.0)
            gaps = _clear_gaps(gb)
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
            if r.kind in ("image", "chart", "seal"):
                box = r.box  # already the picture's own ink (_shrink_pictures)
            out.append(RegionLayout(box, r.kind, r.score, False))
            continue
        fence, _char_lo = geo_fence[id(lines_tmp)]

        def make_line(glyphs, gb, base, xh, gaps):
            words, word_gaps = split_words(glyphs, gaps, rel * xh)
            words, word_gaps = _join_numbers(words, word_gaps, spaced_fence, base, xh)
            words = _join_punctuation(_join_letter_spaced(words, word_gaps, spaced_fence, xh), base, xh, boxes, labels)
            wl = [Word(_union([g.box for g in ws]), ws) for ws in words]
            if len(words) == 1 and base[0] != 0.0:
                # one word cannot define a baseline direction (letter shapes
                # vary more than any tilt): level, at its baseline height
                cx = (gb[:, 0] + gb[:, 2]) / 2.0
                base = (0.0, float(np.median(base[0] * cx + base[1])))
            return Line(_union([g.box for ws in words for g in ws]), base, xh, wl)

        kept, detached = _inside_column(lines_tmp, fence, pm)
        lines = [make_line(*t) for t in kept]
        for t in detached:
            ln = make_line(*t)
            out.append(RegionLayout(ln.box, "text", r.score, True, [ln], geo.pitch))
        if not lines:
            continue
        cxr = (r.box[0] + r.box[2]) / 2

        def height_at(ln):
            # a baseline holds within its own line only: that of a short line
            # ("далее." and a footnote mark) can be steep
            return ln.baseline_at(min(max(cxr, ln.box[0]), ln.box[2]))

        lines.sort(key=height_at)
        rbox = _union([ln.box for ln in lines])
        bl = [height_at(ln) for ln in lines]
        pitch = float(np.median(np.diff(bl))) if len(bl) >= 2 else geo.pitch
        out.append(RegionLayout(rbox, r.kind, r.score, True, lines, pitch))

    if not cut:  # once: letters of two lines that touch are parted, then the page is read again
        touching = _touching_lines(out, labels)
        if touching:
            gray = gray.copy()
            for c, y in touching:
                gray[y][labels[y] == c + 1] = 255
            return analyze_page(gray, found, cut=True)
    _furniture_to_text(out, h)
    _text_to_furniture(out)
    _text_to_footnotes(out)
    _split_framed_lines(out, pm)
    _verify_captions(out, pm)
    _infer_captions(out, pm)
    _extend_captions(out, pm)
    _merge_nested_text(out)  # after captions: a caption inside a box stays one
    _infer_display_lines(out, pm)
    _split_verse_runs(out, pm)
    _unite_blocks(out, pm)
    _contents_entries(out, spaced_fence)
    _specks_beside_text(out)
    _specks_before_lines(out)
    _specks_after_hyphens(out)
    _adopt_small_ink(out, boxes, pm)  # (before a cut makes new components)
    _part_touching_hyphens(out, labels)
    if any(r.kind == "formula" for r in out):
        from page_segmentation.formulas import formula_rows

        words = [c + 1 for r in out for ln in r.lines for wd in ln.words for g in wd.glyphs for c in g.components]
        for r in out:
            if r.kind == "formula" and not r.is_text:
                x0, y0, x1, y1 = (int(v) for v in r.box)
                crop = labels[y0:y1, x0:x1]
                own = np.where(np.isin(crop, words), 0, crop)
                r.rows = [_moved(row, x0, y0) for row in formula_rows(own, (0, 0, x1 - x0, y1 - y0), pm.char_h)]
    _split_around_formulas(out)
    order = _order_with_captions(out)
    out = [out[i] for i in order]
    _repeated_signs(out, labels)
    return PageLayout(w, h, out), labels

"""Reflow a segmented page for a new page width and zoom.

Words are moved as images: each word keeps its original pixels (only the
ink of its own glyph components, so no pieces of neighbouring lines),
is scaled by ``zoom`` and placed on new lines with a greedy line breaker.
Text regions are split into paragraphs (first-line indent or a short
previous line). A word the book broke at a line end is put together again
without its hyphen, or broken at the same place with the hyphen when it
does not fit on the new line. Non-text regions (pictures, tables, formulas) are copied
as blocks, scaled down if wider than the page. Running headers, footers
and page numbers are skipped unless ``include_furniture`` is set.

Coordinates of the result are pixels of the output page of width
``width``; :func:`render` draws it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from page_segmentation.layout import FURNITURE_KINDS
from page_segmentation.formulas import break_row
from page_segmentation.textlayout import Glyph, Line, PageLayout, RegionLayout, Word

__all__ = ["Placement", "ReflowResult", "reflow", "render", "paragraphs", "starts_paragraph"]


@dataclass(frozen=True)
class Placement:
    region: int       # index into layout.regions
    line: int         # source line index, -1 for a block
    word: int         # source word index, -1 for a block
    src: tuple[int, int, int, int]   # source box (x0, y0, x1, y1), page pixels
    dst: tuple[int, int, int, int]   # destination box (x0, y0, x1, y1), output pixels
    hyphen_dropped: bool = False     # the word's last glyph, a line-end hyphen, is left out
    glyphs: tuple[int, int] | None = None  # only these glyphs of the word (a word broken at a syllable)
    hyphen_added: bool = False       # a hyphen after a word broken at a syllable: a copy of a printed one,
    #                                  or one to draw (word -1) on a page without any


@dataclass(frozen=True)
class ReflowResult:
    width: int
    height: int
    placements: list[Placement]


def _own_pitch(region: RegionLayout) -> float:
    """Line pitch of a region with two or more lines: as measured, but at most
    the usual distance of its lines (the region may have been cut out of a
    larger box, and the pitch measured there)."""
    base = [ln.baseline_at((ln.box[0] + ln.box[2]) / 2) for ln in region.lines]
    steps = [b - a for a, b in zip(base, base[1:]) if b > a]
    return min(region.line_pitch, float(np.median(steps))) if steps else region.line_pitch


def _page_pitch(layout: PageLayout) -> float:
    """Median measured line pitch of the page (regions with two or more
    lines); without any, the median line height (lines set solid)."""
    pitches = [_own_pitch(r) for r in layout.regions if r.is_text and r.line_pitch > 0 and len(r.lines) >= 2]
    if pitches:
        return float(np.median(pitches))
    hs = [ln.box[3] - ln.box[1] for r in layout.regions for ln in r.lines]
    return float(np.median(hs)) if hs else 1.0


def _region_pitch(region: RegionLayout, page_pitch: float, page_xh: float) -> float:
    """Line pitch of a region. One line has none of its own: what was measured
    there is the distance to something it was once boxed with (a heading far
    above it), so it is at most the page's, scaled up for larger print."""
    if region.line_pitch <= 0:
        return page_pitch
    if len(region.lines) > 1:
        return _own_pitch(region)
    return min(region.line_pitch, page_pitch * max(1.0, region.lines[0].x_height / page_xh))


def _word_gaps(lines) -> list[int]:
    return [b.box[0] - a.box[2] for ln in lines for a, b in zip(ln.words, ln.words[1:])
            if b.box[0] > a.box[2] and not b.flush_right]


def _word_space(region: RegionLayout, page_space: float) -> float:
    """Natural word space of a region: the median gap between its words
    (justified lines stretch some spaces, the median is robust to that);
    the page's when the region has no gaps (one-word lines)."""
    gaps = _word_gaps(region.lines)
    return float(np.median(gaps)) if gaps else page_space


def _others_left(layout: PageLayout, ri: int) -> float | None:
    """Typical line start (lower-half median) of the other body regions
    overlapping region `ri` horizontally, or None."""
    a = layout.regions[ri].box
    st = [ln.box[0] for k, r in enumerate(layout.regions)
          if k != ri and _region_class(r) == "body" and min(a[2], r.box[2]) > max(a[0], r.box[0])
          for ln in r.lines]
    if not st:
        return None
    v = np.asarray(st, dtype=np.float64)
    return float(np.median(v[v <= np.median(v)]))


def _page_indent(layout: PageLayout) -> float:
    """The page's paragraph indent: median of first-line indents of body
    regions (first line start right of the region's typical start by more
    than a word space: less is a tilt of the page or a letter's shape)."""
    ind = []
    for r in layout.regions:
        if _region_class(r) != "body" or len(r.lines) < 2:
            continue
        v = np.asarray([ln.box[0] for ln in r.lines], dtype=np.float64)
        d = r.lines[0].box[0] - float(np.median(v[v <= np.median(v)]))
        if d > _word_space(r, 0.0):
            ind.append(d)
    return float(np.median(ind)) if ind else 0.0


def _at_page_indent(layout: PageLayout, ri: int, left: float, tol: float) -> bool:
    """Is `left` the place where the page's paragraphs start?"""
    others = _others_left(layout, ri)
    return others is not None and abs((left - others) - _page_indent(layout)) <= tol


def _flush_is_indent(layout: PageLayout, ri: int, left: float, tol: float) -> bool:
    """Do lines starting flush at `left` start at the page's paragraph
    indent (dialogue lines, each its own paragraph) rather than at the edge
    of a narrow column of their own (a quotation set in as far as that)?

    A line of dialogue follows one that ended early: after a full line the
    text would have gone on at the column's edge. A line of dialogue can be
    full by chance, so one full line tells a quotation only when the block
    is also set apart from the text around it."""
    if not _at_page_indent(layout, ri, left, tol):
        return False
    lines = layout.regions[ri].lines
    right = _column_right(layout, ri, None)
    full = [prev.box[2] + tol + ln.words[0].box[2] - ln.words[0].box[0] > right
            for prev, ln in zip(lines, lines[1:]) if abs(ln.box[0] - left) <= tol]
    if 2 * sum(full) <= len(full):
        return True
    return not (all(full) and len(full) > 2 or _set_apart(layout, ri))


def _apart(ln: Line, prev: Line, pitch: float) -> bool:
    """Is there room for another line between `prev` and `ln` (the space
    around a heading, or above the page number)? Nearer two line pitches
    than one; a tall fraction in one of the lines also moves them apart,
    there only the white space counts."""
    if max(ln.box[3] - ln.box[1], prev.box[3] - prev.box[1]) > pitch:
        return 0 < pitch < ln.box[1] - prev.box[3]
    return (ln.box[1] + ln.box[3]) - (prev.box[1] + prev.box[3]) > 3 * pitch


def _set_apart(layout: PageLayout, ri: int) -> bool:
    """Does region `ri` stand apart from the text above and below it?"""
    a, own = layout.regions[ri].box, layout.regions[ri].lines
    others = [ln for k, r in enumerate(layout.regions)
              if k != ri and _region_class(r) == "body" and min(a[2], r.box[2]) > max(a[0], r.box[0])
              for ln in r.lines]
    above = [ln for ln in others if ln.box[1] < own[0].box[1]]
    below = [ln for ln in others if ln.box[3] > own[-1].box[3]]
    pitch = _page_pitch(layout)
    return bool(above or below) and all(_apart(own[0], ln, pitch) for ln in above) and all(
        _apart(ln, own[-1], pitch) for ln in below)


def _column_left(layout: PageLayout, ri: int) -> float:
    """Left edge of the text column of region `ri`: the typical start of
    the lines of body regions overlapping it horizontally (lower-half
    median of line starts: indented first lines do not move it)."""
    region = layout.regions[ri]
    a = region.box
    starts = [ln.box[0] for ln in region.lines]
    # a block whose lines (after the first) start flush at one position is
    # its own column, e.g. text set narrow beside a picture
    if len(starts) >= 3:
        gaps = _word_gaps(region.lines)
        tol = float(np.median(gaps)) if gaps else 0.0
        # the most common start (a full-width line at the block's end must
        # not set the edge of a narrow column)
        rest = starts[1:]
        counts = [sum(1 for v in rest if abs(v - u) <= tol) for u in rest]
        left = rest[int(np.argmax(counts))]
        flush = max(counts)
        if 2 * flush > len(rest) and not _flush_is_indent(layout, ri, left, tol):
            return float(min(v for v in rest if abs(v - left) <= tol))
    for k, r in enumerate(layout.regions):
        if k != ri and _region_class(r) == "body" and min(a[2], r.box[2]) > max(a[0], r.box[0]):
            starts.extend(ln.box[0] for ln in r.lines)
    st = np.asarray(starts, dtype=np.float64)
    return float(np.median(st[st <= np.median(st)]))


def _column_right(layout: PageLayout, ri: int, rj: int | None) -> float:
    """Right edge of the text column of region `ri`: its own right edge
    when its lines are justified to it (a narrow block beside a picture),
    otherwise the farthest line end of any body text region overlapping it
    (a small region of short dialogue lines does not define a column)."""
    region = layout.regions[ri]
    a = region.box
    own = [ln.box[2] for ln in region.lines]
    right = max(own)
    # a justified block (most lines but the last end flush at its right
    # edge) is its own column, e.g. text set narrow beside a picture
    if len(own) >= 3:
        gaps = _word_gaps(region.lines)
        tol = float(np.median(gaps)) if gaps else 0.0
        flush = sum(1 for e in own[:-1] if right - e <= tol)
        if 2 * flush > len(own) - 1:
            return right
    ends = list(own)
    for k, r in enumerate(layout.regions):
        if k == ri or _region_class(r) != "body":
            continue
        if min(a[2], r.box[2]) > max(a[0], r.box[0]):
            ends.extend(ln.box[2] for ln in r.lines)
    return max(ends)


def starts_paragraph(line: Line, prev: Line | None, column_right: float, space: float,
                     line_left: float | None = None, prev_left: float | None = None,
                     same_block: bool = False) -> bool:
    """Does `line` start a new paragraph after `prev` (previous line in
    reading order)?

    Yes when there is no previous line, when `line` is indented relative
    to `prev` or to its column's left edge `line_left` by more than a word
    space, or when `prev` ended early: the
    first word of `line` would have fitted after it (a typesetter would
    have put it there unless the paragraph ended).
    """
    if prev is None:
        return True
    # indents are measured from each line's own left edge of free space
    # (a picture on the left moves it); `column_right` is the right edge
    # of free space after `prev` (a picture on the right moves it)
    shift = (line_left - prev_left) if line_left is not None and prev_left is not None else 0.0
    # (a line at the edge of its own block is not indented, wherever ink in
    # the margin makes the previous line start)
    at_edge = same_block and line_left is not None and line.box[0] - line_left <= space
    if line.box[0] - prev.box[0] - shift > space and not at_edge:
        return True
    # indented from its own column edge: a paragraph start even when the
    # previous line was indented too (consecutive dialogue lines)
    if line_left is not None and line.box[0] - line_left > space:
        return True
    first = line.words[0].box
    return prev.box[2] + space + (first[2] - first[0]) <= column_right


def paragraphs(region: RegionLayout, page_space: float | None = None) -> list[list[int]]:
    """Line indices of each paragraph of one text region (see
    :func:`starts_paragraph`)."""
    if not region.lines:
        return []
    space = _word_space(region, page_space if page_space else 0.0)
    right = max(ln.box[2] for ln in region.lines)
    paras: list[list[int]] = []
    for i, ln in enumerate(region.lines):
        prev = region.lines[i - 1] if i else None
        if starts_paragraph(ln, prev, right, space):
            paras.append([i])
        else:
            paras[-1].append(i)
    return paras


def ends_with_hyphen(line: Line) -> bool:
    """Does the last word of a printed line end with a hyphen?

    A hyphen is a flat mark (wider than tall, narrower than an x-height: a
    dash is wider) after at least one other glyph of the word, with its
    middle in the middle half of the x-height (a period or comma sits on
    the baseline). In a smudged print it is hardly wider than tall, like
    many full stops and letters: then it must also float, with a quarter of
    the x-height free below it, and not be the upper dot of a colon."""
    if not line.words or len(line.words[-1].glyphs) < 2:
        return False
    x0, y0, x1, y1 = line.words[-1].glyphs[-1].box
    w, h = x1 - x0, y1 - y0
    if not (h < w < line.x_height):
        return False
    # a speck: tiny, or small and sticking to the letter, where a hyphen has its space
    letters = [g.box[2] for g in line.words[-1].glyphs[:-1] if g.box[3] - g.box[1] > 0.6 * line.x_height]
    if w < 0.2 * line.x_height or letters and x1 - max(letters) < 0.36 * line.x_height:
        return False
    b = line.words[-1].glyphs[-2].box
    if 2 * h > w and max(b[2] - b[0], b[3] - b[1]) <= 1.5 * h and abs(b[1] + b[3] - y0 - y1) <= h:
        return False  # the dots of an ellipsis
    base = line.baseline_at((x0 + x1) / 2)
    height = (base - (y0 + y1) / 2) / line.x_height
    if w > 1.5 * h and 0.25 <= height < 0.9:  # (a worn letter can stand high; an index' minus is higher)
        return True
    if not 0.25 <= height <= 0.75:
        return False
    before = line.words[-1].glyphs[-2].box
    if 2 * (min(x1, before[2]) - max(x0, before[0])) > min(w, before[2] - before[0]):
        return False
    # the letters before it show the baseline better than the line's fit
    tall = [g.box[3] for wd in line.words for g in wd.glyphs[:-1 if wd is line.words[-1] else None]
            if g.box[3] - g.box[1] >= 0.75 * line.x_height]
    if tall:
        base = min(base, float(np.median(tall[-3:])))
    return base - y1 >= line.x_height / 4


def _without_last_glyph(wd: Word) -> Word:
    gl = wd.glyphs[:-1]
    b = np.array([g.box for g in gl])
    return Word((int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max())), gl)


def _split_item(it: tuple, n: int) -> tuple[tuple, tuple]:
    """Break an item of :func:`_fill_rows` after the first `n` glyphs of its word."""
    ri, li, wi, wd, ln, hyphenated, (g0, g1) = it

    def part(gl, breaks):
        b = np.array([g.box for g in gl])
        return Word((int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max())), gl, breaks)

    head = part(wd.glyphs[:n], ())
    tail = part(wd.glyphs[n:], tuple(b - n for b in wd.breaks if b > n))
    tail.own_hyphen = wd.own_hyphen
    tail.hyphen_breaks = tuple(b - n for b in wd.hyphen_breaks if b > n)
    return ((ri, li, wi, head, ln, False, (g0, g0 + n)),
            (ri, li, wi, tail, ln, hyphenated, (g0 + n, g1)))


def _drawn_hyphen(ln: Line, ri: int, li: int) -> tuple:
    """A hyphen to draw on a page that has none printed, as an item of
    :func:`_fill_rows` (word index -1): in x-heights as wide, thick and high
    above the baseline as the hyphens of nine books (medians 0.5, 0.2, 0.52)."""
    x = ln.box[0]
    y = ln.baseline_at(x + ln.x_height / 4) - 0.52 * ln.x_height
    thick = max(1.0, 0.2 * ln.x_height)
    box = (x, int(round(y - thick / 2)), x + max(1, int(round(ln.x_height / 2))), int(round(y + thick / 2)))
    return ri, li, -1, Word(box, [Glyph(box, [])]), ln, False, (0, 1)


def _printed_hyphen(layout: PageLayout, ri: int) -> tuple | None:
    """A hyphen printed on the page, as an item of :func:`_fill_rows`: of the
    hyphens in letters of the size of region `ri` (nearest to it, if there are
    none) the most usual one: not a worn one, or one with dirt on it."""
    size = float(np.median([ln.x_height for ln in layout.regions[ri].lines]))
    found = []
    for rj, r in enumerate(layout.regions):
        for li, ln in enumerate(r.lines):
            if r.is_text and ends_with_hyphen(ln):
                wi = len(ln.words) - 1
                k = len(ln.words[wi].glyphs)
                g = ln.words[wi].glyphs[-1]
                found.append((abs(ln.x_height - size), rj != ri, (rj, li, wi, Word(g.box, [g]), ln, False, (k - 1, k))))
    if not found:
        return None
    near = max(min(f[0] for f in found), 0.1 * size)
    found = [f for f in found if f[0] <= near]
    shape = np.array([(f[2][3].box[2] - f[2][3].box[0], f[2][3].box[3] - f[2][3].box[1]) for f in found], dtype=float)
    off = np.abs(shape - np.median(shape, axis=0)).sum(axis=1)
    return min(zip(off, found), key=lambda f: (f[0], f[1][1], f[1][0]))[1][2]


def _letter_gap(lines: list[Line]) -> float:
    """Typical gap between the glyphs of a word (median, 0 without any)."""
    g = [b.box[0] - a.box[2] for ln in lines for wd in ln.words for a, b in zip(wd.glyphs, wd.glyphs[1:])]
    return max(0.0, float(np.median(g))) if g else 0.0


def _fill_rows(items: list[tuple], avail: float, start: float, space: float, joint: float,
               zoom: float, hyphen: tuple | None = None, loose: float = np.inf) -> list[list[tuple]]:
    """Break a paragraph into rows with spaces as even as possible.

    `items` are ``(region, line, word index, Word, Line, hyphenated, glyph
    range)``; the result rows hold ``(item, width, scale, glued)``, `glued`
    marking the second part of a word joined to the part before it by the
    letter gap `joint` instead of a word space.

    All breaks of the paragraph are chosen together (Knuth and Plass 1981):
    the sum of the squared extra space per word gap, in natural word spaces,
    is the least possible; the last row costs nothing. A hyphenated item
    and the next one are one word: inside a row they are joined without the
    hyphen (unless it is the word's own), at a row's end the hyphen stays.
    With a printed `hyphen` to copy, words may also be broken at their
    syllables; after a word's own hyphen they may be broken without one. A row that ends inside a word costs as much as one whose
    spaces are `loose` times the natural ones: only a looser row is worth
    a broken word.
    """
    if not items:
        return []
    # pieces between two places where a row may end: (item, first glyph, end)
    pieces: list[tuple[int, int, int]] = []
    for i, it in enumerate(items):
        n = len(it[3].glyphs)
        cuts = [b for b in (it[3].breaks if hyphen is not None else it[3].hyphen_breaks) if 0 < b < n]
        ends = [0, *cuts, n]
        pieces += [(i, g0, g1) for g0, g1 in zip(ends, ends[1:])]
    drops = [it[5] and i + 1 < len(items) and not it[3].own_hyphen for i, it in enumerate(items)]
    joins = [it[5] and i + 1 < len(items) for i, it in enumerate(items)]
    hyphen_w = (hyphen[3].box[2] - hyphen[3].box[0]) * zoom if hyphen is not None else 0.0
    broken_cost = (loose - 1.0) ** 2 if np.isfinite(loose) else 0.0

    def width(i, g0, g1):
        wd = items[i][3]
        if g0 == 0 and g1 == len(wd.glyphs):
            return (wd.box[2] - wd.box[0]) * zoom
        gl = wd.glyphs[g0:g1]
        return (max(g.box[2] for g in gl) - min(g.box[0] for g in gl)) * zoom

    n = len(pieces)
    best = [np.inf] * n + [0.0]  # cost of the rows from piece k on
    end = [n] * n  # the row that starts with piece k ends before this one
    for a in range(n - 1, -1, -1):
        room = avail - (start if a == 0 else 0.0)
        x, spaces = 0.0, 0  # the row's whole words, and the gap after them
        i0, g0, _ = pieces[a]
        for b in range(a, n):
            i, first, g1 = pieces[b]
            if i != i0:  # the word before is complete
                prev = items[i0][3]
                last = len(prev.glyphs) - (1 if drops[i0] and len(prev.glyphs) - g0 > 1 else 0)
                x += width(i0, g0, last) + (joint if joins[i0] else space)
                spaces += not joins[i0]
                i0, g0 = i, first
            inside = g1 < len(items[i][3].glyphs)
            w = x + width(i, g0, g1) + (joint + hyphen_w if inside and g1 not in items[i][3].hyphen_breaks else 0.0)
            left = room - w
            if left < -1e-6 and b > a:
                if x > room:
                    break
                continue  # the word's end can need less room than a part with a hyphen
            if left < -1e-6:
                cost = 1e6 + (left / space) ** 2 if space > 0 else 1e6  # a piece wider than the row
            elif b == n - 1:
                cost = 0.0
            elif spaces:
                cost = (left / (spaces * space)) ** 2 if space > 0 else left
            else:
                cost = (left / space) ** 2 if left > space else 0.0
            if inside or joins[i]:
                cost += broken_cost
            if cost + best[b + 1] < best[a]:
                best[a], end[a] = cost + best[b + 1], b + 1

    rows: list[list[tuple]] = []
    a = 0
    while a < n:
        b, row, glued = end[a], [], False
        room = avail - (start if a == 0 else 0.0)
        k = a
        while k < b:
            i, g0, g1 = pieces[k]
            while k + 1 < b and pieces[k + 1][0] == i:
                k += 1
                g1 = pieces[k][2]
            it, whole = items[i], len(items[i][3].glyphs)
            if g1 < whole:
                it = _split_item(it, g1)[0]
            if g0 > 0:
                it = _split_item(it, g0)[1]
            joined = joins[i] and g1 == whole and k + 1 < b
            dropped = joined and drops[i] and len(it[3].glyphs) > 1
            wd = _without_last_glyph(it[3]) if dropped else it[3]
            w = (wd.box[2] - wd.box[0]) * zoom
            sc = 1.0
            if not row and k + 1 == b and w > room:  # wider than the row: shrink it
                w, sc = float(room), room / w
            row.append((it[:3] + (wd, it[4], dropped) + it[6:], w, sc, glued))
            if g1 < whole and g1 not in items[i][3].hyphen_breaks:
                row.append((hyphen, hyphen_w, 1.0, True))
            glued = joined
            k += 1
        rows.append(row)
        a = b
    return rows


def _is_verse(layout: PageLayout, ri: int, space: float) -> bool:
    """A verse (or similar line-by-line) block: inset from the page's text
    column on both sides by more than a word space, with ragged lines
    (most lines do not end at the block's right edge, unlike justified
    prose) or with every line starting at the same position."""
    r = layout.regions[ri]
    if len(r.lines) < 2:
        return False
    others = [o for k, o in enumerate(layout.regions)
              if k != ri and o.is_text and o.lines and len(o.lines) >= 2
              and min(r.box[2], o.box[2]) > max(r.box[0], o.box[0])]
    if not others:
        return False
    col_left = float(np.median([min(l.box[0] for l in o.lines) for o in others]))
    col_right = float(np.median([max(l.box[2] for l in o.lines) for o in others]))
    left = min(l.box[0] for l in r.lines)
    right = max(l.box[2] for l in r.lines)
    if left - col_left <= space or col_right - right <= space:
        return False
    # every line starting at one position (no paragraph indent): verse
    # lines of nearly equal length look justified, prose has indents
    if max(l.box[0] for l in r.lines) - left <= space:
        # ... unless that position is the page's paragraph indent: lines
        # of dialogue, each its own paragraph
        return not _at_page_indent(layout, ri, left, space)
    flush = sum(1 for l in r.lines[:-1] if right - l.box[2] <= space)
    return 2 * flush <= len(r.lines) - 1


def _region_class(region: RegionLayout) -> str:
    """Flow class: paragraphs never continue across classes (a caption is
    not part of the body paragraph before it)."""
    if not (region.is_text and region.lines):
        return "block"
    if region.kind in ("figure_title", "table_title", "chart_title"):
        return "caption"
    if region.kind == "content":
        return "entry"  # one entry of a table of contents
    return "note" if region.kind in ("footnote", "aside_text") else "body"


def _column_edge(layout: PageLayout, ri: int, space: float) -> float:
    """Leftmost position at which lines of the column of region `ri` start
    repeatedly (dialogue can have more indented lines than flush ones)."""
    a = layout.regions[ri].box
    starts = sorted(ln.box[0] for r in layout.regions
                    if _region_class(r) == "body" and r.kind not in TITLE_KINDS
                    and min(a[2], r.box[2]) > max(a[0], r.box[0]) for ln in r.lines)
    return float(next((u for u, v in zip(starts, starts[1:]) if v - u <= space), starts[0] if starts else a[0]))


def _hangs(ln: Line, region: RegionLayout, space: float) -> bool:
    """Does `ln` start with a mark set left of the text ("[5]"): its second word
    starts where other lines of the region do? (Right-aligned numbers do not
    all start at the column's edge.)"""
    if len(ln.words) < 2 or ln.words[1].box[0] - ln.box[0] <= space:
        return False
    return sum(abs(l.box[0] - ln.words[1].box[0]) <= space / 2 for l in region.lines) > 1


def _hanging_entries(layout: PageLayout, page_space: float, free_right, free_left) -> bool:
    """Is the page a list with hanging indents (an index)?

    In prose most lines are full, and after a line that ended early the
    next paragraph starts indented. In an index most lines end early, and
    the line after them starts at the column's edge: there every such line
    is an entry, and an indented line continues the one above.
    A bibliography has mostly full lines: there the line after a full one is
    indented, while in prose it starts at the edge.
    `free_right` and `free_left` give the room beside pictures: a line that
    ends at a picture is full.
    """
    pairs = short = flush = inset = 0
    for ri, r in enumerate(layout.regions):
        if _region_class(r) != "body" or r.kind in TITLE_KINDS:
            continue
        right, space = _column_right(layout, ri, None), _word_space(r, page_space)
        left = _column_edge(layout, ri, space)
        for prev, ln in zip(r.lines, r.lines[1:]):
            first = ln.words[0].box
            pairs += 1
            at_edge = ln.box[0] - free_left(ln, left) <= space or _hangs(ln, r, space)
            if prev.box[2] + space + first[2] - first[0] <= free_right(prev, right):
                short += 1
                flush += at_edge
            else:
                inset += not at_edge
    # (one line of each kind proves nothing: a centred imprint of three lines)
    return 2 * flush > short and (2 * short > pairs or min(short, inset) > 1 and 2 * inset > pairs - short)


TITLE_KINDS = frozenset({"paragraph_title", "doc_title"})


def _flow(layout: PageLayout, include_furniture: bool, page_space: float):
    """Reading-order flow: ``("block", ri)`` and ``("para", cls, [(ri, li), ...])``.

    A paragraph continues into the next text region of the same class
    when that region's first line does not start a paragraph (the
    detector often cuts a paragraph into several boxes)."""
    flow = []
    prev_ri = None
    # obstacles beside body text: pictures, formulas, and captions (a
    # caption beside a column narrows it just as its picture does)
    blocks = [r.box for r in layout.regions
              if not (r.is_text and r.lines) or r.kind in ("figure_title", "table_title", "chart_title")]

    reach = _page_pitch(layout)
    all_lines = [l for r in layout.regions if r.is_text for l in r.lines]

    ends = np.array([l.box[2] for l in all_lines] or [0], dtype=np.float64)
    text_right = float(np.median(ends[ends >= np.median(ends)]))

    def displayed(prev, ln):
        """Is `prev`, a block of one line, set in the middle of the column
        whose lines start like `ln`? No sentence runs on from its end."""
        left, right = prev.box[0] - ln.box[0], text_right - prev.box[2]
        return min(left, right) > reach > 0 and abs(left - right) < min(left, right) and not ends_with_hyphen(prev)

    def near(ln, b):
        # the text wrapped around a picture often runs a line past its
        # lower edge: a line within one pitch below still counts
        # (and a line within one pitch above it: its top margin)
        return min(ln.box[3], b[3] + reach) > max(ln.box[1], b[1] - reach)

    def wrap_bottom(b):
        """Lower edge of the space beside block `b`: the wrap continues
        down while consecutive lines keep the wrapped edge (start right of
        the typical start of the lines beside it, or end left of their
        typical end); the first line crossing it ends the wrap."""
        bottom = b[3] + reach
        for side in (0, 1):
            if side == 0:  # text on the right of the block
                wrapped = [l for l in all_lines if near(l, b) and b[2] <= l.box[0]]
                edge = [l.box[0] for l in wrapped]
            else:  # text on the left
                wrapped = [l for l in all_lines if near(l, b) and l.box[2] <= b[0]]
                edge = [-l.box[2] for l in wrapped]
            if not wrapped:
                continue
            v = np.asarray(edge, dtype=np.float64)
            e = float(np.median(v[v <= np.median(v)]))
            cur = max(l.box[3] for l in wrapped)
            for l in sorted(all_lines, key=lambda l: l.box[1]):
                if (l.box[1] + l.box[3]) / 2 <= cur:
                    continue
                if l.box[1] - cur > reach:
                    break
                if (l.box[0] if side == 0 else -l.box[2]) < e - page_space:
                    break
                cur = l.box[3]
            bottom = max(bottom, cur)
        return bottom

    def wrap_top(b):
        """Upper edge of the space beside block `b`, found as in
        :func:`wrap_bottom`: the text often makes room a few lines early."""
        top = b[1] - reach
        for side in (0, 1):
            wrapped = [l for l in all_lines if min(l.box[3], b[3]) > max(l.box[1], b[1])
                       and (b[2] <= l.box[0] if side == 0 else l.box[2] <= b[0])]
            if not wrapped:
                continue
            v = np.asarray([l.box[0] if side == 0 else -l.box[2] for l in wrapped], dtype=np.float64)
            e = float(np.median(v[v <= np.median(v)]))
            cur = min(l.box[1] for l in wrapped)
            for l in sorted(all_lines, key=lambda l: -l.box[3]):
                if (l.box[1] + l.box[3]) / 2 >= cur:
                    continue
                if cur - l.box[3] > reach or abs((l.box[0] if side == 0 else -l.box[2]) - e) > page_space:
                    break
                cur = l.box[1]
            top = min(top, cur)
        return top

    wrap = {tuple(b): wrap_bottom(b) for b in blocks}
    above = {tuple(b): wrap_top(b) for b in blocks}

    def beside(ln, b):
        return min(ln.box[3], wrap[tuple(b)]) > max(ln.box[1], above[tuple(b)])

    def cuts(ln, b):
        # the box of a slanted drawing reaches into the lines beside it
        return (min(ln.box[3], b[3]) > max(ln.box[1], b[1])
                and min(ln.box[2], b[2]) > max(ln.box[0], b[0]))

    def on_right(ln, b):
        return beside(ln, b) and b[0] >= ln.box[2]

    def on_left(ln, b):
        return beside(ln, b) and b[2] <= ln.box[0]

    def cut_side(b):
        """Which side of the lines it reaches into block `b` stands on:
        1 right, -1 left, 0 neither (it lies across them)."""
        ls = [l.box for l in all_lines if cuts(l, b)]
        if not ls:
            return 0
        mid = (b[0] + b[2]) / 2
        return int(mid > np.median([l[2] for l in ls])) - int(mid < np.median([l[0] for l in ls]))

    side_of = {tuple(b): cut_side(b) for b in blocks}

    def cut_right(ln, b):
        return side_of[tuple(b)] == 1 and cuts(ln, b)

    def cut_left(ln, b):
        return side_of[tuple(b)] == -1 and cuts(ln, b)

    def free_right(ln, right):
        """right edge of free space after a line: the column edge, or, beside
        a picture/block on its right, the typical end of the lines beside it"""
        edges = []
        for b in blocks:
            for side in (on_right, cut_right):
                if side(ln, b):
                    edges.append(float(np.median([l.box[2] for l in all_lines if side(l, b)] or [b[0]])))
        return min([right] + edges)

    def free_left(ln, left):
        """left edge of free space: the column edge, or, beside a picture on
        the left, the typical start of the lines beside it (the gap between
        a picture and its text is a margin, not an indent)"""
        edges = []
        for b in blocks:
            for side in (on_left, cut_left):
                if side(ln, b):
                    st = np.asarray([l.box[0] for l in all_lines if side(l, b)] or [b[2]], dtype=np.float64)
                    edges.append(float(np.median(st[st <= np.median(st)])))
        return max([left] + edges)

    def continues(ln, prev, first, ri, li, column, space):
        """Does `ln` surely go on with the paragraph of `prev`, whose first
        line is `first`, wherever it starts?"""
        # the lines of one heading are centred
        if li > 0 and layout.regions[ri].kind in TITLE_KINDS:
            return True
        # further right in the same row (a heading set in two boxes)
        if li == 0 and ln.box[0] >= prev.box[2] and (
                2 * (min(ln.box[3], prev.box[3]) - max(ln.box[1], prev.box[1]))
                > min(ln.box[3] - ln.box[1], prev.box[3] - prev.box[1])):
            return True
        # a word goes on
        if ends_with_hyphen(prev):
            return True
        # an item's text is set beside its mark: after a full first line the
        # next one starts under its second word
        head = layout.regions[first[0]].lines[first[1]]
        return (head is prev and len(prev.words) > 1 and ln.box[0] - prev.box[0] > space
                and abs(ln.box[0] - prev.words[1].box[0]) <= space / 2
                and prev.box[2] + space + ln.words[0].box[2] - ln.words[0].box[0] > column)

    def quoted(ri, edge, right, space):
        """Lines of region `ri` that go on with a quotation set in from the
        column's `edge` inside the region: a run of lines starting at one
        place, all full but the last (see :func:`_flush_is_indent`)."""
        lines, out, i = layout.regions[ri].lines, set(), 0
        while i < len(lines):
            j = i
            while (j + 1 < len(lines) and lines[i].box[0] - free_left(lines[i], edge) > space
                   and abs(lines[j + 1].box[0] - lines[i].box[0]) <= space
                   and lines[j].box[2] + space + lines[j + 1].words[0].box[2] - lines[j + 1].words[0].box[0]
                   > free_right(lines[j], right)):
                j += 1
            alone = j > i and all(
                _apart(b, a, reach) if inside else _set_apart(layout, ri)  # at the region's own edge
                for a, b, inside in ((lines[i - 1], lines[i], i > 0),
                                     (lines[j], lines[(j + 1) % len(lines)], j + 1 < len(lines))))
            if j - i > 2 or alone:
                out.update(range(i + 1, j + 1))
            i = j + 1
        return out

    hanging = _hanging_entries(layout, page_space, free_right, free_left)
    for ri, region in enumerate(layout.regions):
        if region.kind in FURNITURE_KINDS and not include_furniture:
            continue
        cls = _region_class(region)
        if cls == "block":
            flow.append(("block", ri))
            prev_ri = None
            continue
        if cls in ("caption", "entry"):
            # one paragraph (a caption's lines are usually centred)
            flow.append(("para", cls, [(ri, li) for li in range(len(region.lines))]))
            prev_ri = None
            continue
        if cls == "body" and _is_verse(layout, ri, page_space):
            flow.append(("para", "verse", [(ri, li) for li in range(len(region.lines))]))
            prev_ri = None
            continue
        space = _word_space(region, page_space)
        # typical start of the region's lines (indented first lines and a
        # few full-width lines above a picture do not move it)
        free = [l.box[0] for l in region.lines
                if not any(beside(l, b) and b[2] <= l.box[0] for b in blocks)]
        st = np.array(free or [l.box[0] for l in region.lines], dtype=np.float64)
        region_left = float(np.median(st[st <= np.median(st)]))
        # lines all starting at the page's paragraph indent are paragraph
        # starts (dialogue), measured from the page's column edge
        if _flush_is_indent(layout, ri, region_left, space):
            region_left = _others_left(layout, ri)
        quotes = quoted(ri, region_left, _column_right(layout, ri, None), space)
        for li, ln in enumerate(region.lines):
            if li > 0:
                prev, right = region.lines[li - 1], _column_right(layout, ri, None)
                prev_region_left = region_left
            elif (prev_ri is not None and flow and flow[-1][0] == "para" and flow[-1][1] == cls
                    and (region.kind in TITLE_KINDS) == (layout.regions[prev_ri].kind in TITLE_KINDS)):
                pri, pli = flow[-1][2][-1]
                # would the word have fitted on the previous line: measured
                # in the previous line's own column
                prev, right = layout.regions[pri].lines[pli], _column_right(layout, pri, None)
                pst = np.array([l.box[0] for l in layout.regions[pri].lines
                                if not any(beside(l, b) and b[2] <= l.box[0] for b in blocks)]
                               or [l.box[0] for l in layout.regions[pri].lines], dtype=np.float64)
                prev_region_left = float(np.median(pst[pst <= np.median(pst)]))
            else:
                prev, right = None, 0.0
                prev_region_left = region_left
            column = right  # before the room beside pictures is taken off
            if prev is not None:
                right = free_right(prev, right)
            if hanging and region.kind not in TITLE_KINDS:
                # (an indented line goes on with the entry only when its first word
                # had no room on the line above: otherwise it is a sub-entry)
                width = max(l.box[2] for l in region.lines)  # not that of a title over both columns
                if (prev is None or ln.box[0] - free_left(ln, _column_edge(layout, ri, space)) <= space
                        or _hangs(ln, region, space)
                        or prev.box[2] + space + ln.words[0].box[2] - ln.words[0].box[0] <= min(right, width)
                        and not ends_with_hyphen(prev) and ln.box[1] + ln.box[3] > 2 * prev.box[3]):
                    flow.append(("para", cls, [(ri, li)]))
                else:
                    flow[-1][2].append((ri, li))
                continue
            if prev is not None and li == 0 and (_apart(ln, prev, reach) or region.kind not in TITLE_KINDS and len(
                    layout.regions[prev_ri].lines) == 1 and ln.box[1] + ln.box[3] > 2 * prev.box[3]
                    and displayed(prev, ln) or region.kind not in TITLE_KINDS and len(region.lines) == 1
                    and ln.box[1] + ln.box[3] > 2 * prev.box[3] and not ends_with_hyphen(prev)
                    # (the centred last line of a paragraph follows a full one)
                    and prev.box[2] + space + ln.words[0].box[2] - ln.words[0].box[0] <= text_right
                    and displayed(ln, prev)):
                flow.append(("para", cls, [(ri, li)]))
                continue
            # a block under another one starts further right, with no picture
            # beside it: the entries under a chapter's title
            if (prev is not None and li == 0 and 2 * sum(abs(l.box[0] - ln.box[0]) <= space for l in region.lines[1:]) > len(region.lines) - 1
                    and ln.box[1] >= prev.box[3] and not ends_with_hyphen(prev)
                    and region_left - prev_region_left > space and min(prev.box[2], ln.box[2]) > max(prev.box[0], ln.box[0])
                    and not any(beside(l, b) for l in (ln, prev) for b in blocks)):
                flow.append(("para", cls, [(ri, li)]))
                continue
            if li in quotes:
                flow[-1][2].append((ri, li))
                continue
            if prev is not None and continues(ln, prev, flow[-1][2][0], ri, li, column, space):
                flow[-1][2].append((ri, li))
                continue
            if starts_paragraph(ln, prev, right, space,
                                free_left(ln, region_left),
                                free_left(prev, prev_region_left) if prev is not None else None, li > 0):
                flow.append(("para", cls, [(ri, li)]))
            else:
                flow[-1][2].append((ri, li))
        prev_ri = ri
    return flow


MARGIN = 0.03  # on each side, as part of the width


def width_for_words(layout: PageLayout, count: float) -> float | None:
    """The width, as part of the page's, whose rows hold about `count` words of
    the page's running text (words divided at a line's end count once); None
    for a page with less than three such rows of text."""
    lines = [ln for r in layout.regions if r.is_text and r.kind == "text" for ln in r.lines if ln.words]
    words = sum(len(ln.words) - ends_with_hyphen(ln) for ln in lines)
    if words < 3 * count:
        return None
    gaps = _word_gaps(lines)
    space = float(np.median(gaps)) if gaps else 0.0
    ink = sum(w.box[2] - w.box[0] for ln in lines for w in ln.words)
    return min(1.0, (count * ink / words + (count - 1) * space) / (1 - 2 * MARGIN) / layout.width)


def reflow(layout: PageLayout, width: int, zoom: float = 1.0, margin: int | None = None,
           justify: bool = True, include_furniture: bool = False,
           max_stretch: float = 3.0, block_gap: float = 0.5,
           hyphenate_over: float = 1.5) -> ReflowResult:
    """Lay out the words of `layout` on a page `width` pixels wide at `zoom`.

    Typographic preferences, not detection thresholds: `margin` (default
    3% of the width), `justify`, `max_stretch` (a justified space may grow
    to this many natural spaces, otherwise the line stays ragged),
    `block_gap` (space around pictures and formulas, in line pitches) and
    `hyphenate_over` (words with known syllables, see ``Word.breaks``, are
    broken where a row would need spaces wider than this many natural ones).
    """
    if width <= 0 or zoom <= 0:
        raise ValueError("width and zoom must be positive")
    m = int(round(MARGIN * width)) if margin is None else int(margin)
    m = max(0, min(m, width // 4))
    avail = max(1, width - 2 * m)
    page_pitch = _page_pitch(layout)
    page_xh = float(np.median([ln.x_height for r in layout.regions if r.is_text for ln in r.lines] or [1.0]))
    all_gaps = _word_gaps([ln for r in layout.regions for ln in r.lines])
    page_space = float(np.median(all_gaps)) if all_gaps else page_pitch / 2
    placements: list[Placement] = []
    y = float(m)  # top of free space
    prev_class = None
    prev_line = None  # last source line laid out (for indents)
    y_base_prev, prev_desc = 0.0, None

    for item in _flow(layout, include_furniture, page_space):
        if item[0] == "block":
            ri = item[1]
            region = layout.regions[ri]
            if prev_class is not None:
                y += block_gap * page_pitch * zoom
            x0, y0, x1, y1 = region.box
            w, h = (x1 - x0) * zoom, (y1 - y0) * zoom
            before = placements[-1] if placements and placements[-1].word < 0 else None
            if region.kind == "formula_number" and before is not None and w <= avail:
                # beside its formula when there is room, else below it; at the edge
                w, h = max(1, int(round(w))), max(1, int(round(h)))
                dx = m + avail - w
                bx0, by0, bx1, by1 = before.dst
                room = dx - page_space * zoom - m
                k = min(1.0, room / (bx1 - bx0))
                # a centred formula makes room: it moves left, and shrinks when nobody sees it
                if bx1 > m + room and layout.regions[before.region].kind == "formula" and 1.1 * k >= 1:
                    bw, bh = int((bx1 - bx0) * k), max(1, int(round((by1 - by0) * k)))
                    bx0 = int(m + room) - bw
                    before = placements[-1] = replace(before, dst=(bx0, by0, bx0 + bw, by0 + bh))
                if before.dst[2] + page_space * zoom <= dx:
                    y = float(before.dst[3])
                    top = (before.dst[1] + before.dst[3] - h) // 2
                else:
                    top = int(y - block_gap / 2 * page_pitch * zoom)
                placements.append(Placement(ri, -1, -1, region.box, (dx, top, dx + w, top + h)))
                y = max(y, float(top + h))
                prev_class, prev_desc = "block", None
                continue
            if w > avail and region.rows:
                # break the formula; pieces that still do not fit shrink it all
                pieces = [q for row in region.rows for q in break_row(row, avail / zoom)]
                k = min(zoom, avail / max(q[2] - q[0] for q in pieces))
                # not for a gain nobody sees (a lone "y" split off)
                if len(pieces) > 1 and k > 1.1 * avail / (x1 - x0) or k == zoom:
                    for n, q in enumerate(pieces):
                        if n:
                            y += block_gap / 2 * page_pitch * zoom
                        w, h = max(1, int((q[2] - q[0]) * k)), max(1, int(round((q[3] - q[1]) * k)))
                        dx = m + (avail - w) // 2
                        placements.append(Placement(ri, -1, -1, q, (dx, int(y), dx + w, int(y) + h)))
                        y += h
                    prev_class, prev_desc = "block", None
                    continue
            if w > avail:
                h, w = h * avail / w, float(avail)
            w, h = max(1, int(round(w))), max(1, int(round(h)))
            dx = m + (avail - w) // 2
            placements.append(Placement(ri, -1, -1, region.box, (dx, int(y), dx + w, int(y) + h)))
            y += h
            prev_class, prev_desc = "block", None
            continue

        _kind, cls, refs = item
        if prev_class is not None and cls != prev_class:
            y += block_gap * page_pitch * zoom
            prev_desc = None  # start below `y`, not on the baseline rhythm
        prev_class = cls
        r0 = layout.regions[refs[0][0]]
        pitch = _region_pitch(r0, page_pitch, page_xh) * zoom
        space = _word_space(r0, page_space) * zoom
        # indent: how far the first line starts right of the column edge,
        # taken from the paragraph's second line, else the line before it
        first = r0.lines[refs[0][1]]
        # indent: how far the first line starts right of the text column's
        # left edge (the nearest line start of the body text around it)
        indent = max(0.0, (first.box[0] - _column_left(layout, refs[0][0])) * zoom)
        indent = 0.0 if cls == "entry" else min(indent, avail / 4)
        items = []
        for ri, li in refs:
            ln: Line = layout.regions[ri].lines[li]
            # the book's own line break inside a word (a verse keeps its lines)
            broken = cls != "verse" and (ri, li) != refs[-1] and ends_with_hyphen(ln)
            for wi, wd in enumerate(ln.words):
                it = (ri, li, wi, wd, ln, broken and wi == len(ln.words) - 1, (0, len(wd.glyphs)))
                if wi == 0 and wd.repeated and cls != "verse" and (ri, li) != refs[0]:
                    # a sign printed at both sides of the line break ("x =" / "= y")
                    if wd.repeated == len(wd.glyphs):
                        continue
                    it = _split_item(it, wd.repeated)[1]
                items.append(it)
        if items:  # a long first word needs the room of the indent
            fw = items[0][3].box
            indent = min(indent, max(0.0, avail - (fw[2] - fw[0]) * zoom))
        joint = _letter_gap([layout.regions[ri].lines[li] for ri, li in refs]) * zoom
        hyphen = None
        breakable = sorted((it for it in items if it[3].breaks), key=lambda it: it[4].x_height)
        if breakable:
            usual = breakable[len(breakable) // 2]  # (a heading or an inverted box may share the block)
            hyphen = _printed_hyphen(layout, refs[0][0]) or _drawn_hyphen(usual[4], *usual[:2])
        out_lines: list[list[tuple]] = []
        starts: list[float] = []
        if cls == "verse":
            # keep the line breaks; centre the block; wrap a line wider than
            # the page with a hanging indent of two word spaces
            def nat(ws):
                return sum((w[3].box[2] - w[3].box[0]) * zoom for w in ws) + space * (len(ws) - 1)
            src_lines: dict = {}
            for it in items:
                src_lines.setdefault((it[0], it[1]), []).append(it)
            widths_nat = [nat(ws) for ws in src_lines.values()]
            block_w = min(float(avail), max(widths_nat)) if widths_nat else 0.0
            left0 = (avail - block_w) / 2
            hang = 2 * space
            for ws in src_lines.values():
                row, x, first_row = [], left0, True
                for it in ws:
                    w = (it[3].box[2] - it[3].box[0]) * zoom
                    sc = 1.0
                    if w > avail - hang:
                        sc = (avail - hang) / w
                        w = float(avail - hang)
                    need = w if not row else space + w
                    if row and x + need > avail:
                        out_lines.append(row)
                        starts.append(left0 if first_row else min(left0 + hang, avail - w))
                        first_row = False
                        row, x = [], min(left0 + hang, avail - w)
                        need = w
                    row.append((it, w, sc, False))
                    x += need
                if row:
                    out_lines.append(row)
                    starts.append(left0 if first_row else min(left0 + hang, max(0.0, avail - sum(r[1] for r in row))))
            items = []
        if cls == "caption":  # no paragraph indent; centred rows
            indent = 0.0
            out_lines = _fill_rows(items, avail, 0.0, space, joint, zoom)  # centred rows need no filling
            starts = [(avail - sum(w for _, w, _, _ in row)
                       - sum(joint if g else space for _, _, _, g in row[1:])) / 2 for row in out_lines]
        elif items:
            out_lines = _fill_rows(items, avail, indent, space, joint, zoom, hyphen, hyphenate_over)
        for k, row in enumerate(out_lines):
            start = starts[k] if starts else (indent if k == 0 else 0.0)
            widths = [w for _, w, _, _ in row]
            joints = sum(1 for r in row[1:] if r[3])
            spaces = len(row) - 1 - joints
            gap = space
            last = k == len(out_lines) - 1
            if justify and not last and spaces > 0 and cls not in ("verse", "caption", "entry"):
                g = (avail - start - sum(widths) - joints * joint) / spaces
                if g <= max_stretch * space:
                    gap = g

            def bl(it):
                return it[4].baseline_at((it[3].box[0] + it[3].box[2]) / 2)

            asc = max((bl(it) - it[3].box[1]) * zoom * sc for it, _, sc, _ in row)
            desc = max((it[3].box[3] - bl(it)) * zoom * sc for it, _, sc, _ in row)
            asc, desc = max(asc, 1.0), max(desc, 0.0)
            if prev_desc is None:
                base = y + asc
            else:
                base = max(y_base_prev + pitch, y_base_prev + prev_desc + asc + 1)
            xcur = m + start
            for n, (it, w, sc, glued) in enumerate(row):
                ri, li, wi, wd, _ln, dropped, span = it
                if n:
                    xcur += joint if glued else gap
                if wd.flush_right:  # the page number of a contents entry
                    xcur = max(xcur, m + avail - w)
                top = base - (bl(it) - wd.box[1]) * zoom * sc
                h = (wd.box[3] - wd.box[1]) * zoom * sc
                dst = (int(round(xcur)), int(round(top)), int(round(xcur + w)), int(round(top + h)))
                whole = span == (0, len(_ln.words[wi].glyphs))
                src = (0, 0, 0, 0) if it is hyphen and wi < 0 else wd.box  # (a drawn hyphen)
                placements.append(Placement(ri, li, wi, src, dst, dropped, None if whole else span,
                                            it is hyphen))
                xcur += w
            y_base_prev, prev_desc = base, desc
            y = base + desc
        prev_line = layout.regions[refs[-1][0]].lines[refs[-1][1]]

    height = int(np.ceil(y + m))
    return ReflowResult(width, max(height, 1), placements)


def _word_components(layout: PageLayout, p: Placement) -> list[int]:
    wd = layout.regions[p.region].lines[p.line].words[p.word]
    glyphs = wd.glyphs if p.glyphs is None else wd.glyphs[p.glyphs[0]:p.glyphs[1]]
    if p.hyphen_dropped:
        glyphs = glyphs[:-1]
    return [c for g in glyphs for c in g.components]


GRAPHIC_KINDS = frozenset({"image", "chart", "seal", "header_image", "footer_image"})


def paper_white(gray: np.ndarray, layout: PageLayout) -> tuple[np.ndarray, np.ndarray]:
    """Two versions of the page with the paper turned white.

    Scanned paper is grey and unevenly lit, so blocks copied from it
    showed as grey boxes next to the words (which carry only their ink).

    - ``local``: the page divided by its local paper brightness: the
      median of the paper pixels (Otsu's bright side) in tiles two line
      pitches wide (larger than any letter or formula stroke), bilinearly
      interpolated. A median, not a maximum: single bright pixels and the
      white border added by straightening must not set the paper level.
      For words, formulas and tables.
    - ``glob``: the page scaled by the global paper level (the median of
      the paper pixels). For pictures, whose large dark areas a local
      estimate would wash out.
    """
    g = gray.astype(np.float32)
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper_mask = gray > t
    level = float(np.median(gray[paper_mask])) if paper_mask.any() else 255.0
    glob = np.clip(g * (255.0 / max(level, 1.0)), 0, 255).astype(np.uint8)
    if not any(r.lines for r in layout.regions):
        return glob, glob  # no text: no scale for tiles, and nothing but pictures
    h, w = gray.shape
    tile = max(2, int(round(2 * _page_pitch(layout))))
    ny, nx = -(-h // tile), -(-w // tile)
    grid = np.full((ny, nx), level, dtype=np.float32)
    for i in range(ny):
        for j in range(nx):
            blk = gray[i * tile:(i + 1) * tile, j * tile:(j + 1) * tile]
            pm = paper_mask[i * tile:(i + 1) * tile, j * tile:(j + 1) * tile]
            if pm.any():
                grid[i, j] = float(np.median(blk[pm]))
    bg = cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = np.maximum(bg, float(t) + 1.0)  # never divide by ink
    local = np.clip(g * (255.0 / bg), 0, 255).astype(np.uint8)
    return local, glob


def render(result: ReflowResult, gray: np.ndarray, labels: np.ndarray | None,
           layout: PageLayout) -> np.ndarray:
    """Draw a reflow result: a white ``uint8`` page with the moved words.

    With `labels` (from :func:`analyze_page`), a word copies only the
    ink of its own components (dilated by one pixel for anti-aliased
    edges); without it, the word's whole bounding box is copied. The
    paper is made white first (:func:`paper_white`), so blocks have no
    grey background.
    """
    out = np.full((result.height, result.width), 255, dtype=np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    local, glob = paper_white(gray, layout)
    text_labels = None
    if labels is not None:
        text_labels = np.asarray(sorted({c + 1 for r in layout.regions for ln in r.lines
                                         for w in ln.words for g in w.glyphs
                                         for c in g.components}))
    ink = None  # the page's usual ink tone, for hyphens to draw
    for p in result.placements:
        if p.hyphen_added and p.word < 0:
            if ink is None:
                dark = gray <= cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
                ink = int(np.median(local[dark])) if dark.any() else 0
            dx0, dy0, dx1, dy1 = p.dst
            out[max(0, dy0):max(dy1, dy0 + 1), max(0, dx0):max(dx1, dx0 + 1)] = ink
            continue
        x0, y0, x1, y1 = p.src
        graphic = p.word < 0 and layout.regions[p.region].kind in GRAPHIC_KINDS
        crop = (glob if graphic else local)[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        if p.word >= 0 and labels is not None:
            comps = np.asarray(_word_components(layout, p)) + 1
            mask = np.isin(labels[y0:y1, x0:x1], comps).astype(np.uint8)
            mask = cv2.dilate(mask, kernel)
            crop = np.where(mask > 0, crop, 255).astype(np.uint8)
        elif text_labels is not None and len(text_labels):
            # a block (picture, formula) keeps its whole box, background
            # included, but not the letters of text lines reaching into it
            foreign = np.isin(labels[y0:y1, x0:x1], text_labels).astype(np.uint8)
            foreign = cv2.dilate(foreign, kernel)
            crop = np.where(foreign > 0, 255, crop).astype(np.uint8)
        dx0, dy0, dx1, dy1 = p.dst
        w, h = dx1 - dx0, dy1 - dy0
        if w <= 0 or h <= 0:
            continue
        interp = cv2.INTER_AREA if w < crop.shape[1] else cv2.INTER_CUBIC
        piece = cv2.resize(crop, (w, h), interpolation=interp)
        # clip to the canvas
        cx0, cy0 = max(0, dx0), max(0, dy0)
        cx1, cy1 = min(result.width, dx1), min(result.height, dy1)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        sub = piece[cy0 - dy0:cy1 - dy0, cx0 - dx0:cx1 - dx0]
        out[cy0:cy1, cx0:cx1] = np.minimum(out[cy0:cy1, cx0:cx1], sub)
    return out

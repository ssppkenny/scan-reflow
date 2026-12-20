"""Reflow a segmented page for a new page width and zoom.

Words are moved as images: each word keeps its original pixels (only the
ink of its own glyph components, so no pieces of neighbouring lines),
is scaled by ``zoom`` and placed on new lines with a greedy line breaker.
Text regions are split into paragraphs (first-line indent or a short
previous line); non-text regions (pictures, tables, formulas) are copied
as blocks, scaled down if wider than the page. Running headers, footers
and page numbers are skipped unless ``include_furniture`` is set.

Coordinates of the result are pixels of the output page of width
``width``; :func:`render` draws it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from page_segmentation.layout import FURNITURE_KINDS
from page_segmentation.textlayout import Line, PageLayout, RegionLayout

__all__ = ["Placement", "ReflowResult", "reflow", "render", "paragraphs", "starts_paragraph"]


@dataclass(frozen=True)
class Placement:
    region: int       # index into layout.regions
    line: int         # source line index, -1 for a block
    word: int         # source word index, -1 for a block
    src: tuple[int, int, int, int]   # source box (x0, y0, x1, y1), page pixels
    dst: tuple[int, int, int, int]   # destination box (x0, y0, x1, y1), output pixels


@dataclass(frozen=True)
class ReflowResult:
    width: int
    height: int
    placements: list[Placement]


def _page_pitch(layout: PageLayout) -> float:
    """Median measured line pitch of the page (regions with two or more
    lines); without any, the median line height (lines set solid)."""
    pitches = [r.line_pitch for r in layout.regions if r.is_text and r.line_pitch > 0 and len(r.lines) >= 2]
    if pitches:
        return float(np.median(pitches))
    hs = [ln.box[3] - ln.box[1] for r in layout.regions for ln in r.lines]
    return float(np.median(hs)) if hs else 1.0


def _word_gaps(lines) -> list[int]:
    return [b.box[0] - a.box[2] for ln in lines for a, b in zip(ln.words, ln.words[1:])
            if b.box[0] > a.box[2]]


def _word_space(region: RegionLayout, page_space: float) -> float:
    """Natural word space of a region: the median gap between its words
    (justified lines stretch some spaces, the median is robust to that);
    the page's when the region has no gaps (one-word lines)."""
    gaps = _word_gaps(region.lines)
    return float(np.median(gaps)) if gaps else page_space


def _column_right(layout: PageLayout, ri: int, rj: int | None) -> float:
    lines = list(layout.regions[ri].lines)
    if rj is not None:
        a, b = layout.regions[ri].box, layout.regions[rj].box
        if min(a[2], b[2]) > max(a[0], b[0]):  # same column
            lines += layout.regions[rj].lines
    return max(ln.box[2] for ln in lines)


def starts_paragraph(line: Line, prev: Line | None, column_right: float, space: float) -> bool:
    """Does `line` start a new paragraph after `prev` (previous line in
    reading order)?

    Yes when there is no previous line, when `line` is indented relative
    to `prev` by more than a word space, or when `prev` ended early: the
    first word of `line` would have fitted after it (a typesetter would
    have put it there unless the paragraph ended).
    """
    if prev is None:
        return True
    if line.box[0] - prev.box[0] > space:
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


def _region_class(region: RegionLayout) -> str:
    if not (region.is_text and region.lines):
        return "block"
    return "note" if region.kind in ("footnote", "aside_text") else "body"


def _flow(layout: PageLayout, include_furniture: bool, page_space: float):
    """Reading-order flow: ``("block", ri)`` and ``("para", cls, [(ri, li), ...])``.

    A paragraph continues into the next text region of the same class
    when that region's first line does not start a paragraph (the
    detector often cuts a paragraph into several boxes)."""
    flow = []
    prev_ri = None
    for ri, region in enumerate(layout.regions):
        if region.kind in FURNITURE_KINDS and not include_furniture:
            continue
        cls = _region_class(region)
        if cls == "block":
            flow.append(("block", ri))
            prev_ri = None
            continue
        space = _word_space(region, page_space)
        for li, ln in enumerate(region.lines):
            if li > 0:
                prev, right = region.lines[li - 1], _column_right(layout, ri, None)
            elif prev_ri is not None and flow and flow[-1][0] == "para" and flow[-1][1] == cls:
                pri, pli = flow[-1][2][-1]
                prev, right = layout.regions[pri].lines[pli], _column_right(layout, ri, pri)
            else:
                prev, right = None, 0.0
            if starts_paragraph(ln, prev, right, space):
                flow.append(("para", cls, [(ri, li)]))
            else:
                flow[-1][2].append((ri, li))
        prev_ri = ri
    return flow


def reflow(layout: PageLayout, width: int, zoom: float = 1.0, margin: int | None = None,
           justify: bool = True, include_furniture: bool = False,
           max_stretch: float = 3.0, block_gap: float = 0.5) -> ReflowResult:
    """Lay out the words of `layout` on a page `width` pixels wide at `zoom`.

    Typographic preferences, not detection thresholds: `margin` (default
    3% of the width), `justify`, `max_stretch` (a justified space may grow
    to this many natural spaces, otherwise the line stays ragged) and
    `block_gap` (space around pictures and formulas, in line pitches).
    """
    if width <= 0 or zoom <= 0:
        raise ValueError("width and zoom must be positive")
    m = int(round(0.03 * width)) if margin is None else int(margin)
    m = max(0, min(m, width // 4))
    avail = max(1, width - 2 * m)
    page_pitch = _page_pitch(layout)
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
        pitch = (r0.line_pitch if r0.line_pitch > 0 else page_pitch) * zoom
        space = _word_space(r0, page_space) * zoom
        # indent: how far the first line starts right of the column edge,
        # taken from the paragraph's second line, else the line before it
        first = r0.lines[refs[0][1]]
        ref = layout.regions[refs[1][0]].lines[refs[1][1]] if len(refs) > 1 else prev_line
        if ref is not None and min(ref.box[2], first.box[2]) > max(ref.box[0], first.box[0]):
            indent = max(0.0, (first.box[0] - ref.box[0]) * zoom)
        else:
            indent = 0.0
        indent = min(indent, avail / 4)
        items = []
        for ri, li in refs:
            ln: Line = layout.regions[ri].lines[li]
            for wi, wd in enumerate(ln.words):
                items.append((ri, li, wi, wd, ln))
        out_lines: list[list[tuple]] = []
        cur: list[tuple] = []
        x = indent
        for it in items:
            wd = it[3]
            w = (wd.box[2] - wd.box[0]) * zoom
            sc = 1.0
            if w > avail:  # a single word wider than the page: shrink it
                sc = avail / w
                w = float(avail)
            need = w if not cur else space + w
            if cur and x + need > avail:
                out_lines.append(cur)
                cur, x = [], 0.0
                need = w
            cur.append((it, w, sc))
            x += need
        if cur:
            out_lines.append(cur)

        for k, row in enumerate(out_lines):
            start = indent if k == 0 else 0.0
            widths = [w for _, w, _ in row]
            gap = space
            last = k == len(out_lines) - 1
            if justify and not last and len(row) > 1:
                g = (avail - start - sum(widths)) / (len(row) - 1)
                if g <= max_stretch * space:
                    gap = g

            def bl(it):
                return it[4].baseline_at((it[3].box[0] + it[3].box[2]) / 2)

            asc = max((bl(it) - it[3].box[1]) * zoom * sc for it, _, sc in row)
            desc = max((it[3].box[3] - bl(it)) * zoom * sc for it, _, sc in row)
            asc, desc = max(asc, 1.0), max(desc, 0.0)
            if prev_desc is None:
                base = y + asc
            else:
                base = max(y_base_prev + pitch, y_base_prev + prev_desc + asc + 1)
            xcur = m + start
            for it, w, sc in row:
                ri, li, wi, wd, _ln = it
                top = base - (bl(it) - wd.box[1]) * zoom * sc
                h = (wd.box[3] - wd.box[1]) * zoom * sc
                dst = (int(round(xcur)), int(round(top)), int(round(xcur + w)), int(round(top + h)))
                placements.append(Placement(ri, li, wi, wd.box, dst))
                xcur += w + gap
            y_base_prev, prev_desc = base, desc
            y = base + desc
        prev_line = layout.regions[refs[-1][0]].lines[refs[-1][1]]

    height = int(np.ceil(y + m))
    return ReflowResult(width, max(height, 1), placements)


def _word_components(layout: PageLayout, p: Placement) -> list[int]:
    wd = layout.regions[p.region].lines[p.line].words[p.word]
    return [c for g in wd.glyphs for c in g.components]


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
    for p in result.placements:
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

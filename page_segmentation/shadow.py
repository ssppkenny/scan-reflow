"""The shadow of a book's fold beside the text.

Near the fold a scan can have a narrow strip of black grains that reaches
the first (last) letters of the lines: one piece of ink over many lines,
which layout analysis takes for a picture, letters included. Between the
lines a page has no ink, so the strip shows there; it is removed there and
where the lines hold no more ink than the gaps between them. Letters in the
strip stay.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = ["lift_edge_shadow", "remove_fold_shadow"]


def lift_edge_shadow(gray: np.ndarray) -> np.ndarray:
    """The page with the paper beside its left and right edge as bright as
    inside; the same array if it is so already.

    Near the binding the paper gets darker and darker, down to the tone of
    faint print, and no threshold for the whole page parts the two. The
    paper's tone is measured in cells of two letters by eight, wide enough
    to hold some paper in any text, and the page is divided by it from the
    edge on inwards, as long as the paper is darker than inside. A shadow
    runs along most of the edge (a picture there does not).
    """
    level, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats((gray <= level).astype(np.uint8), connectivity=8)
    w, h = stats[1:, 2], stats[1:, 3]
    letters = h[(h >= 8) & (w >= 4)]
    if len(letters) < 100:
        return gray  # no page of text
    size = float(np.median(letters))
    H, W = gray.shape
    ys = np.linspace(0, H, max(2, round(H / (8 * size))) + 1).astype(int)
    xs = np.linspace(0, W, max(8, round(W / (2 * size))) + 1).astype(int)
    paper = np.array([[np.percentile(gray[a:b, c:d], 75) for c, d in zip(xs, xs[1:])] for a, b in zip(ys, ys[1:])])
    n = paper.shape[1]
    inside = paper[:, n // 4:n - n // 4]
    usual = float(np.median(inside))
    middle = gray[:, xs[n // 4]:xs[n - n // 4]]
    ink = middle[middle <= level]
    if not len(ink) or 2 * float(np.median(ink)) > usual:
        return gray  # an empty page: its "letters" are the grain of the paper
    q1, q3 = np.percentile(inside, [25, 75])
    dark = paper < min(q1 - 1.5 * (q3 - q1), usual - 1)
    target = np.full_like(paper, 255.0)
    outer = []  # (row of cells, columns from the page's edge to the end of the second dark cell)
    for flip in (False, True):
        side = (lambda a: a[:, ::-1]) if flip else (lambda a: a)
        # dark cells from the edge on, or from a strip of up to two white ones (beside the sheet, or
        # where the page was turned straight)
        near = side(dark)[:, :n // 4]
        first = np.where(near[:, :3].any(axis=1), near[:, :3].argmax(axis=1), 0)
        run = np.array([k + np.cumprod(row[k:]).sum() if row[k] else 0 for row, k in zip(near, first)])
        if 2 * np.count_nonzero(run) <= len(run):
            continue
        # (a cell full of print is darker than the paper beside it)
        reach = cv2.medianBlur(run.astype(np.float32).reshape(-1, 1), 3).ravel() if len(run) >= 3 else run
        for y, k in enumerate(reach.astype(int)):
            if k > 0:
                tones = side(paper)[y, :k]
                tones[:first[y]] = tones[min(first[y], k - 1)]  # (the edge of the strip is lifted too)
                side(target)[y, :k] = tones * 255.0 / max(usual, 1.0)
                end = min(first[y] + 2, k)
                outer.append((y, xs[n - end], W) if flip else (y, 0, xs[end]))
    if not outer:
        return gray
    # the tone between the middles of the cells
    cx, cy = (xs[:-1] + xs[1:]) / 2.0 - 0.5, (ys[:-1] + ys[1:]) / 2.0 - 0.5
    tone = np.array([np.interp(np.arange(W), cx, row) for row in target], np.float32)
    # beside the binding the paper turns black within a cell or two: there the tone of each column of pixels
    # (and of the darkest one within a stroke's width, as the sheet's edge is not quite upright)
    near = np.ones((1, 2 * max(1, round(size / 8)) + 1), np.uint8)
    for y, a, b in outer:
        column = np.percentile(gray[ys[y]:ys[y + 1], a:b], 75, axis=0).astype(np.float32) * 255.0 / max(usual, 1.0)
        tone[y, a:b] = np.minimum(tone[y, a:b], cv2.erode(column.reshape(1, -1), near).ravel())
    my = np.interp(np.arange(H), cy, np.arange(len(cy))).astype(np.float32)
    mx = np.arange(W, dtype=np.float32)
    tone = cv2.remap(tone, np.tile(mx, (H, 1)), np.tile(my[:, None], (1, W)), cv2.INTER_LINEAR)
    return np.clip(gray * (255.0 / np.maximum(tone, 1.0)), 0, 255).astype(np.uint8)


def remove_fold_shadow(gray: np.ndarray) -> np.ndarray:
    """The page without a fold's shadow; the same array if it has none."""
    level, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = gray <= level
    H, W = ink.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    w, h = stats[1:, 2], stats[1:, 3]
    letters = h[(h >= 8) & (w >= 4)]
    if len(letters) < 100:
        return gray  # no page of text
    size = float(np.median(letters))
    grain = np.zeros(n, dtype=bool)
    grain[1:] = np.maximum(w, h) < size / 2
    out = None
    for flip in (False, True):  # the left edge, the right edge
        side = (lambda a: a[:, ::-1]) if flip else (lambda a: a)
        found = _strip(side(ink), side(labels), grain, size)
        if found is None:
            continue
        x0, x1, gaps, noise, rows = found
        if out is None:
            out = gray.copy()
        page, part = side(out), side(ink)[:, x0:x1]
        # tails of letters reach into the gaps: upright strokes, which grains do not form
        stroke = np.ones((max(3, int(0.4 * size)), max(2, int(size / 12))), np.uint8)
        tail = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_OPEN, stroke)
        tail[:, noise[:x1 - x0] > 0.25] = 0  # (where the strip is black itself it forms strokes too)
        solid = np.ones((stroke.shape[0], max(3, int(size / 3))), np.uint8)  # wider than a letter's stroke
        solid = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_OPEN, solid)
        tail &= 1 - solid
        tail = (cv2.dilate(tail, np.ones((3, int(size / 6) | 1), np.uint8)) > 0) & part
        for a, b in gaps:
            page[a:b, x0:x1][~tail[a:b]] = 255
        # solid black over more than a line is no letter, however thick its print
        band = np.ones((int(2 * size), max(3, int(size / 5))), np.uint8)
        page[:, x0:x1][cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_OPEN, band) > 0] = 255
        # columns that hold no letters: no more ink in the lines than between
        # them, on to the first letters (the grains thin out beside the strip)
        text = side(ink)[rows, x0:x0 + len(noise)].mean(axis=0)
        lead = 0
        while lead < len(noise) and text[lead] <= 1.5 * noise[lead] + 0.02:
            lead += 1
        page[:, max(0, x0 - int(size / 2)):x0 + lead] = 255
    return gray if out is None else out


def _strip(ink, labels, grain, size: float):
    """The strip of grains at the left edge: its columns, the gaps between the
    lines, the share of ink of each column in them, and the rows of the lines."""
    H, W = ink.shape
    a, b = W // 4, W // 2  # inside the page: lines without the strip
    rows = (ink & ~grain[labels])[:, a:b].any(axis=1)
    edges = np.diff(np.r_[1, rows.astype(int), 1])
    gaps = [(p, q) for p, q in zip(np.nonzero(edges == -1)[0], np.nonzero(edges == 1)[0])
            if size / 4 <= q - p <= 4 * size and p > 0 and q < H]
    if len(gaps) < 8:
        return None
    middle = np.zeros(H, dtype=bool)  # tails and accents reach less far into it
    for p, q in gaps:
        middle[p + (q - p) // 4:q - (q - p) // 4] = True
    between = ink[middle]
    noise, inside = between[:, :a].mean(axis=0), between[:, a:b].mean(axis=0)
    q1, q3 = np.percentile(inside, [25, 75])
    high = np.nonzero(np.convolve(noise, np.ones(5) / 5, "same") > max(q3 + 1.5 * (q3 - q1), 0.03))[0]
    if len(high) == 0:
        return None
    # the outermost run of columns, not parted by half a letter
    run = np.split(high, np.nonzero(np.diff(high) > size / 2)[0] + 1)[0]
    x0, x1 = int(run[0]), int(run[-1]) + 1
    if not size / 4 <= x1 - x0 <= 3 * size:
        return None
    # grains in many gaps: a rule, the frame of a table or a drawing has none
    grains = 0
    for p, q in gaps:
        cell = labels[p:q, x0:x1]
        grains += len(np.unique(cell[grain[cell]])) >= 2
    if 6 * grains < len(gaps):
        return None
    return x0, x1, gaps, noise[x0:x0 + int(4 * size)], ~middle & rows

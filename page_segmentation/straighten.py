"""Page straightening: orientation, deskew, dewarp.

Straightens a scanned book page before ``segment_page`` runs, so the
connected-component rectangles come out axis-aligned. Implements the
algorithms and constants in ``STRAIGHTEN.md``; use only numpy and
OpenCV. Angles are in degrees; a positive angle is counter-clockwise
on screen, the same convention as ``cv2.getRotationMatrix2D``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import _to_grayscale

__all__ = [
    "StraightenResult",
    "detect_quarter_turns",
    "dewarp",
    "estimate_skew",
    "fit_text_lines",
    "line_curvature",
    "rotate_image",
    "straighten_page",
]


def _binarize(gray: np.ndarray) -> np.ndarray:
    """Otsu binarization, inverted: 255 where there is ink."""
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink


def _character_components(ink: np.ndarray):
    """Character components of a binarized page.

    Returns ``(stats, centroids, mh)`` with the background label 0
    dropped, where ``mh`` is the median component height. The scale of
    every threshold in this module is set by ``mh``.
    """
    _n, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        ink, connectivity=8
    )
    stats, centroids = stats[1:], centroids[1:]
    mh = float(np.median(stats[:, cv2.CC_STAT_HEIGHT])) if len(stats) else 0.0
    return stats, centroids, mh


def _kept_characters(stats: np.ndarray, mh: float) -> np.ndarray:
    """Boolean mask of usable character components (see STRAIGHTEN.md)."""
    h = stats[:, cv2.CC_STAT_HEIGHT]
    return (
        (h >= 0.3 * mh)
        & (h <= 3 * mh)
        & (stats[:, cv2.CC_STAT_AREA] >= 4)
    )


def _projection_score(px: np.ndarray, py: np.ndarray, theta: float) -> float:
    """Projection-profile score of points at angle ``theta``.

    Points are projected onto the vertical axis of a coordinate system
    rotated by ``theta``; the score is the sum of squared histogram
    counts, which peaks when text lines fall into few bins.
    """
    t = np.deg2rad(theta)
    yp = py * np.cos(t) - px * np.sin(t)
    hist = np.bincount(np.round(yp - yp.min()).astype(np.int64))
    return float((hist.astype(np.float64) ** 2).sum())


def _best_projection_score(px: np.ndarray, py: np.ndarray, max_angle: float = 15.0) -> float:
    """Best projection-profile score over θ in [-max_angle, +max_angle].

    Coarse search only (0.5° steps); used by the 90° orientation test.
    """
    angles = np.arange(-max_angle, max_angle + 1e-9, 0.5)
    return max(_projection_score(px, py, float(t)) for t in angles)


def estimate_skew(image: np.ndarray, max_angle: float = 15.0) -> float:
    """Estimate the correction angle (degrees) that deskews ``image``.

    Projects the bottom centres of character components onto a rotated
    vertical axis and maximizes the projection-profile score (coarse
    search in 0.5° steps, then a fine search in 0.02° steps). The
    returned angle is the slope of the text lines; pass it to
    :func:`rotate_image` to deskew. Returns 0.0 when the page has fewer
    than 20 usable character components.
    """
    gray = _to_grayscale(image)
    stats, _centroids, mh = _character_components(_binarize(gray))
    if len(stats) == 0:
        return 0.0
    keep = _kept_characters(stats, mh)
    if int(keep.sum()) < 20:
        return 0.0
    kept = stats[keep]
    px = (kept[:, cv2.CC_STAT_LEFT] + kept[:, cv2.CC_STAT_WIDTH] / 2).astype(
        np.float64
    )
    py = (kept[:, cv2.CC_STAT_TOP] + kept[:, cv2.CC_STAT_HEIGHT]).astype(
        np.float64
    )
    coarse = np.arange(-max_angle, max_angle + 1e-9, 0.5)
    best = float(coarse[np.argmax([_projection_score(px, py, float(t)) for t in coarse])])
    fine = np.arange(best - 0.5, best + 0.5 + 1e-9, 0.02)
    return float(fine[np.argmax([_projection_score(px, py, float(t)) for t in fine])])


def _text_line_blobs(ink: np.ndarray, mh: float):
    """Text-line blobs: letters of each line merged by horizontal dilation.

    Returns ``(lab, stats, line_indices)`` where ``lab``/``stats`` are
    the connected components of the dilated ink and ``line_indices``
    keeps only components wide and short enough to be a text line.
    """
    kw = int(2 * mh) | 1  # odd kernel width
    merged = cv2.dilate(ink, np.ones((1, kw), np.uint8))  # kernel height is 1!
    _n, lab, st, _centroids = cv2.connectedComponentsWithStats(
        merged, connectivity=8
    )
    lines = [
        i
        for i in range(1, _n)
        if st[i, 2] >= 10 * mh and st[i, 3] <= 3 * mh
    ]
    return lab, st, lines


def detect_quarter_turns(image: np.ndarray) -> int:
    """Number of CCW quarter turns (0–3) needed to make ``image`` upright.

    Uses the threshold-free votes of :mod:`page_segmentation.orientation`:
    sideways if the swapped projection score beats the horizontal one,
    upside down if the space after lines outweighs the space before them
    the wrong way round. One page can lack evidence (a figure, a title);
    for a book use :func:`page_segmentation.orientation.document_turns`.
    """
    from page_segmentation.orientation import page_turns

    return page_turns(_to_grayscale(image))


def rotate_image(image: np.ndarray, angle_deg: float, expand: bool = True) -> np.ndarray:
    """Rotate ``image`` by ``angle_deg`` degrees around its centre.

    Positive angles rotate counter-clockwise on screen. With
    ``expand=True`` (the default) the canvas is enlarged so no corner is
    cut off; uncovered pixels get the background value (255, or white
    for a BGR image). Grayscale and BGR uint8 images are supported.
    """
    h, w = image.shape[:2]
    c = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(c, angle_deg, 1.0)
    if expand:
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        M[0, 2] += nw / 2 - c[0]
        M[1, 2] += nh / 2 - c[1]
    else:
        nw, nh = w, h
    border = (255, 255, 255) if image.ndim == 3 else 255
    return cv2.warpAffine(
        image, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=border
    )


def _sample_line(
    label: int, lab: np.ndarray, stats: np.ndarray, ink: np.ndarray, step: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Sample one text-line blob: median ink y per window of ``step`` columns.

    Returns ``(xs, ys)`` as float arrays, or ``None`` when fewer than 6
    windows contain ink of this blob.
    """
    x, y, w, h = (int(v) for v in stats[label, :4])
    xs, ys = [], []
    for x0 in range(x, x + w, step):
        x1 = min(x + w, x0 + step)
        m = (lab[y : y + h, x0:x1] == label) & (ink[y : y + h, x0:x1] > 0)
        rows = np.nonzero(m.any(axis=1))[0]
        if len(rows):
            xs.append((x0 + x1 - 1) / 2)
            ys.append(y + float(np.median(rows)))
    if len(xs) < 6:
        return None
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def _robust_quadratic_fit(
    u: np.ndarray, ys: np.ndarray, mh: float
) -> np.ndarray | None:
    """Robust quadratic fit in 3 rounds (STRAIGHTEN.md 3b).

    Returns the ``[a, b, y0]`` coefficient array, or ``None`` when fewer
    than 5 samples survive or the kept-residual RMS exceeds ``0.15*mh``.
    """
    keep = np.ones(len(u), dtype=bool)
    co = None
    for _ in range(3):
        if int(keep.sum()) < 3:
            return None
        co = np.polyfit(u[keep], ys[keep], 2)
        keep = np.abs(ys - np.polyval(co, u)) <= max(0.25 * mh, 1.0)
    if int(keep.sum()) < 5:
        return None
    resid = ys[keep] - np.polyval(co, u[keep])
    if float(np.sqrt(np.mean(resid**2))) > 0.15 * mh:
        return None
    return co


def _fit_accepted_lines(
    gray: np.ndarray, centre_per_line: bool = False
) -> tuple[list[tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]], float, float, float]:
    """Sample and robustly fit every long text line (STRAIGHTEN.md 3a/3b).

    Returns ``(lines, xc, span, mh)`` where each line is
    ``(y0, a, b, xs, ys, u)`` sorted by ``y0``. With ``centre_per_line``,
    ``u`` is centred on each line's own mean x instead of the text block.
    Empty ``lines`` when the page has fewer than 20 usable characters.
    """
    stats, _centroids, mh = _character_components(_binarize(gray))
    if len(stats) == 0 or int(_kept_characters(stats, mh).sum()) < 20:
        return [], 0.0, 0.0, mh
    ink = _binarize(gray)
    lab, st, lines = _text_line_blobs(ink, mh)
    step = max(4, round(mh))
    samples = []
    for i in lines:
        s = _sample_line(i, lab, st, ink, step)
        if s is not None:
            samples.append(s)
    if not samples:
        return [], 0.0, 0.0, mh
    xmin = min(xs.min() for xs, _ys in samples)
    xmax = max(xs.max() for xs, _ys in samples)
    xc, span = (xmin + xmax) / 2, (xmax - xmin) / 2
    if span <= 0:
        return [], xc, span, mh
    fitted = []
    for xs, ys in samples:
        if xs.max() - xs.min() < 0.5 * span:
            continue
        centre = xs.mean() if centre_per_line else xc
        u = (xs - centre) / span
        co = _robust_quadratic_fit(u, ys, mh)
        if co is None:
            continue
        fitted.append((float(np.polyval(co, 0.0)), float(co[0]), float(co[1]), xs, ys, u))
    fitted.sort(key=lambda entry: entry[0])
    return fitted, xc, span, mh


def _reject_outlier_lines(
    lines: list[tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]],
) -> list[tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]]:
    """Drop lines whose ``a`` or ``b`` deviates from the 5-line median (3c)."""
    if not lines:
        return lines
    C = np.array([(y0, a, b) for y0, a, b, *_ in lines], dtype=np.float64)
    good = np.ones(len(C), dtype=bool)
    n = len(C)
    lo = np.clip(np.arange(n) - 2, 0, max(n - 5, 0))
    for k in (1, 2):  # a, then b
        med = np.array([np.median(C[l : l + 5, k]) for l in lo])
        dev = np.abs(C[:, k] - med)
        tol = max(1.0, 3 * 1.4826 * np.median(dev))
        good &= dev <= tol
    return [lines[i] for i in np.nonzero(good)[0]]


def fit_text_lines(image: np.ndarray) -> list[tuple[float, float, float]]:
    """Fit a quadratic to each long text line (STRAIGHTEN.md 3a-3c).

    Returns accepted ``(y0, a, b)`` tuples sorted by ``y0``, where the
    fitted line is ``y = a*u**2 + b*u + y0`` with ``u = (x - xc) / span``
    over the text block. Outlier lines are rejected (3c); returns ``[]``
    when the page has fewer than 20 usable characters.
    """
    gray = _to_grayscale(image)
    lines, _xc, _span, _mh = _fit_accepted_lines(gray)
    return [(y0, a, b) for y0, a, b, *_ in _reject_outlier_lines(lines)]


def _supported_degree(lines) -> int:
    """Polynomial degree of the text lines the data supports (0, 1 or 2).

    Bayesian information criterion summed over the lines: for each line,
    n*ln(RSS/n) + k*ln(n) with k = degree + 1 parameters. A flat page's
    lines are straight within their sampling noise, and fitting a
    quadratic there only adds a few pixels of wobble; BIC keeps the
    simpler model unless the extra terms explain clearly more.
    """
    totals = [0.0, 0.0, 0.0]
    for _y0, _a, _b, _xs, ys, u in lines:
        n = len(ys)
        for deg in (0, 1, 2):
            if n <= deg + 1:
                return 0
            co = np.polyfit(u, ys, deg)
            rss = float(((ys - np.polyval(co, u)) ** 2).sum())
            rss = max(rss, 1e-9 * n)  # exact fits: avoid log(0)
            totals[deg] += n * np.log(rss / n) + (deg + 1) * np.log(n)
    return int(np.argmin(totals))


def _dewarp_displacement(
    gray: np.ndarray,
) -> tuple[np.ndarray, int] | None:
    """Displacement field ``D`` for ``dewarp`` (STRAIGHTEN.md 3d).

    Returns ``(D, lines_used)`` or ``None`` when fewer than 5 lines survive
    3a-3c, in which case no dewarp should happen.
    """
    lines, xc, span, _mh = _fit_accepted_lines(gray)
    accepted = _reject_outlier_lines(lines)
    if len(accepted) < 5:
        return None
    degree = _supported_degree(accepted)
    if degree == 0:
        return None  # flat page: the lines are straight within their noise
    # Curvature is local (a page curls near the spine, its lower lines can
    # be straight): once the page needs a correction, each line keeps only
    # the terms its own samples support, chosen by the same criterion.
    accepted = [
        (y0, a if d >= 2 else 0.0, b if d >= 1 else 0.0, *rest)
        for (y0, a, b, *rest), d in ((ln, _supported_degree([ln])) for ln in accepted)
    ]
    if not _lines_agree(accepted):
        return None
    H, W = gray.shape
    u = (np.arange(W) - float(xc)) / float(span)
    D = _shared_displacement(accepted, u, np.arange(H, dtype=np.float64), _mh / float(span))
    return None if D is None else (D, len(accepted))


def _shared_displacement(lines, u: np.ndarray, rows: np.ndarray, margin: float) -> np.ndarray | None:
    """Displacement at `rows` and the columns `u`, from the fitted lines.

    A line tells how the page bends only where it has letters: at each
    column the lines that reach it (and the letter at its end, `margin`) are
    interpolated. A curve is never extended over the rest of the page (the
    lines of one column say nothing about the other); columns no line
    reaches take the nearest one that has any.
    """
    lo = np.array([entry[5].min() for entry in lines])
    hi = np.array([entry[5].max() for entry in lines])
    # displacement of a line: 0 at its point nearest to the page's middle
    mid = np.clip(0.0, lo, hi)
    A, B = (np.array([entry[k] for entry in lines]) for k in (1, 2))
    offset = A * mid**2 + B * mid
    y_mid = np.array([entry[0] for entry in lines]) + offset
    order = np.argsort(y_mid, kind="stable")
    D = np.zeros((len(rows), len(u)), np.float32)
    reached = np.zeros(len(u), bool)
    for x, v in enumerate(u):
        k = order[(lo[order] - margin <= v) & (v <= hi[order] + margin)]
        if len(k):
            reached[x] = True
            t = np.clip(v, lo[k], hi[k])
            D[:, x] = np.interp(rows, y_mid[k], A[k] * t**2 + B[k] * t - offset[k])
    at = np.nonzero(reached)[0]
    if len(at) == 0:
        return None
    return D[:, at[np.abs(np.arange(len(u))[:, None] - at[None, :]).argmin(axis=1)]]


def _lines_agree(lines) -> bool:
    """Is the curvature a property of the page?

    A curled sheet bends neighbouring lines alike, so the other lines
    predict the shape of each one better than a straight line does. On a
    flat page the fitted curves are the noise of single lines (a dash or a
    descender at the end) and predict nothing. Most lines have to gain, and
    all together.
    """
    gains, straight, bent = 0, 0.0, 0.0
    for i, (y0, _a, _b, _xs, ys, u) in enumerate(lines):
        others = lines[:i] + lines[i + 1:]
        D = _shared_displacement(others, u, np.array([float(np.median(ys))]), 0.0)
        if D is None:
            return False
        rest = ys - D[0]
        flat_ss, bent_ss = float(((ys - ys.mean()) ** 2).sum()), float(((rest - rest.mean()) ** 2).sum())
        gains += bent_ss < flat_ss
        straight += flat_ss
        bent += bent_ss
    return 2 * gains > len(lines) and bent < straight


def _stroke_width(ink: np.ndarray) -> float:
    """Median length of the horizontal runs of ink."""
    edge = np.diff(np.pad((ink > 0).astype(np.int8), ((0, 0), (1, 1))), axis=1)
    start, end = np.nonzero(edge == 1)[1], np.nonzero(edge == -1)[1]
    return float(np.median(end - start)) if len(start) else 0.0


def _baselines(chars: np.ndarray, mh: float):
    """``(xs, ys)`` of each text line: middle and foot of its letters.

    Every letter is linked to its nearest neighbour on the right that stands
    at most half a letter higher or lower, so a line is followed where it
    bends (dilated, bent lines grow into each other). The feet of letters
    stand on the line whatever their height; only those of ordinary height
    are measured (brackets and tails reach below it).
    """
    h = chars[:, cv2.CC_STAT_HEIGHT]
    chars = chars[(h >= mh / 2) & (h <= 2 * mh)]
    chars = chars[np.argsort(chars[:, cv2.CC_STAT_LEFT], kind="stable")]
    left, h = chars[:, cv2.CC_STAT_LEFT].astype(float), chars[:, cv2.CC_STAT_HEIGHT]
    width = chars[:, cv2.CC_STAT_WIDTH]
    x, foot = left + (width - 1) / 2, chars[:, cv2.CC_STAT_TOP] + h - 1.0
    line = np.arange(len(chars))
    for k in range(len(chars)):  # from left to right: a letter takes the line of its left neighbour
        lo = np.searchsorted(left, left[k] - 4 * mh)
        gap = left[k] - (left[lo:k] + width[lo:k])
        dy = np.abs(foot[lo:k] - foot[k])
        near = np.nonzero((x[lo:k] < left[k]) & (gap <= 2 * mh) & (dy < mh / 2))[0]
        if len(near):
            line[k] = line[lo + near[np.argmin(np.maximum(gap[near], 0) + dy[near])]]
    ordinary = np.abs(h - mh) <= mh / 4
    out = []
    for i in np.unique(line):
        at = np.nonzero((line == i) & ordinary)[0]
        if len(at) >= 6:
            at = at[np.argsort(x[at], kind="stable")]
            out.append((x[at], foot[at]))
    return out


def _joined_rows(pieces, mh: float):
    """Pieces of one printed line, torn at a wide gap, as one line.

    A piece goes on where the one before it ends: to its right, and there
    less than half a letter higher or lower."""
    rows = []
    for xs, ys in sorted(pieces, key=lambda t: t[0][0]):
        best = None
        for k, (rx, ry) in enumerate(rows):
            d = abs(float(np.median(ry[-3:])) - float(np.median(ys[:3])))
            if rx[-1] < xs[0] and d < mh / 2 and (best is None or d < best[0]):
                best = d, k
        if best is None:
            rows.append((xs, ys))
        else:
            rx, ry = rows[best[1]]
            rows[best[1]] = np.concatenate([rx, xs]), np.concatenate([ry, ys])
    return rows


def _bend_displacement(gray: np.ndarray) -> np.ndarray | None:
    """What is left of the curvature after the smooth fit, point by point.

    Near the binding the first word or two of a line can drop while the rest
    is straight; no parabola follows that. Each line's distance from its own
    level is measured column by column, and the page is taken to be bent
    where neighbouring lines (three above, three below) agree: their median
    is clearly larger than what single letters scatter (ascenders, tails,
    formulas). An area counts only if the neighbours of its lines predict
    their shape better than a straight line does. None when nothing is left.
    """
    ink = _binarize(gray)
    stats, _centroids, mh = _character_components(ink)
    if len(stats) == 0 or int(_kept_characters(stats, mh).sum()) < 20:
        return None
    step = max(4, round(mh))
    H, W = gray.shape
    grid = np.arange(step / 2, W, step)
    rows, levels = [], []
    for xs, ys in _joined_rows(_baselines(stats[_kept_characters(stats, mh)], mh), mh):
        # the scatter of single letters (tails, commas): median of five
        level = float(np.median(ys))
        # (at the ends the line is continued as it runs, or its bend is ironed out)
        r = np.pad(ys - level, 2, mode="reflect", reflect_type="odd")
        r = np.median(np.stack([r[k:len(r) - 4 + k] for k in range(5)]), axis=0)
        at = np.interp(grid, xs, r, left=np.nan, right=np.nan)
        ends = (grid >= xs[0] - step) & (grid <= xs[-1] + step)
        rows.append(np.where(np.isnan(at) & ends, np.where(grid < xs[0], r[0], r[-1]), at))
        levels.append(level)
    if len(rows) < 5:
        return None
    order = np.argsort(levels)
    R, y = np.array(rows)[order], np.array(levels)[order]

    def field(k, own):
        """The bend at line `k`, seen by its neighbours (and itself)."""
        near = [n for n in range(max(0, k - 3), min(len(y), k + 4)) if own or n != k]
        v = R[near]
        n = np.count_nonzero(~np.isnan(v), axis=0)
        v = np.where(n >= 3, v, 0.0)  # (too few lines tell nothing)
        m = np.nanmedian(v, axis=0)
        scatter = 1.4826 * np.nanmedian(np.abs(v - m), axis=0) * 1.2533 / np.sqrt(np.maximum(n, 1))
        return np.where(np.abs(m) > np.maximum(3 * scatter, 1.0), m, 0.0)

    F = np.array([field(k, True) for k in range(len(y))])
    # Where too few of the lines around have letters (the first lines of a
    # page) the paper goes on as at the nearest line that could be measured,
    # if the letters there lie closer to that than to a straight line.
    known = np.array([np.count_nonzero(~np.isnan(R[max(0, k - 3):k + 4]), axis=0) >= 3 for k in range(len(y))])
    for c in np.flatnonzero(~known.all(axis=0)):
        measured = np.flatnonzero(known[:, c])
        if len(measured) == 0:
            continue
        for run in np.split(np.arange(len(y)), np.flatnonzero(np.diff(known[:, c])) + 1):
            if known[run[0], c]:
                continue
            m = np.array([F[measured[np.argmin(np.abs(measured - k))], c] for k in run])
            if np.nansum(np.abs(R[run, c] - m)) < np.nansum(np.abs(R[run, c])):
                F[run, c] = m
    if not F.any():
        return None
    # Do the other lines predict the shape of a line? Asked of each connected
    # area: ten bent lines at the top say nothing about the rest of the page.
    P = np.array([field(k, False) for k in range(len(y))])
    # A bend also has to stand out of the scatter of letters on straight lines,
    # and a shift within the thickness of a stroke is not seen by anyone.
    still = np.abs(R[(F == 0) & ~np.isnan(R)])
    visible = 3 * max(1.0, 1.4826 * float(np.median(still))) if len(still) else 0.0
    visible = max(visible, _stroke_width(ink))
    n, area = cv2.connectedComponents(((F != 0) | (P != 0)).astype(np.uint8), connectivity=4)
    for i in range(1, n):
        cells = area == i
        where = cells & (P != 0) & ~np.isnan(R)
        flat, bent = np.abs(R[where]), np.abs(R[where] - P[where])
        if (np.abs(F[cells]).max() <= visible or np.count_nonzero(where.any(axis=1)) < 5 or bent.sum() > flat.sum() / 2
                or 2 * np.count_nonzero(bent < flat) <= len(flat)):
            F[cells] = 0.0
    if not F.any():
        return None
    F = cv2.GaussianBlur(F.astype(np.float32), (3, 1), 0, borderType=cv2.BORDER_REPLICATE)
    columns = np.array([np.interp(np.arange(W), grid, f) for f in F])
    at = np.interp(np.arange(H), y, np.arange(len(y))).astype(np.float32)
    return cv2.remap(columns.astype(np.float32), np.tile(np.arange(W, dtype=np.float32), (H, 1)),
                     np.tile(at[:, None], (1, W)), cv2.INTER_LINEAR)


def _dewarped(img: np.ndarray, probe: np.ndarray) -> tuple[np.ndarray, int] | None:
    """`img` with the curvature measured on `probe` removed, and the number
    of lines used; None when the page is better left as it is.

    A correction that folds the page (rows change their order) is no
    curvature of paper."""
    def folds(D):
        return float(np.diff(D, axis=0).min(initial=0.0)) <= -1.0

    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    plan = _dewarp_displacement(probe)
    if plan is not None and folds(plan[0]):
        plan = None
    lines_used = 0
    if plan is not None:
        yy, lines_used = yy + plan[0], plan[1]
        probe = cv2.remap(probe, xx, yy, cv2.INTER_LINEAR, borderValue=255)
    rest = _bend_displacement(probe)
    if rest is not None and not folds(rest):
        yy = cv2.remap(yy, xx, np.mgrid[0:H, 0:W][0].astype(np.float32) + rest, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    elif plan is None:
        return None
    return cv2.remap(img, xx, yy, cv2.INTER_CUBIC, borderValue=255), lines_used


def dewarp(image: np.ndarray) -> tuple[np.ndarray, bool, int]:
    """Remove page curvature by remapping along fitted text lines (3d).

    Returns ``(image, dewarped, lines_used)``. When fewer than 5 text lines
    survive the fit, the input is returned unchanged with
    ``dewarped=False`` and ``lines_used=0``.
    """
    gray = _to_grayscale(image)
    done = _dewarped(gray, gray)
    return (gray, False, 0) if done is None else (done[0], True, done[1])


def line_curvature(image: np.ndarray) -> list[float]:
    """Peak-to-peak height of each fitted text line, in pixels.

    Lines are sampled and robustly fitted as in 3a/3b, but with ``u``
    centred on each line itself; for every accepted line the fitted
    curve's ``f.max() - f.min()`` over its samples is returned.
    """
    gray = _to_grayscale(image)
    lines, _xc, _span, _mh = _fit_accepted_lines(gray, centre_per_line=True)
    curvatures = []
    for y0, a, b, _xs, _ys, u in lines:
        f = np.polyval([a, b, y0], u)
        curvatures.append(float(f.max() - f.min()))
    return curvatures


@dataclass(frozen=True)
class StraightenResult:
    """Result of :func:`straighten_page`."""

    image: np.ndarray  # straightened grayscale page
    quarter_turns: int  # CCW quarter turns applied in step 1 (0..3)
    skew_deg: float  # correction angle applied in step 2
    dewarped: bool  # False if too few lines (or dewarp=False)
    lines_used: int  # lines kept after 3c (0 if not dewarped)


def _text_only(img: np.ndarray, text_boxes) -> np.ndarray:
    """White page carrying only the ink inside `text_boxes` (x0, y0, x1, y1)."""
    out = np.full_like(img, 255)
    h, w = img.shape[:2]
    for x0, y0, x1, y1 in text_boxes:
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(x1)), min(h, int(y1))
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = img[y0:y1, x0:x1]
    return out


def straighten_page(
    image: np.ndarray,
    *,
    fix_orientation: bool = True,
    max_skew: float = 15.0,
    do_dewarp: bool = True,
    quarter_turns: int | None = None,
    text_boxes=None,
) -> StraightenResult:
    """Straighten a page: quarter turns, deskew, then dewarp.

    Order (STRAIGHTEN.md): (1a) 90° check → deskew → (1b) 180° check →
    deskew again if it flipped → dewarp. ``detect_quarter_turns`` performs
    the 1a/deskew/1b sequence internally and returns only the turn count;
    applying those turns and then deskewing the result gives the same
    final orientation. ``skew_deg`` is the correction angle applied to
    the turned image (0.0 when the page has too few characters).
    `quarter_turns`, when given, replaces the orientation detection (a book
    decides it once for all pages, see :mod:`page_segmentation.orientation`).

    `text_boxes` (boxes of text regions in the turned page, e.g. from the
    layout detector) restricts the skew and dewarp measurements to text,
    as doctr's ``estimate_orientation`` measures only detected text:
    halftone photos, drawings and formula alignments otherwise pull the
    projection profile (a straight page with two medal photos was turned
    by 13°). The corrections are applied to the whole page.
    """
    img = _to_grayscale(image)
    turns = 0
    if quarter_turns is not None:  # orientation known (e.g. for the whole book)
        turns = quarter_turns % 4
    elif fix_orientation:
        turns = detect_quarter_turns(img)
    if turns:
        img = np.rot90(img, turns)
    probe = _text_only(img, text_boxes) if text_boxes is not None else img
    skew = estimate_skew(probe, max_skew)
    if skew != 0.0:
        img = rotate_image(img, skew)
        if text_boxes is not None:
            probe = rotate_image(probe, skew)
    dewarped, lines_used = False, 0
    if do_dewarp:
        if text_boxes is None:
            img, dewarped, lines_used = dewarp(img)
        else:
            done = _dewarped(img, probe)
            if done is not None:
                img, lines_used = done
                dewarped = True
    return StraightenResult(
        image=img,
        quarter_turns=turns,
        skew_deg=skew,
        dewarped=dewarped,
        lines_used=lines_used,
    )

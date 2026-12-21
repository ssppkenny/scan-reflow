"""Page statistics that set every threshold of the text analysis.

Nothing in the analysis is a fixed pixel or ratio constant: thresholds
come from distributions measured on the page itself, as in O'Gorman's
document spectrum (Docstrum):

- character size: the dominant peak of the component-height histogram
  (noise below it, headings/figures above it);
- letter vs. word gaps: the Otsu split of the gaps between each
  character and its nearest right neighbour in the same row;
- the smear width that joins the words of a line: the upper Tukey fence
  of the word-gap cluster (wider gaps are outliers: gutters, tabs);
- the line pitch: the autocorrelation peak of the row profile (the
  "heartbeat" of the lines, Seuret et al. 2017);
- the whitespace between lines: pitch minus the typical line height. A
  dot or accent belongs to a line when it is closer to it than half of
  this whitespace, i.e. closer to its own line than to the next one.

The only numbers left are definitional: "same row" means the vertical
overlap is at least half of the smaller height, a majority is more than
half, and Tukey's fence is Q3 + 1.5 IQR.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "otsu_threshold",
    "tukey_upper",
    "dominant_mode_bounds",
    "row_neighbour_gaps",
    "line_pitch_from_profile",
    "PageMetrics",
    "page_metrics",
]


def otsu_threshold(values) -> float:
    """Exact 1-D Otsu threshold (maximum between-class variance).

    Evaluated at every split of the sorted values, so no histogram bins
    are needed. Returns the midpoint between the two classes' closest
    values; NaN for fewer than two distinct values.
    """
    v = np.sort(np.asarray(values, dtype=np.float64))
    n = len(v)
    if n < 2 or v[0] == v[-1]:
        return float("nan")
    c = np.cumsum(v)
    k = np.arange(1, n)                   # size of the lower class
    w0, w1 = k / n, (n - k) / n
    m0 = c[:-1] / k
    m1 = (c[-1] - c[:-1]) / (n - k)
    between = w0 * w1 * (m0 - m1) ** 2
    between[v[1:] == v[:-1]] = -1         # only split between distinct values
    i = int(np.argmax(between))
    return float((v[i] + v[i + 1]) / 2)


def tukey_lower(values) -> float:
    """Tukey's lower fence Q1 - 1.5 IQR (values below it are outliers)."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return float("nan")
    q1, q3 = np.percentile(v, [25, 75])
    return float(q1 - 1.5 * (q3 - q1))


def tukey_upper(values) -> float:
    """Tukey's upper fence Q3 + 1.5 IQR (values above it are outliers)."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return float("nan")
    q1, q3 = np.percentile(v, [25, 75])
    return float(q3 + 1.5 * (q3 - q1))


def dominant_mode_bounds(values) -> tuple[float, float, float]:
    """``(lo, hi, mode)`` of the dominant peak of a distribution of pixel sizes.

    Histogram with Freedman–Diaconis bin width rounded up to whole pixels
    (sizes are integers; narrower bins leave empty bins between
    neighbouring sizes). The peak bin gives the mode; the bounds are the
    deepest histogram valleys on either side of it (Docstrum's component-size
    histogram: noise below, characters in the peak, large print and
    graphics above).
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[v > 0]
    if len(v) == 0:
        return 0.0, 0.0, 0.0
    q1, q3 = np.percentile(v, [25, 75])
    width = max(1.0, float(np.ceil(2 * (q3 - q1) / len(v) ** (1 / 3))))
    start = np.floor(v.min()) - 0.5
    edges = np.arange(start, v.max() + width + 0.5, width)
    if len(edges) < 3:
        return float(v.min()), float(v.max()), float(np.median(v))
    counts, edges = np.histogram(v, bins=edges)
    p = int(np.argmax(counts))
    # deepest valley on each side (the nearest to the peak among equals);
    # a first local minimum would stop at random dips inside the peak
    left = counts[:p]
    if len(left):
        k = int(np.nonzero(left == left.min())[0][-1])
        lo = float(edges[k + 1]) if left.min() < counts[p] else float(edges[0])
    else:
        lo = float(edges[0])
    right = counts[p + 1:]
    if len(right):
        k = p + 1 + int(np.nonzero(right == right.min())[0][0])
        hi = float(edges[k]) if right.min() < counts[p] else float(edges[-1])
    else:
        hi = float(edges[-1])
    in_mode = (v >= edges[p]) & (v < edges[p + 1])
    return lo, hi, float(np.median(v[in_mode]))


def row_neighbour_gaps(boxes: np.ndarray, groups=None, chunk: int = 1024) -> np.ndarray:
    """Gap from each box to its nearest right neighbour in the same row.

    Same row: vertical overlap of at least half the smaller height.
    Nearest: smallest centre distance to the right. With `groups` (one
    label per box, e.g. the layout region), neighbours must share the
    label, so gaps across column gutters or figures are not measured.
    Gaps may be negative (kerned or italic letters overlap). Boxes
    without a right neighbour are skipped. `chunk` only bounds memory.
    """
    b = np.asarray(boxes, dtype=np.float64)
    n = len(b)
    if n < 2:
        return np.empty(0)
    g = np.zeros(n, dtype=np.int64) if groups is None else np.asarray(groups)
    cx = (b[:, 0] + b[:, 2]) / 2
    h = b[:, 3] - b[:, 1]
    out = []
    for s in range(0, n, chunk):
        a = b[s:s + chunk]
        acx = cx[s:s + chunk, None]
        ov = np.minimum(a[:, 3, None], b[None, :, 3]) - np.maximum(a[:, 1, None], b[None, :, 1])
        same_row = ov >= 0.5 * np.minimum(h[s:s + chunk, None], h[None, :])
        same_group = g[s:s + chunk, None] == g[None, :]
        right = cx[None, :] > acx
        d = np.where(same_row & same_group & right, cx[None, :] - acx, np.inf)
        j = np.argmin(d, axis=1)
        ok = np.isfinite(d[np.arange(len(a)), j])
        out.append((b[j[ok], 0] - a[ok, 2]))
    return np.concatenate(out) if out else np.empty(0)


def line_pitch_from_profile(profile, min_lag: float) -> float:
    """Text-line pitch from a row projection profile (the "heartbeat").

    The autocorrelation of the profile peaks at the line pitch and at its
    multiples. The pitch is the fundamental: the first positive local
    maximum after the zero-lag lobe at a lag of at least `min_lag` (the
    line height: lines cannot repeat closer than their own height).
    Taking the highest peak instead can pick twice the pitch when lines
    are set tightly; taking a peak below the line height can pick a
    fragment of a single line. Parabolic refinement. 0.0 without a peak.
    """
    p = np.asarray(profile, dtype=np.float64)
    n = len(p)
    if n < 4:
        return 0.0
    p = p - p.mean()
    f = np.fft.rfft(p, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    k0 = 1
    while k0 < n - 1 and ac[k0 + 1] < ac[k0]:
        k0 += 1
    k0 = max(k0, int(np.ceil(min_lag)))
    for k in range(max(k0, 1), n - 1):
        if ac[k] > 0 and ac[k] >= ac[k - 1] and ac[k] > ac[k + 1]:
            a, b, c = ac[k - 1], ac[k], ac[k + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if den != 0 else 0.0
            return float(k + off)
    return 0.0


@dataclass(frozen=True)
class PageMetrics:
    char_lo: float      # character height range (dominant size mode)
    char_hi: float
    char_h: float       # typical character height
    letter_gap: float   # Otsu split: gaps below are inside words (px)
    word_gap_hi: float  # Tukey fence of word gaps (px): smear width
    pitch: float        # line pitch (px), 0 if unknown

    def is_char(self, heights) -> np.ndarray:
        h = np.asarray(heights)
        return (h >= self.char_lo) & (h <= self.char_hi)


def page_metrics(boxes: np.ndarray, groups=None, row_profile=None) -> PageMetrics | None:
    """Measure :class:`PageMetrics` from component boxes (x0, y0, x1, y1).

    Character heights start at the noise valley below the dominant
    height peak, raised to Tukey's lower fence of the log heights above it
    (punctuation is a low outlier among letters). They end at the line pitch when it is known (a letter
    cannot be taller than the distance between lines; headings, rules
    and figures are) and otherwise at Tukey's fence of the log heights.
    Gaps are measured between neighbours of the same `groups` label
    (layout region) and split on a log scale, because letter and word
    gaps differ by a factor, not by an offset. `row_profile` (ink per
    row of the character components) gives the line pitch. None if
    there are no components.
    """
    b = np.asarray(boxes)
    if len(b) == 0:
        return None
    hs = (b[:, 3] - b[:, 1]).astype(np.float64)
    lo, _hi, mode = dominant_mode_bounds(hs)
    above = hs[hs >= lo]
    hi = float(np.exp(tukey_upper(np.log(above)))) if len(above) else mode
    hi = max(hi, mode)
    # The deepest valley can separate scan specks from punctuation instead
    # of punctuation from letters. Letters dominate a text page, so dots,
    # commas and dashes are low outliers of the log heights above it.
    if len(above):
        lo = max(lo, min(float(np.exp(tukey_lower(np.log(above)))), mode))
    # the tallest regular character bounds the line height from below
    pitch = line_pitch_from_profile(row_profile, hi) if row_profile is not None else 0.0
    if pitch > hi:
        hi = pitch
    sel = (hs >= lo) & (hs <= hi)
    gaps = row_neighbour_gaps(b[sel], None if groups is None else np.asarray(groups)[sel])
    gaps = gaps[gaps > 0]
    if len(gaps) >= 2:
        t = otsu_threshold(np.log(gaps))
        letter = float(np.exp(t)) if np.isfinite(t) else float(gaps.max())
    else:
        letter = float(gaps.max()) if len(gaps) else mode
    words = gaps[gaps > letter]
    word_hi = float(np.exp(tukey_upper(np.log(words)))) if len(words) else letter
    return PageMetrics(lo, hi, mode, letter, max(word_hi, letter), pitch)

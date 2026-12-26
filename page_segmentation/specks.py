"""Single specks of dirt on a scanned page.

A mark of print is never alone: a full stop, the dot of an "i", a prime or
the dots of an ellipsis stand beside a letter or beside another mark like
themselves. (Agrawal and Doermann, ICDAR 2011, judge small marks by their
distance to the sure letters; ScanTailor keeps a small mark that is near a
comparable or larger one.) A speck left on the page is a nuisance, a sign
lost from a formula an error: in doubt a mark stays.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = ["drop_specks", "lonely_marks"]


def lonely_marks(gray: np.ndarray, keep=()) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Labels, component statistics and the ids of the marks smaller than a
    letter with nothing comparable (at least half as large) within one and a
    half letters. `keep`: boxes (x0, y0, x1, y1) where nothing is touched."""
    level, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((gray <= level).astype(np.uint8), connectivity=8)
    w, h = stats[:, 2], stats[:, 3]
    letters = h[1:][(h[1:] >= 8) & (w[1:] >= 4)]
    if len(letters) < 100:
        return labels, stats, []  # no page of text
    size = float(np.median(letters))
    large = np.maximum(w, h).astype(float)
    large[0] = 0.0
    small = (large > 0) & (large < size / 2)
    rest = large >= size / 2
    # far from everything larger ...
    far = cv2.distanceTransform((~rest[labels]).astype(np.uint8), cv2.DIST_L2, 5)
    cx, cy = stats[:, 0] + w // 2, stats[:, 1] + h // 2
    reach = 1.5 * size
    ids = np.nonzero(small & (far[np.minimum(cy, gray.shape[0] - 1), np.minimum(cx, gray.shape[1] - 1)] > reach))[0]
    if not len(ids):
        return labels, stats, []
    x0, y0, x1, y1 = stats[:, 0], stats[:, 1], stats[:, 0] + w, stats[:, 1] + h
    tall = np.nonzero(h >= 2 * size)[0]
    tall = tall[tall > 0]
    out = []
    for i in ids:
        if any(a <= cx[i] < c and b <= cy[i] < d for a, b, c, d in keep):
            continue
        # ... and from any mark like itself
        dx = np.maximum(0, np.maximum(x0 - x1[i], x0[i] - x1))
        dy = np.maximum(0, np.maximum(y0 - y1[i], y0[i] - y1))
        near = (large >= large[i] / 2) & (np.hypot(dx, dy) <= reach) & small
        near[i] = False
        if near.any():
            continue
        # a row of dots (the rows left out of a matrix): two more of its size at its height
        like = small & (large >= large[i] / 1.5) & (large <= large[i] * 1.5) & (np.abs(y1 - y1[i]) <= large[i]) & (dx <= 8 * size)
        if np.count_nonzero(like) >= 3:  # (with itself)
            continue
        # the full stop after a tall bracket with an exponent
        t = tall[(y0[tall] <= cy[i]) & (cy[i] < y1[tall])]
        if len(t) and np.maximum(0, np.maximum(x0[t] - x1[i], x0[i] - x1[t])).min() <= 4 * size:
            continue
        out.append(int(i))
    return labels, stats, out


def drop_specks(gray: np.ndarray, keep=()) -> np.ndarray:
    """The page without its lonely marks (see `lonely_marks`), the paper
    around each put in its place; the same array if there are none."""
    labels, stats, ids = lonely_marks(gray, keep)
    if not ids:
        return gray
    out = gray.copy()
    H, W = gray.shape
    for i in ids:
        x, y, w, h = stats[i, :4]
        r = max(2, max(w, h) // 2)  # (with the grey rim of the speck)
        a, b, c, d = max(0, x - 2 * r), max(0, y - 2 * r), min(W, x + w + 2 * r), min(H, y + h + 2 * r)
        mine = cv2.dilate((labels[b:d, a:c] == i).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        mine &= (labels[b:d, a:c] == 0) | (labels[b:d, a:c] == i)
        around = gray[b:d, a:c][~mine & (labels[b:d, a:c] == 0)]
        out[b:d, a:c][mine] = np.median(around) if len(around) else 255
    return out

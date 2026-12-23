"""Where a displayed formula may be broken when it is wider than the screen.

Works on shapes alone. A formula breaks before a relation or operator sign
standing on its axis with clear paper on both sides, so roots and fractions
are never cut. Signs: "=" is two flat strokes one above the other, "-" a
flat stroke with nothing above or below it (else it is a fraction bar), "+"
a cross with empty corners. A minus in an exponent is off the axis; a sign
following another sign or an opening bracket belongs to its number.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["FormulaRow", "formula_rows", "break_row"]

SEPARATE, RELATION, OPERATOR, INSIDE = 0, 1, 2, 3  # the lower, the better the place to break


@dataclass(frozen=True)
class FormulaRow:
    box: tuple[int, int, int, int]
    cuts: tuple[tuple[int, int], ...] = ()  # (x, rank), page pixels, left to right


def _runs(empty: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of the True runs of a boolean array."""
    d = np.diff(np.concatenate([[0], empty.astype(np.int8), [0]]))
    return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


def _is_cross(m: np.ndarray) -> bool:
    h, w = m.shape
    if min(h, w) < 5 or not 0.5 <= w / h <= 2:
        return False
    q, r = h // 4, w // 4
    corners = m[:q, :r].any() or m[:q, -r:].any() or m[-q:, :r].any() or m[-q:, -r:].any()
    # one full stroke across and one down
    return not corners and m[q:h - q].mean(axis=1).max() > 0.8 and m[:, r:w - r].mean(axis=0).max() > 0.8


def _bracket(m: np.ndarray, char_h: float) -> int:
    """+1 for an opening, -1 for a closing bracket, else 0: a tall narrow
    stroke whose middle bulges to the left or to the right."""
    h, w = m.shape
    if h < char_h or w * 2 > h or w < 3:
        return 0
    xs = np.arange(w)

    def centre(rows):
        n = rows.sum()
        return (rows.sum(axis=0) * xs).sum() / n if n else np.nan

    q = max(1, h // 5)
    ends = (centre(m[:q]) + centre(m[-q:])) / 2
    bulge = (ends - centre(m[2 * h // 5:3 * h // 5 + 1])) / w
    # a bracket is one thin stroke at every height
    if not np.isfinite(bulge) or abs(bulge) < 0.2 or max(e - s for r in m for s, e in _runs(r) or [(0, 0)]) > 0.8 * w:
        return 0
    return 1 if bulge > 0 else -1


def _parts(labels: np.ndarray) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """(box, mask) of every component of a crop."""
    out = []
    for c in np.unique(labels[labels > 0]):
        ys, xs = np.nonzero(labels == c)
        b = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        out.append((b, labels[b[1]:b[3], b[0]:b[2]] == c))
    return out


def _signs(parts, char_h: float, reach: float = np.inf) -> list[tuple[int, int, float, int]]:
    """The signs among `parts` as (x0, x1, centre y, rank). Ink over or under
    a stroke farther away than `reach` does not count (another row's)."""
    signs = []
    flat = [b for b, _ in parts if b[2] - b[0] >= 2.5 * (b[3] - b[1]) and b[2] - b[0] >= char_h / 2]
    for b, m in parts:
        near = [o for o, _ in parts if o != b and min(o[2], b[2]) - max(o[0], b[0]) > 0
                and max(o[1] - b[3], b[1] - o[3]) <= reach]
        if b in flat:
            if not near:
                signs.append((b[0], b[2], (b[1] + b[3]) / 2, OPERATOR))
            elif len(near) == 1 and near[0] in flat and b[1] < near[0][1]:
                o = near[0]
                width = max(o[2], b[2]) - min(o[0], b[0])
                if min(o[2], b[2]) - max(o[0], b[0]) >= 0.8 * width and o[3] - b[1] <= width:
                    signs.append((min(b[0], o[0]), max(b[2], o[2]), (b[1] + o[3]) / 2, RELATION))
        elif not near and min(m.shape) >= char_h / 2 and _is_cross(m):  # not a multiplication dot
            signs.append((b[0], b[2], (b[1] + b[3]) / 2, OPERATOR))
    return signs


def _cuts(labels: np.ndarray, x0: int, char_h: float) -> tuple[tuple[int, int], ...]:
    """Break places of one row; `labels` is its crop, starting at page column `x0`."""
    parts = _parts(labels)
    signs = _signs(parts, char_h)
    if not signs:
        return ()
    # the axis: the equals signs', else the widest sign's (exponents are small)
    eq = [s[2] for s in signs if s[3] == RELATION]
    axis = float(np.median(eq)) if eq else max(signs, key=lambda s: s[1] - s[0])[2]
    signs = sorted(s for s in signs if abs(s[2] - axis) <= char_h / 4)
    clear = _runs(~(labels > 0).any(axis=0))
    brackets = [(b, _bracket(m, char_h)) for b, m in parts]

    def last_before(x):
        return max((b for b, _ in parts if b[2] <= x), key=lambda b: b[2], default=None)

    cuts, beside = [], []
    for s in signs:
        left = next((r for r in clear if r[1] == s[0]), None)
        right = next((r for r in clear if r[0] == s[1]), None)
        if left is None or right is None or left[0] == 0:
            continue
        beside += [left[1] - left[0], right[1] - right[0]]
        before = last_before(left[0])
        if before is None or any(o[0] <= before[0] and before[2] <= o[1] for o in signs) \
                or any(b == before and k == 1 for b, k in brackets):
            continue
        depth = sum(k for b, k in brackets if b[2] <= s[0])
        cuts.append(((left[0] + left[1]) // 2, INSIDE if depth > 0 else s[3]))
    # two formulas in one row: a comma or semicolon (a small mark all below
    # the axis) and a space wider than any beside a sign
    for a, b in clear:
        mark = last_before(a)
        if beside and a > 0 and b < labels.shape[1] and b - a > max(beside) and mark is not None \
                and mark[2] - mark[0] < char_h / 2 and mark[1] > axis:
            cuts = [c for c in cuts if not a <= c[0] <= b] + [((a + b) // 2, SEPARATE)]
    return tuple((x0 + x, rank) for x, rank in sorted(set(cuts)))


def formula_rows(labels: np.ndarray, box, char_h: float) -> list[FormulaRow]:
    """The printed rows of the formula in `box` with their break places.

    `labels` is the page's component map without the ink of text lines.
    Rows are apart by more than half a letter (the parts of a fraction are
    closer). Rows set tighter show by their signs: signs more than a letter
    apart in height stand on different axes, and the rows part where the
    least ink lies between (signs inside a fraction do not count). When too much ink lies there, the row gets no
    break places: a cut would mix the two.
    """
    x0, y0, x1, y1 = (int(v) for v in box)
    crop = labels[y0:y1, x0:x1]
    ink = (crop > 0).sum(axis=1)
    if not ink.any():
        return []
    edges = [0]
    for a, b in _runs(ink == 0):
        if 0 < a and b < len(ink) and b - a > char_h / 2:
            edges.append((a + b) // 2)
    edges.append(len(ink))
    k = 1
    while k < len(edges) - 1:  # specks and accents are no rows
        up = np.count_nonzero(ink[edges[k - 1]:edges[k]])
        down = np.count_nonzero(ink[edges[k]:edges[k + 1]])
        if min(up, down) < char_h / 2:
            del edges[k]
        else:
            k += 1
    rows = []
    for a, b in zip(edges, edges[1:]):
        axes: list[list[float]] = []
        parts = _parts(crop[a:b])
        bars = [o for o, _ in parts if o[2] - o[0] >= 2.5 * (o[3] - o[1])]

        def in_fraction(s):  # a clearly wider bar over or under it (a denominator can hold a fraction)
            return any(2 * (min(o[2], s[1]) - max(o[0], s[0])) >= s[1] - s[0] and o[2] - o[0] > 1.5 * (s[1] - s[0])
                       and abs((o[1] + o[3]) / 2 - s[2]) <= 3 * char_h for o in bars)

        for cy in sorted(s[2] for s in _signs(parts, char_h, reach=char_h / 2) if not in_fraction(s)):
            if axes and cy - axes[-1][-1] <= char_h:
                axes[-1].append(cy)
            else:
                axes.append([cy])
        inner, mixed = [a], False
        for up, down in zip(axes, axes[1:]):
            lo, hi = a + int(up[-1]) + 1, a + int(down[0])
            least = int(ink[lo:hi].min())
            at = lo + np.nonzero(ink[lo:hi] == least)[0]
            if least > char_h / 2:  # more than a speck or a tail
                mixed = True
            else:
                inner.append(int(at[len(at) // 2]))
        for p, q in zip(inner, inner[1:] + [b]):
            part = crop[p:q]
            cols = np.nonzero((part > 0).any(axis=0))[0]
            if len(cols) == 0:
                continue
            c0, c1 = int(cols[0]), int(cols[-1]) + 1
            cuts = () if mixed else _cuts(part[:, c0:c1], x0 + c0, char_h)
            rows.append(FormulaRow((x0 + c0, y0 + p, x0 + c1, y0 + q), cuts))
    return rows


def break_row(row: FormulaRow, avail: float) -> list[tuple[int, int, int, int]]:
    """Cut a row into pieces at most `avail` page pixels wide where possible.

    Of the places that fit, the best rank wins, the last one of that rank;
    but a piece shorter than half the width is left only for want of others.
    """
    x0, y0, x1, y1 = row.box
    out = []
    while x1 - x0 > avail:
        fits = [c for c in row.cuts if x0 < c[0] <= x0 + avail]
        if fits:
            long = [c for c in fits if c[0] - x0 >= avail / 2] or fits
            best = min(r for _, r in long)
            x = max(c for c, r in long if r == best)
        else:  # nothing fits: the shortest piece there is, to be shrunk
            later = [c[0] for c in row.cuts if c[0] > x0]
            if not later:
                break
            x = min(later)
        out.append((x0, y0, x, y1))
        x0 = x
    return out + [(x0, y0, x1, y1)]

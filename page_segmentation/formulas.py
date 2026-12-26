"""Where a displayed formula may be broken when it is wider than the screen.

Works on shapes alone. A formula breaks before a relation or operator sign
standing on its axis with clear paper on both sides, so roots and fractions
are never cut, and no row ends inside a brace. Signs: "=" is two flat strokes one above the other, "-" a
flat stroke with nothing above or below it (else it is a fraction bar), "+"
a cross with empty corners, "<" and ">" two strokes meeting in a point. A minus in an exponent is off the axis; a sign
following another sign or an opening bracket belongs to its number.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["FormulaRow", "formula_rows", "break_row"]

SEPARATE, RELATION, OPERATOR, INSIDE = 0, 1, 2, 3  # the lower, the better the place to break
# signs of the script size are 0.6-0.8 of the "=" of their row wide, full "+" and "-" 0.8 or more
# (four books); an "=" compares with its like, between 0.7 and 1
WAVE = 0.03  # the strokes of "=" stray up to 0.014 of their width from a line, those of "~" 0.047 or more
SCRIPT = {RELATION: 0.85, OPERATOR: 0.8}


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


def _is_angle(m: np.ndarray) -> bool:
    """"<" or ">": two straight strokes that meet in a point at mid-height,
    each height crossed once, the ends as far out as the point is in."""
    h, w = m.shape
    if min(h, w) < 5 or not 0.6 <= w / h <= 1.7:
        return False
    runs = [_runs(r) for r in m]
    if any(len(r) != 1 for r in runs):
        return False
    x = np.array([(r[0][0] + r[0][1]) / 2 for r in runs])
    if x[0] < x[h // 2]:
        x = w - x
    # the ends right, the point left, both strokes straight
    y = np.abs(np.arange(h) - (h - 1) / 2) / ((h - 1) / 2)
    k, x0 = np.polyfit(y, x, 1)
    return k > 0.5 * w and np.abs(x - (k * y + x0)).max() <= 0.15 * w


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
    ys, xs = np.nonzero(labels)
    if len(ys) == 0:
        return []
    c = labels[ys, xs]
    order = np.argsort(c, kind="stable")
    c, ys, xs = c[order], ys[order], xs[order]
    first = np.concatenate([[0], np.nonzero(np.diff(c))[0] + 1])
    last = np.append(first[1:], len(c)) - 1
    left, right = np.minimum.reduceat(xs, first), np.maximum.reduceat(xs, first)
    out = []
    for n, x0, y0, x1, y1 in zip(c[first], left, ys[first], right, ys[last]):
        b = (int(x0), int(y0), int(x1) + 1, int(y1) + 1)
        out.append((b, labels[b[1]:b[3], b[0]:b[2]] == n))
    return out


def _uprights(parts, char_h: float) -> list[tuple[int, int]]:
    """(top, bottom) of the tall narrow strokes: braces, brackets, bars.

    Large braces are often printed in pieces, one under the other: the first
    curves at its top only, the last at its bottom only, both to one side.
    The brackets of rows set tightly also stand under each other, but each
    curves at both ends."""
    def hook(rows, middle):  # to which side does this end curve?
        x = np.arange(rows.shape[1])
        c = [(r.sum(axis=0) * x).sum() / max(r.sum(), 1) for r in (rows, middle)]
        off = (c[0] - c[1]) / rows.shape[1]
        return 0 if abs(off) < 0.2 else 1 if off > 0 else -1

    chains: list[tuple[list[int], list[tuple[int, int]]]] = []
    for b, m in sorted(parts, key=lambda o: o[0][1]):
        h, w = m.shape
        if h < max(char_h, 2 * w):
            continue
        q = max(1, h // 5)
        middle = m[2 * h // 5:3 * h // 5 + 1]
        ends = hook(m[:q], middle), hook(m[-q:], middle)
        for c, hooks in chains:
            if min(b[2], c[2]) > max(b[0], c[0]) and 0 <= b[1] - c[3] <= char_h / 2:
                c[:] = [min(b[0], c[0]), c[1], max(b[2], c[2]), b[3]]
                hooks.append(ends)
                break
        else:
            chains.append((list(b), [ends]))
    out = [(b[1], b[3]) for b, m in parts if m.shape[0] >= max(char_h, 2 * m.shape[1])]
    for c, hooks in chains:
        (top, below), (above, bottom) = hooks[0], hooks[-1]
        if len(hooks) > 1 and top == bottom != 0 and below != top and above != top:
            out.append((c[1], c[3]))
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
        elif not near and min(m.shape) >= char_h / 2 and _is_angle(m):
            signs.append((b[0], b[2], (b[1] + b[3]) / 2, RELATION))
        elif not near and min(m.shape) >= char_h / 2 and _is_cross(m):  # not a multiplication dot
            signs.append((b[0], b[2], (b[1] + b[3]) / 2, OPERATOR))
    return signs


def _wave(m: np.ndarray) -> float:
    """How far a flat stroke strays from a straight line, in its widths."""
    ink = m.any(axis=0)
    x = np.nonzero(ink)[0]
    if len(x) < 3:
        return 0.0
    y = (m * np.arange(m.shape[0])[:, None]).sum(axis=0)[ink] / m.sum(axis=0)[ink]
    return float(np.sqrt(np.mean((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2))) / m.shape[1]


def _full_size(signs, parts):
    """Without the signs of the script size: they stand in limits and
    exponents, not on an axis of their own. The "=" gives the full size
    ("<" and "~" are often set wider), else the widest sign."""
    def equals(s):
        strokes = [m for b, m in parts if s[0] <= b[0] < s[1] and b[2] <= s[1] and abs(b[1] - s[2]) <= s[1] - s[0]
                   and b[2] - b[0] >= 2.5 * (b[3] - b[1])]
        return s[3] == RELATION and len(strokes) >= 2 and max(_wave(m) for m in strokes) < WAVE
    full = max([s[1] - s[0] for s in signs if equals(s)] or [s[1] - s[0] for s in signs] or [0])
    return [s for s in signs if s[1] - s[0] >= SCRIPT[s[3]] * full]


def _cuts(labels: np.ndarray, x0: int, char_h: float) -> tuple[tuple[int, int], ...]:
    """Break places of one row; `labels` is its crop, starting at page column `x0`."""
    parts = _parts(labels)
    signs = _full_size(_signs(parts, char_h), parts)
    if signs:
        # the axis: the equals signs', else the widest sign's (exponents are small)
        eq = [s[2] for s in signs if s[3] == RELATION]
        axis = float(np.median(eq)) if eq else max(signs, key=lambda s: s[1] - s[0])[2]
        signs = sorted(s for s in signs if abs(s[2] - axis) <= char_h / 4)
    else:  # a list: the middle of its letters
        letters = [(b[1] + b[3]) / 2 for b, _ in parts if b[3] - b[1] >= 0.75 * char_h]
        if not letters:
            return ()
        axis = float(np.median(letters))
    clear = _runs(~(labels > 0).any(axis=0))
    brackets = [(b, _bracket(m, char_h)) for b, m in parts]

    def last_before(x):
        return max((b for b, _ in parts if b[2] <= x), key=lambda b: b[2], default=None)

    def depth(x):
        return sum(k for b, k in brackets if b[2] <= x)

    def on_axis(x0, x1):  # letters or a fraction bar; not the cells of a matrix
        return any(b[0] < x1 and b[2] > x0 and b[1] <= axis + char_h / 4 and b[3] >= axis - char_h / 4 for b, _ in parts)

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
        cuts.append(((left[0] + left[1]) // 2, INSIDE if depth(s[0]) > 0 else s[3]))
    # two formulas in one row: a comma or semicolon (a small mark all below
    # the axis) and a space wider than any beside a sign, or words between
    # them ("or simply") with a space of two letters
    def small(b):
        return b is not None and 2 * (b[2] - b[0]) < char_h and b[3] - b[1] < 0.75 * char_h and b[1] > axis

    def is_sign(b):  # "=", "+" and the strokes of a "±" too
        if any(o[0] <= b[0] and b[2] <= o[1] for o in signs):
            return True
        near = [o for o, _ in parts if min(o[2], b[2]) > max(o[0], b[0])]
        bar = any(0 <= b[1] - o[3] <= char_h for o in near) and any(0 <= o[1] - b[3] <= char_h for o in near)
        return b[2] - b[0] >= 2.5 * (b[3] - b[1]) and not bar

    wide = max(beside, default=char_h)
    spaces = [(a, b) for a, b in clear if a > 0 and b < labels.shape[1] and b - a > wide and depth(b) <= 0]
    found = []
    for a, b in spaces:
        mark = last_before(a)
        after = min((o for o, _ in parts if o[0] >= b), key=lambda o: o[0])
        if mark is None or is_sign(mark) or small(after):
            continue  # an ellipsis stays with what it goes on from
        dot = last_before(mark[0])  # a comma may end an ellipsis; its last dot does not
        ends = small(mark) and not (small(dot) and 2 * (mark[3] - mark[1]) < 3 * (dot[3] - dot[1]))
        words = signs and b - a > 2 * max(wide, char_h) and on_axis(a - char_h, a) and on_axis(b, b + char_h)
        if ends or words:
            found.append((a, b))
    if signs or 2 * len(found) > len(spaces):  # else a table: its columns stay together
        for a, b in found:
            cuts = [c for c in cuts if not a <= c[0] <= b] + [((a + b) // 2, SEPARATE)]
    return tuple((x0 + x, rank) for x, rank in sorted(set(cuts)))


def formula_rows(labels: np.ndarray, box, char_h: float) -> list[FormulaRow]:
    """The printed rows of the formula in `box` with their break places.

    `labels` is the page's component map without the ink of text lines.
    Rows are apart by more than half a letter (the parts of a fraction are
    closer). Rows set tighter show by their signs: signs more than a letter
    apart in height stand on different axes, and the rows part where the
    least ink lies between (signs inside a fraction, in the cells of a binomial
    or matrix, or of the script size do not count). When too much ink lies there, the row gets no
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
    uprights = _uprights(_parts(crop), char_h)

    def through(y):  # a brace belongs to all its rows; the tail of a letter ends soon
        return any(min(y - t, e - y) > char_h / 2 for t, e in uprights)

    edges = [y for y in edges if not through(y)]
    rows = []
    for a, b in zip(edges, edges[1:]):
        axes: list[list[float]] = []
        parts = _parts(crop[a:b])
        bars = [o for o, _ in parts if o[2] - o[0] >= 2.5 * (o[3] - o[1])]

        def in_fraction(s):  # a clearly wider bar over or under it (a denominator can hold a fraction)
            return any(2 * (min(o[2], s[1]) - max(o[0], s[0])) >= s[1] - s[0] and o[2] - o[0] > 1.5 * (s[1] - s[0])
                       and abs((o[1] + o[3]) / 2 - s[2]) <= 3 * char_h for o in bars)

        signs = _full_size(_signs(parts, char_h, reach=char_h / 2), parts)
        brackets = [(o, _bracket(m, char_h)) for o, m in parts]

        def in_cell(s):
            """Above or below the middle of the bracket around it (a binomial, a matrix)?"""
            off = [(o, k) for o, k in brackets if k and o[1] < s[2] < o[3]
                   and abs((o[1] + o[3]) / 2 - s[2]) > char_h / 2]
            return any(k > 0 and o[2] <= s[0] for o, k in off) and any(k < 0 and o[0] >= s[1] for o, k in off)

        for cy in sorted(s[2] for s in signs if not in_fraction(s) and not in_cell(s)):
            if axes and cy - axes[-1][-1] <= char_h:
                axes[-1].append(cy)
            else:
                axes.append([cy])
        inner, mixed = [a], False
        for up, down in zip(axes, axes[1:]):
            lo, hi = a + int(up[-1]) + 1, a + int(down[0])
            least = int(ink[lo:hi].min())
            at = lo + np.nonzero(ink[lo:hi] == least)[0]
            if least > char_h / 2 or through(int(at[len(at) // 2])):  # more than a speck or a tail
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
    but a piece shorter than half the width is left only for want of others,
    and then the longest of them.
    """
    x0, y0, x1, y1 = row.box
    out = []
    while x1 - x0 > avail:
        fits = [c for c in row.cuts if x0 < c[0] <= x0 + avail]
        if fits:
            # (of short pieces the longest: "d. 1" before a wide fraction, not "d." and "1")
            long = [c for c in fits if c[0] - x0 >= avail / 2] or fits[-1:]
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

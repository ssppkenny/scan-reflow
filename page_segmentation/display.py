"""Pages to look at rather than to read: covers, title pages, plates, empty
pages. They are better shown as printed than reflowed."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from page_segmentation.textlayout import PageLayout

__all__ = ["Usual", "full_lines", "usual_page", "is_display"]


@dataclass(frozen=True)
class Usual:
    """What a page of running text has in this book."""
    words: float
    x_height: float


def full_lines(layout: PageLayout) -> int:
    """Lines of running text: they reach the right edge of their block, and
    the next line begins at its left edge (both to an x-height)."""
    n = 0
    for r in layout.regions:
        if not r.is_text or len(r.lines) < 2:
            continue
        right = max(ln.box[2] for ln in r.lines)
        left = float(np.median([ln.box[0] for ln in r.lines]))
        n += sum(len(a.words) > 1 and right - a.box[2] <= a.x_height and abs(b.box[0] - left) <= b.x_height
                 for a, b in zip(r.lines, r.lines[1:]))
    return n


def _words(layout: PageLayout) -> tuple[int, float]:
    sizes = [ln.x_height for r in layout.regions if r.is_text for ln in r.lines for _ in ln.words]
    return len(sizes), float(np.median(sizes)) if sizes else 0.0


def usual_page(layouts: Sequence[PageLayout]) -> Usual | None:
    """The medians over sample pages, None without any running text."""
    found = [_words(x) for x in layouts if full_lines(x) >= 3]
    return Usual(*(float(np.median(v)) for v in zip(*found))) if found else None


def is_display(layout: PageLayout, usual: Usual | None) -> bool:
    """No paragraph (less than three full lines), and besides few words, less
    than a quarter of a usual page, or only specks, less than half the usual
    letters' size. (A table of contents or an index has many words.)"""
    if full_lines(layout) >= 3:
        return False
    words, size = _words(layout)
    if usual is None:
        return words == 0
    return 4 * words < usual.words or 2 * size < usual.x_height

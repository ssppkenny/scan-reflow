"""A line of text the detector boxed as two formulas stays one line."""

import numpy as np

from page_segmentation.layout import Region
from page_segmentation.textlayout import analyze_page


def _write(img, x0, x1, base):
    """Words of six letters from x0 to x1, the spaces uneven as in print."""
    x, gaps = x0, np.random.default_rng(base)
    while x + 6 * 16 <= x1:
        for _ in range(6):
            img[base - 22 : base, x : x + 12] = 0
            x += 16
        x += int(gaps.integers(10, 21))


def test_both_halves_go_to_the_same_paragraph():
    img = np.full((900, 1100), 255, np.uint8)
    for base in range(100, 351, 50):
        _write(img, 100 if base in (100, 600) else 60, 1040, base)
    _write(img, 100, 1040, 400)  # the first line of the next paragraph
    for base in range(450, 701, 50):
        _write(img, 100 if base in (100, 600) else 60, 1040, base)
    cut = next(x for x in range(520, 700) if (img[378:400, x - 9 : x] == 255).all())  # between two words
    regions = [Region((50, 70, 1050, 360), "text", 0.9), Region((50, 420, 1050, 710), "text", 0.9),
               Region((90, 372, cut, 408), "formula", 0.4), Region((cut, 366, 1050, 402), "formula", 0.4)]
    layout, _labels = analyze_page(img, regions)
    rows = [line.box for r in layout.regions if r.is_text for line in r.lines if line.box[1] < 400 < line.box[3] + 5]
    assert len(rows) == 1
    assert rows[0][0] <= 105 and rows[0][2] >= 930

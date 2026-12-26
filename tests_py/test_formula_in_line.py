"""Formulas that stand inside a line of text are no blocks of their own."""

import numpy as np

from page_segmentation.formulas import FormulaRow, break_row
from page_segmentation.layout import Region
from page_segmentation.textlayout import analyze_page


def _words(img, x0, x1, base):
    x, gaps = x0, np.random.default_rng(base)
    while x + 6 * 16 <= x1:
        for _ in range(6):
            img[base - 22 : base, x : x + 12] = 0
            x += 16
        x += int(gaps.integers(10, 21))
    return x


def _page(gap, tall=False):
    """Paragraph, a line with a tall formula in the middle, paragraph."""
    img = np.full((1000, 1100), 255, np.uint8)
    for base in range(100, 351, 50):
        _words(img, 100 if base == 100 else 60, 1040, base)
    x0 = _words(img, 60, 420, 470) if gap else 440  # the formula's line: words, the formula, words
    for x in range(x0, x0 + 64, 16):
        img[448:470, x : x + 12] = 0
    x = x0 + 70  # a fraction as its exponent
    img[414:417, x : x + 60] = 0
    img[386:408, x + 23 : x + 35] = 0
    img[423:445, x + 15 : x + 27] = 0
    img[423:445, x + 33 : x + 45] = 0
    if tall:
        img[364:484, x + 64 : x + 68] = 0  # the bar of a norm
    if gap:
        _words(img, x + 82, 1040, 470)
    for base in range(550, 801, 50):
        _words(img, 100 if base == 550 else 60, 1040, base)
    return img, (x0 - 6, 360 if tall else 376, x + 72, 488 if tall else 484)


def _regions(gap, formula):
    lines = [Region((50, 440, 1050, 478), "formula", 0.4)] if gap else []  # (as the detector boxed it)
    return [Region((50, 70, 1050, 360), "text", 0.9), Region((50, 520, 1050, 810), "text", 0.9),
            Region(formula, "formula", 0.5), *lines]


def test_a_formula_with_words_on_both_sides_stands_in_their_line():
    img, box = _page(True)
    layout, _labels = analyze_page(img, _regions(True, box))
    assert not [r for r in layout.regions if r.kind == "formula"]
    line = [ln for r in layout.regions for ln in r.lines if ln.box[1] <= 460 <= ln.box[3]]
    assert len(line) == 1 and line[0].box[0] <= 60 and line[0].box[2] >= 930


def test_ink_too_tall_for_a_line_is_not_lost():
    img, box = _page(True, tall=True)
    layout, _labels = analyze_page(img, _regions(True, box))
    assert [r.box for r in layout.regions if r.kind == "formula" and r.box[0] <= box[2] - 8 and r.box[2] >= box[2] - 4]


def test_a_display_formula_stays_a_block():
    img, box = _page(False)
    layout, _labels = analyze_page(img, _regions(False, box))
    assert [r.kind for r in layout.regions].count("formula") == 1


def test_short_pieces_before_a_wide_one_stay_together():
    row = FormulaRow((0, 0, 2000, 100), ((80, 0), (130, 1), (1500, 0)))
    assert [q[0] for q in break_row(row, 1000)] == [0, 130, 1500]

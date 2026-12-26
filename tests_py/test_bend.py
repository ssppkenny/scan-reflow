"""Lines that bend only at their start, near the binding (straighten.py)."""

import numpy as np

from page_segmentation.straighten import _bend_displacement, _dewarped


def _page(bent_rows=0, drop=14, gap=False, indented=()):
    """24 lines of letters 20 px high; the first 200 px of the top lines sink."""
    img = np.full((1300, 1200), 255, np.uint8)
    rng = np.random.default_rng(1)
    for row in range(24):
        base, x = 80 + 50 * row, 300 if row in indented else 100
        while x < 1080:
            for _ in range(int(rng.integers(3, 9))):
                if gap and row % 3 == 0 and 500 < x < 640:
                    x += 18
                    continue
                dy = round(drop * max(0.0, 1 - (x - 100) / 200)) if row < bent_rows else 0
                tail = 7 if rng.random() < 0.1 else 0  # p, y
                img[base - 20 + dy : base + dy + tail, x : x + 12] = 0
                x += 18
            x += 16
    return img


def _spread(img, rows):
    """Largest difference of the letters' feet within a line."""
    out = []
    for row in range(rows):
        base = 80 + 50 * row
        band = img[base - 24 : base + 24] < 128
        cols = np.nonzero(band.any(axis=0))[0]
        feet = np.array([np.nonzero(band[:, c])[0].max() for c in cols])
        out.append(np.median(feet[cols < 160]) - np.median(feet[cols > 400]))
    return float(np.median(np.abs(out)))


def test_a_straight_page_is_left_alone():
    assert _bend_displacement(_page()) is None
    assert _bend_displacement(_page(gap=True)) is None


def test_lines_bent_at_their_start_are_straightened():
    for gap in (False, True):
        img = _page(bent_rows=10, gap=gap)
        assert _spread(img, 10) >= 8
        out, _lines = _dewarped(img, img)
        assert _spread(out, 10) <= 4


def test_the_straight_part_of_the_page_does_not_move():
    d = _bend_displacement(_page(bent_rows=10))
    assert np.abs(d[:, 500:]).max() <= 1
    assert np.abs(d[900:]).max() <= 1


def test_one_bent_line_is_no_bent_page():
    assert _bend_displacement(_page(bent_rows=1)) is None


def test_the_first_line_follows_the_lines_below():
    """Hardly any line near it has letters at the bend."""
    img = _page(bent_rows=10, indented=(1, 2, 3))
    assert _spread(img, 1) >= 8
    out, _lines = _dewarped(img, img)
    assert _spread(out, 1) <= 4

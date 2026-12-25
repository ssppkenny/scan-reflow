"""Reflowed pages cut into screens."""

import numpy as np

from page_segmentation.reflow import Placement, ReflowResult
from page_segmentation.screens import cut_screens, screen_image, screen_with


def _page(tops, height=20, block=None):
    """Rows of three words, 100 pixels wide, tops as given; `block`: the box of a picture at the end."""
    out = [Placement(0, li, wi, (0, 0, 1, 1), (3 + 30 * wi, y, 28 + 30 * wi, y + height))
           for li, y in enumerate(tops) for wi in range(3)]
    if block:
        out.append(Placement(1, -1, -1, (0, 0, 1, 1), block))
    return ReflowResult(100, max(p.dst[3] for p in out) + 3, out)


def test_rows_are_never_divided_and_none_is_lost():
    res = _page([3 + 30 * k for k in range(10)])
    for height in (40, 75, 100, 1000):
        screens = cut_screens(res, height)
        assert [p for s in screens for p in s.placements] == res.placements
        assert all(len(s.placements) % 3 == 0 and s.bottom - s.top <= height - 6 for s in screens)
    assert len(cut_screens(res, 1000)) == 1
    assert len(cut_screens(res, 75)) == 5  # two rows of 20 with their distance: 50; three: 80


def test_rows_touching_each_other_are_told_apart():
    res = _page([3 + 18 * k for k in range(6)])  # descenders reach 2 pixels into the next row
    screens = cut_screens(res, 50)
    assert [len(s.placements) for s in screens] == [6, 6, 6]
    image = np.zeros((res.height, 100), np.uint8)
    out = screen_image(image, screens[0], 50)
    assert out.shape == (50, 100) and (out[:3] == 255).all() and (out[3 + 38:] == 255).all()


def test_a_tall_picture_is_made_to_fit():
    res = _page([3], block=(0, 30, 100, 330))
    screens = cut_screens(res, 100)
    assert len(screens) == 2
    out = screen_image(np.zeros((res.height, 100), np.uint8), screens[1], 100)
    assert out.shape == (100, 100) and 0 < (out == 0).any(axis=0).sum() < 40  # narrower, the whole of it


def test_the_place_is_found_again_at_another_size():
    small, large = _page([3 + 30 * k for k in range(10)]), _page([3 + 60 * k for k in range(10)], height=40)
    before = cut_screens(small, 100)
    after = cut_screens(large, 100)
    for s in before:
        k = screen_with(after, list(s.place))  # (a list, as read from the settings file)
        assert s.place in [(p.region, p.line, p.word) for p in after[k].placements]
    assert screen_with(after, (9, 9, 9)) == 0

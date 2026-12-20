import numpy as np
import pytest
import cv2

from page_segmentation import (
    filter_enclosed,
    rectangles_from_components,
    remove_enclosed,
    segment_page,
)


def blank(h=100, w=100):
    return np.full((h, w), 255, dtype=np.uint8)


def outline(img, l, t, r, b, thickness=1):
    # thickness=1: the stroke stays inside the inclusive corner, so the
    # component stats are exactly (l, t, r, b) under the exclusive
    # right/bottom convention.
    # cv2.rectangle takes (x, y) corners, inclusive.
    cv2.rectangle(img, (l, t), (r - 1, b - 1), 0, thickness)
    return img


# --- pure rectangle filtering (no cv2 image needed) ---

def test_remove_enclosed_inner_only():
    rects = [(0, 10, 0, 10), (1, 9, 1, 9), (20, 30, 20, 30)]
    assert remove_enclosed(rects) == [(0, 10, 0, 10), (20, 30, 20, 30)]
    assert filter_enclosed(rects) == [0, 2]


def test_remove_enclosed_all_nesting_levels():
    rects = [(0, 30, 0, 30), (5, 25, 5, 25), (10, 20, 10, 20)]
    assert remove_enclosed(rects) == [(0, 30, 0, 30)]


def test_disjoint_and_overlapping_kept():
    rects = [(0, 10, 0, 10), (5, 15, 5, 15), (20, 30, 20, 30)]
    assert remove_enclosed(rects) == rects


def test_identical_duplicates_removed_once():
    rects = [(0, 10, 0, 10), (0, 10, 0, 10)]
    assert remove_enclosed(rects) == [(0, 10, 0, 10)]


def test_empty_and_single():
    assert remove_enclosed([]) == []
    assert remove_enclosed([(0, 1, 0, 1)]) == [(0, 1, 0, 1)]


# --- connected components on synthetic pages ---

def test_rectangles_from_components_converts_stats():
    img = blank()
    outline(img, 10, 10, 40, 40)
    outline(img, 60, 10, 80, 30)
    assert rectangles_from_components(img) == [(10, 40, 10, 40), (60, 80, 10, 30)]


def test_blank_page_has_no_components():
    assert rectangles_from_components(blank()) == []
    assert segment_page(blank()) == []


def test_segment_page_removes_enclosed_inner():
    img = blank()
    outline(img, 10, 10, 50, 50)          # outer frame
    cv2.rectangle(img, (20, 20), (29, 29), 0, -1)  # filled blob in the hole
    outline(img, 60, 60, 90, 90)          # separate frame
    assert rectangles_from_components(img) == [
        (10, 50, 10, 50),
        (20, 30, 20, 30),
        (60, 90, 60, 90),
    ]
    assert segment_page(img) == [(10, 50, 10, 50), (60, 90, 60, 90)]


def test_segment_page_nested_frames_keep_only_outermost():
    img = blank()
    outline(img, 10, 10, 90, 90)
    outline(img, 30, 30, 70, 70)
    cv2.rectangle(img, (45, 45), (54, 54), 0, -1)
    assert segment_page(img) == [(10, 90, 10, 90)]


def test_bgr_input_accepted():
    img = cv2.cvtColor(blank(), cv2.COLOR_GRAY2BGR)
    outline(img, 10, 10, 40, 40)
    assert rectangles_from_components(img) == [(10, 40, 10, 40)]


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        rectangles_from_components(np.zeros((10, 10), dtype=np.float32))
    with pytest.raises(ValueError):
        rectangles_from_components(np.zeros((10, 10, 4), dtype=np.uint8))

"""Signs taller than a line stay in the line they stand in (zorich_old2, page 428)."""
import cv2
import numpy as np

from page_segmentation.layout import Region
from page_segmentation.textlayout import analyze_page


def _letters(img, x, y, n, h=20):
    for k in range(n):
        cv2.rectangle(img, (x + 18 * k, y - h), (x + 18 * k + 11, y), 0, 3)


def _page(right=True):
    """Lines of text; in the third one a root over a fraction."""
    img = np.full((700, 900), 255, np.uint8)
    for y in (100, 150, 340, 390, 440, 490, 540):
        for x in range(80, 780, 110):
            _letters(img, x, y, 5)
    y = 245
    for x in range(80, 400, 110):
        _letters(img, x, y, 5)
    root = np.array([[410, y - 25], [420, y - 25], [432, y + 40], [455, y - 60], [520, y - 60]])
    cv2.polylines(img, [root], False, 0, 3)
    _letters(img, 475, y - 25, 1)
    cv2.line(img, (468, y - 10), (510, y - 10), 0, 3)
    _letters(img, 475, y + 25, 1)
    if right:
        for x in range(540, 780, 110):
            _letters(img, x, y, 5)
    return img


def _placed(img):
    layout, labels = analyze_page(img, [Region((70, 70, 830, 560), "text", 0.9)])
    root = labels[245 + 38, 425:440].max() - 1
    lines = [ln for r in layout.regions for ln in r.lines
             if any(root in g.components for w in ln.words for g in w.glyphs)]
    return root, lines


def test_a_root_taller_than_a_line_is_kept():
    root, lines = _placed(_page())
    assert root >= 0
    assert len(lines) == 1
    assert lines[0].box[0] < 100 and lines[0].box[2] > 700  # in the line around it


def test_a_frame_around_lines_is_left_out():
    img = np.full((700, 900), 255, np.uint8)
    for y in range(100, 600, 50):
        for x in range(80, 780, 110):
            _letters(img, x, y, 5)
    cv2.rectangle(img, (295, 165), (508, 312), 0, 2)
    layout, labels = analyze_page(img, [Region((70, 70, 830, 580), "text", 0.9)])
    frame = labels[165, 400] - 1
    assert not any(frame in g.components for r in layout.regions for ln in r.lines for w in ln.words for g in w.glyphs)

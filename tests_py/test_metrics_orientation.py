"""Tests for measured page statistics, threshold-free orientation and
reading order / paragraph rules."""

import cv2
import numpy as np
import pytest

from page_segmentation.layout import Region, fallback_regions
from page_segmentation.metrics import (
    dominant_mode_bounds,
    otsu_threshold,
    page_metrics,
    row_neighbour_gaps,
    tukey_upper,
)
from page_segmentation.orientation import page_turns, ragged_vote, sideways_vote
from page_segmentation.reflow import starts_paragraph
from page_segmentation.textlayout import Line, Word, analyze_page, xy_cut_order

FONT = cv2.FONT_HERSHEY_SIMPLEX
SENTENCE = ("the quick brown fox jumps over the lazy dog near the river bank and "
            "under the old bridge while the sun rises over the quiet hills").split()


def prose_page(paragraphs=4, seed=0, scale=1.0, width=1200):
    """Justified-ish prose: indented first lines, ragged last lines."""
    rng = np.random.default_rng(seed)
    pitch = int(44 * scale)
    img = np.full((120 + paragraphs * 6 * pitch, width), 255, np.uint8)
    y = 80
    for _p in range(paragraphs):
        n_lines = int(rng.integers(3, 6))
        for k in range(n_lines):
            x = 100 + (int(50 * scale) if k == 0 else 0)
            right = width - 100 if k < n_lines - 1 else int(rng.integers(300, width - 300))
            while True:
                w = SENTENCE[rng.integers(len(SENTENCE))]
                (tw, _), _ = cv2.getTextSize(w, FONT, scale, 2)
                if x + tw > right:
                    break
                cv2.putText(img, w, (x, y), FONT, scale, 0, 2, cv2.LINE_AA)
                x += tw + int(20 * scale)
            y += pitch
    return img


def test_otsu_splits_two_clusters():
    v = np.r_[np.full(50, 1.0), np.full(10, 9.0)]
    assert 1.0 < otsu_threshold(v) < 9.0
    assert np.isnan(otsu_threshold([3.0, 3.0]))


def test_tukey_upper():
    assert tukey_upper([1, 2, 3, 4, 5]) == pytest.approx(4 + 1.5 * 2)


def test_dominant_mode_bounds_separates_noise():
    rng = np.random.default_rng(0)
    heights = np.r_[rng.integers(2, 4, 200), rng.integers(20, 23, 600), rng.integers(28, 31, 200)]
    lo, hi, mode = dominant_mode_bounds(heights)
    assert 3 < lo <= 20 and 20 <= mode <= 23


def test_row_neighbour_gaps_respects_groups():
    boxes = np.array([[0, 0, 10, 10], [15, 0, 25, 10], [100, 0, 110, 10]])
    assert sorted(row_neighbour_gaps(boxes).tolist()) == [5, 75]
    assert row_neighbour_gaps(boxes, groups=[0, 0, 1]).tolist() == [5]


@pytest.mark.parametrize("scale", [0.7, 1.0, 1.6])
def test_page_metrics_scale_with_the_font(scale):
    img = prose_page(scale=scale)
    _, ink = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    st = st[1:]
    boxes = np.stack([st[:, 0], st[:, 1], st[:, 0] + st[:, 2], st[:, 1] + st[:, 3]], 1)
    m0 = page_metrics(boxes)
    chars = np.nonzero(m0.is_char(boxes[:, 3] - boxes[:, 1]))[0]
    prof = np.isin(labels, chars + 1).sum(1)
    m = page_metrics(boxes, row_profile=prof)
    assert m.pitch == pytest.approx(44 * scale, rel=0.05)
    # word gaps are 20*scale px: above the letter/word split, within the fence
    assert m.letter_gap < 20 * scale <= m.word_gap_hi


@pytest.mark.parametrize("scale", [0.7, 1.6])
def test_analysis_adapts_to_font_size(scale):
    img = prose_page(scale=scale)
    layout, _ = analyze_page(img, fallback_regions(img))
    lines = [ln for r in layout.regions for ln in r.lines]
    assert len(lines) >= 12
    assert all(len(ln.words) >= 1 for ln in lines)
    # the gap measured between words is the drawn 20*scale (Hershey glyph bearings vary a few px)
    gaps = [b.box[0] - a.box[2] for ln in lines for a, b in zip(ln.words, ln.words[1:])]
    assert np.median(gaps) == pytest.approx(20 * scale, abs=6 * scale)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_page_turns_without_thresholds(k):
    img = prose_page(seed=3)
    turned = np.ascontiguousarray(np.rot90(img, k))
    t = page_turns(turned)
    restored = np.rot90(turned, t)
    assert restored.shape == img.shape
    assert ragged_vote(analyze_page(restored, fallback_regions(restored))[0]) > 0


def test_votes_have_signs():
    img = prose_page(seed=5)
    assert sideways_vote(img) < 0 < sideways_vote(np.ascontiguousarray(np.rot90(img)))
    up = ragged_vote(analyze_page(img, fallback_regions(img))[0])
    flipped = np.ascontiguousarray(np.rot90(img, 2))
    down = ragged_vote(analyze_page(flipped, fallback_regions(flipped))[0])
    assert up > 0 > down


def test_reading_order_figure_column_beside_text_column():
    # page 92: a tall figure with its caption on the left, the text column on
    # the right (two blocks beside the figure), then a full-width
    # continuation that overlaps the last right block by a descender (3 px)
    boxes = [(0, 0, 400, 300),        # 0 figure
             (500, 0, 900, 140),      # 1 right column, block 1
             (500, 150, 900, 290),    # 2 right column, block 2
             (0, 310, 400, 450),      # 3 caption
             (500, 310, 900, 503),    # 4 right column, block 3
             (0, 500, 900, 560)]      # 5 full-width continuation
    order = xy_cut_order(boxes)
    assert order.index(0) < order.index(3)                       # caption after its figure
    assert order.index(1) < order.index(2) < order.index(4) < order.index(5)
    # the caption does not interrupt the text column
    assert order.index(3) < order.index(1) or order.index(3) > order.index(4)


def _line(x0, x1, first_word_width=40):
    return Line((x0, 0, x1, 20), (0.0, 20.0), 10.0, [Word((x0, 0, x0 + first_word_width, 20), [])])


def test_paragraph_rules():
    space = 10.0
    full = _line(100, 900)
    assert starts_paragraph(full, None, 900, space)
    assert not starts_paragraph(full, full, 900, space)                 # continuation
    assert starts_paragraph(_line(140, 900), full, 900, space)          # indented
    assert starts_paragraph(full, _line(100, 500), 900, space)          # previous line short
    assert not starts_paragraph(_line(100, 900, 500), _line(100, 500), 900, space)  # word would not fit


def test_reading_order_single_column_formula_above_short_line():
    boxes = [(100, 0, 1000, 60),     # full-width paragraph
             (400, 80, 700, 110),    # centred formula
             (100, 120, 300, 150),   # short line "Теперь обозначим"
             (400, 170, 700, 200),   # next formula
             (100, 220, 1000, 300)]  # paragraph
    assert xy_cut_order(boxes) == [0, 1, 2, 3, 4]


def test_reading_order_label_beside_formula():
    boxes = [(100, 0, 200, 30), (400, 0, 800, 30),     # "либо"  formula
             (100, 50, 200, 80), (400, 50, 800, 80)]    # "либо"  formula
    assert xy_cut_order(boxes) == [0, 1, 2, 3]


def test_flat_page_with_photo_is_not_rotated_or_dewarped():
    from page_segmentation.straighten import straighten_page

    img = prose_page(seed=7)
    rng = np.random.default_rng(1)
    # a halftone "photo" of diagonal dot rows in the upper half
    yy, xx = np.mgrid[0:500, 0:600]
    dots = ((xx + 2 * yy) % 14 < 4) & ((2 * xx - yy) % 14 < 4) & (rng.random((500, 600)) < 0.9)
    img[60:560, 300:900] = np.where(dots, 0, 255).astype(np.uint8)
    text = [(100, 600, 1100, img.shape[0])]
    st = straighten_page(img, quarter_turns=0, text_boxes=text)
    assert abs(st.skew_deg) <= 0.02  # one step of the fine search (STRAIGHTEN.md)
    assert not st.dewarped

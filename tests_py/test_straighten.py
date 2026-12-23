import cv2
import numpy as np
import pytest

from page_segmentation import segment_page
from page_segmentation.straighten import (
    _dewarp_displacement,
    dewarp,
    detect_quarter_turns,
    estimate_skew,
    fit_text_lines,
    line_curvature,
    rotate_image,
    straighten_page,
)

SENTENCE = (
    "The quick brown fox jumps over the lazy dog near the river bank "
    "and under the old bridge while the sun rises over the quiet hills."
)


@pytest.fixture(scope="module")
def synthetic_page():
    """1600x1200 white page, 28 text lines (see STRAIGHTEN.md)."""
    H, W = 1600, 1200
    img = np.full((H, W), 255, dtype=np.uint8)
    rng = np.random.default_rng(0)
    words = SENTENCE.split()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for line in range(28):
        y = 120 + line * 48
        x = 100
        while True:
            word = words[rng.integers(len(words))]
            (tw, _th), _baseline = cv2.getTextSize(word, font, 1.0, 2)
            if x + tw > W - 100:
                break
            cv2.putText(img, word, (x, y), font, 1.0, 0, 2, cv2.LINE_AA)
            x += tw + 18
    return img


@pytest.mark.parametrize("angle", [-10, -3.7, -0.4, 0, 2.5, 8, 14])
def test_estimate_skew_recovers_rotation(synthetic_page, angle):
    rotated = rotate_image(synthetic_page, angle)
    assert abs(estimate_skew(rotated) + angle) < 0.1


def test_estimate_skew_blank_page():
    assert estimate_skew(np.full((1600, 1200), 255, dtype=np.uint8)) == 0.0


def test_rotate_image_expand_keeps_all_corners(synthetic_page):
    out = rotate_image(synthetic_page, 30)
    assert out.shape[0] > synthetic_page.shape[0]
    assert out.shape[1] > synthetic_page.shape[1]
    assert out.dtype == np.uint8


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_detect_quarter_turns_restores_upright(synthetic_page, k):
    turned = np.rot90(synthetic_page, k)
    turns = detect_quarter_turns(turned)
    assert turns == (4 - k) % 4
    restored = np.rot90(turned, turns)
    assert restored.shape == synthetic_page.shape
    assert abs(estimate_skew(restored)) < 0.1


def test_detect_quarter_turns_with_extra_skew(synthetic_page):
    # Turned 90° (CCW) and then skewed by 5°: CCW turn + deskew + 180° flip.
    turned = rotate_image(np.rot90(synthetic_page, 1), 5.0)
    assert detect_quarter_turns(turned) == 3
    # Quarter turns restore the orientation; deskew then removes the 5°.
    restored = rotate_image(np.rot90(turned, 3), estimate_skew(np.rot90(turned, 3)))
    assert abs(estimate_skew(restored)) < 0.1


def test_detect_quarter_turns_blank_page():
    assert detect_quarter_turns(np.full((1600, 1200), 255, dtype=np.uint8)) == 0


@pytest.fixture(scope="module")
def warped_page(synthetic_page):
    """Known warp: quadratic + linear displacement growing down the page."""
    H, W = synthetic_page.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (xx - W / 2) / W
    g = (60 * u**2 * (0.5 + yy / H) + 25 * u).astype(np.float32)
    return cv2.remap(
        synthetic_page, xx, yy - g, cv2.INTER_CUBIC, borderValue=255
    )


def test_dewarp_reduces_curvature(warped_page):
    before = np.median(line_curvature(warped_page))
    fixed, dewarped, lines_used = dewarp(warped_page)
    after = np.median(line_curvature(fixed))
    assert dewarped and lines_used >= 5
    assert before > 15
    assert after < 1.5


def test_fit_text_lines_sorted(warped_page):
    lines = fit_text_lines(warped_page)
    assert len(lines) >= 5
    assert all(lines[i][0] < lines[i + 1][0] for i in range(len(lines) - 1))


def test_dewarp_flat_page_shifts_pixels_little(synthetic_page):
    plan = _dewarp_displacement(synthetic_page)
    if plan is not None:
        assert float(np.abs(plan[0]).max()) <= 3.0


def test_dewarp_blank_page_unchanged():
    blank = np.full((1600, 1200), 255, dtype=np.uint8)
    out, dewarped, lines_used = dewarp(blank)
    assert not dewarped
    assert lines_used == 0
    assert np.array_equal(out, blank)


def test_straighten_page_warped_rotated_turned_180(warped_page):
    messed_up = np.rot90(rotate_image(warped_page, 7.0), 2)
    result = straighten_page(messed_up)
    assert result.quarter_turns == 2
    # The warp's linear term slopes lines by ~1.16 deg, so the correction
    # nets 7 - 1.16 = ~5.84; dewarp's b term removes the rest.
    assert -6.2 < result.skew_deg < -5.5
    assert result.dewarped
    assert result.lines_used >= 5
    assert abs(estimate_skew(result.image)) < 0.1
    assert np.median(line_curvature(result.image)) < 1.5


def test_straighten_page_blank_page_unchanged():
    blank = np.full((1600, 1200), 255, dtype=np.uint8)
    result = straighten_page(blank)
    assert result.quarter_turns == 0
    assert result.skew_deg == 0.0
    assert not result.dewarped
    assert result.lines_used == 0
    assert np.array_equal(result.image, blank)


def test_segment_page_with_straighten(warped_page):
    assert segment_page(warped_page, straighten=True)


def test_segment_page_straighten_false_by_default(warped_page):
    assert segment_page(warped_page)


def _index_line(y, x0, x1, bend):
    xs = np.arange(x0, x1, 20.0)
    u = (xs - 700.0) / 600.0
    ys = y + bend * ((xs - x0) / (x1 - x0)) ** 2
    a, b, y0 = np.polyfit(u, ys, 2)
    return float(y0), float(a), float(b), xs, ys, u


def test_curves_of_single_lines_are_not_the_pages():
    from page_segmentation.straighten import _lines_agree

    rng = np.random.default_rng(1)
    curl = [_index_line(100 + 50 * k, 100, 1300, 12.0) for k in range(12)]
    noise = [_index_line(100 + 50 * k, 100, 550, float(v)) for k, v in enumerate(rng.normal(0, 6, 12))]
    assert _lines_agree(curl)
    assert not _lines_agree(noise)


def test_a_line_does_not_bend_the_other_column():
    from page_segmentation.straighten import _shared_displacement

    lines = [_index_line(100 + 50 * k, 100, 550, 10.0) for k in range(3)]
    lines += [_index_line(110 + 50 * k, 800, 1300, 0.0) for k in range(3)]
    u = (np.arange(0, 1400) - 700.0) / 600.0
    D = _shared_displacement(lines, u, np.arange(0, 300.0), 0.0)
    assert abs(D[:, 820:1280]).max() < 0.1
    assert abs(D).max() < 11

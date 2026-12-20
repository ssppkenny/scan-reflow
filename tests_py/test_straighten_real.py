"""Real-file straightening tests on archimedes.djvu (STRAIGHTEN.md step 5).

Skipped when the DjVu file or the djvulibre-python binding is missing.
"""

from pathlib import Path

import numpy as np
import pytest

import page_segmentation.djvu as djvu_mod
from page_segmentation.straighten import (
    dewarp,
    estimate_skew,
    line_curvature,
    rotate_image,
)

REAL_FILE = Path(__file__).resolve().parents[1] / "archimedes.djvu"


@pytest.fixture(scope="module")
def page_22():
    pytest.importorskip("djvu.decode")
    return djvu_mod.render_page_grayscale(str(REAL_FILE), 22)


@pytest.mark.skipif(not REAL_FILE.exists(), reason="archimedes.djvu not present")
def test_page_22_skew_recovery(page_22):
    diff = estimate_skew(rotate_image(page_22, 3.3)) - estimate_skew(page_22)
    assert abs(diff - (-3.3)) < 0.15


@pytest.mark.skipif(not REAL_FILE.exists(), reason="archimedes.djvu not present")
def test_page_22_dewarp_reduces_curvature(page_22):
    before = line_curvature(page_22)
    fixed, dewarped, lines_used = dewarp(page_22)
    after = line_curvature(fixed)
    assert before and after
    assert dewarped and lines_used >= 5
    assert np.median(before) > 5
    # Relative, not an absolute pixel bound: dewarp removes most of the
    # deviation. The model is chosen by BIC, so curvature below the
    # sampling noise of the line positions (~1-2 px here) is left alone.
    assert np.median(after) < 0.25 * np.median(before)


@pytest.mark.skipif(not REAL_FILE.exists(), reason="archimedes.djvu not present")
def test_page_0_title_page_not_dewarped():
    pytest.importorskip("djvu.decode")
    _, dewarped, lines_used = dewarp(
        djvu_mod.render_page_grayscale(str(REAL_FILE), 0)
    )
    assert not dewarped
    assert lines_used == 0

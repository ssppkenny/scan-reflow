"""Page and document orientation (quarter turns) from typographic evidence.

Two votes, both free of thresholds:

- **Sideways** (90°): the projection-profile score of character centroids
  at the best angle near horizontal, compared with the same score with x
  and y swapped. Text lines make the horizontal score higher; the vote
  is the log ratio (positive = text runs vertically).
- **Upside down** (180°): left-to-right paragraphs end with a short last
  line that is flush left and ragged right, while first-line indents
  are small. Measured inside each text region against the region's own
  median line ends, the space after lines outweighs the space before
  them on an upright page; on a page turned by 180° the signs swap. The
  vote is the sum of (space after - space before) over the lines of
  multi-line regions (positive = upright).

A single page can lack evidence (a figure, a title, a page of formulas),
so for a book the votes of several pages are summed: scanned books share
one orientation (:func:`document_turns`). On archimedes.djvu (337 pages)
the summed votes are unambiguous, while the per-page 180° vote errs on
13 pages that have no paragraph structure.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

__all__ = ["sideways_vote", "ragged_vote", "page_turns", "document_turns"]


def sideways_vote(gray: np.ndarray) -> float:
    """log(score with x/y swapped / horizontal score); > 0 means sideways.

    0.0 when the page has fewer than two character components.
    """
    from page_segmentation.straighten import (
        _best_projection_score,
        _binarize,
        _character_components,
        _kept_characters,
    )

    stats, centroids, mh = _character_components(_binarize(gray))
    if len(stats) == 0:
        return 0.0
    keep = _kept_characters(stats, mh)
    if keep.sum() < 2:
        return 0.0
    cx = centroids[keep, 0].astype(np.float64)
    cy = centroids[keep, 1].astype(np.float64)
    upright = _best_projection_score(cx, cy)
    swapped = _best_projection_score(cy, cx)
    if upright <= 0 or swapped <= 0:
        return 0.0
    return float(np.log(swapped / upright))


def ragged_vote(layout) -> float:
    """Sum over lines of multi-line text regions of (space after the line
    - space before it), each measured against the region's median line
    start and end. > 0 means upright, < 0 upside down, 0 no evidence."""
    total = 0.0
    for r in layout.regions:
        if not r.is_text or len(r.lines) < 2:
            continue
        x0 = np.array([ln.box[0] for ln in r.lines], dtype=np.float64)
        x1 = np.array([ln.box[2] for ln in r.lines], dtype=np.float64)
        left, right = np.median(x0), np.median(x1)
        total += float((np.clip(right - x1, 0, None) - np.clip(x0 - left, 0, None)).sum())
    return total


def _analyze_for_vote(gray: np.ndarray, detector=None):
    from page_segmentation.layout import fallback_regions
    from page_segmentation.straighten import estimate_skew, rotate_image
    from page_segmentation.textlayout import analyze_page

    angle = estimate_skew(gray)
    img = rotate_image(gray, angle) if angle else gray
    regions = detector.detect(img) if detector is not None else fallback_regions(img)
    layout, _labels = analyze_page(img, regions)
    return layout


def _decide(sideways: Sequence[float], ragged: Callable[[int], float]) -> int:
    turns = 1 if float(np.sum(sideways)) > 0 else 0
    if ragged(turns) < 0:
        turns += 2
    return turns


def page_turns(gray: np.ndarray, detector=None) -> int:
    """CCW quarter turns (0-3) that make one page upright."""
    return _decide([sideways_vote(gray)],
                   lambda base: ragged_vote(_analyze_for_vote(np.rot90(gray, base), detector)))


def document_turns(pages: Sequence[np.ndarray], detector=None) -> int:
    """CCW quarter turns (0-3) for a whole document from summed page votes."""
    if len(pages) == 0:
        return 0
    side = [sideways_vote(p) for p in pages]
    return _decide(side, lambda base: sum(
        ragged_vote(_analyze_for_vote(np.rot90(p, base), detector)) for p in pages))

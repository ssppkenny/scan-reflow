"""Page segmentation: drop connected components enclosed by another.

Pipeline: binarize the page (Otsu), find connected components with
``cv2.connectedComponentsWithStats``, convert each component's bounding
box to an ``(l, r, b, t)`` rectangle, and remove every rectangle that is
fully enclosed by another one (inner only, no size threshold) using the
Rust enclosure algorithm via ``enclosure_py.find_enclosures``.

Rectangle convention: ``l``/``b`` are the left/top pixel coordinates and
``r``/``t`` are the exclusive right/bottom bounds (``x + width``,
``y + height``), matching ``cv2.connectedComponentsWithStats``. Enclosure
is coordinate-system agnostic as long as ``l <= r`` and ``b <= t``, so
image coordinates (y growing downwards) work unchanged.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = [
    "StraightenResult",
    "rectangles_from_components",
    "filter_enclosed",
    "remove_enclosed",
    "segment_page",
    "straighten_page",
]


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("image must be a uint8 numpy array")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"expected a grayscale or BGR image, got shape {image.shape}")


def rectangles_from_components(
    image: np.ndarray, connectivity: int = 8
) -> list[tuple[int, int, int, int]]:
    """Bounding-box rectangles of the connected components of `image`.

    Dark ink on a light background is segmented with Otsu thresholding
    (inverted: ink becomes foreground). Label 0 (background) is skipped.
    Rectangles are returned in component-label order.
    """
    gray = _to_grayscale(image)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _n_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        ink, connectivity=connectivity
    )
    # stats columns: LEFT, TOP, WIDTH, HEIGHT, AREA
    rects = []
    for left, top, width, height, _area in stats[1:]:
        if width <= 0 or height <= 0:
            continue
        rects.append((int(left), int(left + width), int(top), int(top + height)))
    return rects


def filter_enclosed(
    rectangles: list[tuple[int, int, int, int]],
) -> list[int]:
    """Indices of the rectangles that are not enclosed by any other.

    Every `(outer, inner)` pair from `enclosure_py.find_enclosures` marks
    `inner` for removal; the outer rectangle is always kept. Identical
    rectangles are reported once (earlier index as outer), so only the
    later duplicate is removed.
    """
    enclosed: set[int] = set()
    try:  # only needed here; the phone app does without it
        import enclosure_py
    except ImportError as exc:  # pragma: no cover - build-time state
        raise ImportError(
            "enclosure_py is not installed; build it first with "
            "`pixi run maturin develop --manifest-path crates/enclosure-py/Cargo.toml`"
        ) from exc
    for _outer, inner in enclosure_py.find_enclosures(list(rectangles)):
        enclosed.add(inner)
    return [i for i in range(len(rectangles)) if i not in enclosed]


def remove_enclosed(
    rectangles: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """`rectangles` with every fully enclosed rectangle removed."""
    keep = filter_enclosed(rectangles)
    return [rectangles[i] for i in keep]


def segment_page(
    image: np.ndarray, connectivity: int = 8, straighten: bool = False
) -> list[tuple[int, int, int, int]]:
    """Segment a page image: component rectangles minus enclosed ones.

    With ``straighten=True``, :func:`straighten_page` runs first and the
    straightened image is segmented. The default stays ``False``.
    """
    if straighten:
        image = straighten_page(image).image
    return remove_enclosed(rectangles_from_components(image, connectivity))


# Imported last: page_segmentation.straighten imports _to_grayscale from
# this package, so it can only load once that name is defined above.
from .straighten import StraightenResult, straighten_page

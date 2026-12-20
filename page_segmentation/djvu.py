"""Page segmentation for DjVu book pages.

Decodes one page of a ``.djvu`` file to a grayscale image with the
Cython bindings from https://github.com/FriedrichFroebel/python-djvulibre
(PyPI name ``djvulibre-python``), then runs the :func:`segment_page`
pipeline on it.

The ``djvu.decode`` import is lazy: this module imports fine without the
binding installed; only calling a function raises ``ImportError`` then.
Install the binding with the ``djvu-build`` pixi task (see README).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from page_segmentation import segment_page

__all__ = [
    "DjvuDocument",
    "render_page_grayscale",
    "segment_djvu_page",
    "segment_djvu",
]


def _import_decode():
    try:
        import djvu.decode
    except ImportError as exc:  # pragma: no cover - build-time state
        raise ImportError(
            "djvu.decode is not installed; build the djvulibre-python "
            "binding first with `pixi run djvu-build`"
        ) from exc
    return djvu.decode


def _render_job_grayscale(decode, page_job) -> np.ndarray:
    width, height = page_job.width, page_job.height
    fmt = decode.PixelFormatGrey(bpp=8)
    fmt.rows_top_to_bottom = True
    fmt.y_top_to_bottom = True
    rect = (0, 0, width, height)
    data = page_job.render(
        decode.RENDER_COLOR, rect, rect, fmt, row_alignment=1, buffer=None
    )
    if len(data) != width * height:
        raise ValueError(
            f"expected {width * height} bytes for a {width}x{height} page, "
            f"got {len(data)}"
        )
    return np.frombuffer(data, dtype=np.uint8).reshape(height, width).copy()


class DjvuDocument:
    """A DjVu file opened once, for browsing many pages.

    ``len(doc)`` is the page count; ``doc.render(i)`` decodes page ``i``
    (zero-based) to a grayscale ``uint8`` array, rows top to bottom.
    """

    def __init__(self, path: str | os.PathLike):
        self._decode = _import_decode()
        self.path = str(path)
        self._context = self._decode.Context()
        self._document = self._context.new_document(self._decode.FileURI(self.path))
        self._document.decoding_job.wait()

    def __len__(self) -> int:
        return len(self._document.pages)

    def render(self, page_index: int) -> np.ndarray:
        if not 0 <= page_index < len(self):
            raise IndexError(
                f"page index {page_index} out of range: "
                f"document has {len(self)} page(s)"
            )
        page_job = self._document.pages[page_index].decode(wait=True)
        try:
            return _render_job_grayscale(self._decode, page_job)
        except self._decode.NotAvailable:
            # A page with only an INFO chunk (no image layer: a blank page
            # in the scan) cannot be rendered by the binding; DjVuLibre's
            # own ddjvu draws it as white paper, and so do we.
            return np.full((page_job.height, page_job.width), 255, dtype=np.uint8)


def render_page_grayscale(path: str | os.PathLike, page_index: int = 0) -> np.ndarray:
    """Decode page ``page_index`` (zero-based) of a DjVu file to grayscale.

    Returns a ``uint8`` numpy array of shape ``(height, width)`` with
    rows stored top-to-bottom, matching the convention of
    :func:`page_segmentation.segment_page`.
    """
    return DjvuDocument(path).render(page_index)


def segment_djvu_page(
    path: str | os.PathLike, page_index: int = 0, connectivity: int = 8
) -> list[tuple[int, int, int, int]]:
    """Segment one DjVu page: component rectangles minus enclosed ones."""
    return segment_page(render_page_grayscale(path, page_index), connectivity)


def segment_djvu(
    path: str | os.PathLike, connectivity: int = 8
) -> list[list[tuple[int, int, int, int]]]:
    """Segment every page of a DjVu document, one rectangle list per page."""
    decode = _import_decode()
    context = decode.Context()
    document = context.new_document(decode.FileURI(str(path)))
    document.decoding_job.wait()
    return [
        segment_page(render_page_grayscale(path, i), connectivity)
        for i in range(len(document.pages))
    ]

"""Open a book by what the file is, not by its name."""

from __future__ import annotations

import os

__all__ = ["open_document"]


def open_document(path: str | os.PathLike):
    """The DjVu or PDF file at `path`: ``len(doc)`` pages, ``doc.render(i) ->
    uint8`` gray. ValueError for any other file."""
    with open(path, "rb") as f:
        start = f.read(1024)
    if start.startswith(b"AT&TFORM"):
        from page_segmentation.djvu_native import NativeDjvuDocument

        return NativeDjvuDocument(path)
    if b"%PDF-" in start:
        from page_segmentation.pdf_native import NativePdfDocument

        return NativePdfDocument(path)
    raise ValueError(f"{os.path.basename(path)} is neither a DjVu nor a PDF file")

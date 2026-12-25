"""PDF pages as grayscale images, with the PDFium C library through ctypes.

The same document interface as :class:`page_segmentation.djvu_native.NativeDjvuDocument`.
PDFium (BSD-3-Clause and Apache-2.0) comes ready-built: on the desktop inside
the ``pypdfium2`` package, for the phone from ``android/recipes/flet-libpdfium``.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import threading
from ctypes import POINTER, byref, c_char_p, c_float, c_int, c_uint, c_ulong, c_void_p

import numpy as np

__all__ = ["NativePdfDocument", "load_library"]

_GRAY = 1  # FPDFBitmap_Gray
_ANNOTATIONS, _GRAYSCALE = 0x01, 0x08
_IMAGE = 3  # FPDF_PAGEOBJ_IMAGE
_ERRORS = {2: "the file cannot be opened", 3: "not a PDF, or a damaged one", 4: "it is protected with a password",
           5: "its protection is not supported"}
# a page that is not a scan has no resolution of its own: the usual one for scanning print
PRINT_DPI, MAX_DPI = 300.0, 600.0
_lib = None
_lock = threading.RLock()  # PDFium must not be called from two threads at once


def _candidates():
    yield os.environ.get("PDFIUM_LIBRARY")
    yield "libpdfium.so"  # Android: found in the app's native library folder
    spec = importlib.util.find_spec("pypdfium2_raw")
    for folder in (spec.submodule_search_locations or []) if spec else []:
        yield os.path.join(folder, "libpdfium.dylib")
        yield os.path.join(folder, "libpdfium.so")


def load_library():
    """The PDFium library with its functions declared (loaded once)."""
    global _lib
    with _lock:
        if _lib is not None:
            return _lib
        for name in filter(None, _candidates()):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise ImportError("libpdfium not found")
        p, number = c_void_p, POINTER(c_float)
        for name, result, args in (
            ("FPDF_InitLibrary", None, []),
            ("FPDF_GetLastError", c_ulong, []),
            ("FPDF_LoadDocument", p, [c_char_p, c_char_p]),
            ("FPDF_CloseDocument", None, [p]),
            ("FPDF_GetPageCount", c_int, [p]),
            ("FPDF_LoadPage", p, [p, c_int]),
            ("FPDF_ClosePage", None, [p]),
            ("FPDF_GetPageWidthF", c_float, [p]),
            ("FPDF_GetPageHeightF", c_float, [p]),
            ("FPDFPage_CountObjects", c_int, [p]),
            ("FPDFPage_GetObject", p, [p, c_int]),
            ("FPDFPageObj_GetType", c_int, [p]),
            ("FPDFPageObj_GetBounds", c_int, [p, number, number, number, number]),
            ("FPDFImageObj_GetImagePixelSize", c_int, [p, POINTER(c_uint), POINTER(c_uint)]),
            ("FPDFBitmap_CreateEx", p, [c_int, c_int, c_int, p, c_int]),
            ("FPDFBitmap_Destroy", None, [p]),
            ("FPDF_RenderPageBitmap", None, [p, p, c_int, c_int, c_int, c_int, c_int, c_int]),
        ):
            f = getattr(lib, name)
            f.restype, f.argtypes = result, args
        lib.FPDF_InitLibrary()
        _lib = lib
        return lib


class NativePdfDocument:
    """A PDF file opened once; ``len(doc)`` pages, ``doc.render(i)`` (zero-based)
    draws a page as a grayscale ``uint8`` array, rows top to bottom."""

    def __init__(self, path: str | os.PathLike):
        self.path = str(path)
        self._doc = None
        if not os.path.isfile(self.path):
            raise FileNotFoundError(self.path)
        self._lib = lib = load_library()
        with _lock:
            self._doc = lib.FPDF_LoadDocument(self.path.encode("utf-8"), None)
            if not self._doc:
                reason = _ERRORS.get(lib.FPDF_GetLastError(), "it cannot be read")
                raise ValueError(f"{os.path.basename(self.path)}: {reason}")
            self._pages = lib.FPDF_GetPageCount(self._doc)

    def __len__(self) -> int:
        return self._pages

    def _dpi(self, page, width: float, height: float) -> float:
        """The resolution of a scanned page: that of the finest image on more
        than half of it (the ink of a scan can be stored finer than its
        paper); `PRINT_DPI` for a page that is no scan."""
        lib, found = self._lib, []
        for k in range(lib.FPDFPage_CountObjects(page)):
            item = lib.FPDFPage_GetObject(page, k)
            if lib.FPDFPageObj_GetType(item) != _IMAGE:
                continue
            left, bottom, right, top = c_float(), c_float(), c_float(), c_float()
            w, h = c_uint(), c_uint()
            if not lib.FPDFPageObj_GetBounds(item, byref(left), byref(bottom), byref(right), byref(top)) \
                    or not lib.FPDFImageObj_GetImagePixelSize(item, byref(w), byref(h)):
                continue
            across, up = right.value - left.value, top.value - bottom.value
            if across > 0 and up > 0 and 2 * across * up > width * height:
                # (areas: the image may lie on its side)
                found.append(72.0 * (w.value * h.value / (across * up)) ** 0.5)
        return min(max(found), MAX_DPI) if found else PRINT_DPI

    def render(self, page_index: int) -> np.ndarray:
        if not 0 <= page_index < len(self):
            raise IndexError(f"page index {page_index} out of range: document has {len(self)} page(s)")
        lib = self._lib
        with _lock:
            page = lib.FPDF_LoadPage(self._doc, page_index)
            if not page:
                raise ValueError(f"page {page_index} cannot be opened")
            try:
                width, height = lib.FPDF_GetPageWidthF(page), lib.FPDF_GetPageHeightF(page)
                scale = self._dpi(page, width, height) / 72.0
                w, h = max(1, round(width * scale)), max(1, round(height * scale))
                out = np.full((h, w), 255, np.uint8)
                bitmap = lib.FPDFBitmap_CreateEx(w, h, _GRAY, out.ctypes.data, w)
                if not bitmap:
                    raise ValueError(f"page {page_index} is too large: {w} x {h}")
                lib.FPDF_RenderPageBitmap(bitmap, page, 0, 0, w, h, 0, _ANNOTATIONS | _GRAYSCALE)
                lib.FPDFBitmap_Destroy(bitmap)
                return out
            finally:
                lib.FPDF_ClosePage(page)

    def close(self) -> None:
        with _lock:
            if self._doc:
                self._lib.FPDF_CloseDocument(self._doc)
            self._doc = None

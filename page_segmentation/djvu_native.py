"""DjVu pages straight from the DjVuLibre C library, with ctypes.

The same document interface as :class:`page_segmentation.djvu.DjvuDocument`
(``len``, ``render(i) -> uint8 gray``) without the djvulibre-python binding:
that one is GPL-2.0-only, while DjVuLibre is GPL-2.0-or-later. Used by the
Android app, where ``libdjvulibre.so`` comes from ``android/recipes``.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
import threading
import time
from ctypes import POINTER, Structure, c_char_p, c_int, c_uint, c_ulong, c_void_p

import numpy as np

__all__ = ["NativeDjvuDocument", "load_library"]

_JOB_OK, _JOB_FAILED = 2, 3
_FORMAT_GREY8 = 4
_RENDER_COLOR = 0
_lib = None


class _Rect(Structure):
    _fields_ = [("x", c_int), ("y", c_int), ("w", c_uint), ("h", c_uint)]


class _Message(Structure):  # ddjvu_message_error_t; the other messages begin with the same tag
    _fields_ = [("tag", c_int), ("context", c_void_p), ("document", c_void_p), ("page", c_void_p),
                ("job", c_void_p), ("message", c_char_p), ("function", c_char_p), ("filename", c_char_p),
                ("lineno", c_int)]


_ERROR = 0  # tag of an error message


def _candidates():
    yield "libdjvulibre.so"  # Android: found in the app's native library folder
    for name in ("libdjvulibre.dylib", "libdjvulibre.so"):
        yield os.path.join(sys.prefix, "lib", name)
    found = ctypes.util.find_library("djvulibre")
    if found:
        yield found


def load_library():
    """The DjVuLibre C library with its functions declared (loaded once)."""
    global _lib
    if _lib is not None:
        return _lib
    errors = []
    for name in _candidates():
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError as exc:
            errors.append(str(exc))
    else:
        raise ImportError("libdjvulibre not found: " + "; ".join(errors))
    p = c_void_p
    for name, result, args in (
        ("ddjvu_context_create", p, [c_char_p]),
        ("ddjvu_context_release", None, [p]),
        ("ddjvu_message_wait", p, [p]),
        ("ddjvu_message_peek", p, [p]),
        ("ddjvu_message_pop", None, [p]),
        ("ddjvu_document_create_by_filename_utf8", p, [p, c_char_p, c_int]),
        ("ddjvu_document_job", p, [p]),
        ("ddjvu_document_get_pagenum", c_int, [p]),
        ("ddjvu_page_create_by_pageno", p, [p, c_int]),
        ("ddjvu_page_job", p, [p]),
        ("ddjvu_page_get_width", c_int, [p]),
        ("ddjvu_page_get_height", c_int, [p]),
        ("ddjvu_page_render", c_int, [p, c_int, POINTER(_Rect), POINTER(_Rect), p, c_ulong, p]),
        ("ddjvu_job_status", c_int, [p]),
        ("ddjvu_job_release", None, [p]),
        ("ddjvu_format_create", p, [c_int, c_int, p]),
        ("ddjvu_format_set_row_order", None, [p, c_int]),
        ("ddjvu_format_set_y_direction", None, [p, c_int]),
        ("ddjvu_format_release", None, [p]),
    ):
        f = getattr(lib, name)
        f.restype, f.argtypes = result, args
    _lib = lib
    return lib


class NativeDjvuDocument:
    """A DjVu file opened once; ``len(doc)`` pages, ``doc.render(i)`` (zero-based)
    decodes a page to a grayscale ``uint8`` array, rows top to bottom."""

    def __init__(self, path: str | os.PathLike):
        self.path = str(path)
        self._doc = self._context = self._format = None
        self._error = ""  # DjVuLibre's last error message
        if not os.path.isfile(self.path):
            raise FileNotFoundError(self.path)
        self._lib = lib = load_library()
        self._lock = threading.Lock()  # one message queue per context
        self._context = lib.ddjvu_context_create(b"scan-reflow")
        self._doc = lib.ddjvu_document_create_by_filename_utf8(self._context, self.path.encode("utf-8"), 1)
        if not self._doc or self._wait(lib.ddjvu_document_job(self._doc)) != _JOB_OK:
            self.close()
            raise ValueError(f"not a readable DjVu file: {self.path} {self._error}")
        self._pages = lib.ddjvu_document_get_pagenum(self._doc)
        self._format = lib.ddjvu_format_create(_FORMAT_GREY8, 0, None)
        lib.ddjvu_format_set_row_order(self._format, 1)
        lib.ddjvu_format_set_y_direction(self._format, 1)

    def _wait(self, job) -> int:
        lib = self._lib
        self._error, patience = "", 50
        while (status := lib.ddjvu_job_status(job)) != _JOB_OK:
            if status < _JOB_OK:
                lib.ddjvu_message_wait(self._context)
            elif self._error or patience == 0:
                break
            else:
                # between a page's decoding and the notice of its size the
                # library says "failed" for a moment, without an error
                patience -= 1
                time.sleep(0.01)
            self._read_messages()
        self._read_messages()
        return status

    def _read_messages(self) -> None:
        """Empty the message queue, keeping the last error."""
        lib = self._lib
        while message := lib.ddjvu_message_peek(self._context):
            if ctypes.cast(message, POINTER(c_int)).contents.value == _ERROR:
                text = ctypes.cast(message, POINTER(_Message)).contents.message
                self._error = (text or b"").decode("utf-8", "replace")
            lib.ddjvu_message_pop(self._context)

    def __len__(self) -> int:
        return self._pages

    def render(self, page_index: int) -> np.ndarray:
        if not 0 <= page_index < len(self):
            raise IndexError(f"page index {page_index} out of range: document has {len(self)} page(s)")
        lib = self._lib
        with self._lock:
            page = lib.ddjvu_page_create_by_pageno(self._doc, page_index)
            if not page:
                raise ValueError(f"page {page_index} cannot be opened")
            job = lib.ddjvu_page_job(page)
            try:
                if self._wait(job) != _JOB_OK:
                    raise ValueError(f"page {page_index} cannot be decoded: {self._error}")
                w, h = lib.ddjvu_page_get_width(page), lib.ddjvu_page_get_height(page)
                out = np.full((h, w), 255, np.uint8)
                rect = _Rect(0, 0, w, h)
                # (a page without any image layer renders nothing: it stays white)
                if not lib.ddjvu_page_render(page, _RENDER_COLOR, rect, rect, self._format, w, out.ctypes.data):
                    out[:] = 255
                return out
            finally:
                lib.ddjvu_job_release(job)

    def close(self) -> None:
        lib = self._lib
        if self._format:
            lib.ddjvu_format_release(self._format)
        if self._doc:
            lib.ddjvu_job_release(lib.ddjvu_document_job(self._doc))
        if self._context:
            lib.ddjvu_context_release(self._context)
        self._doc = self._context = self._format = None

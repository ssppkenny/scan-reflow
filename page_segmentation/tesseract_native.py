"""Tesseract called through its C library, for the phone, which cannot start
the ``tesseract`` program. Gives the same hOCR text as the program."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import threading
from ctypes import c_char_p, c_int, c_void_p
from pathlib import Path

import numpy as np

__all__ = ["available", "hocr", "data_folder"]

_PAGE_LAYOUT_AUTO = 3  # --psm 3
_lib = None
_apis: dict[str, int] = {}
_lock = threading.Lock()


def data_folder() -> Path:
    """Folder with the bundled ``*.traineddata`` files."""
    return Path(__file__).resolve().parent.parent / "models" / "tessdata"


def _load():
    global _lib
    if _lib is not None:
        return _lib
    names = ["libtesseract.so", ctypes.util.find_library("tesseract"), "/opt/homebrew/lib/libtesseract.dylib"]
    for name in filter(None, names):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise ImportError("libtesseract not found")
    p = c_void_p
    for name, result, args in (
        ("TessBaseAPICreate", p, []),
        ("TessBaseAPIInit3", c_int, [p, c_char_p, c_char_p]),
        ("TessBaseAPISetPageSegMode", None, [p, c_int]),
        ("TessBaseAPISetVariable", c_int, [p, c_char_p, c_char_p]),
        ("TessBaseAPISetImage", None, [p, p, c_int, c_int, c_int, c_int]),
        ("TessBaseAPIGetHOCRText", p, [p, c_int]),
        ("TessBaseAPIClear", None, [p]),
        ("TessBaseAPIDelete", None, [p]),
        ("TessDeleteText", None, [p]),
    ):
        f = getattr(lib, name)
        f.restype, f.argtypes = result, args
    _lib = lib
    return lib


def available(languages: str) -> bool:
    """Are the library and the data of all `languages` ("rus+eng") here?"""
    try:
        _load()
    except ImportError:
        return False
    return all((data_folder() / f"{n}.traineddata").exists() for n in languages.split("+"))


def hocr(gray: np.ndarray, languages: str) -> str:
    """The page read as hOCR with a box for each character ("" when it fails)."""
    lib = _load()
    with _lock:
        api = _apis.get(languages)
        if api is None:
            api = lib.TessBaseAPICreate()
            if lib.TessBaseAPIInit3(api, os.fsencode(data_folder()), languages.encode()) != 0:
                lib.TessBaseAPIDelete(api)
                return ""
            lib.TessBaseAPISetPageSegMode(api, _PAGE_LAYOUT_AUTO)
            lib.TessBaseAPISetVariable(api, b"hocr_char_boxes", b"1")
            _apis[languages] = api
        image = np.ascontiguousarray(gray, dtype=np.uint8)
        height, width = image.shape
        lib.TessBaseAPISetImage(api, image.ctypes.data, width, height, 1, width)
        text = lib.TessBaseAPIGetHOCRText(api, 0)
        try:
            return ctypes.string_at(text).decode("utf-8", "replace") if text else ""
        finally:
            if text:
                lib.TessDeleteText(text)
            lib.TessBaseAPIClear(api)

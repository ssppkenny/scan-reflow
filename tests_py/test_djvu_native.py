"""The ctypes DjVu reader gives the same pages as the djvulibre-python binding."""

from pathlib import Path

import numpy as np
import pytest

BOOK = Path(__file__).resolve().parent.parent / "archimedes.djvu"


def _native():
    from page_segmentation import djvu_native

    try:
        djvu_native.load_library()
    except ImportError as exc:
        pytest.skip(str(exc))
    return djvu_native.NativeDjvuDocument


def test_native_pages_equal_the_binding():
    native = _native()
    pytest.importorskip("djvu.decode")
    if not BOOK.exists():
        pytest.skip("archimedes.djvu not here")
    from page_segmentation.djvu import DjvuDocument

    a, b = DjvuDocument(BOOK), native(BOOK)
    assert len(a) == len(b)
    for i in (0, 22, len(a) - 1):
        assert np.array_equal(a.render(i), b.render(i))
    with pytest.raises(IndexError):
        b.render(len(b))
    b.close()


def test_native_reader_refuses_other_files(tmp_path):
    native = _native()
    with pytest.raises(FileNotFoundError):
        native(tmp_path / "none.djvu")
    bad = tmp_path / "bad.djvu"
    bad.write_bytes(b"not a book")
    with pytest.raises(ValueError):
        native(bad)


def test_tesseract_library_reads_like_the_program(monkeypatch):
    from page_segmentation import syllables, tesseract_native
    from page_segmentation.djvu_native import load_library

    try:
        load_library()
    except ImportError as exc:
        pytest.skip(str(exc))
    if not syllables.shutil.which("tesseract") or not BOOK.exists() \
            or not tesseract_native.available(syllables.TESSERACT_LANGUAGES):
        pytest.skip("tesseract, its data or the book are not here")
    page = _native()(BOOK).render(49)[:900]
    program = syllables.read_characters(page)
    monkeypatch.setattr(syllables.shutil, "which", lambda _name: None)
    assert syllables.available()
    assert program and syllables.read_characters(page) == program

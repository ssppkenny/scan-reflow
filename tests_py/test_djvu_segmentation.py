import sys
import types
from pathlib import Path

import numpy as np
import pytest

import page_segmentation.djvu as djvu_mod

REAL_FILE = Path(__file__).resolve().parents[1] / "archimedes.djvu"


def _outline(img, l, t, r, b):
    """Draw a 1 px black frame; exclusive right/bottom bounds r, b."""
    import cv2

    cv2.rectangle(img, (l, t), (r - 1, b - 1), 0, thickness=1)


class _FakeJob:
    def wait(self):
        pass


class _FakePageJob:
    def __init__(self, width, height, pixels):
        self.width, self.height = width, height
        self._pixels = pixels
        self.render_calls = []

    def render(self, mode, page_rect, render_rect, pixel_format, row_alignment=1, buffer=None):
        assert mode == _FAKE.RENDER_COLOR
        assert page_rect == (0, 0, self.width, self.height)
        assert render_rect == page_rect
        assert pixel_format.rows_top_to_bottom is True
        assert pixel_format.y_top_to_bottom is True
        assert row_alignment == 1
        assert buffer is None
        self.render_calls.append((mode, page_rect, render_rect))
        return self._pixels.tobytes()


class _FakePage:
    def __init__(self, job):
        self._job = job

    def decode(self, wait=True):
        assert wait is True
        return self._job


class _FakeDocument:
    def __init__(self, pages):
        self.pages = pages
        self.decoding_job = _FakeJob()


class _FakePixelFormatGrey:
    def __init__(self, bpp=8):
        assert bpp == 8
        self.rows_top_to_bottom = False
        self.y_top_to_bottom = False


class _FakeContext:
    def __init__(self):
        pass

    def new_document(self, uri, cache=1):
        assert isinstance(uri, _FAKE.FileURI)
        return _FAKE._document


_FAKE = types.ModuleType("djvu.decode")
_FAKE.RENDER_COLOR = 1
_FAKE.FileURI = type("FileURI", (), {"__init__": lambda self, path: setattr(self, "path", path)})
_FAKE.Context = _FakeContext
_FAKE.PixelFormatGrey = _FakePixelFormatGrey
_FAKE._document = None


@pytest.fixture()
def stub_djvu(monkeypatch):
    """Install a fake `djvu.decode` in sys.modules; return its document slot."""
    parent = types.ModuleType("djvu")
    parent.decode = _FAKE
    monkeypatch.setitem(sys.modules, "djvu", parent)
    monkeypatch.setitem(sys.modules, "djvu.decode", _FAKE)
    yield _FAKE
    _FAKE._document = None


def _page_with_nested_frames():
    img = np.full((50, 50), 255, dtype=np.uint8)
    _outline(img, 10, 10, 40, 40)  # outer frame
    _outline(img, 20, 20, 30, 30)  # fully enclosed inner frame
    return _FakePageJob(50, 50, img)


def test_render_page_grayscale_decodes_stub(stub_djvu):
    job = _page_with_nested_frames()
    stub_djvu._document = _FakeDocument([_FakePage(job)])

    gray = djvu_mod.render_page_grayscale("book.djvu", 0)

    assert gray.shape == (50, 50)
    assert gray.dtype == np.uint8
    assert gray[10, 10] == 0  # top-left corner of the outer frame
    assert gray[0, 0] == 255  # background
    assert len(job.render_calls) == 1


def test_segment_djvu_page_removes_enclosed_inner(stub_djvu):
    stub_djvu._document = _FakeDocument([_FakePage(_page_with_nested_frames())])

    assert djvu_mod.segment_djvu_page("book.djvu", 0) == [(10, 40, 10, 40)]


def test_segment_djvu_segments_every_page(stub_djvu):
    blank = np.full((10, 10), 255, dtype=np.uint8)
    stub_djvu._document = _FakeDocument(
        [_FakePage(_page_with_nested_frames()), _FakePage(_FakePageJob(10, 10, blank))]
    )

    assert djvu_mod.segment_djvu("book.djvu") == [[(10, 40, 10, 40)], []]


def test_page_index_out_of_range(stub_djvu):
    stub_djvu._document = _FakeDocument([_FakePage(_page_with_nested_frames())])

    with pytest.raises(IndexError, match="out of range"):
        djvu_mod.render_page_grayscale("book.djvu", 1)
    with pytest.raises(IndexError, match="out of range"):
        djvu_mod.render_page_grayscale("book.djvu", -1)


def test_missing_binding_raises_helpful_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "djvu.decode", None)

    with pytest.raises(ImportError, match="djvu-build"):
        djvu_mod.render_page_grayscale("book.djvu", 0)


def test_module_imports_without_binding():
    # The lazy import must not break `import page_segmentation.djvu`.
    assert hasattr(djvu_mod, "render_page_grayscale")
    assert hasattr(djvu_mod, "segment_djvu_page")


@pytest.mark.skipif(not REAL_FILE.exists(), reason="archimedes.djvu not present")
def test_real_file_page_0_matches_ddjvu_oracle():
    pytest.importorskip("djvu.decode")
    gray = djvu_mod.render_page_grayscale(str(REAL_FILE), 0)
    assert gray.shape == (2594, 2049)  # djvudump: DjVu 2049x2594
    assert gray.dtype == np.uint8
    # Same result as rendering page 1 with `ddjvu -format=pgm`.
    assert djvu_mod.segment_djvu_page(str(REAL_FILE), 0)[:5] == [
        (2041, 2049, 0, 7),
        (1127, 1241, 98, 278),
        (597, 699, 106, 274),
        (568, 569, 126, 127),
        (593, 597, 128, 133),
    ]
    assert len(djvu_mod.segment_djvu_page(str(REAL_FILE), 0)) == 127


@pytest.mark.skipif(not REAL_FILE.exists(), reason="archimedes.djvu not present")
def test_real_file_page_count_and_last_page():
    pytest.importorskip("djvu.decode")
    import djvu.decode

    context = djvu.decode.Context()
    document = context.new_document(djvu.decode.FileURI(str(REAL_FILE)))
    document.decoding_job.wait()
    assert len(document.pages) == 337  # djvudump: 337 pages
    last = djvu_mod.render_page_grayscale(str(REAL_FILE), 336)
    assert last.ndim == 2 and last.size > 0

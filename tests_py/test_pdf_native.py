"""PDF pages through PDFium: resolution of scans, errors, choice of the reader."""

import zlib

import numpy as np
import pytest


def _pdf(path, image=None, box=(0, 0, 0, 0), size=(360, 480)):
    """A one-page PDF of `size` points: a gray `image` in `box` (x, y, width, height), or a black square."""
    if image is None:
        content, resources, extra = b"0 g 36 408 36 36 re f", b"<< >>", []
    else:
        x, y, w, h = box
        content = b"q %d 0 0 %d %d %d cm /I Do Q" % (w, h, x, y)
        resources = b"<< /XObject << /I 5 0 R >> >>"
        data = zlib.compress(image.tobytes())
        extra = [b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray /BitsPerComponent 8 "
                 b"/Filter /FlateDecode /Length %d >>\nstream\n%s\nendstream" % (*image.shape[::-1], len(data), data)]
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Contents 4 0 R /Resources %s >>" % (*size, resources),
               b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content), *extra]
    out, places = b"%PDF-1.4\n", []
    for n, body in enumerate(objects, start=1):
        places.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (n, body)
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \n" % p for p in places)
    path.write_bytes(out + b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, start))
    return path


@pytest.fixture
def native():
    from page_segmentation import pdf_native

    try:
        pdf_native.load_library()
    except ImportError as exc:
        pytest.skip(str(exc))
    return pdf_native.NativePdfDocument


def test_an_ordinary_page_is_drawn_at_print_resolution(native, tmp_path):
    doc = native(_pdf(tmp_path / "a.pdf"))
    page = doc.render(0)
    assert len(doc) == 1 and page.shape == (2000, 1500) and page.dtype == np.uint8  # 300 dpi
    assert (page[155:295, 155:295] == 0).all() and (page[400:] == 255).all()  # the square, near the top
    with pytest.raises(IndexError):
        doc.render(1)


def test_a_scan_is_drawn_in_its_own_resolution(native, tmp_path):
    scan = np.random.default_rng(1).integers(0, 256, (960, 720), dtype=np.uint8)
    page = native(_pdf(tmp_path / "scan.pdf", scan, (0, 0, 360, 480))).render(0)
    assert page.shape == scan.shape  # 144 dpi
    assert np.abs(page.astype(int) - scan).mean() < 3
    # a small picture on the page says nothing about it
    assert native(_pdf(tmp_path / "small.pdf", scan, (0, 0, 90, 120))).render(0).shape == (2000, 1500)


def test_a_file_is_opened_by_its_content(native, tmp_path):
    from page_segmentation.documents import open_document

    assert isinstance(open_document(_pdf(tmp_path / "book.djvu")), native)
    text = tmp_path / "book.pdf"
    text.write_text("hello")
    with pytest.raises(ValueError, match="neither"):
        open_document(text)
    text.write_bytes(b"%PDF-1.4 and nothing more")
    with pytest.raises(ValueError, match="damaged"):
        open_document(text)

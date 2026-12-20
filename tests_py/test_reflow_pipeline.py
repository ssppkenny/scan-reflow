"""Tests for layout detection, text structure and reflow (prototype app steps 1-9)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from page_segmentation.layout import (
    PP_DOCLAYOUT_LABELS,
    LayoutDetector,
    Region,
    default_model_path,
    fallback_regions,
)
from page_segmentation.reflow import paragraphs, reflow, render
from page_segmentation.textlayout import (
    PageLayout,
    analyze_page,
    line_pitch_from_profile,
    word_gap_threshold,
    xy_cut_order,
)

FONT = cv2.FONT_HERSHEY_SIMPLEX
WORDS = "alpha beta gamma delta epsilon zeta theta kappa lambda sigma omega".split()


def text_page(lines, x0=60, y0=70, pitch=44, width=1000, height=None, indent_first=False):
    """White page with Hershey text. `lines` is a list of word lists;
    returns (image, list of (x0, x1) word extents per line)."""
    height = height or y0 + pitch * len(lines) + 40
    img = np.full((height, width), 255, np.uint8)
    extents = []
    for i, words in enumerate(lines):
        x = x0 + (40 if indent_first and i == 0 else 0)
        y = y0 + i * pitch
        ext = []
        for w in words:
            (tw, _), _ = cv2.getTextSize(w, FONT, 1.0, 2)
            cv2.putText(img, w, (x, y), FONT, 1.0, 0, 2, cv2.LINE_AA)
            ext.append((x, x + tw))
            x += tw + 22
        extents.append(ext)
    return img, extents


def whole_page(img):
    return [Region((0, 0, img.shape[1], img.shape[0]), "text", 1.0)]


# ---------------------------------------------------------------- layout.py

class FakeSession:
    def __init__(self, rows):
        self.rows = np.array(rows, dtype=np.float32).reshape(-1, 6)
        self.feeds = None

    def run(self, _names, feeds):
        self.feeds = feeds
        pad = np.zeros((100, 6), np.float32)
        pad[: len(self.rows)] = self.rows
        return pad, np.array([len(self.rows)], np.int32)


def test_detector_preprocess_contract():
    sess = FakeSession([])
    det = LayoutDetector(sess)
    det.detect(np.full((960, 480), 255, np.uint8))
    assert sess.feeds["image"].shape == (1, 3, 480, 480)
    assert sess.feeds["image"].dtype == np.float32
    np.testing.assert_allclose(sess.feeds["scale_factor"], [[0.5, 1.0]])


def test_detector_decodes_thresholds_and_clips():
    text = PP_DOCLAYOUT_LABELS.index("text")
    image = PP_DOCLAYOUT_LABELS.index("image")
    sess = FakeSession([
        [text, 0.9, 10.2, 20.7, 300.0, 120.0],
        [image, 0.8, 100, 200, 900, 1300],   # clipped to the page
        [text, 0.2, 0, 0, 50, 50],           # below threshold
    ])
    regions = LayoutDetector(sess).detect(np.full((1000, 800), 255, np.uint8))
    assert [(r.kind, r.box) for r in regions] == [
        ("text", (10, 20, 300, 120)),
        ("image", (100, 200, 800, 1000)),
    ]
    assert regions[0].is_text and not regions[1].is_text


def test_detector_drops_nested_duplicates():
    text = PP_DOCLAYOUT_LABELS.index("text")
    sess = FakeSession([[text, 0.9, 0, 0, 500, 500], [text, 0.6, 10, 10, 200, 200]])
    regions = LayoutDetector(sess).detect(np.full((600, 600), 255, np.uint8))
    assert len(regions) == 1 and regions[0].score == pytest.approx(0.9)


def test_fallback_regions():
    img, _ = text_page([WORDS[:4], WORDS[4:8]])
    (r,) = fallback_regions(img)
    assert r.kind == "text"
    x0, y0, x1, y1 = r.box
    assert x0 <= 62 and y0 < 70 and y1 > 70 + 44 - 10
    assert fallback_regions(np.full((100, 100), 255, np.uint8)) == []


@pytest.mark.skipif(not Path(default_model_path()).exists(), reason="model not downloaded")
def test_real_model_runs():
    pytest.importorskip("onnxruntime")
    img, _ = text_page([WORDS[:5]] * 12, height=900)
    regions = LayoutDetector.from_onnx().detect(img)
    assert all(r.kind in PP_DOCLAYOUT_LABELS for r in regions)


# ---------------------------------------------------------------- textlayout.py

def test_lines_words_and_order():
    lines = [WORDS[0:4], WORDS[4:7], WORDS[7:11]]
    img, extents = text_page(lines)
    layout, labels = analyze_page(img, whole_page(img))
    (region,) = layout.regions
    assert len(region.lines) == 3
    for ln, ext in zip(region.lines, extents):
        assert len(ln.words) == len(ext)
        # words left to right, matching the drawn extents
        for w, (ex0, ex1) in zip(ln.words, ext):
            assert abs(w.box[0] - ex0) <= 3 and abs(w.box[2] - ex1) <= 3
        # glyphs left to right inside each word
        for w in ln.words:
            cx = [(g.box[0] + g.box[2]) / 2 for g in w.glyphs]
            assert cx == sorted(cx)
    assert region.line_pitch == pytest.approx(44, abs=1.5)
    assert labels.shape == img.shape and labels.max() > 0


def test_i_dot_is_one_glyph():
    # Statistics need text around the word: a page holding only "ii" has
    # four components, too few to tell dots from letters.
    img, _ = text_page([WORDS[0:3] + ["ii"] + WORDS[3:5]] * 4)
    layout, _ = analyze_page(img, whole_page(img))
    word = layout.regions[0].lines[0].words[3]
    assert len(word.glyphs) == 2
    assert all(len(g.components) == 2 for g in word.glyphs)


def test_touching_lines_are_split():
    img, _ = text_page([WORDS[0:4]] * 6)
    cv2.line(img, (300, 80), (300, 110), 0, 3)  # joins lines 1 and 2
    layout, _ = analyze_page(img, whole_page(img))
    assert len(layout.regions[0].lines) == 6


def test_wide_justified_gap_stays_one_line():
    img = np.full((200, 1400), 255, np.uint8)
    for x, w in [(40, "word"), (500, "far"), (1100, "away")]:
        cv2.putText(img, w, (x, 100), FONT, 1.0, 0, 2, cv2.LINE_AA)
    layout, _ = analyze_page(img, whole_page(img))
    (ln,) = layout.regions[0].lines
    assert len(ln.words) == 3


def test_line_cut_by_detector_is_merged_but_columns_are_not():
    img, _ = text_page([WORDS[0:3]] * 10, width=1400)
    right, _ = text_page([WORDS[3:6]] * 10, x0=760, width=1400)
    two_cols = np.minimum(img, right)
    cols = [Region((0, 0, 700, two_cols.shape[0]), "text", 0.9),
            Region((700, 0, 1400, two_cols.shape[0]), "text", 0.9)]
    layout, _ = analyze_page(two_cols, cols)
    assert len(layout.regions) == 2
    cut = [Region((0, 0, 250, img.shape[0]), "text", 0.9),
           Region((250, 0, 1400, img.shape[0]), "text", 0.9)]
    layout, _ = analyze_page(img, cut)
    assert len(layout.regions) == 1 and len(layout.regions[0].lines) == 10


def test_missed_text_is_recovered():
    img, _ = text_page([WORDS[0:4]] * 6)
    layout, _ = analyze_page(img, [Region((0, 0, 1000, 140), "text", 0.9)])
    assert sum(len(r.lines) for r in layout.regions) == 6


def test_xy_cut_two_columns_then_footer():
    boxes = [(520, 50, 900, 600), (50, 50, 450, 600), (50, 650, 900, 700), (50, 0, 900, 40)]
    assert xy_cut_order(boxes) == [3, 1, 0, 2]


def test_word_gap_threshold_finds_valley():
    rng = np.random.default_rng(1)
    gaps = np.concatenate([rng.uniform(0.0, 0.25, 500), rng.uniform(0.55, 1.4, 120)])
    assert 0.25 <= word_gap_threshold(gaps) <= 0.55
    assert np.isnan(word_gap_threshold([0.1, 0.1]))  # no split without two gap classes
    assert np.isnan(word_gap_threshold([0.3]))


def test_line_pitch_from_profile():
    prof = np.zeros(600)
    for y in range(20, 580, 37):
        prof[y:y + 15] = 100
    assert line_pitch_from_profile(prof, 15) == pytest.approx(37, abs=1)
    assert line_pitch_from_profile(np.ones(600), 15) == 0.0


def test_json_round_trip():
    img, _ = text_page([WORDS[0:4], WORDS[4:8]])
    layout, _ = analyze_page(img, whole_page(img))
    again = PageLayout.from_json(layout.to_json())
    assert again == layout


# ---------------------------------------------------------------- reflow.py

@pytest.fixture(scope="module")
def paragraph_page():
    full = WORDS[0:5]
    lines = [full, full, full, WORDS[6:8],   # paragraph 1 (short last line)
             full, WORDS[0:3]]               # paragraph 2 (indented first line)
    img, _ = text_page(lines, height=360)
    # indent paragraph 2: shift its first line right by 40 px
    y0 = 70 + 4 * 44 - 32
    img[y0:y0 + 44, 100:] = img[y0:y0 + 44, 60:-40].copy()
    img[y0:y0 + 44, 60:100] = 255
    layout, labels = analyze_page(img, whole_page(img))
    return img, layout, labels


def test_paragraphs(paragraph_page):
    _img, layout, _ = paragraph_page
    assert paragraphs(layout.regions[0]) == [[0, 1, 2, 3], [4, 5]]


def all_words(layout):
    return [(ri, li, wi) for ri, r in enumerate(layout.regions)
            for li, ln in enumerate(r.lines) for wi in range(len(ln.words))]


@pytest.mark.parametrize("width,zoom", [(400, 0.6), (700, 1.0), (1500, 1.6), (300, 2.0)])
def test_reflow_places_every_word_once_in_order(paragraph_page, width, zoom):
    _img, layout, _ = paragraph_page
    res = reflow(layout, width, zoom)
    placed = [(p.region, p.line, p.word) for p in res.placements]
    assert placed == all_words(layout)
    for p in res.placements:
        x0, y0, x1, y1 = p.dst
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= res.height
    # reading order on the output page: each next word is to the right on
    # the same row, or starts a lower row
    for a, b in zip(res.placements, res.placements[1:]):
        same_row = min(a.dst[3], b.dst[3]) > max(a.dst[1], b.dst[1])
        if same_row:
            assert b.dst[0] >= a.dst[2]
        else:
            assert b.dst[1] > a.dst[1]


def test_reflow_zoom_scales_words(paragraph_page):
    _img, layout, _ = paragraph_page
    a = reflow(layout, 5000, 1.0).placements[0]
    b = reflow(layout, 5000, 2.0).placements[0]
    wa, wb = a.dst[2] - a.dst[0], b.dst[2] - b.dst[0]
    assert wb == pytest.approx(2 * wa, abs=2)


def test_reflow_narrow_page_makes_more_lines(paragraph_page):
    _img, layout, _ = paragraph_page
    wide = reflow(layout, 2000, 1.0)
    narrow = reflow(layout, 500, 1.0)
    assert narrow.height > wide.height


def test_reflow_blocks_and_furniture():
    img, _ = text_page([WORDS[0:4]] * 3, height=600)
    cv2.rectangle(img, (100, 300), (700, 500), 0, -1)
    regions = [Region((0, 0, 1000, 200), "text", 0.9),
               Region((100, 300, 701, 501), "image", 0.9),
               Region((400, 540, 600, 590), "number", 0.9)]
    layout, labels = analyze_page(img, regions)
    res = reflow(layout, 300, 1.0)
    blocks = [p for p in res.placements if p.word < 0]
    assert len(blocks) == 1
    bx0, by0, bx1, by1 = blocks[0].dst
    assert bx1 - bx0 <= 300 and (by1 - by0) == pytest.approx(200 * (bx1 - bx0) / 601, abs=2)
    assert not any(layout.regions[p.region].kind == "number" for p in res.placements)
    out = render(res, img, labels, layout)
    assert out.shape == (res.height, 300) and out.dtype == np.uint8
    assert (out[by0:by1, bx0:bx1] < 128).mean() > 0.9  # the black block is drawn


def test_render_copies_only_word_ink(paragraph_page):
    img, layout, labels = paragraph_page
    res = reflow(layout, 1000, 1.0, margin=60)
    out = render(res, img, labels, layout)
    ink_in = (img < 128).sum()
    ink_out = (out < 128).sum()
    assert ink_out == pytest.approx(ink_in, rel=0.05)


# ---------------------------------------------------------------- book.py

class FakeSource:
    def __init__(self, pages):
        self.pages = pages
        self.renders = 0

    def __len__(self):
        return len(self.pages)

    def render(self, i):
        self.renders += 1
        return self.pages[i]


def test_book_session_caches_and_draws(paragraph_page):
    from page_segmentation.book import BookSession, png_bytes

    img, _layout, _labels = paragraph_page
    src = FakeSource([img, np.full_like(img, 255)])
    sess = BookSession(src, detector=None, straighten=False)
    assert sess.page_count == 2
    assert sess.analysis(0) is None
    a = sess.segment(0)
    assert sess.segment(0) is a and src.renders == 1
    assert a.counts["lines"] == 6 and a.counts["words"] > 0
    vis = sess.overlay(a, regions=True, lines=True, words=True, letters=True)
    assert vis.shape == img.shape + (3,)
    res, out = sess.reflow(a, 500, 1.0)
    assert out.shape == (res.height, 500)
    assert png_bytes(vis, 200)[:8] == b"\x89PNG\r\n\x1a\n"
    blank = sess.segment(1)
    assert blank.layout.regions == []
    assert sess.reflow(blank, 400, 1.0)[1].shape[1] == 400


REAL_FILE = Path(__file__).resolve().parents[1] / "archimedes.djvu"


@pytest.mark.skipif(not REAL_FILE.exists(), reason="archimedes.djvu not present")
@pytest.mark.skipif(not Path(default_model_path()).exists(), reason="model not downloaded")
def test_real_page_328_reflows_every_word():
    pytest.importorskip("djvu.decode")
    pytest.importorskip("onnxruntime")
    from page_segmentation.book import BookSession
    from page_segmentation.djvu import DjvuDocument

    sess = BookSession(DjvuDocument(REAL_FILE), BookSession.default_detector())
    a = sess.segment(327)
    c = a.counts
    assert c["lines"] >= 36 and c["words"] >= 280  # poem is one block
    res, _img = sess.reflow(a, 700, 0.7, include_furniture=True)
    placed = [(p.region, p.line, p.word) for p in res.placements if p.word >= 0]
    assert placed == all_words(a.layout)

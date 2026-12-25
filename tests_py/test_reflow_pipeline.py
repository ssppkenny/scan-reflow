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
    img, _ = text_page([WORDS[k:k + 3] + ["ii"] + WORDS[3 + k:5 + k] for k in range(4)])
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
    # varied lines: identical lines would line their word gaps up into a
    # gutter, which real justified text never does
    left_lines = [WORDS[k % 5:k % 5 + 3] for k in range(10)]
    img, _ = text_page(left_lines, width=1400)
    right, _ = text_page([WORDS[3 + k % 4:6 + k % 4] for k in range(10)], x0=760, width=1400)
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
    img, _ = text_page([WORDS[k:k + 4] for k in range(6)])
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


# ------------------------------------------------- display lines and blocks

def _stack(*pages):
    h = sum(p.shape[0] for p in pages)
    out = np.full((h, max(p.shape[1] for p in pages)), 255, np.uint8)
    y = 0
    for p in pages:
        out[y:y + p.shape[0], : p.shape[1]] = p
        y += p.shape[0]
    return out


def test_centred_missed_line_is_a_display_block():
    body = [WORDS[0:6], WORDS[2:8], WORDS[4:10], WORDS[1:7]]
    top, ext = text_page(body, width=1000)
    right = int(np.median([e[-1][1] for e in ext]))
    # "x2 + y2 = z2" with raised exponents: many symbols off the baseline
    mid = np.full((110, 1000), 255, np.uint8)
    x = (60 + right) // 2 - 180
    for sym in ["a", "x", "2", "+", "b", "y", "2", "=", "c", "z", "2"]:
        if sym == "2":
            cv2.putText(mid, sym, (x, 60), FONT, 0.6, 0, 2, cv2.LINE_AA)
            x += 30
        else:
            cv2.putText(mid, sym, (x, 70), FONT, 1.0, 0, 2, cv2.LINE_AA)
            x += 34
    bottom, _ = text_page(body, width=1000)
    page = _stack(top, mid, bottom)
    h1 = top.shape[0]
    h2 = h1 + mid.shape[0]
    regions = [Region((40, 30, 980, h1), "text", 0.9),
               Region((40, h2 + 30, 980, page.shape[0]), "text", 0.9)]
    layout, _ = analyze_page(page, regions)
    kinds = [r.kind for r in layout.regions]
    assert kinds == ["text", "formula", "text"]
    # a centred line of plain words (a verse line) stays text
    plain, _ = text_page([["x", "y", "z"]], x0=(60 + right) // 2 - 60, width=1000)
    layout, _ = analyze_page(_stack(top, plain, bottom), regions)
    assert [r.kind for r in layout.regions] == ["text", "text", "text"]


def test_tall_block_inside_a_text_box_is_not_inline():
    left, _ = text_page([WORDS[0:6]] * 3, width=1400)
    right, _ = text_page([WORDS[3:6]] * 12, x0=760, y0=70 + 3 * 44, width=1400,
                         height=70 + 15 * 44 + 40)
    page = np.minimum(np.pad(left, ((0, right.shape[0] - left.shape[0]), (0, 0)),
                             constant_values=255), right)
    # a table (grid with digits) in the left column, beside the right column
    t0, t1 = 70 + 4 * 44, 70 + 10 * 44
    cv2.rectangle(page, (70, t0), (600, t1), 0, 3)
    cv2.line(page, (70, (t0 + t1) // 2), (600, (t0 + t1) // 2), 0, 3)
    for k, x in enumerate(range(150, 600, 130)):
        cv2.line(page, (x + 50, t0), (x + 50, t1), 0, 3)
        cv2.putText(page, str(k + 1), (x - 20, t0 + 90), FONT, 2.0, 0, 4)
    regions = [Region((40, 30, 1380, page.shape[0]), "text", 0.9),
               Region((60, t0 - 10, 610, t1 + 10), "table", 0.6)]
    layout, _ = analyze_page(page, regions)
    assert any(r.kind == "table" for r in layout.regions)


def test_a_drawing_leaves_the_text_but_a_large_title_stays_whole():
    from page_segmentation.layout import Region
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _release_oversized

    pm = PageMetrics(char_lo=19, char_hi=45, char_h=30, letter_gap=4, word_gap_hi=20, pitch=45)

    def released(region, boxes):
        boxes = np.array(boxes)
        regions, owner = _release_oversized([region], np.zeros(len(boxes), int), boxes, pm, (1000, 1000))
        return [r.kind for r in regions[1:]], owner.tolist()

    letters = [(200 + 30 * k, 300, 220 + 30 * k, 330) for k in range(6)]
    assert released(Region((200, 300, 380, 330), "text", 0.9), letters + [(100, 250, 390, 500)]) == (
        ["image"], [0] * 6 + [1])
    # the detector's box misses the first letter of a title in large letters
    title = [(100 + 90 * k, 300, 180 + 90 * k, 400) for k in range(5)]
    assert released(Region((190, 300, 540, 400), "paragraph_title", 0.9), title) == ([], [0] * 5)


def test_dash_set_apart_stays_in_its_line():
    body = [WORDS[0:6], WORDS[2:8], WORDS[4:10], WORDS[1:7], WORDS[3:9]]
    page, ext = text_page(body, width=1000)
    # line 3: a dash, then a justified (wide) space before its first word
    y = 70 + 2 * 44
    page[y - 48:y + 14, :] = 255
    words, _ = text_page([WORDS[4:9]], x0=125, y0=y, width=1000, height=page.shape[0])
    page = np.minimum(page, words)
    cv2.line(page, (60, y - 10), (90, y - 10), 0, 3)  # an em dash: shorter than a pitch
    layout, _ = analyze_page(page, [Region((40, 30, 980, page.shape[0] - 10), "text", 0.9)])
    assert [r.kind for r in layout.regions] == ["text"]
    lines = layout.regions[0].lines
    assert len(lines) == len(body)
    assert lines[2].words[0].box[0] <= 60 and len(lines[2].words) == 6


def test_dialogue_lines_at_the_indent_are_not_verse():
    from page_segmentation.reflow import _flow

    para = [WORDS[0:6], WORDS[2:8], WORDS[4:10], WORDS[1:5]]
    top, _ = text_page(para, width=1000, indent_first=True)
    mid, _ = text_page([WORDS[3:6], WORDS[5:9]], x0=100, width=1000)  # at the indent
    bottom, _ = text_page(para, width=1000, indent_first=True)
    page = _stack(top, mid, bottom)
    h1, h2 = top.shape[0], top.shape[0] + mid.shape[0]
    regions = [Region((40, 30, 980, h1), "text", 0.9),
               Region((80, h1 + 20, 980, h2), "text", 0.9),
               Region((40, h2 + 30, 980, page.shape[0]), "text", 0.9)]
    layout, _ = analyze_page(page, regions)
    flow = _flow(layout, False, 22.0)
    kinds = [f[1] for f in flow if f[0] == "para"]
    assert "verse" not in kinds
    assert len(kinds) == 4  # paragraph, two dialogue lines, paragraph


def test_text_box_over_a_drawing_leaves_its_strokes():
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _give_overlap_to_pictures

    pm = PageMetrics(char_lo=15, char_hi=30, char_h=20, letter_gap=4, word_gap_hi=20, pitch=40)
    regions = [Region((0, 0, 500, 300), "image", 0.9), Region((100, 250, 1000, 600), "text", 0.9)]
    boxes = np.array([
        [700, 260, 715, 280], [718, 260, 733, 280],   # text beside the picture
        [470, 255, 476, 295],                          # a stroke of the drawing
        [600, 260, 615, 280], [618, 260, 633, 280],   # text chained to it
        [150, 262, 165, 282], [168, 262, 183, 282],   # a line of words inside the box
        [195, 262, 210, 282], [213, 262, 228, 282],
        [150, 400, 165, 420],                          # text below the picture
    ])
    owner = np.array([1] * len(boxes))
    out = _give_overlap_to_pictures(regions, owner, boxes, pm)
    assert out[2] == 0  # the stroke goes to the picture
    assert (out[[0, 1, 3, 4, 5, 6, 7, 8, 9]] == 1).all()


def test_text_column_continues_into_a_picture_box():
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _give_overlap_to_pictures

    pm = PageMetrics(char_lo=15, char_hi=30, char_h=20, letter_gap=4, word_gap_hi=20, pitch=40)
    regions = [Region((0, 200, 1000, 900), "chart", 0.9), Region((100, 100, 900, 245), "text", 0.9)]
    boxes = np.array([
        [100, 210, 115, 230], [118, 210, 133, 230], [145, 210, 180, 230],  # the column's last line
        [100, 250, 115, 270], [118, 250, 133, 270],                         # next line, in the chart box
        [145, 250, 160, 270], [163, 250, 178, 270],
        [50, 240, 600, 800],                                                # the chart's axes
        [100, 600, 115, 620], [130, 600, 145, 620],                         # a label far below
    ])
    owner = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    out = _give_overlap_to_pictures(regions, owner, boxes, pm)
    assert (out[3:7] == 1).all()
    assert (out[7:] == 0).all()
    # letters of the picture right below that line: text set inside the
    # picture's shape stays with it, whole
    narrow = np.vstack([boxes, [[120, 290, 135, 310]]])
    out = _give_overlap_to_pictures(regions, np.append(owner, 0), narrow, pm)
    assert (out[3:] == 0).all()


def test_last_line_under_a_paragraph_is_not_a_caption():
    para = [WORDS[0:6], WORDS[2:8], WORDS[4:10], WORDS[1:7], WORDS[0:3]]
    top, _ = text_page(para, width=1000, indent_first=True)
    pic = np.full((400, 1000), 255, np.uint8)
    cv2.rectangle(pic, (30, 20), (990, 380), 0, 4)
    cv2.circle(pic, (500, 200), 120, 0, 4)
    page = _stack(top, pic)
    h1 = top.shape[0]
    # the detector boxed the short last line apart and called it a caption
    regions = [Region((40, 30, 980, 70 + 3 * 44 + 12), "text", 0.9),
               Region((40, 70 + 4 * 44 - 30, 600, 70 + 4 * 44 + 12), "figure_title", 0.6),
               Region((20, h1, 1000, page.shape[0]), "image", 0.8)]
    layout, _ = analyze_page(page, regions)
    assert [r.kind for r in layout.regions if r.is_text] == ["text", "text"]


def test_numerators_boxed_apart_rejoin_their_fractions():
    # a line with two inline fractions; the detector boxed the row of
    # numerators apart from the line holding the bars and denominators
    body = [WORDS[0:6], WORDS[2:8], WORDS[4:10]]
    page, _ = text_page(body, width=1000, height=400)
    y = 70 + 4 * 44
    words, _ = text_page([["result", "and", "also"]], y0=y, width=1000, height=400)
    page = np.minimum(page, words)
    for x in (400, 560):  # bars after the words, digits above and below
        cv2.line(page, (x, y - 10), (x + 40, y - 10), 0, 2)
        cv2.putText(page, "7", (x + 10, y - 16), FONT, 0.8, 0, 2, cv2.LINE_AA)
        cv2.putText(page, "3", (x + 10, y + 16), FONT, 0.8, 0, 2, cv2.LINE_AA)
    regions = [Region((40, 30, 980, 70 + 2 * 44 + 14), "text", 0.9),
               Region((390, y - 40, 620, y - 15), "text", 0.6),   # numerators
               Region((40, y - 14, 980, y + 24), "text", 0.6)]    # bars and line
    layout, _ = analyze_page(page, regions)
    lines = [ln for r in layout.regions for ln in r.lines if ln.box[1] > 70 + 2 * 44 + 14]
    assert len(lines) == 1  # no separate line of numerators
    # each fraction is one glyph: numerator, bar and denominator together
    tall = [g for w in lines[0].words for g in w.glyphs if g.box[0] >= 390 and g.box[3] - g.box[1] > 40]
    assert len(tall) == 2


def test_small_mark_is_no_fraction_bar_for_a_wider_piece():
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _rejoin_fraction_parts

    pm = PageMetrics(char_lo=15, char_hi=30, char_h=20, letter_gap=4, word_gap_hi=20, pitch=40)
    # line 0: the hook and dot of a "?"; line 1 below: a word glyph and a breve
    boxes = np.array([(100, 10, 113, 25), (103, 28, 110, 33), (20, 10, 90, 33),
                      (60, 40, 160, 70), (200, 40, 260, 70)])
    lines = _rejoin_fraction_parts([[0, 1, 2], [3, 4]], boxes, pm)
    assert sorted(map(sorted, lines)) == [[0, 1, 2], [3, 4]]
    # a real bar with its denominator takes the numerator of another line
    boxes = np.array([(100, 50, 140, 52), (110, 55, 125, 70), (20, 50, 90, 70),
                      (110, 30, 125, 47), (300, 30, 400, 47)])
    lines = _rejoin_fraction_parts([[0, 1, 2], [3, 4]], boxes, pm)
    assert sorted(map(sorted, lines)) == [[0, 1, 2, 3], [4]]


def test_blank_page_with_a_few_specks_has_an_empty_layout():
    from page_segmentation.textlayout import analyze_page

    img = np.full((800, 600), 255, np.uint8)
    img[100:103, 100:103] = 0
    img[500:502, 300:304] = 0
    layout = analyze_page(img, [])[0]
    assert not layout.regions


def test_word_gap_threshold_is_not_moved_by_one_stray_gap():
    from page_segmentation.textlayout import word_gap_threshold

    # a full page: whole-pixel gaps at x-height 21, letters around 3 px,
    # stretched justified spaces around 18 px, a few gaps in between
    rng = np.random.default_rng(0)
    px = np.concatenate([np.clip(np.round(rng.normal(3, 1, 1500)), 1, None),
                         np.clip(np.round(rng.normal(18, 5, 380)), 8, None)])
    gaps = px / 21.0
    t = word_gap_threshold(gaps)
    assert 5 / 21 < t < 11 / 21
    for stray in range(1, 41):
        with_stray = word_gap_threshold(np.append(gaps, stray / 21.0))
        moved = (gaps > min(t, with_stray)) & (gaps <= max(t, with_stray))
        assert moved.sum() <= 0.01 * len(gaps)


def _pieces(*sizes):
    from page_segmentation.textlayout import Glyph

    return [[Glyph((0, 0, 1, 1), [0])] * n for n in sizes]


@pytest.mark.parametrize("sizes,gaps,expected", [
    # "был о б я з а т е л ь н о": one spaced word among ordinary ones
    ((3, 1, 1, 1, 1, 5, 4), (20, 6, 5, 6, 21, 19), [3, 4, 5, 4]),
    # most of the line is letter-spaced
    ((1, 1, 1, 1, 1, 1, 1, 1), (6, 5, 6, 20, 5, 6, 5), [4, 4]),
    # "н и ч н ы м вектором": two-stroke letters are two glyphs
    ((1, 2, 1, 1, 2, 2, 10), (12, 10, 11, 12, 10, 94), [9, 10]),
    # a heading: one letter-spaced word
    ((1, 1, 1, 1, 1), (15, 14, 15, 16), [5]),
    # ordinary words beside the wide spaces of dashes
    ((1, 5, 4, 6, 1, 3), (33, 13, 12, 33, 32), [1, 5, 4, 6, 1, 3]),
    # an ordinary justified line
    ((3, 1, 5, 2, 6), (20, 21, 24, 19), [3, 1, 5, 2, 6]),
])
def test_letter_spaced_words_are_joined(sizes, gaps, expected):
    from page_segmentation.textlayout import _join_letter_spaced

    assert [len(w) for w in _join_letter_spaced(_pieces(*sizes), list(gaps), 0.8)] == expected


def _hyphen_layout(mark):
    """Two printed lines of letters (x-height 20): "aaa aaa<mark>" / "aaa aaa"."""
    from page_segmentation.textlayout import Glyph, Line, PageLayout, RegionLayout, Word

    n = iter(range(1000))

    def word(x, base, extra=None):
        gl = [Glyph((x + 18 * k, base - 20, x + 18 * k + 15, base), [next(n)]) for k in range(3)]
        if extra:
            dx0, dy0, dx1, dy1 = extra
            gl.append(Glyph((x + 51 + dx0, base + dy0, x + 51 + dx1, base + dy1), [next(n)]))
        return Word((x, min(g.box[1] for g in gl), gl[-1].box[2], max(g.box[3] for g in gl)), gl)

    def line(base, extra):
        ws = [word(100, base), word(170, base, extra)]
        return Line((100, base - 20, ws[-1].box[2], base), (0.0, float(base)), 20.0, ws)

    lines = [line(100, mark), line(140, None)]
    return PageLayout(400, 200, [RegionLayout((100, 80, 240, 140), "text", 1.0, True, lines, 40.0)])


HYPHEN = (3, -12, 11, -8)


def test_word_broken_at_a_line_end_is_joined_without_its_hyphen():
    from page_segmentation.reflow import _word_components

    layout = _hyphen_layout(HYPHEN)
    res = reflow(layout, 1000)
    a, b = res.placements[1], res.placements[2]
    assert a.hyphen_dropped and not b.hyphen_dropped
    assert len(_word_components(layout, a)) == 3
    assert b.dst[0] - a.dst[2] == 3  # a letter gap, not a word space
    assert a.dst[3] == b.dst[3]  # one baseline
    # every word is still placed once, in order
    assert [(p.line, p.word) for p in res.placements] == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_joined_word_breaks_again_at_its_hyphen_when_it_does_not_fit():
    layout = _hyphen_layout(HYPHEN)
    res = reflow(layout, 160, margin=0, justify=False)
    a, b = res.placements[1], res.placements[2]
    assert not a.hyphen_dropped
    assert b.dst[0] == 0 and b.dst[1] > a.dst[1]


@pytest.mark.parametrize("mark", [(3, -12, 40, -9), (3, -4, 7, 0), (3, -4, 9, 0), (3, -14, 7, -5)],
                         ids=["dash", "period", "low mark", "upright mark"])
def test_other_marks_at_a_line_end_are_no_hyphens(mark):
    assert not any(p.hyphen_dropped for p in reflow(_hyphen_layout(mark), 1000).placements)


@pytest.mark.parametrize("mark,hyphen", [((3, -14, 13, -6), True), ((3, -9, 13, -1), False), ((3, -16, 13, -8), True)],
                         ids=["thick hyphen", "wide full stop", "thick and high"])
def test_a_smudged_hyphen_floats_above_the_line(mark, hyphen):
    assert any(p.hyphen_dropped for p in reflow(_hyphen_layout(mark), 1000).placements) is hyphen


def _pm():
    from page_segmentation.metrics import PageMetrics

    return PageMetrics(char_lo=18, char_hi=44, char_h=20, letter_gap=7, word_gap_hi=50, pitch=44)


def _block(kind, box):
    from page_segmentation.textlayout import RegionLayout

    return RegionLayout(box, kind, 1.0, False)


def _numbers(box, rows, words=1):
    from page_segmentation.textlayout import Line, RegionLayout, Word

    line = Line(box, (0.0, float(box[3])), 20.0, [Word(box, [])] * words)
    return RegionLayout(box, "text", 1.0, True, [line] * rows)


def test_two_boxes_of_one_drawing_become_one():
    from page_segmentation.textlayout import _unite_blocks

    out = [_block("image", (180, 250, 1500, 1650)), _numbers((600, 500, 1500, 900), 6, words=8),
           _block("image", (50, 80, 1490, 1840))]
    _unite_blocks(out, _pm())
    assert [(r.kind, r.box) for r in out] == [("image", (50, 80, 1500, 1840)), ("text", (600, 500, 1500, 900))]


def test_long_division_becomes_one_block():
    from page_segmentation.textlayout import _unite_blocks

    out = [_numbers((262, 1136, 1530, 1540), 8, words=10), _numbers((416, 1654, 486, 1695), 1),
           _block("image", (433, 1751, 505, 1800)), _numbers((442, 1707, 528, 1933), 5),
           _block("image", (456, 1848, 527, 1897))]
    _unite_blocks(out, _pm())
    assert [r.box for r in out] == [(262, 1136, 1530, 1540), (416, 1654, 528, 1933)]


def test_label_inside_a_drawing_stays_text():
    from page_segmentation.textlayout import _unite_blocks

    out = [_block("image", (0, 0, 900, 900)), _numbers((100, 100, 160, 130), 1)]
    _unite_blocks(out, _pm())
    assert len(out) == 2


def test_root_sign_is_not_separated_from_its_bar():
    from page_segmentation.textlayout import _clear_gaps

    # root sign, digit, bar, digit: ordered by their middles
    gb = np.array([[1677, 1252, 1703, 1292], [1721, 1260, 1738, 1287],
                   [1704, 1254, 1756, 1258], [1739, 1262, 1757, 1287]])
    assert _clear_gaps(gb).max() <= 1


def test_glyph_box_covers_every_piece_joined_to_it():
    from page_segmentation.textlayout import _line_glyphs, _union

    # 2*144 under a bar, with a narrow "1" standing high above it
    boxes = np.array([[507, 780, 613, 783], [520, 790, 536, 816], [560, 790, 576, 816], [555, 746, 565, 771]])
    for g in _line_glyphs([0, 1, 2, 3], boxes, accent_limit=6.0, char_lo=18):
        assert tuple(g.box) == tuple(_union(boxes[g.components]))


def _letters_and_labels(score):
    """A row of letters running into a picture's box, and a label in it."""
    from page_segmentation.layout import Region

    boxes = [[100 + 25 * k, 100, 120 + 25 * k, 122] for k in range(10)] + [[500, 100, 520, 122]]
    labels = np.zeros((300, 700), np.int32)
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        labels[y0:y1, x0:x1] = k + 1
    regions = [Region((90, 90, 250, 130), "text", 0.9), Region((250, 50, 650, 280), "image", score)]
    owner = np.array([0] * 6 + [1] * 5)
    return regions, owner, labels, np.array(boxes)


def test_line_end_in_a_picture_box_goes_back_to_its_line():
    from page_segmentation.textlayout import _rows_back_to_text

    regions, owner, labels, boxes = _letters_and_labels(0.0)
    assert _rows_back_to_text(regions, owner, labels, boxes, _pm()).tolist() == [0] * 10 + [1]
    # a picture the detector found keeps what it has
    regions, owner, labels, boxes = _letters_and_labels(0.9)
    assert _rows_back_to_text(regions, owner, labels, boxes, _pm()).tolist() == owner.tolist()


def test_missed_drawing_is_found_but_a_frame_is_not():
    from page_segmentation.textlayout import _missed_drawings

    labels = np.zeros((900, 900), np.int32)
    labels[100:400, 100:105] = labels[100:105, 100:400] = labels[395:400, 100:400] = labels[100:400, 395:400] = 1
    labels[500:800, 100:105] = labels[500:505, 100:400] = labels[640:645, 100:400] = 2
    boxes = np.array([[100, 100, 400, 400], [100, 500, 400, 800]])
    assert [r.box for r in _missed_drawings([0, 1], boxes, labels, _pm())] == [(100, 500, 400, 800)]


def test_title_keeps_its_decorated_initial():
    from page_segmentation.textlayout import _title_initials

    row = [[100, 40, 130, 122]] + [[140 + 25 * k, 100, 160 + 25 * k, 122] for k in range(5)]
    tall = np.array([True] + [False] * 5)
    assert _title_initials(np.array(row), tall, _pm()).tolist() == [True] + [False] * 5
    # a stroke reaching far below the row, or two rows of letters
    assert not _title_initials(np.array([[100, 40, 130, 300]] + row[1:]), tall, _pm()).any()
    two = row + [[140, 200, 160, 222]]
    assert not _title_initials(np.array(two), np.array([True] + [False] * 6), _pm()).any()


def test_picture_box_follows_short_dashes_but_not_dust():
    from page_segmentation.textlayout import _follow_dashes

    pm = _pm()
    n = int(pm.char_h * 0.7)
    dashes = [[200 + 2 * n * k, 100, 200 + 2 * n * k + n, 104] for k in range(4)]
    dust = [[100, 300, 100 + n, 304]]
    box = (50, 90, 195, 200)
    got = _follow_dashes(np.array(dashes + dust), box, pm)
    assert tuple(int(v) for v in got) == (50, 90, dashes[-1][2], 200)


def test_caption_block_is_not_split_by_caption_extraction():
    from page_segmentation.layout import Region
    from page_segmentation.textlayout import _extract_picture_captions

    pm = _pm()
    h, step = int(pm.char_h), int(pm.pitch * 1.4)
    rows = [[120 + 25 * k, 310 + step * n, 140 + 25 * k, 310 + step * n + h] for n in range(3) for k in range(5)]
    # the first two rows stand close together, the third farther away
    for b in rows[5:10]:
        b[1], b[3] = 310 + int(pm.pitch), 310 + int(pm.pitch) + h
    body = [[20 + 25 * k, 700, 40 + 25 * k, 700 + h] for k in range(30)]
    boxes = np.array([[100, 100, 300, 300]] + rows + body)
    owner = np.array([0] + [1] * 15 + [2] * 30)
    for kind, count in (("figure_title", 3), ("text", 4)):
        regions = [Region((100, 100, 300, 300), "image", 0.9), Region((110, 305, 290, 500), kind, 0.9),
                   Region((20, 690, 770, 1200), "text", 0.9)]
        assert len(_extract_picture_captions(regions, owner, boxes, pm)[0]) == count


def _page_of_words(widths, per_line, indent=0):
    """A text region of words `widths` wide, 10 px apart, `per_line` a line."""
    from page_segmentation.textlayout import Line, PageLayout, RegionLayout, Word

    lines, y = [], 100
    for k in range(0, len(widths), per_line):
        x, words = 100 + (indent if k == 0 else 0), []
        for w in widths[k:k + per_line]:
            words.append(Word((x, y, x + w, y + 20), []))
            x += w + 10
        lines.append(Line((words[0].box[0], y, x - 10, y + 20), (0.0, float(y + 20)), 14.0, words))
        y += 40
    x1 = max(ln.box[2] for ln in lines)
    return PageLayout(1200, 800, [RegionLayout((100, 100, x1, y - 20), "text", 1.0, True, lines, 40.0)])


def test_long_first_word_does_not_leave_the_screen():
    res = reflow(_page_of_words([380, 300, 300, 300, 300], 2, indent=90), 400, margin=0)
    assert max(p.dst[2] for p in res.placements) <= 400


def test_phone_check_counts_loose_rows_and_shrunk_words():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    from check_phone import measure

    # words of 60 fill rows of 210 exactly (margins 6), words of 120 leave holes
    even = _page_of_words([59] * 12, 6)
    holes = _page_of_words([120] * 12, 6)
    wide = _page_of_words([60] * 6 + [500], 7)
    assert measure(even, reflow(even, 210))["loose"] == []
    got = measure(holes, reflow(holes, 210))
    assert got["rows"] == len(got["loose"]) == 11 and got["words"] == [] and got["outside"] == 0
    assert len(measure(wide, reflow(wide, 210))["words"]) == 1


def test_breve_under_a_picture_box_goes_to_its_letter():
    from page_segmentation.layout import Region
    from page_segmentation.textlayout import _accents_to_their_letters

    regions = [Region((100, 200, 500, 230), "text", 0.9), Region((50, 50, 300, 300), "image", 0.9)]
    letters = [[100 + 25 * k, 200, 120 + 25 * k, 222] for k in range(8)]
    breve, dot = [103, 190, 117, 196], [60, 100, 66, 106]  # over the first letter; part of the drawing
    boxes = np.array(letters + [breve, dot])
    owner = np.array([0] * 8 + [1, 1])

    def ink(boxes):
        lab = np.zeros((320, 520), np.int32)
        for k, (x0, y0, x1, y1) in enumerate(boxes):
            lab[y0:y1, x0:x1] = k + 1
        return lab

    assert _accents_to_their_letters(regions, owner, ink(boxes), boxes, _pm()).tolist() == [0] * 9 + [1]
    # touching ink of the drawing itself: it stays
    boxes = np.array(letters + [breve, [116, 150, 122, 191]])
    assert _accents_to_their_letters(regions, owner, ink(boxes), boxes, _pm()).tolist() == owner.tolist()


def _spelled(words, hyphen=None):
    """One-region page of letters 10 px wide, 2 px apart; a word is its letter
    count, or (count, breaks). `hyphen`: index of a line that ends with one."""
    from page_segmentation.textlayout import Glyph, Line, PageLayout, RegionLayout, Word

    lines, y, c = [], 100, 0
    for k, line in enumerate(words):
        x, out = 100, []
        for n, w in enumerate(line):
            count, breaks = w if isinstance(w, tuple) else (w, ())
            gl = []
            for _ in range(count):
                gl.append(Glyph((x, y, x + 10, y + 20), [c]))
                x, c = x + 12, c + 1
            if k == hyphen and n == len(line) - 1:
                gl.append(Glyph((x, y + 9, x + 8, y + 12), [c]))
                x, c = x + 10, c + 1
            out.append(Word((gl[0].box[0], y, gl[-1].box[2], y + 20), gl, breaks))
            x += 8
        lines.append(Line((100, y, x, y + 20), (0.0, float(y + 20)), 20.0, out))
        y += 40
    return PageLayout(2000, 800, [RegionLayout((100, 100, max(ln.box[2] for ln in lines), y), "text", 1.0,
                                               True, lines, 40.0)])


def _placed(res):
    return [(p.line, p.word, p.glyphs, p.hyphen_added, p.dst[1] // 40) for p in res.placements]


def test_word_is_broken_at_a_syllable_with_a_printed_hyphen():
    # the long word does not fit after the first one; the hyphen is the one of line 1
    layout = _spelled([[4, (10, (3, 5, 8))], [5, 6], [4]], hyphen=1)
    res = reflow(layout, 150, margin=0)
    got = _placed(res)
    assert got[0][:4] == (0, 0, None, False)
    assert got[1][:4] == (0, 1, (0, 5), False)  # the longest part that fits with its hyphen
    assert got[2][:2] == (1, 1) and got[2][3]
    assert got[3][:4] == (0, 1, (5, 10), False) and got[3][4] > got[1][4]
    assert res.placements[2].dst[2] <= 150
    # without syllables the word moves whole
    whole = reflow(_spelled([[4, 10], [5, 6], [4]], hyphen=1), 150, margin=0)
    assert not any(p.hyphen_added or p.glyphs for p in whole.placements)


def test_a_page_without_hyphens_gets_a_drawn_one():
    layout = _spelled([[4, (10, (3, 5, 8))], [5, 6], [4]])
    res = reflow(layout, 150, margin=0)
    drawn = [p for p in res.placements if p.hyphen_added]
    assert drawn and all(p.word == -1 for p in drawn)
    x0, y0, x1, y1 = drawn[0].dst
    assert x1 - x0 == 10 and y1 - y0 == 4 and x1 <= 150  # half and a fifth of the x-height
    page = np.full((800, 2000), 255, np.uint8)
    page[300:320, 300:400] = 30  # some ink
    out = render(res, page, None, layout)
    assert (out[y0:y1, x0:x1] < 60).all()


def test_the_drawn_hyphen_has_the_size_of_the_broken_word():
    layout = _spelled([[4, 4], [4, (10, (3, 5, 8))], [5, 6], [4]])
    layout.regions[0].lines[0].x_height = 60.0  # a line that is no measure for the text
    drawn = [p for p in reflow(layout, 150, margin=0).placements if p.hyphen_added]
    assert drawn and all(p.dst[2] - p.dst[0] == 10 for p in drawn)


def test_width_for_a_number_of_words():
    from page_segmentation.reflow import width_for_words

    layout = _spelled([[5] * 12] * 12)
    part = width_for_words(layout, 5)
    rows = {}
    for p in reflow(layout, round(part * layout.width) + 1).placements:
        rows[p.dst[1]] = rows.get(p.dst[1], 0) + 1
    assert set(list(rows.values())[:-1]) == {5}
    assert width_for_words(layout, 10) > 1.9 * part  # twice the words, twice the width
    assert width_for_words(_spelled([[5, 5]]), 5) is None  # a title page says nothing


def test_every_glyph_is_placed_once_whatever_the_width():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    from check_phone import measure

    layout = _spelled([[4, (10, (3, 5, 8)), (9, (2, 6))], [(12, (4, 7)), (7, (3, 5))], [(8, (2, 5)), 3]], hyphen=1)
    broken = 0
    for width in range(60, 400, 7):
        m = measure(layout, reflow(layout, width, margin=0))
        assert m["missing"] == 0 and m["outside"] == 0, width
        broken += m["broken"]
    assert broken > 10


def test_syllables_come_from_characters_at_the_same_place():
    from page_segmentation.syllables import available, set_breaks

    if not available():
        pytest.skip("tesseract or pyphen missing")
    layout = _spelled([[10], [4]])
    chars = [(ch, (100 + 12 * k, 100, 110 + 12 * k, 120)) for k, ch in enumerate("вычисление")]
    assert set_breaks(layout, chars) == 3
    assert layout.regions[0].lines[0].words[0].breaks == (2, 5, 7)  # вы-чис-ле-ние
    # two letters printed as one glyph: no break between them
    word = layout.regions[0].lines[0].words[0]
    word.glyphs[1:3] = [type(word.glyphs[0])((112, 100, 134, 120), [1, 2])]
    set_breaks(layout, chars)
    assert word.breaks == (4, 6)


def _formula(*marks):
    """A page crop with drawn signs: ("=", x, y), ("+", ...), ("-", ...) with
    their centre, or ("box", x0, y0, x1, y1) for a letter, bar or frame."""
    img = np.zeros((300, 900), np.uint8)
    for m in marks:
        if m[0] == "box":
            cv2.rectangle(img, m[1:3], (m[3] - 1, m[4] - 1), 255, -1)
            continue
        kind, x, y = m
        if kind == "=":
            img[y - 5:y - 2, x - 12:x + 12] = img[y + 2:y + 5, x - 12:x + 12] = 255
        else:
            img[y - 1:y + 2, x - 12:x + 12] = 255
            if kind == "+":
                img[y - 12:y + 12, x - 1:x + 2] = 255
    return cv2.connectedComponents(img, connectivity=8)[1]


def _letter(x, y=100):
    return ("box", x - 8, y - 11, x + 8, y + 11)


def test_formula_breaks_before_signs_but_not_in_fractions_or_exponents():
    from page_segmentation.formulas import OPERATOR, RELATION, formula_rows

    marks = [_letter(100), ("=", 150, 100), _letter(200), ("+", 250, 100), _letter(300),
             ("box", 316, 84, 326, 87),  # a minus in an exponent
             ("=", 400, 100), ("-", 440, 100), _letter(480),  # a minus after "=" is no operator
             ("box", 540, 99, 700, 102), _letter(580, 70), ("-", 620, 70), _letter(660, 70), _letter(620, 130)]
    rows = formula_rows(_formula(*marks), (80, 40, 720, 160), 22.0)
    assert len(rows) == 1
    cuts = rows[0].cuts
    assert [r for _, r in cuts] == [RELATION, OPERATOR, RELATION]
    assert all(lo < x < hi for (x, _), (lo, hi) in zip(cuts, [(108, 138), (208, 238), (326, 388)]))


def test_tight_formula_rows_are_not_mixed():
    from page_segmentation.formulas import formula_rows

    one = [_letter(100), ("+", 150, 100), _letter(200), ("box", 192, 112, 208, 124)]  # a deep letter
    two = [("+", 100, 142), _letter(150, 142), ("=", 200, 142), _letter(250, 142)]
    rows = formula_rows(_formula(*one, *two), (80, 80, 270, 160), 22.0)
    assert len(rows) == 2 and rows[0].box[3] <= 131 and rows[1].box[1] >= 124


def test_limits_are_no_row_of_their_own():
    from page_segmentation.formulas import formula_rows

    # "a = S b" with "n=0" under the sum: its small "=" stands on no axis
    limit = [("box", 282, 134, 290, 146), ("box", 294, 136, 310, 138), ("box", 294, 141, 310, 143), ("box", 314, 134, 322, 146)]
    marks = [_letter(100), ("=", 150, 100), ("box", 285, 80, 319, 130), _letter(400), *limit]
    rows = formula_rows(_formula(*marks), (80, 60, 420, 160), 22.0)
    assert len(rows) == 1 and [r for _, r in rows[0].cuts] == [1]


def test_formulas_part_at_commas_and_words_but_tables_do_not():
    from page_segmentation.formulas import SEPARATE, formula_rows

    def cuts(*marks):
        return [r for row in formula_rows(_formula(*marks), (80, 60, 890, 140), 22.0) for _, r in row.cuts]

    def comma(x):
        return ("box", x - 3, 106, x + 3, 118)
    pair = [_letter(100), _letter(120), comma(135), _letter(200), _letter(220), comma(235), _letter(300), _letter(320)]
    assert cuts(*pair) == [SEPARATE] * 2  # a list without any sign
    assert cuts(*[_letter(100 + 60 * k) for k in range(8)]) == []  # a row of numbers
    # two formulas with words between them; no break inside the first "="
    words = [_letter(100), ("=", 135, 100), _letter(170), _letter(280), _letter(300), _letter(320),
             _letter(430), ("=", 465, 100), _letter(500)]
    assert cuts(*words).count(SEPARATE) == 2


def test_an_angle_is_a_relation():
    from page_segmentation.formulas import _is_angle

    img = np.zeros((40, 40), np.uint8)
    cv2.polylines(img, [np.array([[5, 8], [34, 20], [5, 32]])], False, 255, 2)
    ys, xs = np.nonzero(img)
    m = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0
    assert _is_angle(m) and _is_angle(m[:, ::-1])
    assert not _is_angle(np.ones((20, 20), bool)) and not _is_angle(m.T)


def test_prose_is_told_from_tightly_set_symbols():
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _is_prose, _rows_of

    pm = PageMetrics(char_lo=14, char_hi=30, char_h=20, letter_gap=6, word_gap_hi=30, pitch=40)
    prose = [(100 + 18 * k + 20 * (k // 5), 100, 115 + 18 * k + 20 * (k // 5), 120) for k in range(15)]
    symbols = [(100 + 18 * k, 150 + 8 * (k % 2), 115 + 18 * k, 170 + 8 * (k % 2)) for k in range(12)]  # a1b1...
    boxes = np.array(prose + symbols)
    rows = _rows_of(np.arange(len(boxes)), boxes, pm)
    assert [len(r) for r in rows] == [15, 12]
    everything = np.arange(len(boxes))
    assert [_is_prose(r, everything, boxes, pm) for r in rows] == [True, False]
    bar = np.vstack([boxes, [(95, 90, 460, 92)]])  # the words are a denominator
    assert not _is_prose(rows[0], np.arange(len(bar)), bar, pm)
    equals = np.vstack([boxes, [(450, 105, 474, 108), (450, 112, 474, 115)]])
    assert not _is_prose(np.append(rows[0], [27, 28]), everything, equals, pm)


def test_prose_in_a_formula_box_does_not_pass_the_formula():
    from page_segmentation.layout import Region
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _formula_lines_to_text

    pm = PageMetrics(char_lo=14, char_hi=30, char_h=20, letter_gap=6, word_gap_hi=30, pitch=40)

    def line(y):
        return [(100 + 18 * k + 20 * (k // 5), y, 115 + 18 * k + 20 * (k // 5), y + 20) for k in range(15)]
    formula = [(200, 160, 215, 180), (225, 165, 249, 168), (225, 172, 249, 175), (260, 160, 275, 180)]
    boxes = np.array(line(100) + formula + line(220))
    owner = np.array([0] * 19 + [1] * 15)
    box = Region((100, 100, 410, 180), "formula", 1.0)
    # the only text is below the formula: the sentence stays with it
    after = _formula_lines_to_text([box, Region((100, 220, 410, 240), "text", 1.0)], owner, boxes, pm)
    assert (after == owner).all()
    # text above: the sentence joins it
    above = np.vstack([boxes[:19], line(60)])
    after = _formula_lines_to_text([box, Region((100, 60, 410, 80), "text", 1.0)], owner, above, pm)
    assert (after[:15] == 1).all() and (after[15:19] == 0).all()


def test_wide_formula_is_broken_and_loses_nothing():
    from page_segmentation.formulas import formula_rows
    from page_segmentation.textlayout import PageLayout, RegionLayout

    marks = [_letter(100)] + [m for k in range(6) for m in (("+", 150 + 100 * k, 100), _letter(200 + 100 * k))]
    box = (92, 88, 708, 112)
    region = RegionLayout(box, "formula", 1.0, False, rows=formula_rows(_formula(*marks), box, 22.0))
    layout = PageLayout(900, 300, [region])
    res = reflow(layout, 320, margin=0)
    src = [p.src for p in res.placements]
    assert len(src) == 3 and src[0][0] == 92 and src[-1][2] == 708
    assert all(a[2] == b[0] for a, b in zip(src, src[1:]))  # the pieces join
    assert all(p.dst[2] - p.dst[0] == p.src[2] - p.src[0] for p in res.placements)  # full size
    assert len(reflow(layout, 900).placements) == 1  # it fits: untouched


@pytest.mark.parametrize("left,right,own", [
    ("все", "таки", True), ("по", "этому", False), ("по", "моему", True), ("что", "бы", False),
    ("взгляните", "ка", True), ("руч", "ка", False), ("квад", "ратуры", False), ("четвер", "то", False), ("радиус", "вектор", True)])
def test_word_list_tells_a_words_own_hyphen(left, right, own):
    from page_segmentation.syllables import is_own_hyphen

    words = {"все-таки": 3, "всетаки": 2, "по-этому": 2, "поэтому": 3, "по-моему": 3, "помоему": 3, "что-бы": 3,
             "чтобы": 3, "взгляните": 3, "четвер": 1, "ручка": 3, "радиус-вектор": 1}
    assert is_own_hyphen(left, right, words) is own
    assert is_own_hyphen(left, right, {}) is False  # no list: joined, as before
    assert is_own_hyphen("синее", "синее", {}) is True  # a doubled word


def test_a_words_own_hyphen_stays_when_its_halves_are_joined():
    layout = _hyphen_layout(HYPHEN)
    layout.regions[0].lines[0].words[-1].own_hyphen = True
    a, b = reflow(layout, 1000).placements[1:3]
    assert not a.hyphen_dropped and a.dst[3] == b.dst[3]
    assert 0 <= b.dst[0] - a.dst[2] <= 3


def _touching(x_letter, x_mark, arm=False):
    """A label map with a letter whose component also holds the mark after it."""
    labels = np.zeros((60, 200), np.int32)
    labels[20:40, x_letter:x_letter + 20] = 1
    labels[28:32, x_letter + 20:x_mark] = 1
    if arm:  # the same mark on the left: a plus
        labels[28:32, x_letter - 12:x_letter] = 1
    return labels


@pytest.mark.parametrize("arm", [False, True])
def test_a_hyphen_touching_its_letter_is_parted(arm):
    from page_segmentation.reflow import ends_with_hyphen
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _part_touching_hyphens

    labels = _touching(60, 92, arm)
    labels[24:28, 150:162] = 2  # the free-standing hyphen that shows the size
    x0 = 48 if arm else 60
    joined = Word((x0, 20, 92, 40), [Glyph((x0, 20, 92, 40), [0])])
    free = Word((130, 20, 162, 40), [Glyph((130, 20, 148, 40), [2]), Glyph((150, 28, 162, 32), [1])])
    lines = [Line(w.box, (0.0, 40.0), 20.0, [w]) for w in (joined, free)]
    _part_touching_hyphens([RegionLayout((0, 0, 200, 60), "text", 1.0, True, lines, 50.0)], labels)
    assert ends_with_hyphen(lines[0]) is not arm
    if not arm:
        assert joined.glyphs[0].box == (60, 20, 80, 40) and joined.glyphs[1].box == (80, 28, 92, 32)
        assert set(np.unique(labels[28:32, 80:92])) == {joined.glyphs[1].components[0] + 1}


def test_row_breaks_are_chosen_for_the_whole_paragraph():
    from page_segmentation.reflow import _fill_rows
    from page_segmentation.textlayout import Glyph, Line, Word

    def items(widths):
        out = []
        for k, w in enumerate(widths):
            wd = Word((0, 0, w, 20), [Glyph((0, 0, w, 20), [k])])
            out.append((0, 0, k, wd, Line(wd.box, (0.0, 20.0), 20.0, [wd]), False, (0, 1)))
        return out

    # filled one by one: 30 20 20 | 50 | 60 20 | 10, with a row of one short word
    rows = _fill_rows(items([30, 20, 20, 50, 60, 20, 10]), 90.0, 0.0, 10.0, 1.0, 1.0)
    assert [[int(r[1]) for r in row] for row in rows] == [[30, 20], [20, 50], [60, 20], [10]]


def test_words_run_together_are_not_broken():
    from page_segmentation.syllables import _syllables, available

    if not available():
        pytest.skip("needs tesseract and pyphen")
    assert _syllables("уравнением")
    assert _syllables("уравнениемЛагранжа") == []


def test_contents_entries_keep_their_page_numbers():
    """Two entries as the detector finds them: titles with dots in one box,
    the page numbers in a column of their own; the first title has two rows."""
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _contents_entries

    n = iter(range(10000))

    def word(x, base, k):
        gl = [Glyph((x + 18 * i, base - 20, x + 18 * i + 15, base), [next(n)]) for i in range(k)]
        return Word((x, base - 20, gl[-1].box[2], base), gl)

    def dots(x0, x1, base):
        gl = [Glyph((x, base - 3, x + 3, base), [next(n)]) for x in range(x0, x1, 14)]
        return Word((x0, base - 3, gl[-1].box[2], base), gl)

    def line(*ws):
        b = np.array([w.box for w in ws])
        base = int(b[:, 3].max())
        return Line((int(b[:, 0].min()), base - 20, int(b[:, 2].max()), base), (0.0, float(base)), 20.0, list(ws))

    def row(base, *more):
        return line(word(100, base, 2), word(180, base, 5), word(280, base, 6), word(398, base, 4), *more)

    rows = [row(100), row(140, dots(480, 700, 140)), row(180, dots(480, 700, 180))]
    numbers = [line(word(800, 140, 2)), line(word(800, 180, 2))]
    out = [RegionLayout((100, 80, 700, 180), "content", 1.0, True, rows, 40.0),
           RegionLayout((800, 120, 833, 180), "text", 1.0, True, numbers, 40.0)]
    _contents_entries(out)
    assert [len(r.lines) for r in out] == [2, 1]
    for r in out:
        last = r.lines[-1].words
        assert last[-1].flush_right and last[-1].box[0] == 800
        assert [len(w.glyphs) for w in last] == [2, 5, 6, 4, 2]  # no dots
    from page_segmentation.textlayout import PageLayout

    res = reflow(PageLayout(900, 300, out), 400)
    right = [p.dst[2] for p in res.placements if p.src[0] == 800]
    assert len(right) == 2 and right[0] == right[1] == max(p.dst[2] for p in res.placements)


def test_descriptions_in_the_contents_keep_their_last_words():
    """Titles with dots and a page number, each with rows of description that
    end short of the page numbers and outnumber the titles."""
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _contents_entries

    n = iter(range(10000))

    def line(base, *words):
        ws = []
        for x, k, w, h, step in words:
            gl = [Glyph((x + step * i, base - h, x + step * i + w, base), [next(n)]) for i in range(k)]
            ws.append(Word((x, base - h, gl[-1].box[2], base), gl))
        return Line((ws[0].box[0], base - 20, ws[-1].box[2], base), (0.0, float(base)), 20.0, ws)

    def title(base):
        return line(base, (100, 5, 15, 20, 18), (200, 6, 15, 20, 18), (330, 30, 3, 3, 14), (800, 2, 15, 20, 18))

    def text(base):
        return line(base, *((x, 5, 15, 20, 18) for x in range(160, 700, 105)))

    rows = [title(100), text(140), text(180), title(220), text(260), text(300), text(340)]
    out = [RegionLayout((100, 80, 833, 340), "content", 1.0, True, rows, 40.0)]
    _contents_entries(out)
    assert [len(r.lines) for r in out] == [1, 2, 1, 3]
    assert [r.lines[-1].words[-1].flush_right for r in out] == [True, False, True, False]


@pytest.mark.parametrize("formula", [None, "letters", "dots"])
def test_a_strip_with_a_formula_in_it_is_no_gutter(formula):
    from page_segmentation.layout import Region
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _split_at_gutters

    pm = PageMetrics(char_lo=14, char_hi=30, char_h=20, letter_gap=4, word_gap_hi=30, pitch=40)
    boxes, owner = [], []
    for y in (100, 140):
        for k in range(12):  # two words left and right of an empty strip
            x = 100 + 18 * k + (10 if k % 6 > 2 else 0) + (200 if k > 5 else 0)
            boxes.append((x, y, x + 15, y + 20))
            owner.append(0)
        if formula:
            size = 20 if formula == "letters" else 3
            boxes += [(x, y + 20 - size, x + size, y + 20) for x in (260, 300, 340)]
            owner += [1] * 3
    regions = [Region((100, 100, 530, 160), "text", 0.9), Region((250, 100, 370, 160), "formula", 0.9)]
    out, _ = _split_at_gutters(regions, np.array(owner), np.array(boxes), pm)
    assert sum(r.is_text for r in out) == (1 if formula else 2)


def test_fractions_make_no_third_row_for_a_narrow_gutter():
    from page_segmentation.layout import Region
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _split_at_gutters

    pm = PageMetrics(char_lo=14, char_hi=30, char_h=20, letter_gap=4, word_gap_hi=40, pitch=50)

    def parts(tops):
        boxes = []
        for y in tops:
            for x0 in (100, 175, 270, 345):  # word spaces of 14 and 34 pixels
                boxes += [(x0 + 20 * k, y, x0 + 20 * k + 16, y + 20) for k in range(3)]
        out, _ = _split_at_gutters([Region((100, 100, 420, 240), "text", 0.9)],
                                   np.zeros(len(boxes), int), np.array(boxes), pm)
        return len(out)

    assert parts((100, 150, 200)) == 2
    assert parts((100, 134, 158)) == 1  # a line, and one with fractions


def test_a_formula_number_stays_with_its_formula():
    from page_segmentation.textlayout import Glyph, Line, PageLayout, RegionLayout, Word, _order_with_captions

    def text(x0, x1, base):
        wd = Word((x0, base - 20, x1, base), [Glyph((x0, base - 20, x1, base), [base])])
        return RegionLayout(wd.box, "text", 1.0, True, [Line(wd.box, (0.0, float(base)), 20.0, [wd])], 40.0)

    out = [text(100, 900, 100), RegionLayout((300, 150, 600, 200), "formula", 1.0, False),
           RegionLayout((840, 165, 900, 185), "formula", 1.0, False), text(100, 400, 250),
           RegionLayout((300, 300, 600, 330), "formula", 1.0, False), text(100, 900, 380)]
    order = _order_with_captions(out)
    assert order == [0, 1, 2, 3, 4, 5]
    assert [r.kind for r in out].count("formula_number") == 1 and out[2].kind == "formula_number"

    layout = PageLayout(1000, 500, [out[i] for i in order])
    for width, same_row in ((1000, True), (360, False)):
        by = {p.region: p.dst for p in reflow(layout, width).placements}
        assert (by[2][1] < by[1][3]) is same_row
        assert by[2][2] == width - int(round(0.03 * width))
        assert by[3][1] >= max(by[1][3], by[2][3])


def _list_layout(rows, width=400):
    """One region from (start, letters) per line."""
    from page_segmentation.textlayout import Glyph, Line, PageLayout, RegionLayout, Word

    n, lines = iter(range(10000)), []
    for k, (x, words) in enumerate(rows):
        base, ws = 60 + 40 * k, []
        for m in words:
            gl = [Glyph((x + 18 * i, base - 20, x + 18 * i + 15, base), [next(n)]) for i in range(m)]
            ws.append(Word((x, base - 20, gl[-1].box[2], base), gl))
            x = gl[-1].box[2] + 15
        lines.append(Line((ws[0].box[0], base - 20, ws[-1].box[2], base), (0.0, float(base)), 20.0, ws))
    b = np.array([ln.box for ln in lines])
    box = (int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max()))
    return PageLayout(width, 60 + 40 * len(rows), [RegionLayout(box, "text", 1.0, True, lines, 40.0)])


def test_index_entries_and_dialogue_are_told_apart():
    from page_segmentation.reflow import _flow

    full, short = (5, 5, 5), (4, 2)
    index = _list_layout([(20, short), (20, short), (20, full), (50, (2,)), (20, short), (20, short), (20, short)])
    assert [p[2] for p in _flow(index, False, 15.0)] == [
        [(0, 0)], [(0, 1)], [(0, 2), (0, 3)], [(0, 4)], [(0, 5)], [(0, 6)]]
    talk = _list_layout([(50, short), (50, (4, 4, 5)), (20, short), (50, short), (50, (4, 4, 5)), (20, short), (50, short)])
    assert [p[2] for p in _flow(talk, False, 15.0)] == [
        [(0, 0)], [(0, 1), (0, 2)], [(0, 3)], [(0, 4), (0, 5)], [(0, 6)]]


def test_the_rest_of_a_long_column_comes_before_the_next_column():
    from page_segmentation.textlayout import xy_cut_order

    # left column in two boxes, the second one lower than the right column
    assert xy_cut_order([(0, 0, 100, 900), (150, 0, 250, 600), (0, 920, 100, 1000)]) == [0, 2, 1]


def test_only_columns_next_to_a_line_keep_it_out_of_the_text():
    from page_segmentation.layout import Region
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _formula_lines_to_text

    pm = PageMetrics(15.0, 30.0, 20.0, 3.0, 15.0, 40.0)

    def owner_of_line(boxes, line_kind):
        regions = [Region(b, line_kind if i == 0 else "text", 1.0) for i, b in enumerate(boxes)]
        return _formula_lines_to_text(regions, np.arange(len(boxes)), np.array(boxes), pm)[0]

    line = (0, 100, 400, 120)
    # a heading above the two columns of an index stays a heading
    assert owner_of_line([line, (0, 160, 180, 600), (220, 160, 400, 600)], "paragraph_title") == 0
    # a page number beside a speck at the foot of the page is no column
    assert owner_of_line([line, (0, 140, 400, 600), (180, 700, 220, 720), (380, 690, 390, 720)], "formula") == 1


def _page_layout(regions, width=400):
    """Regions as (kind, rows) with rows (start, row number, letters of the
    words), or (kind, box) for a picture."""
    from page_segmentation.textlayout import PageLayout, RegionLayout

    out = []
    for kind, rows in regions:
        if isinstance(rows, tuple):
            out.append(RegionLayout(rows, kind, 1.0, False, [], 0.0))
            continue
        lines = []
        for x, k, words in rows:
            ln = _list_layout([(x, words)]).regions[0].lines[0]
            up = 40 * k
            for wd in ln.words:
                wd.box = (wd.box[0], wd.box[1] + up, wd.box[2], wd.box[3] + up)
                for g in wd.glyphs:
                    g.box = (g.box[0], g.box[1] + up, g.box[2], g.box[3] + up)
            ln.box = (ln.box[0], ln.box[1] + up, ln.box[2], ln.box[3] + up)
            ln.baseline = (0.0, 60.0 + up)
            lines.append(ln)
        b = np.array([ln.box for ln in lines])
        box = (int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max()))
        out.append(RegionLayout(box, kind, 1.0, True, lines, 40.0))
    return PageLayout(width, 1000, out)


def _paras(layout):
    from page_segmentation.reflow import _flow

    return [p[2] for p in _flow(layout, False, 15.0) if p[0] == "para"]


FULL = (5, 5, 5)  # ends at 316 when it starts at 20


def test_a_heading_stays_whole():
    centred = _page_layout([("paragraph_title", [(20, 0, FULL), (120, 1, (4,))]), ("text", [(50, 3, FULL)])])
    assert _paras(centred) == [[(0, 0), (0, 1)], [(1, 0)]]
    two_boxes = _page_layout([("text", [(60, 0, (4,))]), ("text", [(200, 0, (6,))]), ("text", [(50, 2, FULL)])])
    assert _paras(two_boxes) == [[(0, 0), (1, 0)], [(2, 0)]]


def test_an_entry_with_its_number_in_the_margin_stays_whole():
    # [1] entry text ...      after a full line the text goes on under the
    #     continued           text, after a short one a paragraph starts
    full = _page_layout([("text", [(20, 0, (1, 5, 5, 3)), (50, 1, (3,)), (20, 2, (1, 5, 5, 3)), (50, 3, (3,))])])
    first = full.regions[0].lines[0]
    assert full.regions[0].lines[1].box[0] == first.words[1].box[0]
    assert _paras(full) == [[(0, 0), (0, 1)], [(0, 2), (0, 3)]]
    talk = _page_layout([("text", [(20, 0, FULL), (20, 1, FULL), (20, 2, (1, 3)), (50, 3, (4, 4, 5)), (20, 4, FULL)])])
    assert [(0, 3), (0, 4)] in _paras(talk)


def test_a_drawing_that_reaches_into_the_column_does_not_end_paragraphs():
    # narrow column, the drawing's box cuts into its lines; full width below
    rows = [(20, k, FULL) for k in range(4)]
    page = _page_layout([("image", (300, 30, 800, 200)), ("text", rows),
                         ("text", [(20, 5, (9, 9, 9, 9)), (20, 6, (9, 9, 9, 9))])], width=820)
    assert _paras(page)[0][:4] == [(1, 0), (1, 1), (1, 2), (1, 3)]


def test_ink_in_the_margin_does_not_indent_the_next_line():
    page = _page_layout([("text", [(50, 0, FULL), (50, 1, FULL), (10, 2, (1, 5, 5, 5)), (50, 3, FULL), (50, 4, FULL)])])
    assert _paras(page) == [[(0, k) for k in range(5)]]


def test_a_full_stop_is_no_hyphen():
    from page_segmentation.reflow import ends_with_hyphen

    def ends(mark, off=0):
        ln = _hyphen_layout(mark).regions[0].lines[0]
        ln.baseline = (0.0, ln.baseline[1] + off)  # the fitted baseline runs `off` below the letters
        return ends_with_hyphen(ln)

    assert ends((3, -12, 15, -8))
    assert not ends((3, -6, 10, 0), off=4)  # a full stop on a line whose baseline is a little off
    assert ends((3, -13, 11, -6), off=4)    # a thick hyphen on such a line
    assert not ends((3, -18, 22, 0))        # a letter a little wider than tall


def test_a_word_left_of_a_formula_is_read_before_it():
    from page_segmentation.textlayout import RegionLayout, _order_with_captions

    def order(*regions):
        return _order_with_captions([RegionLayout(b, k, 1.0, k == "text", [], 40.0) for k, b in regions])

    above, word, below = ("text", (0, 0, 600, 80)), ("text", (0, 100, 60, 125)), ("text", (0, 220, 600, 300))
    assert order(above, ("formula", (200, 115, 450, 200)), word, below) == [0, 2, 1, 3]
    # a picture still comes before the text beside it
    assert order(("text", (0, 0, 300, 200)), ("image", (320, 10, 600, 190))) == [1, 0]


def test_room_for_another_line_ends_a_paragraph():
    # a page number under the text; a heading the detector took for text
    number = _page_layout([("text", [(20, k, FULL) for k in range(3)]), ("text", [(160, 5, (2,))])])
    assert _paras(number) == [[(0, 0), (0, 1), (0, 2)], [(1, 0)]]


def test_a_quotation_set_in_is_one_paragraph():
    from page_segmentation.reflow import _flow

    full, inset, last = (5, 5, 5, 5), (5, 5, 5, 3), (4,)
    prose = [(20, 0, full), (20, 1, full), (20, 2, (4, 2))]

    def paras(quote, gap):
        """Paragraph sizes; the block starts at the page's indent."""
        rows = [("text", [(50, 0, inset), (20, 1, full), (20, 2, (4, 2))]),
                ("text", [(50, 2 + gap + k, w) for k, w in enumerate(quote)]),
                ("text", [(x + 30 * (k == 0), 2 + 2 * gap + len(quote) - 1 + r, w if k else inset)
                          for k, (x, r, w) in enumerate(prose)])]
        return [len(p[2]) for p in _flow(_page_layout(rows, 460), False, 15.0)]

    assert paras([inset, inset, last], 2) == [3, 3, 3]  # set apart: a quotation
    assert paras([inset, inset, inset, inset, last], 1) == [3, 5, 3]  # many full lines: one too
    assert paras([inset, last], 1) == [3, 1, 1, 3]  # dialogue, its first line full by chance


def test_bibliography_and_index_sub_entries():
    from page_segmentation.reflow import _flow

    full, short = (5, 5, 5, 5), (4, 2)
    books = _list_layout([(20, full), (50, short), (20, full), (50, short), (20, full), (50, short), (20, full), (20, short)])
    assert [[li for _, li in p[2]] for p in _flow(books, False, 15.0)] == [[0, 1], [2, 3], [4, 5], [6], [7]]
    index = _list_layout([(20, short), (50, short), (50, short), (20, full), (50, short), (20, short), (20, short)])
    assert [[li for _, li in p[2]] for p in _flow(index, False, 15.0)] == [[0], [1], [2], [3, 4], [5], [6]]


def test_a_bar_goes_with_the_letters_nearest_to_it():
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _line_of_bar

    pm = PageMetrics(char_lo=14, char_hi=30, char_h=20, letter_gap=4, word_gap_hi=30, pitch=40)
    # two rows of letters; a deep bracket of the first reaches down to the bar
    above = [(100 + 20 * k, 100, 115 + 20 * k, 120) for k in range(8)] + [(262, 100, 268, 130)]
    below = [(100 + 20 * k, 140, 115 + 20 * k, 160) for k in range(8)]
    boxes = np.array(above + below + [(100, 131, 155, 134), (100, 122, 155, 125), (300, 109, 330, 112)])
    lines = [list(range(9)), list(range(9, 17))]
    assert _line_of_bar(17, 0, lines, boxes, pm) == 1  # over the letters below
    assert _line_of_bar(18, 1, lines, boxes, pm) == 0  # a rule under a word
    assert _line_of_bar(19, 0, lines, boxes, pm) == 0  # a dash in its own row


def test_words_over_and_under_a_rule_are_a_fraction_but_not_a_table():
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _fraction_parts

    pm = PageMetrics(char_lo=14, char_hi=30, char_h=20, letter_gap=4, word_gap_hi=30, pitch=40)

    def row(y):
        return [(110 + 20 * k, y, 125 + 20 * k, y + 20) for k in range(8)]

    bar = [(100, 125, 280, 128)]
    fraction = np.array(bar + row(100) + row(135))
    assert _fraction_parts([0], fraction, np.ones(17, bool), pm).tolist() == list(range(1, 17))
    table = np.array(bar + row(100) + row(135) + row(175))
    assert len(_fraction_parts([0], table, np.ones(25, bool), pm)) == 0


def test_a_mark_between_two_columns_goes_to_the_nearer_one():
    from page_segmentation.layout import Region
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _grow_along_rows

    pm = PageMetrics(char_lo=14, char_hi=30, char_h=20, letter_gap=4, word_gap_hi=60, pitch=40)
    left = [(100 + 20 * k, 100, 115 + 20 * k, 120) for k in range(5)]
    right = [(245 + 20 * k, 100, 260 + 20 * k, 120) for k in range(5)]
    boxes = np.array(right + left + [(200, 115, 205, 124)])  # a comma after the left column
    regions = [Region((245, 90, 345, 130), "text", 0.9), Region((100, 90, 196, 130), "text", 0.9)]
    owner = np.array([0] * 5 + [1] * 5 + [-1])
    assert _grow_along_rows(regions, owner, boxes, pm)[-1] == 1


def test_a_loose_comma_ends_the_word_before_it():
    from page_segmentation.textlayout import Glyph, _join_punctuation

    def word(x, n=3):
        return [Glyph((x + 12 * k, 80, x + 12 * k + 10, 100), [0]) for k in range(n)]

    def dot(x):
        return [Glyph((x, 96, x + 4, 100), [0])]

    def sizes(*words):
        return [len(w) for w in _join_punctuation(list(words), (0.0, 100.0), 20.0)]

    assert sizes(word(0), dot(40), word(60)) == [4, 3]
    assert sizes(word(0), dot(50), word(60)) == [3, 1, 3]  # nearer to the next word
    assert sizes(word(0), dot(40), dot(50), dot(60), word(80)) == [3, 1, 1, 1, 3]  # an ellipsis

    def quote(x):
        return [Glyph((x, 72, x + 5, 82), [0])]

    assert sizes(word(0), quote(50), word(60), quote(100), word(125)) == [3, 5, 3]  # a word in quotes
    assert sizes(quote(0), word(12), word(60), quote(100)) == [4, 4]  # at a line's start and end
    stop = quote(40) + [Glyph((46, 96, 50, 100), [0])]  # a footnote mark and a full stop
    assert sizes(word(0), stop, word(58)) == [5, 3]
    boxes = np.array([(0, 0, 4, 4), (40, 86, 44, 90), (40, 96, 44, 100), (43, 74, 46, 77), (42, 81, 46, 100)])

    def marks(second, *others):
        words = [word(0), [Glyph((40, 78, 46, 100), list(second))], *others]
        return [len(w) for w in _join_punctuation(words, (0.0, 100.0), 20.0, boxes)]
    assert marks((1, 2), word(54)) == [4, 3]  # a colon, though the next word is nearer
    assert marks((3, 4), word(60)) == [3, 1, 3]  # an "i" is a word


def test_running_heads_and_page_numbers_leave_the_text():
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _text_to_furniture

    def line(y, *starts, n=5, h=20):
        words = []
        for x in starts:
            gl = [Glyph((x + 14 * k, y - (h if k % 2 else 16), x + 14 * k + 11, y), [0]) for k in range(n)]
            words.append(Word((x, y - h, x + 14 * n - 3, y), gl))
        return Line((starts[0], y - h, words[-1].box[2], y), (0.0, float(y)), 16.0, words)

    def number(y, x):
        return Word((x, y - 24, x + 25, y), [Glyph((x, y - 24, x + 11, y), [0]), Glyph((x + 14, y - 24, x + 25, y), [0])])

    def region(*lines, kind="text"):
        b = [ln.box for ln in lines]
        return RegionLayout((min(q[0] for q in b), b[0][1], max(q[2] for q in b), b[-1][3]), kind, 1.0, True, list(lines))

    head = line(50, 100, 190, 280)
    numbered = Line((100, 26, 525, 50), (0.0, 50.0), 16.0, head.words + [number(50, 500)])
    body = [line(y, 100, 190, 280, 370, 460) for y in (120, 160, 200)]
    foot = Line((300, 276, 325, 300), (0.0, 300.0), 16.0, [number(300, 300)])

    def kinds(*regions):
        out = list(regions)
        _text_to_furniture(out)
        return sorted((r.kind, len(r.lines)) for r in out)
    assert kinds(region(numbered), region(*body), region(foot)) == [("header", 1), ("number", 1), ("text", 3)]
    assert kinds(region(numbered, *body)) == [("header", 1), ("text", 3)]  # boxed with the paragraph
    assert kinds(region(head), region(*body)) == [("text", 1), ("text", 3)]  # no number: may be a heading
    beside = region(Line((500, 26, 525, 50), (0.0, 50.0), 16.0, [number(50, 500)]), kind="number")
    assert kinds(region(head), beside, region(*body)) == [("header", 1), ("number", 1), ("text", 3)]
    assert kinds(region(*body), region(line(300, 100, n=3))) == [("text", 1), ("text", 3)]  # a last short word


def test_breaks_are_counted_when_the_readers_boxes_lag_behind():
    from page_segmentation.syllables import available, set_breaks

    if not available():
        pytest.skip("tesseract or pyphen missing")
    layout = _spelled([[8], [4]])
    lag = [(ch, (100 + 12 * k - 8 * (k > 0), 100, 110 + 12 * k, 120)) for k, ch in enumerate("majestic")]
    set_breaks(layout, lag)
    assert layout.regions[0].lines[0].words[0].breaks == (2, 5)  # ma-jes-tic


def test_short_words_of_a_tight_line_are_no_letter_spaced_word():
    from page_segmentation.textlayout import Glyph, _join_letter_spaced

    def joined(*pieces):
        """Pieces as (glyphs, gap before, glyph height); glyphs 12 px wide, x-height 20."""
        words, x, gaps = [], 0, []
        for k, (n, gap, h) in enumerate(pieces):
            x += gap
            w = 5 if h < 10 else 40 if h == 11 else 12
            words.append([Glyph((x + (w + 2) * i, 100 - h, x + (w + 2) * i + w, 100), [0]) for i in range(n)])
            x += (w + 2) * n - 2
            if k:
                gaps.append(gap)
        return [len(w) for w in _join_letter_spaced(words, gaps, 0.8, 20.0)]
    # "....  I wasted a  good": the wide spaces after a full stop make the others look small
    assert joined((5, 0, 20), (1, 40, 20), (6, 15, 20), (1, 15, 20), (4, 40, 20)) == [5, 1, 6, 1, 4]
    assert joined((5, 0, 20), (1, 40, 20), (1, 15, 11), (1, 15, 20), (4, 40, 20)) == [5, 1, 1, 1, 4]  # a dash
    assert joined((5, 0, 20), (1, 40, 20), (1, 15, 20), (1, 15, 20), (4, 40, 20)) == [5, 3, 4]  # three letters
    assert joined((5, 0, 20), *[(n, 15 if k else 40, 20) for k, n in enumerate((1, 1, 1, 1, 3))],
                  (4, 40, 20)) == [5, 7, 4]  # two letters that touch
    assert joined((5, 0, 20), *[(1, 15, 4)] * 2, (4, 40, 20), (4, 40, 20)) == [7, 4, 4]  # an ellipsis


def test_no_formula_row_ends_inside_a_brace():
    import cv2

    from page_segmentation.formulas import formula_rows

    def rows(pieces):
        im = np.zeros((200, 400), np.uint8)
        for y in (20, 120):  # two rows "ooo = ooo"
            for x in (60, 90, 120, 260, 290, 320):
                cv2.circle(im, (x + 10, y + 20), 9, 1, 3)
            im[y + 14:y + 17, 180:210] = im[y + 24:y + 27, 180:210] = 1
        for piece in pieces:
            cv2.polylines(im, [np.array(piece, np.int32)], False, 1, 3)
        n, labels = cv2.connectedComponents(im)
        return len(formula_rows(labels, (0, 0, 400, 200), 20.0))
    whole = [(30, 10), (22, 16), (22, 90), (14, 98), (22, 106), (22, 180), (30, 186)]
    top, mid, low = [(32, 10), (22, 18), (22, 70)], [(22, 76), (22, 90), (14, 98), (22, 106), (22, 118)], \
        [(22, 124), (22, 178), (32, 186)]
    bracket = [(30, 0), (22, 14), (20, 45), (22, 76), (30, 90)]
    assert rows([]) == 2
    assert rows([whole]) == 1
    assert rows([top, mid, low]) == 1
    assert rows([bracket, [(x, y + 98) for x, y in bracket]]) == 2  # a bracket in each row


def test_a_small_index_belongs_to_the_sign_above_it():
    from types import SimpleNamespace as NS

    from page_segmentation.textlayout import _attach_limits, _LineGeometry

    boxes = np.array([(100, 80, 120, 100), (130, 70, 155, 110), (165, 80, 185, 100),  # a line, its second sign large
                      (100, 150, 120, 170), (165, 150, 185, 170),  # the next line
                      (128, 115, 138, 127), (142, 119, 152, 123), (155, 115, 164, 127),  # "n -> 1" under the sign
                      (110, 125, 114, 129),  # a speck
                      (300, 115, 312, 127)])  # under nothing
    hs = boxes[:, 3] - boxes[:, 1]
    built = [(None, np.arange(5), None, [[0, 1, 2], [3, 4]], _LineGeometry(70.0, 30.0, 20.0))]
    got = _attach_limits(built, np.full(len(boxes), -1), boxes, hs, NS(char_lo=16.0, letter_gap=5.0))
    assert got == {5, 6, 7}
    assert sorted(built[0][3][0]) == [0, 1, 2, 5, 6, 7] and built[0][3][1] == [3, 4]


def test_a_row_with_two_bands_of_letters_is_two_lines():
    from types import SimpleNamespace as NS

    from page_segmentation.textlayout import _split_bands

    def sizes(*groups):
        boxes = np.array([b for g in groups for b in g])
        return [len(p) for p in _split_bands(list(range(len(boxes))), boxes, NS(char_lo=16.0, char_h=20.0))]

    def letters(n, y, x=0, tail=()):
        return [(x + 15 * k, y - 20, x + 15 * k + 12, y + (12 if k in tail else 0)) for k in range(n)]
    assert sizes(letters(20, 100, tail=(3, 9)), letters(20, 134)) == [20, 20]  # tails reach the next line
    assert sizes(letters(20, 100), letters(4, 134)) == [20, 4]  # a paragraph's short last line
    assert sizes(letters(20, 100), letters(4, 134, x=150)) == [24]  # limits under a sign
    bar = [(150, 90, 210, 93)]
    assert sizes(letters(9, 100), letters(9, 100, x=230), bar, letters(4, 80, x=150), letters(4, 125, x=150)) == [27]
    assert sizes(letters(20, 100, tail=(3, 9))) == [20]


def test_words_left_of_centred_formulas_are_read_in_their_height():
    from page_segmentation.textlayout import xy_cut_order

    text = [(0, 0, 900, 200), (0, 500, 900, 900)]
    words = [(0, 210, 90, 240), (0, 285, 150, 315), (0, 360, 40, 380)]  # "Then", "and since", "also"
    formulas = [(250, 230, 700, 265), (250, 305, 700, 340), (300, 385, 650, 420)]
    boxes, first = text + words + formulas, [False] * 5 + [None] * 3
    assert xy_cut_order(boxes, first, text) == [0, 2, 5, 3, 6, 4, 7, 1]
    # two columns: the right column's formulas stay in it
    left, right = [(0, 0, 400, 500), (0, 520, 400, 900)], [(500, 0, 900, 300), (550, 480, 850, 530), (500, 560, 900, 900)]
    assert xy_cut_order(left + right, [False] * 3 + [None, False], left + right[::2]) == [0, 1, 2, 3, 4]


def test_a_word_at_the_right_edge_of_a_formulas_row_is_its_number():
    from page_segmentation.textlayout import Line, RegionLayout, Word, _formula_numbers

    def text(x0, y, x1):
        return RegionLayout((x0, y, x1, y + 30), "text", 1.0, True,
                            [Line((x0, y, x1, y + 30), (0.0, y + 25.0), 20.0, [Word((x0, y, x1, y + 30), [])])])
    out = [text(0, 0, 900), RegionLayout((200, 50, 700, 120), "formula", 1.0, False), text(850, 70, 900),
           text(0, 70, 60), text(0, 150, 900)]
    assert _formula_numbers(out) == {2: 1}
    assert [r.kind for r in out] == ["text", "formula", "formula_number", "text", "text"]


def test_the_whole_first_row_is_a_running_head():
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _text_to_furniture

    def text(x0, y, x1, n=1, h=20):
        w = (x1 - x0) / (2 * n)
        g = [Glyph((x0 + 2 * w * i, y, x0 + 2 * w * i + w, y + h), []) for i in range(n)]
        return RegionLayout((x0, y, x1, y + h), "text", 1.0, True,
                            [Line((x0, y, x1, y + h), (0.0, y + h), 20.0, [Word((x0, y, x1, y + h), g)])])

    def kinds(*head):
        out = [*head, text(0, 60, 900, 40), text(0, 100, 900, 40)]
        _text_to_furniture(out)
        return [r.kind for r in out]
    chapter = RegionLayout((820, -2, 900, 24), "formula_number", 1.0, False)
    formula = RegionLayout((250, 0, 650, 26), "formula", 1.0, False)
    assert kinds(text(0, 0, 60, 3, 26), text(250, 0, 650, 20), chapter) == ["number", "header", "header", "text", "text"]
    # the page number is not readable: a line between two narrower pieces
    assert kinds(text(0, 0, 60), text(250, 0, 650, 20), chapter)[:3] == ["header"] * 3
    # a word, a formula and its number
    assert kinds(text(0, 0, 60), formula, chapter)[:3] == ["text", "formula", "formula_number"]


def test_a_sign_repeated_after_the_line_break_is_shown_once():
    from page_segmentation.reflow import reflow
    from page_segmentation.textlayout import Glyph, Line, PageLayout, RegionLayout, Word, _repeated_signs

    def layout(sign, glued=False, same=True):
        """Two full lines: the first ends with `sign`, the second starts with it."""
        labels, n = np.zeros((200, 1000), np.int32), 0

        def glyph(x, y, m):
            nonlocal n
            n += 1
            h, w = m.shape
            labels[y:y + h, x:x + w][m] = n
            return Glyph((x, y, x + w, y + h), [n - 1])

        def word(x, y, parts):
            g = [glyph(x + dx, y + dy, m) for dx, dy, m in parts]
            b = np.array([q.box for q in g])
            return Word((*b[:, :2].min(0).tolist(), *b[:, 2:].max(0).tolist()), g)
        letter = (0, 0, np.ones((20, 15), bool))
        lines = []
        for y, x in ((20, 960), (60, 0)):
            ws = [word(k, y, [letter, (20, 0, letter[2])]) for k in range(60, 900, 60)]
            parts = sign if same or x else [(dx, dy, m[::-1]) for dx, dy, m in sign]
            end = word(x, y, parts + ([(42, 0, letter[2])] if glued and not x else []))
            ws = [*ws, end] if x else [end, *ws]
            lines.append(Line((min(w.box[0] for w in ws), y, max(w.box[2] for w in ws), y + 20), (0.0, y + 20.0), 20.0, ws))
        out = [RegionLayout((0, 20, 1000, 80), "text", 1.0, True, lines, 40.0)]
        _repeated_signs(out, labels)
        return PageLayout(1000, 200, out)
    bar = np.ones((4, 36), bool)
    equals = [(0, 4, bar), (0, 14, bar)]
    lay = layout(equals)
    assert [ln.words[0].repeated for ln in lay.regions[0].lines] == [0, 2]
    shown = [(p.line, p.word) for p in reflow(lay, 500).placements]
    assert (1, 0) not in shown and (0, len(lay.regions[0].lines[0].words) - 1) in shown
    part = [p for p in reflow(layout(equals, glued=True), 500).placements if (p.line, p.word) == (1, 0)]
    assert [p.glyphs for p in part] == [(2, 3)]  # the letter behind the sign stays
    # "n=1": strokes shorter than its width
    limit = np.zeros((14, 36), bool)
    limit[:, :3] = limit[:, -3:] = limit[4:6, 12:24] = limit[9:11, 12:24] = True
    assert layout([(0, 4, limit)]).regions[0].lines[1].words[0].repeated == 0
    hook = np.tri(24, 36, dtype=bool)
    assert layout([(0, 0, hook)]).regions[0].lines[1].words[0].repeated == 1
    assert layout([(0, 0, hook)], same=False).regions[0].lines[1].words[0].repeated == 0
    assert layout([(0, 0, np.ones((20, 22), bool))]).regions[0].lines[1].words[0].repeated == 0  # as wide as a letter


def test_a_line_of_limits_goes_to_the_line_of_its_signs():
    from types import SimpleNamespace

    from page_segmentation.textlayout import _limit_lines

    def moved(*limit, sign=(300, 80, 340, 130)):
        """Two lines of text 20 high, a sign in the first one, `limit` a line between them."""
        def row(y):
            return [(x, y, x + 15, y + 20) for x in range(0, 900, 20) if not sign[0] - 20 < x < sign[2] + 5]
        first, second = [*row(100), sign], row(170)
        boxes = np.array([*first, *limit, *second])
        n, m = len(first), len(limit)
        lines = [list(range(n)), list(range(n, n + m)), list(range(n + m, len(boxes)))]
        built = [(None, np.arange(len(boxes)), None, lines, None)]
        pm = SimpleNamespace(char_lo=10, pitch=70.0, letter_gap=6)
        return len(_limit_lines(built, boxes, boxes[:, 3] - boxes[:, 1], pm)), len(built[0][3])
    assert moved((300, 133, 312, 150), (315, 138, 325, 144), (328, 130, 338, 150)) == (3, 2)  # "k=1"
    assert moved((335, 133, 350, 150), (353, 130, 368, 150), (371, 130, 386, 150)) == (0, 3)  # "Then" beside it
    assert moved(*[(x, 133, x + 15, 153) for x in range(200, 440, 20)]) == (0, 3)  # a line of text centred under it
    lim = (302, 100, 338, 120)  # a word of letters, no sign: the limit is lower than they are
    assert moved((295, 126, 307, 138), (309, 128, 325, 136), (328, 126, 345, 138), sign=lim) == (3, 2)
    assert moved((295, 126, 307, 146), (309, 126, 325, 146), (328, 126, 345, 146), sign=lim) == (0, 3)


def test_letters_of_two_lines_that_touch_are_parted():
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _touching_lines

    def page(top):
        """Two lines, 40 apart; the piece at x = 100 reaches from `top` into both."""
        labels, lines, n = np.zeros((120, 260), np.int32), [], 0
        for y in (20, 60):
            words = []
            for x in range(10, 250, 30):
                if x == 100:
                    continue
                n += 1
                labels[y:y + 20, x:x + 16] = n
                words.append(Word((x, y, x + 16, y + 20), [Glyph((x, y, x + 16, y + 20), [n - 1])]))
            lines.append((y, words))
        n += 1
        labels[top:40, 100:116] = labels[60:80, 100:116] = n
        labels[40:60, 106:109] = n  # the tail
        lines[1][1].append(Word((100, top, 116, 80), [Glyph((100, top, 116, 80), [n - 1])]))
        ls = [Line((10, y, 236, y + 20), (0.0, y + 20.0), 20.0, w) for y, w in lines]
        return [RegionLayout((10, 20, 236, 80), "text", 1.0, True, ls, 40.0)], labels, n

    out, labels, n = page(20)
    (c, y), = _touching_lines(out, labels)
    assert c == n - 1 and 40 <= y <= 60
    # a sign taller than letters (an integral) stays whole
    out, labels, n = page(-1 + 1)
    out[0].lines[0] = Line((10, 20, 236, 40), (0.0, 40.0), 14.0, out[0].lines[0].words)
    out[0].lines[1] = Line((10, 60, 236, 80), (0.0, 80.0), 14.0, out[0].lines[1].words)
    assert _touching_lines(out, labels) == []


def test_a_dash_before_dots_belongs_to_its_line():
    from types import SimpleNamespace

    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _attach_dashes
    import inspect

    fields = {k: 0.0 for k in inspect.signature(PageMetrics).parameters}
    fields.update(char_lo=12.0, char_h=20.0, char_hi=30.0, letter_gap=5.0, word_gap_hi=30.0, pitch=40.0)
    pm = PageMetrics(**fields)
    dots = [(60 + 10 * k, 37, 63 + 10 * k, 40) for k in range(3)]
    letters = [(100 + 25 * k, 20, 118 + 25 * k, 40) for k in range(5)]
    # a dash before the dots, a rule under the line, a dash far off in the margin
    boxes = np.array(dots + letters + [(10, 28, 50, 32), (100, 44, 140, 47), (400, 28, 440, 32)])
    hs = boxes[:, 3] - boxes[:, 1]
    owner = np.array([0] * 8 + [-1] * 3)
    built = [(None, np.arange(8), pm, [list(range(8))], None)]
    _attach_dashes(built, [SimpleNamespace(is_text=True)], owner, boxes, hs, pm)
    assert sorted(built[0][3][0]) == list(range(9))


def test_lone_letters_of_a_centred_row_are_one_heading():
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _spaced_rows
    import inspect

    fields = {k: 0.0 for k in inspect.signature(PageMetrics).parameters}
    fields.update(char_lo=12.0, char_h=20.0, char_hi=30.0, letter_gap=5.0, word_gap_hi=40.0, pitch=40.0)
    pm = PageMetrics(**fields)
    boxes = np.array([(100 + 100 * k, 0, 120 + 100 * k, 20) for k in range(9)])  # centred in 0..1020
    blobs = [[k] for k in range(9)]
    letter = np.ones(9, dtype=bool)
    assert _spaced_rows(blobs, boxes, letter, (0, 1020), pm) == [list(range(9))]
    # a running head: the title between its ends belongs to another block
    head = [[0, 1], [7, 8]]
    assert _spaced_rows(head, boxes, letter, (0, 1020), pm) == head


def test_a_formula_makes_room_for_its_number():
    from page_segmentation.reflow import reflow
    from page_segmentation.textlayout import PageLayout, RegionLayout
    import inspect

    def place(width):
        regions = [RegionLayout((100, 100, 100 + width, 140), "formula", 1.0, False),
                   RegionLayout((880, 100, 940, 140), "formula_number", 1.0, False)]
        fields = inspect.signature(PageLayout).parameters
        known = dict(regions=regions, order=[0, 1], width=1000, height=1000)
        layout = PageLayout(**{k: known.get(k) for k in fields if k in known or fields[k].default is inspect._empty})
        a, b = reflow(layout, 500, 1.0, margin=0).placements
        return a.dst, b.dst

    formula, number = place(400)  # it fits beside the number when it moves left
    assert number[1] < formula[3] and formula[2] <= number[0] and formula[2] - formula[0] == 400
    formula, number = place(470)  # a little smaller nobody sees
    assert number[1] < formula[3] and formula[2] <= number[0] and formula[2] - formula[0] > 470 / 1.1 - 1
    formula, number = place(500)  # far too wide: the number goes below
    assert number[1] >= formula[3] and formula[2] - formula[0] == 500


def test_an_equals_sign_is_no_fraction_bar():
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _rejoin_fraction_parts
    import inspect

    fields = {k: 0.0 for k in inspect.signature(PageMetrics).parameters}
    fields.update(char_lo=12.0, char_h=20.0, char_hi=30.0, letter_gap=5.0, word_gap_hi=30.0, pitch=40.0)
    pm = PageMetrics(**fields)
    above = [(0, 0, 20, 20), (110, 0, 130, 20), (300, 0, 320, 20)]
    below = [(0, 30, 20, 60), (105, 38, 135, 41), (105, 46, 135, 49), (300, 30, 320, 60)]
    boxes = np.array(above + below)
    lines = _rejoin_fraction_parts([[0, 1, 2], [3, 4, 5, 6]], boxes, pm)
    assert sorted(map(sorted, lines)) == [[0, 1, 2], [3, 4, 5, 6]]
    # with a letter under it the bar is a fraction's, and takes its numerator
    boxes[5] = (110, 44, 130, 64)
    lines = _rejoin_fraction_parts([[0, 1, 2], [3, 4, 5, 6]], boxes, pm)
    assert sorted(map(sorted, lines)) == [[0, 2], [1, 3, 4, 5, 6]]


def test_a_caption_under_a_rule_is_the_start_of_a_footnote():
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _text_to_footnotes

    def line(y, spans):
        words = [Word((x0, y, x1, y + 20), [Glyph((x0, y, x1, y + 20), [x0])]) for x0, x1 in spans]
        return Line((spans[0][0], y, spans[-1][1], y + 20), (0.0, y + 20.0), 12.0, words)

    def text(kind, *lines):
        box = (min(l.box[0] for l in lines), lines[0].box[1], max(l.box[2] for l in lines), lines[-1].box[3])
        return RegionLayout(box, kind, 1.0, True, list(lines), 30.0)

    out = [text("text", line(0, [(0, 100), (120, 400)]), line(30, [(0, 100), (120, 400)])),
           RegionLayout((0, 80, 150, 83), "image", 1.0, False),
           text("figure_title", line(100, [(20, 40), (60, 100)])),  # ends inside the second word
           text("text", line(100, [(102, 150), (170, 250), (270, 400)]), line(130, [(0, 100)]))]
    _text_to_footnotes(out)
    notes = [r for r in out if r.kind == "footnote"]
    assert len(notes) == 1 and len(notes[0].lines) == 2
    assert [w.box[::2] for w in notes[0].lines[0].words] == [(20, 40), (60, 150), (170, 250), (270, 400)]


def test_a_speck_after_a_hyphen_is_dropped():
    from page_segmentation.reflow import ends_with_hyphen
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _specks_after_hyphens

    def line(*words):
        ws = [Word((w[0][0], min(b[1] for b in w), w[-1][2], max(b[3] for b in w)), [Glyph(b, [0]) for b in w])
              for w in words]
        return Line((ws[0].box[0], 0, ws[-1].box[2], 20), (0.0, 20.0), 20.0, ws)

    word = [(0, 0, 18, 20), (20, 0, 38, 20), (40, 8, 50, 12)]
    end = line([(0, 0, 18, 20)])
    out = [RegionLayout((0, 0, 100, 60), "text", 1.0, True,
                        [line(word + [(53, 7, 56, 10)]), line(word, [(60, 2, 64, 5)]),
                         line(word + [(52, 0, 70, 20)]), end])]
    _specks_after_hyphens(out)
    assert [ends_with_hyphen(ln) for ln in out[0].lines] == [True, True, False, False]
    assert [len(ln.words) for ln in out[0].lines] == [1, 1, 1, 1]
    assert len(out[0].lines[2].words[0].glyphs) == 4  # "3-y": a letter is no speck


def test_dirt_beside_the_text_is_dropped():
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _specks_beside_text

    def line(y, *boxes):
        ws = [Word((x0, y, x1, y + h), [Glyph((x0, y, x1, y + h), [0])]) for x0, x1, h in boxes]
        return Line((ws[0].box[0], y, ws[-1].box[2], y + 20), (0.0, y + 20.0), 20.0, ws)

    full = [(20, 60, 20), (80, 200, 20)]
    lines = [line(0, *full), line(30, *full), line(60, (4, 8, 4), *full), line(90, *full, (215, 219, 4)),
             line(120, (20, 60, 20), (70, 74, 4)),  # a mark inside the column stays
             line(150, (20, 60, 20), (196, 200, 4), (216, 220, 4))]  # so does a row of dots
    out = [RegionLayout((4, 0, 220, 170), "text", 1.0, True, lines)]
    _specks_beside_text(out)
    assert [len(ln.words) for ln in out[0].lines] == [2, 2, 2, 2, 2, 3]
    assert out[0].lines[2].box[0] == 20


def test_a_page_number_between_dashes():
    from page_segmentation.textlayout import Glyph, _is_page_number

    def glyphs(*boxes):
        return [Glyph(b, [0]) for b in boxes]

    assert _is_page_number(glyphs((0, 14, 30, 18), (45, 0, 60, 30), (62, 0, 78, 30), (92, 14, 122, 18)), 20.0)
    assert not _is_page_number(glyphs((0, 14, 30, 18), (45, 0, 60, 30), (62, 10, 78, 30), (92, 14, 122, 18)), 20.0)


def test_letters_of_a_larger_font_are_no_drawing():
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _larger_letters
    import inspect

    fields = {k: 0.0 for k in inspect.signature(PageMetrics).parameters}
    fields.update(char_lo=12.0, char_h=14.0, char_hi=26.0, letter_gap=5.0, word_gap_hi=60.0, pitch=26.0)
    pm = PageMetrics(**fields)
    # "390" (30 high), and a lone shape of that size
    boxes = np.array([(100, 0, 119, 30), (122, 0, 141, 30), (144, 0, 165, 30), (600, 0, 620, 30)])
    assert _larger_letters(np.full(4, -1), boxes, pm).tolist() == [True, True, True, False]


def test_wide_gaps_part_the_words_of_a_letter_spaced_line():
    from page_segmentation.textlayout import Glyph, _join_letter_spaced

    gaps = [10.0, 12.0, 12.0, 12.0, 35.0, 11.0, 12.0, 12.0, 12.0]
    x, words = 0.0, []
    for g in [0.0] + gaps:
        x += g
        words.append([Glyph((int(x), 0, int(x) + 16, 18), [len(words)])])
        x += 16
    assert [len(w) for w in _join_letter_spaced(words, gaps, 0.24, 17.0)] == [5, 5]


def test_dots_to_a_page_number_make_a_contents_line():
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _dotted_lines

    def line(y, dots, end, width=16):
        gl = [Glyph((20 * k, y, 20 * k + 16, y + 18), []) for k in range(5)]
        gl += [Glyph((120 + 30 * k, y + 15, 123 + 30 * k, y + 18), []) for k in range(dots)]
        gl += [Glyph((end - 20 * k - 16, y, end - 20 * k, y + 18), []) for k in (2, 1, 0)]
        return Line((0, y, end, y + 18), (0.0, y + 18.0), 14.0, [Word((0, y, end, y + 18), gl)])

    titles, formula = [line(100 * k, 12, 600) for k in range(3)], line(400, 5, 400)
    text = [line(500 + 30 * k, 0, 540) for k in range(6)]
    page = lambda lines: [RegionLayout((0, 0, 600, 900), "text", 1.0, True, lines, 30.0)]
    assert _dotted_lines(page(titles + [formula] + text)) == {id(ln) for ln in titles}
    # full lines of text that end where the numbers do: dots inside prose
    assert _dotted_lines(page(titles + [line(500 + 30 * k, 0, 600) for k in range(6)])) == set()


def test_right_aligned_numbers_start_the_entries_of_a_list():
    from page_segmentation.reflow import _flow
    from page_segmentation.textlayout import Line, PageLayout, RegionLayout, Word

    def line(k, x, x1, mark):
        y, xs = 40 * k, ([x] if mark else []) + list(range(90, x1 - 40, 50))
        ws = [Word((a, y, a + (30 if mark and not i else 40), y + 20), []) for i, a in enumerate(xs)]
        return Line((xs[0], y, ws[-1].box[2], y + 20), (0.0, y + 20.0), 20.0, ws)
    # (start, end, has a mark): "[8]", "[9]" start further right than "[10]", "[11]"
    rows = [(25, 900, 1), (90, 900, 0), (25, 900, 1), (90, 400, 0), (5, 900, 1), (90, 900, 0), (90, 500, 0),
            (5, 900, 1), (90, 300, 0), (25, 900, 1), (25, 900, 1), (90, 600, 0)]
    region = RegionLayout((0, 0, 900, 500), "text", 1.0, True, [line(k, *r) for k, r in enumerate(rows)], 40.0)
    flow = _flow(PageLayout(1000, 600, [region]), False, 12.0)
    assert [f[2][0][1] for f in flow] == [k for k, r in enumerate(rows) if r[2]]


def test_a_formula_between_two_lines_parts_their_block():
    from page_segmentation.textlayout import Line, RegionLayout, _split_around_formulas

    def line(y, x1=900):
        return Line((0, y, x1, y + 30), (0.0, y + 25.0), 20.0, [])

    def blocks(formula):
        lines = [line(0), line(150), line(190)]
        out = [RegionLayout((0, 0, 900, 220), "text", 1.0, True, lines), RegionLayout(formula, "formula", 1.0, False)]
        _split_around_formulas(out)
        return [len(r.lines) for r in out]
    assert blocks((200, 40, 700, 140)) == [1, 2, 0]
    assert blocks((200, 145, 700, 185)) == [3, 0]  # in a line
    assert blocks((950, 40, 990, 140)) == [3, 0]  # beside the block


def test_a_tilt_is_no_paragraph_indent():
    from types import SimpleNamespace as NS

    from page_segmentation.reflow import _page_indent

    def region(*starts):
        lines = [NS(box=(x, 30 * k, 600, 30 * k + 20), words=[NS(box=(x, 0, 300, 20), flush_right=False),
                                                             NS(box=(312, 0, 600, 20), flush_right=False)])
                 for k, x in enumerate(starts)]
        return NS(is_text=True, kind="text", lines=lines)
    assert _page_indent(NS(regions=[region(158, 100, 100), region(103, 100, 100), region(104, 100, 100)])) == 58


def test_footnotes_leave_the_text_above_them():
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _text_to_footnotes

    def line(y, xh=20, mark=0):
        gl = [Glyph((100 + 14 * k, y - xh, 111 + 14 * k, y), [0]) for k in range(6)]
        words = [Word((100, y - xh, 181, y), gl)]
        if mark:
            words.insert(0, Word((90, y - 25, 95, y - 25 + mark), [Glyph((90, y - 25, 95, y - 25 + mark), [0])]))
        return Line((90, y - 25, 181, y), (0.0, float(y)), float(xh), words)

    def kinds(*blocks, kind="text"):
        out = [RegionLayout((90, b[0].box[1], 181, b[-1].box[3]), kind, 1.0, True, list(b)) for b in blocks]
        _text_to_footnotes(out)
        return [(r.kind, len(r.lines)) for r in out]
    body = [line(y) for y in (100, 140, 180, 220)]
    note = [line(260, 15, mark=12), line(290, 15)]
    assert kinds(body, note) == [("text", 4), ("footnote", 2)]
    assert kinds(body + note) == [("text", 4), ("footnote", 2)]  # boxed together
    assert kinds(body + note, kind="footnote") == [("text", 4), ("footnote", 2)]
    assert kinds(body, note[:1], note[1:]) == [("text", 4), ("footnote", 1), ("footnote", 1)]
    assert kinds(body, [line(260, 15, mark=17), line(290, 15)]) == [("text", 4), ("footnote", 2)]  # a tall mark
    assert kinds(body, [line(260, 15), line(290, 15)]) == [("text", 4), ("text", 2)]  # no mark
    assert kinds(body, [line(260, 15, mark=5), line(290, 15)]) == [("text", 4), ("text", 2)]  # a speck
    assert kinds(body, [line(260, mark=12), line(300)]) == [("text", 4), ("text", 2)]  # as large as the text


def test_letters_are_matched_to_glyphs_by_their_widths():
    from page_segmentation.syllables import _matched
    from page_segmentation.textlayout import Glyph, Word

    def word(*spans):
        return Word((spans[0][0], 80, spans[-1][1], 100), [Glyph((a, 80, b, 100), [0]) for a, b in spans])

    learned = ({"f": 0.5, "i": 0.25, "n": 0.6, "a": 0.5, "l": 0.25, "ы": 0.8}, 0.5, 0.1)  # in x-heights of 20

    def places(text, *spans):
        return _matched([(c, None) for c in text], word(*spans), 20.0, learned)
    # "fi" is one glyph: "fi-nal" breaks after the first one
    assert places("final", (0, 15), (17, 29), (31, 41), (43, 48))[1:] == [None, 1, 2, 3, 4]
    # "ы" is two glyphs: none of them alone
    assert places("ына", (0, 11), (13, 17), (19, 31), (33, 43))[1:] == [2, 3, 4]
    assert places("nn", (0, 12), (14, 70)) is None  # a letter was not read


def test_a_word_breaks_at_its_own_hyphen_without_a_second_one():
    from page_segmentation.reflow import _fill_rows
    from page_segmentation.syllables import _after_hyphens
    from page_segmentation.textlayout import Glyph, Line, Word

    assert _after_hyphens("so-called") == [3]
    assert _after_hyphens("one-to-one") == [4, 7]
    assert _after_hyphens("x-axis") == [] and _after_hyphens("1780-1840") == []

    def item(n, **kw):
        gl = [Glyph((12 * k, 0, 12 * k + 10, 20), [0]) for k in range(n)]
        wd = Word((0, 0, 12 * n - 2, 20), gl, **kw)
        return (0, 0, 0, wd, Line(wd.box, (0.0, 20.0), 20.0, [wd]), False, (0, n))
    rows = _fill_rows([item(4), item(9, breaks=(3,), hyphen_breaks=(3,)), item(2)], 100.0, 0.0, 8.0, 2.0, 1.0, None, 1.5)
    assert [[len(it[3].glyphs) for it, *_ in row] for row in rows] == [[4, 3], [6, 2]]


def test_a_range_of_pages_keeps_its_dash_at_a_line_end():
    from page_segmentation.syllables import available, set_breaks

    if not available():
        pytest.skip("tesseract or pyphen missing")
    layout = _hyphen_layout(HYPHEN)
    word = layout.regions[0].lines[0].words[-1]
    for text, own in (("153", True), ("abc", False)):
        n = len(word.glyphs) - 1
        chars = [(c, tuple(g.box)) for c, g in zip((text * n)[:n] + "-", word.glyphs)]
        set_breaks(layout, chars)
        assert word.own_hyphen is own


def test_text_labelled_as_page_furniture_comes_back():
    from page_segmentation.textlayout import _furniture_to_text

    def region(kind, *rows):
        """Rows as (x0, top, x1), 20 high, on a page 1000 high."""
        from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word

        lines = []
        for x0, y, x1 in rows:
            box = (x0, y, x1, y + 20)
            lines.append(Line(box, (0.0, y + 20.0), 20.0, [Word(box, [Glyph(box, [0])])]))
        b = [ln.box for ln in lines]
        box = (min(q[0] for q in b), b[0][1], max(q[2] for q in b), b[-1][3])
        return RegionLayout(box, kind, 1.0, True, lines, 40.0)

    def kinds(*regions):
        out = list(regions)
        _furniture_to_text(out, 1000)
        return [(r.kind, r.box[1]) for r in out]

    number, head = region("number", (480, 950, 510)), region("header", (100, 40, 600))
    foot = region("footer", (100, 900, 400))
    assert kinds(foot, number) == [("text", 900), ("number", 950)]  # a footnote above the number
    assert kinds(region("footer", (100, 948, 300)), number)[0][0] == "footer"  # beside it
    assert kinds(head, foot)[1][0] == "text"  # the number is at the top: a figure's caption
    assert kinds(foot)[0][0] == "footer"  # it may hold the number itself
    # the last line of the text boxed together with the page number
    assert kinds(region("number", (100, 900, 700), (480, 950, 510))) == [("number", 950), ("text", 900)]
    assert kinds(region("number", (480, 40, 510), (100, 90, 700))) == [("number", 40), ("text", 90)]


def test_a_block_set_in_under_a_title_starts_anew():
    from page_segmentation.reflow import _flow

    title, entry = (5, 5, 5, 5), (4, 2)
    page = _page_layout([("text", [(20, 0, title)]), ("text", [(110, 1, entry), (110, 2, entry), (110, 3, entry)])], 460)
    assert _flow(page, False, 15.0)[0][2] == [(0, 0)]


def test_a_word_over_an_overlined_symbol_is_no_numerator():
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _join_fractions_across_regions, _line_of_bar, _rejoin_fraction_parts

    pm = PageMetrics(char_lo=14, char_hi=30, char_h=20, letter_gap=6, word_gap_hi=30, pitch=40)
    word = [(100 + 18 * k, 100, 115 + 18 * k, 120) for k in range(7)]  # "compass"
    symbol = [(140, 134, 155, 154), (158, 134, 173, 154)]  # "EF" under its bar, nearer to the word
    boxes = np.array(word + symbol + [(136, 124, 175, 127), (40, 134, 55, 154)])
    lines = [list(range(7)), [7, 8, 10]]
    assert _line_of_bar(9, 0, lines, boxes, pm) == 1
    # even when the bar has gone to the word's line, the symbol does not follow
    got = _rejoin_fraction_parts([list(range(7)) + [9], [7, 8, 10]], boxes, pm)
    assert sorted(got[1]) == [7, 8, 10]
    # nor does the middle of the word go to the bar in another region
    regions = [Region((100, 100, 230, 121), "text", 1.0), Region((40, 122, 230, 160), "text", 1.0)]
    owner = np.array([0] * 7 + [1] * 4)
    assert _join_fractions_across_regions(regions, owner, boxes, pm).tolist() == owner.tolist()


def test_the_bar_of_an_inline_fraction_stays_in_its_line():
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _inside_word, _line_of_bar

    pm = PageMetrics(char_lo=14, char_hi=30, char_h=20, letter_gap=6, word_gap_hi=30, pitch=40)
    text = [(100 + 18 * k, 122, 115 + 18 * k, 142) for k in range(5)]
    # "dy" over "dx": the bar is nearer to the numerator, the "x" sticks out of it
    boxes = np.array(text + [(222, 104, 236, 124), (238, 104, 250, 124), (220, 127, 260, 130),
                             (224, 134, 240, 154), (243, 134, 263, 154)])
    lines = [[0, 1, 2, 3, 4, 8, 9], [5, 6]]
    assert _line_of_bar(7, 0, lines, boxes, pm) == 0
    assert not _inside_word([8], 7, lines[0], boxes, pm)


def test_letters_are_placed_by_the_widths_learned_on_the_page():
    from types import SimpleNamespace as NS

    from page_segmentation.syllables import _letter_widths, _placed

    def word(text, size, touching=False):
        """Letters 20 wide ("i": 8), 4 apart, at an x-height of `size` / 20."""
        x, boxes = 0, []
        for c in text:
            w = (8 if c == "i" else 20) * size / 20
            boxes.append((x, 0, x + w, size))
            x += w + 4 * size / 20
        read = [(c, (0, 0, 1, 1)) for c in text]  # the reader's boxes are useless
        glyphs = [NS(box=(0, 0, boxes[-1][2], size))] if touching else [NS(box=b) for b in boxes]
        return read, NS(glyphs=glyphs, box=(0, 0, boxes[-1][2], size)), boxes

    learned = _letter_widths([(*word(t, 20)[:2], 20) for t in ("nin", "ini", "tnt", "tin")])
    read, one_blob, truth = word("initin", 40, touching=True)  # another size, all letters touching
    placed = _placed(read, one_blob, 40, learned)
    assert [round(b[0]) for _, b in placed] == [round(b[0]) for b in truth]
    assert _placed(read[:-1], one_blob, 40, learned) is None  # a letter was not read
    assert _letter_widths([(read, one_blob, 40)]) is None  # nothing to learn from


def test_touching_letters_are_cut_at_the_joint_not_in_a_hollow_letter():
    from types import SimpleNamespace as NS

    from page_segmentation import syllables, textlayout

    ink = np.zeros((20, 44), dtype=np.int32)
    ink[:, 0:16] = 1  # a letter
    ink[16:19, 16:20] = 1  # the joint, 3 thick
    ink[:, 20:24] = 1  # the stems of a hollow letter with a thinner floor
    ink[17:19, 24:40] = 1
    ink[:, 40:44] = 1
    cut = []
    word = NS(glyphs=[NS(box=(0, 0, 44, 20), components=(0,))])
    before, textlayout.cut_glyph = textlayout.cut_glyph, lambda w, k, x, labels: cut.append(x)
    try:
        assert syllables._part_letters(word, (0, 0, 17, 20), (19, 0, 44, 20), ink, 20)
    finally:
        textlayout.cut_glyph = before
    assert 16 <= cut[0] <= 20


def test_marks_set_in_a_pattern_belong_to_a_picture_but_specks_do_not():
    from page_segmentation.textlayout import _like_marks

    dots = [(100 + 50 * i, 100 + 50 * j, 110 + 50 * i, 110 + 50 * j) for j in range(3) for i in range(3 - j)]
    specks = [(300, 100, 304, 103), (420, 133, 432, 145), (350, 190, 351, 200)]
    boxes = np.array(dots + specks)
    assert _like_marks(boxes, boxes).tolist() == [True] * 6 + [False] * 3


def test_rows_go_on_past_a_box_on_a_page_without_text():
    from page_segmentation.metrics import PageMetrics
    from page_segmentation.textlayout import _grow_along_rows

    pm = PageMetrics(char_lo=14, char_hi=30, char_h=20, letter_gap=6, word_gap_hi=30, pitch=40)
    boxes = np.array([(100 + 20 * k, 300, 115 + 20 * k, 320) for k in range(8)])
    regions = [Region((60, 20, 180, 40), "header", 1.0), Region((100, 290, 180, 330), "formula", 1.0)]
    owner = np.array([1] * 4 + [-1] * 4)
    # the running head ends at 180: it does not show how wide the column is
    assert _grow_along_rows(regions, owner, boxes, pm).tolist() == [1] * 8


def test_a_word_of_three_pieces_keeps_its_hyphens():
    from page_segmentation.syllables import is_own_hyphen

    words = {"one": 5, "to": 5, "mathematical": 3, "physico": 1}
    assert is_own_hyphen("one", "to-one", words) and is_own_hyphen("one-to", "one", words)
    assert not is_own_hyphen("physico-mathe", "matical", words)


def test_touching_and_broken_letters_that_even_out_are_not_counted():
    from page_segmentation.syllables import available, set_breaks

    if not available():
        pytest.skip("tesseract or pyphen missing")
    layout = _spelled([[10, 10], [4]])
    line = layout.regions[0].lines[0]
    chars = []
    for word in line.words:
        chars += [(ch, tuple(g.box)) for ch, g in zip("вычисление", word.glyphs)]
    word = line.words[1]
    Glyph, b = type(word.glyphs[0]), [g.box for g in word.glyphs]
    # "ыч" touch and the last "е" is broken: ten glyphs for ten letters
    x0, y0, x1, y1 = b[9]
    word.glyphs[:] = ([Glyph(b[0], [0]), Glyph((b[1][0], y0, b[2][2], y1), [1, 2])]
                      + [Glyph(q, [k]) for k, q in enumerate(b[3:9], 3)]
                      + [Glyph((x0, y0, x0 + 4, y1), [9]), Glyph((x0 + 6, y0, x1, y1), [10])])
    set_breaks(layout, chars)
    assert line.words[0].breaks == (2, 5, 7)  # вы-чис-ле-ние
    assert word.breaks == (4, 6)  # not between "ы" and "ч", the others one glyph earlier


def test_a_number_stays_whole_after_its_narrow_one():
    from page_segmentation.textlayout import Glyph, _join_numbers

    def digit(x, w=12):
        return Glyph((x, 70, x + w, 100), [0])

    def join(words, gaps):
        got, left = _join_numbers(words, gaps, 0.8, (0.0, 100.0), 20.0)
        assert len(left) == len(got) - 1
        return [len(w) for w in got]

    one, comma = digit(0), Glyph((20, 95, 26, 107), [0])
    word = [Glyph((x, 80, x + 18, 100), [0]) for x in (0, 22, 44)]
    assert join([word, [one], [comma, digit(30, 18)], word, word], [20, 9, 20, 21]) == [3, 3, 3, 3]  # "1 ,9"
    assert join([word, [one], [digit(21)], word, word], [20, 9, 20, 21]) == [3, 2, 3, 3]  # "1 1"
    assert join([word, [one], [digit(33)], word, word], [20, 19, 20, 21]) == [3, 1, 1, 3, 3]  # two numbers
    assert join([word, word, word, word], [20, 9, 20]) == [3, 3, 3, 3]  # no digit "1"
    of = [Glyph((0, 80, 18, 100), [0]), digit(20)]
    assert join([word, of, [digit(41)], word, word], [20, 14, 20, 21]) == [3, 2, 1, 3, 3]  # "of l"


def _adopted(*signs, word=((100, 80, 110, 100), (114, 80, 118, 100), (122, 80, 142, 100)), kind="text"):
    """The boxes of a word (or formula) after `signs` were offered to it."""
    from types import SimpleNamespace

    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _adopt_small_ink, _union

    boxes = np.array(list(word) + list(signs))
    box = _union(boxes[:len(word)])
    if kind == "text":
        words = [Word(box, [Glyph(b, [k]) for k, b in enumerate(word)])]
        region = RegionLayout(box, "text", 1.0, True, [Line(box, (0.0, 100.0), 14.0, words)], 40.0)
    else:
        region = RegionLayout(box, kind, 1.0, False)
    pm = SimpleNamespace(char_lo=14, char_h=18, char_hi=40, letter_gap=5, word_gap_hi=25, pitch=40)
    _adopt_small_ink([region], boxes, pm)
    if kind == "text":
        assert region.box == region.lines[0].box == words[0].box
        placed = sorted(c for g in words[0].glyphs for c in g.components)
        return len(placed) - len(word), len(words[0].glyphs)
    return tuple(int(v) for v in region.box)


def test_limits_go_with_their_sign():
    limits = [(100, 106, 110, 116), (114, 109, 126, 113), (130, 106, 142, 116)]  # "n -> oo" under "lim"
    assert _adopted(*limits) == (3, 1)  # one glyph: never parted
    assert _adopted((116, 130, 126, 140)) == (0, 3)  # farther than a letter is high
    assert _adopted((119, 104, 123, 108)) == (0, 3)  # a speck
    prose = [(100 + 24 * k, 80, 118 + 24 * k, 100) for k in range(7)]
    assert _adopted((172, 104, 182, 114), word=prose) == (0, 7)  # dirt under an ordinary word
    assert _adopted((124, 74, 166, 77), word=prose)[0] == 1  # a bar over letters
    assert _adopted((104, 104, 236, 107), word=prose)[0] == 0  # the rule over the footnotes


def test_limits_make_the_formula_higher():
    formula = [(100, 60, 400, 120)]
    assert _adopted((110, 124, 120, 136), word=formula, kind="formula") == (100, 60, 400, 136)
    assert _adopted((110, 160, 120, 172), word=formula, kind="formula") == (100, 60, 400, 120)


def test_a_single_letter_before_a_hyphen_keeps_it():
    from page_segmentation.syllables import is_own_hyphen

    assert is_own_hyphen("r", "отклонениями", {}) and not is_own_hyphen("от", "клонениями", {})


def test_page_numbers_at_the_foot_of_the_page():
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _text_to_furniture

    def line(x, y, sizes):
        """One word of glyphs (width, height) on the baseline y + 30."""
        glyphs = []
        for w, h in sizes:
            glyphs.append(Glyph((x, y + 30 - h, x + w, y + 30), [0]))
            x += w + 4
        box = (glyphs[0].box[0], y, glyphs[-1].box[2], y + 30)
        return Line(box, (0.0, y + 30.0), 20.0, [Word(box, glyphs)])

    def block(*lines, kind="text"):
        box = (min(ln.box[0] for ln in lines), lines[0].box[1], max(ln.box[2] for ln in lines), lines[-1].box[3])
        return RegionLayout(box, kind, 1.0, True, list(lines), 44.0)

    body = [line(100, 100 + 44 * k, [(18, 20)] * 40) for k in range(4)]  # 100 to 976
    number = [(17, 27), (17, 27), (17, 27)]

    def kinds(*regions):
        out = list(regions)
        _text_to_furniture(out)
        return sorted((r.kind, len(r.lines)) for r in out)

    assert kinds(block(*body, line(510, 290, number))) == [("number", 1), ("text", 4)]
    assert kinds(block(*body, line(100, 290, number))) == [("text", 5)]  # not in the middle: a short last line
    assert kinds(block(*body), block(line(510, 290, [(37, 27), (17, 27)]))) == [("number", 1), ("text", 4)]  # touching
    mark = block(line(110, 290, [(17, 27), (17, 27), (10, 12)]))  # "13*"
    assert kinds(block(*body), block(line(510, 290, number)), mark) == [("footer", 1), ("number", 1), ("text", 4)]
    picture = RegionLayout((650, 250, 970, 400), "image", 1.0, False)  # beside the number, and lower
    assert ("number", 1) in kinds(block(*body), block(line(510, 290, number)), picture)
    formula = RegionLayout((300, 270, 700, 340), "formula", 1.0, False)
    assert ("number", 1) not in kinds(block(*body), block(line(900, 290, number)), formula)


def test_specks_and_dots_at_a_line_end_are_no_hyphens():
    from page_segmentation.reflow import ends_with_hyphen
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _specks_after_hyphens

    def line(*marks):
        """Four letters 20 px high (the last ends at 90), then `marks` (x0, y0, x1, y1)."""
        glyphs = [Glyph((x, 80, x + 18, 100), [0]) for x in (0, 24, 48, 72)] + [Glyph(m, [1]) for m in marks]
        box = (0, 80, glyphs[-1].box[2], 100)
        return Line(box, (0.0, 100.0), 20.0, [Word(box, glyphs)])

    assert ends_with_hyphen(line((93, 89, 100, 93)))  # a worn hyphen
    assert not ends_with_hyphen(line((91, 89, 96, 92)))  # a speck at the letter
    assert not ends_with_hyphen(line((96, 89, 99, 91)))  # a tiny one
    assert not ends_with_hyphen(line((94, 87, 102, 94), (112, 87, 120, 94)))  # raised dots of an ellipsis
    # a hyphen in two pieces is made one
    region = RegionLayout((0, 80, 105, 100), "text", 1.0, True, [line((93, 89, 98, 92), (100, 89, 104, 92))], 40.0)
    _specks_after_hyphens([region])
    word = region.lines[0].words[0]
    assert len(word.glyphs) == 5 and word.glyphs[-1].box == (93, 89, 104, 92) and ends_with_hyphen(region.lines[0])


def test_a_displayed_line_ends_its_paragraph():
    body = ("text", [(20, k, FULL) for k in range(3)])
    centred = _page_layout([body, ("text", [(140, 3, (3,))]), ("text", [(20, 4, FULL), (20, 5, FULL)])])
    assert [(2, 0), (2, 1)] in _paras(centred)
    # a centred line after a full one can be the paragraph's last line; after a short one it is displayed
    assert _paras(centred)[0] == [(0, 0), (0, 1), (0, 2), (1, 0)]
    short = ("text", [(20, 0, FULL), (20, 1, FULL), (20, 2, (4,))])
    after_short = _page_layout([short, ("text", [(140, 3, (3,))]), ("text", [(20, 4, FULL), (20, 5, FULL)])])
    assert _paras(after_short) == [[(0, 0), (0, 1), (0, 2)], [(1, 0)], [(2, 0), (2, 1)]]


def test_a_single_line_takes_the_line_spacing_of_the_page():
    from page_segmentation.reflow import _region_pitch

    page = _page_layout([("text", [(20, 0, FULL)]), ("text", [(20, k, FULL) for k in range(2, 5)])])
    one, body = page.regions
    one.line_pitch, body.line_pitch = 500.0, 44.0  # (measured up to a heading far above)
    xh = one.lines[0].x_height
    assert _region_pitch(one, 40.0, xh) == 40.0
    assert _region_pitch(one, 40.0, xh / 1.5) == 60.0  # larger print
    assert _region_pitch(body, 40.0, xh) == 40.0  # its lines are 40 apart
    body.line_pitch = 38.0
    assert _region_pitch(body, 40.0, xh) == 38.0

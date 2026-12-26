import cv2
import numpy as np

from page_segmentation.specks import drop_specks


def page(paper=255):
    """Lines of letters 20 pixels high, a full stop at the end of each."""
    img = np.full((1000, 1200), paper, np.uint8)
    for y in range(100, 700, 60):
        for x in range(100, 900, 26):
            cv2.rectangle(img, (x, y), (x + 14, y + 19), 0, 3)
        dot(img, 910, y + 15)
    return img


def dot(img, x, y, d=5):
    img[y:y + d, x:x + d] = 0


def test_a_page_without_specks_is_the_same_array():
    img = page()
    assert drop_specks(img) is img


def test_lonely_specks_go_and_the_paper_takes_their_place():
    clean = page(paper=215)
    dirty = clean.copy()
    dot(dirty, 1050, 300)
    dot(dirty, 400, 800, 7)
    assert (drop_specks(dirty) == clean).all()


def test_marks_of_print_stay():
    img = page()
    for x in range(300, 380, 14):  # an ellipsis
        dot(img, x, 800)
    for x in range(100, 900, 90):  # the rows left out of a matrix
        dot(img, x, 850)
    cv2.rectangle(img, (300, 880), (306, 980), 0, -1)  # a tall bracket and the full stop behind it
    dot(img, 350, 930)
    assert drop_specks(img) is img


def test_pictures_and_empty_pages_are_left_alone():
    img = page()
    dot(img, 1050, 300)
    assert drop_specks(img, keep=[(1000, 200, 1100, 400)]) is img
    empty = np.full((1000, 1200), 255, np.uint8)
    dot(empty, 500, 500)
    assert drop_specks(empty) is empty


def test_dirt_before_the_first_letter_goes():
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _specks_before_lines

    def line(*boxes, y=0):
        words = [Word(b, [Glyph(b, [])]) for b in boxes] + [Word((200, 0, 280, 20), [Glyph((200, 0, 280, 20), [])])]
        return Line((boxes[0][0], 0, 280, 20), (0.0, 20.0), 20.0, words)

    speck, letter = (85, 8, 89, 12), (100, 0, 118, 20)
    cases = [(line(speck, letter), 100), (line((85, 15, 89, 19), (100, 15, 104, 19)), 85),  # an ellipsis
             (line(speck, (92, 9, 118, 12)), 85),  # a broken dash
             (line((102, -8, 106, -4), letter), 102), (line(letter), 100)]
    r = RegionLayout((0, 0, 300, 400), "text", 1.0, True, [ln for ln, _ in cases], 40.0)
    _specks_before_lines([r])
    assert [ln.box[0] for ln in r.lines] == [x for _, x in cases]


def test_contents_without_dots_keep_their_letters():
    from page_segmentation.textlayout import Glyph, Line, RegionLayout, Word, _contents_entries

    def line(y):  # large and small capitals, then the page number
        words, x = [], 100
        for sizes in ((45, 30, 31, 29, 30, 31), (45, 29, 30, 31, 30), (45, 44, 46, 45), (45, 45)):
            gl = []
            for s in sizes:
                gl.append(Glyph((x, y + 45 - s, x + s - 6, y + 45), []))
                x += s + len(gl) % 3
            words.append(Word((gl[0].box[0], y, gl[-1].box[2], y + 45), gl))
            x += 40
        return Line((100, y, x, y + 45), (0.0, y + 45.0), 30.0, words)

    out = [RegionLayout((100, 0, 700, 900), "content", 1.0, True, [line(90 * k) for k in range(8)], 90.0)]
    _contents_entries(out)
    assert sum(len(w.glyphs) for r in out for ln in r.lines for w in ln.words) == 8 * 17

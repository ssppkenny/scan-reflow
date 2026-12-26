"""Pages to show as printed rather than reflowed."""

from page_segmentation.display import Usual, full_lines, is_display, usual_page
from page_segmentation.textlayout import Glyph, Line, PageLayout, RegionLayout, Word


def _layout(lines, x_height=20.0):
    """One block; `lines`: (left, width in words of 50 pixels)."""
    out = []
    for n, (left, count) in enumerate(lines):
        y = 100 + 40 * n
        words = [Word((left + 60 * k, y, left + 60 * k + 50, y + 20), [Glyph((left + 60 * k, y, left + 60 * k + 50, y + 20), [])])
                 for k in range(count)]
        out.append(Line((left, y, words[-1].box[2], y + 20), (0.0, y + 20.0), x_height, words))
    return PageLayout(1000, 1400, [RegionLayout((0, 0, 1000, 1400), "text", 1.0, True, out, 40.0)] if out else [])


TEXT = _layout([(100, 12)] * 24 + [(100, 5)])


def test_running_text_is_reflowed():
    usual = usual_page([TEXT, TEXT, _layout([])])
    assert full_lines(TEXT) == 24 and usual == Usual(293.0, 20.0)
    assert not is_display(TEXT, usual)
    assert not is_display(_layout([(100, 12)] * 4), usual)  # the end of a chapter


def test_titles_empty_pages_and_specks_are_shown_as_printed():
    usual = usual_page([TEXT])
    title = _layout([(400, 2), (250, 7), (300, 5), (350, 3)])
    specks = _layout([(100 + 37 * (k % 5), 9 + k % 4) for k in range(25)], x_height=5.0)
    assert is_display(title, usual) and is_display(_layout([]), usual) and is_display(specks, usual)
    contents = _layout([(100 + 37 * (k % 5), 9 + k % 4) for k in range(25)])
    assert not is_display(contents, usual)  # many words of the usual size
    assert not is_display(title, None) and is_display(_layout([]), None)

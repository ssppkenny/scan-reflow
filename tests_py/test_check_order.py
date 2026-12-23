"""The reading-order check itself (without Tesseract)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from check_order import compare  # noqa: E402


def _page(order, paras, read_pars):
    """Lines 0..n-1 from top to bottom; ours come in `order`."""
    box = lambda k: [10, 40 * k, 300, 40 * k + 30]
    lines = [{"box": box(k), "para": paras[k]} for k in order]
    words = [{"box": [x, 40 * k + 5, x + 50, 40 * k + 28], "par": [1, read_pars[k]], "text": f"W{k}."}
             for k in range(len(read_pars)) for x in (20, 90)]
    return compare(lines, words)


def test_equal_readings_have_no_differences():
    r = _page(range(5), [0, 0, 1, 1, 2], [1, 1, 2, 2, 3])
    assert (r["read"], r["moved"], r["joined"], r["parted"]) == (5, [], [], [])


def test_a_block_in_another_place_counts_once():
    r = _page([0, 1, 2, 5, 6, 3, 4, 7], [0] * 8, [1] * 8)
    assert [m["lines"] for m in r["moved"]] == [2]


def _pair(first, second, ours, theirs):
    lines = [{"box": [10, 40 * k, 300, 40 * k + 30], "para": p} for k, p in enumerate((0, ours))]
    words = [{"box": [20, 40 * k + 5, 200, 40 * k + 28], "par": [1, p], "text": t}
             for k, (p, t) in enumerate(((1, first), (1 + theirs, second)))]
    r = compare(lines, words)
    return len(r["joined"]), len(r["parted"])


def test_paragraph_faults_need_the_text_as_evidence():
    assert _pair("по-", "рядке", 1, 0) == (0, 1)     # a word torn apart
    assert _pair("равно", "где", 2, 0) == (0, 0)     # a formula stands between
    assert _pair("вид.", "Пусть", 1, 0) == (0, 0)    # Tesseract missed a paragraph
    assert _pair("вид.", "— Да", 0, 1) == (1, 0)     # we missed one
    assert _pair("шем", "ки", 0, 1) == (0, 0)        # Tesseract tore a sentence

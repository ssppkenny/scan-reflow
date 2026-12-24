"""Where the words of a page may be broken at syllables.

On a phone's narrow screen a row holds a few words, and moving a long word
to the next row leaves holes. Breaking it needs its letters: Tesseract
reads the page once, its character boxes are matched to our glyphs by
position, and the hyphenation patterns of the word's own language
(pyphen) give the syllables. A break is kept only where a gap between two
glyphs lies between the two letters, so a misread or touching letter costs
a break, never ink.
"""
from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from page_segmentation.textlayout import PageLayout, Word

__all__ = ["available", "read_characters", "set_breaks"]

# script -> hyphenation patterns; the page is read in both languages at once
PATTERNS = {"cyrillic": "ru_RU", "latin": "en_US"}
TESSERACT_LANGUAGES = "rus+eng"
_LISTS = Path(__file__).resolve().parent.parent / "models" / "words"  # pixi run get-words
WORDS = {"rus": _LISTS / "ru.txt", "eng": _LISTS / "en.txt"}
# Russian spelling: these are always joined to a word by a hyphen
PARTICLES = frozenset({"то", "либо", "нибудь", "таки", "ка"})
PREFIXES = frozenset({"кое", "кой", "во", "по"})
_CYRILLIC, _LATIN = re.compile("[а-яё]+", re.I), re.compile("[a-z]+", re.I)
_CHAR = re.compile(r"x_bboxes (\d+) (\d+) (\d+) (\d+); x_conf [\d.]+'>([^<]*)<")


def available() -> bool:
    """Are Tesseract and the hyphenation patterns installed?"""
    try:
        import pyphen  # noqa: F401
    except ImportError:
        return False
    return shutil.which("tesseract") is not None


def read_characters(gray: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
    """The characters of a page with their boxes (empty when reading fails)."""
    ok, png = cv2.imencode(".png", gray)
    if not ok:
        return []
    done = subprocess.run(["tesseract", "stdin", "stdout", "-l", TESSERACT_LANGUAGES, "--psm", "3",
                           "-c", "hocr_char_boxes=1", "hocr"], input=png.tobytes(), capture_output=True,
                          env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    if done.returncode != 0:
        return []
    return [(html.unescape(m[4]), tuple(int(v) for v in m[:4]))
            for m in _CHAR.findall(done.stdout.decode("utf-8", "replace"))]


@lru_cache(maxsize=None)
def _patterns(name: str):
    import pyphen

    return pyphen.Pyphen(lang=name)


@lru_cache(maxsize=1)
def _words() -> dict[str, int]:
    """Known words with the number of ways each is listed (empty without the lists)."""
    lines = [ln for path in WORDS.values() if path.exists() for ln in path.read_text(encoding="utf-8").splitlines()]
    return {w: int(n) for w, n in (ln.rsplit(" ", 1) for ln in lines)}


def is_own_hyphen(left: str, right: str, words: dict[str, int] | None = None) -> bool:
    """Does the hyphen between two line halves belong to the word?

    The spelling listed in more ways is the common one ("все-таки", but
    "поэтому"). In a tie, and for a common word with a particle ("взгляните-ка"),
    the particles and prefixes that take a hyphen decide. An unknown word
    was hyphenated by the printer: nearly all line-end hyphens are.
    """
    words = _words() if words is None else words
    left, right = left.lower(), right.lower()
    if "-" in left or "-" in right:  # "one-" + "to-one": the two pieces at the line's end decide
        a, b = left.split("-")[-1], right.split("-")[0]
        if a in words and b in words and a + b not in words:
            return True
    apart, joined = words.get(f"{left}-{right}", 0), words.get(left + right, 0)
    if apart != joined:
        return apart > joined
    if apart:
        return right in PARTICLES or left in PREFIXES
    return right in PARTICLES and words.get(left, 0) >= 2  # a rare entry may be a piece of a word


def _syllables(word: str) -> list[int]:
    """Letter positions where `word` may be broken."""
    if "-" in word:  # each part on its own; not at the hyphen, it would get a second one
        out, start = [], 0
        for part in word.split("-"):
            out += [start + p for p in _syllables(part)]
            start += len(part) + 1
        return out
    if any(a.islower() and b.isupper() for a, b in zip(word, word[1:])):
        return []  # two words run together
    for script, pattern in (("cyrillic", _CYRILLIC), ("latin", _LATIN)):
        if pattern.fullmatch(word):
            return [int(p) for p in _patterns(PATTERNS[script]).positions(word.lower())]
    return []  # digits, formulas, mixed scripts: never broken


def _gap_at(word: Word, left, right) -> int | None:
    """How many glyphs of `word` stand before the gap between two letters."""
    lo, hi = (left[0] + left[2]) / 2, (right[0] + right[2]) / 2  # the letters' centres
    before = [k for k, g in enumerate(word.glyphs) if (g.box[0] + g.box[2]) / 2 <= (left[2] + right[0]) / 2]
    n = len(before)
    if n == 0 or n == len(word.glyphs) or before != list(range(n)):
        return None
    end = max(g.box[2] for g in word.glyphs[:n])
    start = min(g.box[0] for g in word.glyphs[n:])
    # the glyphs' own gap must lie between the letters: touching letters
    # are one glyph, which would go to one side whole
    return n if lo < end and start < hi and abs(start - end) < hi - lo else None


def _overlapping(left, right) -> bool:
    """Do the boxes of two neighbour letters share much of their width? Then
    the reader's boxes are not to be trusted (they can lag a letter behind)."""
    narrow = min(left[2] - left[0], right[2] - right[0])
    return 4 * (min(left[2], right[2]) - max(left[0], right[0])) > narrow


def _counted(word: Word, n: int, left, right, x_height: float) -> int | None:
    """The gap after the first `n` glyphs of a word with one glyph for each
    character read; None when it is not near the two letters there."""
    if not 0 < n < len(word.glyphs):
        return None
    end, start = word.glyphs[n - 1].box[2], word.glyphs[n].box[0]
    if start <= end:
        return None  # two pieces of one broken letter
    gap = (end + start) / 2
    return n if abs(gap - (left[2] + right[0]) / 2) <= x_height else None


def _letter_widths(words) -> tuple[dict[str, float], float, float] | None:
    """The width of each character in x-heights, that of a usual one and the
    gap between two, learned from the page's own words that have one glyph
    for each character read. `words` are (characters read, word, x-height).
    """
    widths: dict[str, list[float]] = defaultdict(list)
    gaps = []
    for read, word, x_height in words:
        boxes = [g.box for g in word.glyphs]
        between = [b[0] - a[2] for a, b in zip(boxes, boxes[1:])]
        if len(read) != len(boxes) or not between or min(between) <= 0:
            continue
        for (c, _), b in zip(read, boxes):
            widths[c].append((b[2] - b[0]) / x_height)
        gaps += [g / x_height for g in between]
    if not gaps:
        return None
    usual = float(np.median([v for vs in widths.values() for v in vs]))
    # a character seen once may have been misread
    return {c: float(np.median(v)) for c, v in widths.items() if len(v) > 1}, usual, float(np.median(gaps))


def _placed(read, word: Word, x_height: float, learned):
    """The characters of a word with boxes that follow from their widths: the
    reader's own boxes can lag a letter behind. None when the widths do not
    add up to the word (a letter misread, left out or read twice).
    """
    if learned is None or not read:
        return None
    widths, usual, gap = learned
    own = [widths.get(c, usual) for c, _ in read]
    total = sum(own) + gap * (len(own) - 1)
    x0, y0, x1, y1 = word.box
    if 2 * abs((x1 - x0) / x_height - total) > usual:
        return None
    scale, x, out = (x1 - x0) / total, float(x0), []
    for (c, _), w in zip(read, own):
        out.append((c, (x, y0, x + w * scale, y1)))
        x += (w + gap) * scale
    return out


def _part_letters(word: Word, left, right, labels: np.ndarray, x_height: float) -> bool:
    """Cut the glyph that holds two touching letters between them, where
    their ink is thin; False when it is no thin joint."""
    from page_segmentation.textlayout import cut_glyph

    lo, hi = (left[0] + left[2]) / 2, (right[0] + right[2]) / 2  # the letters' centres
    for k, g in enumerate(word.glyphs):
        x0, y0, x1, y1 = (int(v) for v in g.box)
        a, b = int(np.ceil(lo)) - x0, int(hi) - x0
        if a <= 0 or b >= x1 - x0 or a >= b:
            continue
        ink = np.isin(labels[y0:y1, x0:x1], [c + 1 for c in g.components]).sum(axis=0)
        # little ink to cut and near to where the letters part: a hollow letter
        # ("ц", "о") is as thin in its middle as the joint
        x = min(range(a, b), key=lambda c: ink[c] + abs(c + x0 - (left[2] + right[0]) / 2))
        if ink[x] >= x_height / 2:
            return False
        if not ink[:x].any() or not ink[x:].any():
            return False
        cut_glyph(word, k, x0 + int(x), labels)
        return True
    return False


def set_breaks(layout: PageLayout, characters, labels: np.ndarray | None = None) -> int:
    """Fill ``Word.breaks`` and ``Word.own_hyphen`` of the text words of
    `layout`; returns the number of breaks.

    A word hyphenated at a printed line end is read together with its other
    half on the next line: patterns applied to half a word go wrong. With
    the page's `labels`, letters that touch at a syllable's end are parted.
    """
    from page_segmentation.reflow import ends_with_hyphen

    if not characters:
        return 0
    boxes = np.array([b for _, b in characters], dtype=np.float64)
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    count = 0

    def read_in(word: Word):
        """The characters read in a word, from left to right."""
        x0, y0, x1, y1 = word.box
        k = np.nonzero((cx > x0) & (cx < x1) & (cy > y0) & (cy < y1))[0]
        return [characters[i] for i in k[np.argsort(cx[k])]]

    learned = _letter_widths((read_in(w), w, ln.x_height) for r in layout.regions if r.is_text
                             for ln in r.lines for w in ln.words)

    def letters(word: Word, x_height: float):
        """The letters read in a word, without the punctuation around them, and
        the number of glyphs before the first one (None unless every character
        has its own glyph)."""
        got = read_in(word)
        got = _placed(got, word, x_height, learned) or got
        skipped = 0 if len(got) == len(word.glyphs) else None
        # punctuation around the word
        while got and not got[0][0].isalpha():
            got.pop(0)
            skipped = skipped + 1 if skipped is not None else None
        while got and not got[-1][0].isalpha():
            got.pop()
        # a speck read as punctuation inside a word ("от,вечал"): only when
        # the letters alone are a known word, else two words were run together
        plain = [g for g in got if g[0].isalpha()]
        if len(plain) < len(got) and "".join(c for c, _ in plain).lower() in _words():
            got, skipped = plain, None
        return (got, skipped) if all(len(c) == 1 for c, _ in got) else ([], None)

    def after_digit(word: Word) -> bool:
        """Does the dash at the end of `word` follow a digit (a range of pages)?"""
        read = [c for c, _ in read_in(word)]
        while read and not read[-1].isalnum():
            read.pop()
        return bool(read) and read[-1].isdigit()

    for r in layout.regions:
        if not r.is_text:
            continue
        halves: tuple | None = None  # (word, letters) hyphenated at the last line's end
        for ln in r.lines:
            cut = ends_with_hyphen(ln)
            for n, w in enumerate(ln.words):
                w.breaks, w.own_hyphen = (), False
                got, skipped = letters(w, ln.x_height)
                if cut and n == len(ln.words) - 1:
                    # (a line of one hyphenated word: three pieces, left alone)
                    halves_next = (w, got, skipped) if n else None
                    w.own_hyphen = after_digit(w)
                    continue
                parts = [(w, got, skipped)]
                if n == 0 and halves is not None:
                    parts.insert(0, halves)
                if not all(p[1] for p in parts):
                    continue
                spelled = ["".join(c for c, _ in p[1]) for p in parts]
                if len(parts) == 2 and is_own_hyphen(*spelled):
                    parts[0][0].own_hyphen = True
                    at = _syllables(spelled[0]) + [len(spelled[0]) + i for i in _syllables(spelled[1])]
                else:
                    at = _syllables("".join(spelled))
                start = 0
                for word, p, skip in parts:
                    if skip is not None:  # a glyph for each letter: count them
                        found = [_counted(word, skip + i - start, p[i - start - 1][1], p[i - start][1], ln.x_height)
                                 for i in at if start < i < start + len(p)]
                        word.breaks = tuple(sorted({g for g in found if g is not None}))
                        count += len(word.breaks)
                        start += len(p)
                        continue
                    if labels is not None and word.glyphs:
                        for i in at:
                            if start < i < start + len(p):
                                pair = p[i - start - 1][1], p[i - start][1]
                                if not _overlapping(*pair) and _gap_at(word, *pair) is None:
                                    _part_letters(word, *pair, labels, ln.x_height)
                    found = (_gap_at(word, p[i - start - 1][1], p[i - start][1])
                             for i in at if start < i < start + len(p)
                             and not _overlapping(p[i - start - 1][1], p[i - start][1]))
                    word.breaks = tuple(sorted({g for g in found if g is not None}))
                    count += len(word.breaks)
                    start += len(p)
            halves = halves_next if cut else None
    return count

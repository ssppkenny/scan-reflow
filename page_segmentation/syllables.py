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

from page_segmentation import tesseract_native
from page_segmentation.languages import DEFAULT, BookLanguage
from page_segmentation.textlayout import PageLayout, Word

__all__ = ["available", "read_characters", "set_breaks"]

TESSERACT_LANGUAGES = DEFAULT.tesseract
_LISTS = Path(__file__).resolve().parent.parent / "models" / "words"  # pixi run get-words
WORDS = {"rus": _LISTS / "ru.txt", "eng": _LISTS / "en.txt"}
# Russian spelling: these are always joined to a word by a hyphen
PARTICLES = frozenset({"то", "либо", "нибудь", "таки", "ка"})
PREFIXES = frozenset({"кое", "кой", "во", "по"})
_CHAR = re.compile(r"x_bboxes (\d+) (\d+) (\d+) (\d+); x_conf [\d.]+'>([^<]*)<")


def available(language: BookLanguage = DEFAULT) -> bool:
    """Are Tesseract and the hyphenation patterns installed?"""
    try:
        import pyphen  # noqa: F401
    except ImportError:
        return False
    return shutil.which("tesseract") is not None or tesseract_native.available(language.tesseract)


def read_characters(gray: np.ndarray, language: BookLanguage = DEFAULT) -> list[tuple[str, tuple[int, int, int, int]]]:
    """The characters of a page with their boxes (empty when reading fails).
    Without the ``tesseract`` program (on the phone) its library is called."""
    if shutil.which("tesseract") is None:
        return _characters(tesseract_native.hocr(gray, language.tesseract))
    ok, png = cv2.imencode(".png", gray)
    if not ok:
        return []
    done = subprocess.run(["tesseract", "stdin", "stdout", "-l", language.tesseract, "--psm", "3",
                           "-c", "hocr_char_boxes=1", "hocr"], input=png.tobytes(), capture_output=True,
                          env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    if done.returncode != 0:
        return []
    return _characters(done.stdout.decode("utf-8", "replace"))


def _characters(hocr: str) -> list[tuple[str, tuple[int, int, int, int]]]:
    return [(html.unescape(m[4]), tuple(int(v) for v in m[:4])) for m in _CHAR.findall(hocr)]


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
    if len(left) == 1:  # "r-отклонение": no printer parts a single letter
        return True
    if left == right and len(left) > 2:  # a doubled word ("синее-синее")
        return True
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


def _syllables(word: str, language: BookLanguage = DEFAULT) -> list[int]:
    """Letter positions where `word` may be broken."""
    if "-" in word:  # each part on its own; not at the hyphen, it would get a second one
        out, start = [], 0
        for part in word.split("-"):
            out += [start + p for p in _syllables(part, language)]
            start += len(part) + 1
        return out
    if any(a.islower() and b.isupper() for a, b in zip(word, word[1:])):
        return []  # two words run together
    name = language.patterns_for(word)
    if name is None:
        return []  # digits, formulas, mixed scripts: never broken
    # (not where the spelling changes at the break, as in Hungarian "asszony")
    return [int(p) for p in _patterns(name).positions(word.lower()) if getattr(p, "data", None) is None]


def _after_hyphens(word: str) -> list[int]:
    """Letter positions right after a hyphen inside `word`, two letters or more on both sides."""
    return [i for i in range(3, len(word) - 1) if word[i - 1] == "-" and word[i - 3:i - 1].isalpha()
            and word[i:i + 2].isalpha()]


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


def _matched(read, word: Word, x_height: float, learned) -> list[int | None] | None:
    """For each place between two letters read, the number of glyphs before it
    (None inside a glyph): letters and glyphs matched by their widths. A
    glyph may hold up to three touching letters ("fi"), a letter be broken in
    two or three. None when some glyph does not fit (a letter misread).
    """
    if learned is None or not read:
        return None
    widths, usual, gap = learned
    own = [widths.get(c, usual) for c, _ in read]
    boxes = [(g.box[0] / x_height, g.box[2] / x_height) for g in word.glyphs]
    n, m = len(own), len(boxes)
    best = np.full((n + 1, m + 1), np.inf)
    back: dict[tuple[int, int], tuple[int, int]] = {}
    best[0, 0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            for a, b in ((1, 1), (2, 1), (3, 1), (1, 2), (1, 3)):
                if a > i or b > j or not np.isfinite(best[i - a, j - b]):
                    continue
                # touching letters have no gap between them
                letters = sum(own[i - a:i])
                ink = max(q[1] for q in boxes[j - b:j]) - boxes[j - b][0]
                off = max(0.0, letters - ink, ink - letters - gap * (a - 1))
                if 2 * off > usual:
                    continue
                cost = best[i - a, j - b] + off + (a + b - 2) * gap
                if cost < best[i, j]:
                    best[i, j], back[i, j] = cost, (i - a, j - b)
    if not np.isfinite(best[n, m]):
        return None
    places: list[int | None] = [None] * (n + 1)
    at = (n, m)
    while at in back:
        places[at[0]] = at[1]
        at = back[at]
    return places


def _fits(read, word: Word, x_height: float, learned) -> bool:
    """Has each glyph the width of its letter? A word can have as many glyphs
    as letters by accident: two touch and another one is broken."""
    if learned is None:
        return True
    widths, usual, _ = learned
    return all(2 * abs((g.box[2] - g.box[0]) / x_height - widths.get(c, usual)) <= usual
               for (c, _), g in zip(read, word.glyphs))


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


def set_breaks(layout: PageLayout, characters, labels: np.ndarray | None = None,
               language: BookLanguage = DEFAULT) -> int:
    """Fill ``Word.breaks`` and ``Word.own_hyphen`` of the text words of
    `layout`; returns the number of breaks.

    A word hyphenated at a printed line end is read together with its other
    half on the next line: patterns applied to half a word go wrong. With
    the page's `labels`, letters that touch at a syllable's end are parted.
    """
    from page_segmentation.reflow import ends_with_hyphen

    if not characters:
        return 0
    words = _words() if language.has_word_list else {}
    boxes = np.array([b for _, b in characters], dtype=np.float64)
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    count = 0

    def read_in(word: Word):
        """The characters read in a word, from left to right."""
        x0, y0, x1, y1 = word.box
        k = np.nonzero((cx > x0) & (cx < x1) & (cy > y0) & (cy < y1))[0]
        return [characters[i] for i in k[np.argsort(cx[k])]]

    matched: dict[int, int | None] = {}  # id of a letter read -> glyphs up to its end
    as_read: dict[int, tuple] = {}  # id of a letter -> its box as the reader gave it
    alive = []  # those letters: an id is only good while its object lives

    learned = _letter_widths((read_in(w), w, ln.x_height) for r in layout.regions if r.is_text
                             for ln in r.lines for w in ln.words)

    def letters(word: Word, x_height: float):
        """The letters read in a word, without the punctuation around them, and
        the number of glyphs before the first one (None unless every character
        has its own glyph)."""
        got = read_in(word)
        counted = len(got) == len(word.glyphs)
        places = None if counted and _fits(got, word, x_height, learned) else _matched(got, word, x_height, learned)
        counted &= places is None
        own = got
        got = _placed(got, word, x_height, learned) or got
        alive.append((own, got))
        as_read.update({id(c): o[1] for c, o in zip(got, own)})
        if places is not None:  # each letter remembers how many glyphs end with it
            alive.append(got[:])
            matched.update({id(c): k for c, k in zip(got, places[1:])})
        skipped = 0 if counted else None
        # punctuation around the word
        while got and not got[0][0].isalpha():
            got.pop(0)
            skipped = skipped + 1 if skipped is not None else None
        while got and not got[-1][0].isalpha():
            got.pop()
        # a speck read as punctuation inside a word ("от,вечал"; not the hyphen
        # of "text-book", which would get a second one): only when
        # the letters alone are a known word, else two words were run together
        plain = [g for g in got if g[0].isalpha()]
        if len(plain) < len(got) and all(c != "-" for c, _ in got) and "".join(c for c, _ in plain).lower() in words:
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
                w.breaks, w.hyphen_breaks, w.own_hyphen = (), (), False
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
                if len(parts) == 2 and is_own_hyphen(*spelled, words):
                    parts[0][0].own_hyphen = True
                    at = _syllables(spelled[0], language) + [len(spelled[0]) + i for i in _syllables(spelled[1], language)]
                else:
                    at = _syllables("".join(spelled), language)
                hyphens = {len(spelled[0]) * k + i for k, s in enumerate(spelled) for i in _after_hyphens(s)}
                at = sorted({*at, *hyphens})
                start = 0
                for word, p, skip in parts:
                    here = [i for i in at if start < i < start + len(p)]

                    def broken_at(found):
                        found = [g if g and g < len(word.glyphs) else None for g in found]
                        word.breaks = tuple(sorted({g for g in found if g is not None}))
                        word.hyphen_breaks = tuple(sorted({g for g, i in zip(found, here)
                                                           if g is not None and i in hyphens}))
                        return len(word.breaks)

                    if skip is not None:  # a glyph for each letter: count them
                        count += broken_at([_counted(word, skip + i - start, p[i - start - 1][1], p[i - start][1],
                                                     ln.x_height) for i in here])
                        start += len(p)
                        continue
                    if p and all(id(c) in matched for c in p):
                        found = [matched[id(p[i - start - 1])] for i in here]
                        if None not in found or labels is None:
                            count += broken_at(found)
                            start += len(p)
                            continue
                    if labels is not None and word.glyphs:
                        for i in here:
                            pair = p[i - start - 1][1], p[i - start][1]
                            if not _overlapping(*pair) and _gap_at(word, *pair) is None:
                                _part_letters(word, *pair, labels, ln.x_height)

                    def gap_at(i):
                        """The glyphs before the gap between letters i - 1 and i of the word."""
                        a, b = p[i - 1][1], p[i][1]
                        k = None if _overlapping(a, b) else _gap_at(word, a, b)
                        if k is None:
                            return None
                        # a letter the reader saw as one whole glyph is that glyph
                        for j, g in seen:
                            if (k > g - (j - i > 0)) if i <= j else k <= g:
                                return None
                        return k

                    seen = [(j, g) for j, c in enumerate(p) for g, q in enumerate(word.glyphs)
                            if max(abs(as_read[id(c)][0] - q.box[0]), abs(as_read[id(c)][2] - q.box[2])) <= 1]
                    count += broken_at([gap_at(i - start) for i in here])
                    start += len(p)
            halves = halves_next if cut else None
    return count

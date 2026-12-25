"""Books in other languages: which patterns a word gets, and fetching the reading data."""

import hashlib
from dataclasses import replace

import pytest

from page_segmentation import languages as L


def test_words_are_broken_by_the_rules_of_the_books_language():
    pytest.importorskip("pyphen")
    from page_segmentation.syllables import _syllables

    def broken(word, code=None):
        at = [0, *_syllables(word, L.book_language(code)), len(word)]
        return "-".join(word[a:b] for a, b in zip(at, at[1:]))

    assert broken("größenordnung", "deu") == "grö-ßen-ord-nung"
    assert broken("größenordnung") == "größenordnung"  # not a word of the default languages
    assert broken("équivalence", "fra").replace("-", "") == "équivalence" and "-" in broken("équivalence", "fra")
    assert "-" in broken("рівняння", "ukr") and "-" in broken("θεώρημα", "ell")
    assert "-" in broken("theorem", "ell")  # Latin words between Greek ones
    assert broken("x2y", "deu") == "x2y"


def test_russian_and_english_books_are_read_as_before():
    for code in (None, "rus", "eng", "nonsense"):
        assert L.book_language(code) is L.DEFAULT
    assert L.DEFAULT.tesseract == "rus+eng" and L.DEFAULT.has_word_list
    assert not L.book_language("deu").has_word_list


def test_all_patterns_exist():
    pyphen = pytest.importorskip("pyphen")
    assert all(language.patterns in pyphen.LANGUAGES for language in L.LANGUAGES.values())


def test_fetching_keeps_only_whole_files(tmp_path):
    there, here = tmp_path / "there", tmp_path / "here"
    there.mkdir(), here.mkdir()
    (there / "deu.traineddata").write_bytes(b"data" * 50000)
    source = there.as_uri() + "/{code}.traineddata"
    whole = replace(L.LANGUAGES["deu"], size=200000, sha256=hashlib.sha256(b"data" * 50000).hexdigest())
    seen = []
    assert [m.code for m in L.missing(L.book_language("deu"), here)] == ["deu"]
    assert L.fetch(whole, here, seen.append, source).read_bytes() == b"data" * 50000
    assert seen[-1] == 1.0 and L.missing(L.book_language("deu"), here) == []
    with pytest.raises(OSError):
        L.fetch(replace(L.LANGUAGES["deu"], code="deu"), here / "..", None, source)
    assert not (tmp_path / "deu.traineddata").exists() and not list(tmp_path.glob("*.part"))

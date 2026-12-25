"""The app's library: adding, listing and removing books."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "android", "app"))
from library import Library, Shelf  # noqa: E402

from test_pdf_native import _pdf, native  # noqa: E402, F401


@pytest.fixture
def library(native, tmp_path):  # noqa: F811
    folder = tmp_path / "data"
    folder.mkdir()
    return Library(str(folder), Shelf(str(folder)))


def test_add_list_and_remove(library, tmp_path):
    source = _pdf(tmp_path / "My_book.pdf")
    path = library.add(str(source))
    assert source.exists() and library.holds(path) and not library.holds(str(source))
    library.add(str(source))  # the same again
    (book,) = library.books()
    assert (book.title, book.page, book.pages) == ("My book", 0, 1)
    assert library.cover(path).startswith(b"\x89PNG")
    library.shelf.note(path, page=7)
    library.shelf.set_last(path)
    library.remove(path)
    assert library.books() == [] and library.shelf.last() == "" and source.exists()
    assert os.listdir(os.path.join(os.path.dirname(os.path.dirname(path)), "covers")) == []
    assert library.shelf.book(library.add(str(source)))["page"] == 7  # remembered
    with pytest.raises(ValueError):
        library.remove(str(source))
    assert source.exists()


def test_only_books_are_added(library, tmp_path):
    text = tmp_path / "notes.pdf"
    text.write_text("hello")
    with pytest.raises(ValueError):
        library.add(str(text), move=True)
    assert text.exists() and library.books() == []


def test_two_books_of_one_name(library, tmp_path):
    (tmp_path / "b").mkdir()
    one, two = _pdf(tmp_path / "a.pdf"), _pdf(tmp_path / "b" / "a.pdf", size=(3600, 4800))
    assert library.add(str(one)) != library.add(str(two))
    assert [b.title for b in library.books()] == ["a (2)", "a"]  # the last one first


def test_books_from_before_the_library_are_brought_in(library, tmp_path):
    cache = tmp_path / "cache" / "file_picker"
    books = []
    for n, name in enumerate(("last.pdf", "read.pdf", "unknown.pdf")):
        (cache / str(n)).mkdir(parents=True)
        books.append(_pdf(cache / str(n) / name))
    for b in books[:2]:
        library.shelf.note(str(b), page=3)
    path = library.adopt(str(books[0]))
    assert library.holds(path) and library.shelf.book(path)["page"] == 3
    assert {b.title for b in library.books()} == {"last", "read"}
    assert [b.exists() for b in books] == [False, False, True]
    assert library.adopt(path) == path and library.adopt("") == ""

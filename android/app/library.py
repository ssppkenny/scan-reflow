"""The app's books: its own copies of the files, their covers, and what is
remembered of each (page, place, language, text size). No user interface."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from dataclasses import dataclass

COVER = 240  # pixels, the width of a cover


@dataclass(frozen=True)
class Book:
    path: str
    title: str
    page: int  # zero-based
    pages: int  # 0 if not known


class Shelf:
    """What is remembered of the books, in one file."""

    def __init__(self, folder: str):
        self._file = os.path.join(folder, "books.json")
        self._lock = threading.Lock()
        try:
            with open(self._file, encoding="utf-8") as f:
                self._all = json.load(f)
        except (OSError, ValueError):
            self._all = {"last": "", "books": {}}

    @staticmethod
    def key(path: str) -> str:
        """Name and size: the same book is known again wherever it lies."""
        return f"{os.path.basename(path)} {os.path.getsize(path)}"

    def book(self, path: str) -> dict:
        return self._all["books"].get(self.key(path), {})

    def note(self, path: str, **what) -> None:
        with self._lock:
            self._all["books"].setdefault(self.key(path), {}).update(what)
            self._write()

    def set_last(self, path: str) -> None:
        """The book to continue with at the next start ("" for the library)."""
        with self._lock:
            self._all["last"] = path
            self._write()

    def last(self) -> str:
        path = self._all["last"]
        return path if path and os.path.exists(path) else ""

    def _write(self) -> None:
        with open(self._file + ".new", "w", encoding="utf-8") as f:
            json.dump(self._all, f, ensure_ascii=False)
        os.replace(self._file + ".new", self._file)


class Library:
    def __init__(self, folder: str, shelf: Shelf):
        self.shelf = shelf
        self._books, self._covers = os.path.join(folder, "books"), os.path.join(folder, "covers")
        os.makedirs(self._books, exist_ok=True)
        os.makedirs(self._covers, exist_ok=True)

    def holds(self, path: str) -> bool:
        return os.path.dirname(os.path.abspath(path)) == os.path.abspath(self._books)

    def books(self) -> list[Book]:
        """The last one read or added comes first."""
        found = []
        for name in os.listdir(self._books):
            path = os.path.join(self._books, name)
            if name.endswith(".part"):  # an unfinished copy
                continue
            known = self.shelf.book(path)
            title = os.path.splitext(name)[0].replace("_", " ").strip()
            found.append((-known.get("read", 0), title.lower(),
                          Book(path, title, known.get("page", 0), known.get("pages", 0))))
        return [b for _, _, b in sorted(found, key=lambda x: x[:2])]

    def add(self, source: str, move: bool = False) -> str:
        """Copy (or `move`) a DjVu or PDF file into the library and return its
        path there; ValueError if it is no book that can be opened."""
        from page_segmentation.documents import open_document

        document = open_document(source)
        pages = len(document)
        document.close()
        if not pages:
            raise ValueError(f"{os.path.basename(source)} has no pages")
        stem, ending = os.path.splitext(os.path.basename(source))
        target, n = os.path.join(self._books, stem + ending), 1
        while os.path.exists(target) and os.path.getsize(target) != os.path.getsize(source):
            n += 1  # another book of this name
            target = os.path.join(self._books, f"{stem} ({n}){ending}")
        if not os.path.exists(target):
            try:
                shutil.copyfile(source, target + ".part")
                os.replace(target + ".part", target)
            finally:
                if os.path.exists(target + ".part"):
                    os.remove(target + ".part")
        if move:
            os.remove(source)
        self.shelf.note(target, pages=pages, read=time.time())
        return target

    def _cover_file(self, path: str) -> str:
        return os.path.join(self._covers, f"{self.shelf.key(path)} {self.shelf.book(path).get('turns', 0)}.png")

    def cover(self, path: str) -> bytes | None:
        """A small picture of the first page (made once), None if it cannot be drawn."""
        file = self._cover_file(path)
        try:
            if not os.path.exists(file):
                import cv2
                import numpy as np
                from page_segmentation.documents import open_document

                document = open_document(path)
                image = np.ascontiguousarray(np.rot90(document.render(0), self.shelf.book(path).get("turns", 0)))
                document.close()
                k = COVER / image.shape[1]
                small = cv2.resize(image, (COVER, max(1, round(image.shape[0] * k))), interpolation=cv2.INTER_AREA)
                with open(file, "wb") as f:
                    f.write(cv2.imencode(".png", small)[1].tobytes())
            with open(file, "rb") as f:
                return f.read()
        except (OSError, ValueError, IndexError):
            return None

    def remove(self, path: str) -> None:
        """Delete the library's copy and its covers. What was remembered of the
        book is kept, for the case that it is added again."""
        if not self.holds(path):
            raise ValueError(f"{path} is not in the library")
        start = self.shelf.key(path) + " "
        for name in os.listdir(self._covers):
            if name.startswith(start):
                os.remove(os.path.join(self._covers, name))
        if self.shelf.last() == path:
            self.shelf.set_last("")
        os.remove(path)

    def adopt(self, path: str) -> str:
        """Bring in the book `path` that was read before there was a library
        (and the others chosen like it, from the picker's temporary folder)."""
        chosen = os.sep + "file_picker" + os.sep
        if not path or self.holds(path):
            return path
        if chosen not in path:
            return self.add(path)
        for folder, _, names in os.walk(path[:path.index(chosen) + len(chosen)]):
            for name in names:
                other = os.path.join(folder, name)
                if other != path and self.shelf.book(other):
                    try:
                        self.add(other, move=True)
                    except (OSError, ValueError):
                        pass
        return self.add(path, move=True)

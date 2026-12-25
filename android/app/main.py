"""Scan Reflow on the phone, technical trial: open a DjVu or PDF book and read it
page by page, reflowed to the screen, with the time each step took."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback

import flet as ft

HERE = os.path.dirname(os.path.abspath(__file__))
# books copied here with adb are listed at the start
PACKAGE = "io.github.ssppkenny.scan_reflow"
BOOKS = [os.environ.get("SCAN_REFLOW_BOOKS", ""), f"/storage/emulated/0/Android/data/{PACKAGE}/files"]
STRIP = 1600  # a reflowed page is shown in strips of at most this many pixels


def strips(image, limit: int = STRIP):
    """Cut a tall page image between rows of text."""
    import numpy as np

    blank = (image < 160).sum(axis=1) == 0
    y, n = 0, len(image)
    while y < n:
        e = min(n, y + limit)
        if e < n:
            free = np.nonzero(blank[y + limit // 2:e])[0]
            if len(free):
                e = y + limit // 2 + int(free[-1]) + 1
        yield image[y:e]
        y = e


WORDS = 5  # the text size a book starts with: about as many words in a row
FEWEST = 8  # the largest text: a row is this many x-heights wide, about as many letters


class Reader:
    """Book, page cache and timings; no user interface."""

    def __init__(self):
        t = time.perf_counter()
        from page_segmentation.book import BookSession
        from page_segmentation import languages, tesseract_native
        from page_segmentation.documents import open_document

        self.languages = languages
        self.data = os.path.join(DATA, "tessdata")  # downloaded languages are added here
        tesseract_native.use_data_folder(self.data)
        self._session_class, self._open_document = BookSession, open_document
        self.detector = BookSession.default_detector()
        self.start_seconds = time.perf_counter() - t
        self.session = None
        self.lock = threading.Lock()

    def open(self, path: str, known: dict) -> tuple[float, int]:
        """Open a book; `known`: what the shelf remembers of it. Returns the
        seconds taken and the book's orientation."""
        language = self.languages.book_language(known.get("language"))
        if self.languages.missing(language, self.data):
            language = self.languages.DEFAULT
        with self.lock:
            t = time.perf_counter()
            self.session = self._session_class(self._open_document(path), self.detector, cache_pages=8,
                                               syllables=True, language=language, quarter_turns=known.get("turns"))
            turns = self.session.quarter_turns
            return time.perf_counter() - t, turns

    def set_language(self, code: str, progress) -> None:
        """Read the book in another language; its data is fetched if needed."""
        language = self.languages.book_language(code)
        for part in self.languages.missing(language, self.data):
            self.languages.fetch(part, self.data, lambda done, name=part.name: progress(name, done))
        with self.lock:
            self.session.set_language(language)

    def usual_columns(self) -> float:
        """The `columns` a book starts with, from the words on its sample pages."""
        with self.lock:
            return self.session.width_for_words(WORDS) or 0.5

    def page(self, i: int, columns: float) -> tuple[list[bytes], dict, float]:
        """PNG strips of page `i`, the timings, and the least useful `columns`:
        the screen's width as part of the page's."""
        import cv2
        import numpy as np

        with self.lock:
            s, times = self.session, {}
            t = time.perf_counter()
            s.page(i)
            times["decode"] = time.perf_counter() - t
            t = time.perf_counter()
            a = s.segment(i)
            times["analyse"] = time.perf_counter() - t
            t = time.perf_counter()
            s._find_syllables(a)
            times["letters"] = time.perf_counter() - t
            t = time.perf_counter()
            wide = a.image.shape[1]
            sizes = [ln.x_height for r in a.layout.regions for ln in r.lines for _ in ln.words]
            least = min(1.0, FEWEST * float(np.median(sizes)) / wide) if sizes else 0.25
            image = s.reflow(a, max(1, int(wide * max(columns, least))), 1.0)[1]
            times["reflow"] = time.perf_counter() - t
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        t = time.perf_counter()
        out = [cv2.imencode(".png", p)[1].tobytes() for p in strips(image)]
        times["png"] = time.perf_counter() - t
        return out, times, least


DATA = os.environ.get("FLET_APP_STORAGE_DATA", HERE)  # kept when the app is updated


class Shelf:
    """What is remembered of the books read: page, language, orientation."""

    def __init__(self, folder: str = DATA):
        self._file = os.path.join(folder, "books.json")
        try:
            with open(self._file, encoding="utf-8") as f:
                self._all = json.load(f)
        except (OSError, ValueError):
            self._all = {"last": "", "books": {}}

    @staticmethod
    def _key(path: str) -> str:
        """Name and size: a chosen file is copied to a new place each time."""
        return f"{os.path.basename(path)} {os.path.getsize(path)}"

    def book(self, path: str) -> dict:
        return self._all["books"].get(self._key(path), {})

    def note(self, path: str, **what) -> None:
        self._all["last"] = path
        self._all["books"].setdefault(self._key(path), {}).update(what)
        with open(self._file + ".new", "w", encoding="utf-8") as f:
            json.dump(self._all, f, ensure_ascii=False)
        os.replace(self._file + ".new", self._file)

    def last(self) -> str:
        path = self._all["last"]
        return path if path and os.path.exists(path) else ""


def log(message: str) -> None:
    print("SCANREFLOW", message, flush=True)
    for folder in BOOKS:
        if folder and os.path.isdir(folder):
            try:
                with open(os.path.join(folder, "log.txt"), "a", encoding="utf-8") as f:
                    f.write(message + "\n")
            except OSError:
                pass


def main(page: ft.Page):
    page.title = "Scan Reflow"
    page.padding = 0
    page.bgcolor = ft.Colors.WHITE
    page.theme_mode = ft.ThemeMode.LIGHT

    state = {"reader": None, "index": 0, "columns": 0.5, "least": 0.0, "ticket": 0, "path": ""}
    shelf = Shelf()
    text = ft.ListView(expand=True, spacing=0, padding=0)
    info = ft.Text("Starting…", size=11, color=ft.Colors.GREY_700)
    label = ft.Text("–", size=16)
    busy = ft.ProgressRing(width=16, height=16, visible=True)
    picker = ft.FilePicker()
    page.services.append(picker)

    def say(message: str, working: bool = False):
        info.value, busy.visible = message, working
        page.update()

    def guarded(work):
        def run():
            try:
                work()
            except Exception:  # noqa: BLE001 - a trial: show and log every error
                log(traceback.format_exc())
                say(traceback.format_exc()[-300:])
        return run

    def show(i: int):
        reader = state["reader"]
        if reader is None or reader.session is None:
            return
        n = reader.session.page_count
        state["index"] = i = max(0, min(n - 1, i))
        state["ticket"] += 1
        ticket = state["ticket"]
        label.value = f"{i + 1} / {n}"
        say("Reading the page…", True)

        def work():
            t = time.perf_counter()
            images, times, state["least"] = reader.page(i, state["columns"])
            total = time.perf_counter() - t
            if ticket != state["ticket"]:
                return  # the reader has turned on
            text.controls = [ft.Image(src=b, width=page.width, fit=ft.BoxFit.FIT_WIDTH, gapless_playback=True)
                             for b in images]
            line = f"page {i + 1}: {total:.2f} s (" + ", ".join(f"{k} {v:.2f}" for k, v in times.items()) + ")"
            log(line)
            say(line)
            page.run_task(text.scroll_to, offset=0, duration=0)
            shelf.note(state["path"], page=i)
            for k in (i + 1, i + 2):  # the next pages are ready when asked for
                if k < n and ticket == state["ticket"]:
                    t = time.perf_counter()
                    _, times, _ = reader.page(k, state["columns"])
                    log(f"ahead, page {k + 1}: {time.perf_counter() - t:.2f} s ("
                        + ", ".join(f"{name} {v:.2f}" for name, v in times.items()) + ")")

        page.run_thread(guarded(work))

    def open_book(path: str):
        state["path"] = path
        say(f"Opening {os.path.basename(path)}…", True)

        def work():
            known = shelf.book(path)
            try:
                seconds, turns = state["reader"].open(path, known)
            except ValueError as exc:  # another kind of file, a password
                log(f"not opened: {exc}")
                say(f"This book cannot be opened: {exc}")
                return
            shelf.note(path, turns=turns)
            log(f"opened {os.path.basename(path)} in {seconds:.2f} s")
            if "columns" not in known:
                say("Finding the text size for this book…", True)
                t = time.perf_counter()
                known = {**known, "columns": state["reader"].usual_columns()}
                shelf.note(path, columns=known["columns"])
                log(f"text size: row = {known['columns']:.2f} of the page, {time.perf_counter() - t:.2f} s")
            state["columns"] = known["columns"]
            show(known.get("page", 0))

        page.run_thread(guarded(work))

    async def on_open(_e):
        files = await picker.pick_files(dialog_title="Open a DjVu or PDF book")
        if files and files[0].path:
            open_book(files[0].path)

    def on_language(_e):
        reader = state["reader"]
        if reader is None or reader.session is None:
            say("Open a book first, then choose its language.")
            return
        names, now = reader.languages, reader.session.language.code

        def choose(code: str):
            page.pop_dialog()
            path = state["path"]

            def work():
                def progress(name, done):
                    percent = int(done * 100)
                    if percent != state.get("percent"):
                        state["percent"] = percent
                        say(f"Downloading {name}: {percent} %", True)

                try:
                    reader.set_language(code, progress)
                except OSError as exc:
                    log(f"language {code}: {exc}")
                    say("The language could not be downloaded. Is the phone online?")
                    return
                log(f"language {code}")
                shelf.note(path, language=code)
                show(state["index"])

            page.run_thread(guarded(work))

        def tile(code: str, name: str, note: str):
            return ft.ListTile(title=name, subtitle=note, dense=True, on_click=lambda _e: choose(code),
                               trailing=ft.Icon(ft.Icons.CHECK) if code == now else None)

        others = sorted((x for x in names.LANGUAGES.values() if x.code not in names.BUNDLED), key=lambda x: x.name)
        tiles = [tile(names.DEFAULT.code, "Русский + English", "in the app")]
        for x in others:
            here = not names.missing(names.book_language(x.code), reader.data)
            tiles.append(tile(x.code, x.name, "downloaded" if here else f"download, {x.size / 1e6:.1f} MB"))
        page.show_dialog(ft.AlertDialog(title="Language of this book", content=ft.Container(
            width=320, height=480, content=ft.ListView(tiles, spacing=0))))

    def zoom(factor: float):
        before = state["columns"]
        # (a page of larger letters may have been shown less enlarged than asked for)
        state["columns"] = min(1.0, max(state["least"], max(before, state["least"]) / factor))
        if state["columns"] == before:
            say("The text cannot get larger." if factor > 1 else "The text cannot get smaller.")
            return
        if state["path"]:
            shelf.note(state["path"], columns=state["columns"])
        show(state["index"])

    page.add(ft.SafeArea(expand=True, content=ft.Column(expand=True, spacing=0, controls=[
        ft.Container(text, expand=True, bgcolor=ft.Colors.WHITE),
        ft.Row([busy, ft.Container(info, expand=True)], height=30),
        ft.Row(alignment=ft.MainAxisAlignment.SPACE_BETWEEN, controls=[
            ft.IconButton(ft.Icons.FOLDER_OPEN, on_click=on_open),
            ft.IconButton(ft.Icons.TRANSLATE, on_click=on_language),
            ft.IconButton(ft.Icons.TEXT_DECREASE, on_click=lambda _e: zoom(1 / 1.15)),
            ft.IconButton(ft.Icons.TEXT_INCREASE, on_click=lambda _e: zoom(1.15)),
            label,
            ft.IconButton(ft.Icons.CHEVRON_LEFT, icon_size=36, on_click=lambda _e: show(state["index"] - 1)),
            ft.IconButton(ft.Icons.CHEVRON_RIGHT, icon_size=36, on_click=lambda _e: show(state["index"] + 1)),
        ]),
    ])))

    def start():
        reader = state["reader"] = Reader()
        log(f"started in {reader.start_seconds:.2f} s, layout model: {reader.detector is not None}")
        books = sorted(os.path.join(d, f) for d in BOOKS if d and os.path.isdir(d)
                       for f in os.listdir(d) if f.lower().endswith((".djvu", ".djv", ".pdf")))
        path = shelf.last() or (books[0] if books else "")
        if path:
            open_book(path)
        else:
            say("Open a DjVu or PDF book with the folder button.")

    page.run_thread(guarded(start))


if __name__ == "__main__":
    ft.run(main)

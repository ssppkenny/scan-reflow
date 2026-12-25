"""Scan Reflow on the phone, technical trial: open a DjVu or PDF book and read it
screen by screen, reflowed to its width. A tap on the right or left turns the
screen, so does a swipe; a tap in the middle shows the menu."""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass

import flet as ft

HERE = os.path.dirname(os.path.abspath(__file__))
# books copied here with adb are listed at the start
PACKAGE = "io.github.ssppkenny.scan_reflow"
BOOKS = [os.environ.get("SCAN_REFLOW_BOOKS", ""), f"/storage/emulated/0/Android/data/{PACKAGE}/files"]
WORDS = 5  # the text size a book starts with: about as many words in a row
BACK, FORWARD = 0.25, 0.55  # a tap left of the first turns back, right of the second on; between: the menu
FEWEST = 8  # the largest text: a row is this many x-heights wide, about as many letters


@dataclass
class Page:
    screens: list  # page_segmentation.screens.Screen
    images: list[bytes]  # a PNG of each
    least: float  # the smallest useful `columns` on this page
    spent: str  # the time each step took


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
        self._ready: OrderedDict = OrderedDict()  # pages cut into screens, the last ones used

    def open(self, path: str, known: dict) -> tuple[float, int]:
        """Open a book; `known`: what the shelf remembers of it. Returns the
        seconds taken and the book's orientation."""
        language = self.languages.book_language(known.get("language"))
        if self.languages.missing(language, self.data):
            language = self.languages.DEFAULT
        with self.lock:
            t = time.perf_counter()
            self._ready.clear()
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
            self._ready.clear()
            self.session.set_language(language)

    def usual_columns(self) -> float:
        """The `columns` a book starts with, from the words on its sample pages."""
        with self.lock:
            return self.session.width_for_words(WORDS) or 0.5

    def page(self, i: int, columns: float, shape: float) -> Page:
        """Page `i` cut into screens; `columns`: the screen's width as part of
        the page's, `shape`: its height divided by its width."""
        key = (i, columns, round(shape, 3))
        page = self._ready.get(key)  # (without waiting for a page being prepared)
        if page is not None:
            return page
        with self.lock:
            page = self._ready.get(key)
            if page is None:
                page = self._ready[key] = self._page(i, columns, shape)
                while len(self._ready) > 8:
                    self._ready.popitem(last=False)
            return page

    def _page(self, i: int, columns: float, shape: float) -> Page:
        import cv2
        import numpy as np

        from page_segmentation.screens import cut_screens, screen_image

        s, times = self.session, {}
        t = start = time.perf_counter()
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
        width = max(1, int(wide * max(columns, least)))
        result, image = s.reflow(a, width, 1.0)
        times["reflow"] = time.perf_counter() - t
        t = time.perf_counter()
        height = max(1, round(width * shape))
        screens = cut_screens(result, height)
        images = [cv2.imencode(".png", screen_image(image, x, height))[1].tobytes() for x in screens]
        if not images:  # an empty page is a screen too
            images = [cv2.imencode(".png", np.full((height, width), 255, np.uint8))[1].tobytes()]
        times["screens"] = time.perf_counter() - t
        spent = f"{time.perf_counter() - start:.2f} s (" + ", ".join(f"{k} {v:.2f}" for k, v in times.items()) + ")"
        return Page(screens, images, least, spent)


# a white pixel, before the first page
EMPTY = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGP4DwABAQEAsTj2FAAAAABJRU5ErkJggg==")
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

    state = {"reader": None, "path": "", "index": 0, "columns": 0.5, "ticket": 0,
             "page": None, "screen": 0,  # the page on show, None while one is being read
             "place": None,  # where the present screen begins: region, line, word
             "size": None}
    sized = threading.Event()  # the reading area's size is known
    shelf = Shelf()
    sheet = ft.Image(src=EMPTY, expand=True, fit=ft.BoxFit.CONTAIN, gapless_playback=True)
    footer = ft.Text("Starting…", size=11, color=ft.Colors.GREY_700, expand=True, max_lines=2)
    busy = ft.ProgressRing(width=12, height=12, stroke_width=2, visible=True)
    title = ft.Text("", size=13, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS)
    details = ft.Text("", size=10, color=ft.Colors.GREY_600)
    where = ft.Text("–", size=14)
    slider = ft.Slider(min=1, max=2, value=1, expand=True)
    picker = ft.FilePicker()
    page.services.append(picker)

    def say(message: str, working: bool = False):
        footer.value, busy.visible = message, working
        page.update()

    def guarded(work):
        def run():
            try:
                work()
            except Exception:  # noqa: BLE001 - a trial: show and log every error
                log(traceback.format_exc())
                say(traceback.format_exc()[-300:])
        return run

    def put(k: int):
        """Show screen `k` of the present page."""
        now = state["page"]
        state["screen"] = k = max(0, min(len(now.images) - 1, k))
        sheet.src = now.images[k]
        n = state["reader"].session.page_count
        slider.max, slider.value = max(2, n), state["index"] + 1
        where.value = f"{state['index'] + 1} / {n}"
        details.value = now.spent
        part = f" · {k + 1} of {len(now.images)}" if len(now.images) > 1 else ""
        say(f"page {state['index'] + 1} / {n}{part}")
        state["place"] = now.screens[k].place if now.screens else None
        shelf.note(state["path"], page=state["index"], place=state["place"])

    def show(i: int, at="first"):
        """Turn to page `i`: its "first" or "last" screen, or the one with a place."""
        reader = state["reader"]
        if reader is None or reader.session is None:
            return
        n = reader.session.page_count
        state["index"] = i = max(0, min(n - 1, i))
        state["ticket"] += 1
        ticket, state["page"] = state["ticket"], None
        state["place"] = None if isinstance(at, str) else at
        say(f"Reading page {i + 1}…", True)

        def work():
            from page_segmentation.screens import screen_with

            sized.wait(5)
            wide, high = state["size"] or (page.width, page.height)
            columns, shape = state["columns"], high / wide
            t = time.perf_counter()
            ready = reader.page(i, columns, shape)
            if ticket != state["ticket"]:
                return  # the reader has turned on
            log(f"page {i + 1}: shown after {time.perf_counter() - t:.2f} s, made in {ready.spent}")
            state["page"] = ready
            put({"first": 0, "last": len(ready.images) - 1}[at] if isinstance(at, str)
                else screen_with(ready.screens, at))
            for k in (i + 1, i + 2, i - 1):  # the next pages are ready when asked for
                if 0 <= k < n and ticket == state["ticket"]:
                    log(f"ahead, page {k + 1}: {reader.page(k, columns, shape).spent}")

        page.run_thread(guarded(work))

    def show_again():
        """The present place, after a change of size, language or shape."""
        show(state["index"], state["place"] or "first")

    def turn(step: int):
        """The next screen or the one before, across pages."""
        now = state["page"]
        if now is None:
            return  # a page is being read
        k = state["screen"] + step
        if 0 <= k < len(now.images):
            put(k)
        elif 0 <= state["index"] + step < state["reader"].session.page_count:
            show(state["index"] + step, "first" if step > 0 else "last")
        else:
            say("This is the end of the book." if step > 0 else "This is the beginning of the book.")

    def menu(on: bool):
        bar.visible = on
        page.update()

    def on_tap(e):
        if bar.visible:
            menu(False)
            return
        x = e.local_position.x / (state["size"] or (page.width, 0))[0]
        if x < BACK:
            turn(-1)
        elif x > FORWARD:
            turn(1)
        else:
            menu(True)

    def on_swipe(e):
        if e.primary_velocity:
            menu(False)
            turn(1 if e.primary_velocity < 0 else -1)

    def on_size(e):
        size = (e.width, e.height)
        if min(size) <= 0 or size == state["size"]:
            return
        first, state["size"] = state["size"] is None, size
        sized.set()
        if not first and state["reader"] and state["reader"].session:  # the phone was turned
            show_again()

    def on_slide(_e):
        where.value = f"{round(slider.value)} / {state['reader'].session.page_count}" if state["path"] else "–"
        page.update()

    def on_slid(_e):
        show(round(slider.value) - 1)

    def open_book(path: str):
        state["path"], title.value = path, os.path.basename(path)
        menu(False)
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
            show(known.get("page", 0), known.get("place") or "first")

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
                show_again()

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
        now = state["page"]
        if now is None:
            return
        before = state["columns"]
        # (a page of larger letters may have been shown less enlarged than asked for)
        state["columns"] = min(1.0, max(now.least, max(before, now.least) / factor))
        if state["columns"] == before:
            say("The text cannot get larger." if factor > 1 else "The text cannot get smaller.")
            return
        shelf.note(state["path"], columns=state["columns"])
        show_again()

    slider.on_change, slider.on_change_end = on_slide, on_slid
    bar = ft.Container(visible=False, bottom=0, left=0, right=0, padding=8, bgcolor=ft.Colors.GREY_100, content=ft.Column(
        tight=True, spacing=0, controls=[
            title, details,
            ft.Row([slider, where]),
            ft.Row(alignment=ft.MainAxisAlignment.SPACE_BETWEEN, controls=[
                ft.IconButton(ft.Icons.FOLDER_OPEN, icon_size=28, on_click=on_open),
                ft.IconButton(ft.Icons.TRANSLATE, icon_size=28, on_click=on_language),
                ft.IconButton(ft.Icons.TEXT_DECREASE, icon_size=28, on_click=lambda _e: zoom(1 / 1.15)),
                ft.IconButton(ft.Icons.TEXT_INCREASE, icon_size=28, on_click=lambda _e: zoom(1.15)),
            ]),
        ]))
    page.add(ft.SafeArea(expand=True, content=ft.Column(expand=True, spacing=0, controls=[
        ft.Stack(expand=True, controls=[
            ft.GestureDetector(left=0, right=0, top=0, bottom=0, on_tap_up=on_tap, on_horizontal_drag_end=on_swipe,
                               content=ft.Container(sheet, bgcolor=ft.Colors.WHITE, on_size_change=on_size)),
            bar]),
        ft.Container(ft.Row([footer, busy]), height=20, padding=ft.Padding.symmetric(horizontal=8)),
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
            menu(True)
            say("Open a DjVu or PDF book with the folder button.")

    page.run_thread(guarded(start))


if __name__ == "__main__":
    ft.run(main)

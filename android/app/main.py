"""Scan Reflow on the phone, technical trial: open a DjVu or PDF book and read it
screen by screen, reflowed to its width. A tap on the right or left turns the
screen, so does a swipe; a tap in the middle shows the menu."""

from __future__ import annotations

import base64
import os
import sys
import threading
import time
import tomllib
import traceback
from collections import OrderedDict
from dataclasses import dataclass

import flet as ft
from library import Book, Library, Shelf

HERE = os.path.dirname(os.path.abspath(__file__))
# the log is also written here, for a phone without adb's log
PACKAGE = "io.github.ssppkenny.scan_reflow"
LOGS = [os.environ.get("SCAN_REFLOW_BOOKS", ""), f"/storage/emulated/0/Android/data/{PACKAGE}/files"]
LARGEST = 3000  # pixels, the longer side of a page shown as printed
WORDS = 5  # the text size a book starts with: about as many words in a row
BACK, FORWARD = 0.25, 0.55  # a tap left of the first turns back, right of the second on; between: the menu
FEWEST = 8  # the largest text: a row is this many x-heights wide, about as many letters


@dataclass
class Page:
    screens: list  # page_segmentation.screens.Screen; none for a page shown as printed
    images: list[bytes]  # a PNG of each
    least: float  # the smallest useful `columns` on this page
    spent: str  # the time each step took
    original: bool = False  # shown as printed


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
        self.usual = None  # what a page of running text has in this book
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

    def set_usual(self, known: list | None) -> list:
        """Take or find out what a usual page of the book has: words, letter size."""
        from page_segmentation.display import Usual

        with self.lock:
            if known is None:
                found = self.session.usual_page()
                known = [found.words, found.x_height] if found else []
            self.usual = Usual(*known) if known else None
            return known

    def usual_columns(self) -> float:
        """The `columns` a book starts with, from the words on its sample pages."""
        with self.lock:
            return self.session.width_for_words(WORDS) or 0.5

    def page(self, i: int, columns: float, shape: float, view: str) -> Page:
        """Page `i` cut into screens; `columns`: the screen's width as part of
        the page's, `shape`: its height divided by its width. `view`:
        "original" (as printed), "reflow", or "auto": covers, title pages and
        the like as printed, the others reflowed."""
        key = (i, view) if view == "original" else (i, view, columns, round(shape, 3))
        page = self._ready.get(key)  # (without waiting for a page being prepared)
        if page is not None:
            return page
        with self.lock:
            page = self._ready.get(key)
            if page is None:
                page = self._ready[key] = self._page(i, columns, shape, view)
                while len(self._ready) > 8:
                    self._ready.popitem(last=False)
            return page

    def _original(self, i: int, spent: str) -> Page:
        import cv2
        import numpy as np

        image = np.ascontiguousarray(np.rot90(self.session.page(i), self.session.quarter_turns))
        k = LARGEST / max(image.shape)
        if k < 1:
            image = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        return Page([], [cv2.imencode(".jpg", image)[1].tobytes()], 0.0, spent, original=True)

    def _page(self, i: int, columns: float, shape: float, view: str) -> Page:
        import cv2
        import numpy as np

        from page_segmentation.display import is_display
        from page_segmentation.screens import cut_screens, screen_image

        if view == "original":
            return self._original(i, "as printed")
        s, times = self.session, {}
        t = start = time.perf_counter()
        s.page(i)
        times["decode"] = time.perf_counter() - t
        t = time.perf_counter()
        a = s.segment(i)
        times["analyse"] = time.perf_counter() - t
        if view == "auto" and is_display(a.layout, self.usual):
            return self._original(i, f"{time.perf_counter() - start:.2f} s, nothing to reflow")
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


def version() -> str:
    """The version in pyproject.toml, which is packed with the app."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pyproject.toml"), "rb") as f:
            return tomllib.load(f)["project"]["version"]
    except (OSError, KeyError, ValueError):
        return ""


def log(message: str) -> None:
    print("SCANREFLOW", message, flush=True)
    for folder in LOGS:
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
             "view": "auto",  # or "original": all pages as printed
             "reflowed": None,  # a page to reflow although "auto" shows it as printed
             "scale": 1.0, "fingers": 0,  # of the page as printed, under the fingers
             "size": None}
    sized = threading.Event()  # the reading area's size is known
    opening = threading.Lock()  # one book is opened at a time
    shelf = Shelf(DATA)
    library = Library(DATA, shelf)
    covers: dict[str, bytes | None] = {}
    sheet = ft.Image(src=EMPTY, expand=True, fit=ft.BoxFit.CONTAIN, gapless_playback=True)
    printed = ft.Image(src=EMPTY, expand=True, fit=ft.BoxFit.CONTAIN, gapless_playback=True)
    viewer = ft.InteractiveViewer(content=printed, min_scale=1, max_scale=8, visible=False, expand=True)
    footer = ft.Text("Starting…", size=11, color=ft.Colors.GREY_700, expand=True, max_lines=2)
    busy = ft.ProgressRing(width=12, height=12, stroke_width=2, visible=True)
    title = ft.Text("", size=13, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS)
    details = ft.Text("", size=10, color=ft.Colors.GREY_600)
    where = ft.Text("–", size=14)
    slider = ft.Slider(min=1, max=2, value=1, expand=True)
    shown = ft.ListView(expand=True, spacing=0, padding=ft.Padding.only(bottom=88))  # (room for the button)
    notice = ft.Text("Starting…", size=12, color=ft.Colors.GREY_700, expand=True, max_lines=3)
    notice_busy = ft.ProgressRing(width=12, height=12, stroke_width=2, visible=True)
    picker = ft.FilePicker()
    page.services.append(picker)

    def say(message: str, working: bool = False):
        text, ring = (footer, busy) if book_view in page.views else (notice, notice_busy)
        text.value, ring.visible = message, working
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
        if now.original:
            printed.src = now.images[k]
            state["scale"] = 1.0
            page.run_task(viewer.reset)
        else:
            sheet.src = now.images[k]
        viewer.visible, sheet.visible = now.original, not now.original
        # (a drag moves the enlarged page as printed; its swipes are told apart in on_released)
        detector.on_horizontal_drag_end = None if now.original else on_swipe
        switch.content, switch.icon = ("Reflow", ft.Icons.WRAP_TEXT) if now.original else ("Original", ft.Icons.IMAGE)
        n = state["reader"].session.page_count
        slider.max, slider.value = max(2, n), state["index"] + 1
        where.value = f"{state['index'] + 1} / {n}"
        details.value = now.spent
        part = " · as printed" if now.original else f" · {k + 1} of {len(now.images)}" if len(now.images) > 1 else ""
        say(f"page {state['index'] + 1} / {n}{part}")
        if now.screens:  # (a page as printed keeps the place it had reflowed)
            state["place"] = now.screens[k].place
        shelf.note(state["path"], page=state["index"], place=state["place"], pages=n)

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
            ready = reader.page(i, columns, shape, view_of(i))
            if ticket != state["ticket"]:
                return  # the reader has turned on
            log(f"page {i + 1}: shown after {time.perf_counter() - t:.2f} s, made in {ready.spent}")
            state["page"] = ready
            put({"first": 0, "last": len(ready.images) - 1}[at] if isinstance(at, str)
                else screen_with(ready.screens, at))
            for k in (i + 1, i + 2, i - 1):  # the next pages are ready when asked for
                if 0 <= k < n and ticket == state["ticket"]:
                    log(f"ahead, page {k + 1}: {reader.page(k, columns, shape, view_of(k)).spent}")

        page.run_thread(guarded(work))

    def view_of(i: int) -> str:
        return "original" if state["view"] == "original" else "reflow" if state["reflowed"] == i else "auto"

    def on_switch(_e):
        """Between the page as printed and reflowed. "Original" holds for all
        pages until switched back; a cover is reflowed for this once."""
        now = state["page"]
        if now is None:
            return
        state["view"] = "auto" if now.original else "original"
        state["reflowed"] = state["index"] if now.original else None
        shelf.note(state["path"], view=state["view"])
        show_again()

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

    def forget_screen():
        """Nothing of the book before is shown or prepared any more."""
        state["ticket"] += 1
        state["page"], state["place"], state["path"] = None, None, ""
        sheet.src = printed.src = EMPTY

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

    def on_touched(e):
        state["fingers"] = max(state["fingers"], e.pointer_count) if e.name == "interaction_update" else e.pointer_count

    def on_scaled(e):
        state["scale"] = e.scale

    def on_released(e):
        """A swipe over the page as printed turns it, unless it is enlarged."""
        if state["fingers"] == 1 and state["scale"] < 1.01 and abs(e.velocity.x) > max(300, 2 * abs(e.velocity.y)):
            menu(False)
            turn(1 if e.velocity.x < 0 else -1)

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
        shelf.set_last(path)
        shelf.note(path, read=time.time())
        if book_view not in page.views:
            page.views.append(book_view)
        bar.visible = False
        if path == state["path"] and state["page"] is not None:  # still open
            put(state["screen"])
            return
        forget_screen()
        name = os.path.basename(path)
        ticket, state["path"], title.value = state["ticket"], path, name
        say(f"Opening {name}…", True)

        def work():
            with opening:
                if ticket != state["ticket"]:
                    return  # another book was chosen meanwhile
                known = shelf.book(path)
                try:
                    seconds, turns = state["reader"].open(path, known)
                except ValueError as exc:  # damaged, a password
                    log(f"not opened: {exc}")
                    say(f"This book cannot be opened: {exc}")
                    return
                shelf.note(path, turns=turns)
                log(f"opened {name} in {seconds:.2f} s")
                if "columns" not in known:
                    say("Finding the text size for this book…", True)
                    t = time.perf_counter()
                    known = {**known, "columns": state["reader"].usual_columns()}
                    shelf.note(path, columns=known["columns"])
                    log(f"text size: row = {known['columns']:.2f} of the page, {time.perf_counter() - t:.2f} s")
                if "usual" not in known:
                    say("Looking at the book's pages…", True)
                shelf.note(path, usual=state["reader"].set_usual(known.get("usual")))
                if ticket == state["ticket"]:
                    state["columns"] = known["columns"]
                    state["view"], state["reflowed"] = known.get("view", "auto"), None
                    show(known.get("page", 0), known.get("place") or "first")

        page.run_thread(guarded(work))

    # ---- the library
    def row(book: Book) -> ft.Control:
        picture = covers.get(book.path)
        read = f"page {book.page + 1} of {book.pages}" if book.pages else ""
        return ft.Container(
            padding=ft.Padding.only(left=12, top=8, bottom=8), ink=True, on_click=lambda _e: open_book(book.path),
            content=ft.Row(spacing=12, controls=[
                ft.Container(width=60, height=84, bgcolor=ft.Colors.GREY_200, border=ft.Border.all(1, ft.Colors.GREY_400),
                             content=ft.Image(src=picture, fit=ft.BoxFit.COVER) if picture else None),
                ft.Column(expand=True, spacing=4, tight=True, controls=[
                    ft.Text(book.title, size=15, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS),
                    ft.Text(read, size=12, color=ft.Colors.GREY_600),
                    ft.ProgressBar(value=(book.page + 1) / book.pages if book.pages else 0, height=3),
                ]),
                ft.IconButton(ft.Icons.DELETE_OUTLINE, icon_color=ft.Colors.GREY_600, tooltip="Remove",
                              on_click=lambda _e: ask_remove(book)),
            ]))

    def fill():
        """List the books; the covers not known yet follow."""
        books = library.books()
        shown.controls = [row(b) for b in books]
        say(f"{len(books)} book{'' if len(books) == 1 else 's'}" if books
            else "No books yet. Add DjVu or PDF files with the button below.")

        def work():
            for k, b in enumerate(books):
                if b.path not in covers:
                    covers[b.path] = library.cover(b.path)
                    if covers[b.path] and k < len(shown.controls):
                        fresh = library.books()
                        if [x.path for x in fresh] != [x.path for x in books]:
                            return  # the list has changed, and was filled anew
                        shown.controls[k] = row(b)
                        page.update()

        page.run_thread(guarded(work))

    def to_library(_e=None):
        if book_view in page.views:
            page.views.remove(book_view)
        shelf.set_last("")
        if state["path"]:
            covers.pop(state["path"], None)  # (its orientation may be known only now)
        fill()

    async def on_add(_e):
        files = await picker.pick_files(dialog_title="Add DjVu or PDF books", allow_multiple=True)
        chosen = [f.path for f in files or [] if f.path]

        def work():
            failed = []
            for path in chosen:
                name = os.path.basename(path)
                say(f"Adding {name}…", True)
                temporary = os.sep + "file_picker" + os.sep in path  # Android's copy of the chosen file
                try:
                    library.add(path, move=temporary)
                    log(f"added {name}")
                except (OSError, ValueError) as exc:
                    log(f"not added: {exc}")
                    failed.append(str(exc))
            fill()
            if failed:
                say("Not added: " + "; ".join(failed))

        if chosen:
            page.run_thread(guarded(work))

    def ask_remove(book: Book):
        def remove(_e):
            page.pop_dialog()
            if book.path == state["path"]:
                forget_screen()
            library.remove(book.path)
            covers.pop(book.path, None)
            log(f"removed {os.path.basename(book.path)}")
            fill()

        page.show_dialog(ft.AlertDialog(
            title="Remove this book?",
            content=ft.Text(f"{book.title}\n\nOnly the app's own copy is deleted. Your page is remembered "
                            "in case you add the book again."),
            actions=[ft.TextButton("Cancel", on_click=lambda _e: page.pop_dialog()),
                     ft.TextButton("Remove", on_click=remove)]))

    def on_about(_e):
        page.show_dialog(ft.AlertDialog(
            title=f"Scan Reflow {version()}",
            content=ft.Text(
                "Reads scanned books on a phone.\n\nFree software under the GNU General Public License, version 3: "
                "you may pass it on and change it under its terms. It comes with no warranty.\n\n"
                "It contains DjVuLibre, PDFium, Tesseract, OpenCV, ONNX Runtime, NumPy and other free software.\n\n"
                "Source code and all licences:\ngithub.com/ssppkenny/scan-reflow", size=14, selectable=True),
            scrollable=True, actions=[ft.TextButton("Close", on_click=lambda _e: page.pop_dialog())]))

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
        if now.original:
            page.run_task(viewer.zoom, factor * factor)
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
    viewer.on_interaction_start = viewer.on_interaction_update = on_touched
    viewer.on_interaction_end, viewer.on_transform_changed = on_released, on_scaled
    switch = ft.TextButton("Original", icon=ft.Icons.IMAGE, on_click=on_switch)
    detector = ft.GestureDetector(
        left=0, right=0, top=0, bottom=0, on_tap_up=on_tap, on_horizontal_drag_end=on_swipe,
        content=ft.Container(ft.Stack([sheet, viewer], fit=ft.StackFit.EXPAND), bgcolor=ft.Colors.WHITE,
                             on_size_change=on_size))
    bar = ft.Container(visible=False, bottom=0, left=0, right=0, padding=8, bgcolor=ft.Colors.GREY_100, content=ft.Column(
        tight=True, spacing=0, controls=[
            title, details,
            ft.Row([slider, where]),
            ft.Row(alignment=ft.MainAxisAlignment.SPACE_BETWEEN, controls=[
                ft.IconButton(ft.Icons.LIBRARY_BOOKS, icon_size=28, on_click=to_library),
                ft.IconButton(ft.Icons.TRANSLATE, icon_size=28, on_click=on_language),
                ft.IconButton(ft.Icons.TEXT_DECREASE, icon_size=28, on_click=lambda _e: zoom(1 / 1.15)),
                ft.IconButton(ft.Icons.TEXT_INCREASE, icon_size=28, on_click=lambda _e: zoom(1.15)),
                switch,
            ]),
        ]))
    book_view = ft.View(route="/book", padding=0, bgcolor=ft.Colors.WHITE, controls=[ft.SafeArea(expand=True, content=ft.Column(expand=True, spacing=0, controls=[
        ft.Stack(expand=True, controls=[
            detector,
            bar]),
        ft.Container(ft.Row([footer, busy]), height=20, padding=ft.Padding.symmetric(horizontal=8)),
    ]))])
    add = ft.FloatingActionButton(content="Add books", icon=ft.Icons.ADD, on_click=on_add, disabled=True)
    page.floating_action_button = add
    page.add(ft.SafeArea(expand=True, content=ft.Column(expand=True, spacing=0, controls=[
        ft.Container(ft.Row([
            ft.Text("Library", size=22, weight=ft.FontWeight.BOLD, expand=True),
            ft.IconButton(ft.Icons.INFO_OUTLINE, icon_color=ft.Colors.GREY_600, tooltip="About", on_click=on_about),
        ]), padding=ft.Padding.only(left=12, top=8)),
        ft.Container(ft.Row([notice, notice_busy]), padding=ft.Padding.symmetric(horizontal=12, vertical=4)),
        shown,
    ])))
    page.on_view_pop = to_library  # Android's back gesture

    def start():
        reader = state["reader"] = Reader()
        log(f"started in {reader.start_seconds:.2f} s, layout model: {reader.detector is not None}")
        path = shelf.last()
        try:
            path = library.adopt(path)
        except (OSError, ValueError) as exc:
            log(f"not adopted: {exc}")
        add.disabled = False
        fill()
        if path:
            open_book(path)

    page.run_thread(guarded(start))


if __name__ == "__main__":
    ft.run(main)

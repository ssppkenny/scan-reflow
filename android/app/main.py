"""Scan Reflow on the phone, technical trial: open a DjVu book and read it
page by page, reflowed to the screen, with the time each step took."""

from __future__ import annotations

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


class Reader:
    """Book, page cache and timings; no user interface."""

    def __init__(self):
        t = time.perf_counter()
        from page_segmentation.book import BookSession
        from page_segmentation.djvu_native import NativeDjvuDocument

        self._session_class, self._document_class = BookSession, NativeDjvuDocument
        self.detector = BookSession.default_detector()
        self.start_seconds = time.perf_counter() - t
        self.session = None
        self.lock = threading.Lock()

    def open(self, path: str) -> float:
        with self.lock:
            t = time.perf_counter()
            self.session = self._session_class(self._document_class(path), self.detector, cache_pages=8, syllables=True)
            self.session.quarter_turns
            return time.perf_counter() - t

    def page(self, i: int, columns: float) -> tuple[list[bytes], dict]:
        """PNG strips of page `i`; `columns`: screen width as part of the page width."""
        import cv2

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
            image = s.reflow(a, max(200, int(a.image.shape[1] * columns)), 1.0)[1]
            times["reflow"] = time.perf_counter() - t
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        t = time.perf_counter()
        out = [cv2.imencode(".png", p)[1].tobytes() for p in strips(image)]
        times["png"] = time.perf_counter() - t
        return out, times


def _place_file() -> str:
    return os.path.join(os.environ.get("FLET_APP_STORAGE_DATA", HERE), "last_place.txt")


def remember(path: str, index: int) -> None:
    with open(_place_file(), "w", encoding="utf-8") as f:
        f.write(f"{index}\n{path}")


def last_place() -> tuple[str, int]:
    """The book and page read last, ("", 0) if there is none."""
    try:
        with open(_place_file(), encoding="utf-8") as f:
            index, path = f.read().split("\n", 1)
        return (path, int(index)) if os.path.exists(path) else ("", 0)
    except (OSError, ValueError):
        return "", 0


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

    state = {"reader": None, "index": 0, "columns": 0.5, "ticket": 0, "path": ""}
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
            images, times = reader.page(i, state["columns"])
            total = time.perf_counter() - t
            if ticket != state["ticket"]:
                return  # the reader has turned on
            text.controls = [ft.Image(src=b, width=page.width, fit=ft.BoxFit.FIT_WIDTH, gapless_playback=True)
                             for b in images]
            line = f"page {i + 1}: {total:.2f} s (" + ", ".join(f"{k} {v:.2f}" for k, v in times.items()) + ")"
            log(line)
            say(line)
            page.run_task(text.scroll_to, offset=0, duration=0)
            remember(state["path"], i)
            for k in (i + 1, i + 2):  # the next pages are ready when asked for
                if k < n and ticket == state["ticket"]:
                    t = time.perf_counter()
                    _, times = reader.page(k, state["columns"])
                    log(f"ahead, page {k + 1}: {time.perf_counter() - t:.2f} s ("
                        + ", ".join(f"{name} {v:.2f}" for name, v in times.items()) + ")")

        page.run_thread(guarded(work))

    def open_book(path: str, first: int = 0):
        state["path"] = path
        say(f"Opening {os.path.basename(path)}…", True)

        def work():
            seconds = state["reader"].open(path)
            log(f"opened {os.path.basename(path)} in {seconds:.2f} s")
            show(first)

        page.run_thread(guarded(work))

    async def on_open(_e):
        files = await picker.pick_files(dialog_title="Open a DjVu book")
        if files and files[0].path:
            open_book(files[0].path)

    def zoom(factor: float):
        state["columns"] = min(1.0, max(0.25, state["columns"] / factor))
        show(state["index"])

    page.add(ft.SafeArea(expand=True, content=ft.Column(expand=True, spacing=0, controls=[
        ft.Container(text, expand=True, bgcolor=ft.Colors.WHITE),
        ft.Row([busy, ft.Container(info, expand=True)], height=30),
        ft.Row(alignment=ft.MainAxisAlignment.SPACE_BETWEEN, controls=[
            ft.IconButton(ft.Icons.FOLDER_OPEN, on_click=on_open),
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
                       for f in os.listdir(d) if f.lower().endswith((".djvu", ".djv")))
        path, first = last_place()
        if path:
            open_book(path, first)
        elif books:
            open_book(books[0])
        else:
            say("Open a DjVu book with the folder button.")

    page.run_thread(guarded(start))


if __name__ == "__main__":
    ft.run(main)

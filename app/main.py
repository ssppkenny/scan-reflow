"""DjVu reflow prototype (Flet).

Open a DjVu file, browse pages, press "Segment": the page is straightened,
layout regions are detected (PP-DocLayout-S ONNX, or a single text block
without the model), text regions are split into lines, words and letters
in reading order, and the right pane shows the page reflowed for the
chosen width and zoom.

Run: ``pixi run app`` (optionally ``pixi run app path/to/book.djvu``).
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import flet as ft  # noqa: E402

from page_segmentation.book import BookSession, png_bytes  # noqa: E402

PAGE_VIEW_WIDTH = 1100  # downscale page images for display


def main(page: ft.Page):
    page.title = "DjVu reflow prototype"
    page.padding = 10

    state = {"session": None, "index": 0, "busy": False}
    detector = BookSession.default_detector()

    # ---- controls
    status = ft.Text("Open a DjVu file to start.", size=13)
    page_label = ft.Text("– / –", width=90)
    busy = ft.ProgressRing(width=18, height=18, visible=False)
    page_slider = ft.Slider(min=1, max=2, value=1, divisions=1, label="{value}", expand=True, disabled=True)
    prev_btn = ft.IconButton(icon=ft.Icons.CHEVRON_LEFT, tooltip="Previous page", disabled=True)
    next_btn = ft.IconButton(icon=ft.Icons.CHEVRON_RIGHT, tooltip="Next page", disabled=True)
    segment_btn = ft.FilledButton(content="Segment", icon=ft.Icons.AUTO_FIX_HIGH, disabled=True)
    open_btn = ft.Button(content="Open DjVu…", icon=ft.Icons.FOLDER_OPEN)

    show_regions = ft.Checkbox(label="Regions", value=True)
    show_lines = ft.Checkbox(label="Baselines", value=True)
    show_words = ft.Checkbox(label="Words", value=False)
    show_letters = ft.Checkbox(label="Letters + order", value=False)
    show_furniture = ft.Checkbox(label="Headers/page numbers in reflow", value=False)
    width_slider = ft.Slider(min=300, max=1600, divisions=26, value=700, label="{value} px", width=260)
    zoom_slider = ft.Slider(min=0.3, max=2.0, divisions=17, value=0.7, label="{value}x", width=220)

    page_image = ft.Image(src=b"", visible=False)
    reflow_image = ft.Image(src=b"", visible=False)
    reflow_info = ft.Text("Press Segment to reflow this page.", size=12, italic=True)

    picker = ft.FilePicker()
    page.services.append(picker)

    # ---- helpers
    def set_busy(on: bool, msg: str | None = None):
        state["busy"] = on
        busy.visible = on
        for c in (segment_btn, prev_btn, next_btn, open_btn, page_slider):
            c.disabled = on or (c is not open_btn and state["session"] is None)
        if msg is not None:
            status.value = msg
        page.update()

    def show_page():
        sess: BookSession = state["session"]
        i = state["index"]
        page_label.value = f"{i + 1} / {sess.page_count}"
        page_slider.value = i + 1
        a = sess.analysis(i)
        if a is None:
            page_image.src = png_bytes(sess.page(i), PAGE_VIEW_WIDTH)
            reflow_image.visible = False
            reflow_info.value = "Press Segment to reflow this page."
        else:
            vis = sess.overlay(a, show_regions.value, show_lines.value,
                               show_words.value, show_letters.value)
            page_image.src = png_bytes(vis, None if show_letters.value else PAGE_VIEW_WIDTH)
            show_reflow(a)
        page_image.visible = True
        page.update()

    def show_reflow(a):
        sess: BookSession = state["session"]
        width, zoom = int(width_slider.value), float(zoom_slider.value)
        res, img = sess.reflow(a, width, zoom, include_furniture=show_furniture.value)
        reflow_image.src = png_bytes(img)
        reflow_image.width = width
        reflow_image.visible = True
        c = a.counts
        st = a.straighten
        reflow_info.value = (
            f"{c['regions']} regions, {c['lines']} lines, {c['words']} words, "
            f"{c['glyphs']} letters · skew {st.skew_deg:+.2f}°, "
            f"{'dewarped' if st.dewarped else 'not dewarped'} · "
            f"segmented in {a.seconds:.2f} s · reflow {width} px × {zoom:.1f}"
        )

    def go_to(i: int):
        sess = state["session"]
        if sess is None or state["busy"]:
            return
        state["index"] = max(0, min(sess.page_count - 1, i))
        show_page()

    def open_path(path: str):
        from page_segmentation.documents import open_document

        try:
            doc = open_document(path)
        except Exception as exc:  # noqa: BLE001 - show any decode error in the UI
            status.value = f"Cannot open {os.path.basename(path)}: {exc}"
            page.update()
            return
        state["session"] = BookSession(doc, detector, syllables=True)
        state["index"] = 0
        n = len(doc)
        page_slider.max = max(2, n)
        page_slider.divisions = max(1, n - 1)
        model = "PP-DocLayout-S" if detector else "no layout model (whole page = one text block)"
        status.value = f"{os.path.basename(path)}: {n} pages · {model}"
        set_busy(False)
        show_page()

    # ---- events
    async def on_open(_e):
        files = await picker.pick_files(dialog_title="Open a DjVu or PDF book",
                                        allowed_extensions=["djvu", "djv", "pdf"])
        if files and files[0].path:
            open_path(files[0].path)

    def run_segment():
        sess: BookSession = state["session"]
        i = state["index"]
        try:
            sess.segment(i)
            set_busy(False, status.value)
            show_page()
        except Exception as exc:  # noqa: BLE001
            set_busy(False, f"Segmentation failed on page {i + 1}: {exc}")

    def on_segment(_e):
        if state["session"] is None or state["busy"]:
            return
        set_busy(True, f"Segmenting page {state['index'] + 1}…")
        page.run_thread(run_segment)

    def on_view_change(_e):
        if state["session"] is not None:
            show_page()

    def on_reflow_change(_e):
        sess = state["session"]
        if sess is None:
            return
        a = sess.analysis(state["index"])
        if a is not None:
            show_reflow(a)
            page.update()

    def on_keyboard(e: ft.KeyboardEvent):
        if e.key in ("Arrow Right", "Page Down"):
            go_to(state["index"] + 1)
        elif e.key in ("Arrow Left", "Page Up"):
            go_to(state["index"] - 1)
        elif e.key == "S":
            on_segment(None)

    open_btn.on_click = on_open
    segment_btn.on_click = on_segment
    prev_btn.on_click = lambda _e: go_to(state["index"] - 1)
    next_btn.on_click = lambda _e: go_to(state["index"] + 1)
    page_slider.on_change_end = lambda e: go_to(int(round(float(e.control.value))) - 1)
    for cb in (show_regions, show_lines, show_words, show_letters):
        cb.on_change = on_view_change
    show_furniture.on_change = on_reflow_change
    width_slider.on_change_end = on_reflow_change
    zoom_slider.on_change_end = on_reflow_change
    page.on_keyboard_event = on_keyboard

    # ---- layout
    toolbar = ft.Row(
        [open_btn, prev_btn, page_label, next_btn, page_slider, segment_btn, busy],
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
    )
    options = ft.Row(
        [show_regions, show_lines, show_words, show_letters, ft.VerticalDivider(),
         ft.Text("Width"), width_slider, ft.Text("Zoom"), zoom_slider, show_furniture],
        wrap=True,
    )
    left = ft.Column([page_image], scroll=ft.ScrollMode.AUTO, expand=True)
    right = ft.Column([reflow_info, ft.Row([reflow_image], scroll=ft.ScrollMode.AUTO)],
                      scroll=ft.ScrollMode.AUTO, expand=True)
    page.add(
        toolbar, options, status, ft.Divider(height=1),
        ft.Row([left, ft.VerticalDivider(width=1), right], expand=True,
               vertical_alignment=ft.CrossAxisAlignment.START),
    )

    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        open_path(sys.argv[1])


if __name__ == "__main__":
    ft.run(main)

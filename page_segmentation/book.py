"""Book session for the reflow app: pages, cached segmentation, overlay and reflow.

UI-independent so it can be tested: the Flet app in ``app/main.py`` only
calls these methods and shows the returned images.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np

from page_segmentation import syllables as _syllables
from page_segmentation.languages import DEFAULT as DEFAULT_LANGUAGE
from page_segmentation.languages import BookLanguage
from page_segmentation.layout import LayoutDetector, Region, default_model_path, fallback_regions
from page_segmentation.display import Usual, full_lines, usual_page
from page_segmentation.reflow import ReflowResult, reflow, render, width_for_words
from page_segmentation.shadow import lift_edge_shadow, remove_fold_shadow
from page_segmentation.specks import drop_specks
from page_segmentation.straighten import StraightenResult, straighten_page
from page_segmentation.textlayout import PageLayout, analyze_page

__all__ = ["PageAnalysis", "BookSession", "KIND_COLORS", "png_bytes"]

# BGR colours per region kind (overlay)
KIND_COLORS = {
    "text": (60, 160, 40), "paragraph_title": (20, 120, 220), "doc_title": (20, 80, 200),
    "footnote": (160, 110, 20), "header": (140, 140, 140), "footer": (140, 140, 140),
    "number": (120, 120, 120), "image": (180, 40, 180), "figure_title": (40, 150, 150),
    "formula": (30, 30, 200), "table": (200, 120, 40),
}
DEFAULT_COLOR = (90, 90, 200)


@dataclass
class PageAnalysis:
    page_index: int
    image: np.ndarray            # straightened grayscale page
    straighten: StraightenResult
    regions: list[Region]        # raw detector (or fallback) regions
    layout: PageLayout
    labels: np.ndarray           # component label map of `image`
    seconds: float
    syllables_read: bool = False  # Word.breaks filled in

    @property
    def counts(self) -> dict[str, int]:
        lines = [ln for r in self.layout.regions for ln in r.lines]
        words = [w for ln in lines for w in ln.words]
        return {
            "regions": len(self.layout.regions),
            "lines": len(lines),
            "words": len(words),
            "glyphs": sum(len(w.glyphs) for w in words),
        }


def png_bytes(image: np.ndarray, max_width: int | None = None) -> bytes:
    """PNG-encode an image, downscaled to `max_width` if wider."""
    if max_width and image.shape[1] > max_width:
        s = max_width / image.shape[1]
        image = cv2.resize(image, (max_width, max(1, int(round(image.shape[0] * s)))),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


class BookSession:
    """Pages of one document plus per-page analysis caches.

    `source` needs ``len(source)`` and ``source.render(i) -> uint8 gray``
    (e.g. :class:`page_segmentation.djvu.DjvuDocument`). `detector` is a
    :class:`LayoutDetector` or None for the model-free fallback. With
    `syllables`, the reflow breaks words at syllables; each page is then
    read once by Tesseract (see :mod:`page_segmentation.syllables`).
    """

    def __init__(self, source, detector: LayoutDetector | None = None,
                 straighten: bool = True, cache_pages: int = 8,
                 orientation_sample: int = 5, syllables: bool = False,
                 language: BookLanguage = DEFAULT_LANGUAGE, quarter_turns: int | None = None):
        self.source = source
        self.detector = detector
        self.do_straighten = straighten
        self._pages: OrderedDict[int, np.ndarray] = OrderedDict()
        self._analyses: OrderedDict[int, PageAnalysis] = OrderedDict()
        self.language = language
        self.syllables = syllables and _syllables.available(language)
        self._cache = cache_pages
        self._sample = orientation_sample
        self._turns = quarter_turns  # (known from an earlier reading of the book)

    @property
    def quarter_turns(self) -> int:
        """Orientation of the whole document (CCW quarter turns), decided
        once from the summed votes of up to `orientation_sample` pages
        spread evenly through it: scanned books share one orientation,
        while a single page (figure, title, formulas) can lack evidence."""
        if self._turns is None:
            from page_segmentation.orientation import document_turns

            self._turns = document_turns([self.page(i) for i in self._sample_pages()], self.detector)
        return self._turns

    def _sample_pages(self) -> list[int]:
        """Up to `orientation_sample` pages spread evenly through the book."""
        n = self.page_count
        k = max(1, min(self._sample, n))
        return sorted({int(round(v)) for v in np.linspace(0, n - 1, k + 2)[1:-1]}) or [0]

    def width_for_words(self, count: float, pages: int = 3) -> float | None:
        """The reflow width, as part of the page width, whose rows hold about
        `count` words of the book's running text; None if there is no text.

        The median of `pages` of the sample pages, from the middle of the book
        outwards; pages with less than a few rows of text say nothing.
        """
        found = [width_for_words(x, count) for x in self._text_samples(pages)]
        found = [part for part in found if part is not None]
        return float(np.median(found)) if found else None

    def _text_samples(self, pages: int) -> list:
        """The layouts of up to `pages` sample pages with running text, from
        the middle of the book outwards."""
        found = []
        for i in sorted(self._sample_pages(), key=lambda i: abs(i - self.page_count / 2)):
            layout = self.segment(i).layout
            if full_lines(layout) >= 3:
                found.append(layout)
                if len(found) == pages:
                    break
        return found

    def usual_page(self, pages: int = 3) -> Usual | None:
        """What a page of running text has in this book (see :mod:`page_segmentation.display`)."""
        return usual_page(self._text_samples(pages))

    @staticmethod
    def default_detector() -> LayoutDetector | None:
        """The bundled ONNX detector, or None when the model or runtime is missing."""
        try:
            import os

            if not os.path.exists(default_model_path()):
                return None
            return LayoutDetector.from_onnx()
        except ImportError:
            return None

    @property
    def page_count(self) -> int:
        return len(self.source)

    def _remember(self, cache: OrderedDict, key, value):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self._cache:
            cache.popitem(last=False)

    def page(self, i: int) -> np.ndarray:
        if i in self._pages:
            self._pages.move_to_end(i)
            return self._pages[i]
        img = self.source.render(i)
        self._remember(self._pages, i, img)
        return img

    def analysis(self, i: int) -> PageAnalysis | None:
        """Cached analysis of page `i`, or None if not segmented yet."""
        return self._analyses.get(i)

    def segment(self, i: int) -> PageAnalysis:
        """Straighten, detect regions and build the text layout of page `i` (cached)."""
        if i in self._analyses:
            self._analyses.move_to_end(i)
            return self._analyses[i]
        t0 = time.perf_counter()
        gray = self.page(i)
        if self.do_straighten:
            boxes = None
            if self.detector is not None:
                # measure skew and curvature on text only (photos and
                # drawings mislead the projection profile)
                turned = np.ascontiguousarray(np.rot90(gray, self.quarter_turns))
                boxes = [r.box for r in self.detector.detect(turned) if r.is_text]
            st = straighten_page(gray, quarter_turns=self.quarter_turns, text_boxes=boxes)
        else:
            st = StraightenResult(gray, 0, 0.0, False, 0)
        img = remove_fold_shadow(lift_edge_shadow(st.image))
        regions = self.detector.detect(img) if self.detector else fallback_regions(img)
        img = drop_specks(img, [r.box for r in regions if not r.is_text])
        layout, labels = analyze_page(img, regions)
        a = PageAnalysis(i, img, st, regions, layout, labels, time.perf_counter() - t0)
        self._remember(self._analyses, i, a)
        return a

    def overlay(self, a: PageAnalysis, regions: bool = True, lines: bool = True,
                words: bool = False, letters: bool = False) -> np.ndarray:
        """BGR image of the straightened page with the analysis drawn on it.

        Letters are numbered in reading order (every glyph gets its index;
        the numbers are only readable when zoomed in).
        """
        vis = cv2.cvtColor(a.image, cv2.COLOR_GRAY2BGR)
        t = max(2, a.image.shape[1] // 600)
        font = cv2.FONT_HERSHEY_SIMPLEX
        for ri, r in enumerate(a.layout.regions):
            color = KIND_COLORS.get(r.kind, DEFAULT_COLOR)
            if regions:
                x0, y0, x1, y1 = r.box
                cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), color, t)
                cv2.putText(vis, f"{ri + 1} {r.kind}", (x0, max(12, y0 - 6)), font, 0.7, color, 2)
            for ln in r.lines:
                if lines:
                    x0, x1 = ln.box[0], ln.box[2]
                    cv2.line(vis, (x0, int(round(ln.baseline_at(x0)))),
                             (x1, int(round(ln.baseline_at(x1)))), (220, 60, 20), max(1, t // 2))
                for w in ln.words:
                    if words:
                        cv2.rectangle(vis, w.box[:2], (w.box[2] - 1, w.box[3] - 1), (40, 40, 230), 1)
        if letters:
            for n, (_ri, _li, _wi, g) in enumerate(a.layout.glyphs_in_order(), start=1):
                cv2.rectangle(vis, g.box[:2], (g.box[2] - 1, g.box[3] - 1), (0, 170, 255), 1)
                cv2.putText(vis, str(n), (g.box[0], g.box[1] - 2), font, 0.3, (0, 120, 255), 1)
        return vis

    def set_language(self, language: BookLanguage) -> None:
        """Read and break the words in another language from now on."""
        if language != self.language:
            self.language = language
            self.syllables = _syllables.available(language)
            for a in self._analyses.values():
                a.syllables_read = False

    def _find_syllables(self, a: PageAnalysis) -> None:
        """Read the page's words once, for breaking them at syllables."""
        if self.syllables and not a.syllables_read:
            a.syllables_read = True
            _syllables.set_breaks(a.layout, _syllables.read_characters(a.image, self.language), a.labels,
                                  self.language)

    def reflow(self, a: PageAnalysis, width: int, zoom: float,
               include_furniture: bool = False) -> tuple[ReflowResult, np.ndarray]:
        self._find_syllables(a)
        res = reflow(a.layout, width, zoom, include_furniture=include_furniture)
        return res, render(res, a.image, a.labels, a.layout)

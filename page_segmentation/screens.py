"""Cut a reflowed page into screens, as an e-reader shows it: no row of text,
formula or picture is ever divided between two screens."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from page_segmentation.reflow import MARGIN, Placement, ReflowResult

__all__ = ["Screen", "cut_screens", "screen_with", "screen_image"]


@dataclass(frozen=True)
class Screen:
    top: int
    bottom: int
    placements: list[Placement]

    @property
    def place(self) -> tuple[int, int, int]:
        """Where in the printed page the screen begins: region, line, word."""
        p = self.placements[0]
        return p.region, p.line, p.word


def _rows(placements: list[Placement]) -> list[tuple[int, int, list[Placement]]]:
    """Placements side by side, i.e. overlapping by half the lower one's height."""
    rows: list[tuple[int, int, list[Placement]]] = []
    for p in placements:
        y0, y1 = p.dst[1], p.dst[3]
        if rows:
            top, bottom, members = rows[-1]
            if 2 * (min(bottom, y1) - max(top, y0)) >= min(bottom - top, y1 - y0):
                rows[-1] = min(top, y0), max(bottom, y1), members + [p]
                continue
        rows.append((y0, y1, [p]))
    return rows


def cut_screens(result: ReflowResult, height: int) -> list[Screen]:
    """Screens of at most `height` pixels with their margins; only a single
    picture or row that is taller makes a taller one."""
    room = height - 2 * int(round(MARGIN * result.width))
    screens: list[Screen] = []
    for top, bottom, members in _rows(result.placements):
        if screens and max(bottom, screens[-1].bottom) - min(top, screens[-1].top) <= room:
            s = screens[-1]
            screens[-1] = Screen(min(top, s.top), max(bottom, s.bottom), s.placements + members)
        else:
            screens.append(Screen(top, bottom, list(members)))
    return screens


def screen_with(screens: list[Screen], place) -> int:
    """The screen showing `place` (the last one, if a word is divided between
    two); the first screen if none does."""
    place = tuple(place)
    found = [k for k, s in enumerate(screens) if any((p.region, p.line, p.word) == place for p in s.placements)]
    return found[-1] if found else 0


def screen_image(image: np.ndarray, screen: Screen, height: int) -> np.ndarray:
    """The screen's part of the reflowed page `image`, `height` pixels high
    (one that is taller is made smaller to fit)."""
    width, m = image.shape[1], int(round(MARGIN * image.shape[1]))
    part = image[max(0, screen.top):screen.bottom].copy()
    # letters of the rows before and after can reach into this one's height
    own = np.zeros(part.shape[:2], bool)
    for p in screen.placements:
        x0, y0, x1, y1 = p.dst
        own[max(0, y0 - screen.top):max(0, y1 - screen.top), max(0, x0):x1] = True
    part[~own] = 255
    room = max(1, height - 2 * m)
    if len(part) > room:
        k = room / len(part)
        part = cv2.resize(part, (max(1, int(width * k)), room), interpolation=cv2.INTER_AREA)
    out = np.full((height, *image.shape[1:]), 255, np.uint8)
    x, y = (width - part.shape[1]) // 2, min(m, height - len(part))
    out[y:y + len(part), x:x + part.shape[1]] = part
    return out

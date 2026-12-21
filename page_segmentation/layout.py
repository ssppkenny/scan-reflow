"""Layout regions of a page: ONNX layout detector plus a model-free fallback.

The detector is PP-DocLayout-S (PaddlePaddle, Apache-2.0) exported to ONNX
(``models/pp_doclayout_s/pp_doclayout_s.onnx``, sha256 ``33688dbe...``).
Its contract (see ``models/pp_doclayout_s/README.md``):

- inputs ``image`` float32 ``[1, 3, 480, 480]`` (RGB, plain resize without
  keeping the aspect ratio, scaled to [0, 1], ImageNet-normalized) and
  ``scale_factor`` float32 ``[1, 2]`` = ``[480 / H, 480 / W]``;
- outputs ``[M, 6]`` rows ``[class_id, score, x1, y1, x2, y2]`` in original
  page pixels, plus the number of valid rows. NMS is part of the graph.

Boxes are ``(x0, y0, x1, y1)`` with exclusive ``x1``/``y1``, in page pixels.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

__all__ = [
    "PP_DOCLAYOUT_LABELS",
    "TEXT_KINDS",
    "FURNITURE_KINDS",
    "Region",
    "LayoutDetector",
    "fallback_regions",
    "default_model_path",
]

PP_DOCLAYOUT_LABELS: tuple[str, ...] = (
    "paragraph_title", "image", "text", "number", "abstract", "content",
    "figure_title", "formula", "table", "table_title", "reference",
    "doc_title", "footnote", "header", "algorithm", "footer", "seal",
    "chart_title", "chart", "formula_number", "header_image", "footer_image",
    "aside_text",
)

# Regions whose letters are segmented into lines/words and reflowed.
TEXT_KINDS = frozenset({
    "text", "paragraph_title", "doc_title", "abstract", "content",
    "reference", "footnote", "aside_text", "figure_title", "table_title",
    "chart_title", "header", "footer", "number",
})
# Running headers, footers and page numbers: text, but not body content.
FURNITURE_KINDS = frozenset({"header", "footer", "number", "header_image", "footer_image"})

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Region:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive x1/y1)
    kind: str
    score: float

    @property
    def is_text(self) -> bool:
        return self.kind in TEXT_KINDS

    @property
    def area(self) -> int:
        x0, y0, x1, y1 = self.box
        return max(0, x1 - x0) * max(0, y1 - y0)


def default_model_path() -> str:
    """Path of the bundled PP-DocLayout-S ONNX file (may not exist)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "models", "pp_doclayout_s", "pp_doclayout_s.onnx")


def _intersection(a, b) -> int:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h)


def _union_box(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _drop_nested_duplicates(regions: list[Region]) -> list[Region]:
    """Resolve overlapping detections so that regions never nest.

    - Same group (text/non-text): when one region lies mostly (more than
      half of its area) inside another, they describe the same content at
      two levels (a paragraph and a sub-block, or a page-sized box around
      several paragraphs). They are merged into their union, with the kind
      and score of the more confident detection. Repeated until no such
      pair is left.
    - Different groups: two boxes that are mostly the same box (intersection
      over union above one half) are one object the detector could not
      decide on; the more confident one is kept. A small box inside a big
      one of the other group stays: an inline formula or a figure inside a
      text box.
    """
    regs = [r for r in regions if r.area > 0]
    changed = True
    while changed:
        changed = False
        regs.sort(key=lambda r: -r.score)
        for i in range(len(regs)):
            for j in range(i + 1, len(regs)):
                a, b = regs[i], regs[j]
                if a.is_text != b.is_text:
                    continue
                inter = _intersection(a.box, b.box)
                if 2 * inter > min(a.area, b.area):
                    best = a if a.score >= b.score else b
                    regs[i] = Region(_union_box(a.box, b.box), best.kind, best.score)
                    del regs[j]
                    changed = True
                    break
            if changed:
                break
    kept: list[Region] = []
    for r in sorted(regs, key=lambda r: -r.score):
        if any(k.is_text != r.is_text
               and 2 * _intersection(k.box, r.box) > k.area + r.area - _intersection(k.box, r.box)
               for k in kept):
            continue
        kept.append(r)
    return kept


class LayoutDetector:
    """Runs a PP-DocLayout-style ONNX detector on a grayscale page.

    `session` is anything with ``run(output_names, feeds)`` like an
    ``onnxruntime.InferenceSession`` (tests pass a fake).
    """

    def __init__(self, session, input_size: int = 480,
                 labels: tuple[str, ...] = PP_DOCLAYOUT_LABELS,
                 score_threshold: float = 0.4):
        self.session = session
        self.input_size = input_size
        self.labels = labels
        self.score_threshold = score_threshold

    @classmethod
    def from_onnx(cls, path: str | os.PathLike | None = None, **kwargs) -> "LayoutDetector":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # silence "unused initializer" warnings
        session = ort.InferenceSession(
            str(path or default_model_path()), sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        return cls(session, **kwargs)

    def preprocess(self, gray: np.ndarray) -> dict[str, np.ndarray]:
        h, w = gray.shape[:2]
        s = self.input_size
        rgb = gray if gray.ndim == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        x = cv2.resize(rgb, (s, s), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        return {
            "image": np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32),
            "scale_factor": np.array([[s / h, s / w]], dtype=np.float32),
        }

    def detect(self, gray: np.ndarray) -> list[Region]:
        """Regions with score >= threshold, nested duplicates removed."""
        h, w = gray.shape[:2]
        dets, num = self.session.run(None, self.preprocess(gray))
        n = int(np.ravel(num)[0]) if np.size(num) else len(dets)
        regions = []
        for cls_id, score, x0, y0, x1, y1 in np.asarray(dets)[:n]:
            if score < self.score_threshold or not 0 <= int(cls_id) < len(self.labels):
                continue
            box = (
                int(np.clip(np.floor(x0), 0, w)), int(np.clip(np.floor(y0), 0, h)),
                int(np.clip(np.ceil(x1), 0, w)), int(np.clip(np.ceil(y1), 0, h)),
            )
            if box[2] > box[0] and box[3] > box[1]:
                regions.append(Region(box, self.labels[int(cls_id)], float(score)))
        return _drop_nested_duplicates(regions)


def fallback_regions(gray: np.ndarray) -> list[Region]:
    """Model-free layout: one text region around all character-sized ink.

    Used when no detector is available, so the app still segments and
    reflows the page as a single text block. Character size is the
    page's measured range (:func:`page_segmentation.metrics.page_metrics`).
    """
    from page_segmentation.metrics import page_metrics

    g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _n, _labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    st = stats[1:]
    if len(st) == 0:
        return []
    boxes = np.stack([st[:, 0], st[:, 1], st[:, 0] + st[:, 2], st[:, 1] + st[:, 3]], axis=1)
    m = page_metrics(boxes)
    keep = m.is_char(boxes[:, 3] - boxes[:, 1])
    if not keep.any():
        return []
    b = boxes[keep]
    return [Region((int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max())),
                   "text", 1.0)]

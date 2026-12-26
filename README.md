# scan-reflow

Reflows scanned books, including mathematics, for reading on a phone: a page
is split into words, formulas and pictures, which are laid out again for a
narrow screen. `PLAN.md` has the state of the work and the quality checks.

## Android app

The APK is under [Releases](https://github.com/ssppkenny/scan-reflow/releases):
for phones with a 64-bit ARM processor and Android 7 or later. It opens DjVu and
PDF files. How it is built: `android/README.md`.

The source code here is under the Apache License 2.0. The APK contains
DjVuLibre and is therefore distributed as a whole under the GNU General Public
License, version 3.

## Origin

The project grew out of an implementation of rectangle enclosure, which the
page segmentation uses to drop enclosed rectangles.

## Rectangle enclosure

Rectangle enclosure via 4D dominance reporting, implementing sections 3–4 of
Gupta, Janardan, Smid & Dasgupta, *"The rectangle enclosure and
point-dominance problems revisited"* (1995).

A rectangle `[l, r] × [b, t]` maps to the point `(l, b, −r, −t)` in ℝ⁴, and
one rectangle encloses another iff the inner rectangle's point dominates the
outer's. After rank normalization (Lemma 2.1), the problem becomes 4D
dominance reporting, solved by divide-and-conquer (Sec. 2.2 / Sec. 4) whose
merge step is a 3D red-blue dominance routine:

- `src/veb.rs` — van Emde Boas tree: `O(log log u)` insert/delete/
  predecessor/successor, `O(u)` space.
- `src/clean.rs` — `Clean` (Sec. 3.1): z-sweep keeping the 2D maximal
  contour of the blue set in the vEB tree, discarding red points dominated
  by a blue point; both sides via the `F` reversal mapping.
- `src/sweep.rs` — `Sweep(R1, B1)` (Sec. 3.2): Step 1 records contour
  updates and the 3D maxima `B1'`; Step 2 sweeps upward, undoing updates
  and reporting pairs from `C_b` candidate lists.
- `src/tdom.rs` — `3Ddom` (Sec. 3.3, Fig. 4): alternate `Clean`/`Sweep`
  until a side is empty.
- `src/fourd.rs` — 4D divide-and-conquer: split by a threshold on the
  fourth coordinate, recurse, merge with `3Ddom` on 3D projections.
- `src/rect.rs` — rectangle/point mapping and normalization.

## Usage

```rust
use enclosure::rect::Rectangle;
use enclosure::find_enclosures;

let rects = [
    Rectangle::new(0.0, 10.0, 0.0, 10.0),
    Rectangle::new(1.0, 9.0, 1.0, 9.0),
];
assert_eq!(find_enclosures(&rects), vec![(0, 1)]);
```

`find_enclosures` returns sorted `(outer, inner)` index pairs. Every
enclosure is reported, including ones sharing a side; identical rectangles
are reported once, with the earlier index as outer.

## Python

The algorithm is also available as a Python extension (`enclosure_py`,
PyO3, in `crates/enclosure-py/`), built with maturin:

```sh
pixi run maturin develop --manifest-path crates/enclosure-py/Cargo.toml
```

```python
import enclosure_py

rects = [(0, 10, 0, 10), (1, 9, 1, 9), (20, 30, 20, 30)]
print(enclosure_py.find_enclosures(rects))  # [(0, 1)]
```

`find_enclosures` takes a sequence of `(l, r, b, t)` rectangles (tuples or
lists of numbers) and returns a sorted list of `(outer, inner)` index
pairs. Raises `ValueError` on a malformed rectangle. The Python tests are
in `tests_py/`.

Note: the pixi env pins Python to 3.14 because PyO3 0.26 supports up to
3.14; bump `pyo3` in `crates/enclosure-py/Cargo.toml` to lift the pin.

## Page segmentation

`page_segmentation` (Python, OpenCV) segments a page image and drops
components enclosed by another one — inner only, no size threshold:

```python
import cv2
from page_segmentation import segment_page

image = cv2.imread("page.png", cv2.IMREAD_GRAYSCALE)
rects = segment_page(image)  # list of (l, r, b, t), exclusive r/t
```

`segment_page` binarizes with Otsu thresholding, finds connected
components via `cv2.connectedComponentsWithStats`, converts each
bounding box to an `(l, r, b, t)` rectangle, and removes every fully
enclosed rectangle using `enclosure_py.find_enclosures`.
`rectangles_from_components`, `filter_enclosed`, and `remove_enclosed`
expose the individual stages. Requires the extension built first
(`pixi run maturin develop ...`); tests in `tests_py/test_segmentation.py`.

### DjVu pages

`page_segmentation.djvu` decodes a page of a `.djvu` book file with the
Cython bindings from
[python-djvulibre](https://github.com/FriedrichFroebel/python-djvulibre)
(PyPI name `djvulibre-python`) and runs the same pipeline on it:

```python
from page_segmentation.djvu import segment_djvu_page, segment_djvu

rects = segment_djvu_page("book.djvu", page_index=0)  # one page
all_pages = segment_djvu("book.djvu")                  # list per page
```

`render_page_grayscale` exposes the decode step alone
(`PixelFormatGrey`, rows/y top-to-bottom, `RENDER_COLOR`, `buffer=None`
→ bytes → `uint8` array). The `djvu.decode` import is lazy, so the rest
of the package works without the binding. Install the binding with
`pixi run djvu-build` (builds against the conda-forge `djvulibre`
3.5.28; needs PyPI access, so run it outside the sandbox). Tests stub
`djvu.decode`; see `tests_py/test_djvu_segmentation.py`.

### Page straightening

`page_segmentation.straighten` straightens a scanned page before
segmentation — quarter turns (90°/180° orientation), fine skew, and
curvature dewarp — implementing the algorithms and constants in
`STRAIGHTEN.md` (numpy + OpenCV only):

```python
from page_segmentation import segment_page, straighten_page

result = straighten_page(image)  # StraightenResult
rects = segment_page(image, straighten=True)  # straightens first
```

`StraightenResult` carries the straightened grayscale `image`,
`quarter_turns`, `skew_deg`, `dewarped`, and `lines_used`. Helpers:
`detect_quarter_turns`, `estimate_skew`, `rotate_image`,
`fit_text_lines`, `dewarp`, and `line_curvature` (per-line peak-to-peak
curvature, in pixels). On `archimedes.djvu` page 23 the median
curvature drops from 8.8 to 0.6 px after dewarping. Tests in
`tests_py/test_straighten.py` and `tests_py/test_straighten_real.py`.

## Reflow prototype app (Flet)

`pixi run app` (or `pixi run app archimedes.djvu`) opens a desktop app:
open a DjVu file, browse pages (buttons, slider, arrow keys), press
**Segment** (or `S`). The left pane shows the straightened page with the
analysis drawn on it (regions by kind, baselines, words, letters numbered
in reading order); the right pane shows the page reflowed for the chosen
width and zoom. The first run downloads the Flet desktop client
(`~/.flet`).

Pipeline per page (`page_segmentation/book.py`, about 0.3 s per page):

1. `straighten_page` (orientation, deskew, dewarp; see `STRAIGHTEN.md`).
2. `layout.py`: PP-DocLayout-S (PaddlePaddle, Apache-2.0, 4.7 MB ONNX,
   fixed 480×480 input, 23 classes, about 15 ms on CPU) via onnxruntime.
   Without the model file the whole text block is one text region.
   Fetch it with `pixi run get-model`.
3. `textlayout.py` + `metrics.py`: **no fixed thresholds**; every
   threshold is measured on the page and on each text region (Docstrum
   style). Character sizes come from the dominant peak of the component-height
   histogram (whole-pixel Freedman–Diaconis bins, deepest valleys on
   either side), letter vs word gaps from Otsu on log gaps to the nearest
   same-row neighbour inside a region, the smear width from the Tukey fence
   of word gaps, the line pitch from the highest autocorrelation peak of
   the row profile ("heartbeat"), and the accent limit from half the
   whitespace between lines. A region set in another font (caption,
   footnote, heading) gets its own statistics. Steps: assign components to
   regions; recover text the detector missed; merge regions holding one
   line (same kind, gutter test by majority of shared lines); give text
   lines back to text regions (an inline formula boxed inside a paragraph
   stays inline); lines by smearing + same-row closure, touching lines
   split at profile valleys, rows closer than half a pitch merged
   (fractions, sub/superscripts: Lin et al. 2013, Aly et al. 2008); words
   by Otsu on log(1+gap/x-height). Reading order: Breuel's rules plus a
   column-evidence rule (a centred formula above a short line is one
   column; a caption under a figure beside the text is a column).
4. `orientation.py`: threshold-free orientation votes (projection score
   for 90°, ragged-right paragraphs for 180°). A book decides once from
   up to 5 sample pages (`BookSession.quarter_turns`); the old per-page
   ink-above/below test flipped 75 of 337 archimedes pages.
5. `reflow.py`: words moved as images (only their own ink), paragraphs
   continue across detector boxes (a line starts a paragraph when it is
   indented by more than a word space or when its first word would have
   fitted on the previous line), justified greedy line breaking; blocks
   for pictures/formulas/tables. The paper is turned white (tile medians
   of paper pixels, two pitches wide; pictures by the global paper level),
   so formula blocks have no grey background.

6. Straightening measures skew and curvature on text only: `BookSession`
   passes the layout model's text boxes to `straighten_page(text_boxes=…)`
   (as doctr's `estimate_orientation` uses only detected text), so photos
   and drawings no longer tilt a straight page. Dewarp applies only the
   model the data supports: flat / tilt / curved, chosen by BIC over the
   fitted lines, so flat scans are not wobbled.
7. Lines stay inside their column (median of the outer halves of line
   starts and ends; glyphs beyond it by more than the word-gap fence are
   picture fragments or scan borders), and letter-spaced words
   ("в е р ш и н а х") are joined: runs of word gaps that are low
   outliers (Tukey) relative to their line's median space.
8. DjVu pages without an image layer (blank pages in a scan) render as
   white pages, as `ddjvu` does.

Verified on `archimedes.djvu` (all 337 pages), `dvurog.djvu`,
`dvurog1.djvu` (two scans of a Russian math book with illustrations,
up to 600 dpi) and `Journey.djvu` (English, figures and formulas): no
errors, every word placed exactly once, 0.4–2 s per page depending on
resolution.

Known limits: hyphenated words stay split ("кла- няясь"); verse is
detected as a `formula` block and copied as an image; the straightening
module (`STRAIGHTEN.md`) still uses its specified constants.

## Running

```sh
pixi run test        # full Rust test suite
pixi run enclosure   # demo binary on a fixed set of rectangles
pixi run test-py     # build the Python extension and run pytest
pixi run marimo run notebooks/enclosure_demo.py   # interactive demo
pixi run marimo check notebooks/enclosure_demo.py # validate the notebook
```

## Complexity and deviations

The paper's main result (Theorem, Sec. 4) is: 4D dominance reporting in
`O(n log n log log n + k log log n)` time and `O(n)` space, where `k` is
the number of reported pairs — **not** `O((n + k) log² n)` (an earlier
version of this README stated the latter; it was wrong).

### Proof sketch (reduction to the paper's lemmas, plus an audit)

This is a proof by reduction, not a machine-checked one: each routine
implements exactly the paper's procedure, so the paper's charging
arguments apply, provided the implementation adds no extra asymptotic
work. The audit that establishes this:

- **vEB** (`veb.rs`): recursion depth is `log log u` with `O(1)` work per
  level — insert/delete no longer do a full `contains` walk per level
  (that was `O((log log u)²)`), and clusters are allocated lazily, so
  `VEB::new` is `O(1)` (an eagerly allocated root `Vec` of `sqrt(u)`
  pointers per merge would have cost `O(n · sqrt(n))` overall).
  Insert/delete/predecessor/successor are `O(log log u)`.
- **`Clean` / `Sweep`** (`clean.rs`, `sweep.rs`): the contour's `y_of_x`
  and the sweep's `C_b` lists are `HashMap`s, not `Vec`s of size `u` —
  an `O(u)` allocation per merge call would have made the recursion
  `O(n · u) = O(n²)`. `F`-mapping reuses the input's decreasing-`z`
  order by reversing (`O(m)`), not re-sorting (`O(m log m)`).
  All other steps are the paper's sweeps, so Lemmas 3.1/3.2 and the
  `Sweep` lemma give `O((n + k') log log u)` for `3Ddom`
  (Theorem 3.3), via the paper's `n_i ≤ 2k_i` charging.
- **4D recursion** (`fourd.rs`): split by median fourth coordinate
  (`select_nth_unstable`, `O(m)`), recurse, merge with `3Ddom`.
  `T(n) = O(n log log n) + 2T(n/2)` solves to
  `O(n log n log log n)`, plus `O(log log n)` per reported pair, as in
  Sec. 4. The `HashMap`s that lift 3D results to 4D points cost
  expected `O(1)` per pair; subproblem clones cost `O(n log n)` total,
  absorbed by the main term.
- **Normalization** (`rect.rs`): four sorts, `O(n log n)`, absorbed.

### Measured constants

`examples/scaling.rs` times `dominance_pairs` in release mode on two
families and reports `time / (n log₂n log₂log₂n + k log₂log₂n)` — the
ratio that should stabilise if the bound holds with constant `C`.
Measured on an Apple M5 Pro, rustc 1.99.0, `pixi run cargo run --release
--example scaling`:

- Antichain (`k = 0`): ratio falls from `4.3e-8` s at `n = 400` to
  `2.5e-8` s at `n = 12 800`; doubling slope ≈ 1.05–1.12 (the
  `n log n log log n` prediction is a local slope slightly above 1,
  not 2 — no hidden quadratic term).
- Random permutations (`k ≈ n²/32`): ratio ≈ `3.0–3.7e-8` s for
  `n = 400…3200`, stable as `k` grows.

So `C ≈ 2.5–3.0 × 10⁻⁸` seconds per unit of the bound on that machine
in release mode (about `3×10⁻⁸` for the output-sensitive `k` term).
These constants are empirical and machine-dependent; the asymptotic
claim is the proof sketch above.

### Deviations from the paper's bound

- **Sorted output.** `find_enclosures` returns pairs *sorted*, which
  costs `Θ(k log k)` (comparison sorting lower bound). Its bound is
  therefore `O(n log n log log n + k log k)`; the unsorted core
  `fourd::dominance_pairs` achieves the paper's bound.
- **Expected, not worst-case.** All `HashMap` costs are expected
  `O(1)` (Rust's randomly-keyed hash). An adversarial hash-collision
  attack breaks the bound in the worst case; the paper's bound is
  recovered in expectation.
- **Space.** Peak space is `O(n log log n + k)` (lazy vEB nodes per
  merge, recursion clones, output), not the paper's `O(n)`, which
  assumed one eagerly built, shared empty vEB tree.
- **Universe rounding.** The vEB universe is rounded up to a power
  of four (except leaf 2) so `universe == sqrt²` exactly; the paper
  assumes such a universe without comment.
- **Distinctness.** Input points are distinct after normalization
  (guaranteed by rank normalization for distinct coordinates;
  identical rectangles are handled by the stable tie-breaking
  described above).

Correctness is verified by randomized differential tests against brute
force at every level (vEB vs. `BTreeSet`; `Clean`, `Sweep`, `3Ddom`,
4D dominance, and `find_enclosures` vs. brute force).

## License

Apache License 2.0, see [LICENSE](LICENSE). The page layout model
(PP-DocLayout-S) is downloaded separately and is also under Apache 2.0.

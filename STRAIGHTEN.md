# Page straightening: orientation, deskew, dewarp

Specification for a new module `page_segmentation/straighten.py`. It
straightens a scanned book page before `segment_page` runs, so the
connected-component rectangles are axis-aligned. Every algorithm and
number in this document was prototyped and measured on synthetic pages
and on `archimedes.djvu` (pages 1, 23, 41, 81) before it was written
down. Use the constants as given; do not invent other ones.

## Rules

- Use only **numpy and OpenCV (`cv2`)**. Do not add scipy, scikit-image
  or any other dependency: the pixi environment does not have them and
  package downloads are blocked by the sandbox.
- Input images are `uint8` grayscale arrays `(H, W)`, dark ink on a
  light background. Reuse `_to_grayscale` from
  `page_segmentation/__init__.py` for BGR input.
- Image coordinates: `x` = column (to the right), `y` = row (downwards).
- Angles are in **degrees**. A positive angle means counter-clockwise
  (CCW) on screen, the same convention as `cv2.getRotationMatrix2D`.
- Every public function gets a docstring and a test in
  `tests_py/test_straighten.py`. Run all tests with `pixi run test-py`.
- Work through the plan at the end one step at a time. Run that step's
  check and only start the next step when it passes.

## Shared building blocks

### Binarization

```python
_, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
```

`ink` is 255 where there is ink.

### Character components

```python
n, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
stats, centroids = stats[1:], centroids[1:]          # drop background label 0
h = stats[:, cv2.CC_STAT_HEIGHT]
mh = float(np.median(h))                              # typical character height
keep = (h >= 0.3 * mh) & (h <= 3 * mh) & (stats[:, cv2.CC_STAT_AREA] >= 4)
```

`mh` (median component height) sets the scale of every threshold below.
If fewer than 20 components survive the filter, the page has no usable
text. Every estimator then returns its neutral value: angle `0.0`, no
rotation, no dewarp.

### Text-line blobs

Dilate the ink horizontally so the letters of each line merge into one
blob, without merging neighbouring lines:

```python
kw = int(2 * mh) | 1                                  # odd kernel width
merged = cv2.dilate(ink, np.ones((1, kw), np.uint8))  # kernel height is 1!
n, lab, st, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
lines = [i for i in range(1, n) if st[i, 2] >= 10 * mh and st[i, 3] <= 3 * mh]
```

## 1. Coarse orientation: 0°, 90°, 180° or 270°

### 1a. Upright or sideways (90° test)

Let `S(px, py)` be the best projection score (section 2) over
θ ∈ [-15°, 15°] with step 0.5°, computed on the component **centroids**.

```
ratio90 = S(cx, cy) swapped as S(cy, cx)  /  max(S(cx, cy), 1)
```

Swapping the coordinates is the same as rotating the page by 90°.
- If `ratio90 > 2.0`, the text runs vertically: rotate the page with
  `np.rot90(img, 1)` (CCW) and continue. Step 1b fixes the case where
  CW was the right direction.
- Measured values: upright pages 0.15–0.24; pages turned by 90° 3.98–5.9.

### 1b. Upside down (180° test)

Run this after deskew (section 2), so the text lines are horizontal.
Latin and Cyrillic text has more ink above the main letter body
(ascenders, capitals, accents) than below it (descenders). For each
text-line blob from the shared building blocks:

```python
x, y, w, h = st[i, :4]
m = (lab[y:y+h, x:x+w] == i) & (ink[y:y+h, x:x+w] > 0)
prof = m.sum(axis=1)                                  # ink per row
band = np.nonzero(prof >= 0.5 * prof.max())[0]       # x-height band
above += prof[:band[0]].sum()
below += prof[band[-1] + 1:].sum()
```

- `ratio180 = below / max(above, 1)`
- If `ratio180 > 1.15`, rotate by 180° (`np.rot90(img, 2)`). Otherwise
  leave the page as it is.
- Measured values: English text upright 0.24, flipped 4.15. Russian
  book page upright 0.75, flipped 1.33, so the margin is small for
  Cyrillic. Never flip a page when `ratio180` is between 0.87 and 1.15.

## 2. Fine skew: projection-profile maximization

The idea: project the text points onto the vertical axis of a rotated
coordinate system. When the angle matches the text lines, all points
of one line fall into the same few histogram bins, so the histogram is
as peaked as it gets.

1. Points: the **bottom centre** of every kept character component,
   `px = left + width / 2` and `py = top + height`. Bottom centres lie
   on the text baseline.
2. Score of an angle θ:
   ```python
   t = np.deg2rad(theta)
   yp = py * np.cos(t) - px * np.sin(t)
   hist = np.bincount(np.round(yp - yp.min()).astype(np.int64))
   score = float((hist.astype(np.float64) ** 2).sum())
   ```
3. Coarse search: θ from −15 to +15 in steps of 0.5. Fine search:
   ±0.5 around the coarse best, in steps of 0.02.
4. The best θ = α is the slope of the text lines (`y = y0 + x·tan α`).
   The **correction angle is +α**: pass it to `rotate_image`.
5. Measured accuracy: |error| ≤ 0.06° for skews from −14° to +14° on
   synthetic pages and 0.02° on archimedes.djvu page 23. That page's own
   skew is −0.40°. Runtime is a few milliseconds.

`rotate_image(img, angle_deg, expand=True)` rotates around the centre
and enlarges the canvas so no corner is cut off:

```python
h, w = img.shape[:2]; c = (w / 2, h / 2)
M = cv2.getRotationMatrix2D(c, angle_deg, 1.0)
cos, sin = abs(M[0, 0]), abs(M[0, 1])
nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
M[0, 2] += nw / 2 - c[0]; M[1, 2] += nh / 2 - c[1]
out = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=255)
```

(For a BGR image use `borderValue=(255, 255, 255)`.)

## 3. Dewarp: straighten curved text lines

Book pages bend near the spine, so text lines become curves. The model:
every text line *i* is a quadratic in normalized x, and the output
image moves each point vertically so that line *i* becomes the straight
row `y0_i`. Only vertical displacement is modelled. Horizontal
stretching and perspective are out of scope (see "Not in scope").

### 3a. Sample each text line

For each text-line blob, walk along it in windows of
`step = max(4, round(mh))` columns. In each window take the **median y
of the ink pixels** that belong to that blob:

```python
m = (lab[y:y+h, x:x+w] == i) & (ink[y:y+h, x:x+w] > 0)
for c in range(0, w - step + 1, step):
    r = np.nonzero(m[:, c:c+step])[0]
    if len(r) >= 3:
        xs.append(x + c + step / 2); ys.append(y + float(np.median(r)))
```

Keep a line only if it has at least 6 samples. Do **not** use the
midpoint of the blob's top and bottom: superscripts and accents pull it
off. In the prototype that midpoint produced coefficient outliers
10× too large.

### 3b. Fit each line robustly

- Text block extent: `xmin` and `xmax` over all samples. Then
  `xc = (xmin + xmax) / 2`, `span = (xmax - xmin) / 2`, and the
  normalized coordinate is `u = (x - xc) / span`, which lies in [-1, 1].
- Use only **long lines**: `xs.max() - xs.min() >= 0.5 * span`. Short
  last lines of paragraphs carry no curvature information.
- Robust fit, 3 rounds: `co = np.polyfit(u[keep], ys[keep], 2)`. Then
  `keep = |ys - polyval(co, u)| <= max(0.25 * mh, 1.0)`. Reject the line
  if fewer than 5 samples are kept, or if the RMS of the kept residuals
  is greater than `0.15 * mh`.
- For each accepted line store `(y0, a, b)`, where `y0 = polyval(co, 0)`
  and `co = [a, b, y0]`, i.e. `y(u) = a·u² + b·u + y0`. Sort the rows by
  `y0`.
- Use degree **2**. Degree 3 was tested and is unstable: it produced
  displacements of more than 600 px.

### 3c. Reject outlier lines

For each coefficient (a, then b) compare every line with the median of
a 5-line window. The window is clamped at the ends, **not padded**:
padding at the edge repeats the edge line, which then always agrees
with itself.

```python
n = len(C); lo = np.clip(np.arange(n) - 2, 0, max(n - 5, 0))
med = np.array([np.median(C[l:l+5, k]) for l in lo])
dev = np.abs(C[:, k] - med)
tol = max(1.0, 3 * 1.4826 * np.median(dev))
good &= dev <= tol
```

If fewer than **5** lines remain, do not dewarp: return the input
unchanged and report `dewarped=False`.

### 3d. Displacement field and remap

For every output row y, interpolate the coefficients linearly between
neighbouring lines. Beyond the first and last line, `np.interp` keeps
them constant, which is what we want. Clamp u to [-1, 1] so the margins
are not extrapolated.

```python
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
u = np.clip((xx - xc) / span, -1, 1)
rows_y = np.arange(H, dtype=np.float64)
a_y = np.interp(rows_y, Y0, A).astype(np.float32)[:, None]
b_y = np.interp(rows_y, Y0, B).astype(np.float32)[:, None]
D = a_y * u**2 + b_y * u
out = cv2.remap(img, xx, yy + D, cv2.INTER_CUBIC, borderValue=255)
```

Why `+D`: output pixel `(x, y0_i)` must take the source pixel on the
curve, `(x, y0_i + a·u² + b·u)`. The term `b` also removes any skew
left over from section 2.

Measured results: per-line peak-to-peak deviation of the fitted curve,
median over the long lines:

| page | before | after | largest shift |
|---|---|---|---|
| synthetic, known warp | 20.3 px | 0.54 px | — |
| archimedes p. 23 | 8.6 px | 0.35 px | 9.5 px |
| archimedes p. 41 | 2.8 px | 0.52 px | 7.0 px |
| archimedes p. 81 | 14.8 px | 0.37 px | 11.2 px |
| flat synthetic page | — | — | 2.2 px |
| archimedes p. 1 (title page) | no lines | unchanged | — |

Runtime is about 0.15 s for a 1849×2450 page.

## Public API (`page_segmentation/straighten.py`)

```python
@dataclass(frozen=True)
class StraightenResult:
    image: np.ndarray          # straightened grayscale page
    quarter_turns: int         # CCW quarter turns applied in step 1 (0..3)
    skew_deg: float            # correction angle applied in step 2
    dewarped: bool             # False if too few lines (or dewarp=False)
    lines_used: int            # lines kept after 3c (0 if not dewarped)

def estimate_skew(image, max_angle=15.0) -> float          # correction angle (section 2)
def rotate_image(image, angle_deg, expand=True) -> np.ndarray
def detect_quarter_turns(image) -> int                     # 0, 1, 2 or 3; uses 1a + deskew + 1b
def fit_text_lines(image) -> list[tuple[float, float, float]]   # accepted (y0, a, b), sorted
def dewarp(image) -> tuple[np.ndarray, bool, int]          # (image, dewarped, lines_used)
def straighten_page(image, *, fix_orientation=True, max_skew=15.0,
                    do_dewarp=True) -> StraightenResult
def line_curvature(image) -> list[float]                   # per-line peak-to-peak px; for tests
```

`straighten_page` order: (1a) 90° check → deskew → (1b) 180° check →
deskew again if it flipped → dewarp. Also export `straighten_page` from
`page_segmentation/__init__.py`. Add `segment_page(image,
connectivity=8, straighten=False)`: when `straighten=True` it runs
`straighten_page` first and segments `result.image`. The default stays
`False`, so the existing tests do not change.

`line_curvature`: sample and robust-fit as in 3a and 3b (long lines
only), but with u centred on each line itself:
`u = (xs - xs.mean()) / span`. For every accepted line return
`f.max() - f.min()`, where `f = np.polyval(co, u)` is evaluated at that
line's samples.

## Test data helpers (in the test file)

Synthetic page: 1600×1200 white image, 28 lines spaced 48 px apart,
starting at y = 120 and x = 100. Fill the lines with random words from a
fixed English sentence (`np.random.default_rng(0)`), drawn with
`cv2.putText(img, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2,
cv2.LINE_AA)`, and a gap of 18 px between words. Stop a line when the
next word would pass `W - 100`.

Known warp:

```python
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); u = (xx - W / 2) / W
g = (60 * u**2 * (0.5 + yy / H) + 25 * u).astype(np.float32)
warped = cv2.remap(page, xx, yy - g, cv2.INTER_CUBIC, borderValue=255)
```

## Plan

Do the steps in order, one at a time. Tick each one here when its
check passes, and add the same steps to `PLAN.md` as
"## Page straightening", steps 21+.

- [x] 1. `estimate_skew` + `rotate_image`. Tests: for a in
      [-10, -3.7, -0.4, 0, 2.5, 8, 14], rotating the synthetic page by
      `a` gives `|estimate_skew(rotated) + a| < 0.1`. A blank page
      returns 0.0.
  Check: `pixi run test-py`
- [x] 2. `detect_quarter_turns`. Tests: the synthetic page and its
      `np.rot90(page, k)` for k = 1, 2, 3, plus a version rotated by 90°
      and then by 5°: applying the returned turns restores the
      upright page.
  Check: `pixi run test-py`
- [ ] 3. `fit_text_lines`, `dewarp`, `line_curvature`. Tests: the median
      of `line_curvature(warped)` is > 15 and the median of
      `line_curvature(dewarp(warped)[0])` is < 1.5. On a flat page,
      dewarp shifts no pixel by more than 3 px (expose the maximum
      shift via a private helper, or compare images). A blank page
      returns `dewarped=False` and the unchanged image.
  Check: `pixi run test-py`
- [ ] 4. `straighten_page` + `StraightenResult` + `segment_page(...,
      straighten=True)`. Test: synthetic page, warped, then rotated 7°
      and turned 180°. After `straighten_page`: `quarter_turns`
      restores the orientation, `|skew_deg|` is about 7, `dewarped` is
      True and the median of `line_curvature` is < 1.5.
  Check: `pixi run test-py`
- [ ] 5. Real-file tests (skip if the DjVu binding or `archimedes.djvu`
      is missing, like `tests_py/test_djvu_segmentation.py`): on page
      index 22, `estimate_skew(rotate_image(p, 3.3)) - estimate_skew(p)`
      is within 0.15 of −3.3, and the median of `line_curvature`
      drops from > 5 to < 1.0 after `dewarp`. Page index 0 (the title
      page) returns `dewarped=False`.
  Check: `pixi run test-py`
- [ ] 6. Marimo notebook cell: page 23 before and after
      `straighten_page`, side by side, with the sampled line points
      drawn over the original image. Docs: a README section and a
      CLAUDE.md note.
  Check: `pixi run marimo check notebooks/enclosure_demo.py && pixi run python notebooks/enclosure_demo.py`

## Not in scope (possible later work)

- **Horizontal stretch and perspective** (phone photos): a 3D page
  model, a camera pose plus a cubic page surface fitted with an
  optimizer, as in Matt Zucker's *page_dewarp*. It needs
  `scipy.optimize`.
- **Crumpled pages** or pages without text lines: neural dewarpers
  (DocTr, UVDoc). They need PyTorch.
- **Multi-column pages** whose columns bend differently: run the dewarp
  per column after a first segmentation pass.

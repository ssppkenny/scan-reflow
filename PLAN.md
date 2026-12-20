# Plan

Goal: Pixi-managed Rust project implementing rectangle enclosure via the
sections 3–4 algorithms in `Enclosure.tex` (vEB tree, `Clean`/`Sweep`/
`3Ddom` for 3D red-blue dominance, then 4D divide-and-conquer), verified
against brute force.

- [x] 1. Scaffold pixi + Cargo project: `pixi.toml` with a `test` task
      (`cargo test`), crate `enclosure`, smoke test.
  Check: `pixi run test`
- [x] 2. Rectangle ↔ 4D point mapping and normalization (Lemma 2.1):
      rank each coordinate, preserving dominance, distinct per coordinate.
  Check: `pixi run test`
- [x] 3. van Emde Boas tree on universe `U` (Sec. 3 preamble): recursive
      √u decomposition, insert/delete/predecessor/successor in
      `O(log log u)`, `O(u)` space.
  Check: `pixi run test`
- [x] 4. `Clean` (Sec. 3.1): z-sweep maintaining the 2D maximal contour
      in the vEB tree; clean red w.r.t. blue and both sides via the `F`
      reversal mapping.
  Check: `pixi run test`
- [x] 5. `Sweep(R1, B1)` (Sec. 3.2): Step 1 finds 3D maxima `B1'`,
      Step 2 upward sweep with `C_b` candidate lists reports all pairs
      with maximal blue points.
  Check: `pixi run test`
- [x] 6. `3Ddom(R, B)` loop (Sec. 3.3, Fig. 4): alternate `Clean`/`Sweep`
      (with `F`) until a side is empty.
  Check: `pixi run test`
- [x] 7. 4D divide-and-conquer (Sec. 4 / Sec. 2.2): split by median 4th
      coordinate, recurse, merge with `3Ddom`.
  Check: `pixi run test`
- [x] 8. Public API `find_enclosures(rectangles)`, CLI demo binary, README.
  Check: `pixi run test && pixi run enclosure`

## Python extension (PyO3)

- [x] 9. Add `python` + `maturin` to the pixi env; scaffold workspace member
      `crates/enclosure-py` (PyO3, cdylib) exposing `find_enclosures` for
      `(l, r, b, t)` tuples; build with `maturin develop`.
  Check: `pixi run python -c "import enclosure_py; print(enclosure_py.find_enclosures([(0, 10, 0, 10), (1, 9, 1, 9)]))"`
- [x] 10. Python tests (`pytest`, brute-force differential) + pixi task
      `test-py` that builds the extension then runs pytest.
  Check: `pixi run test-py`
- [x] 11. Document the Python extension in README.md and record Python /
      maturin facts in CLAUDE.md.
  Check: `pixi run test && pixi run test-py`

## Marimo notebook

- [x] 12. Install `marimo` and `matplotlib` into the pixi env.
  Check: `pixi run python -c "import marimo, matplotlib; print(marimo.__version__, matplotlib.__version__)"`
- [x] 13. Marimo notebook `notebooks/enclosure_demo.py` (per
      marimo-team/skills): rectangle→point mapping, sample enclosures via
      `enclosure_py`, matplotlib plots, interactive random-rectangle demo
      checked against brute force.
  Check: `pixi run maturin develop --manifest-path crates/enclosure-py/Cargo.toml && pixi run marimo check notebooks/enclosure_demo.py && pixi run python notebooks/enclosure_demo.py`
- [x] 14. Document the notebook in README.md and record marimo facts in
      CLAUDE.md.
  Check: `pixi run marimo check notebooks/enclosure_demo.py`

## Page segmentation application

- [x] 15. Add opencv to pixi; `page_segmentation` module: connected
      components (Otsu binarization, `connectedComponentsWithStats`)
      -> `(l, r, b, t)` rectangles; drop every fully enclosed rectangle
      (inner only, no size threshold) via `enclosure_py.find_enclosures`.
  Check: `pixi run test-py`
- [x] 16. Document the segmentation module in README.md and record
      opencv facts in CLAUDE.md.
  Check: `pixi run test-py && pixi run test`

## DjVu page segmentation

- [x] 17. `page_segmentation/djvu.py`: lazy `djvu.decode` import;
      `render_page_grayscale` (PixelFormatGrey, rows/y top-to-bottom,
      RENDER_COLOR, buffer=None -> bytes) and `segment_djvu_page` on top
      of `segment_page`.
  Check: `pixi run test-py`
- [x] 18. Tests `tests_py/test_djvu_segmentation.py` with a stubbed
      `djvu.decode`: nested frames removed, page-index validation,
      missing-binding ImportError.
  Check: `pixi run test-py`
- [x] 19. Docs: README DjVu section + `djvu-build` pixi task (user-run;
      PyPI blocked in the sandbox); CLAUDE.md env note.
  Check: `pixi run test-py && pixi run test`

## DjVu demo in the notebook

- [x] 20. Marimo notebook: page 23 (1-based, index 22) of
      `archimedes.djvu` — decode via `render_page_grayscale`, stats
      (components / kept / removed), overlay plot of component bounding
      boxes (kept green, enclosed red dashed). Graceful message if the
      binding or file is absent.
  Check: `pixi run marimo check notebooks/enclosure_demo.py && pixi run python notebooks/enclosure_demo.py`

## Page straightening

- [x] 21. `estimate_skew` + `rotate_image` (STRAIGHTEN.md §2): projection-
      profile maximization on bottom centres; coarse 0.5° then fine 0.02°.
      Check: `pixi run test-py`
- [x] 22. `detect_quarter_turns` (STRAIGHTEN.md §1): 90° projection-ratio
      test, deskew, 180° ascender/descender test.
      Check: `pixi run test-py`
- [x] 23. `fit_text_lines`, `dewarp`, `line_curvature` (STRAIGHTEN.md §3):
      per-line quadratic fits, outlier rejection, vertical remap.
      Check: `pixi run test-py`
- [x] 24. `straighten_page` + `StraightenResult` + `segment_page(...,
      straighten=True)`.
      Check: `pixi run test-py`
- [x] 25. Real-file tests on `archimedes.djvu` (skip if binding/file
      missing): skew recovery on page 23, dewarp curvature drop, title
      page not dewarped.
      Check: `pixi run test-py`
- [x] 26. Marimo notebook: pages 327/328 before/after `straighten_page`
      side by side (user override: 327/328 instead of 23); README +
      CLAUDE.md docs.
      Check: `pixi run marimo check notebooks/enclosure_demo.py && pixi run python notebooks/enclosure_demo.py`

## DjVu reflow prototype app (Flet)

- [x] 27. `layout.py`: PP-DocLayout-S ONNX detector (480 px input, NMS
      in graph), nested-duplicate removal, model-free fallback region.
      Check: `pixi run test-py`
- [x] 28. `textlayout.py`: regions -> lines -> words -> glyphs in reading
      order; missed-text recovery, line-sharing region merge (gutter
      test), heartbeat line pitch + split of touching lines, dot/accent
      merge, speck removal, word gaps by histogram valley, XY-cut, JSON.
      Check: `pixi run test-py`
- [x] 29. `reflow.py`: paragraph detection, greedy justified word reflow
      at width/zoom, blocks for non-text, furniture skipped; `render`
      copies only each word's own ink.
      Check: `pixi run test-py`
- [x] 30. `book.py` (`BookSession`, overlay, cache) + `DjvuDocument`;
      Flet app `app/main.py` (open, browse, Segment in a thread, overlay
      toggles, width/zoom sliders); `pixi run app`, `pixi run get-model`;
      README + CLAUDE.md.
      Check: `pixi run test-py && pixi run app archimedes.djvu`
- [x] 31. Measured thresholds (`metrics.py`), per-region statistics for
      other fonts, line-sharing merge by kind + majority gutter test,
      inline blocks returned to text, math line merging, Breuel +
      column-evidence reading order, paragraph continuation across boxes,
      paper whitening, document-level orientation (`orientation.py`).
      Check: `pixi run test-py` + full-book regression (337 pages)
- [x] 32. Tested on dvurog/dvurog1/Journey: blank DjVu pages render white;
      skew/dewarp measured on detected text only (doctr idea); dewarp
      degree by BIC; lines trimmed to their column; letter-spaced words
      joined; pictures never give pieces to text lines; lone corner marks
      are not text.
      Check: `pixi run test-py` + sampled regression on all four books


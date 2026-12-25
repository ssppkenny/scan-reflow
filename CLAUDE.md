# new_enclosure

Rust implementation of the rectangle-enclosure / 4D-dominance algorithms
from `Enclosure.tex` (Gupta, Janardan, Smid, Dasgupta, 1995), sections 3–4.

## Environment

- Git repository, branch `main` (initial commit `88bcd70`).
- Spec source: `Enclosure.tex` (863 lines, a local transcription of the paper, not in git) — read it before implementing
  a section; do not guess algorithm details from memory.
- `pixi` 0.87.0 at `/opt/homebrew/bin/pixi` — task runner / workspace.
- `rustc` / `cargo` 1.99.0 via rustup at `~/.cargo/bin`
  (pixi tasks call `cargo` directly; no pixi-managed Rust toolchain yet).
- Once scaffolded: run tests with `pixi run test` (`cargo test`).
- Python 3.14.11 (pixi, pinned `<3.15` — PyO3 0.26 supports up to 3.14),
  maturin 1.16.0, pytest 9.2, pip 26.3.1.
- Python extension: workspace member `crates/enclosure-py` (PyO3 0.26,
  cdylib `enclosure_py`). Build with
  `pixi run maturin develop --manifest-path crates/enclosure-py/Cargo.toml`;
  test with `pixi run test-py` (`tests_py/`).
- crates.io / index.crates.io are blocked by the sandbox network
  allowlist (managed settings override `/sandbox`). Builds needing *new*
  crates must be run by the user with `! <command>`; builds with all
  deps cached in `~/.cargo/registry` work offline
  (`CARGO_NET_OFFLINE=true`).
- Marimo 0.26.1 + matplotlib 3.11.2 in the pixi env; demo notebook
  `notebooks/enclosure_demo.py` (authored per
  github.com/marimo-team/skills `marimo-notebook` skill: `@app.cell`
  functions, widgets shown always). No PEP 723 header on purpose: pixi is
  the only environment, and a header would make marimo spawn a uv venv
  without the locally built `enclosure_py`. Validate with
  `pixi run marimo check notebooks/enclosure_demo.py`; execute headlessly
  with `pixi run python notebooks/enclosure_demo.py` (needs the extension
  built first).
- OpenCV 5.1.0 (conda-forge `opencv`) + numpy 2.5.5 in the pixi env.
  Page-segmentation application: `page_segmentation/` package (Otsu
  binarization + `cv2.connectedComponentsWithStats` -> `(l, r, b, t)`
  rectangles, exclusive `r`/`t`; drop fully enclosed rectangles, inner
  only, via `enclosure_py.find_enclosures`). Root `conftest.py` puts the
  project root on `sys.path` for pytest. Tests: `tests_py/test_segmentation.py`.
- DjVu: conda-forge `djvulibre` 3.5.28 + `cython` 3.3.2 in the pixi env.
  `djvulibre-python` (python-djvulibre, Cython, needs DjVuLibre >= 3.5.26)
  is NOT a pixi dep; install with `pixi run djvu-build` (user-run: PyPI
  blocked in the sandbox). That task prepends
  `$PWD/.pixi/envs/default/lib/pkgconfig` to `PKG_CONFIG_PATH` (pixi does
  not set it; headers at `.pixi/envs/default/include/libdjvu/ddjvuapi.h`)
  and uses `pip install --no-build-isolation`. Requires the `setuptools`
  pixi dep (djvulibre-python 0.9.3's legacy build backend). Installed and
  verified 2026-12-20: `segment_djvu_page("archimedes.djvu", 0)` matches
  the `ddjvu -format=pgm` oracle exactly (127 kept). `page_segmentation/djvu.py`
  lazily imports `djvu.decode`: `Context`/`FileURI`/`new_document`,
  `pages[i].decode(wait=True)`, `PageJob.render(RENDER_COLOR, rect, rect,
  PixelFormatGrey(bpp=8) rows/y top-to-bottom, row_alignment=1,
  buffer=None)` returns `width*height` bytes. Tests stub `djvu.decode`
  plus real-file tests that skip if the file/binding is absent:
  `tests_py/test_djvu_segmentation.py`.
- Page straightening: `page_segmentation/straighten.py` implements
  `STRAIGHTEN.md` (read it first; use its constants, numpy + OpenCV
  only): quarter turns (`detect_quarter_turns`), projection-profile
  deskew (`estimate_skew`/`rotate_image`), quadratic text-line fits +
  remap dewarp (`fit_text_lines`/`dewarp`/`line_curvature`), and
  `straighten_page` -> frozen `StraightenResult`; `segment_page(...,
  straighten=True)` runs it first. Verified 2026-12-20 on
  `archimedes.djvu`: page 23 median curvature 8.8 -> 0.6 px, pages
  327/328 10.6 -> 0.54 / 6.0 -> 0.70 px. Tests:
  `tests_py/test_straighten.py`, `tests_py/test_straighten_real.py`.
  Notebook demo: pages 327/328 before/after in
  `notebooks/enclosure_demo.py` (last two cells).
- Reflow prototype app (2026-12-20): `pixi run app [book.djvu]`
  (`app/main.py`, Flet 1.1.4 from conda-forge + `flet-desktop` 1.1.4 from
  PyPI; the desktop client is downloaded to `~/.flet` on first run).
  Flet 1.x API: `ft.run(main)`, `FilePicker` goes in `page.services` and
  `await picker.pick_files(...)` returns files with `.path`,
  `ft.Image(src=bytes)`, `page.run_thread(fn)`. Logic is UI-free in
  `page_segmentation/book.py` (`BookSession`); pipeline modules
  `layout.py` (ONNX detector + fallback), `textlayout.py`
  (`analyze_page` -> `PageLayout`, label map), `reflow.py`
  (`reflow`, `render`). `DjvuDocument` in `djvu.py` keeps a document open.
  Layout model: `models/pp_doclayout_s/pp_doclayout_s.onnx` (community
  paddle2onnx export `stefanj0/PP-DocLayout-S-ONNX`, Apache-2.0, sha256
  33688dbe...; inputs `image` [1,3,480,480] plain resize + ImageNet norm,
  `scale_factor` [480/H, 480/W]; output rows [cls, score, x0, y0, x1, y1]
  in page pixels, NMS inside). Not in git; `pixi run get-model`.
  onnxruntime 1.32.0 is a conda-forge dep. Tests:
  `tests_py/test_reflow_pipeline.py`.
- Segmentation thresholds (2026-12-20): user requirement "no hardcoded
  constants, robust for mathematical books". Thresholds come from
  `page_segmentation/metrics.py` (`PageMetrics`: char range, Otsu
  letter/word split on log gaps, Tukey word-gap fence, autocorrelation
  pitch); only definitional numbers remain (half overlap = same row,
  majority, Tukey 1.5 IQR) plus model/presentation parameters (detector
  score threshold, reflow margin/max_stretch/block_gap). Orientation:
  `page_segmentation/orientation.py`, decided per document in
  `BookSession`. Regression check: run every archimedes page through
  `BookSession.segment` + `reflow` and compare placed words with the
  layout's words (was clean on all 337 pages). Papers used:
  `~/Downloads/books/segmentation/*.pdf`, `document_layout/` (34 PDFs incl.
  two subfolders; math lines: Lin et al. ICDAR 2013, Aly/Uchida/Suzuki
  2008).

- EPUB regression check (2026-12-21): `pixi run check-epub` compares the
  dvurog.djvu reflow (Tesseract OCR of each reflowed paragraph) with the
  OCRed `dvurog.epub`; report in `reports/epub_check/report.md`. Use it
  after layout changes instead of asking the user to re-test whole books.
  See PLAN.md step 34 for the EPUB's known noise.
- Lost-ink check (2026-12-21): `pixi run check-lost [--book X.djvu]
  [--pages ...]` checks that every ink component of a page reaches the
  reflow (a placed word's components, or inside a placed block's box);
  page furniture, specks (below the Otsu split of glyph sizes, 1-px
  slivers), page-edge and margin ink are counted apart. Report and crops
  of lost groups in `reports/lost_check/`. Run it with check-epub after
  layout changes; compare layouts, not only verdicts.
- All checks with baselines (2026-12-22): `pixi run check-all [--books a.djvu,b.djvu]
  [--checks lost,neighbours,epub,phone,order] [--pages ...] [--jobs 1] [--save-baseline]` runs the
  checks one after another (default one worker: the user wants the machine quiet), keeps
  per-page results in `reports/check_all/<book>/`, and reports only pages whose badness
  changed against `reports/baselines/<book>/`. check-epub runs only where `<book>.epub` exists.
  check-phone (2026-12-23) reflows at half the page width and counts loose rows,
  shrunk words and formulas, and ink off the screen; report in `reports/phone_check/`.
- Reading-order check (2026-12-23): `pixi run check-order [--book X.djvu] [--pages ...]`, also part of
  check-all. Compares line order and paragraph starts with Tesseract's own reading of the page
  (cached per page image in `reports/order_check/ocr/`); report in `reports/order_check/`.
- Syllable breaking (2026-12-23): `page_segmentation/syllables.py`, needs `tesseract` with
  rus+eng (Homebrew, on PATH; not a pixi dep) and `pyphen` (pixi). Without them the reflow
  works as before. The word list for real hyphens ("что-то") is made by
  `pixi run get-words` (models/words/ru.txt and en.txt, not in git). Letters are placed by the
  widths learned from the page's own clean words, not by Tesseract's boxes (they lag up to a letter). `BookSession(..., syllables=True)` turns it on (app, check-phone).
- PDF and languages (2026-12-25): `page_segmentation/documents.py` `open_document(path)` chooses the reader by the
  file's content; PDF goes through PDFium with ctypes (`pdf_native.py`; library from the conda-forge `pypdfium2` dep on
  the desktop, `android/recipes/flet-libpdfium` on the phone). `languages.py`: 36 book languages, Tesseract data fetched
  on demand. Android app: `android/README.md`, `pixi run build-android`.

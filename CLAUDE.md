# new_enclosure

Rust implementation of the rectangle-enclosure / 4D-dominance algorithms
from `Enclosure.tex` (Gupta, Janardan, Smid, Dasgupta, 1995), sections 3–4.

## Environment

- Project root: `/Users/sergey.mikhno/code/python/new_enclosure`
- Git repository, branch `main` (initial commit `88bcd70`).
- Spec source: `Enclosure.tex` (863 lines) — read it before implementing
  a section; do not guess algorithm details from memory.
- `pixi` 0.87.0 at `/opt/homebrew/bin/pixi` — task runner / workspace.
- `rustc` / `cargo` 1.99.0 via rustup at `/Users/sergey.mikhno/.cargo/bin`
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

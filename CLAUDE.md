# new_enclosure

Rust implementation of the rectangle-enclosure / 4D-dominance algorithms
from `Enclosure.tex` (Gupta, Janardan, Smid, Dasgupta, 1995), sections 3–4.

## Environment

- Project root: `/Users/sergey.mikhno/code/python/new_enclosure`
- Not a git repository.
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

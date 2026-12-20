# new_enclosure

Rectangle enclosure via 4D dominance reporting, implementing sections 3–4 of
Gupta, Janardan, Smid & Dasgupta, *"The rectangle enclosure and
point-dominance problems revisited"* (1995, `Enclosure.tex`).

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

## Running

```sh
pixi run test        # full Rust test suite
pixi run enclosure   # demo binary on a fixed set of rectangles
pixi run test-py     # build the Python extension and run pytest
pixi run marimo run notebooks/enclosure_demo.py   # interactive demo
pixi run marimo check notebooks/enclosure_demo.py # validate the notebook
```

## Complexity and deviations

The theoretical bound is the paper's: 4D dominance reporting in
`O((n + k) log² n)` time with `O(n)` space, where `k` is the number of
reported pairs (Sec. 4). This implementation follows the paper's algorithm
faithfully, with these practical deviations:

- The vEB universe is rounded up to a power of four (except the leaf
  universe 2) so that `universe == sqrt²` exactly; the paper assumes such a
  universe without comment.
- Input points are assumed distinct after normalization (guaranteed by the
  rank normalization for distinct coordinates; identical rectangles are
  handled by the stable tie-breaking described above).
- The split in `fourd::recurse` uses `select_nth_unstable` on the fourth
  coordinate instead of a pre-sorted array, and the merge uses `HashMap`s to
  lift 3D results back to 4D points. These do not affect correctness or the
  asymptotic bound.

Correctness is verified by randomized differential tests against brute
force at every level (vEB vs. `BTreeSet`; `Clean`, `Sweep`, `3Ddom`,
4D dominance, and `find_enclosures` vs. brute force).

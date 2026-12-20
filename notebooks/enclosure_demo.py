# No PEP 723 header: the pixi env is the only environment. A header would
# make marimo create its own uv venv and lose the locally built extension.
# Run with:  pixi run marimo run notebooks/enclosure_demo.py
# Edit with: pixi run marimo edit notebooks/enclosure_demo.py
# Prerequisite: build the extension first:
#   pixi run maturin develop --manifest-path crates/enclosure-py/Cargo.toml
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    mo.md(
        """# Rectangle enclosure, visualized

        A rectangle `[l, r] × [b, t]` maps to the point `(l, b, −r, −t)`
        in ℝ⁴, and one rectangle encloses another iff the *inner*
        rectangle's point dominates the outer's (every coordinate `≥`).
        After rank normalization (Lemma 2.1 of Gupta et al., 1995) the
        problem is 4D dominance reporting, solved by divide-and-conquer
        whose merge step is a 3D red-blue dominance routine (`Clean` /
        `Sweep` / `3Ddom`, van Emde Boas trees for the 2D contour).

        This notebook calls the Rust implementation through the
        `enclosure_py` extension (`find_enclosures`)."""
    )
    return (mo,)


@app.cell
def _(mo):
    import matplotlib.pyplot as plt
    import random

    import enclosure_py

    return enclosure_py, plt, random


@app.cell
def _(mo):
    # The rectangle -> point mapping and the dominance equivalence.
    def to_point(rect):
        l, r, b, t = rect
        return (l, b, -r, -t)

    def dominates(p, q):
        return all(pi >= qi for pi, qi in zip(p, q))

    sample = [
        (0, 10, 0, 10),
        (1, 9, 1, 9),
        (2, 8, 2, 8),
        (0, 5, 0, 5),
        (3, 7, 3, 7),
        (20, 30, 20, 30),
    ]
    rows = []
    for i, rect in enumerate(sample):
        rows.append(f"| {i} | [{rect[0]}, {rect[1]}] × [{rect[2]}, {rect[3]}] | `{to_point(rect)}` |")
    table = "\n".join(
        ["| # | rectangle | point |", "|---|---|---|"] + rows
    )
    check = all(
        dominates(to_point(inner), to_point(outer))
        == (
            outer[0] <= inner[0]
            and outer[1] >= inner[1]
            and outer[2] <= inner[2]
            and outer[3] >= inner[3]
        )
        for outer in sample
        for inner in sample
        if outer is not inner
    )
    mo.md(f"## The mapping\n\n{table}\n\nDominance of points ⇔ enclosure of rectangles: **{check}**")
    return sample, to_point


@app.cell
def _(enclosure_py, mo, sample):
    pairs = enclosure_py.find_enclosures(sample)
    text = "\n".join(
        f"- rect {outer} encloses rect {inner}" for outer, inner in pairs
    ) or "- (none)"
    mo.md(f"## Enclosures in the sample set\n\n{text}\n\n({len(pairs)} pairs)")
    return (pairs,)


@app.cell
def _(mo, plt):
    import base64
    import io

    def plot_rectangles(rects, pairs):
        # Large figure. Inline the PNG as a base64 data URI instead of
        # mo.image(src=bytes): the latter goes through marimo's virtual-file
        # storage and 404s ("Virtual file not found") when the browser
        # fetches it in `marimo run` mode.
        fig, ax = plt.subplots(figsize=(8, 8), dpi=120)
        encloses = {i: 0 for i in range(len(rects))}
        enclosed_by = {i: 0 for i in range(len(rects))}
        for outer, inner in pairs:
            encloses[outer] += 1
            enclosed_by[inner] += 1
        for idx, (l, r, b, t) in enumerate(rects):
            if encloses[idx] and enclosed_by[idx]:
                color = "tab:orange"
            elif encloses[idx]:
                color = "tab:blue"
            elif enclosed_by[idx]:
                color = "tab:green"
            else:
                color = "lightgray"
            ax.add_patch(
                plt.Rectangle(
                    (l, b), r - l, t - b,
                    fill=True, alpha=0.25, ec=color, lw=2,
                )
            )
            ax.text((l + r) / 2, (b + t) / 2, str(idx),
                    ha="center", va="center", fontsize=14)
        # add_patch() does not autoscale the axes (they stay at 0-1, so the
        # rectangles get clipped to a tiny corner) -- set limits explicitly.
        xmin = min(r[0] for r in rects)
        xmax = max(r[1] for r in rects)
        ymin = min(r[2] for r in rects)
        ymax = max(r[3] for r in rects)
        padx = 0.05 * (xmax - xmin) or 1
        pady = 0.05 * (ymax - ymin) or 1
        ax.set_xlim(xmin - padx, xmax + padx)
        ax.set_ylim(ymin - pady, ymax + pady)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=12)
        ax.set_xlabel("x", fontsize=14)
        ax.set_ylabel("y", fontsize=14)
        ax.set_title("blue = encloses others, green = enclosed, orange = both",
                     fontsize=15)
        ax.grid(True, alpha=0.3)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        uri = base64.b64encode(buf.getvalue()).decode("ascii")
        return mo.Html(
            f'<img src="data:image/png;base64,{uri}" '
            'style="width:760px; max-width:100%; height:auto;" '
            'alt="rectangle enclosure plot">'
        )

    return (plot_rectangles,)


@app.cell
def _(pairs, plot_rectangles, sample):
    plot_rectangles(sample, pairs)
    return


@app.cell
def _(mo):
    n_slider = mo.ui.slider(2, 24, value=12, label="Number of rectangles")
    seed_slider = mo.ui.slider(0, 99, value=42, label="Seed")
    mo.hstack([n_slider, seed_slider])
    return n_slider, seed_slider


@app.cell
def _(enclosure_py, mo, n_slider, random, seed_slider):
    rng = random.Random(seed_slider.value)
    rects = []
    for _ in range(n_slider.value):
        l, b = rng.randint(0, 9), rng.randint(0, 9)
        rects.append((l, l + 1 + rng.randint(0, 9), b, b + 1 + rng.randint(0, 9)))

    def encloses(outer, inner):
        return (
            outer[0] <= inner[0]
            and outer[1] >= inner[1]
            and outer[2] <= inner[2]
            and outer[3] >= inner[3]
        )

    expected = sorted(
        (o, i)
        for o in range(len(rects))
        for i in range(len(rects))
        if o != i and encloses(rects[o], rects[i]) and (rects[o] != rects[i] or o < i)
    )
    found = enclosure_py.find_enclosures(rects)
    assert found == expected, f"mismatch:\nfound={found}\nexpected={expected}"
    mo.md(
        f"## Random demo: {len(rects)} rectangles (seed {seed_slider.value})\n\n"
        f"Found **{len(found)}** enclosure pairs — matches brute force: **True**."
    )
    return found, rects


@app.cell
def _(found, plot_rectangles, rects):
    plot_rectangles(rects, found)
    return


@app.cell
def _(mo):
    import sys
    from pathlib import Path

    # `page_segmentation` is a top-level package in the project root, but
    # sys.path[0] is this notebook's directory (notebooks/), so add it.
    _here = Path(globals().get("__file__", "notebooks/enclosure_demo.py")).resolve()
    _root = _here.parent.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from page_segmentation import filter_enclosed, rectangles_from_components
    from page_segmentation.djvu import render_page_grayscale

    # Page 23, numbered from 1 -> zero-based index 22.
    _djvu_path = next(
        (_cand for _cand in (
            Path.cwd() / "archimedes.djvu",
            _here.parent / "archimedes.djvu",
            _here.parent.parent / "archimedes.djvu",
        ) if _cand.exists()),
        None,
    )
    try:
        if _djvu_path is None:
            raise FileNotFoundError("archimedes.djvu not found")
        _gray = render_page_grayscale(str(_djvu_path), 22)
        _all_rects = rectangles_from_components(_gray)
        _kept_idx = set(filter_enclosed(_all_rects))
    except (ImportError, FileNotFoundError) as _exc:
        # Binding not built (`pixi run djvu-build`) or file absent: skip
        # gracefully instead of crashing the notebook.
        djvu_demo = None
        _summary = (
            f"## DjVu page segmentation\n\n"
            f"Skipped: {_exc}. Build the binding with "
            f"`pixi run djvu-build` and put `archimedes.djvu` in the "
            f"project root."
        )
    else:
        djvu_demo = {
            "gray": _gray,
            "all": _all_rects,
            "kept_idx": _kept_idx,
        }
        _summary = (
            f"## DjVu page segmentation — page 23 of `archimedes.djvu`\n\n"
            f"The page is decoded with `djvu.decode` "
            f"(`render_page_grayscale`, 1-based page 23 = index 22) and "
            f"segmented exactly like any image: Otsu binarization, "
            f"`cv2.connectedComponentsWithStats`, then drop every bounding "
            f"box fully enclosed by another one.\n\n"
            f"- Page size: **{_gray.shape[1]} × {_gray.shape[0]}** pixels\n"
            f"- Connected components: **{len(_all_rects)}**\n"
            f"- Kept: **{len(_kept_idx)}**, enclosed and removed: "
            f"**{len(_all_rects) - len(_kept_idx)}**"
        )
    mo.md(_summary)
    return (djvu_demo,)


@app.cell
def _(djvu_demo, mo, plt):
    import base64 as _base64
    import io as _io

    if djvu_demo is None:
        _plot = None
    else:
        _gray = djvu_demo["gray"]
        _height, _width = _gray.shape
        _fig, _ax = plt.subplots(figsize=(8, 10), dpi=120)
        _ax.imshow(_gray, cmap="gray", extent=(0, _width, _height, 0))
        for _idx, (_l, _r, _b, _t) in enumerate(djvu_demo["all"]):
            if _idx in djvu_demo["kept_idx"]:
                _ax.add_patch(
                    plt.Rectangle((_l, _b), _r - _l, _t - _b,
                                  fill=False, ec="lime", lw=1)
                )
            else:
                _ax.add_patch(
                    plt.Rectangle((_l, _b), _r - _l, _t - _b,
                                  fill=False, ec="red", lw=2, ls="--")
                )
        _ax.set_xlim(0, _width)
        _ax.set_ylim(_height, 0)  # image rows grow downwards
        _ax.set_aspect("equal")
        _ax.set_xlabel("x", fontsize=14)
        _ax.set_ylabel("y", fontsize=14)
        _ax.set_title("green = kept, red dashed = enclosed and removed",
                      fontsize=15)
        _buf = _io.BytesIO()
        _fig.savefig(_buf, format="png", dpi=120, bbox_inches="tight")
        plt.close(_fig)
        _uri = _base64.b64encode(_buf.getvalue()).decode("ascii")
        _plot = mo.Html(
            f'<img src="data:image/png;base64,{_uri}" '
            'style="width:760px; max-width:100%; height:auto;" '
            'alt="DjVu page 23 segmentation">'
        )
    _plot


if __name__ == "__main__":
    app.run()

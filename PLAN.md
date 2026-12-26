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


33. dvurog full-book report (problems.txt), first pass (2026-12-21):
    - region line pitch searched from one letter height (was char_hi =
      page pitch, which doubled the pitch of slightly tighter blocks and
      merged line pairs); page pitch = median weighted by block height.
    - display lines: centred one-line block between paragraphs with a
      share of raised glyphs above the page's Tukey fence -> formula;
      misread formula/paragraph_title lines at the paragraph indent -> text
      (indent from each block's first row; one line < 1.5 pitches).
    - captions: verified (body-size font spanning the column -> text),
      extended by adjacent small-font blocks, inferred from small font
      under a picture; never joined across a wide gap; caption walk
      anchored on letters, excludes page furniture.
    - columns: narrow gutters (wider than the block's word space, three
      rows, multi-word rows on both sides) split and stop merges.
    - pictures: box shrunk to its own letter-sized ink (no specks, border
      slivers, edge components); missed drawings recovered from unowned
      ink larger than any letter; letterless "text" -> image; tall blocks
      never inline; multi-line furniture -> text (tables of contents).

34. Automated check against the OCRed EPUB (2026-12-21):
    `pixi run check-epub [--pages 100-150] [--jobs N] [--fresh]`
    (tools/check_epub.py; needs Homebrew `tesseract` + `rus`). Each page is
    segmented and reflowed at scale 1; each reflowed paragraph is cropped
    from the render and OCRed; the words (Cyrillic/Latin, 2+ letters) are
    located in the EPUB by 3-gram votes and aligned with difflib (runs of
    3+ words only; OCR misreads paired by character similarity). Report:
    reports/epub_check/report.md (worst pages first) + results.json; OCR
    cached in reports/epub_check/cache. Known EPUB noise: it splits
    paragraphs at page breaks (so only dialogue starts count as missing
    breaks), repeats some text, drops most captions and footnotes, has
    an unclosed <p> around formulas (parser splits at block children),
    and lays out the table of contents differently (pages 491-497 score
    high for that reason).

35. Fixes driven by the EPUB check (2026-12-21), clean pages 241 -> 285:
    checker parser fixes (figure captions, loose text, unclosed <p>);
    framed-formula frame must be taller than a letter and longer than a
    pitch (page 361); nested body blocks merge into their container
    after caption inference (402); captions are obstacles for line ends
    (402); lines at the page's paragraph indent start paragraphs even
    after an indented line, and a block flush at that indent is not its
    own column (46: dialogue); "beside" a picture reaches a pitch above
    it too (109); body-font block as wide as the column is never a
    caption, by inference or verification (38, 130); picture seeds are
    taller than letters or thin strokes (touching letters are not);
    pieces of a formula's drawn frame (a rule or a side stroke) are
    dropped from the ends of body text lines, so a column's box does not
    reach over the caption beside it (373). Clean pages 285 -> 307:
    the space beside a picture continues down while lines keep the
    wrapped start (377, 169); a formula under a paragraph grows along
    its row within that paragraph's width (457); row growth stays within
    the text boxes' width (page-edge specks merged all of 402); a thin
    stroke within a word gap of a letter is a dash, not a picture seed
    (177); a mark within a row and a word gap of it joins that row (the
    dash before a justified space, 252); a block whose lines all start
    at the page's paragraph indent is dialogue, not verse (16, 365;
    missed dialogue breaks 36 -> 9). Where a text box overlaps a
    picture box, the text keeps only ink chained along its rows to its
    text outside the picture, or rows of several words of their own (a
    caption line the picture box reaches over); the drawing's strokes go
    to the picture (221). A text box mostly inside a picture is text set
    on it (485 verse). A text column continues into a picture box laid
    over its end: rows of words within its width, a pitch from its end,
    join it (372: "обычной единице меры, будут..."), unless letters of
    the picture still follow, then the text is set inside the picture's
    shape and stays with it whole (275). Taller-than-letter strokes
    never join a row of words. A "caption" in the body font starting at
    the column's left edge, less than a pitch under a body paragraph, is
    that paragraph's last line (275), in verification and inference. The checker's verdict on a page also depends on
    how its neighbours' text is located: compare layouts, not only
    verdicts, when a page changes without a layout change (275, 334).
36. Lost-ink check (2026-12-21), `tools/check_lost.py`: dvurog 386 -> 437
    of 497 pages keep all their ink, archimedes 245 -> 291 of 337; EPUB
    check 309 -> 311. Fixes: a table's grid and frame (long thin rules
    within a pitch), letter-sized labels and dashed curves next to a
    picture extend its box; a drawing a text box only partly covers
    (taller than letters, reaching a pitch out of the box, not a scan
    border) becomes a picture; recovered ink on a picture's box with no
    word is the picture's; row growth does not cross onto a picture box;
    words detached from a column are text blocks of their own, not noise;
    the caption walk stops at text wrapped into the picture box; the
    frame-piece rule only drops pieces outside the block's column (wide
    em dashes stay); diacritics (the breve of "й") are rescued across
    regions to the letter right below them (diacritic limit measured from
    the letters' core band), commas hanging under a box join the letter
    they follow; baseline and x-height come from letter bodies, x-height
    at least char_lo; a lone letter centred in the text column (a section
    number) is recovered text.
    Still lost: dashes chained far from a picture, footnote rules, page
    numbers the detector missed, a few drop caps, the long division on
    153 (fragmented; should be one formula block).
    Page 174: recovered picture pieces side by side in one row with no
    text between them are one picture (a symbol formula the detector
    missed: "a", "=", "10" with its exponent); lone marks of no region
    within a word gap of it (the crosses around the symbol) join it, not
    letters of words (footnote text under a rule). A wide gap in a row
    joins two regions only when text lies above or below both of its ends
    (a label beside the end of a column, "Колода.", stays apart).
    Caption inference also treats formula blocks as pictures (symbols
    drawn as formulas, labelled under them: 173, 174); a lone mark with no
    word within a word gap of a picture's box is the picture's, not
    recovered text (the prime of "D'" on 73).
37. Neighbour check (2026-12-21, in progress), `tools/check_neighbours.py`,
    `pixi run check-neighbours`. Design: reports/Reflow neighbourhood
    preservation metrics.md (research on 7 papers in
    ~/Downloads/books/reflow_eval). Area-Voronoi neighbours via
    cv2.distanceTransformWithLabels; units v1, v2, T_d1, T_d2 from the gap
    histogram (Kise 1998, t = 0.34). Torn pair = tight (d <= T_d1) or
    stacked (a rule as wide as its partner over/under it, d < (v1+v2)/2)
    pair placed in different units whose output gap exceeds T_d2; letters
    of different source lines are exempt; plus units overlapping only in
    the output. Archimedes p.54: reports exactly its 4 broken fraction
    pairs. Next: full runs on dvurog/archimedes to measure false alarms,
    reading-order (PRImA breakpoint) and split/merge counts, then fix the
    fraction class (pieces stacked within a line height join their line
    across regions).
    2026-12-22: stack rule = fraction bar (rule >= a letter wide with ink
    above and below whose words fit within its span); tight rule only on
    one source line or with blocks. Archimedes 150 -> 311/337 pages keep
    their neighbours, dvurog 477 -> 487/497. Fixes found with it: a speck
    inside/under a glyph no longer opens a word gap ("мо й"); fractions
    whose numerators were boxed or lined apart rejoin the bar's line
    (_join_fractions_across_regions, _bind_fractions with real ink boxes
    and the bar's own blob, piece-wise _rejoin_fraction_parts with a
    no-ping-pong set and a "numerator stands apart" guard). To verify
    next: check-lost on archimedes, check-neighbours on dvurog and
    check-epub after the last guard (dvurog check-lost: 443).

Step 37, 2026-12-22 (later): re-runs on one worker. check-lost archimedes 291/337 (as before
the fraction work), check-neighbours dvurog 487/497 (23 torn), check-epub dvurog 308/497
(was 311). Regressions 113 and 288: `_rejoin_fraction_parts` took breves, dots of "?" and
comma pieces for fraction bars and pulled a word glyph of the neighbouring line into their
line, merging two lines. Fix: a numerator/denominator is no wider than its bar. Archimedes
fraction pages 54, 56, 84, 241, 296, 318 still clean. New `pixi run check-all` with baselines
in reports/baselines/<book>/ (archimedes lost, dvurog epub saved from these runs, pre-fix).

Step 37, 2026-12-22 (afternoon): `check-all` now passes `--fresh` to check-epub (its OCR cache
is keyed by page only and had returned results of older code). Blank pages (archimedes 3, 154,
334) no longer crash `analyze_page`; check-lost flags them once. Fraction rule: the width limit
applies only to the pieces moved, not to the bar's own half (it had turned every letter of
archimedes 227 into a word).
Word spacing: `word_gap_threshold` takes the sparsest place (kernel density) between the median
letter gap and Otsu's threshold. The widest empty stretch, used before, jumped on about 65 of 818
pages (one stray gap was enough). With it: `_join_letter_spaced` splits each line's own gaps and
joins runs of single letters; marks under half the letter height do not set x-height or font (dot
leaders, archimedes 330); lines are ordered by the baseline within their own width (dvurog 80).
check-neighbours also counts word splits and merges (Shafait 2008) against quartiles of the ink's
own gaps: 404 splits on 227 with the old boundary, where torn pairs showed 2.

Next, in this order:
38. (done 2026-12-22) Line-end hyphens: join the halves without the hyphen, break there again when they
    do not fit. Known: real hyphens at a line end are lost ("что-то" -> "чтото"), hyphens whose ink
    touches the letter are missed (2 of 511 sampled); both wait for step 40.
39. (done 2026-12-22: torn 65 -> 15 archimedes, 24 -> 10 dvurog) Torn ink: `_clear_gaps` (a root sign and its bar are one word),
    `_unite_blocks` (two boxes of one drawing, a long division in pieces). Left: single cases, mostly a
    caption beside text (dvurog 373), tight lines (archimedes 246), a numerator read as its own line
    (dvurog 386), a missing digit in 1/7 and 3/7 (dvurog 153).
39b. (done 2026-12-22, full check clean) Fractions: a glyph's box covers every piece joined to it (numerators
    were cut off: 17/12 without 17); `_rejoin_fraction_parts` runs again once thin bars have reached their
    line (dy/dx, dvurog 386), a bar is at least a letter wide; a fraction taller than two pitches is still
    inline (archimedes 270). check-lost now requires the ink to lie inside the box cut from the page:
    its earlier totals were too low.
39d. (done, baseline saved 2026-12-22) Missed drawings: ink too tall for its text region (three rows
    or more, no frame) makes the page be analysed again with a picture there (`_missed_drawings`). Line
    ends in the box of such a recovered drawing go back to their line (`_rows_back_to_text`); not for
    pictures the detector found: there the rule pulled labels out of good drawings (archimedes 92, 168,
    197, dvurog 50, 314), and spacing does not tell labels from line ends. One-line titles keep decorated
    initials (`_title_initials`, archimedes 5). Section numbers printed in pieces are found. Left: footnote and dialogue dashes (6), the banner on archimedes 329,
    labels and dashes in the text on archimedes 119, line ends inside the lower picture on archimedes 196.
39e. (done, baseline saved 2026-12-23) A picture's box follows its own short dashes (`_follow_dashes`: the
    gap to the next dash is no longer than a dash); lost places archimedes 54 -> 40, dvurog 73 -> 44. A
    caption within the picture's width is not split by `_extract_picture_captions`; an accent under a
    picture's box goes to its letter (`_accents_to_their_letters`, archimedes 56, 245).
39f. (done, baseline saved 2026-12-23: 5544 of 14863 and 9789 of 24937 rows loose) `tools/check_phone.py`, part of check-all: half the page width; loose rows (spaces
    more than doubled), words and formulas shrunk, ink off the screen. Sample: 38% of the rows are loose
    -> step 40. A long first word no longer leaves the screen (archimedes 78).
39c. Checks at phone width (half the page): the book is read on a phone in portrait, held in one hand.
40a. (done, baseline saved 2026-12-23: loose rows 930 of 14310 and 1787 of 23951) Words are broken at syllables: `page_segmentation/syllables.py`
    reads the page once with Tesseract (rus+eng), matches letters to glyphs by position and stores
    `Word.breaks` from pyphen's patterns; `_fill_rows` breaks a word where the row would need spaces over
    1.5 natural ones (`hyphenate_over`) and copies a hyphen printed on the page. On in the app
    (`BookSession(syllables=True)`) and in check-phone, off in the other checks. Sample of 28 pages per
    book: loose rows 39% -> 6% and 37% -> 6%. Left: pages without a printed hyphen, words with a real
    hyphen, paragraphs whose two halves are in different blocks.
40b. (done, baseline saved 2026-12-23: 17 of about 65 still shrunk) Formulas wider than the screen are broken, not shrunk:
    `page_segmentation/formulas.py` finds "=", "+", "-" by shape, on the formula's axis, outside roots and
    fractions; best place: between two formulas, then before "=", then "+"/"-" outside brackets, then
    inside. `RegionLayout.rows` holds the rows and places, `reflow` uses them. Left: tables, formulas
    that are one big root, text taken for a formula (archimedes 266, 285).
40c. (done, baseline saved 2026-12-23: loose rows 864 and 1669) A word's own hyphen at a line end stays ("что-то", "все-таки"):
    `syllables.is_own_hyphen` with the word list of Tesseract's language file (`pixi run get-words` ->
    models/words/ru.txt, not in git); without the list all halves are joined as before. Words with a hyphen
    inside are broken at the syllables of their parts. Left: compounds not in the list ("камни-снаряды").
40d. (done, baselines saved 2026-12-23: loose rows functions 829, archimedes 359, dvurog 666; were 1133, 864, 1669)
    After the blind test of functions, general fixes: the dewarp needs neighbouring lines to agree
    (leave-one-out, `_lines_agree`) and no line bends a column it does not reach; hyphens that touch their letter
    are parted (`_part_touching_hyphens`); touching letters are cut at syllable ends (`_part_letters`); all row
    breaks of a paragraph are chosen together (Knuth-Plass, `_fill_rows`).
    Left: inline matrix (functions 26), no hyphen to copy (functions 23), footnote rule
    lost on archimedes 263, reading-order check.
40e. (done, baselines saved 2026-12-23: functions loose 789, shrunk 34) Contents pages: `_contents_entries` makes every entry of a "content" region
    one region (number, title, page number at the right edge; the dots are left out). Seen in one book only so far.
    Formula numbers: `_formula_numbers` ties a small block beside a formula at the column's edge to it (functions,
    archimedes 267); the reflow puts it beside the formula or below it at the right edge.
40f. (done) Index pages (functions 142, 143; also the title lists of archimedes 9, 153):
    a line across two columns is a line of neither; the rest of a column comes before the next one (`xy_cut_order`);
    a paragraph never runs from a heading into the text; `_hanging_entries` recognises lists with hanging indents.
    Text beside pictures looks like such a list (archimedes 45, 245): the room beside pictures has to be used.
    The first version of the two-column test looked at the whole page and turned ordinary lines into formulas
    (functions 16, 94, 115, dvurog 145); now only the block the line would join counts. Pictures no longer
    interrupt a column of text (dvurog 110, 401, 402; 402 scores worse in check-epub, but its order is right).
    Leftover: a heading wider than the screen is justified like text (functions 82); it should not be stretched.
40. Dictionary (Russian) with OCR: keep real hyphens, join split words, split merged words,
    break long words at syllables (pyphen, as in ocr-reflow-lib) so that narrow lines are even.
40g. (done) Reading-order check (`check-order`: Tesseract reads the page on its own;
    moved blocks, paragraphs started inside a sentence, paragraph starts missed) and what it found:
    - a drawing whose box reaches into the lines beside it counts as beside them (archimedes 17, 196, 245);
    - the text makes room for a picture some lines early (`wrap_top`; archimedes, dvurog 43, 121);
    - headings of several lines or of two boxes in one row stay whole; a hyphenated word never ends a paragraph;
    - entries set beside their number or mark stay whole (bibliography functions 140, 141);
    - room for another line ends a paragraph (page numbers were joined to the text, mostly dvurog);
    - a full stop or a letter a little wider than tall was taken for a hyphen and dropped (all books); a thick mark
      is a hyphen only when it floats a quarter x-height above the letters' line (smudged hyphens, archimedes 36);
    - a word left of a display formula comes before it (the picture-first rule applied to formulas too).
    Tried and dropped: "a block with no line at its height is not beside the text" (1 better, 4 worse).
    Way of working: save all layouts once, then try each rule alone on all 977 pages in seconds; rule for list
    items first helped functions only and harmed archimedes and dvurog, seen at once.
    Leftover: a speck after the last letter taken for a hyphen (dvurog 468); fractions and page numbers taken for
    captions (archimedes 36, 199); heading «Глава пятнадцатая» joined to the text (archimedes 11, older); about
    20 smudged hyphens not recognised; the check does not see where formulas and pictures are placed.
40h. (done 2026-12-24) Special rules reviewed against overfitting: counted on which of the 977 pages each of 28 layout steps
    changes anything (10 minutes, one pass), rare ones switched off on their own pages and looked at.
    - removed: `_drop_frame_pieces` (2 pages, no gain, deleted ink) and `_letterless_to_pictures` (1 page; would turn
      a heading in large capitals into a picture);
    - repaired: `_release_oversized` measures a title by its own letters (dvurog 36 lost its first letter);
    - kept, rare but general: `_furniture_to_text` (a whole page taken for a page number, dvurog 493),
      `_rows_back_to_text`, `_accents_to_their_letters`, `_contents_entries`.
    - repaired: `_split_at_gutters` cut short paragraphs in two where an inline formula stood between the words
      (functions 63, 85, archimedes 192): the strip must be free of other blocks' ink, and fractions make no third row;
    - repaired: `_contents_entries` took the edge of the descriptions for the page numbers (dvurog 492): the column
      comes from the rows with dots, and a row further left starts a new entry;
    - kept after switching off and looking: `_missed_drawings`, `_split_framed_lines`, `_give_overlap_to_pictures`,
      `_merge_nested_text`, `_extend_captions`, `_infer_display_lines`, `_unite_blocks`,
      `_join_fractions_across_regions`, `_verify_captions` (check-phone counts no captions, so its numbers mislead here).
    Leftover: table of brackets torn (functions 40), a left brace torn from its cases (functions 104), letter-spaced
    headings lose the space between their words (archimedes 109, 288).
    Full check of the three books: nothing worse but one loose row (dvurog 492); parted 118 -> 100, joined 69 -> 63,
    order 33 -> 30, EPUB 3049 -> 3033, word merges 189 -> 188.
40i. (done 2026-12-24) What the first run on Journey showed:
    - quotations set in are paragraphs, not dialogue (a full line before another one at the same inset), also inside a
      larger box; bibliographies and index sub-entries get an entry each;
    - a loose mark goes to the nearest line (one comma had joined the two columns of the index, page 310);
    - bars over symbols go to the letters nearest to them, also when an inline formula goes back to the text;
      words over and under a rule are a fraction (128);
    - syllable breaks are counted by glyphs when Tesseract's boxes lag behind; English word list; page ranges keep their
      dash; a loose comma or full stop ends the word before it;
    - text labelled as page furniture was dropped, and check-lost counted it as furniture: footnotes and captions
      labelled "footer", the page's last line boxed with the page number (archimedes 50, 69, 159, 165, 202, 228).
    - letters are placed by the widths learned from the page's cleanly read words (0-0.7% on the wrong side of a
      gap, Tesseract's boxes up to 18%); touching letters are cut at the joint nearest to there;
    - the middle of a word over an overlined symbol is no numerator (Journey 26, 27, 71, 75);
    - dots set in a pattern belong to the picture (functions 90, Journey 60, archimedes 106); a formula or diagram
      on a page without text grows along its rows (functions 65); "one-to-one" keeps its hyphens at a line end.
    - the bar of an inline fraction stays in its line when its numerator is nearer, and a letter that sticks out past
      the bar still belongs to the fraction (dvurog 386, archimedes 321).
    Check (all pages, before -> after): Journey lost 18 -> 14, torn 91 -> 53, parted 212 -> 95, joined 19 -> 8, loose
    rows 1893 -> 1687; functions lost 18 -> 7, loose 794 -> 806; archimedes lost 43 -> 41, joined 26 -> 23, loose
    361 -> 353; dvurog lost 44 -> 42, EPUB 3033 -> 2998, loose 657 -> 680.
    Not done on purpose: text boxes inside a picture (only functions 40 and Journey 290 of 1297 pages are torn by them).
    Leftover: Journey 11 (two titles joined with the entry before), a running foot on pages numbered at the top is kept.
40j. (done 2026-12-24) Formulas shrunk at phone width (72 in four books), each looked at:
    - limits under sums and integrals are no row of their own (signs of the script size, signs in the cells of a
      binomial): the formula keeps its break places and its limits;
    - break places after a comma or semicolon also without signs, at words between formulas, before "<" and ">";
      never between the columns of a matrix or table, after a sign, or before an ellipsis;
    - rows of prose in a formula box go back to the text (functions 62, archimedes 266, 285, 320),
      never past the formula itself (dvurog 430 stays small: its sentence would follow its formula).
    Stay small: matrices, continued fractions, long roots, tables.
    Full check: pages with something shrunk or cut Journey 42 -> 38, functions 34 -> 19, archimedes 11 -> 9,
    dvurog 12 -> 11; torn archimedes 16 -> 14; joined archimedes 23 -> 24 (266); all else equal.
    No check sees a formula placed before its sentence: look at pages.
40k. (done 2026-12-24) First run on an unseen book, littlewood, on the commit of 40j: per 100 pages lost 4, neighbours 9,
    order 6, joined 2, parted 27, loose 586, shrunk or cut 4: like the learning books. The user read 12 random pages:
    "look good". From now on littlewood is a learning book. Next unseen: archimedes1 (same series as archimedes)
    after the fixes, magistr last.
40l. (done 2026-12-24) What littlewood showed, and the other books had too:
    - running heads and page numbers taken for text (`_text_to_furniture`): dvurog 77, archimedes 30, functions 7,
      littlewood about 30;
    - quotes, ";", ":", "?" and footnote marks set off by a thin space stay with their word (`_join_punctuation`);
      a quote between two like gaps is told by its shape. check-neighbours no longer counts such a gap as a merge.
    Full check: parted littlewood 39 -> 27, EPUB dvurog 2998 -> 2970; loose rows littlewood 844 -> 896 (fewer places
    to break a line), others within 3; no other measure worse in total.
    Still seen: ";" with a long tail not joined; "waste-d", "infinitel-y", "text--book", "halfunconsciously";
    a footnote run on from the text (113), limits of an integral adrift (143).
40m. (done 2026-12-24) Syllable breaks: letters read are matched to glyphs by their widths (`_matched`), so "fi" and the
    two parts of "ы" no longer shift a break; a word may break after its own hyphen without a second one
    (`Word.hyphen_breaks`). Loose rows in five books 4430 -> 4346, all else equal.
    Tried and left out: keeping a line-end hyphen when both halves are known words (10 right, 140 wrong).
40n. (done 2026-12-24) The letter-spacing rule joined ordinary text after a wide sentence space ("I wasted a",
    "Илюша. — А"): dashes and whole words are now no part of a letter-spaced word, an ellipsis stays with its word.
    Five books: words merged 293 -> 170, loose rows 4346 -> 4083, EPUB 2970 -> 2958, all else equal or better.
    Left: "p is a", "of a 3" (short pieces only); a few spaced words cut ("Восьмая"); an opening bracket apart.
40o. (done 2026-12-24) Footnotes the detector took for text (161 pages in four books): small print at the foot of the
    page from a line with a raised mark on; its paragraphs never go on from the text. Text in a footnote's box goes back.
    The page's paragraph indent no longer counts offsets below a word space (a tilted scan): archimedes 19, 266, 274,
    dvurog 9, 163, 224, Journey 185 better; Journey 273 worse (a list set in on both sides, one paragraph per line).
    Tried for 273 and left out: "lines that end at one place are a column of their own" (1 page right, 5 wrong: verse).
40p. (done 2026-12-24) First run of kolmogorov.djvu (543 pages, f7118e6), now a learning book. Per 100 pages: lost 32,
    shrunk 20, order 15, parted 61, merges 33, loose 381. User on the 24 sample pages: "very decent", one split brace.
    Fixed: no formula row ends inside a brace, bracket or bar (23 formulas in four books; braces in pieces too); small
    indices under a sum, union or lim stay with their line (58 marks in kolmogorov, lost 176 -> 131).
    Left in kolmogorov, in this order: words of neighbouring lines mixed up in small print (16, 14, 155, 224); text and
    formulas out of order (422, 311, 334); lost or drifting limits (69, 187); running heads in the text (about half of
    the sample pages); "=" printed twice at a line break ("x = = lim"; 69, 187); braces 26, 209 (worn in the scan).
40r. (done 2026-12-25) Words of neighbouring lines mixed up: two touching lines were taken for one row (about 45 rows in
    six books, mostly small print). A row with two bands of letters is split, whatever its height, and never joined again.
    kolmogorov: shrunk 111 -> 98, loose 2067 -> 2034; littlewood loose 873 -> 861; archimedes 240 -> 234.
40q. (done 2026-12-25) Time per page on one core of the Mac, median of 6-8 pages, 3.5-17 Mpx: DjVu 0.01-0.02 s, model
    0.03-0.04 s (onnxruntime may use more threads), our rules 0.6-1.8 s, Tesseract for syllables about 0.5 s, reflow and
    drawing 0.04-0.14 s. Two slow spots replaced (`_blob_pairs`, `formulas._parts`), results identical on 496 pages and
    3533 formulas: rules now 0.3-0.7 s. What is left is mostly OpenCV (connected components, dilate) and `_same_row`.
40s. (done 2026-12-25) Order of text and formulas: a block with a formula between two lines is split there; in text of the
    full width, words left of centred formulas ("then", "and since") are read in their own height, not as a column; a
    single letter ("и") at the text's left edge between two formulas is a word; a word at the right edge of a formula's
    row is its number. 47 pages in six books; kolmogorov lost 131 -> 111, parted 329 -> 314, order 82 -> 76.
    dvurog 174: three formula pictures now before a short paragraph instead of after it. Left: 9 lone letters (121, 156...).
40t. (done 2026-12-25) Running heads: the whole first row counts, also pieces labelled a formula or its number
    ("[Ch. I"); a line of text between two narrower, parted pieces is a head whatever its number looks like; specks
    beside a page number do not count. kolmogorov about 245 pages, loose 2033 -> 1989, parted 314 -> 297; nothing worse.
    Left: about 10 kolmogorov pages (60: the number boxed with the paragraph).
40u. (done 2026-12-25) Signs printed twice at a line break ("x =" / "= y", in all four Russian books) are shown once:
    `_repeated_signs` marks them (`Word.repeated`), the reflow leaves the second out inside a paragraph. 115 places
    (kolmogorov 95), each looked at. Left: kolmogorov 129 (crooked "="), 187 (a sum's "n=1" between the lines).
40v. (done 2026-12-25) Lines of nothing but limits ("k=1", "n -> oo") go to the line of their sign (`_limit_lines`):
    centred close to a sign taller than letters, or under one word in smaller letters. 122 lines, each looked at;
    kolmogorov parted 297 -> 254, neighbours 55 -> 43, order 75 -> 70. Left: functions 110 ("t|n").
40w. (done 2026-12-25) Large brackets around a union with limits go to their line (`_attach_brackets`; were dropped as
    frames); a letter right outside the column's edge belongs to its line ("[" of "[10]"), and check-lost reports such
    letters instead of taking them for margin dirt; right-aligned numbers start list entries (`_hangs`). Worse:
    archimedes 249 (a blot in a line), littlewood 35. Left: functions 26 (matrix in a line), kolmogorov 7 (contents).
    Next: first run of archimedes1 on this commit, score reported before any change.
40x. (done 2026-12-25) After the first run of archimedes1 (lost ink 31 per 100 pages, now 15): section numbers with
    their full stop and faint ones printed in pieces, centred headings of widely spaced letters (`_spaced_rows`),
    letters of a font larger than the page's are no drawing (`_larger_letters`), lines with a row of dots are contents
    entries (`_dotted_lines`), also with page numbers outside the column (`_after_dots`). Left: letters touching the
    line below ("p" in archimedes1 394), spaces in "Глава четырнадцатая" (395), heading on 157, order on 110.
40y. (done 2026-12-25) Letters of two lines that touch (the tail of a "p" on the letter below) are parted at the
    thinnest row (`_touching_lines`), then the page is read again: 33 places in seven books, 27 in kolmogorov. No check
    sees this mistake (a stray letter is shown, so not lost); found by looking at pages.
40z. (done 2026-12-25) Dashes with only dots beside them or in a wide gap go to their line (`_attach_dashes`); a spaced
    heading found in halves is one line, a running head is not; pictures side by side that overlap are one; the hyphen
    of a doubled word stays ("синее-синее"). archimedes1: lost ink 14 per 100 pages (first run 31). Left there: 110 (text
    after its picture), small drawings on 44, 98, 109. Next: first run of littlewood1990 on this commit, score first.
41a. (done 2026-12-25) First run of littlewood1990 on 40e1bb2: lost ink 30 per 100 pages (reports/first_runs/), mostly dirt.
    Fixed since: a formula moves left (and shrinks by at most 10 %) so that its number stands beside it; "=" is no fraction
    bar (it took letters of the neighbour line, about 50 pages); a "+" between letters is no part of a rule below it; an
    exponent touched by the tail above it is parted; a "caption" right under a rule is a footnote; display formulas above
    footnotes. Left: kolmogorov 126 (two "f"), 66 (union sign), Journey 138 (bar over OD). Next: dirt at the text's edge,
    hyphens left inside words, "- 53 -" page numbers in the text.
41b. (done 2026-12-25) Traces of ink behind a hyphen at a line end no longer hide it (about 70 pages of kolmogorov,
    "funk- cii"), worn hyphens standing high count, specks in the margin are no words, page numbers between dashes are
    page numbers, the copied hyphen is the most usual one. Next: the shadow of the fold in littlewood1990 (91, 95, 105,
    107, 113, 121), which swallows first letters; then word breaks and split numbers; archimedes1 228 (small table).
41c. (done 2026-12-25) `page_segmentation/shadow.py`: the shadow of the fold (a strip of grains beside the text, seen
    between the lines) is removed before the layout analysis. Ten pages of littlewood1990 (lost 42 -> 26, neighbours
    72 -> 35), no page of the other seven books. Left: letters under solid black (105), some grains (121).
    Next: wrong word breaks ("uvelichivae-t"), split numbers ("1 ,942"); archimedes1 228 (small table).
41d. (done 2026-12-25) Word breaks: a word with as many glyphs as letters is counted only when each glyph has its
    letter's width (two letters can touch while another is broken), and a letter the reader saw as one whole glyph is
    that glyph ("uvelichivae-t"). Numbers parted after a "1" ("1 ,942", "1 1") are joined: about 150 in the eight books.
    Next: archimedes1 228 (small table), numerators and brackets lost in littlewood1990 (85, 88, 112, 113, 133, 139).
41e. (done 2026-12-25) `_adopt_small_ink`: small signs left over when the layout is finished go to the sum, integral,
    "lim", fraction bar, formula or word they stand at (about 90 in the eight books; lost ink of kolmogorov 103 -> 41).
    Recovery finds digits printed in pieces (chapter numbers of archimedes1) and a lone letter beside one formula.
    A hyphen after a single letter ("r-") stays. Left: labels beside pictures, matrix brackets (functions 26),
    kolmogorov 534 (index columns), "[" of littlewood1990 133. Next: archimedes1 228 (small table).
41f. (done 2026-12-25) Specks at a line end and the dots of an ellipsis are no hyphens (about 70 words were glued to the
    next one), a hyphen in two pieces is one; a one-line block centred in the column stands alone (44 formulas ran into
    the text); fewer false captions of formulas; page numbers in the middle of the column and sheet marks go to the footer.
    Left: the "1" of "n+1" over a sum on kolmogorov 130, a full stop taken for a hyphen on archimedes1 279.
    Next: first run of numbers_and_logic for the record only; the user reads the reflowed book and decides: fixes or app.
41g. (done 2026-12-25) First run of numbers_and_logic at `eb64000`, for the record: lost 1, torn 14, word merges 247 (not
    looked at), order 3, joined 1, parted 8, shrunk or cut 16 (194 pages). The user read the whole reflowed book: one real
    problem, page 10 (rows 500 px apart). Fixed for all books: a single line takes the page's line pitch, a block with more
    lines at most the usual distance of its lines (65 pages had clearly too much space, none got longer).
    Known: words jumping off the baseline where printed lines bend (pages 37, 79, 92, 101), hyphens left inside words
    (27, 58), the big first letter of a chapter stands on its own row (5, 10, 163). Next: Android trial.
41h. (done 2026-12-25) Android trial (`android/README.md`), runs on the user's Pixel 9a: DjVuLibre and Tesseract built with
    mobile-forge and called through ctypes (identical pages and letters to the Mac's), hyphenation at syllables as on the
    desktop (Russian and English), next two pages prepared ahead. First timings: start 0.2 s, open a book 4.5 s (5 sample
    pages for the orientation), a title page 3.6 s, a prepared page 0.2 s; about 800 MB of memory. Next: timings of full
    text pages, memory, faster opening, the user's impressions.
41i. Languages on demand (`page_segmentation/languages.py`): 36 languages, Tesseract's data fetched when one is chosen for
    a book (checksum), hyphenation rules from pyphen; no Finnish or Turkish rules, no right-to-left or CJK. A page without
    a printed hyphen gets a drawn one. The app remembers page, language and orientation per book (`books.json`).
41j. PDF through PDFium (`pdf_native.py`, `documents.py` chooses the reader by the file's content): a scan is drawn in
    the resolution of its page image, any other page at 300 dpi. Tried on single pages of eight PDFs. Seen there: dark scan
    borders are kept as pictures and disturb the text beside them, program listings lose their line breaks, two pages
    on one sheet stay one page.
41k. Text size per book: a new book starts with rows of about 5 words (`BookSession.width_for_words`, median of 3 sample
    pages; full rows of 16 books hold 4.4-5.0), the largest zoom is about 8 letters a row; both remembered per book.
41l. Reading by screens as on a Kindle (`page_segmentation/screens.py`, `android/app/main.py`): a tap on the right or left
    or a swipe turns the screen, a tap in the middle shows the menu (page slider, book, language, text size); rows are never
    divided; the place (region, line, word) is kept per book and when the text size changes. A page's last screen can
    be partly empty: the next page does not follow on it yet.
41m. Library (`android/app/library.py`): the app keeps its own copies of the books with covers and progress; add several at
    once, remove (what was remembered is kept), Android's back gesture leads from the book to the library. Books chosen
    before are brought in from the picker's temporary folder at the first start.
41n. (2026-12-26) Pages to look at (covers, title pages, plates, empty pages) are shown as printed (`page_segmentation/
    display.py`: less than three full lines and few words, or only specks); a button switches between the page as printed
    (pinch to enlarge) and reflowed. Checked on 13 books. New books: zorich_old1/2.djvu (scans with dark edges and
    specks), zorich_new1/2.pdf (new editions of the same volumes, not scanned).
41o. (2026-12-26) Dark edges of old scans (`lift_edge_shadow` in `page_segmentation/shadow.py`): the paper's tone is measured
    from the edge inwards and divided out; pages without print or shadow are left alone. zorich_old2 (every 4th page): lost
    355 -> 146, word merges 249 -> 124; zorich_old1 lost 140 -> 71 (the left column of p. 540 was missing). The five changed
    books checked, the others are not touched. The checks read PDF too. Slightly worse: dvurog 399 (order beside a figure).
    Next: specks (Agrawal/Doermann 2011: thickness of strokes and distance to sure letters; Shafait/Breuel 2011: be careful
    rather than thorough); test on zorich_new, where every removed mark is a mistake. Open: zorich_old2 440 (list of formulas).
41p. (2026-12-26) Specks: `page_segmentation/specks.py` removes marks with nothing comparable within 1.5 letters (pictures, rows
    of dots, full stops behind tall brackets stay); `_specks_before_lines` drops dirt before the first letter of a line, which
    broke sentences. zorich_new (clean) unchanged. Not at line ends: there it took a real full stop. Found on the way: a
    contents page without dots lost its small capitals (littlewood 7, zorich_old1 8), a one-line caption alone on a page of
    figures (functions 65). Specks between letters stay. Next: lines bent only at their start near the binding
    (numbers_and_logic 47-97, the parabola of `straighten.py` cannot follow); remnants of shadow in corners (Fourier
    converter of FDRNet as a detector, on a reduced image); zorich_old2 440.
41q. (2026-12-26) Lines bent only at their start near the binding (user, numbers_and_logic): `_bend_displacement` in
    `straighten.py`, after the parabola: letters are linked to lines one by one, their feet measured against the line's level,
    corrected where neighbouring lines agree, area by area, and only above the thickness of a stroke (smaller shifts are not
    seen, but changed line breaks). Sampled pages of numbers_and_logic: bent lines on corrected pages 11% -> 4%; clean PDFs
    unchanged. The bend is carried on to the first lines of a page, where too few
    lines have letters, if their own letters support it (117 "тики"). Left: numbers_and_logic 59 (few lines above a table); zorich_old1 520 got worse (the end of a
    line, "(F1, ..., Fn-k) = F", leaves its sentence).
41r. (2026-12-26) A line the detector boxed as two formulas side by side went half to the paragraph above, half to the one
    below (zorich_old1 520, zorich_new2 305, Journey 133): `_formula_lines_to_text` judges the pieces of one line together.
    Reading order better on 8 pages, worse on none. Left: kolmogorov 113 (a wide formula runs into the text after it; the
    line of "Упражнение" is jumbled).
41s. (2026-12-26) Formulas inside a line (zorich_old2 440, 463, 481, 404, kolmogorov 187): a formula with letters of one row on
    both sides goes into that line (`_formulas_inside_lines`), also a small fraction of a line not yet recovered
    (`in_lines` of `_recover_missed_pictures`); not when it has ink too tall for a line (the norm bars of 505).
    `break_row`: of short pieces the longest. Left: zorich_old2 488 and 164 (limits over and under integrals torn off),
    505 (formula outside its sentence), kolmogorov 113.
41t. (2026-12-26) Signs taller than a line (roots, large brackets, bars) were dropped as frames; `_attach_tall_signs` gives
    them to the line with most of the letters beside them, letters on both sides needed. Lost ink better on 13 pages, worse
    on none. Found by comparing with KOReader's reflow on 26 pages (reports/koreader/, not in git). Left: a bracket of
    functions 26, the brace of zorich_new2 452, signs at the ends of lines (zorich_old2 164, 488), numbers of contents
    pages (old1 4, new1 4), step numbers over "=" in numbers_and_logic 65.
41u. (2026-12-26) All lost ink of the checks looked through. Back: the "и" alone between two formulas (up to two letters from the
    text's edge, also beside a tall formula), conditions under "lim" in signs too small for letters (`_loose_rows`, tried by
    `_limit_lines`), tall signs at the start or end of a line within the text column. Lost ink better on 11 pages, worse on
    none; six of ten new places were on pages not looked at before. Left: zorich_old1 92 ("и"), 132, 276, 396, kolmogorov
    68 (lim), zorich_new1 80 ("или"), braces and matrix brackets over two lines, zorich_old2 488 as a whole.
41. Reading-order breaks (Clausner 2013).
42. Relations of fractions and superscripts (Zanibbi 2013).
check-epub to improve: a page whose last words also occur further on is aligned too far and reports
false lost text (dvurog 394, 248, 153).

## Which book is for what (2026-12-23, against overfitting)
- Learning (errors may be looked at and fixed): archimedes, dvurog and, since its blind test, functions.
- Later test: Journey (a few pages were seen early on; no recent rule comes from it).
- Final test: **littlewood.djvu. Do not open, render or run any check on it** until the rules are finished;
  its first run is the honest score, with no code changed before it is reported.
- dvurog1 is another scan of dvurog: it tests scan quality only.
- A new rule has to help in more than one book. Blind score of functions at `3ffd2e2`: lost 20, torn 6,
  merges 40, loose rows 1133 of 4619, shrunk or cut 58 (143 pages).
- First score of Journey (320 pages) at `a583e28`, 2026-12-24, before any change: lost 18, torn 91 (63 of them on
  pages 128 and 290), merges 85 (58 on the contents pages 10-12), loose rows 1893, shrunk or cut 46, order 21 (12 on
  the index page 310), joined 19, parted 212. From now on Journey is a learning book.

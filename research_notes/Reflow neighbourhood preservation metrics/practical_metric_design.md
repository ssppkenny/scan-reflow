# Practical design of a neighbourhood-preservation score for document reflow

Setting: connected components (CCs) with source boxes `S_i = (x0,y0,x1,y1)` on the scanned page and destination boxes `D_i` in the reflowed page. Each word image is moved rigidly and scaled by a common zoom `z`, and lines break only between words. Python 3.14 + numpy/scipy/OpenCV; pages about 2500x1700 px with 10^3 to 10^4 CCs.

Note on sources: the literature gives the building blocks (neighbour graphs on CCs, data-driven spacing estimates, typed spatial relations, rank-based neighbourhood-preservation scores, label-graph Hamming-style error counting). It does not contain a ready "reflow fidelity" metric. The concrete design below is therefore mostly **inference** built on those sources, and is labelled as such.

---

## 1. Neighbour graph construction on the source page

### Takeaway
Build a sparse, typed graph on the source page. Use the union of a Delaunay triangulation, which is planar and has about 3n edges (no `k` to tune, and it never misses a neighbour across an empty gap), and a small k-NN (k=5, O'Gorman's docstrum choice). Then prune and type the edges with box-to-box gaps measured in page-derived units (x-height, inter-character gap, inter-word gap, line pitch), not raw centre distances.

### Cited Findings
- Docstrum (O'Gorman 1993, IEEE TPAMI 15(11):1162–1173) is a bottom-up method that clusters page components by their k nearest neighbours. Plotting the nearest-neighbour vectors gives a "spectrum" that yields skew, within-line and between-line spacing, and the text lines and blocks. It is independent of skew and of text spacing. — [Wikipedia: Document layout analysis](https://en.wikipedia.org/wiki/Document_layout_analysis); [typeset.io abstract](https://typeset.io/papers/the-document-spectrum-for-page-layout-analysis-b3fasp1ydr)
- O'Gorman suggested k=5 nearest neighbours as a compromise between robustness and speed. The nearest-neighbour distance histogram has peaks for between-character, between-word and between-line spacing. — [kd-tree layout note (Scribd)](https://www.scribd.com/document/807490903/kdtree-layout); [Wikipedia: Document layout analysis](https://en.wikipedia.org/wiki/Document_layout_analysis)
- In docstrum reimplementations, lines are formed by transitive closure on within-line nearest-neighbour pairs under a threshold, and blocks by parallel and perpendicular distance thresholds between lines. A character-size ratio factor separates body text from headings. — [BobLd/simple-docstrum (C#, used in PdfPig)](https://github.com/BobLd/simple-docstrum)
- Kise, Sato & Iwata (CVIU 70(3):370–382, 1998) use an approximated *area* Voronoi diagram computed from points sampled on CC borders. Each Voronoi edge is then a candidate boundary between two components, which handles components of very different sizes and shapes. Gaps between characters, lines and columns are estimated from the data "without domain-specific parameters". Pipeline: label 8-connected CCs and sample border points, build the Voronoi diagram, delete superfluous edges. — [IPOL 2026 analysis by Gardella & Ramírez](https://www.ipol.im/pub/art/2026/591/); [Bohrium summary](https://www.bohrium.com/paper-details/segmentation-of-page-images-using-the-area-voronoi-diagram/812457073970249728-2613)
- The 2026 IPOL re-analysis (with reviewed source code) reports the Kise method is "notably sensitive" to handwritten text, lists, drop-caps and tables, and studies the impact of its parameter settings. — [IPOL 591](https://www.ipol.im/pub/art/2026/591/)
- `scipy.spatial.Delaunay` (Qhull) exposes `vertex_neighbor_vertices = (indptr, indices)`, a CSR-style adjacency, and `simplices` (n_simplex x 3 in 2-D). — [SciPy Delaunay docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.Delaunay.html)
- `KDTree.query_pairs(r, p=2.0, eps=0.0, output_type='ndarray')` returns all point pairs within distance r as an ndarray (`output_type` since SciPy 1.6). `p` selects the Minkowski norm, and `p=inf` gives the Chebyshev box norm. — [SciPy query_pairs docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.KDTree.query_pairs.html)

### Inferences (recommended construction)
1. **Points.** Delaunay vertices should not be box centres alone, because of the size-disparity problem (a long fraction bar next to a small digit). For each CC take the centre plus, for CCs whose aspect ratio is above about 3 or whose size is above about 3 x-height, a few points sampled along the long axis or the contour (4–8 points). Map each point back to its CC id and drop self-edges and duplicate edges. This is a cheap approximation of Kise's area Voronoi. Its dual (the "area Delaunay") gives adjacency between *shapes*, not centres.
2. **Edges.** `E = Delaunay_edges ∪ kNN(k=5)`. Delaunay gives at most 3n−6 edges, so ≤ 3·10^4 edges for 10^4 CCs. Qhull on about 2–5·10^4 points runs in tens of milliseconds. A cKDTree k-NN query is of similar order.
3. **Gap metric (box-to-box, size-independent).** For boxes A and B:
   `gx = max(0, max(A.x0,B.x0) − min(A.x1,B.x1))`, `gy = max(0, max(A.y0,B.y0) − min(A.y1,B.y1))`, `gap = hypot(gx, gy)` (or `max(gx,gy)`, the Chebyshev norm).
   Overlap ratios: `ox = overlap_x / min(wA,wB)` and `oy = overlap_y / min(hA,hB)`.
   Prune Delaunay edges with `gap > 1.5·line_pitch`. Long Delaunay edges across margins or column gutters carry no information. This is a filtering in the spirit of the Gabriel / relative neighbourhood graph, but in page units.
4. **Page units, estimated per page (no magic pixel numbers):**
   - `xh` = mode of the heights of CCs that are not ascenders, descenders or punctuation. In practice use the median height of CCs inside the line body, or the docstrum within-line peak.
   - Horizontal gap histogram over edges with `oy > 0.5` (same line). It is bimodal (inter-character, inter-word). Split it with **Otsu** on log(gap): `g_char` is the lower mode and `g_word` the upper.
   - `line_pitch` = mode of the vertical centre distances over edges with `ox > 0.3` and `oy == 0` (docstrum between-line peak).
   - These are exactly the docstrum histogram peaks. Using them as *definitional units* gives scale invariance across books and DPI.
5. **Word/line membership** comes from the reflow engine itself, which already knows which CCs form each word image and which word follows which. Graph edges therefore get their type from that membership (Section 2) and are not re-inferred.

### Gaps
- I did not obtain the full text of O'Gorman 1993 or Kise 1998 to quote their exact threshold formulas (e.g. Kise's Td1/Td2/Ta from distance-histogram peaks). The IPOL PDF and source code (591-main.zip) at https://www.ipol.im/pub/art/2026/591/ contain them.
- I found no published runtime numbers for Qhull or cKDTree at 10^4 points. The "tens of ms" figure above is an estimate and should be measured.

---

## 2. Relation typing and invariants

### Takeaway
Type each source edge by which word, line and block both ends belong to and by its geometric relation (Right / Above / Below / Sup / Sub / Inside, the CROHME math vocabulary). Then attach one invariant per type: a rigid offset for edges inside a word or inside an atomic block, order plus a bounded gap for adjacent words on a line, an offset kept up to zoom for vertical stacks, and global monotonicity for reading order.

### Cited Findings
- Handwritten-math evaluation (CROHME) uses six spatial relations between symbols: Right, Above, Below, Inside (square root), Superscript, Subscript. — [CROHME 2014 Task 2](https://www.isical.ac.in/~crohme/CROHME_tasks2.html); [arXiv 2105.10156](https://arxiv.org/pdf/2105.10156v1.pdf)
- Label graphs are directed graphs over primitives (strokes or CCs). Each edge label says whether two primitives are unrelated (`_`), belong to the same symbol (`*`), or stand in a spatial relation (R, A, B, I, Sup, Sub). Node self-labels hold the class. Every primitive belongs to exactly one symbol. — [CROHMELib/LgEval documentation](https://www.cs.rit.edu/~dprl/old/CROHMELib_LgEval_Doc.html); [LgEval repo](https://gitlab.univ-nantes.fr/crohme/lgeval/-/tree/9f6a2bbcba39cefbebd8bf63ad3e73e9c7affba7)
- Zanibbi: the spatial structure of a math expression can be represented by the structure of its baselines, i.e. a tree (Baseline Structure Tree / Symbol Layout Tree). A symbol is "a non-empty set of spatial relations on graphical primitives intended to be perceived as a single unit". — [Zanibbi tech report (RIT)](https://www.cs.rit.edu/~rlaz/files/techReport.pdf)
- Subscript is often confused with Right in relation classification. — [arXiv 2105.10156](https://arxiv.org/pdf/2105.10156v1.pdf)

### Inferences (recommended types, invariants, violation scores)
Notation: source centres `s_i`, destination centres `d_i`, zoom `z`. Relative displacement residual
`r_ij = ‖(d_j − d_i) − z·(s_j − s_i)‖ / (z·xh)`, i.e. measured in source x-heights after zoom. Use box corners (or nearest box points), not centres, if CCs are large.

| Edge type | How to detect on source | Invariant | Violation score |
|---|---|---|---|
| **INTRA_WORD** (both CCs in the same word image) | word id equal | rigid: `r_ij ≈ 0` | `r_ij > 0.25` is a hard bug (the word was split). Should be exactly 0 by construction, so this is a sanity check. |
| **ATOMIC_BLOCK** (both in the same figure, formula or table block) | block id equal | rigid up to zoom | same as above. Any `r_ij > 0.25` means the block was split, as in the user's "page 174 image split into several parts". |
| **STACK** (vertical relation: fraction num/den, accent, sub/sup, apostrophe on a letter, "i" dot) | `ox > 0.3` (or one centre inside the other's x-range) and `gap_y < 1.0·xh`, or a Sub/Sup geometric test: baseline offset in `[0.2,0.8]·xh`, height ratio < 0.8 | offset preserved up to zoom, and **both ends in the same destination word or block** | `r_ij` (hard if > 0.5). Also hard if the two ends are in different output lines. Fractions breaking ("archimedes p.54") show up exactly here. |
| **INLINE_NEXT** (word k → word k+1 in the same source line) | consecutive word ids in the same line | either (a) same output line: `d_j.x0 − d_i.x1 ∈ [0.5, 3]·z·g_word` and vertical baseline offset `< 0.3·z·xh`; or (b) allowed break: i is last on its output line and j first on the next | violation if neither (a) nor (b) holds, or if order is reversed. Score = `|gap_out/(z·g_word) − 1|` or a baseline jump. |
| **LINE_WRAP** (last word of line L → first word of line L+1, same paragraph) | reading order | `d_j` follows `d_i` in output reading order (no order constraint on geometry) | order violation only |
| **CROSS_LINE_NEIGHBOUR** (Delaunay edge between CCs on adjacent source lines, not a stack) | `ox > 0`, vertical, gap ≈ `line_pitch` | *not* expected to be preserved (reflow legitimately re-lines text). Weight 0 for text, but **weight 1 if either end belongs to a non-text block** (figure/caption). | none for text. Distance bound for figures. |
| **CAPTION_FIGURE** (caption block adjacent to figure block) | block types + Delaunay adjacency | bounded distance: caption stays in the same output column, within `≤ 2·z·line_pitch` of the figure, and on the same side (above/below) | `max(0, dist_out/(z·line_pitch) − 2)` plus a side-flip flag. Catches "caption classified as text and moved away" (page 174). |
| **BLOCK_SEPARATION** (CC classified as text but lying inside or touching a figure's box, e.g. the apostrophe near "D" on page 73) | text CC with `gap < g_char` to an image CC, or inside the image's bbox | should stay with the image | `r_ij` vs the nearest image CC. Large means the piece was torn off the image. |
| **READING_ORDER** (global) | source order = the engine's word order | monotone in output | Kendall τ distance or LIS deficit (Section 3) |

**Separating allowed line-break discontinuities from bad ones:** allowed discontinuities happen only on INLINE_NEXT edges, and only where the output line ends between i and j. For every other edge type a discontinuity is a violation. Because the engine knows its own line breaks, this test is exact and needs no threshold.

### Gaps
- No source defines a reflow-specific relation taxonomy. The table above is a design proposal combining CROHME relation types with docstrum geometry.
- The exact LgEval node/edge error formulas (Zanibbi, Mouchère, Viard-Gaudin, DRR 2013, http://www.cs.rit.edu/~rlaz/files/ZMV_DRR2013.pdf) could not be extracted from the PDF in this session. What can be cited is that LgEval counts disagreements of node labels and edge labels between two label graphs and produces error visualisations.

---

## 3. Score definitions, thresholds and aggregation

### Takeaway
Use per-edge residuals in page units and convert them to pass/fail with thresholds that are definitional, i.e. fractions of x-height or word gap. Use a robust outlier fence (Tukey) only as a secondary "suspicious" flag. Aggregate as (a) the weighted fraction of violated edges by type, (b) the worst residual, and (c) a rank-based trustworthiness/continuity score, then roll up to the book. Report the counts. Do not reduce everything to a single mean.

### Cited Findings
- **Trustworthiness** (Venna & Kaski 2001): `T(k) = 1 − 2/(n k (2n − 3k − 1)) · Σ_i Σ_{j∈N_i^k(out)} max(0, r(i,j) − k)`. Here `N_i^k(out)` is the set of k nearest neighbours of i in the output and `r(i,j)` is j's rank among i's neighbours in the input. Neighbours that are "false" in the output are penalised by their input rank. The score lies in [0,1] and requires k < n/2. Available as `sklearn.manifold.trustworthiness`. — [scikit-learn docs](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html)
- **Continuity** is the mirror measure: input neighbours that are missing from the output neighbourhood, penalised by their output rank. Every projection trades trustworthiness against continuity. — [arXiv 2504.06829](https://arxiv.org/pdf/2504.06829); [Venna & Kaski WSOM 2005](https://research.cs.aalto.fi/pml/papers/wsom05_lmds.pdf)
- **Reading order** in OmniDocBench is scored by Normalized Edit Distance between predicted and ground-truth element sequences: `NED = (1/N)·Σ EditDist(P_i,G_i)/max(|P_i|,|G_i|)` (benchmarks report 1−NED or NED). — [OmniDocBench paper (arXiv 2412.07626)](https://arxiv.org/html/2412.07626v2); [MORE benchmark, arXiv 2607.02956](https://arxiv.org/pdf/2607.02956); [OmniDocBench repo README](https://raw.githubusercontent.com/opendatalab/OmniDocBench/main/README.md)
- OmniDocBench v1.6 (2026-04-10) added a new matching method (MGAM), and results from v1.5 and v1.6 are not directly comparable. This is a warning that metric definitions must be versioned. — [OmniDocBench README](https://raw.githubusercontent.com/opendatalab/OmniDocBench/main/README.md)

### Inferences (concrete recommended formulas)
**Per-edge residuals (units = source x-height after zoom):**
- Rigid types: `r_ij = ‖(d_j − d_i) − z(s_j − s_i)‖ / (z·xh)`.
- INLINE_NEXT in the same output line: `e_gap = |(d_j.x0 − d_i.x1)/(z·g_word) − 1|` and `e_base = |Δbaseline_out|/(z·xh)`.
- CAPTION_FIGURE: `e_cap = max(0, dist_out/(z·line_pitch) − 2) + 10·[side flipped]`.

**Thresholds (definitional, not tuned):**
- Rigid edges: pass if `r < 0.25` (a quarter x-height, which is below anything visible as a "jump").
- Stacks: pass if `r < 0.5`. Hard fail if the ends are on different output lines.
- Inline gap: pass if `e_gap < 1` (output gap between 0 and 2 word gaps) and `e_base < 0.3`.
- Secondary "suspicious" flag: per page, compute residuals of each type. Flag `r > Q3 + 3·IQR` (Tukey's far-out fence) even if below the hard threshold. This catches systematic drifts specific to a book.
- Unit estimation: Otsu on log(gap) for g_char/g_word, histogram mode for line_pitch (docstrum). If the gap histogram is not bimodal (e.g. a page of pure math), fall back to `g_word = 0.5·xh` and `g_char = 0.15·xh`, typographic defaults, and log that the fallback was used.

**Reading order:**
- Map each word to its output rank, ordered by source rank. `LIS_deficit = n − |LIS|` is the minimum number of words that must move to restore order. It costs O(n log n) with patience sorting (bisect). Report it and the positions of words outside the LIS, which localises the error.
- Kendall τ distance (number of discordant pairs, O(n log n) via `scipy.stats.kendalltau` or merge-sort counting) as a normalised secondary score.
- Restrict to words inside text blocks. Floats (figures, footnotes) may legitimately move, so score them by the CAPTION_FIGURE / block rules instead.

**Rank-based global check:** run `sklearn.manifold.trustworthiness(S_centres, D_centres_unwrapped, k=5)`, but first "unwrap" the output lines. Map each destination word to a 1-D reading-position coordinate plus its intra-word offset, or apply the check only *within* words and blocks. Raw 2-D output positions legitimately destroy cross-line neighbourhoods, so raw trustworthiness on text would penalise correct reflow. This makes T(k) most useful for figure, formula and table blocks, where the whole neighbourhood must survive.

**Page score (keep it a vector, plus one headline):**
- `V_t = Σ_{e∈E_t} w_e·[fail_e] / Σ_{e∈E_t} w_e` for each type t, with `w_e = min(area_i, area_j)^0.5`. This stops tiny specks from dominating while still counting apostrophes and dots.
- `worst = max_e r_e` and the top-10 offending edges.
- Headline: `page_ok = (#hard_fails == 0)` and `page_score = 1 − Σ_t α_t V_t` with α weights by severity: rigid/atomic = 1.0, stack = 1.0, caption = 0.5, inline = 0.3, order = 0.5.
- **Book score:** distribution over pages: % of pages with any hard fail, plus a list of pages sorted by `worst` and by `#hard_fails`. Don't average away rare catastrophic pages. A "worst-k pages" report is more useful than a mean.

**Cost:** graph construction O(n log n). Residuals are vectorised numpy over ≤ 4·10^4 edges, which is sub-millisecond to a few ms. LIS is O(n log n). Total per page is well under 100 ms in Python (estimate, to be measured).

### Gaps
- No source validates specific numeric fractions (0.25 xh, 0.5 xh, 2 line pitches). They are proposed definitional units and should be calibrated once on the dvurog EPUB ground truth and on the user-reported failing pages (73, 174, 275, archimedes p.54).
- No published benchmark measures "reflow neighbourhood preservation". OmniDocBench and ReadingBank score reading order on extracted sequences, not geometry.

---

## 4. Existing open-source code

### Takeaway
No existing tool computes this metric. The pieces to reuse or crib from are docstrum implementations (spacing estimation), the Kise/IPOL code (area-Voronoi neighbour graph), LgEval (typed label-graph diff and error visualisation), sklearn's trustworthiness, and OmniDocBench's NED for reading order.

### Cited Findings
- BobLd/simple-docstrum: a step-by-step docstrum implementation, with notebooks (`docstrum_v2.ipynb` used in PdfPig). It covers within/between-line spacing estimation, line building by transitive closure and block building. — [GitHub](https://github.com/BobLd/simple-docstrum)
- Gitee docstrum (Python-style student implementation). — [gitee.com/zealzheng/docstrum](https://gitee.com/zealzheng/docstrum)
- IPOL 591 (2026): a reviewed implementation of Kise's area-Voronoi segmentation, with source code. — [IPOL](https://www.ipol.im/pub/art/2026/591/)
- LgEval / CROHMELib: a Python library to create, compare and visualise label graphs. The `evaluate` script produces metrics, error summaries and visualisations of recognition errors, and `lg2dot` draws the differences between two graphs. — [CROHMELib LgEval doc](https://www.cs.rit.edu/~dprl/old/CROHMELib_LgEval_Doc.html); [LgEval GitLab](https://gitlab.univ-nantes.fr/crohme/lgeval/-/tree/9f6a2bbcba39cefbebd8bf63ad3e73e9c7affba7)
- OmniDocBench: end-to-end and per-module evaluation code, including a reading-order NED. — [GitHub README](https://raw.githubusercontent.com/opendatalab/OmniDocBench/main/README.md)
- sklearn `trustworthiness`. — [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html)

### Inferences
- The most transferable idea from LgEval is to represent both source and output as *label graphs over the same primitives (CCs)*, with edge labels such as "same-word", "same-block", "stack", "next-inline", and to count edge-label disagreements, a Hamming-style count. In the output graph, "same-word" and "same-block" labels are recomputed from destination geometry (e.g. CCs whose rigid offset is preserved, or which lie in the same output line or box). Every disagreement is a localised, explainable error.

### Gaps
- I did not inspect dinglehopper or PRImA (PAGE layout evaluation) code in this session. dinglehopper is text-based (CER/WER), and PRImA's layout evaluation compares region overlaps. Neither measures geometric neighbourhood preservation, but this is from prior knowledge and was not verified here.
- I did not verify the ReadingBank evaluation code. It is known to use BLEU and average page-level relative distance on word sequences (unverified in this session).

---

## 5. Localization and visualization for debugging

### Takeaway
Draw failing edges on the *source* page as coloured line segments (colour = type, thickness = residual), and the same edges on the *output* page. Add a per-CC heat map (max residual over incident edges) and a per-page "worst 10 edges" crop gallery. This turns every score into something clickable that the user can verify, like the pages they hand-checked.

### Cited Findings
- LgEval generates visualisations of recognition errors and can render differences between two label graphs as graphs (`lg2dot`). This precedent shows typed-edge diffs as an effective debugging view. — [CROHMELib LgEval doc](https://www.cs.rit.edu/~dprl/old/CROHMELib_LgEval_Doc.html)
- The RIT DPRL dataset publishes per-formula "Symbol Layout Tree" overlay PDFs, which draw relation graphs on top of formula images. — [example](https://www.cs.rit.edu/~dprl/data/visual_parsing/datasets/math-data/im2latex-25/annotation_viz/227301e73d_graph.pdf)

### Inferences (concrete outputs, OpenCV)
1. **Source overlay:** grey page, all kept edges drawn thin and light. Failing edges are drawn with `cv2.line(img, c_i, c_j, colour[type], thickness=1+int(3*min(r,3)))`. Use one colour per type, e.g. rigid = red, stack = magenta, inline = orange, caption = blue, torn-from-image = cyan.
2. **Output overlay:** the same edge ids drawn between `d_i` and `d_j` on the reflowed page. A pair far apart in the output shows up as a long line across the page, which makes "near on source, far in output" immediately visible.
3. **Heat map:** `heat_i = max_{e∋i} r_e`, splatted onto the CC masks (not boxes), blended with `cv2.applyColorMap(..., COLORMAP_INFERNO)`.
4. **Worst-k gallery:** for each of the top-10 edges, crop source and output around the pair (pad 2·line_pitch) and save them side by side with the type, r and the threshold annotated.
5. **Book dashboard:** a table of pages × (hard fails per type, worst r, LIS deficit, T(k) for blocks), sorted by severity, linking to the overlays. Regression test: store per-page vectors and fail CI if any page's hard-fail count increases.

### Gaps
- No peer-reviewed study on the effectiveness of visualising reflow errors was found. The recommendations are engineering practice.

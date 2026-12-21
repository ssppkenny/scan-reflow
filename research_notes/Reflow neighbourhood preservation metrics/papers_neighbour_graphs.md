# Neighbour graphs over connected components: Docstrum and Area Voronoi

Source notes from two primary papers, read in full. Page numbers are the journal page numbers
(Docstrum: IEEE TPAMI 15(11):1162-1173, 1993; Kise: CVIU 70(3):370-382, 1998).
Purpose: build a neighbour graph over connected components (CCs) of the source page, derive
spacing units from page statistics, and check that source neighbours stay neighbours after reflow.

---

## 1. O'Gorman, "The Document Spectrum for Page Layout Analysis" (Docstrum), TPAMI 1993

### 1.1 Preprocessing (Sec. III-B, p.1164-1165)
- Input is **text only**: "we assume here that any diagrams or pictures have already been
  separated" (p.1164). The method is not designed for figures.
- Noise: kFill filter (salt-and-pepper removal, keeps character corners). They deliberately let it
  remove some dots and periods ("the loss of these two entities does not adversely affect docstrum
  analysis", p.1164). **For us this is wrong: we must keep dots, i-dots, periods, fraction-bar
  fragments.**
- CCs from contour tracing (thin line code); per-CC features: bbox size, contour length, moments.
- **Size classes** (p.1165, Fig. 4): histogram of component size, size = **sqrt(bbox area)** in
  pixels (Fig. 4 caption). Typical histogram: a noise peak at small size, a wide high peak for
  the dominant body font, a small well-separated peak for titles. Peak detection on it; docstrum
  is run per size group "because the docstrum calculates average feature values ... a wide range
  of component sizes will increase the standard deviation of the averages" (p.1165).
  - Caps, lowercase and **sub/superscripts in equations fall within one size range** (p.1165);
    only large separations (titles vs body) need splitting.
- Default size band (Sec. III-H "Parameters", p.1169): bbox area low threshold **3 px**, high
  threshold **3 x the peak size** found by analysis. Can be run recursively for each size range.
- Later filtering (Sec. III-G, p.1168): NN pairs are *flagged* (not deleted) by component size,
  NN distance or NN angle, so the analysis can be re-run on other ranges (e.g. headline text,
  angled text in diagrams).

### 1.2 k nearest neighbours (Sec. III-A, III-C, p.1164-1165)
- For each CC i: the k closest CCs, closeness = **Euclidean distance between centroids**
  (p.1164: "angle between centroids"; Sec. III-E p.1167 confirms centroids are used throughout).
- Each pair gives D_ij(d, phi): d = centroid distance, phi = angle of the centroid vector.
  Vector treated as undirected, phi quantised to [0, 180) deg (footnote p.1165-1166 notes that
  kNN is not symmetric and a directed [0,360) version could matter for sparse layouts; not pursued).
- **k = 5** default. Justification (p.1165): want left, right, above, below neighbours "and an
  extra one for redundancy"; only cost of larger k is computation.
  - k = 2 or 3 if only text lines are needed.
  - Larger k if between-line spacing is large relative to within-line spacing: "if between-line
    spacing is greater than twice the average within-line spacing but less than three times, then
    a k value of 6 or 7 would be appropriate" (p.1165).
  - Rule implied: k must be large enough that the kth neighbour reaches the next line, i.e.
    k ~ 2 * (s_between / s_within) + 1 (our reading, not the paper's formula).
- Speed: sort by x, expand x-window until x-distance > current kth best distance (p.1165).
  Typical page 1000-5000 CCs.

### 1.3 Histograms and estimation (Sec. III-D, p.1166)
**Angle histogram -> initial orientation**
- n_phi = 180 / r_phi bins over [0,180); r_phi = **0.5 deg/bin** -> 360 bins.
- Circular (wrap-around) smoothing with a rectangular window of W_phi = **25 %** of range
  -> window length 90 bins. Not critical; must be < 50 % so the two peaks (0 and 90 deg) do not
  merge.
- Orientation = argmax of smoothed histogram.

**Distance histograms -> spacings**
- Within-line histogram: NN distances for pairs with angle within a tolerance of the orientation;
  between-line histogram: pairs within the same tolerance of orientation + 90 deg.
- Tolerance: **+-30 deg** (p.1169).
- Bins: n_d = (max - min) / r_d, r_d = **2 px/bin**.
- Smoothing window W_d = r_d (2 t_d + 1), t_d = **2 px** = tolerance "smaller than the closest
  expected peak spacing". So the window is 5 bins = 10 px at 300 dpi. "Much more critical here"
  because peaks are close and asymmetric (p.1166).
- **s_w (within-line spacing) = argmax of smoothed within-line histogram** (usually the
  inter-character peak; inter-word is a second, smaller peak further out, p.1166).
- **s_b (between-line spacing) = argmax of smoothed between-line histogram**.
- Docstrum plot clusters (p.1166): two clusters on the line axis (char spacing: near, many;
  word spacing: far, few) and one on the perpendicular axis (line spacing).

Measured values (Table I, p.1169, 300 dpi): s_w = 16.7-18.2 px, s_b = 42.2-49.4 px for journal
pages, ratio s_b/s_w ~ 2.5-2.7. Of 25 105 pairs (k=5, 5021 CCs) 13 147 survive filtering.

### 1.4 Text lines and accurate skew (Sec. III-E, p.1166-1167; III-H p.1169)
- Keep a pair as "within-line" if
  - |phi - theta| <= 30 deg (theta = estimated orientation), and
  - d <= d_max, **d_max = min(3 * s_w, sqrt(2) * s_b)** (p.1169; lower bound 0).
- **Transitive closure** (connected components of the kept-pair graph) = text lines.
- Least-squares line fit through member centroids; final orientation from these line fits
  (more accurate; prelim vs final orientation differ by up to ~3 deg in Table I).

### 1.5 Lines -> blocks (Sec. III-F, p.1167-1168; III-H p.1169)
Each text line is a segment (x_O,y_O)-(x_F,y_F). For a pair of lines i, j:
- Angle difference: theta_ij = [atan(dy_j/dx_j) - atan(dy_i/dx_i)]_180, folded to [-90, 90].
- Project endpoints of i onto the line through j:
  x_Aj = (x_Oi dx_i dx_j + x_Oj dy_i dy_j + dx_j dy_i (y_Oi - y_Oj)) / (dy_i dy_j + dx_i dx_j),
  y_Aj = (dy_j/dx_j)(x_Aj - x_Oj) + y_Oj   (Eq. 2; if dx_j = 0 compute y first);
  same for (x_Fi,y_Fi) -> (x_Bj,y_Bj).
- The two middle points of {O_j, F_j, A_j, B_j} (by x, or by y if vertical) define the overlap
  segment C-D; p_j = |CD|, signed +/- for overlap / gap. Overlap parameter p_ij = +-p_j / l_j.
- Parallel distance d^a_ij = +-p_j (gap between closer opposite endpoints if collinear).
- Perpendicular distance d^e_ij = signed distance from line i to midpoint M of C-D:
  d^e = ((x_M - x_Oi) - (y_M - y_Oi) dx_i/dy_i) / sqrt(dx_i^2/dy_i^2 + 1).
- Merge lines into the same block if (defaults, p.1169):
  - parallel: |theta_ij| <= **30 deg** (same as orientation tolerance),
  - perpendicular distance d^e <= **1.3 * s_b**,
  - and either overlap p_ij >= **0** (no overlap required) or parallel gap <= **1.5 * s_w**.
  - Setting the perpendicular threshold to 0 disables line-to-line blocking (used for TOC with
    equidistant entries, Fig. 12).
- Union-find style merging of blocks (p.1167).
- Local mode (p.1168): orientation estimated per connected group of the kNN graph; requires that
  the kth neighbour never crosses into another group; else reduce k or cap NN distance.

### 1.6 Known failure cases (Sec. IV, V, p.1170-1172)
- Larger font (titles, authors) has larger spacing -> must be processed as a separate size group;
  author names split into 4 blocks due to slightly larger font/word spacing (p.1170).
- Non-random noise in a line (gutter speckle) can flip orientation estimate by 90 deg (p.1171).
- Tables: if horizontal spacing > vertical spacing, lines are found as vertical columns (p.1171).
- Equations: sub/superscripts and limits of sums become separate short lines, re-merged at the
  blocking stage because same orientation (p.1171). Size variation in equations is "not great
  enough" to matter.
- Requires separated characters; touching characters / handwriting break it (p.1172).
- Centroid-based skew is slightly less precise than baseline methods for small skew; line fits
  fix this (p.1172).
- Block segmentation much less robust than line finding: when inter-block spacing shrinks to
  line spacing, structure alone cannot separate blocks (p.1172).
- Dots are removed by kFill / size filtering (TOC leaders filtered out, p.1170).

---

## 2. Kise, Sato, Iwata, "Segmentation of Page Images Using the Area Voronoi Diagram", CVIU 1998

### 2.1 Construction (Sec. 2.2-2.3 p.371; Sec. 4 p.373)
Area Voronoi: generators are figures g_i (CCs), d(p, g_i) = min_{q in g_i} d(p, q) (Eq. 3),
V(g_i) = {p | d(p, g_i) <= d(p, g_j) for all j != i} (Eq. 4). Approximation (Sugihara 1993):
1. Label 8-connected CCs with a border-following labeller; while tracing, **keep every R-th
   border pixel** as a sample point (p.373).
2. Drop CCs whose **border length <= N px** as noise (p.373).
3. Point Voronoi diagram of all sample points (plane sweep).
4. **Delete every Voronoi edge whose two generating points belong to the same CC** (Step 3,
   p.371). Remaining edges between CC pairs approximate the area-Voronoi boundary as polylines.
- Neighbours of a CC = CCs sharing an area-Voronoi edge E. No k, no size assumption; reflects
  shape and size (p.381). (Equivalent to the Delaunay graph of border samples collapsed to CCs.)

Parameters (Sec. 5.2, p.375): 90 dpi: N = 4, R = 4, w = 0; 300 dpi: **N = 13, R = 13, w = 2**.
N, R, w are resolution dependent; tuned on half the data.

### 2.2 Edge features (Sec. 3.1, p.372)
For edge E = {l_1..l_m} between g_1 and g_2, each segment l_i has generator pair (p_i in g_1,
q_i in g_2):
- **Minimum distance** d(E) = min_i d(p_i, q_i) (Eq. 6) = approx. the **gap (border-to-border)
  distance** between the two CCs, not the centroid distance.
- **Area ratio** a_r(E) = max(a(g_1), a(g_2)) / min(a(g_1), a(g_2)) (Eq. 7), a = pixel count.

### 2.3 Edge deletion rule (Sec. 3.2, p.372-373)
Delete E (i.e. the two CCs are "in the same component") if
- d(E) / T_d1 < 1                       (Eq. 8), or
- d(E) / T_d2 + a_r(E) / T_a < 1         (Eq. 9),
with T_d1 < T_d2. Eq. 9 is a linear trade-off in (d, a_r) space (Fig. 2): similar-sized CCs may
be up to T_d2 apart; as the size ratio approaches T_a the allowed gap shrinks to 0, so a
character next to a halftone is separated even if close.

### 2.4 Thresholds from the distance histogram (p.373)
- f_r(d): histogram of d(E) over all edges, **bin = 1 px**.
- Smooth: f(d) = (1/(2w+1)) sum_{i=d-w}^{d+w} f_r(i) (Eq. 10); w = 2 at 300 dpi.
- Peak := f(d-1) < f(d) > f(d+1). **v_1 < v_2 are the two largest peaks.**
  v_1 = inter-character gap of body text, v_2 = inter-line gap of body text.
- **T_d1 = v_1.**
- **T_d2**: smallest d > v_2 with f(T_d2) = t * f(v_2) (Eqs. 11-12), linear interpolation between
  bins. I.e. walk right of the line-gap peak until the density falls to fraction t of the peak.
  Margin is needed because some inter-line edges have d > v_2.
- **t = 0.34** (resolution independent). Result identical for **0.13 <= t <= 0.75** on the tuning
  example (Fig. 5, p.375) because the loop condition cleans up the difference.
- **T_a = 40** fixed, "approximately corresponds to the largest area ratio between characters of
  the same font and size" (p.373); resolution independent but depends on figure sizes.
- Example (Fig. 4, 300 dpi magazine, 10 deg tilt): T_d1 = 8.0 px, T_d2 = 38.0 px.
- (The paper has no "t_a / t_d"; the names are T_a, T_d1, T_d2 and t.)

### 2.5 Post-processing (p.373-375)
- **Loop condition**: boundaries must be closed loops of Voronoi edges or page border; delete any
  remaining edge with a dangling terminal (endpoint shared by no other edge and not on the page
  border). Iterated.

### 2.6 Evaluation (Sec. 5, p.375-379)
Data: nM-90dpi and nM-300dpi (16 non-Manhattan English pages, x4 skews 0(+-3)/10/30/45 deg = 64
images each), UW1 (98 Manhattan images, 300 dpi). Errors per component: fragmentation N_f/N,
over-merging N_o/N (both -> counted as over-merging).

Table 3 (fragmentation / over-merging):

| set | body text | auxiliary text | non-text |
|---|---|---|---|
| nM-90 dpi | 0.8 % / 7.2 % | 34.9 % / 6.0 % | 58.7 % / 12.5 % |
| nM-300 dpi | 2.1 % / 0.4 % | 25.9 % / 0.4 % | 65.4 % / 1.9 % |
| UW1 | 16.8 % / 5.5 % | 10.5 % / 2.7 % | 97.9 % / 2.1 % |

Failure modes (p.376-378):
- Titles / headers with large font: word gap > column gap -> T_d2 (body-text tuned) too small
  -> fragmentation.
- **UW1 body text fragmentation is mostly equations and reference lists**: wider inter-line gaps
  around a line plus wide gaps from commas/periods (Fig. 7b). Directly relevant to math books.
- Non-text: small parts (halftone blobs, words inside figures, table columns) split off because
  a_r to the body is too large for Eq. 9 and d too large for Eq. 8 (Fig. 7c).
- Over-merging: dotted ruled lines at 90 dpi; section titles / footers placed close to body;
  caption merged with figure; library stamp.
- Assumptions (p.379): body text dominates the page (most edges are body text) and body text is
  uniform (one inter-char and one inter-line gap).
- Skew independence: <= 2 (300 dpi) / 3 (90 dpi) components segmented differently across skews.

Performance (Tables 4-5, p.379, Pentium Pro 200 MHz): nM-300dpi avg 3114x3554 image, 13.6k CCs,
54k sample points, 97.7k point-Voronoi segments -> 38.8k area-Voronoi segments -> 1.7k in result
(~4 %). Time 7.03 s total: labelling 73.6 %, Voronoi 1.73 s (24.6 %), deletion 0.10 s. Voronoi
time ~ linear in sample points.

---

## 3. What to copy for the reflow neighbourhood checker

### 3.1 Graph construction
- **Use the area-Voronoi (border-sample Delaunay) adjacency as the primary neighbour graph**,
  not centroid kNN. Reasons: parameter-free neighbour definition (no k), uses gap distance
  (border-to-border) so a fraction bar, a dot and a large image all get correct proximity;
  centroid kNN fails exactly on our problem cases (a long fraction bar's centroid is far from the
  numerator digits at its ends; an image's centroid is far from its caption; Kise p.371 says the
  point approximation "is too imprecise ... pages generally contain various size and shape").
  Implementation: sample CC contours every R px, scipy.spatial.Delaunay on all samples, keep
  simplex edges whose endpoints lie in different CCs, collapse to CC pairs; per pair keep
  d_gap = min sample distance (Eq. 6) and the sample pair achieving it (gives direction).
  Equivalent and simpler: edges of the Delaunay graph of samples = dual of point Voronoi; the
  "same-CC edge removal" is just a filter.
- R must be derived from the page, not fixed: R ~ a fraction of the dominant stroke/char size
  (paper: R = 13 at 300 dpi ~ 0.3-0.5 x-height; R = N). Suggest R = max(1, round(s_gap_char/2))
  or from stroke width so that thin gaps (fraction bar vs digits) cannot hide between samples;
  the approximation error of d_gap is <= R/2 per side. Never drop tiny CCs as noise by border
  length (Kise N, Docstrum kFill) — attach them instead.
- Optionally add Docstrum directional info: for each Voronoi pair, angle of the min-distance
  sample pair (or centroid vector) relative to the line orientation -> label edge as
  within-line / between-line / other with the +-30 deg rule.

### 3.2 Spacing units from page statistics
Two complementary estimators; run both, cross-check:
- Kise style on gap distances: histogram of d_gap over all Voronoi edges, 1 px bins, smoothed
  with w (make w = round(v_1/4) or stroke-width based rather than fixed 2), take the two largest
  local maxima v_1 < v_2 -> **g_char = v_1, g_line = v_2**; T_d2 = right-side point where
  f = t f(v_2).
- Docstrum style on centre distances split by angle: within-line histogram -> s_w (char pitch),
  between-line histogram -> s_b (line pitch); orientation from angle histogram (0.5 deg bins,
  25 % circular window).
- Normalise every edge length by the unit of its direction class: within-line edges by s_w (or
  g_char), between-line edges by s_b (or g_line). This is the "spacing unit" for the
  preservation metric: a source neighbour pair at normalised distance r_src should map to
  normalised distance r_dst in the reflowed image (normalised by the reflowed page's own units,
  recomputed the same way).
- Robustness: compute units only from the dominant size class (Docstrum size histogram on
  sqrt(bbox area), band [3 px area, 3 x peak]); our pages have images/fraction bars that would
  otherwise distort the histograms (both papers assume body text dominates, Kise p.379).
  Use median/peak, never mean.

### 3.3 Which edges are "must stay neighbours"
- Strong edges (should remain adjacent after reflow): d_gap < T_d1 (Eq. 8) — glyph pieces of one
  character / touching parts (i-dot, Russian й/ё diacritics, broken glyphs, fraction bar to its
  digits).
- Medium edges: d_gap/T_d2 + a_r/T_a < 1 (Eq. 9) — same text block. Within-line ones must stay
  within-line (relative order, same line or a legitimate line break); between-line ones may be
  broken by reflow (line rewrapping) — only check they stay in the same block.
- Cross-size edges (large a_r: image vs caption/text) are exactly the boundary edges Kise keeps;
  for us they are the "caption belongs to image / text block must not join caption" signals.
  Use a_r and the gap relative to g_line to decide caption attachment (caption: gap << the
  gap to the next body block).
- Lines -> blocks merge test from Docstrum (perp <= 1.3 s_b, parallel gap <= 1.5 s_w, angle
  <= 30 deg) is a good definition of "same paragraph" for checking that the reflowed block
  structure keeps paragraphs together and does not join caption + body text.

### 3.4 Definitional vs tuned parameters

| parameter | paper | kind | recommendation |
|---|---|---|---|
| neighbour = shares area-Voronoi edge | Kise | definitional | use as is |
| delete same-CC Voronoi edges | Kise | definitional | use as is |
| d(E) = min border-pair distance | Kise | definitional | use as is |
| a_r = max/min pixel area | Kise | definitional | use as is |
| v_1, v_2 = two largest smoothed peaks | Kise | definitional (estimator) | use, with sanity check v_2/v_1 |
| T_d1 = v_1 | Kise | semi-definitional | use |
| t = 0.34 (stable 0.13-0.75) | Kise | tuned, insensitive | keep, low risk |
| T_a = 40 | Kise | tuned (same-font area ratio) | derive from page: e.g. 99th pct of a_r among within-line edges of the dominant size class |
| R = N = 13, w = 2 @300 dpi | Kise | tuned, resolution dependent | derive from stroke width / v_1 |
| k = 5 | Docstrum | tuned, rule: reach next line | not needed with Voronoi; if used, k >= 2 s_b/s_w + 1 |
| +-30 deg within-line tolerance | Docstrum | tuned, generous | keep (also used as parallelness) |
| d_max = min(3 s_w, sqrt(2) s_b) | Docstrum | tuned multiples of estimated units | good for within-line linking |
| block: perp <= 1.3 s_b, par gap <= 1.5 s_w, overlap >= 0 | Docstrum | tuned multiples | use as "same paragraph" test |
| r_phi = 0.5 deg, W_phi = 25 % (< 50 %) | Docstrum | tuned, not critical | keep |
| r_d = 2 px, t_d = 2 px, W_d = r_d(2 t_d + 1) | Docstrum | tuned, resolution dependent | scale with x-height |
| size band [3 px area, 3 x peak] on sqrt(bbox area) | Docstrum | tuned | use for estimating units only, not for dropping CCs |

### 3.5 Known traps for our books (both papers agree)
- Equations and reference lists break uniform-spacing assumptions (Kise UW1 16.8 % body text
  fragmentation; Docstrum sub/superscript short lines) -> archimedes fraction problem class.
  Fraction = three vertically stacked items with gap ~ g_line or less; must be kept as a strong
  vertical edge group, not treated as "between-line" (which reflow may break).
- Small parts near big objects (apostrophe next to a figure, figure labels) separate under Eq. 9
  because a_r is large and d is small but not < T_d1 -> need an explicit "small CC inside/adjacent
  to large CC" rule (gap < g_char and a_r > T_a -> attach to the large CC).
- Captions close to figures over-merge (Kise p.378) — use the gap ratio to the nearest body block.
- Larger-font headings: units must be per size class, else everything in a heading looks
  fragmented.

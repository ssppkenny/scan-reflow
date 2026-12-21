# Segmentation-evaluation papers: Shafait et al. 2008 and Zanibbi et al. 2013

Notes taken from the PDFs. Page references:
- **[S p.N]**: Shafait, Keysers, Breuel, "Performance Evaluation and Benchmarking of Six-Page Segmentation
  Algorithms", IEEE TPAMI 30(6), 2008, pp. 941–954. N is the journal page number. PDF page = N − 940.
- **[Z p.N]**: Zanibbi, Mouchère, Viard-Gaudin, "Evaluating structural pattern recognition for handwritten math
  via primitive label graphs", Proc. SPIE 8658 (DRR XX), 865817, 2013. N is the page number in 865817-N.

Text marked **(ours)** is our own adaptation. Everything else is from the papers.

---

## 1. Shafait, Keysers, Breuel (TPAMI 2008)

### 1.1 Old baseline: Mao–Kanungo text-line error, and why it is not enough [S p.942]
G is the set of ground-truth text-lines. It has three error subsets:
- **C (missed):** GT lines that are not part of any detected text region.
- **S (split):** GT lines whose bounding box "does not lie completely within one detected segment".
- **M (merged):** "two horizontally overlapping ground-truth lines are part of one detected segment".

The error rate is

    ρ = |C ∪ S ∪ M| / |G|                                   (Eq. 1)

"Lies completely within" means that the area overlap is significant. Significance uses **two length thresholds,
in pixels**, one horizontal and one vertical. Overlap differences smaller than the threshold in a direction are
ignored.

**Flaw [S p.942, p.948, Fig. 6 p.950]:** a segmenter that returns the whole page as one segment gets C = S = ∅.
On a single-column page M = ∅ too, so ρ = 0. On test image D047, x-y cut fell back to the whole page and got
ρ = 0.000. The real segmenters got 0.463 to 0.976. Lesson: one split/merge score can be gamed by doing nothing.
Over- and under-segmentation have to be reported separately.
**(ours)** For reflow: a checker that only penalises splits rewards a pipeline that never reflows, and a checker
that only penalises merges rewards one that cuts everything apart. Report both, plus missed and spurious ink.

### 1.2 Pixel-accurate representation [S p.943]
- The page is split into N zones Z_i. Every **foreground pixel** stores the index of its zone. The storage is a
  24-bit RGB image, so up to 2^24 labels.
- One reserved colour marks background (e.g. 0xFFFFFF) and one marks noise (e.g. 0x000000).
- Several layout levels (word, line, zone) can share one image by using different colour channels (Fig. 1).
- The representation does not depend on zone shape, so it works for non-Manhattan layouts too.
- **Only foreground (ink) pixels carry labels.** The whitespace inside a bounding polygon is not counted.

### 1.3 Building pixel ground truth [S p.943–944]
1. **Zones:** draw a polygon and fill it with the zone colour. Each foreground pixel inside takes that colour.
2. **Text-lines, where gaps are small:** draw a stroke through each line. Every connected component (CC) the
   stroke touches gets the line colour. Then **small CCs (i-dots, punctuation) take the colour of their nearest
   neighbour if it is closer than a threshold, chosen equal to the x-height** [S p.944].
   **(ours)** This is exactly the rule we need for the stray apostrophe or prime near "D" (page 73): a small CC
   belongs to its nearest large neighbour if it lies within about one x-height. The threshold is a definitional
   scale, the x-height measured on the page, not a tuned constant.

### 1.4 Pixel-correspondence graph [S p.944]
- **Inputs:** a hypothesis image H and a GT image G of the same size and with the **same foreground set**. Each
  pixel is foreground in both or background in both.
- **Bipartite graph:** one node per colour (segment) in H and one per colour in G. Noise-coloured segments may be
  removed.
- **Edge (g, h):** exists only if the two segments overlap. Its weight is

      w(g,h) = | fg(g) ∩ fg(h) |    (number of shared foreground pixels)

- For a node with total pixel count P, incident edges e_1..e_M and weights w_i:

      P = Σ_{i=1..M} w_i ,     w_i / P = fraction of the node's pixels that go to neighbour i

  This holds because the foreground sets are identical, so every pixel lands in exactly one segment on each side.
- **Perfect agreement:** the graph is a perfect matching. Every node has exactly one edge.

### 1.5 Significance [S p.944–945, p.952]
An edge incident to a node is **significant** if

    w_i / P ≥ t_r    OR    w_i ≥ t_a

- t_r is a relative threshold. It ignores fractional overlaps below t_r. They found **t_r = 0.1 "to be a good
  choice"** [S p.945].
- t_a is an absolute threshold. It stops large overlaps from being dropped just because they are below 10 % of a
  huge segment, which matters when the whole page is one segment.
- The paper says t_a "can be chosen based on the properties of the document images (minimum font size,
  resolution, ...) and the desired geometric accuracy". **UW-III (300 dpi): t_a = 500 px for zones, t_a = 100 px
  for text-lines** [S p.945].
- Note that P belongs to the node being examined. The test is therefore per endpoint, and an edge can be
  significant for a small node but not for a large one.
- **Sensitivity (Fig. 8) [S p.952]:** Voronoi on all of UW-III, zone level. They swept t_r from 0.001 to 0.5 and
  t_a from 100 to 500. Values read off the plot:

  | t_a | T_o at t_r=0.001 | T_o at t_r=0.5 |
  |-----|------------------|----------------|
  | 100 | ≈ 34.7k | ≈ 33k |
  | 500 | ≈ 32.3k | ≈ 17k |

  "Setting either t_r or t_a to a very low value makes the measure independent of the other threshold." This
  follows from the OR rule.
- **Recommendation [S p.952]:** the thresholds are *application-dependent*. "For OCR applications, just setting
  t_a to a very small value, for instance, **equal to the size of a dot**, and ignoring t_r altogether might be a
  good choice." For layout retrieval, use both thresholds, because t_r keeps the threshold low for small zones such
  as page numbers.

### 1.6 Vectorial score: exact definitions [S p.945, illustrated in Fig. 3]
A GT node with more than one significant edge is **over-segmented**. An H node with more than one significant
edge is **under-segmented**.

Let sig(v) be the number of significant edges at node v.

| Symbol | Definition (verbatim sense) | Formula |
|---|---|---|
| T_c | total correct segmentations: number of one-to-one matches between GT and H components | #{(g,h): sig(g)=sig(h)=1, the edge is g–h} |
| T_o | total over-segmentations: significant edges of GT components minus the number of GT components with at least one significant edge | Σ_{g∈G} sig(g) − #{g: sig(g)≥1} = Σ_g max(sig(g)−1, 0) |
| T_u | total under-segmentations: the same on the H side | Σ_{h∈H} max(sig(h)−1, 0) |
| C_o | over-segmented components | #{g ∈ G : sig(g) > 1} |
| C_u | under-segmented components | #{h ∈ H : sig(h) > 1} |
| C_m | missed components: GT components that match no foreground component in H | #{g : sig(g)=0} |
| C_f | false alarms: H components that match no foreground component in G | #{h : sig(h)=0} |

T_o counts the extra pieces (a GT unit cut into k pieces adds k−1). C_o counts the units that are affected.

**Fig. 3 example:** GT 1..7, hypothesis a..i.
- 2 → {b,c,d,e}: over-segmentation. T_o = 3, C_o = 1.
- {3,4} → f: under-segmentation. T_u = 1, C_u = 1.
- 1: missed (C_m = 1). a: false alarm (C_f = 1).
- 5–g, 6–h, 7–i: correct (T_c = 3).

Missed and false alarm need explanation, because the foreground sets are equal. They appear when GT or H
segments are removed (noise class, non-text) or when their overlap is not significant.

The tables normalise every count by the number of GT components and give it as a percentage, so T_o can be above
100 %.

### 1.7 Results: which algorithm fails how [S p.948–952]
**Table 2** (text-line error ρ, test set, optimised parameters, mean / stdev %):

| | Dummy | X-Y cut | Smearing | Whitespace | Text-line | Docstrum | Voronoi |
|---|---|---|---|---|---|---|---|
| mean / stdev | 48.8 / 39.0 | 17.1 / 24.4 | 14.2 / 23.0 | 9.8 / 18.3 | 8.5 / 14.4 | 6.0 / 15.2 | 5.5 / 12.3 |

Default parameters: Docstrum 11.2, Voronoi 7.5, Whitespace 12.2. Docstrum has zero errors on more than 50 % of
pages (Fig. 4).

**Table 3** (by number of columns and by photocopy):
- Dummy: 8.3 % on 1-column pages, 75.6 % on 2-column, 88.5 % on 3-column. This is the whole-page flaw again.
- Smearing: 23.5 % on 1-column, 7.9 % on 2-column, 15.1 % photocopied vs 6.6 % clean.

**Table 4** (original zone GT, 24,247 zones, % of zones):

| Alg | segs | T_c | T_o | T_u | C_o | C_u | C_m | C_f |
|---|---|---|---|---|---|---|---|---|
| Dummy | 6.60 | 0.00 | 0.00 | 93.34 | 0.00 | 6.60 | 0.00 | 0.00 |
| X-Y cut | 61.74 | 19.66 | 28.29 | 57.23 | 11.94 | 17.70 | 1.73 | 24.90 |
| Whitespace | 84.27 | 35.22 | 28.78 | 43.29 | 11.98 | 18.27 | 0.47 | 31.10 |
| Docstrum | 155.88 | 44.13 | 81.23 | 30.38 | 13.26 | 13.94 | 1.34 | 67.89 |
| Voronoi | 165.22 | 38.34 | 92.32 | 34.59 | 14.57 | 15.25 | 1.72 | 42.21 |

**Table 6** (modified zone GT: consecutive paragraphs merged if their left and right edges agree within 5 px):

| Alg | T_c | T_o | T_u | C_o | C_u | C_m | C_f |
|---|---|---|---|---|---|---|---|
| X-Y | 22.07 | 37.18 | 51.83 | 16.29 | 19.32 | 1.95 | 31.09 |
| Whitespace | 37.41 | 40.18 | 37.15 | 16.49 | 18.45 | 0.52 | 39.05 |
| Docstrum | 45.73 | 105.99 | 23.54 | 21.63 | 13.43 | 1.23 | 84.16 |
| Voronoi | 40.68 | 118.18 | 27.43 | 22.02 | 14.96 | 1.66 | 53.03 |

**Table 5** (text-line GT, 105,443 lines):

| Alg | T_c | T_o | T_u | C_o | C_u | C_m | C_f |
|---|---|---|---|---|---|---|---|
| Textline | 97.17 | 3.77 | 1.64 | 2.82 | 1.23 | 0.26 | 36.05 |
| Smearing | 92.82 | 3.30 | 1.25 | 1.64 | 0.86 | 3.92 | 38.24 |

**Failure modes per algorithm [S p.951–952, Fig. 7]:**
- **X-Y cut:** fails under noise and takes the whole page, which causes under-segmentation.
- **Whitespace:** depends on its stopping rule. Stopping early causes under-segmentation and stopping late causes
  over-segmentation.
- **Docstrum and Voronoi:** they estimate inter-character and inter-line spacing from the page, so mixed font sizes
  cause over-segmentation. Titles in large type get split into words, and zones get split into lines.
  **(ours)** This is the same failure as fractions and display formulas in a book: local spacing differs from
  body-text statistics, so a global gap threshold cuts them apart.
- **Smearing:** lines merged with noise blocks are classified as non-text, so they are missed.
- **Constrained text-line finder:** needs at least 2 CCs per line, so it misses single-digit page numbers. When
  characters of two consecutive lines merge, the lower bbox spans both lines and counts as both over- and
  under-segmentation.

Paper's caveat [S p.949]: whether over- or under-segmentation matters more depends on the application. For
line-OCR, under-segmentation is worse. For block-OCR, only under-segmentation (merged columns) is a major problem.
The weights should be set per application, not folded into one number.

---

## 2. Zanibbi, Mouchère, Viard-Gaudin (SPIE DRR 2013): label graphs and LgEval

### 2.1 Three levels of evaluation [Z p.1]
- **Symbolic** level: LaTeX string, no primitives.
- **Object** level: a partition of primitives into symbols, plus types and relations.
- **Primitive** level: every stroke or CC, and relations between primitives.

The primitive level has **no correspondence problem**: GT and output share the same primitives, so
over- and under-segmentation need no matching step.

### 2.2 Label graph [Z p.4–5]
- A directed graph over the n primitives, stored as an n×n label matrix.
  - Diagonal l_i: class label of primitive i (the symbol class of the symbol it belongs to).
  - Off-diagonal e_ij: label of edge i→j.
- **Edge labels:**
  - `*`: i and j are in the **same object** (a segmentation or merge edge).
  - `_`: no relationship.
  - `?`: absent primitive.
  - A relation label.
- **Relations are defined between objects and inherited by all their primitives.** All primitives of a symbol
  have the same incoming and outgoing edges [Z p.4].
- **Relations are hierarchical.** In 2^{x−1}, the symbols x, −, 1 are all in the superscript region of 2, so 2→x,
  2→−, 2→1 all carry Sup. In "2+2" layout, s1→s4 (first 2 to last 2) is R as well as s1→+ [Z p.4, Fig. 1(b),
  Fig. 2(c)].
- **Spatial relation set for math** [Z p.5]: above, below, adjacent-at-right (R), superscript, subscript,
  left-superscript, left-subscript, contained (e.g. in a square root), no relationship. CROHME's later LgEval
  writes these as Right, Above, Below, Sup, Sub, Inside. Syntax graphs use Arg1/Arg2/Expt instead [Z p.4, p.6].
- **Size:** n² labels. There are C^n · L^{n(n−1)} possible graphs (10^20 for n=4, C=100, L=10) [Z p.4–5].

**Missing primitives [Z p.5]:** take the union of the primitive sets. A primitive missing from one graph gets label
`?` on its node and all its edges. Edges from present primitives to absent ones are `_`. Example: "2+" compared
with "2+2" differs in 1 node and 5 edges, so ΔB = 6.

### 2.3 Metrics [Z p.6]
All are Hamming distances between the two label matrices.

    ΔC = #{ i : l_i ≠ l'_i }                       (node / class errors)
    ΔL = #{ (i,j), i≠j : e_ij ≠ e'_ij }            (directed edge-label errors)
       = ΔS + ΔR
    ΔS = edge disagreements where at least one of e_ij, e'_ij is '*'   [definition at Z p.8]
         (an incorrect merge or split between a primitive pair)
    ΔR = the remaining edge disagreements (relation errors, neither label '*')
    ΔB = ΔC + ΔL = ΔC + ΔS + ΔR                    (total Hamming distance of the matrices)

    ΔB_n = ΔB / n²                                   (fraction of label-graph entries in error; the paper
                                                      words it as "percentage of correct labels", but it is
                                                      the error fraction)

    ΔE = (  ΔC/n  +  sqrt( ΔS / (n(n−1)) )  +  sqrt( ΔL / (n(n−1)) )  ) / 3
         (mean per-primitive error over classification, segmentation, and all relations;
          if n = 1 then ΔE = ΔC/n)

**Worked example [Z p.6]:** "2+2" misread as "2 − 1²". The '+' is split into '−' and '1', with Sup from the 1 to
the last 2.

| Graph | ΔC | ΔS | ΔR | ΔL | ΔB |
|---|---|---|---|---|---|
| Layout | 2 | 2 (both '*' directions lost) | 1 (new Sup) | 3 | 5 |
| Syntax | 2 | 2 | 3 | 5 | 7 |

**Properties [Z p.7–8]:**
- ΔC, ΔL, ΔB, ΔE are proper metrics. They are symmetric and non-negative, obey the triangle inequality, and
  d(s,s) = 0.
- Cost is O(n²), but only labelled edges have to be compared, which is fast for sparse graphs.
- **Size bias:** ΔS and ΔL grow with object size. Splitting one primitive off a k-primitive object costs 2(k−1)
  directed '*' edges.
- ΔE's square roots and equal 1/3 weights "mitigate the multiplicative effect of large objects". Because ΔS is
  inside ΔL, segmentation is counted twice and so weighted more than ΔR.
- The authors contrast this with **area-based overlap metrics** (Liang; Phillips–Chhabra), which is the Shafait
  family. Splitting off the largest stroke of a 5-stroke symbol can cost more than splitting off the other four.
  Δ metrics "treat all primitives equally".

**Undirected variant [Z p.9]:** compares (n²+n)/2 labels. You can also require both directions to match.

**Multi-level [Z p.9–10]:** several label graphs over the same primitives, for example symbols→cells→matrix, or
text/figure/table layers over the page's CCs. At pixel level it is impractical: a 1000×1000 image would need
10^12 comparisons. So **use CCs as primitives, not pixels**.

### 2.4 CROHME 2012 Part III results [Z p.3, p.9]

| Sys | EXP % | ΔB_n μ (σ) % | ΔE μ (σ) % | ΣΔB | ΣΔC | ΣΔS | ΣΔR | ΣΔL |
|---|---|---|---|---|---|---|---|---|
| VII | 62.96 | 2.50 (10.0) | 4.10 (11.04) | 4011 | 420 | 1839 | 1752 | 3591 |
| VI | 40.33 | 8.03 | 13.08 | 13421 | 1269 | 2528 | 9624 | 12152 |
| III | 25.72 | 9.62 | 16.32 | 19607 | 1867 | 4658 | 13082 | 17740 |
| IV | 9.47 | 10.81 | 20.99 | 17998 | 2494 | 4073 | 11431 | 15504 |
| I | 22.84 | 16.67 | 21.74 | 36303 | 1737 | 4818 | 29748 | 34566 |
| II | 3.70 | 23.16 | 35.11 | 44688 | 4119 | 16672 | 23897 | 40569 |
| V | 4.94 | 52.12 | 54.73 | 109726 | 4881 | 81599 | 23246 | 104845 |

- Rankings by expression rate and by ΔB_n differ (IV/I and II/V swap). Primitive-level and object-level metrics
  are complementary.
- For the best system, the most frequent edge confusion is `_` ↔ `R`. Symbols placed on the wrong baseline lose
  inherited adjacencies.
  **(ours)** One misplaced superscript causes many ΔR errors through inheritance.

---

## 3. Adapting both to the reflow checker (ours)

### 3.1 What "ground truth" and "hypothesis" mean here
- **Primitives:** ink connected components (CCs) of the source page. After reflow every CC is either placed in the
  output by a known translation (and scale, if any) or dropped. We know this mapping from the pipeline, or can
  recover it by template matching.
  - This gives the **identical foreground set** that Shafait requires, and the **shared primitives** that Zanibbi
    requires.
  - Ink that is lost or duplicated is the `?` absent-primitive case (C_m and C_f).
- **Source structure is the reference** ("GT"). The output arrangement is the hypothesis. No human GT is needed.
  The source page is its own ground truth for every relation the reflow must not change.

### 3.2 Shafait layer: units that must not be cut, and units that must not be glued
- **Reference partition R:** rigid source units. These are words (CCs joined by intra-word gaps), and formula and
  figure blocks (CC clusters joined by vertical relations: fraction bar ↔ numerator/denominator, sub/sup, limits,
  figure strokes and labels).
- **Hypothesis partition H:** the pipeline's movable units, i.e. the sets of CCs that received the same
  translation vector. Group CCs by displacement Δ = (dx, dy) to within ±1 px, then split by connectivity.
- **Graph:** the pixel-correspondence graph R ↔ H with w = shared ink pixels.
  - **C_o / T_o:** a rigid unit cut across ≥ 2 movable units. These are the fraction split and figure-in-several-
    parts cases (page 174 "second image split into several parts").
  - **C_u / T_u:** a movable unit that spans ≥ 2 reference units of **different type or block**. This is the
    caption merged with the text block on page 174.
  - **C_m:** source ink that is absent in the output.
  - **C_f:** output ink with no source.
- **Significance:** use the OR rule `w/P ≥ t_r OR w ≥ t_a`.
  - Follow Shafait's OCR advice: **t_a = dot area** and ignore t_r (t_r → 1). Then even a detached i-dot,
    apostrophe or prime counts as a split.
  - t_a must be **definitional, scaled from the page**: t_a ≈ the area of the median period/dot CC on the page,
    or (0.15·x_height)² as a fallback. Never a fixed pixel count, since our books vary in dpi. The UW-III numbers
    (100 / 500 px at 300 dpi) are dataset-tuned and should not be copied.
- **Attaching small CCs:** apply Shafait's rule before building R. A small CC joins its nearest large CC if the
  distance is < 1 x-height (definitional). This fixes the page 73 apostrophe-near-D class of errors in the
  reference itself.
- **Report the vector,** not a scalar. Gate on C_o, C_u, C_m and C_f separately. The whole-page dummy shows that a
  single score hides under-segmentation.

### 3.3 Zanibbi layer: relations between neighbouring CCs
- **Sparse edges:** only pairs of source neighbours, e.g. Delaunay or k-NN on CC boxes, or pairs within about
  2 x-heights. This keeps the cost O(n), in line with the paper's sparse-comparison note.
- **Source edge labels e_ij:**
  - `*` if i and j are in the same rigid unit (from 3.2).
  - Otherwise one of {Right, Left, Above, Below, Sup, Sub, Inside, `_`}, computed from the boxes relative to the
    baseline and x-height.
  - Inherit object relations as Zanibbi does: the relation of unit A to unit B applies to all their CC pairs.
- **Output edge labels e'_ij:** the same classifier run on the output geometry, with `*` defined as "same
  displacement vector and still adjacent".
- **Counts:**
  - ΔS: rigid pairs broken (`*`→other) plus false merges (other→`*`).
  - ΔR: relation changes.
  - ΔC: node-label changes, such as text vs figure vs caption classification. This covers the page 174 caption
    classified as text.
- **Allowed changes are the reflow's legal moves.** The edge between the last word of a line and the first word of
  the next (`Right` → `_`/"next line"), and the inter-word gap width, are allowed. These edges form a **whitelist
  E_break**: pairs that touch at an inter-word gap on a shared baseline in the source.
  - Score ΔS and ΔR only on E \ E_break.
  - On E_break, check order only: reading-order rank must be preserved.
- **Normalisation:** use ΔE-style per-page or per-block scores, with sqrt on the edge terms so that big figures
  (many CCs) do not dominate. Also report raw counts, because any ΔS > 0 inside a formula is a defect regardless
  of size.
- **Combine with distance:** Zanibbi labels are categorical. To meet the "near pixels must stay near" requirement,
  for each preserved non-break edge also test that the relative offset vector is unchanged:
  `‖(p'_j − p'_i) − (p_j − p_i)‖ ≤ ε`, with ε about 1–2 px, which is definitional for a rigid move. A violation
  counts as a ΔS-type error even when the relation label happens to survive.

### 3.4 Which parameters are definitional and which are tuned

| Parameter | Source | Status for us |
|---|---|---|
| Foreground-only pixel labels; bipartite edge weight = shared ink | S p.943–944 | definitional |
| Over-seg = GT node with > 1 significant edge; under-seg = H node with > 1 | S p.945 | definitional |
| T_o / T_u = Σ max(sig − 1, 0); C_o / C_u / C_m / C_f counts | S p.945 | definitional |
| OR significance rule | S p.944 | definitional form |
| t_r = 0.1 | S p.945 | tuned for UW-III layout; for us drop it (t_r → 1) as the OCR case advises |
| t_a = 500 / 100 px | S p.945 | tuned for UW-III at 300 dpi; replace with dot area measured on the page |
| Small-CC attach distance = x-height | S p.944 | definitional, scales with the page |
| 5 px paragraph-merge tolerance | S p.949 | dataset-specific; ignore |
| Label-graph Hamming ΔC, ΔS, ΔR, ΔL, ΔB | Z p.6 | definitional |
| ΔE weights 1/3 and sqrt on edge terms | Z p.6–7 | a design choice against size bias; keep, but also report raw counts |
| Relation label set | Z p.5 | domain choice; ours = {R, L, Above, Below, Sup, Sub, Inside, _, *} |
| Neighbour graph radius / k; relation-classifier geometry thresholds | ours | tuned; express in x-height units |
| ε for rigid-offset preservation | ours | definitional (≈ 1–2 px rounding) |
| Break-edge whitelist (inter-word gaps) | ours | definitional from the reflow model; the word-gap detector inside it is tuned |

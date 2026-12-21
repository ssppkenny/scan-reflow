# Neighbourhood / topology preservation metrics for checking reflowed pages

Setting used throughout: N ink components (glyphs, words or blobs) with source centres x_i on the scanned page and destination centres y_i in the reflowed output. d_ij = |x_i − x_j|, d̂_ij = |y_i − y_j|. ρ_ij = rank of j among i's neighbours in the source; r_ij = rank in the destination. A "tear" means source neighbours that end up far apart. A "false neighbour" means components that were far apart on the source page and end up adjacent.

Method note: PDF downloads could not be turned into text in this environment (no poppler, no PDF library). Formulas therefore come from HTML or ar5iv versions where possible. Where a formula comes from my own knowledge and was not confirmed against a fetched source, it is marked **[unverified]**.

---

## Q1. Dimensionality-reduction quality measures (T&C, MRRE, co-ranking, Q_NX/LCMC/R_NX, k-NN preservation, stress)

### Takeaway
Rank-based measures built on the co-ranking matrix are the standard framework. **Continuity**, the extrusion side (upper triangle of the co-ranking matrix), measures "near became far", i.e. tears. **Trustworthiness**, the intrusion side, measures "far became near", i.e. false neighbours. Q_NX, LCMC and R_NX count only preserved neighbours (true positives). Being rank-based, all of them ignore rigid motions and uniform scaling, which suits reflow, but they cost O(N² log N) on the full set. For reflow they should be computed over a restricted K (K ≈ 4–10) using k-NN queries.

### Cited Findings
- **Ranks (ties broken by index):** r̂_ij = |{k : d̂_ik < d̂_ij or (d̂_ik = d̂_ij and 1 ≤ k < j ≤ n)}|, and the same with d for r_ij. **Co-ranking matrix:** q_kl = |{(i,j) : r̂_ij = k and r_ij = l}|, "the 2d-histogram of the ranks". — [Kraemer, Reichstein, Mahecha 2018, R Journal "dimRed and coRanking"](https://journal.r-project.org/archive/2018/RJ-2018-039/index.html)
- Reading the matrix (Kraemer's orientation, with rows = low-dimensional rank): "if most of the non-zero entries are in the lower triangle, then the DR collapsed far away points onto each other; if most of the non-zero entries are in the upper triangle, then the DR teared close points apart." Cost: computing the matrix "requires sorting every row of the distance matrix twice. It therefore scales with O(n² log n)." — [Kraemer et al. 2018](https://journal.r-project.org/archive/2018/RJ-2018-039/index.html)
- Lueks et al. use Lee & Verleysen's orientation, with rows = high-dimensional rank ρ. **Intrusion:** ρ_ij > r_ij (j moved closer). **Extrusion:** r_ij > ρ_ij (j moved away). **Mild K-intrusion:** r_ij < ρ_ij ≤ K. **Hard K-intrusion:** r_ij ≤ K < ρ_ij. Extrusions are defined the same way with ρ and r swapped. "Errors of a DR mapping correspond to off-diagonal entries of this co-ranking matrix." — [Lueks, Mokbel, Biehl, Hammer 2011, arXiv:1110.3917](https://ar5iv.labs.arxiv.org/html/1110.3917)
- **Q_NX(K) = (1/(KN)) Σ_{k=1..K} Σ_{l=1..K} q_kl**: the fraction of K-neighbourhoods shared by both spaces. **LCMC(K) = Q_NX(K) − K/(N−1)**, which corrects for chance (Chen & Buja 2009). **Q_local = (1/K_max) Σ_{K≤K_max} Q_NX(K)** and **Q_global = (1/(N−K_max)) Σ_{K≥K_max} Q_NX(K)**, where K_max = argmax LCMC. **R_NX(K) = ((N−1)Q_NX(K) − K)/(N−1−K)**, which is 0 for a random embedding and 1 for a perfect one (Lee et al. 2013). **AUC_lnK(R_NX) = Σ_{K=1..N−2} R_NX(K)/K ÷ Σ_{K=1..N−2} 1/K**: a parameter-free score that favours local structure. — [Kraemer et al. 2018](https://journal.r-project.org/archive/2018/RJ-2018-039/index.html); [coRanking R package docs](https://search.r-project.org/CRAN/refmans/coRanking/html/R_NX.html)
- Lee & Verleysen map these measures onto information retrieval. "The LCMC quantifies the true positives, the T&C focus on the false positives and false negatives, and the MRREs encompass the positives (true and false) and negatives (true and false)." They also note that "the two criteria [T&C] distinguish two kinds of errors: faraway points that becomes neighbors and neighbors that are embedded faraway from each other." In T&C the normalising factor "considers the worst case, i.e. ranks are reversed." Because the retrieved and relevant sets have the same size K, the number of false positives equals the number of false negatives. — [Lee & Verleysen, ESANN 2008 "Rank-based quality assessment of nonlinear dimensionality reduction"](https://perso.uclouvain.be/michel.verleysen/papers/esann08jl.pdf)
- **Trustworthiness:** T(k) = 1 − 2/(nk(2n−3k−1)) · Σ_i Σ_{j ∈ U_k(i)} (r(i,j) − k). Here U_k(i) is the set of points in i's k-NN in the embedding but not in the original, and r(i,j) is the rank in the original space. It penalises intrusions in proportion to how far away they originally were. **Continuity** is the same with the roles swapped: points in the original k-NN missing from the embedding, penalised by their embedded rank. Both range over [0,1]. — [scikit-learn `sklearn.manifold.trustworthiness`](https://scikit-learn.org/dev/modules/generated/sklearn.manifold.trustworthiness.html); [checkatlas docs](https://checkatlas.readthedocs.io/en/latest/metrics/dimred/trust_continuity/). The original paper is Venna & Kaski, ICANN 2001, "Neighborhood preservation in nonlinear projection methods: an experimental study". scikit-learn implements trustworthiness only. Continuity is trustworthiness(Y, X), i.e. the call with its arguments swapped.
- **Co-ranking form of T&C** (as reported by WebFetch, consistent with the definitions above): T(K) = 1 − 2/(NK(2N−3K−1)) Σ_{k>K} Σ_{l≤K} (k−K) Q_kl, and C(K) = 1 − 2/(NK(2N−3K−1)) Σ_{k≤K} Σ_{l>K} (l−K) Q_kl, with k = high-dimensional rank and l = low-dimensional rank. — derived from [Lee & Verleysen 2008](https://perso.uclouvain.be/michel.verleysen/papers/esann08jl.pdf). The extracted PDF text lost the typeset symbols, so the exact notation is **[unverified]**.
- **Fixing the coupling of K:** Lueks et al. point out that K mixes "region of interest" with "error tolerance". They split it into two parameters: w_s(ρ,r,κ_s) = 0 if ρ > κ_s and r > κ_s, else 1, and w_t(ρ,r,κ_t) = 0 if |ρ−r| > κ_t, else 1. Then Q'_NX(κ_s,κ_t) = (1/(κ_s N)) Σ_i Σ_j w_s·w_t. There is also a **per-point** version Q'_i = (1/(2κ_s N)) Σ_j [w_s w_t(ρ_ij,r_ij) + w_s w_t(ρ_ji,r_ji)]. — [Lueks et al. 2011](https://ar5iv.labs.arxiv.org/html/1110.3917)
- **Precision/recall view (NeRV):** Venna et al. define visualisation quality as information retrieval of neighbours. "The fundamental tradeoff between precision and recall ... can then be quantified", and "the user needs to give the relative cost of missing similar points vs. retrieving dissimilar points". Missed neighbours are tears and lower recall. Retrieved non-neighbours are false neighbours and lower precision. — [Venna, Peltonen, Nybo, Aidos, Kaski, JMLR 11:451–490, 2010](https://jmlr.org/papers/v11/venna10a.html)
- **Sammon stress:** E = (1/Σ_{i<j} d*_ij) Σ_{i<j} (d*_ij − d_ij)²/d*_ij, with d* = original distance. Dividing by d* weights small original distances heavily, so it is the stress variant most sensitive to tearing apart close pairs. — [Wikipedia, Sammon mapping](https://en.wikipedia.org/wiki/Sammon_mapping) (Sammon 1969, IEEE Trans. Computers 18(5))
- **Kruskal–Shepard error, as used in SOMperf:** KSE = (1/(N(N−1))) ‖D^X − D^map‖²_F, where both distance matrices are first scaled to [0,1]. — [Forest et al. 2020, "A survey and implementation of performance metrics for self-organized maps", arXiv:2011.05847](https://ar5iv.labs.arxiv.org/html/2011.05847)
- **Other distance-correlation scores:** cophenetic correlation (correlation of the two distance matrices) and residual variance 1 − r²(D, D̂). — [Kraemer et al. 2018](https://journal.r-project.org/archive/2018/RJ-2018-039/index.html)
- **Tooling:**
  - pyDRMetrics (Python, Heliyon 7(2) e06199, 2021) computes the co-ranking matrix, trustworthiness, continuity, co-k-NN size (Q_NX) and LCMC. — [PyPI pyDRMetrics](https://pypi.org/project/pyDRMetrics/0.0.5); [DOAJ record](https://doaj.org/article/d914d05357e948958afaeffb7bb8a613)
  - The `coranking` Python package offers trustworthiness, continuity and LCMC over a range of K. — [coranking docs](https://coranking.readthedocs.io/en/latest/_modules/coranking/metrics.html)
  - R: coRanking and dimRed. — [CRAN coRanking](https://search.r-project.org/CRAN/packages/coRanking/coRanking.pdf)
- **Benchmark survey:** Espadoto et al. score projections with trustworthiness, continuity, neighbourhood hit, normalised stress and Shepard-diagram goodness. Its taxonomy also names "false neighbors" and "missing neighbors". — [Espadoto, Martins, Kerren, Hirata, Telea, IEEE TVCG 27(3) 2021, DOI 10.1109/TVCG.2019.2944182](https://webspace.science.uu.nl/~telea001/uploads/PAPERS/TVCG19/paper.pdf); [project page](https://mespadoto.github.io/proj-quant-eval/post/experiment)
- The vocabulary of distortions is "missing neighbors" (tears) and "false neighbors". — [Nonato & Aupetit, IEEE TVCG 2018 survey](https://qcai.qcri.org/publications/multidimensional-projection-for-visual-analytics-linking-techniques-with-distortions-tasks-and-layout-enrichment); [Jeon, Aupetit et al. arXiv:2201.06379](https://arxiv.org/pdf/2201.06379.pdf)

### Inferences
- **Mapping to reflow.** Continuity(K) and recall-style counts catch "near components became far". This is the main failure the user describes: a caption or apostrophe separated from its image, or a fraction's numerator moved away from its denominator. Trustworthiness and precision catch "far components became near", e.g. a caption glued onto a body-text block. Track both, separately.
- **What the measures are insensitive to.** Rank measures ignore translation, rotation and uniform scale. Rigid word blocks therefore score perfectly inside the word. Errors show up only at block boundaries, which is the right behaviour.
- **Per-point scores are what matter.** The per-point form (Lueks' Q'_i, or each point's own contribution to the T/C sums) lets you flag the specific components responsible instead of one page-level number. A single page-level T/C average would hide one broken fraction among 3000 glyphs.
- **Cost.** With a KD-tree k-NN, both spaces cost O(N log N). Only ranks up to some cap K' (e.g. 50) are needed. Anything beyond K' can be treated as "rank > K'", a capped penalty, which also bounds how much one legitimate line break can cost.
- **MRRE [unverified, from standard literature].** MRRE_hd(K) = (1/H_K) Σ_i Σ_{j∈N_K^src(i)} |ρ_ij − r_ij|/ρ_ij and MRRE_ld(K) = (1/H_K) Σ_i Σ_{j∈N_K^dst(i)} |ρ_ij − r_ij|/r_ij, with H_K = N Σ_{k=1..K} |N−2k|/k. MRRE_hd is the extrusion (tear) side.
- **Kruskal stress-1 [unverified, textbook].** S = sqrt(Σ(d_ij − d̂_ij)²/Σ d_ij²). Distance-based stresses are a poor fit for reflow, because reflow legitimately changes large distances. Line breaks move words by a whole line width. Only local, rank-based or rigid-fit measures are appropriate.

### Gaps
- The verbatim MRRE normaliser and the exact co-ranking-form T&C notation could not be confirmed; the PDF text extraction lost the typeset symbols.
- The original Chen & Buja 2009 (JASA) LCMC paper was not fetched directly. Its formula is taken from Kraemer et al. and Lueks et al.

---

## Q2. Topology preservation of maps (SOM literature)

### Takeaway
The SOM measures compare a grid (map) neighbourhood with an input-space neighbourhood. The two most transferable to reflow are Kiviluoto's topographic error, which asks "are the two nearest things still adjacent?", and Villmann's topographic function, which asks "how far apart are units whose Voronoi cells touch?". The topographic product is aimed at choosing the right map dimension and is less suitable.

### Cited Findings
- **Topographic error (Kiviluoto 1996):** TE = (1/N) Σ_i 1[δ(b¹_i, b²_i) > 1]. This is the "fraction of samples whose best and second-best matching units are not neighbors on the map". Range [0,1]. — [Forest et al. 2020](https://ar5iv.labs.arxiv.org/html/2011.05847); [TU Wien SOM Toolbox quality measures](https://www.ifs.tuwien.ac.at/dm/somtoolbox/qualityMeasures.html)
- **Topographic product (Bauer & Pawelzik 1992):** n^δ_k(j) is the k-th neighbour of j on the map and n^d_k(j) is its k-th neighbour in input space.
  - Q₁(j,k) = d(m_j, m_{n^δ_k(j)}) / d(m_j, m_{n^d_k(j)})
  - Q₂(j,k) = δ(j, n^δ_k(j)) / δ(j, n^d_k(j))
  - P₃(j,k) = [Π_{l≤k} Q₁(j,l) Q₂(j,l)]^{1/(2k)}
  - TP = (1/(K(K−1))) Σ_j Σ_{k<K} log P₃(j,k)

  TP < 0 means the map dimension is too low, TP = 0 means it fits, TP > 0 means the dimension is too high or neighbourhoods are violated. "It cannot distinguish natural manifold folding from violation-induced folding." — [Forest et al. 2020](https://ar5iv.labs.arxiv.org/html/2011.05847); [Bauer & Pawelzik, IEEE TNN 3(4):570–579, 1992 (abstract)](https://katalog.lib.cas.cz/KNAV/EdsRecord/cmedm,18276457); [Bauer, Pawelzik, Geisel, NIPS 4, 1991](https://papers.nips.cc/paper_files/paper/1991/hash/389bc7bb1e1c2a5e7e147703232a88f6-Abstract.html). The measure was originally the "wavering product" from nonlinear dynamics (NIPS abstract).
- **Topographic function (Villmann, Der, Herrmann, Martinetz 1997):** R_c is the receptive (Voronoi) field of unit c. f_c(k) = |{c' : R_c ∩ R_c' ≠ ∅ ∧ δ(c,c') > k}| and TF(k) = Σ_c f_c(k). It vanishes if and only if the map is topology-preserving. Receptive-field adjacency "can be estimated from a connectivity matrix linking each BMU to its second BMU" (the induced Delaunay graph), without computing the full Voronoi diagram. — [Forest et al. 2020](https://ar5iv.labs.arxiv.org/html/2011.05847); [IEEE TNN 8(2):256–266, 1997 record](https://acnpsearch.tweb-dev.unibo.it/singlejournalindex/4147395)
- **C-measure (Goodhill & Sejnowski):** C = Σ_i Σ_{j<i} d(x_i,x_j) δ(b_i,b_j), to be maximised. **Combined error (Kaski & Lagus):** quantisation error plus the shortest map path between BMU1 and BMU2, measured in prototype distances. — [Forest et al. 2020](https://ar5iv.labs.arxiv.org/html/2011.05847)
- **Code:** the SOMperf Python library implements TE, TP, TF, C, KSE, CE and neighbourhood preservation/trustworthiness. The authors note that open-source implementations were otherwise "almost impossible to find". — [Forest et al. 2020](https://arxiv.org/abs/2011.05847)

### Inferences
- **Reflow version of topographic error.** For each component i, take its nearest source neighbour nn₁(i). Count a violation if in the destination nn₁(i) is not within a "same-line adjacent" distance of y_i and the pair is not an allowed break (see Q5). This is O(N log N) and very interpretable.
- **Reflow version of the topographic function.** Build the source Delaunay graph, or its touching-Voronoi-cell graph. Measure each Delaunay edge's destination separation in "hops", e.g. grid steps or rank. f(k) = number of source-adjacent pairs separated by more than k in the destination. The curve f(k) shows the tear distribution.

### Gaps
- Zrehen's measure (1993, ICANN) could not be found in any fetched source. It is reported elsewhere as counting "intruder" units in the hypersphere spanned by two neighbouring prototypes, but that description is **[unverified]**.
- The exact normalisation of TF was only partly described ("divide by K(K−3^p)").

---

## Q3. Graph-based approaches (proximity graphs, edge stretch, local rigid/affine fits)

### Takeaway
Build a sparse proximity graph on the source components, such as Delaunay, Gabriel, RNG or k-NN. For every edge, compute destination length divided by source length (edge "dilation"), and test whether the edge survives in the destination graph. Then fit a local Procrustes (rigid or similarity) transform per neighbourhood and use the residual. This gives an O(N log N), per-edge, explainable tear detector that is far cheaper than full co-ranking.

### Cited Findings
- **Containment chain:** EMST ⊆ RNG ⊆ Gabriel ⊆ Delaunay. The Gabriel graph and EMST can be extracted from the Delaunay triangulation in O(n) time, and the RNG in O(n log n) (Supowit). The Urquhart graph (Delaunay minus each triangle's longest edge) approximates the RNG.
  - RNG: an edge pq exists if no third point is closer to both p and q than they are to each other (Toussaint 1980).
  - Gabriel: an edge exists if the disk with pq as diameter is empty.

  — [Wikipedia, Relative neighborhood graph](https://en.wikipedia.org/wiki/Relative_neighborhood_graph); [MathWorld](https://mathworld.wolfram.com/RelativeNeighborhoodGraph.html); [DTIC ADA318637](https://apps.dtic.mil/sti/pdfs/ADA318637.pdf)
- **Local Procrustes measure (Goldberg & Ritov 2009, Machine Learning 77:1–25):**
  - Per neighbourhood: G(X,Y) = inf over A with AᵀA = I, and b, of Σ‖x_i − A y_i − b‖² = inf_A ‖H(X − YAᵀ)‖²_F, with H = I − (1/k)11ᵀ.
  - Solution: SVD of XᵀHY = ULVᵀ, giving A = UVᵀ.
  - Normalised: R_N = (1/n) Σ_i G(X_i,Y_i)/‖HX_i‖²_F.
  - Conformal variant R_C allows a per-neighbourhood scale c = tr(L)/tr(YᵀY).

  The paper states that it measures **only local quality**: it does not penalise distant points embedded close together and does not claim to detect tears. — [Goldberg & Ritov, arXiv:0806.2669](https://ar5iv.arxiv.org/html/0806.2669)

### Inferences
- **Recommended edge-level metric for reflow:** source Delaunay or Gabriel graph E on component centres, or better on component boxes, using the minimum gap between bounding boxes rather than centre distance.
  - For each edge e = (i,j), stretch s_e = d̂_ij/d_ij, or a gap-based version.
  - Report the fraction of edges with s_e > τ (e.g. τ = 2–3) and the maximum stretch over "must-keep" edges.
  - This is the discrete analogue of the Lipschitz constant and of the "stretch factor/dilation" in geometric spanner theory, restricted to graph edges.
- **False neighbours:** build the destination Delaunay graph too. Destination edges whose endpoints are not within a few hops in the source graph are false neighbours (the trustworthiness side).
- **Graph similarity:** edge Jaccard |E_src ∩ E_dst|/|E_src ∪ E_dst| over the Delaunay or k-NN graphs is a cheap global summary. It is equivalent in spirit to Q_NX at small K.
- **Local rigidity:** apply Procrustes on each component's k-NN (k ≈ 6) with a rigid transform (rotation fixed at 0 for text, so just translation) and take the residual. Words that move rigidly give a residual of about 0. A stretched or torn neighbourhood, such as a fraction bar separated from its digits or a broken image, gives a large residual. Because reflow output is axis-aligned, an even cheaper version is the per-neighbourhood variance of the displacement vectors y_i − x_i (after scale normalisation). Zero variance means rigid motion.

### Gaps
- No source was found applying proximity-graph edge stretch to document reflow specifically. This combination is my own proposal.
- No direct citation was fetched for geometric spanner dilation (e.g. Narasimhan & Smid, *Geometric Spanner Networks*).

---

## Q4. Mesh / map distortion measures (stretch, bi-Lipschitz, seams)

### Takeaway
Texture-mapping work defines distortion through the singular values of the local Jacobian: an RMS stretch (L2) and a worst-case stretch (L∞ = largest singular value). Bi-Lipschitz constants are the global worst case. These continuous measures need adapting before they apply to reflow. Reflow is piecewise rigid (Jacobian = I almost everywhere) with discontinuities, which play the role of UV seams. The meaningful quantity is therefore the amount and placement of "seam" (cut) length, not the Jacobian stretch.

### Cited Findings
- **Sander, Snyder, Gortler, Hoppe, "Texture Mapping Progressive Meshes", SIGGRAPH 2001 (pp. 409–416, DOI 10.1145/383259.383307):** "The larger and smaller singular values of the Jacobian ... represent the largest and smallest length obtained when mapping unit-length vectors from the texture domain to the surface, i.e. the largest and smallest local 'stretch'." They "define two stretch norms": L2 is "the root mean square stretch over all directions" and L∞ "is the greatest stretch, i.e. the maximum singular value". Both go to infinity as the parametrisation degenerates. The paper describes a trade-off between texture stretch and deviation, and treats chart boundaries (seams) separately. — [hhoppe.com/tmpm.pdf](https://www.hhoppe.com/tmpm.pdf); [project page](https://www.hhoppe.com/proj/tmpm/). The standard form is L2 = sqrt((Γ²+γ²)/2), L∞ = Γ **[formula symbols unverified: the PDF text extraction lost them]**.
- **Bi-Lipschitz:** f is bi-Lipschitz with constant L if (1/L)|x−y| ≤ |f(x)−f(y)| ≤ L|x−y|. **[textbook definition, no source fetched]**

### Inferences
- **Why a global bi-Lipschitz constant fails.** Any line break makes it unbounded: two adjacent letters at a break move a full column width apart. A useful version is a **restricted Lipschitz constant** over must-keep relations only: L_keep = max over e ∈ E_keep of d̂_e/d_e. Equivalently, use a robust quantile such as the 99th percentile instead of the maximum.
- **Seam-length analogue.** Seam length = Σ source-boundary length of the cuts introduced by the reflow, i.e. the sum over cut Delaunay edges of their source length or "contact length". A good reflow cuts only along inter-word gaps and line boundaries, so seams at allowed positions are free and seams through tight clusters are penalised. Penalise each cut edge by how tight it was in the source, e.g. a weight of exp(−gap/σ), where σ is about the inter-letter gap. Cutting an edge across a 1 px gap inside a formula costs a lot; cutting across a word space costs little.
- **Images and figures.** An image split into several parts is a seam through an internally connected region. Detect it by checking whether every connected component in the source keeps the identity transform (residual 0) in the destination. This is the Procrustes residual at component level.

### Gaps
- I did not find a cartogram or map-projection "tear" metric in fetched sources. The cartogram literature mostly measures topology errors as adjacency loss, which is the same as edge breakage in Q3, but this is **[unverified]**.

---

## Q5. Robustness when the mapping is intentionally discontinuous (line breaks, hyphenation, column changes)

### Takeaway
No off-the-shelf DR measure understands *legitimate* tears. The practical approach is to (a) classify each source proximity edge by relation type, such as intra-glyph-cluster, intra-word, inter-word same line, inter-line, or object–caption. Then (b) give each class a different tolerance or weight, and (c) evaluate tears with tolerance-decoupled rank measures (Lueks' κ_s/κ_t) or precision/recall with user-set costs (NeRV). The literature supplies the tools for (c). Parts (a) and (b) are design choices specific to this problem.

### Cited Findings
- **Error tolerance is the knob.** Lueks et al. argue that a single K conflates the region of interest with error tolerance. Their w_t(|ρ−r| ≤ κ_t) weighting lets small rank changes go unpenalised, e.g. a neighbour moving from rank 2 to rank 4 after a line break, while large changes are still caught. — [Lueks et al. 2011](https://ar5iv.labs.arxiv.org/html/1110.3917)
- **Asymmetric costs are principled.** NeRV makes the user "give the relative cost of missing similar points vs. retrieving dissimilar points". — [Venna et al. 2010](https://jmlr.org/papers/v11/venna10a.html)
- **Graded penalties.** Trustworthiness and continuity penalise errors in proportion to rank excess rather than 0/1, so a "mild" displacement costs little and a "hard" one costs a lot. — [scikit-learn](https://scikit-learn.org/dev/modules/generated/sklearn.manifold.trustworthiness.html); [Lueks et al. 2011](https://ar5iv.labs.arxiv.org/html/1110.3917)
- **Local measures miss far-became-near.** Local measures like Procrustes need an explicit extra penalty for distant points mapped close together. — [Goldberg & Ritov](https://ar5iv.arxiv.org/html/0806.2669)

### Inferences (proposed design for the reflow checker)
1. **Units.** Use connected components (or merged glyph clusters) with bounding boxes. Do not use centres alone, because gaps between boxes reflect typographic adjacency better.
2. **Source graph.** Use Delaunay or Gabriel on box centres, plus box-gap distances. Label each edge using the existing segmentation (same word / same line / adjacent lines / block–caption / within-figure). Also use a **segmentation-independent** label: an edge is "tight" if its gap < α × the median inter-letter gap. Tight edges are must-keep regardless of what the segmenter said. This catches unknown books: fractions, superscripts, apostrophes and accents near letters are tight edges by geometry even when the classifier mislabels them.
3. **Allowed breaks.** Inter-word edges on the same line may stretch arbitrarily, but only if the destination puts the two words in reading order (first word's index < second's). Inter-line edges may change in any way consistent with reading order. Everything else is must-keep.
4. **Per-edge metrics:**
   - (i) stretch s_e = gap_dst/gap_src for must-keep edges, with a violation if s_e > τ or if the relative displacement direction changes (order flip, e.g. a superscript moving below its base);
   - (ii) order consistency: for allowed-break edges, a reading-order inversion is a violation;
   - (iii) false neighbours: destination Delaunay edges joining components more than h hops apart in the source graph that are not explained by reflow adjacency (end of line i to start of line i+1). This catches "caption glued to text block".
5. **Per-component rigidity:** displacement variance or Procrustes residual over the component's tight-edge neighbourhood. It should be 0 within a word, a formula or an image.
6. **Aggregate scores:** report a **continuity-style** score and a **trustworthiness-style** score restricted to must-keep relations, i.e. the co-ranking computed only over tight-edge pairs. Also report the maximum per-edge violation, because one broken fraction must fail the page even if 99.9% of edges are fine. Use quantiles and maxima, not means.
7. **Calibration:** compute the same metrics on pages known to be good (user-approved) and use their distributions to set τ and h. This replaces book-by-book visual checking with automatic outlier flags.

### Gaps
- I found no published metric designed for document reflow or piecewise-rigid maps with typed allowed discontinuities. The design above combines established pieces (proximity graphs, T&C, κ_t tolerance, Procrustes) but is untested.
- I found no source measuring how often legitimate typographic relations (fractions, sub/superscripts, diacritics) fall under a fixed "tight gap" threshold. This would need empirical calibration on the project's books.

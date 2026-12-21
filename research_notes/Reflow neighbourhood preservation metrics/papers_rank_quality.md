# Lee & Verleysen 2009: rank-based quality criteria (co-ranking matrix)

J.A. Lee, M. Verleysen, "Quality assessment of dimensionality reduction: Rank-based criteria",
*Neurocomputing* 72 (2009) 1431–1443, doi:10.1016/j.neucom.2008.12.017.
Page numbers below are journal pages (1431 = first page of the PDF). Formulas were checked
against the rendered page images, not only the extracted text.

Mapping to our problem: "high-dimensional space" = **source page** and "low-dimensional
embedding" = **reflowed page**. *Intrusion* = a far source pair that became near (**false
neighbour**). *Extrusion* = a near source pair that became far (**tear**). The paper itself
uses this wording: CCA "tears" the manifold (extrusive), NLM "crushes" it (intrusive), p. 1437.

---

## 1. Definitions (Sec. 2, p. 1432)

Notation: N points. ξ_i are source points and x_i are output points. δ_ij is the source
distance and d_ij is the output distance. Symmetry is assumed but not required. The two spaces
may use **different metrics** ("No assumption is made as to the metrics … which can be
different", p. 1432).

**Ranks** (strict ordering, ties broken by index):

```
ρ_ij = |{ k : δ_ik < δ_ij  or (δ_ik = δ_ij and k < j) }|      (source rank of j w.r.t. i)
r_ij = |{ k : d_ik < d_ij  or (d_ik = d_ij and k < j) }|      (output rank)
```

- ρ_ii = r_ii = 0. Non-reflexive ranks lie in {1,…,N−1} and are unique: there are no
  *ex aequo* ranks even when δ_ij = δ_ik.
- **K-ary neighbourhoods**: ν_i^K = { j : 1 ≤ ρ_ij ≤ K } (source) and
  n_i^K = { j : 1 ≤ r_ij ≤ K } (output).

**Co-ranking matrix** (eq. 2):

```
Q = [q_kl], 1 ≤ k,l ≤ N−1,   q_kl = |{ (i,j) : ρ_ij = k and r_ij = l }|
```

Rows k are **source** ranks and columns l are **output** ranks (Fig. 2 confirms this: rows
are ρ_ij, columns are r_ij). Q is the joint histogram of the ranks. It is **a sum of N
permutation matrices** of size N−1, one per reference point i. Consequences (eq. 14):
every row sum and every column sum equals N.

**Rank error** = ρ_ij − r_ij.
- **Intrusion**: ρ_ij − r_ij > 0, meaning j is closer in the output than in the source.
- **Extrusion**: ρ_ij − r_ij < 0.
- **Amplitude** = |ρ_ij − r_ij|.
- **K-intrusion**: an intrusion with r_ij < K. **K-extrusion**: an extrusion with ρ_ij < K.
  (The text writes "<" here. The block definitions below use ≤ K.)
- **Mild K-intrusion**: r_ij < ρ_ij ≤ K, so j stays in both neighbourhoods but is "promoted".
- **Hard K-intrusion**: r_ij ≤ K < ρ_ij, so j enters the output neighbourhood from outside.
- Mild and hard K-extrusions are defined symmetrically. Mild: ρ_ij < r_ij ≤ K ("downgraded").
  Hard: ρ_ij ≤ K < r_ij, so a true neighbour is expelled.

**Blocks** (eqs. 3–6), with F_K = {1..K} and L_K = {K+1..N−1}:

```
UL_K = F_K×F_K   UR_K = F_K×L_K   LL_K = L_K×F_K   LR_K = L_K×L_K
D_K  = {(i,i): 1≤i≤K}
LT_K = {(i,j): 1<i≤K, j<i}      (strict lower triangle of UL_K)
UT_K = {(i,j): 1≤i<K, j>i}      (strict upper triangle of UL_K)
```

| Event | Block |
|---|---|
| mild K-intrusions | LT_K |
| hard K-intrusions (false neighbours) | LL_K |
| mild K-extrusions | UT_K |
| hard K-extrusions (tears) | UR_K |
| all K-intrusions / K-extrusions | LT_K ∪ LL_K / UT_K ∪ UR_K ("trapezes") |

In precision/recall terms (p. 1434): UL_K = true positives, LL_K = false positives,
UR_K = false negatives, LR_K = true negatives.

**Key identities** (eqs. 15–16, p. 1434):

```
Σ_{UL_K ∪ LL_K} q_kl = Σ_{UL_K ∪ UR_K} q_kl = K·N
Σ_{LL_K} q_kl = Σ_{UR_K} q_kl          # number of hard intrusions == number of hard extrusions
```

The **counts** therefore cannot tell intrusions from extrusions. Only a weighting, or the
mild triangles, can. "Paradox" (p. 1434, Fig. 2): a single hard K-intrusion at output rank
r_ij creates 1 hard K-extrusion **plus (K − r_ij) mild K-extrusions**. So the number of mild
K-intrusions measures the severity of hard K-extrusions, and vice versa.

---

## 2. Criteria, with exact normalisations

### 2.1 Trustworthiness and continuity (Venna & Kaski), eqs. 7–9, p. 1433

```
M_T(K) = 1 − (2/G_K) Σ_i Σ_{j ∈ n_i^K \ ν_i^K} (ρ_ij − K) = 1 − (2/G_K) Σ_{(k,l)∈LL_K} (k − K) q_kl
M_C(K) = 1 − (2/G_K) Σ_i Σ_{j ∈ ν_i^K \ n_i^K} (r_ij − K) = 1 − (2/G_K) Σ_{(k,l)∈UR_K} (l − K) q_kl

G_K = N·K·(2N − 3K − 1)        if K < N/2
G_K = N·(N − K)·(N − K − 1)    if K ≥ N/2
```

- G_K is the worst case: ranks fully reversed, Q anti-diagonal. Both measures lie in [0,1].
- T is penalised by hard K-intrusions, weighted by how far outside the source neighbourhood
  the intruder was (false neighbours).
- C is penalised by hard K-extrusions, weighted by output rank − K (tears).
- Overall and behaviour summaries (eqs. 26–27): Q_TC = (M_T + M_C)/2 and B_TC = M_C − M_T.

### 2.2 MRRE (mean relative rank errors; Lee & Verleysen 2007 book), eqs. 10–12, p. 1433

The per-pair (left-hand) forms as printed:

```
W_n(K) = (1/H_K) Σ_i Σ_{j ∈ n_i^K} |ρ_ij − r_ij| / ρ_ij     (over OUTPUT neighbourhood → intrusion side)
W_ν(K) = (1/H_K) Σ_i Σ_{j ∈ ν_i^K} |ρ_ij − r_ij| / r_ij     (over SOURCE neighbourhood → extrusion side)

H_K = N · Σ_{k=1..K} |N − 2k + 1| / k
```

**Typo warning.** The printed co-ranking forms are
`W_n = (1/H_K) Σ_{UL_K∪LL_K} |k−l|/l · q_kl` and `W_ν = (1/H_K) Σ_{UL_K∪UR_K} |k−l|/k · q_kl`.
Their denominators are **swapped** relative to the left-hand sides (k = ρ, l = r). Eq. 17
with v = w = 1 is stated to reproduce the MRRE weighting and divides intrusions by k = ρ.
That makes the per-pair forms the consistent ones:

- W_n has weight |k−l|/k on UL_K ∪ LL_K.
- W_ν has weight |k−l|/l on UL_K ∪ UR_K.

Check this against a reference implementation before relying on either form.

- W_n covers all K-intrusions (mild and hard) plus mild K-extrusions. W_ν covers all
  K-extrusions plus mild K-intrusions. Block UL_K is counted in both.
- Summaries (eqs. 28–29): Q_nν = 1 − (W_n + W_ν)/2 and B_nν = W_n − W_ν.

### 2.3 LCMC (Chen 2006), eq. 13, p. 1433

```
U_LC(K) = (1/(N K)) Σ_i ( |n_i^K ∩ ν_i^K| − K²/(N−1) )  =  −K/(N−1) + (1/(N K)) Σ_{UL_K} q_kl
```

The paper prints the first term as "K/(1−N)". K²/(N−1) is the expected overlap of two random
K-subsets of N−1 points, i.e. the random baseline. The UL_K entries are unweighted.

### 2.4 New weighted pair (Sec. 4), eqs. 17–21, p. 1434

```
W_N^{v,w}(K) = (1/C_K) Σ_{(k,l)∈LT_K∪LL_K} (k − l)^v / k^w · q_kl      (all K-intrusions)
W_X^{v,w}(K) = (1/C_K) Σ_{(k,l)∈UT_K∪UR_K} (l − k)^v / l^w · q_kl      (all K-extrusions)

C_K^{v,w} = N·K                                        if v = w = 0
C_K^{v,w} = N · Σ_{k=1..K} max{0, N − 2k}^v / k^w      if v ≥ 1
```

- Integer exponents satisfy v ≥ w ≥ 0. (v,w) = (1,1) gives MRRE-like weighting and (1,0)
  gives T&C-like weighting.
- Footnote 4: for v = w = 0 the exact worst case would be N·min{N−2, K}. NK is used as an
  approximation.
- Q_wNX^{v,w} = 1 − (W_N + W_X)/2 (eq. 20).
- B_wNX^{v,w} = W_N − W_X (eq. 21). For v ≥ 1, B > 0 means intrusive and B < 0 means extrusive.
- Increasing v or w flattens the curves over K, because the weight concentrates in the corners
  of Q (p. 1439).
- The authors call the choice of (v,w) "somewhat arbitrary".

### 2.5 Recommended unweighted criteria Q_NX, B_NX, eqs. 22–25, pp. 1434–1435

```
U_N(K) = (1/(K N)) Σ_{LT_K} q_kl     fraction of mild K-intrusions
U_X(K) = (1/(K N)) Σ_{UT_K} q_kl     fraction of mild K-extrusions
U_P(K) = (1/(K N)) Σ_{D_K}  q_kl     fraction kept at exactly the same rank

Q_NX(K) = U_P + U_N + U_X = (1/(K N)) Σ_{UL_K} q_kl = U_LC(K) + K/(N−1)
        = (1/(K N)) Σ_i |n_i^K ∩ ν_i^K|           # mean fraction of K-NN preserved

B_NX(K) = U_X(K) − U_N(K) = W_X^{0,0} − W_N^{0,0} = −B_wNX^{0,0}(K)
```

- Q_NX ∈ [0,1], and 1 means every point keeps its K nearest neighbours as a set.
- Only **hard** errors lower Q_NX. Reordering inside the neighbourhood does not.
- Q_NX ≥ Q_wNX^{0,0}, so Q_NX is the "more permissive" of the two (p. 1435).
- **B_NX > 0 means intrusive** (crushing, false neighbours) and **B_NX < 0 means extrusive**
  (tearing). It equals (all K-extrusions − all K-intrusions)/(KN), by eq. 16.
- The random-embedding baseline of Q_NX is K/(N−1) (dotted line in Fig. 3).
- The authors' conclusion (p. 1441–1442): the **unweighted** {Q_NX, B_NX} are the most
  informative over all K and the most discriminative for small K. "Any weighting … inevitably
  turns out to be arbitrary."

Reported numbers (illustrative only):
- Hollow sphere, N = 1000, 2-D (Fig. 3). CCA has Q_NX ≈ 0.9–0.98 for K ≤ 40, while NLM has
  ≈ 0.45–0.53. NLM's B_NX rises to ≈ +0.27 (intrusive). Noise-free CCA has B_NX ≈ −0.1 at
  K = 40 (extrusive).
- Noisy CCA has B_NX ≈ 0 to slightly positive at small K, then turns negative. Small noise
  flattening gives many small intrusions; tearing gives a few large extrusions. Only B_NX
  shows this reversal; the weighted criteria do not (p. 1439).
- Faces, N = 1965: CDA is best and PCA is the most intrusive.

---

## 3. Ties, complexity, choice of K, per-point versions

- **Ties.** Broken deterministically by point index (k < j), so ranks are unique (p. 1432).
  The paper does not discuss how this affects the results.
- **Complexity.** Computing Q takes 2N sorts, which is O(N² log N) time (p. 1432). Q is
  (N−1)² in size.
- **Choice of K.** No fixed recommendation. Treat K as a scale parameter and plot the curves
  over K.
  - One method beats another if it has higher quality "for a wide range among the smallest
    values of K".
  - A small |B| at small K is desirable.
  - "Up to which value of K should we look … is a difficult question, whose answer depends on
    … size, (intrinsic) dimensionality, and noise variance" (p. 1438).
  - Extrusive methods tend to score higher quality (p. 1438).
- **Per-point versions.** None are defined in the paper. Because Q = Σ_i P_i, a sum of one
  permutation matrix per point (p. 1432), every criterion splits exactly into per-point terms.
  The following decompositions are ours, but they follow directly from the paper:

```
Q_NX^(i)(K) = |n_i^K ∩ ν_i^K| / K                       (Q_NX = mean_i Q_NX^(i))
hardX^(i)(K) = ν_i^K \ n_i^K       # torn-away true neighbours of i  (UR_K entries of P_i)
hardN^(i)(K) = n_i^K \ ν_i^K       # false neighbours of i           (LL_K entries of P_i)
cont^(i)(K)  = Σ_{j∈ν_i^K \ n_i^K} (r_ij − K)            # tear severity contributed by i
trust^(i)(K) = Σ_{j∈n_i^K \ ν_i^K} (ρ_ij − K)            # false-neighbour severity
M_C = 1 − (2/G_K) Σ_i cont^(i),   M_T = 1 − (2/G_K) Σ_i trust^(i)
```

  Every hard error is a concrete pair (i,j), so it can be localised: draw an edge between the
  two components and colour it by r_ij − K (tear) or ρ_ij − K (false neighbour).

---

## 4. Applying it to reflow checking

### 4.1 What carries over directly

- Points are ink components (or words). δ_ij is the source box-to-box gap. d_ij is the output
  gap on the reflowed page.
- The paper explicitly allows different metrics in the two spaces. Ranks are invariant to any
  monotone rescaling, so a global zoom or font-size change costs nothing. That is a strong
  advantage over stress or distance-ratio measures.
- **Tears map to hard K-extrusions (UR_K, continuity).** A source neighbour j of i is no
  longer among i's K output neighbours. Examples: an apostrophe torn from "D", a fraction bar
  separated from its numerator, image pieces split apart.
- **False neighbours map to hard K-intrusions (LL_K, trustworthiness).** Examples: a caption
  glued into a text block, or text placed against an image.
- **Q_NX(K)** gives the overall preservation level and **B_NX(K)** says which failure
  dominates. The per-pair lists give the culprits.

### 4.2 Intended discontinuities (line breaks, reordering)

Reflow *deliberately* tears the source along word boundaries: a word at the end of output
line L and the next word at the start of line L+1 are far apart in the output. A global
co-ranking over all components would report these as extrusions and intrusions. The paper
has no notion of allowed pairs. Workable adaptations (our proposals):

1. **Restrict the point set to rigid units.** Compute Q separately for each unit that must
   move as a similarity transform: a word, a formula, an image or figure, a fraction, a
   glyph-plus-diacritic cluster. Inside a rigid unit the correct result is exact: Q_NX(K) = 1
   and B_NX = 0 for **every** K. So the pass/fail threshold is **definitional**, not tuned.
   Any UR/LL entry is a defect. N is small per unit, so O(N² log N) is negligible.
2. **Masked co-ranking for text.** Keep the global point set but rank each i only against
   candidates j in the same unit (the source ranks ρ). Score extrusions only for those pairs.
   Score intrusions against everything, because foreign ink entering i's output neighbourhood
   is a false neighbour regardless of unit. This is the asymmetric version: tears are checked
   within units, false neighbours globally.
3. **Reading-order distance for inter-word relations.** Between units, replace the
   page-geometric d_ij with a reflow-aware distance, e.g. position in the output token stream,
   so that a line break is not a tear. Units adjacent in source reading order should stay
   adjacent in the output stream.
4. **Small N per unit.** Use the baseline-corrected LCMC = Q_NX − K/(N−1), or cap K ≤ N−2.
   Otherwise Q_NX → 1 trivially as K → N−1 (Fig. 3: every curve reaches 1 at K = N−1).

### 4.3 Ties with box gaps

Box-to-box gaps are often exactly 0 (touching or overlapping boxes) or tied, e.g. on a
regular grid. The paper's index tie-break then makes the ranks arbitrary. That can **create
spurious hard errors**: two zero-gap neighbours of i may swap across the K boundary just
because of their index order.

Recommendations (deviations from the paper):
- Use a tie-aware neighbourhood ν_i^K = { j : δ_ij ≤ δ_i,(K) }, i.e. include all ties at the
  K-th distance. Use the same for n_i^K.
- Alternatively, use a sub-pixel secondary key such as the centroid distance.
- Alternatively, count an error only if the violation survives a tolerance:
  `d_ij > d_i,(K) + τ`.

### 4.4 Limits of a pure rank metric for our use

- Ranks ignore magnitude. A component that keeps its rank but drifts 300 px away, still being
  the nearest thing, is not flagged.
- An isolated component (e.g. a lone apostrophe with no near ink) has neighbours that are all
  far, so its ranks carry little meaning.
- Pair the rank criteria with an absolute or relative gap test on the hard-error pairs, e.g.
  d_ij / median local gap.

### 4.5 Parameters: definitional vs tuned

| Parameter | Status |
|---|---|
| Q_NX = 1, B_NX = 0 inside rigid units | definitional (exact similarity transform) |
| Worst-case normalisers G_K, H_K, C_K | definitional (formulas above) |
| Random baseline K/(N−1) | definitional |
| Rank tie-breaking | paper: index order. Ours: tie-aware sets (must be chosen; affects results) |
| K | tuned / scale. For tear detection use small K (1–3 = immediate ink neighbours, e.g. diacritic→base glyph, bar→numerator) and report curves up to ~10 |
| Weights (v,w) | arbitrary per the authors. Prefer unweighted Q_NX/B_NX plus per-pair severity r_ij − K / ρ_ij − K |
| Unit definition (what counts as rigid) | design decision of the checker (segmentation output, word boxes, image regions) |
| Tolerance τ for gap ties | tuned |

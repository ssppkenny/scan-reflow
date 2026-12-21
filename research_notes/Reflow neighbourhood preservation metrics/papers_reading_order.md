# Reading-order and order-independent text metrics (PRImA / Clausner et al.)

Sources (read from the PDFs; page numbers are journal/proceedings page numbers):

- **[RO]** C. Clausner, S. Pletschacher, A. Antonacopoulos, *The Significance of Reading Order in Document Recognition and Its Evaluation*, ICDAR 2013, pp. 688–692, DOI 10.1109/ICDAR.2013.141.
- **[FCA]** C. Clausner, S. Pletschacher, A. Antonacopoulos, *Flexible character accuracy measure for reading-order-independent evaluation*, Pattern Recognition Letters 131 (2020) 390–397, DOI 10.1016/j.patrec.2020.02.003. Code: github.com/PRImA-Research-Lab/prima-text.

---

## 1. [RO] Reading-order evaluation (ICDAR 2013)

### 1.1 Representation (p. 688)
The reading order is a **tree** (PAGE format). Inner nodes are *ordered groups* (sequences) or *unordered groups*, and they can be nested. Leaves are regions. A plain sequence, "usually sufficient for simple layouts such as book pages", is the special case of one ordered group. Regions that are not in the tree (in the IMPACT guidelines: page number, header/footer, captions, footnotes, marginalia, signature marks) have no defined relation (p. 690–691).

### 1.2 Relation types between a region pair (Table I, p. 689)

| Symbol | Meaning |
|---|---|
| `→` | direct successor (r2 directly follows r1 in an ordered group) |
| `←` | direct predecessor |
| `--` | fully unordered (for example, both in the same unordered group) |
| `→→` | somewhere before, with an unordered group involved (e.g. r1, then unordered group {r2, r3}) |
| `←←` | somewhere after, with an unordered group involved |
| `-x-` | neither a direct relation nor an unordered one (e.g. r1 and r3 in the sequence r1, r2, r3) |
| n.d. | not defined (one or both regions are not in the reading-order tree) |

How a relation is computed (p. 689): follow the paths from the **closest common ancestor group** down to the two regions. Start with the set of all relation types and drop the impossible ones while traversing and comparing the two paths. Exactly one type is left.

### 1.3 Region correspondence and overlap weighting (pp. 689–690, Fig. 3)
- The method takes **each pair of regions of the analysis result** (S_a, S_b) and computes its result relation r_S.
- The GT relation for that pair is a **composite relation**. For every GT region G_i that overlaps S_a and every G_j that overlaps S_b, take the elementary relation rel(G_i, G_j) and weight it by the relative overlap area.
- Fig. 3 example: S1 overlaps G1 and G2, and S2 overlaps G3. The composite relation is {rel(G1,G3) with weight 70%, rel(G2,G3) with weight 30%}.
- Penalty for one result relation: compare it with each elementary GT relation, look up the matrix, and weight by overlap:

  `pen(S_a,S_b) = Σ_k w_k · P[r_S, r_GT,k]`

  The paper says only "weighted according to the previously recorded relative overlap area of the involved regions". It does **not** say how the weights are normalised (relative to the S-region area? product of the overlaps on both sides?). In Fig. 3 the weights per pair add up to 1.
- **Total error:** `e = Σ_{pairs} pen(S_a,S_b)` (sum of all weighted penalties).
- Not stated: whether pairs are ordered (a,b) and (b,a), which would count each pair twice, or unordered. The ← and → rows of the matrix are mirror images, so both readings are consistent, but e is twice as large under the ordered reading.

### 1.4 Penalty matrix (Fig. 4, p. 690). Rows are the **result** relation, columns the **GT** relation.

| result \ GT | → | ← | -- | -x- | n.d. | →→ | ←← |
|---|---|---|---|---|---|---|---|
| **→**   | 0  | 40 | 10 | 20 | 0 | 0  | 10 |
| **←**   | 40 | 0  | 10 | 20 | 0 | 10 | 0  |
| **--**  | 20 | 20 | 0  | 10 | 0 | 10 | 10 |
| **-x-** | 20 | 20 | 10 | 0  | 0 | 10 | 10 |
| **n.d.**| 20 | 20 | 10 | 0  | 0 | 10 | 10 |
| **→→**  | 0  | 20 | 5  | 5  | 0 | 0  | 10 |
| **←←**  | 20 | 0  | 5  | 5  | 0 | 10 | 0  |

Observations:
- The GT n.d. column is all 0: if GT does not define the order, nothing is penalised.
- Reversing a direct link costs 40 (= p_max).
- Breaking a GT direct link costs 20, whether the result says -x-, n.d. or --.
- A spurious direct link (result → where GT is -x-) costs 20.
- The values are "proposed penalties which lead to reasonable contrast in the success rate. For tuning to specific use scenarios … deviating penalties can be defined" (p. 690). They are **tunable, not derived**. Future work (p. 692): configurable profiles, and lower penalties for "allowable" merge/split errors.

### 1.5 Success measure (p. 690)
The maximum error is unbounded (for example, stacked regions), so the paper uses a non-linear map instead of normalising by the maximum:

```
(1)  s = 1 / ( e · (1/e50) + 1 )  =  e50 / (e50 + e)
(2)  e50 = p_max · n_GT / 2,   p_max = 40  (largest matrix entry)
```

- n_GT is the number of **text regions in the GT document**.
- s = 1 at e = 0, s = 0.5 at e = e50, and s → 0 only asymptotically. This is a hyperbolic (rational) squashing.
- With the default matrix, e50 = 20·n_GT. In words: 50 % success corresponds to, on average, one maximal penalty for every second GT region (equivalently, one broken link (20) per region).

### 1.6 Results (Table II, p. 691)
80 documents (20 per subset; IMPACT + PRImA contemporary datasets):

| Method | Overall | Single column | Two column | Magazine | Newspaper |
|---|---|---|---|---|---|
| FineReader 10 | 80.8 | 88.7 | 90.9 | 81.0 | 62.7 |
| Tesseract 3.02 | 69.8 | 94.4 | 85.8 | 71.2 | 52.2 |
| Top-to-bottom (sort regions by y) | 59.7 | **98.5** | 58.9 | 48.7 | 38.9 |
| No order | 56.3 | 65.4 | 59.6 | 57.8 | 49.7 |

Findings relevant to single-column book pages:
- Plain top-to-bottom ordering scores best (98.5 %). It runs on GT segmentation, while FRE and Tesseract run their own segmentation, so **segmentation errors leak into the RO score** (Fig. 7, p. 691).
- "No order" still scores 65 %, so the hyperbolic s compresses the range. Scores are only meaningful relative to each other.
- "An upside-down reading order result can be considered worse than no result" (← vs → costs 40 > 20). Recommendation: if a method does not suit the layout, output no order rather than a wrong one (p. 691).

### 1.7 Applying [RO] to the reflow checker
We have exact identities (word w_i in the source is word w_i in the output), so region correspondence is **1:1 with weight 1**. The composite-relation and overlap machinery drops out at word level. It is only needed if we score *region/block-level* output against an independent segmentation, such as an OCR/EPUB-derived reference. In that case the overlap weights are the fraction of shared words or ink rather than area.

For a body text that is one sequence (one ordered group, no unordered groups), the only relations are →, ←, -x- and n.d. The metric then reduces to:

```
e = 20·|B| + 20·|S| + 40·|R|  (+ 20 per GT link whose word is missing → n.d.)
  B = source successor links (w_i, w_{i+1}) that are not direct links in the output
  S = output direct links that are not source links (and not reversals)
  R = source links that appear reversed in the output
s = 20n / (20n + e) = n / (n + |B| + |S| + 2|R|)   (n = number of words, or blocks)
```

What this shows:
- [RO] is a **breakpoint / adjacency (bigram) distance**, the same idea as the breakpoint distance in genome rearrangement. It is purely *local*. All non-adjacent pairs are -x- and cost nothing, whatever their distance. A block of k words moved anywhere costs about 3 broken + 3 spurious links = 120, whether it moves one line or a whole page. It does **not** measure how far near neighbours ended up from each other. That needs a displacement or neighbourhood metric (see `neighbourhood_preservation_metrics.md`). Use [RO] as the "is the sequence intact" count, not as the spatial metric.
- Line wraps in reflow do not break →. The successor of the last word on a line is the first word on the next line, so reading-order links survive any re-wrap. Only real permutations or losses show up.
- Captions, page numbers, headers and footnotes should be **n.d. in the source** (the GT column is all 0), or placed in unordered groups. Otherwise legitimately relocating a caption or footnote gets penalised. This matches our caption-vs-text classification issues: a caption merged into body text creates spurious → links (20 each).
- **Definitional:** the relation types, the tree-path computation, the sum of penalties, and the form s = e50/(e50+e).
  **Tuned / arbitrary:** all matrix values (only the ordering 0 < 5 < 10 < 20 < 40 encodes the intent), p_max = 40, and the "/2" in e50.
  For a checker, prefer reporting the raw counts |B|, |S|, |R| and missing words, plus s. A fixed threshold on s alone hides n-dependence: one moved block on a 300-word page gives s = 300/306 = 98 %.

---

## 2. [FCA] Flexible Character Accuracy (PRL 2020)

### 2.1 Motivation (pp. 390–391)
Standard character accuracy (Rice) serialises the whole page and computes Levenshtein distance. A wrong block order (Fig. 1), or lines merged across columns, then destroys the score even when every character is right. FCA breaks the texts into chunks, matches the chunks flexibly (in any order), and adds up the partial edit distances.

### 2.2 Algorithm (p. 392, Section 3)
1. Split both texts (GT and result) into **text lines**, which become the initial chunks.
2. Sort the GT chunks by length, **descending**.
3. Take the first (longest) GT chunk. Over all result chunks, find the best-matching **result segment** by minimising the penalty p (below).
4. If the match covers the full length, mark both chunks done and remove them.
   Otherwise, **split** the longer of the two chunks around the best-match position:
   - match at the very left or right edge → two parts (matched + remainder);
   - match in the middle → three parts (left, middle, right).
   The non-matching parts go back into their own list (GT or result), which is then re-sorted.
5. Repeat from step 3 while chunks remain.
6. Leftover unmatched chunks count as **deletions** (GT leftovers) or **insertions** (result leftovers), with cost equal to their length.
7. Sum all partial edit distances and compute the overall character accuracy.

Sorting longest-first keeps long chunks whole unless a split is needed.

### 2.3 Chunk edit distance `CalculateEditDist(t1,t2)` (Fig. 2, p. 392)
```
if len(t1) > len(t2):
    lengthDiff = len(t1) - len(t2)
    for i in 0..lengthDiff:            # every alignment of the shorter inside the longer
        dist = Levenshtein(t2, t1[i : i+len(t2)])
        if dist < minDist: minDist = dist; minPos = i
    subLength = len(t2)
elif len(t2) > len(t1): symmetric
else: minDist = Levenshtein(t2, t1); subLength = len(t1)   # lengthDiff = 0
return minDist, minPos, subLength, lengthDiff
```
The shorter chunk is compared with **fixed-length windows** of the longer chunk (window length = length of the shorter). It is not a free semi-global alignment.

### 2.4 Match penalty (Eq. 1–2, p. 392)
```
(1) p      = minDist·c_M + lengthDiff·c_L + offset·c_O − subLength·c_S
(2) offset = lengthDiff/2 − | subPos − lengthDiff/2 |
```
- `offset` is 0 when the match sits at the left or right edge of the longer chunk and lengthDiff/2 when it is centred. It discourages middle matches, which cause 3-way splits.
- `c_M` weights edit distance, `c_L` weights length mismatch, and `c_S` *rewards* long matched substrings.
- The partial edit distances, not p, are what get added to the error count. p only selects matches.
- Reason for using p instead of edit distance alone: edit distance does not tell apart equal-distance matches at different positions.

### 2.5 Coefficients (Table 1, p. 392)

| Coefficient | Min | Max | Step | # values |
|---|---|---|---|---|
| c_M | 15 | 30 | 5 | 4 |
| c_L | 0 | 23 (→ 21) | 3 | 8 |
| c_O | 0 | 3 | 1 | 4 |
| c_S | 0 | 5 | 1 | 6 |

The authors do not fix the coefficients. **Every combination is run (4·8·4·6 = 768) and the maximum accuracy is reported** (p. 392, 396). The argument: every subdivision is a valid matching, so each run gives an achievable (upper-bounding) edit cost, and the best one is the tightest. The ranges were found empirically on ICDAR data, as a trade-off between effectiveness and runtime.

### 2.6 Accuracy formula
The paper only says "calculate overall character accuracy" and cites Rice [4,5]. It gives no explicit formula. Rice's character accuracy is

`CA = (n − #errors) / n`,  n = number of GT characters,

with #errors = Σ partial Levenshtein distances + characters in unmatched GT chunks (deletions) + characters in unmatched result chunks (insertions). FCA = max over the 768 coefficient combinations. The accuracy can go negative when there are many insertions; the implementation probably clamps it. **This should be checked in prima-text before reimplementing.**
- Line breaks are disregarded in FCA but count as characters in standard CA. This causes small differences (pp. 393–394).

### 2.7 Complexity and runtime (pp. 395–396)
- Comparing chunks of lengths m ≤ L costs (L − m + 1) Levenshtein runs of O(m²) each, so O((L−m+1)·m²) per pair.
- One greedy step compares a GT chunk with every result chunk. That repeats until the chunks run out, and the whole thing runs × 768.
- Measured: RASM2018 had on average 846 characters per page and 680 pages. Total 197 min, **17.4 s/page**, versus **0.3 s/page** for standard CA (unoptimised code, 3 GHz Xeon).
- Known weakness (p. 396): splitting can leave tiny chunks (for example, one punctuation mark) that get matched spuriously elsewhere. This does not change the score, but it makes per-match error locations less reliable. The matching is greedy, so it is not a global optimum.

### 2.8 Reported comparisons

**Basic example** (Table 2, p. 393). Configurations I, II, III are the same text with the same errors in different part orders:
- FCA: 77.9 / 77.9 / 77.9
- CA: 80.0 / 46.7 / 46.7
- Bag of Words: 24.0 for all three

**Extended example** (Table 3, p. 394). Two 5-word paragraphs, 59 characters in total:

| Configuration | FCA | CA |
|---|---|---|
| A: no errors | 100 | 100 |
| B: blocks reordered | 100 | 25.4 |
| C: merge across columns | 96.4 | 39.0 |
| D: over-segmentation | 96.6 | 59.3 |
| E: part missing | 50.0 | 49.2 |
| F: all missing | 0 | 0 |
| G: added parts | 62.1 | 58.6 |

FCA ignores order damage (B–D) but tracks real loss or addition like CA (E–G).

**Historical data** (Table 4, p. 394). 17 pages of a Dutch 2-column document from 1857 (IMPACT), as BoW / CA / FCA:

| Engine | BoW | CA | FCA |
|---|---|---|---|
| Tesseract 4 | 92.7 | 36.8 | 94.9 |
| Google | 94.0 | 28.3 | 91.4 |
| FRE11 | 81.8 | 35.7 | 93.1 |

On the first page, CA ranges from 29 % to 91 % depending on whether GT reading order is used. FCA stays the same (FRE11: 89.8 → 91.1).

**RDCL2019** (Table 5, p. 395). FCA ≥ CA always; the gap is 16–48 points. Rows are BoW / CA / FCA:

| Method | BoW | CA | FCA |
|---|---|---|---|
| BKZA | 94.89 | 47.98 | 94.77 |
| LINGDIAR | 91.32 | 73.02 | 89.81 |
| MHS | 92.43 | 61.33 | 94.62 |
| FRE11 | 97.49 | 48.24 | 95.90 |
| FRE12 | 97.07 | 80.39 | 96.12 |
| Tesseract 4 | 95.68 | 47.28 | 95.27 |

**RASM2018** (Table 6, p. 396). Gap of 0–9.5 points. The gap correlates with poor page and line segmentation.

Key claim (p. 396): **CA − FCA is an indirect measure of segmentation and reading-order damage.** FCA isolates glyph-level fidelity.

### 2.9 Applying [FCA] to the reflow checker
- With known word identities we do not need FCA to establish correspondence. Lost or duplicated words are exact set operations on word IDs, so "text fidelity independent of order" is then just multiset equality, which is cheaper and exact.
- FCA is useful when identities are **not** available or should not be trusted: the end-to-end check *OCR(source page) vs OCR(reflowed page)*, or reflowed output vs the dvurog EPUB ground truth.
  - Reflow re-wraps lines, so a line-split CA would be ruined by the different line breaks. FCA's chunking absorbs that.
  - FCA catches glyphs that are cropped, clipped or duplicated *inside* word images, which identity bookkeeping cannot see.
  - Use **CA − FCA** (both on the same OCR pair) as an order-damage signal that is independent of our own bookkeeping. This cross-checks the identity-based order metric.
- Caveats for our case:
  - Reflow may remove or insert hyphenation and may change spaces at line ends. Normalise (join hyphenated words, collapse whitespace) before CA/FCA, or these will show up as edits.
  - OCR noise on both sides adds a floor; compare against the OCR(source) vs OCR(source re-rendered unchanged) baseline.
  - Short chunks such as fraction digits, the stray apostrophe on page 73, or isolated math symbols are exactly what the paper says can match spuriously. Do not read per-match locations from FCA for those.
- **Definitional:** splitting into lines, greedy longest-first matching, fixed-window comparison, 2/3-way splits, leftovers counted as insertions/deletions, Levenshtein cost, and maximisation over coefficients.
  **Tuned:** the coefficient ranges and steps in Table 1 (empirical, a runtime trade-off). Because FCA takes the max over combinations, the coefficients mainly affect tightness and runtime, not the meaning of the score.
  For performance: 768 × windowed Levenshtein is slow (17 s/page). With identity-anchored chunks (compare OCR text per known word or line group) we could run a single setting, or plain CA per aligned chunk.

---

## 3. Summary for the metric design
1. **Order intact?** Use the [RO] relation/penalty scheme on word, line or block successor links, with exact correspondence. It reduces to breakpoint counts: broken links B, spurious links S, reversals R, missing words.
   - `s = n/(n + |B| + |S| + 2|R|)` with the default matrix.
   - Report the counts, not only s.
   - Make captions, page furniture and footnotes n.d. or unordered.
2. **Text intact regardless of order?** Use ID multiset equality. For pixel-to-text end-to-end checks, use FCA on OCR(source) vs OCR(output), and use CA − FCA as an independent order-damage signal.
3. **Neither paper measures spatial neighbourhood distortion**, that is, how far apart originally adjacent ink ends up. [RO] is adjacency-only and distance-blind, and FCA ignores order entirely. A displacement-aware metric (rank or distance distortion of k-NN neighbourhoods) is still needed on top.

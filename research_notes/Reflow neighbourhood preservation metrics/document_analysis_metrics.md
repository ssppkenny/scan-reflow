# Document-analysis evaluation metrics adaptable to reflow (segmentation + reflow of scanned pages)

Scope note: PDFs for the ICDAR2011 PRImA framework paper, the ICDAR2013 reading-order paper, LayoutReader and Vidal et al. 2023 were downloaded and read in full text. Some formulas in the PRImA papers are typeset as images and could not be extracted; these are flagged in Gaps. Sources that could not be fetched (Clausner 2020 FCA PDF returned HTTP 403) are flagged too.

## Reading-order evaluation: which metrics exist and their exact formulas

### Takeaway
There are four families: (1) relation-based, segmentation-tolerant metrics (PRImA ICDAR2013: compare the order relation of every pair of regions, mapped through region overlap); (2) permutation distances (Kendall tau, the normalised Spearman footrule); (3) sequence-generation metrics (LayoutReader's page-level BLEU and Average Relative Distance); and (4) normalised edit distance over the ordered element sequence (OmniDocBench). For a reflow, the permutation distances and ARD apply directly. Every word image has an identity in both the source and the reflowed output, so no alignment is needed.

### Cited Findings
**PRImA reading-order measure (Clausner, Pletschacher, Antonacopoulos, ICDAR 2013, pp. 688–692)**
- Reading order is modelled as a tree, not a list. PAGE XML allows nested ordered and unordered groups, with regions as the leaves. — [ICDAR2013 paper](https://www.primaresearch.org/www/assets/papers/ICDAR2013_Clausner_ReadingOrder.pdf)
- Pairwise relation types (Table I): direct successor; direct predecessor; fully unordered (for example, both in the same unordered group); "somewhere before" and "somewhere after" (an unordered group is involved); "-x-" (neither a direct nor an unordered relation); and "n.d." (not defined: one or both regions are outside the reading-order tree). — [ICDAR2013](https://www.primaresearch.org/www/assets/papers/ICDAR2013_Clausner_ReadingOrder.pdf)
- How a relation is computed: follow the paths from the closest common ancestor group down to both regions, and progressively eliminate the relation types that are impossible. This yields exactly one relation type per pair. — [ICDAR2013](https://www.primaresearch.org/www/assets/papers/ICDAR2013_Clausner_ReadingOrder.pdf)
- Handling segmentation mismatch: for each pair of result regions (S1, S2), the ground-truth relation is a composite. It collects the relations between all GT regions that overlap S1 and S2, each weighted by relative overlap area (the paper's Fig. 3 example uses weights such as 70%/30%). — [ICDAR2013](https://www.primaresearch.org/www/assets/papers/ICDAR2013_Clausner_ReadingOrder.pdf)
- Penalty: a penalty matrix (rows: result relation; columns: GT relation) gives the penalty for each confusion. Each penalty is weighted by the overlap weight, and the total error e is the sum of the weighted penalties. The maximum single penalty is p_max = 40. — [ICDAR2013](https://www.primaresearch.org/www/assets/papers/ICDAR2013_Clausner_ReadingOrder.pdf)
- Success: a non-linear success function s(e) with a parameter e50, the error that maps to 50% success. It is used because no definitive maximum error exists. e50 is computed from p_max and n_GT/2, where n_GT is the number of GT text regions. — [ICDAR2013](https://www.primaresearch.org/www/assets/papers/ICDAR2013_Clausner_ReadingOrder.pdf)
- Empirical point: on single-column book pages, a naive top-to-bottom sort beat FineReader 10 and Tesseract 3.02. The cause was those engines' segmentation errors propagating into the reading-order score, which shows the metric is coupled to segmentation quality. The authors also note that an upside-down order can be worse than no order at all. — [ICDAR2013](https://www.primaresearch.org/www/assets/papers/ICDAR2013_Clausner_ReadingOrder.pdf)
- Under IMPACT guidelines, page numbers, headers and footers, captions, footnotes, marginalia and signature marks are excluded from the reading order, or placed in unordered groups. — [ICDAR2013](https://www.primaresearch.org/www/assets/papers/ICDAR2013_Clausner_ReadingOrder.pdf)
- The authors criticise indirect evaluation via OCR: it "lacks precision and in-depth information", is correlated with OCR quality, and cannot locate errors. — [ICDAR2013](https://www.primaresearch.org/www/assets/papers/ICDAR2013_Clausner_ReadingOrder.pdf)

**Normalised Spearman's Footrule Distance and Kendall tau (Vidal, Toselli, Ríos-Vila, Calvo-Zaragoza, Pattern Recognition 2023)**
- Earlier reading-order work (their ref. [33]) used Kendall's tau rank distance ("bubble-sort distance") and the NSFD. Vidal et al. adopt the NSFD because it measures "not only how many elements are not placed in the correct position ... but also how far". — [arXiv 2301.05935](https://arxiv.org/pdf/2301.05935.pdf)
- Formula: ρ(X,Y) = (1 / ⌊N²/2⌋) · Σ_{(j,k)∈A(X,Y)} |j − k|, with N = max(|X|,|Y|). A is a non-monotone alignment, so word order may cross. For insertions and deletions, |j−ε| = |ε−k| = 1. Worked example: ρ = 27/50 = 54% for "To be or not to be, that is the question" vs "The big question: to be or not to be". — [arXiv 2301.05935](https://arxiv.org/pdf/2301.05935.pdf)

**LayoutReader / ReadingBank (Wang et al., EMNLP 2021)**
- Average page-level BLEU is the micro-averaged n-gram precision within a page, averaged over pages. — [arXiv 2108.11591](https://arxiv.org/pdf/2108.11591.pdf)
- ARD. Given A = [e1..en] and the generated reorder B = [e_i1..e_im] with {i}⊆{1..n}: s(e_k,B) = |k − I(e_k,B)| if e_k∈B, otherwise n; ARD(A,B) = (1/n)·Σ_{e_k∈A} s(e_k,B). The metric is not normalised by n, so it is in units of positions, and each omission costs n. — [arXiv 2108.11591](https://arxiv.org/pdf/2108.11591.pdf)
- Results: heuristic left-to-right/top-to-bottom BLEU 0.6972 / ARD 8.46; LayoutReader (layout only) 0.9732 / 2.31; LayoutReader 0.9819 / 1.75. The text-only variant had a worse ARD (12.08) despite a higher BLEU (0.8510), because of "the severe punishment in ARD for token omission". This shows BLEU and ARD can disagree. — [arXiv 2108.11591](https://arxiv.org/pdf/2108.11591.pdf)
- A third-party leaderboard lists TPP (LayoutMask) at BLEU 98.16 / ARD 0.37. — [HyperAI](https://vercel.hyper.ai/en/sota/tasks/reading-order-detection/benchmark/reading-order-detection-on-readingbank)

**OmniDocBench (Ouyang et al., CVPR 2025)**
- Reading order is scored with the Normalized Edit Distance over the predicted vs. GT ordered component sequence. Tables, images and ignored components are excluded. — [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Ouyang_OmniDocBench_Benchmarking_Diverse_PDF_Document_Parsing_with_Comprehensive_Annotations_CVPR_2025_paper.pdf); [arXiv 2412.07626](https://arxiv.org/html/2412.07626v2)
- In OmniDocBench v1.6, the reading-order edit distance is reported separately and does not enter the composite score. The composite uses text edit distance, table TEDS and formula CDM. Reported values are around 0.11–0.13 (for example, PaddleOCR-VL-1.8 at 0.1131). — [PaddleOCR-VL-1.8, arXiv 2612.04209](https://arxiv.org/pdf/2612.04209); [OmniDocBench README](https://raw.githubusercontent.com/opendatalab/OmniDocBench/HEAD/README.md)

### Inferences
- In a reflow, every word image keeps its identity. The source order π_src (the source reading order) and the output order π_out are therefore permutations over the same set, and Kendall tau distance, NSFD and ARD can be computed exactly, with no alignment ambiguity and no ground truth. This is the main advantage over OCR-based evaluation.
- Standard definitions (textbook mathematics, not taken from the sources above): Kendall tau distance K = #{(i,j): order of i,j differs between π_src and π_out}, normalised by n(n−1)/2. The Spearman footrule is F = Σ|π_src(e) − π_out(e)|, with maximum ⌊n²/2⌋. Diaconis–Graham gives K ≤ F ≤ 2K.
- These permutation metrics are global. One misplaced caption block of k words that moves m positions costs about k·m in the footrule and k·m in Kendall. A block move ("transposition") therefore looks catastrophic, while a local jitter looks small. A count of "breakpoints" (adjacent pairs in π_src that are no longer adjacent in π_out) or the longest-increasing-subsequence length would separate "one block moved" from "many local swaps". Breakpoints and LIS are standard sequence statistics and were not found in these sources.
- The PRImA relation taxonomy (direct successor vs. somewhere-after vs. unordered) maps naturally onto reflow. Words that are direct successors in the source should remain direct successors, or at most become a line-break-separated successor. Unordered groups (figures and captions, marginalia) should be scored with relaxed penalties.

### Gaps
- The exact PRImA success function s(e) and the formula for e50 (Eqs. 1–2) are typeset as images in the PDF and could not be extracted. The text states only that s(e50) = 50% and that e50 depends on p_max = 40 and n_GT/2. The full penalty matrix (Fig. 4) values were also not extractable.
- The exact OmniDocBench reading-order NED unit (block-level or character-level) and its page/macro averaging were not verified from the code.

## Layout/segmentation evaluation: PRImA/ICDAR measures, IoU, text-line one-to-one matching, how merges and splits are counted

### Takeaway
The PRImA framework (ICDAR page segmentation competitions) explicitly classifies errors as merge, split, miss, partial miss, false detection and misclassification, using overlap look-up tables. Each merge or split is flagged "allowable" or "non-allowable" from reading order and geometry, and is weighted per scenario. Text-line contests use pixel MatchScore ≥ T one-to-one matching (DR/RA/FM). Pixel IU is used alongside. The PRImA merge/split taxonomy with allowability is the closest established analogue of "neighbouring pixels became distant".

### Cited Findings
- PRImA region correspondence: interval (isothetic polygon) representation, plus two overlap look-up tables (GT→result, result→GT). The tables are used to identify: **Merge**, where a result region overlaps more than one GT region; **Split**, where a GT region is overlapped by more than one result region; **Miss / partial miss**, where a GT region is not overlapped, or not completely overlapped; **False detection**, where a result region overlaps no GT region; and **Misclassification**, where a GT region is overlapped by a result region of another type. Further logical measures are region count deviation (over- or under-segmentation) and reading order, with precision, recall and F-measure computed for comparison. — [Clausner et al., ICDAR 2011](https://www.primaresearch.org/www/assets/papers/ICDAR2011_Clausner_PerformanceEvaluation.pdf)
- Allowable vs. non-allowable: "A merge of two vertically adjacent paragraphs of one column can be regarded as allowable ... A merge between two (not subsequent) paragraphs of two different columns is regarded as non-allowable, because an OCR engine is likely to produce results with a confused text flow." Reading order, relative position, reading direction and orientation are used to decide allowability. — [ICDAR 2011](https://www.primaresearch.org/www/assets/papers/ICDAR2011_Clausner_PerformanceEvaluation.pdf)
- Quantification: errors are measured by area, either the whole region area or **foreground-pixel area only**. The foreground-only variant makes results "independent of the shape of the regions", so loose and tight polygons score the same. A count-based variant treats each region as a unit: "a region split into three regions counts as three". Weighted errors are combined into success rates "by using a non-linear function in order to maximise contrast and allow an open scale". — [ICDAR 2011](https://www.primaresearch.org/www/assets/papers/ICDAR2011_Clausner_PerformanceEvaluation.pdf)
- Evaluation profiles hold region-type weights and error-type weights (split into allowable and non-allowable), with more than 800 weights in total. Presets include General recognition, Full text recognition, Text indexing (merge and split less significant), and Images/Graphics/Charts. In one experiment, FineReader 9 on 23 ICDAR2009 pages scored success rates of 77.8%, 87.8%, 97.5% and 85.2% under the four profiles. The same output can therefore score very differently depending on the scenario. — [ICDAR 2011](https://www.primaresearch.org/www/assets/papers/ICDAR2011_Clausner_PerformanceEvaluation.pdf)
- The same paper criticises bounding-box geometric methods (they produce overlapping regions for text that wraps around images) and pixel methods (laborious, storage-heavy). — [ICDAR 2011](https://www.primaresearch.org/www/assets/papers/ICDAR2011_Clausner_PerformanceEvaluation.pdf)
- Text-line segmentation (ICDAR handwriting segmentation contests, reused in ICDAR 2025 FEST): MatchScore(i,j) = T(G_j ∩ R_i) / T(G_j ∪ R_i), where T counts (foreground) pixels. A pair is a one-to-one match if MatchScore ≥ T_a (FEST uses 75%). Then DR = M/N₁ (number of GT lines), RA = M/N₂ (number of detected lines), and FM = 2·DR·RA/(DR+RA). Pixel IU is PIU = TP/(TP+FP+FN). Line IU is LIU, which requires pixel precision and recall both > 75% per line. — [ICDAR 2025 FEST, arXiv 2509.12965](https://arxiv.org/html/2509.12965v1); contest history at [ICDAR 2009 IJDAR](https://www.doi.org/10.1007/S10032-010-0122-8), [ICDAR 2013 HAL](https://hal.archives-ouvertes.fr/hal-01027451)
- Merges and splits in MatchScore schemes are not counted explicitly. They simply fail the threshold, which lowers both DR and RA, and LIU counts extra fragments as false positives. — [FEST](https://arxiv.org/html/2509.12965v1)

### Inferences
- For reflow, "ground truth" can be taken to be the source segmentation, and the "result" the units actually moved together. A merge means two source units placed as one rigid unit. A split means one source unit, such as a figure, broken across positions or lines. The user's page-174 symptom ("image split into several parts") is exactly a PRImA *split* of an image region. "Caption classified as text and joined with body text" is a *merge* combined with a *misclassification*.
- PRImA's allowability rule carries over directly. Splitting a paragraph at word boundaries is allowable, since that is what reflow does. Splitting a non-text region (an image, a formula, a table) or a word is non-allowable. Merging consecutive words is allowable. Merging across columns, or merging caption and body, is non-allowable.
- Foreground-pixel-area weighting (rather than bounding-box area) is the right weighting for a reflow quality score, because reflow output boxes may have different margins.

### Gaps
- The exact PRImA weighted-error-to-success non-linear function is not given in the 2011 text; it is presumably in the ICDAR2009 competition report.
- DocLayNet COCO-style mAP@[0.5:0.95] was not fetched within budget. It is a standard COCO box metric and does not detect merges or splits explicitly.
- "FgPA" as a named metric was not found in these sources. The closest established concept is PRImA's foreground-area-based error quantification.

## Text-level round-trip: CER/WER, flexible character accuracy, bag-of-words, separating reading-order errors from recognition errors

### Takeaway
Standard CER/WER conflate recognition errors with reading-order errors. Three remedies exist: Clausner et al.'s flexible character accuracy (2020), which uses substring-wise matching; the bag-of-words WER (bWER), which is completely order-insensitive; and the Hungarian-algorithm WER/CER (hWER/hCER), which yields an order-free alignment. The last can then be fed to the NSFD to measure order separately. The decomposition "WER ≈ recognition offset (bWER/hWER) + reading-order penalty (NSFD)" is the cleanest established way to separate the two error types.

### Cited Findings
- WER(x,y) = d(x,y)/n = (i+s+d)/(c+s+d), where d is the Levenshtein word distance and n = |x|. A page-level example of misleading WER caused by text-line reading-order flaws gives WER = 70%. — [Vidal et al. 2023](https://arxiv.org/pdf/2301.05935.pdf)
- Naive bag-of-words error: βWER = (1/N)·Σ_{v∈V}|f_X(v) − f_Y(v)|, where f is word frequency. The corrected version is bWER = (1/2N)·(|N − |Y|| + Σ_v |f_X(v) − f_Y(v)|), so that an unmatched insertion+deletion pair counts as a single substitution. bWER runs in O(N), is "completely insensible to RO mismatch", and provides no alignment. — [Vidal et al.](https://arxiv.org/pdf/2301.05935.pdf)
- Hungarian alignment: build a bipartite graph between the words of X and the words of Y. The edge cost g is the character edit distance, and dummy nodes cost g(v,λ) = |v|/2. Regularised cost: d_h = min_A Σ (g(X_j,Y_k) + γ|j−k|/N), with γ = 1.0 in their experiments, so that ties are broken in favour of order-preserving pairings. hWER = (1/N)·Σ δ(X_j,Y_k) − (D−b)/(2N), where D is the number of dummy pairs and b = ||X|−|Y||. hCER = CER(X, Ỹ), where Ỹ is Y reordered by the optimal alignment. bWER ≤ hWER always holds. — [Vidal et al.](https://arxiv.org/pdf/2301.05935.pdf)
- Without the regularisation, unlucky tie-breaking among repeated words inflated the NSFD to 13.3% where the true discrepancy was 1.0%. — [Vidal et al.](https://arxiv.org/pdf/2301.05935.pdf)
- Global page metric: m̄ = Σ_k N_k·m(X_k,Y_k) / Σ_k N_k, a word-count-weighted average over pages. — [Vidal et al.](https://arxiv.org/pdf/2301.05935.pdf)
- Flexible Character Accuracy (Clausner, Pletschacher, Antonacopoulos, Pattern Recognition Letters 131 (2020) 390–397, doi 10.1016/j.patrec.2020.02.003). Motivation: "if the reading order is wrong the character accuracy measure can be very low, even if the actual recognition of each individual character is perfect". The method splits text into chunks (substrings) and computes partial edit distances, tuning penalty coefficients to find the maximum accuracy. It was more stable than traditional character accuracy and less affected by reading order and segmentation. Its downsides are longer runtime and occasionally very short chunks. — [Salford repository record](https://salford-repository.worktribe.com/output/1361274); [PRImA publication page](https://primaresearch.org/publications/PRL_Clausner_FlexibleCharacterAccuracy)
- dinglehopper (OCR-D / qurator-spk) reports CER and WER and, with `--differences`, character- and word-level differences, on PAGE/ALTO/text input. Its README does not document a reading-order-independent metric. — [dinglehopper GitHub](https://github.com/qurator-spk/dinglehopper)
- A survey of OCR evaluation tools and metrics, Neudecker, Baierer, Gerber, Clausner, Antonacopoulos, Pletschacher (HIP 2021), covers these measures (not fetched). — [search result, Salford repository](https://salford-repository.worktribe.com/output/1429849/the-significance-of-reading-order-in-document-recognition-and-its-evaluation)

### Inferences
- For reflow evaluation via OCR round-trip, the procedure is: OCR the source page and the reflowed page with the same engine, then compute (a) bWER or hCER between them, which measures lost or garbled ink (for example, crops cutting glyphs, or fractions broken so that OCR reads them differently), and (b) NSFD or Kendall tau on the hWER alignment, which measures reading-order damage. A low (a) with a high (b) indicates "nothing lost but scrambled".
- Because OCR noise is roughly equal on both sides, the *difference* CER(src→reflow) is the signal, not the absolute value. On pages where OCR fails (math, old fonts), the word-image-identity permutation metrics from section 1 are better.

### Gaps
- The exact FCA algorithm (the coefficient ranges, the chunk-selection loop and the final accuracy formula) could not be read: the PDF returned HTTP 403. Whether the code is open-source was not confirmed; the snippet only says the source code is "publicly available".

## Math-specific structure evaluation: LgEval/CROHME, ExpRate, CDM; how spatial relations are scored

### Takeaway
Math evaluation encodes layout as a label graph. Nodes are symbols (or strokes), and directed edges are spatial relations: Right, Sup, Sub, Above, Below, Inside. Errors are counted as disagreements in node labels, segmentation edges and relation edges, with expression-level "structure correct" and "fully correct" (ExpRate) rates. CDM (CVPR 2025) instead renders both formulas, matches characters spatially, and checks spatial consistency with a translation+scale RANSAC fit. This is directly relevant to "fractions broken by reflow": a fraction's numerator and denominator must keep their Above/Below relation relative to the bar.

### Cited Findings
- LgEval label graph: segmentation is an undirected `*` edge between strokes of the same symbol; the class is a self-edge label; structure is a directed edge from each stroke of a symbol to each stroke of a related symbol, labelled R (Right), A (Above), B (Below), I (Inside), Sup or Sub; `_` means no relation. Relations are inherited down the layout tree (in `2 + 2`, the first 2 has an R edge to the last 2), which is what the "normalized" form does. Fraction convention: the fraction bar is the dominant operator with R edges along the baseline. Numerator and denominator are Above and Below the bar. Integral and sum limits are Above/Sup and Below/Sub. Root index is Above, and the radicand is Inside. — [LgEval documentation (RIT DPRL)](https://www.cs.rit.edu/~dprl/old/CROHMELib_LgEval_Doc.html)
- LgEval outputs formula and symbol recognition rates, recall and precision for symbol locations (segmentation), labels and relationships, and expression-level structure and classification accuracy. — [LgEval README (Univ. Nantes GitLab)](https://gitlab.univ-nantes.fr/crohme/lgeval/-/raw/9f6a2bbcba39cefbebd8bf63ad3e73e9c7affba7/README.html); [Mahdavi et al. GREC 2019](https://www.cs.rit.edu/~rlaz/files/Mahdavi_GREC2019.pdf)
- ExpRate is the percentage of expressions recognised fully correctly. Structure rate counts expressions whose spatial relationships are all correct, ignoring symbol labels. — [arXiv 2403.01756](https://arxiv.org/pdf/2403.01756)
- CDM (Wang et al., "Image Over Text", CVPR 2025):
  - Each LaTeX token is rendered in a unique colour (5,832 colours), and per-token bounding boxes are extracted.
  - Tokens are matched with the Hungarian algorithm, using cost W_t·L_t + W_p·L_p + W_o·L_o. L_t is 0 for the same token, 0.05 for tokens that render identically, and 1 otherwise. L_p is the normalised L1 distance between bounding boxes. L_o is the normalised L1 distance between source-order indices.
  - Invalid matches are removed by a token-consistency check and by spatial consistency via RANSAC affine fitting (translation and scale only, no rotation, with multiple rounds to handle line breaks).
  - CDM = 2TP/(2TP+FP+FN), and ExpRate@CDM is the fraction of formulas with CDM = 1. It detects swapped superscripts and subscripts (2³ vs 3²) through the spatial check.
  - Weaknesses: unrenderable formulas score 0, the weights are unspecified, there is visual token aliasing, and the document-level test set has only 437 formulas.
  - [arXiv 2409.03643v2](https://arxiv.org/html/2409.03643v2); [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_Image_Over_Text_Transforming_Formula_Recognition_Evaluation_with_Character_Detection_CVPR_2025_paper.pdf)

### Inferences
- CDM's core idea transfers to reflow without any LaTeX. Compute the connected components or word images of a source region, find where each component lands in the output, and fit a translation+scale transform per rigid unit with RANSAC. Inliers are components that kept their relative geometry. Outliers are components torn away from their neighbours, such as a numerator moved to another line or a superscript separated from its base. The share of inliers is an unsupervised "rigidity" score, and RANSAC's multi-round handling of line breaks is exactly the allowed reflow freedom.
- An LgEval-style relation-preservation score can be built without ground truth. For each pair of source connected components that are spatial neighbours, label their relation (R, Sup, Sub, Above, Below) from source geometry, recompute it in the output, and report relation recall = preserved relations / source relations. Above/Below pairs within a formula should be preserved at 100%; R pairs may legitimately become a "line wrap".

### Gaps
- The exact LgEval Hamming-distance definitions (ΔB, ΔE, ΔS and so on, from Zanibbi et al., DRR 2013) were not extracted. The page documents the representation only.

## Which metrics can be computed without ground truth (source vs. reflowed self-consistency)

### Takeaway
Ground-truth-free evaluation is possible because reflow is a permutation and translation of known source units. Every word or component image has an identity and a source position. Metrics computable from the source and the output alone are: permutation distances (Kendall tau, NSFD, ARD); a pairwise reading-order relation preservation score, PRImA-style; merge and split detection (a source unit placed non-rigidly); a CDM-style RANSAC spatial-consistency check per rigid unit; ink conservation (foreground-pixel accounting); and an OCR round-trip (bWER/hCER plus NSFD between OCR(source) and OCR(reflow)). Segmentation *correctness* (was the caption really a caption?) still needs ground truth or a second independent segmenter.

### Cited Findings
- PRImA argues that region-correspondence-based evaluation means GT "has to be created only once", whereas order-only approaches need the correct order marked manually per result. Indirect OCR evaluation "requires recognised text of reasonable quality in the first place". — [ICDAR2013](https://www.primaresearch.org/www/assets/papers/ICDAR2013_Clausner_ReadingOrder.pdf)
- PRImA foreground-pixel area quantification makes errors independent of region shape and margins, which supports ink-based self-consistency. — [ICDAR 2011](https://www.primaresearch.org/www/assets/papers/ICDAR2011_Clausner_PerformanceEvaluation.pdf)
- The NSFD, hWER and bWER definitions need only two token sequences. Either can serve as the reference, so source-vs-reflow is valid. — [Vidal et al. 2023](https://arxiv.org/pdf/2301.05935.pdf)
- CDM matches rendered elements spatially and filters them by RANSAC affine consistency. It needs only two renderings of "the same" content. — [CDM arXiv](https://arxiv.org/html/2409.03643v2)

### Inferences
Suggested reflow metric suite, derived by adapting the above:
- **Order:**
  - Kendall tau distance between source reading order and output order, over word images.
  - NSFD, which is sensitive to how far elements moved.
  - Breakpoint count, which separates block moves from jitter.
  - PRImA-style relation confusion for each source-adjacent pair: direct successor → still direct successor (0 penalty); → successor after a line break (allowable, small penalty); → non-adjacent (large penalty).
- **Segmentation integrity:**
  - Split count for non-text source regions (images, formulas, tables), which should be 0.
  - Non-allowable merges, meaning units merged across columns or caption/body.
  - Region-count deviation.
- **Local geometry (the user's "near pixels become distant"):**
  - For every pair of source connected components within distance r, compute the output distance d_out and the ratio d_out/d_src. Exempt pairs split by an allowed line wrap between words.
  - Report the fraction of pairs with ratio > k. This is a neighbourhood-preservation analogue of LgEval relation recall.
  - CDM-style RANSAC inlier rate per rigid unit (formula, word, figure).
- **Text round-trip (optional):** OCR both sides and compute hCER (recognition damage) and NSFD on the Hungarian alignment (order damage).
- **Ink:** foreground pixels in output / foreground pixels in source per unit, which should be 1.
- The weakness of all GT-free metrics is that they measure *faithfulness to the source segmentation*. If the segmenter misclassified a caption as body text, the reflow can be perfectly "consistent" with that error. The only GT-free mitigation is cross-checking against a second, independent segmenter, which is analogous to PRImA's use of two systems. That idea is an inference, not a sourced method.

### Gaps
- No published metric was found that is specifically designed for evaluating document *reflow* (as opposed to recognition) in terms of neighbourhood preservation. The suite above is an adaptation. Literature on neighbourhood-preservation measures (trustworthiness/continuity, as used in dimensionality reduction) was outside this researcher's scope.

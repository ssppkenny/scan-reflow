# Document image reflow: systems, evaluation methods, failure modes, and fidelity metrics

Scope note: about 20 tool calls. Several primary PDFs could not be fetched: DFKI copy of Breuel "Reflowable Document Images" (403), WDA 2003 Liverpool copy (timeout), Marinai DocEng10 (403), Ghostscript-hosted copy of "Paper to PDA" (DNS failure), and the arXiv 2605.16562 PDF (binary, not parsed). Statements about those papers come from search snippets, abstracts, or the related Xerox patent. Treat them as secondary.

## Q1. Breuel et al. (PARC) reflowable document images: method and evaluation

### Takeaway
The PARC line of work (Paper to PDA, ICPR 2002; Reflowable Document Images for the Web, WDA 2003; Xerox patent US10606933) cuts the page image into word-image tokens laid on baselines. It reorders them by a simple reading-order rule and argues that segmentation errors are cheap. None of the sources I reached report a quantitative fidelity evaluation. The evidence is qualitative demonstration only.

### Cited Findings
- Breuel, Janssen, Popat, Baird, "Paper to PDA," ICPR 2002, vol. 3, pp. 476-479, DOI 10.1109/ICPR.2002.1044766. The paper describes "automatic analysis of a document image into atomic fragments that can be reconstructed or 'reflowed' onto a display device of arbitrary size, depth, and aspect ratio," avoiding OCR and retypesetting errors. — [researchr bibtex](https://researchr.org/publication/BreuelJPB02/bibtex); [SRI listing](https://sri.com/publication/paper-to-pda)
- WDA 2003 "Reflowable document images": the approach "falls in between attempting full OCR and just displaying the original page-oriented rendition." It stores word boxes, line segments and reading order as "reflow annotations" that add a few KB per page. — [WDA 2003 paper](https://cgi.csc.liv.ac.uk/research/conferences/wda2003/Papers/Section_II/Paper_5.pdf) (from search snippet; full text not fetched); [DFKI copy](https://dfki.de/fileadmin/user_upload/import/4623_ReflowableDocImages.pdf)
- The authors' own error model, from the same paper: "failure to break two words apart will just lead to a slightly more ragged appearance of the reflowable document, whereas breaking within a word is usually not visible." Segmentation errors are treated as cosmetic, and nothing measures whether neighbours stay together. — [WDA 2003 paper](https://cgi.csc.liv.ac.uk/research/conferences/wda2003/Papers/Section_II/Paper_5.pdf) (snippet)
- Patent US10606933 (Xerox; inventors Breuel, Baird, Janssen, Popat, Bloomberg; priority 2002-03-01) describes the pipeline. — [Google Patents](https://patents.google.com/patent/US10606933)
  - Steps: adaptive binarisation, then connected components, then bounding boxes. Body text comes from a mixture fit to component heights (dominant x-height), which filters boxes that are too small or too large.
  - Text lines come from a branch-and-bound search over line models (angle, offset, descender height). The line box then "sweeps up" punctuation, accents and i-dots.
  - Overlapping boxes are merged into characters and sorted by x. Word boundaries come from the statistics of horizontal gaps.
  - Each element is labelled with its position relative to the baseline, so it can be re-placed on a reconstructed baseline after reflow. This is the only mechanism related to sub/superscripts; math is not treated explicitly.
  - Components not grouped into lines are treated as images. Non-text such as illustrations is kept and linked to nearby text. Captions are not handled specifically. Hyphenation is listed as a detected property, with no method given.
  - Reading order: top to bottom. In a two-column page the right column is treated as if it sat below the left.
  - No quantitative evaluation. There is only a qualitative claim that it "copes with a large number of commonly occurring layouts."
- Later DFKI/Breuel work goes from token-compressed images toward reflowable PDF/A. Cutter, van Beusekom, Shafait and Breuel (DocEng 2010) reconstruct fonts from token clusters and "degrade gracefully to a token-compressed image for bad inputs." — [Cutter et al. DocEng10](https://www.dfki.de/fileadmin/user_upload/import/4946_Cutter-Font-Reconstruction-DocEng10.pdf)
- The same group evaluates segmentation, not reflow. Shafait, Keysers and Breuel's pixel-accurate page-segmentation evaluation (ICPR 2006) counts over-, under- and mis-segmentation of regions against ground truth. It is the closest Breuel-group metric to "did we break a unit." — [Shafait et al. ICPR06](https://www.dfki.de/fileadmin/user_upload/import/2027_icpr06PixAccRep_FsDkTmb.pdf); [Shafait dissertation](https://kluedo.ub.rptu.de/files/2008/shafait-dissertation.pdf)

### Inferences
- The PARC model makes the word image the unbreakable atom. Anything placed off the baseline (sub/superscripts, stacked fractions, accents) survives only if line finding sweeps it into the right word box. Line finding is driven by body x-height, so a two-level fraction or display formula is likely to become either a stray "image" or two separate lines. This failure was not reported because there was no evaluation.
- The quoted error model shows that the founding work counted under-segmentation as harmless. It never addressed over-segmentation of multi-line units such as fractions or figure+caption.

### Gaps
- I could not read the full text of the WDA 2003 or ICPR 2002 papers to confirm there is no user study or numeric evaluation. The patent and the snippets show none.

## Q2. k2pdfopt (Willus): segmentation, reflow, math limitations

### Takeaway
k2pdfopt reflows with hand-tuned gap thresholds: row gaps, word gaps, column gaps, vertical-break multiples, and a "figure" defined as any contiguous region taller than 0.75 in. It has an explicit option to keep captions with figures and a row-split figure of merit. I found no formal evaluation. Users work around damaged formulas and figures with flags.

### Cited Findings
- Reflow options, quoted from the man page. — [k2pdfopt man page (Debian trixie)](https://manpages.debian.org/trixie/k2pdfopt/k2pdfopt.1.en.html)
  - `-wrap`: "regions of text with lines shorter than the mobile device screen are re-flowed".
  - `-ws`: minimum word spacing "as a fraction of the height of a lowercase 'o'" (default -0.20, negative means automatic).
  - `-gtw`: word-gap threshold (0.0015 in).
  - `-gtr`: row-gap threshold (0.006 in).
  - `-rsf`: "Row split figure of merit"; higher values make it harder to split a row (default 20).
  - `-vb`: vertical-break threshold between regions (default 1.75).
  - `-de`: defect size in points (default 1.0); smaller marks are ignored when bounding regions.
- Figure handling. — [k2pdfopt man page](https://manpages.debian.org/trixie/k2pdfopt/k2pdfopt.1.en.html)
  - A figure is a contiguous region "taller than 0.75 inches" (`-jf`, `-to`).
  - `-f2p` controls fitting "tall or small contiguous objects (like figures or photographs)."
  - `-fr` rotates wide figures.
  - `-jfc`: "Attempt [do not attempt] to keep figure captions joined with their figures."
- Columns and hyphens. — [k2pdfopt man page](https://manpages.debian.org/trixie/k2pdfopt/k2pdfopt.1.en.html)
  - Column detection: `-col` 1/2/4, `-cg` minimum gap 0.1 in, `-cgmax` 1.5 in, `-ch` minimum column height 1.5 in.
  - `-hy`: hyphen detection and removal when wrapping, on by default.
  - Native PDF output cannot be combined with wrapping.
- Community workarounds for figures and equations, not verified against current versions. — [MobileRead thread](https://www.mobileread.com/forums/showthread.php?p=2605778); [MobileRead thread 2](https://www.mobileread.com/forums/showthread.php?p=2586135)
  - Use fixed-width mode without column detection ("sure not to mess up figures or alignment, but the text may be too small").
  - An undocumented `-whmax 0.2` option stops reflow of any image taller than 0.2 in.
- k2pdfopt is a common script-based choice for reflowing multi-column scientific articles. — [gist](https://gist.github.com/fdovila/37ecf872b05e6ce8c4080242a4d2f05b); [ITHAKA labs](https://labs.ithaka.org/?p=929)

### Inferences
- In k2pdfopt, "keep together" is decided only by height and gap thresholds. A fraction shorter than 0.75 in is a text row and can be split at the row-gap threshold. `-rsf` and `-whmax` are the knobs users reach for. These are the same kinds of thresholds behind the user's archimedes.djvu p.54 fraction problem, so tuning thresholds per book will not generalise.

### Gaps
- I found no published evaluation of k2pdfopt: no dataset, metric or user study. The fraction and math failures in the forums are anecdotal.

## Q3. Other academic and commercial reflow systems and how they were evaluated

### Takeaway
Reflow papers either report segmentation accuracy on small corpora with small user studies (Panjwani 2011) or extraction-quality rubrics on converted HTML (SciA11y, arXiv HTML). Commercial systems (Adobe Liquid Mode) publish only vendor reading studies. Independent tests find wrong reading order. No system reports a geometric fidelity metric.

### Cited Findings
- Panjwani, Uppal, Cutrell, "Script-agnostic reflow of text in document images," MobileHCI 2011, DOI 10.1145/2037373.2037419. The method does not rely on OCR or script features. It reports ">95% segmentation accuracy" on 139 images in English, Hindi, Kannada and Arabic, plus a preliminary prototype user study with "evidence of some usability benefits." The abstract does not define a segmentation error. — [MSR page](https://www.microsoft.com/en-us/research/?p=162013); related patent [US8542926](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8542926)
- Marinai, Marino, Soda, PDF books to EPUB:
  - DocEng 2010: table-of-contents recognition for e-book navigation. — [Marinai DocEng10](https://flore.unifi.it/bitstream/2158/397150/1/Marinai-DocEng10.pdf)
  - ICDAR 2011: "Conversion of PDF Books in ePub Format." — [bibtex](https://bibtex.github.io/ICDAR-2011-MarinaiMS.html)
  - A related paper on reflowing digitised historical books for e-book devices. — [DOI 10.1145/2037342.2037361](https://doi.org/10.1145/2037342.2037361)
  - I could not read their evaluation sections (403).
- Retargeting rather than reflow: "Retargeting of heterogeneous document to improve reading experience" and "Localized layout analysis for retargeting of heterogeneous images" (Multimedia Tools and Applications 2018). They extract a semantically meaningful rectangle around a user's click and scale it to the screen, so the layout is kept rather than reflowed. — [core.ac.uk](https://core.ac.uk/works/86238001); [Springer](https://link.springer.com/article/10.1007/s11042-017-5405-3)
- Adobe Liquid Mode (2020) uses ML to infer structure (headings, tables) and reflow it, builds a tappable table of contents, and leaves the original untouched. It does not apply to files over 200 pages. — [Adobe blog](https://blog.adobe.com/en/publish/2020/10/12/making-pdfs-mobile-friendly-ai-powered-liquid-mode); [TechCrunch](https://techcrunch.com/2020/09/23/adobes-liquid-mode-uses-ai-to-automatically-redesign-pdfs-for-mobile-devices); [Adobe help](https://helpx.adobe.com/acrobat/mobile/view-manage-files/liquid-mode.html)
  - Adobe's evaluation is a vendor-sponsored readability study (University of Arizona, Dr. Shelley Rodrigo; 59% of participants scored highest comprehension with their preferred font). No sample size or statistics are published. — [Adobe blog 2022](https://blog.adobe.com/en/publish/2022/02/15/liquid-mode-delivers-better-digital-reading-experiences-for-all-students)
  - Independent test by Minnesota IT: "The reading order of elements sometimes changes between the original PDF and one with reflow or liquid mode applied," and form PDFs do not reflow. — [mn.gov MNIT blog](https://mn.gov/mnit/media/blog/?id=38-584554)
- I found no peer-reviewed Adobe Liquid Mode paper at CHI or DocEng. — [Adobe blog](https://blog.adobe.com/en/publish/2020/10/12/making-pdfs-mobile-friendly-ai-powered-liquid-mode)
- Open-source viewers: a GNOME/Evince issue reports that Adobe Reader's reflow of a two-column paper took over a minute and was "less than usable." — [Evince issue 70](https://gitlab.gnome.org/GNOME/evince/issues/70); [GNOME bug 556018](https://bugzilla.gnome.org/556018)
- SciA11y (Wang et al., AI2, arXiv 2105.00076) converts scientific PDFs to HTML. — [ar5iv 2105.00076](https://ar5iv.labs.arxiv.org/html/2105.00076)
  - Intrinsic evaluation on 385 annotated papers (195 venues, 5-10 min per paper), scoring faithfulness as error counts per facet and readability on a 3-level grade.
  - Facets: title, authors, abstract, headings, body, figures, tables, equations, bibliography, citations, headers/footers.
  - Error types include "Caption text not extracted (part of body text)." Display equations were replaced by a placeholder, so math was not evaluated.
  - Results: 54.5% no major problems, 31.7% some, 13.8% lots. 69.1% of papers with figures had no figure errors. About 67% had 1-5 heading errors. About 33% had 1-5 missing paragraphs. Readability agreement was 0.55 with Cohen's kappa 0.07, so the rubric is noisy.
  - User study: 6 blind and low-vision scholars, 75-minute semi-structured interviews.
- A later preprint notes that conversion errors "occur and are not detected which is problematic." — [arXiv 2503.22216](https://arxiv.org/html/2503.22216v1)
- arXiv HTML (LaTeXML, launched December 2023): rendering failures appear as red error markers where LaTeXML cannot handle a TeX construct. — [arXiv error messages](https://info.arxiv.org/about/accessibility_html_error_messages.html); [Frankston et al. 2402.08954](https://arxiv.org/abs/2402.08954v1); [arXiv blog](https://blog.arxiv.org/2023/12/21/accessibility-update-arxiv-now-offers-papers-in-html-format)
  - Ginev et al. 2026 (arXiv 2605.16562) report about 75% error-free HTML against a 90% target, and that about half of 6,000 user reports are resolved (from a search snippet; I could not parse the PDF). — [arXiv 2605.16562](https://arxiv.org/pdf/2605.16562)
  - An older developer claim of 74% successful and 97% "at least partially viewable" uses a different metric. — [Wikipedia LaTeXML](https://en.wikipedia.org/wiki/LaTeXML)
- Nougat / ML PDF-to-markup:
  - Nougat-style models hallucinate and fall into repetition loops. LOCR cut repetition on the arXiv test set from 4.4% to 0.5% of documents. — [LOCR, arXiv 2403.02127](https://arxiv.org/pdf/2403.02127v1)
  - Nougat flags failures with a moving average of logits, which is sensitive to out-of-domain pages. — [ÉCLAIR arXiv 2502.04223](https://arxiv.org/pdf/2502.04223); [Nougat issue 11](https://github.com/facebookresearch/nougat/issues/11)
  - ÉCLAIR also has end-of-page repetition loops. — [ÉCLAIR](https://arxiv.org/pdf/2502.04223)
  - Marker (text extraction, layout detection and block combination into Markdown) has no published failure-mode evaluation that I found. — [EMNLP Findings 2024](https://aclanthology.org/2024.findings-emnlp.314.pdf)

### Inferences
- The common failure taxonomy across sources:
  - Caption merged into body text (SciA11y error type; matches the user's p.174 report).
  - Reading order changed (Minnesota Liquid Mode tests; Breuel's column rule).
  - Headings or paragraphs missed or extra (SciA11y).
  - Math unsupported or placeholdered (SciA11y, LaTeXML errors).
  - Over- or under-segmentation (Breuel, Panjwani accuracy).
  - Hallucination and repetition (Nougat-class).
- Image-based reflow (Breuel, k2pdfopt, the user's system) cannot hallucinate text. Its dominant failure is geometric: units that belong together get split or reordered.

### Gaps
- Apple Books, Google Play Books and Kindle reflow of scanned or PDF content: I found no publication or evaluation.
- DjVu-specific reflow (e.g., DjVuLibre text layer, KOReader + k2pdfopt): no evaluation found.
- "PaperCraft" and "Ocean" systems named in the brief: not searched or found within budget.

## Q4. Metrics for reflow fidelity, including preservation of local spatial relations

### Takeaway
The available metrics cover segmentation (pixel-level over- and under-segmentation, region mAP), text sequence (normalised edit distance, BLEU), reading order (normalised edit distance over the block sequence), formulas (CDM: render both LaTeX strings and compare images), tables (TEDS tree edit distance), and human rubrics or user studies. I found no published reflow metric that measures whether pixels or components adjacent in the source stay adjacent in the reflowed output.

### Cited Findings
- OmniDocBench (CVPR 2025). — [arXiv 2412.07626](https://arxiv.org/pdf/2412.07626); [README](https://raw.githubusercontent.com/opendatalab/OmniDocBench/HEAD/README.md)
  - Reading order is scored by normalised edit distance over text components only; tables, images and ignored components are excluded.
  - Display formulas are scored by edit distance and CDM; inline formulas are not yet evaluated.
  - Overall score = ((1 - text edit) * 100 + table TEDS + formula CDM) / 3. Reading order is reported separately.
  - Layout detection uses COCO mAP and mAR as a separate task. The end-to-end score has no spatial-preservation component.
  - v1.5 added hybrid matching so formulas can match text written as Unicode. v1.6 "MGAM" searches segmentation granularity on the prediction side only, which tolerates split or merged blocks.
- CDM renders predicted and ground-truth LaTeX to images and computes character-level F1 on the renders. It is an image-space comparison that is robust to equivalent LaTeX spellings. — [OmniDocBench paper](https://arxiv.org/pdf/2412.07626)
- Shafait, Keysers, Breuel, pixel-accurate segmentation evaluation. It classifies regions in a ground-truth/hypothesis overlap graph as over-segmented, under-segmented, missed or false alarm. This is a direct way to count "a unit got split." — [ICPR 2006](https://www.dfki.de/fileadmin/user_upload/import/2027_icpr06PixAccRep_FsDkTmb.pdf)
- Breuel's reflow annotations keep each token's original box, so source-to-output token correspondence is available by construction. — [Patent US10606933](https://patents.google.com/patent/US10606933)
- Human-judgement evaluations of reflow output:
  - SciA11y: facet error counts plus a 3-level readability grade. — [SciA11y](https://ar5iv.labs.arxiv.org/html/2105.00076)
  - Panjwani: a preliminary usability study. — [MSR page](https://www.microsoft.com/en-us/research/?p=162013)
  - Adobe: comprehension scores. — [Adobe blog](https://blog.adobe.com/en/publish/2022/02/15/liquid-mode-delivers-better-digital-reading-experiences-for-all-students)

### Inferences
These are my synthesis, not sourced findings.
- A neighbourhood-preservation metric could reuse mechanisms that already exist.
  - Breuel-style systems keep a token map from each source box to its output position. For every pair of components within distance r in the source, compute their output distance (or whether they share an output line or block) and report the fraction whose output distance exceeds a threshold, weighted by their source proximity.
  - Restricting this to vertically stacked pairs that the system later separates catches split fractions and sub/superscripts. Restricting it to figure-caption pairs catches detached captions.
  - This is analogous to trustworthiness/continuity and k-NN preservation in dimensionality reduction. I did not research that literature here, so the report writer should get a citation from the parallel researcher if one exists.
- Shafait's over-segmentation count, computed between connected-component clusters in the source and output "atoms," is a citable precedent for counting broken units.
- OmniDocBench's reading-order normalised edit distance is a citable precedent for the order part of the problem.

### Gaps
- I found no paper that defines a source-vs-reflowed spatial-adjacency or neighbourhood-preservation metric for document reflow. This looks like an open gap, not a missed reference, though my search budget was limited.
- I found no reflow paper that measures OCR round-trip (OCR the reflowed image and compare with OCR of the source) as a fidelity check. Search budget ran out before I could confirm.

## Q5. How systems keep formulas, fractions, sub/superscripts and figure+caption pairs together

### Takeaway
Every system found uses heuristics only:
- Baseline-relative labels and sweeping small marks into line boxes (Breuel/Xerox).
- Height thresholds that classify tall regions as unbreakable figures, row-split penalties, and an explicit caption-join flag (k2pdfopt).
- ML structure detection (Liquid Mode, SciA11y, Marker).

None of them check after reflow whether a group was broken. Breaks are found by human rubric review (SciA11y) or by the user.

### Cited Findings
- Breuel/Xerox: per-element baseline-relative position labels; the line box sweeps up punctuation, accents and dots; overlapping boxes are merged; components not in lines become images linked to nearby text. — [US10606933](https://patents.google.com/patent/US10606933)
- k2pdfopt keep-together controls. — [man page](https://manpages.debian.org/trixie/k2pdfopt/k2pdfopt.1.en.html); [MobileRead](https://www.mobileread.com/forums/showthread.php?p=2605778)
  - `-jfc` keeps captions with figures.
  - Regions taller than 0.75 in are treated as figures and not wrapped.
  - `-rsf` penalises row splits.
  - `-de` ignores small defects when bounding regions.
  - Undocumented `-whmax` stops reflow of images taller than a set height.
- Tesseract, from the OCR side, misreads sub/superscripts ("P<sub>100</sub>" read as "P1go") under several page segmentation modes. This is evidence that OCR-based reflow loses script levels too. — [tesseract-ocr group](https://groups.google.com/g/tesseract-ocr/c/kxwWDkAlXW8/m/9lFvjJAPCQAJ)
- SciA11y counts "caption text parsed into body text" as an error, found by manual annotation. — [SciA11y](https://ar5iv.labs.arxiv.org/html/2105.00076)
- Detecting breakage after the fact: Nougat uses logit-based failure detection, and a 2025 preprint says HTML conversion errors "are not detected." — [ÉCLAIR](https://arxiv.org/pdf/2502.04223); [arXiv 2503.22216](https://arxiv.org/html/2503.22216v1)

### Inferences
- Every surveyed system prevents breaks with fixed thresholds tuned on some corpus, and none verifies the result afterwards. This explains why new books (fractions in archimedes.djvu) expose new failures.
- A robust design adds a post-reflow verification step: a neighbourhood or over-segmentation check over the token map, as in Q4. Any break above threshold falls back to keeping the original region as an unbreakable image.
- k2pdfopt's "tall region = figure" and Breuel's "non-line components = image" are already crude fallbacks of this kind.

### Gaps
- I found no published method that detects split fractions or detached scripts in reflowed image output automatically.

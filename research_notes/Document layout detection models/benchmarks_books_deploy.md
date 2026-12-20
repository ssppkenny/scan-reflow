# Layout-analysis benchmarks, classic transformer models, scanned/historical performance, Apple Silicon deployment

Scope: evaluation context for choosing a page-segmentation model for scanned books (incl. old Russian/Cyrillic books digitized as DjVu). Current as of 2026-12-20.

## 1. Datasets and benchmarks: what they contain and which resemble scanned books

### Takeaway
Most large training sets are born-digital modern documents (PubLayNet, DocLayNet, DocStructBench). D4LA has real noisy scans, but they are office documents, not books. Book-like and historical sets (HJDataset, LADaS, TextBite, PRImA/IMPACT, Newspaper Navigator) are small or narrow. I found no public layout dataset for 19th/early-20th-century Russian printed books, so labelling your own pages will probably be needed.

### Cited Findings
- **DocLayNet:** 80,863 unique pages from 6 document categories, with 11 classes. Some pages are double- or triple-annotated to measure inter-annotator agreement (mAP@0.5-0.95 between annotators). Models score about 10% below that agreement. The authors note that earlier datasets (PubLayNet, DocBank) "severely lack in layout variability since they are sourced from scientific article repositories such as PubMed and arXiv only." — [DocLayNet arXiv 2206.01062](https://arxiv.org/abs/2206.01062)
- A secondary source puts DocLayNet inter-annotator agreement at about 80-85% across the 11 classes. I could not check this against the original table. — [arXiv 2301.10781](https://arxiv.org/pdf/2301.10781)
- **D4LA:** images come from RVL-CDIP (scanned, with OCR text from IIT-CDIP). There are 12 document types (Budget, Email, Form, Invoice, Letter, Memo, News article, Presentation, Resume, Scientific publication, Scientific report, Specification), 8,868 train and 2,224 validation images, and 27 classes (DocTitle, ParaTitle, ParaText, ListText, PageHeader, PageFooter, PageNumber, Table, Figure, Equation, Catalog, Reference, Abstract, Author, Date, LetterHead, LetterSign, LetterDear, RegionKV, RegionList, RegionTitle, Question, TableName, FigureName, Footer, Number, OtherText). The paper says the scans may be noisy, skewed or blurry, and that handwritten, artistic and low-text images were filtered out. Annotation was manual, in COCO format. — [VGT paper, arXiv 2308.14978](https://ar5iv.labs.arxiv.org/html/2308.14978)
- **DocStructBench** (from the DocLayout-YOLO authors): 4 subsets. Academic has 1,605 train / 402 test, Textbook (textbooks and test papers) 2,345/587, Market Analysis 2,660/651, Financial 2,472/592. It has 10 classes: Title, Plain Text, Abandon, Figure, Figure Caption, Table, Table Caption, Table Footnote, Isolate Formula, Formula Caption. The paper's main text gives different totals (7,310 train / 2,645 test) from its appendix. — [DocLayout-YOLO arXiv 2410.12628](https://arxiv.org/html/2410.12628v1)
- **DocSynth-300K** (synthetic pretraining set): built from the M6Doc test set (about 2,800 pages, 74 element categories) using a "Mesh-candidate BestFit" bin-packing method. It has 300K images, and the paper reports that performance peaks at 300K. — [arXiv 2410.12628](https://arxiv.org/html/2410.12628v1)
- **OmniDocBench (CVPR 2025):** 981 pages across 9 types: Book 104, Slides 133, Research Report 81, Colorful Textbook 96, Exam Paper 114, Magazine 97, Academic Literature 129, Notes 116, Newspaper 111. It uses 19 layout categories. Special attributes include "fuzzy scan" (28 pages), watermark (65) and colorful background (246). — [OmniDocBench arXiv 2412.07626](https://arxiv.org/html/2412.07626v2)
- A 2026 survey says OmniDocBench evaluates blur, rotation and watermarks but has no archival focus. It calls historical documents largely "invisible" in OCR and layout benchmarks. — [arXiv 2603.25761](https://arxiv.org/html/2603.25761v1)
- **HJDataset:** 2,271 scans of a 1953 Japanese Who's Who directory, with more than 250,000 layout elements of 7 types, plus hierarchy and reading order. Images are available on request only, for copyright reasons. — [HJDataset arXiv 2004.08686](https://ar5iv.labs.arxiv.org/html/2004.08686), [GitHub](https://github.com/dell-research-harvard/HJDataset/blob/master/README.md)
- **Newspaper Navigator (Library of Congress):** a visual-content detector trained on Beyond Words crowd annotations and run over 16.3M Chronicling America pages. It has 7 classes: photograph, illustration, map, comic, editorial cartoon, headline, advertisement. Body text is not a class. — [arXiv 2005.01583](https://arxiv.org/abs/2005.01583), [GitHub](https://www.github.com/LibraryOfCongress/newspaper-navigator)
- **PRImA / ICDAR historical competitions:**
  - ICDAR2011 Historical Document Layout Analysis used IMPACT project data. It concluded that methods were converging but that robust handling of historical-document problems was still lacking. — [ICDAR2011 HDLAC](https://www.primaresearch.org/www/assets/papers/ICDAR2011_Antonacopoulos_HDLAC.pdf)
  - HNLA2013 covered historical newspapers. — [HNLA2013](https://www.primaresearch.org/www/assets/papers/ICDAR2013_Antonacopoulos_HNLA2013.pdf)
  - HBR2013 (Historical Book Recognition) used 100 book pages from the IMPACT dataset and compared 5 methods. — [HBR2013](https://www.primaresearch.org/www/assets/papers/ICDAR2013_Antonacopoulos_HBR2013.pdf)
  - The RDCL2015 and RDCL2019 competitions moved to contemporary documents with complex layouts. — [RDCL2019](https://primaresearch.org/www/assets/papers/ICDAR2019_Clausner_RDCL2019.pdf)
- **LADaS (diachronic, mostly French, 1600-2024):** a 2026 HAL version reports 8,287 manually annotated pages, covering both digitised and born-digital documents, plus a transfer study against DocLayNet and M6Doc. The Nov 2024 arXiv version had 7,254 pages. Its findings: a 1280 px YOLO input was optimal, and adding sub-collections to one generic model generally beat fine-tuning pretrained weights. Annotations are in YOLOv8 bbox format on Hugging Face (almanach/LADaS). — [arXiv 2411.10068](https://arxiv.org/abs/2411.10068), [COLaF record](https://colaf.huma-num.fr/bibliography/XHN6LP69), [HF dataset](https://huggingface.co/datasets/almanach/LADaS/tree/main/src)
- **TextBite (2025):** 8,449 manually annotated pages of historical Czech documents (periodicals, books, handwritten), for logical page segmentation. — [arXiv 2503.16664](https://arxiv.org/pdf/2503.16664)
- **AnnoPage (2025):** non-textual elements in documents from 1485 to the present, with fine-grained categories. — [arXiv 2503.22526](https://arxiv.org/pdf/2503.22526)
- **Russian / Cyrillic:**
  - A 2025 study of 18th-century Russian Civil-font printed books (1,029 pages from 428 books, from a limited-access National Library of Russia collection) did layout analysis with a YOLOv8 model fine-tuned on a 495-page subset. I found no public download. — [arXiv 2510.06743](https://arxiv.org/html/2510.06743v1)
  - Digital Peter covers early-18th-century handwritten manuscripts, not print. — [arXiv 2103.09354](https://ar5iv.labs.arxiv.org/html/2103.09354)

### Inferences
- For DjVu scans of old Russian books, the closest public proxies are LADaS (historical European print, book pages, YOLO format), HJDataset and D4LA (real scan noise). None covers pre-reform Cyrillic typography (ѣ, і, ъ), old fonts or the typical noise of book scans.
- DocLayNet's 11 classes (Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title) fit book pages well, which makes them a reasonable target class set for custom labels. Running headers, page numbers and footnotes are common in books.
- The "Book" column in OmniDocBench (104 pages) is the only standard benchmark split aimed specifically at books. Every model there scores only about 42-44 mAP (see section 3), so books are hard even for modern detectors.

### Gaps
- I did not retrieve exact PRImA competition score tables, and I could not verify what "PRIMA-LAD" (used in DocLayout-YOLO v2) contains.
- I did not retrieve M6Doc details (pages, 74 classes, scanned/photographed share) from the primary source.
- I found no public layout dataset of 19th/early-20th-century Russian printed books.

## 2. Classic transformer layout models (LayoutLMv3, DiT, VGT, DINO): numbers and relevance in 2026

### Takeaway
The transformer models of 2022-2023 still lead on PubLayNet (95-96 mAP), but that benchmark is saturated. On more varied data (D4LA, DocLayNet, DocStructBench, OmniDocBench) they are matched or beaten by YOLO/RT-DETR detectors that are 10x faster and several times smaller. LayoutLMv3 weights are non-commercial (CC-BY-NC-SA). For a new book pipeline in 2026 they are superseded, and are useful mainly as historical baselines.

### Cited Findings
- **PubLayNet, mAP@[.5:.95]:** VGT 96.2, LayoutLMv3-Base 95.1, DiT-Base 94.5, ResNeXt-101 93.5. The previous SOTA was VSR at 95.7.
- **DocBank:** VGT 84.1, DiT-B 79.6, LayoutLMv3-B 78.3.
- **D4LA:** VGT 68.8, DiT-B 67.7, LayoutLMv3-B 60.5, ResNeXt-101 65.1.

  — all three lines from [VGT arXiv 2308.14978](https://ar5iv.labs.arxiv.org/html/2308.14978)
- DiT-Large on PubLayNet: 94.9 mAP with 304M parameters (secondary review). — [arXiv 2403.04080](https://arxiv.org/pdf/2403.04080)
- **Comparison table from DocLayout-YOLO, Table 2 (mAP / AP50):**

  | Method | D4LA | DocLayNet |
  |---|---|---|
  | YOLOv10m | 68.6 / 80.7 | 76.2 / 93.0 |
  | DINO-4scale R50 | 64.7 / 76.9 | 77.7 / 93.5 |
  | VGT | 68.8 | – |
  | LayoutLMv3-B | 60.0 / 72.6 | 75.4 / 92.1 |
  | DiT-Cascade-B | 67.7 / 79.8 | 73.2 / 87.6 |
  | DiT-Cascade-L | 68.2 / 80.1 | 72.6 / 84.9 |
  | DocLayout-YOLO (v10m++) | 70.3 / 82.4 | 79.7 / 93.4 |

  — [arXiv 2410.12628](https://arxiv.org/html/2410.12628v1)
- **DocStructBench, Textbook subset** (the most book-like), mAP:

  | Method | Textbook mAP | FPS (single A100) |
  |---|---|---|
  | DocLayout-YOLO | 73.7 | 85.5 |
  | DiT-Cascade-L | 70.8 | 6.0 |
  | DINO-4scale | 70.5 | 26.7 |
  | YOLOv10m | 70.2 | 144.9 |
  | LayoutLMv3-B | 66.0 | 9.0 |

  The speed comparison is not fully controlled, because the frameworks differ (Detectron2, Ultralytics, MMDetection). — [arXiv 2410.12628](https://arxiv.org/html/2410.12628v1)
- **OmniDocBench layout mAP** (average / Book column):

  | Model | Params | Average | Book |
  |---|---|---|---|
  | DocLayout-YOLO | 19.6M | 47.38 | 43.71 |
  | SwinDocSegmenter | 223M | 35.89 | 42.91 |
  | LayoutLMv3 | 138.4M | 28.84 | 42.12 |
  | DiT-L | 361.6M | 26.90 | 43.44 |
  | GraphKD | 44.5M | 27.10 | 39.03 |

  — [arXiv 2412.07626](https://arxiv.org/html/2412.07626v2)
- **Newer non-YOLO models:**
  - PARL (Jan 2026) reports 81.9 mAP on M6Doc for a vision-only model, against 59.9 for VSR. — [arXiv 2601.07620](https://arxiv.org/pdf/2601.07620)
  - LayoutMamba (2026) also benchmarks against VGT and DiT-L. — [arXiv 2610.34879](https://arxiv.org/pdf/2610.34879)

### Inferences
- On the Book split of OmniDocBench, all models fall within about 4.7 mAP of each other (39-44). This suggests that books are limited by data and domain, not by architecture. Fine-tuning on your own pages will matter more than the choice of backbone.
- The licence point in the brief (CC-BY-NC-SA weights for LayoutLMv3) adds to the case against it. LayoutLMv3 also needs OCR text and boxes as input, which adds a dependency for scanned Cyrillic pages.

### Gaps
- I did not confirm the LayoutLMv3 licence wording from the model card in this session (it was given in the brief).
- I did not retrieve exact PARL and LayoutMamba numbers on DocLayNet.

## 3. Modern detectors on noisy, skewed, warped or historical scans; domain shift; fine-tuning

### Takeaway
DocLayout-YOLO (with synthetic pretraining) is the strongest published baseline on out-of-domain historical scans, but it degrades on dense archival text. Fine-tuning on even tens to a few hundred in-domain pages, ideally with synthetic augmentation or scan-degradation augmentation, gives large gains. Rare classes (marginalia, signatures) stay weak.

### Cited Findings
- **DocLayout-YOLO v2** (arXiv 2610.28171, submitted 20 Oct 2026): adds MeshLayout-1M synthetic pretraining and a Page-Axis Layout Attention (PALA) module. It reports mAP50:95 of D4LA 72.4, M6Doc 75.5, HJDataset 96.0 and PRIMA-LAD 73.1. Code is on the opendatalab/DocLayout-YOLO `release-v2` branch. The abstract does not mention scanned, warped or historical evaluation. — [arXiv 2610.28171](https://arxiv.org/abs/2610.28171)
- **PP-DocLayout** (Mar 2025, 23 classes), mAP@0.5, latency on T4 GPU / CPU:

  | Variant | Base | mAP@0.5 | GPU | CPU | Params |
  |---|---|---|---|---|---|
  | L | RT-DETR-L | 90.4 | 13.39 ms | 759.76 ms | 30.94M |
  | M | PicoDet | 75.2 | 12.73 ms | 59.82 ms | 5.65M |
  | S | PicoDet | 70.9 | 8.11 ms | 14.49 ms | 1.21M |

  — [arXiv 2503.17213](https://arxiv.org/html/2503.17213v1)
- **Layout-only F1 on OmniDocBench:** PP-DocLayoutV3 96.03, MinerU2.5 95.90, DocLayout-YOLO 94.10. — [arXiv 2604.02692](https://arxiv.org/pdf/2604.02692)
- **Speed comparison:** PP-DocLayoutV2 has 53M parameters at 110.9 FPS, against 20M at 107.4 FPS for DocLayout-YOLO. — [RT-DocLayout arXiv 2606.23344](https://arxiv.org/pdf/2606.23344)
- **Docling heron** (Sep 2025): heron-101 (RT-DETRv2 with ResNet-101) reaches 78% mAP on "canonical" DocLayNet, a 23.9% improvement over Docling's previous layout model. It runs at about 0.028 s per image on an A100 (egret-m about 0.024 s). Training used about 150K documents. The licence is Apache-2.0 (HF docling-project/docling-layout-heron). The authors caution that mAP may not be the best metric for document layout analysis. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720v1), [HF](https://huggingface.co/docling-project/docling-layout-heron/tree/main)
- **YOLO fine-tuned on DocLayNet:** a community YOLO11s trained on DocLayNet (11 classes) scores mAP50-95 0.649 / mAP50 0.824 on the DocLayNet test set. — [HF NeelContractor/doclaynet-yolo11s](https://huggingface.co/NeelContractor/doclaynet-yolo11s)
  - YOLO26 document-layout checkpoints also exist. — [HF Armaggheddon/yolo26-document-layout](https://huggingface.co/Armaggheddon/yolo26-document-layout)
- **Historical Armenian newspapers (2026)** — [arXiv 2607.00596](https://arxiv.org/html/2607.00596v1):
  - The dataset is only 66 annotated scans (1913-2009), split 80/10/10 by title, and augmented to 500 images with synthetic pages. The synthetic pages were made by image-to-image translation from PageXML masks, with scan-degradation transforms. Evaluation used 20 images from unseen titles. There are 11 classes.
  - Out-of-domain mAP50:

    | Model | mAP50 |
    |---|---|
    | YOLOv11x | 0.739 |
    | YOLOv11x + synthetic data | 0.798 |
    | DocLayout-YOLO | 0.787 |
    | DocLayout-YOLO + synthetic data | 0.847 |

  - In the best model, Paragraph scores 0.961 and Title 0.931, while Marginalia scores only 0.232.
  - Annotation was done in the Calfa Vision tool.
- **19th-century English newspapers:** DocLayout-YOLO "can struggle" on dense, text-heavy archival newsprint. The authors could not fine-tune because they lacked training data. — [arXiv 2502.14901](https://arxiv.org/pdf/2502.14901)
- **LADaS (historical French):** a 1280 px input was best for YOLO. Merging sub-collections into one generic training set generally beat fine-tuning from pretrained weights. — [arXiv 2411.10068](https://arxiv.org/abs/2411.10068)
- **18th-century Russian books:** a YOLOv8 layout model fine-tuned on 495 pages was used for the OCR pipeline. This shows that a few hundred pages is enough for a working Cyrillic historical-print detector. — [arXiv 2510.06743](https://arxiv.org/html/2510.06743v1)
- **D4LA:** the only standard benchmark that explicitly includes noisy, skewed or blurry real scans. There, DocLayout-YOLO v1 scores 70.3 and v2 72.4. — [arXiv 2410.12628](https://arxiv.org/html/2410.12628v1), [arXiv 2610.28171](https://arxiv.org/abs/2610.28171)

### Inferences
- **How many labelled pages:** the evidence points to about 50-100 pages for a usable start (the Armenian study used 66, with synthetic augmentation), and about 300-500 pages for a solid single-collection model (the Russian 18th-century study used 495). Classes that appear on less than about 1% of pages need targeted oversampling.
- **Preprocessing:** deskew and dewarp before detection, because the training sets contain little warping. Train at imgsz 1024-1280 rather than 640, since book pages have small headers, page numbers and footnotes (consistent with the LADaS 1280 result).
- **Augmentations for DjVu bitonal scans:** binarization, JPEG/DjVu artefacts, blur, small rotations (±3°), and perspective or curvature distortion.
- **Labelling tools:** Label Studio and CVAT both export YOLO and COCO bounding boxes and are commonly used for this. Pre-annotating with DocLayout-YOLO or PP-DocLayout and then correcting the boxes cuts labelling time. This is general practitioner knowledge; I did not verify it against the tools' documentation in this session.

### Gaps
- I found no published study that directly measures layout-detector accuracy against skew angle or page curvature.
- I found no published learning curve (mAP against number of fine-tuning pages) for historical books.
- I did not retrieve GitHub issues on scanned-document performance for DocLayout-YOLO or PP-DocLayout.
- I did not verify the Label Studio and CVAT YOLO-export docs.

## 4. Apple Silicon deployment (CoreML, ONNX Runtime CoreML EP, MPS) and latency

### Takeaway
For a YOLO-size layout model on an M-series Mac, Ultralytics CoreML export at FP16 or INT8 running on the Neural Engine gives about 2-6 ms of inference per image for a nano model (and about 8-14 ms for small or medium) at 640 px on an M4. That is about 4-10x faster than PyTorch on CPU or MPS. ONNX Runtime with the CoreML EP is the portable alternative. DocLayout-YOLO is built on Ultralytics/YOLOv10, so CoreML export is plausible, but I did not confirm it.

### Cited Findings
- **Ultralytics CoreML export** — [Ultralytics docs](https://docs.ultralytics.com/integrations/coreml):
  - Arguments: `format="coreml"`; `imgsz` (fixed); `quantize=16` (FP16) or `8`/`"w8a16"`, which replace the deprecated `half` and `int8`; `nms=True` embeds NMS (export with `conf=0.001` to keep mAP); `nms=False` needs an NMS-free head (YOLOv10/YOLO26); `dynamic=True` cannot be combined with `nms=True`. Predict and validate run on macOS only.
  - Ultralytics plans to deprecate CoreML export in favour of "Core AI" (`format="coreai"`).
  - Install `ultralytics[export-coreml]`, and use Python 3.13 or older, because there is no coremltools for Python 3.14.
  - **M4 benchmarks** (COCO, 640 px, inference stage only, ms per image):

    | Model | PyTorch | CoreML FP32 | CoreML FP16 | CoreML INT8 |
    |---|---|---|---|---|
    | YOLO26n | 25.6 | 21.0 | 6.0 | 6.0 |
    | YOLO26s | 60.0 | 50.0 | 7.9 | 7.6 |
    | YOLO26m | 137.2 | 127.6 | 14.3 | 11.3 |
    | YOLO26l | 191.2 | 187.7 | 17.2 | 13.5 |
    | YOLO26x | 341.1 | 334.2 | 28.6 | 24.3 |

    Quantization changes mAP by 0.0-0.2.
  - **YOLO26n FP16 by compute unit** (coremltools): CPU_ONLY 9.6 ms, CPU_AND_NE 1.8 ms, ALL 2.0 ms, CPU_AND_GPU 7.7 ms.
  - `device="mps"` only moves pre- and post-processing to the GPU, and made inference slower (about 8 ms against 6 ms). Leave `device` unset for CoreML.
- **ONNX Runtime CoreML EP** — [ONNX Runtime docs](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html):
  - Options: `ModelFormat` (`MLProgram` needs macOS 12+, default `NeuralNetwork`), `MLComputeUnits` (`CPUOnly` / `CPUAndNeuralEngine` / `CPUAndGPU` / `ALL`), `RequireStaticInputShapes`, `EnableOnSubgraphs`, `ModelCacheDirectory`, and `ProfileComputePlan=1`, which logs where each op runs.
  - Many ops have constraints (for example, Resize, Slice and Pad need constant parameters, and MatMul has restrictions). Choosing the ANE "does not guarantee the entire model" runs there.
- **YOLOv11n via ONNX Runtime CoreML on an M1:** median latency 7-8 ms at 256x256. CoreML needs a warm-up run. — [nativeORT vignette](https://cran.rstudio.com/web/packages/nativeORT/vignettes/BenchmarkPerformance.Rmd)
- **YOLO11n on a MacBook Air M3 (384x640, PyTorch):** 25.8 ms inference on CPU and 9.2 ms on MPS. MPS made pre- and post-processing slower. — [yolo hexdocs M3 benchmark](https://yolo.hexdocs.pm/0.2.0/macbook_air_m3.html)

### Inferences
- A DocLayout-YOLO-size model (about 20M parameters, YOLOv10m-class) at 1024 px on an M-series Mac should take roughly 15-40 ms with CoreML FP16, by scaling the YOLO26m number of 14.3 ms at 640 px by about 2.5x for the pixel count. This is an estimate, not a measurement. Detection will not be the bottleneck next to DjVu decoding, dewarping and OCR.
- RT-DETR models (PP-DocLayout-L, Docling heron) can use `dynamic` only in limited ways and may partly fall back to CPU under the CoreML EP. PyTorch MPS or the ONNX Runtime CPU provider are the safer paths for them. Check with `ProfileComputePlan`.

### Gaps
- I found no measured latency for DocLayout-YOLO, PP-DocLayout or Docling heron on Apple Silicon.
- I did not confirm whether DocLayout-YOLO's custom modules (G2L_CRM, PALA in v2) export cleanly to CoreML.
- The M4 numbers come from Ultralytics' own docs (listed as macOS 27.2). I found no independent replication.

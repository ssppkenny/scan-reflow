# Open-source document-parsing toolkits and their internal layout models (as of 2026-12-20)

## Which layout model does each toolkit use, can it be used standalone, how accurate and fast is it, and what is the license?

### Takeaway
The strongest standalone, permissively licensed (Apache-2.0) layout detectors inside toolkits are Docling's **heron / egret** family (RT-DETRv2 / D-FINE, with Apple M3 MPS timings published) and PaddleOCR's **PP-DocLayout** family (PP-DocLayout_plus-L → PP-DocLayoutV3 → PP-DocLayoutV4, which also predict reading order, and in V4 quadrilaterals plus page-geometry rectification). MinerU has dropped DocLayout-YOLO (AGPLv3) as of v3.0.0 (2026-03-29), and Surya is now a single 689M VLM whose weights carry a revenue-capped OpenRAIL-M license.

### Cited Findings

**Docling (IBM / docling-project)**
- Code license is MIT. Each model has its own license. Output formats are Markdown, HTML, WebVTT, DocLang, DocTags and lossless JSON. "Reading order" is listed among its PDF-understanding features. "Extensive OCR support for scanned PDFs and images" is also listed. Version 2.70.0 dropped Python 3.9 — [Docling GitHub](https://github.com/docling-project/docling)
- The default layout model is `docling-layout-heron`: RT-DETRv2, 42.9M params, 17 classes (Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title, Document Index, Code, Checkbox-Selected/Unselected, Form, Key-Value Region). It is Apache-2.0 and can be used standalone through HF Transformers `RTDetrV2ForObjectDetection`, with a 0.6 score threshold in the example. It had about 1.68M downloads last month — [HF model card](https://huggingface.co/docling-project/docling-layout-heron)
- From the paper "Advanced Layout Analysis Models for Docling" (Livathinos et al., arXiv 2509.11720): it was trained on about 150k open and proprietary documents. heron-101 gets the best mAP (78%) and runs at 28 ms/image on an A100. The new models are 20.6–23.9% mAP better than the old Docling baseline — [arXiv abstract](https://arxiv.org/abs/2509.11720)
- Exact table (COCO mAP@50:95 with no post-processing; runtime in seconds per image; CPU = AMD EPYC 7763 with 4 threads at batch 32; A100 at batch 200; Apple M3 Max MPS at batch 50) — [arXiv HTML](https://arxiv.org/html/2509.11720):

| Model | Arch | Params | DocLayNet | DocLayNet-v2 | DocLayNet-canonical | CPU s/img | A100 s/img | M3 Max MPS s/img |
|---|---|---|---|---|---|---|---|---|
| heron | RT-DETRv2-r50vd | 42.9M | 0.699 | 0.751 | 0.776 | 0.643 | 0.031 | 0.044 |
| heron-101 | RT-DETRv2-r101vd | 76.7M | 0.696 | 0.758 | 0.780 | 0.988 | 0.028 | 0.062 |
| egret-m | D-FINE-m | 19.5M | 0.686 | 0.725 | 0.765 | 0.334 | 0.024 | 0.033 |
| egret-l | D-FINE-l | 31.2M | 0.672 | 0.724 | 0.747 | 0.472 | 0.026 | 0.040 |
| egret-x | D-FINE-x | 62.7M | 0.671 | 0.727 | 0.753 | 0.808 | 0.031 | 0.094 |
| old docling | RT-DETRv1-r50vd | 42.9M | 0.505 | 0.667 | 0.541 | 0.603 | 0.028 | 0.072 |

- **granite-docling-258M** is an end-to-end VLM, Apache-2.0, with an MLX build (`ibm-granite/granite-docling-258M-mlx`). It outputs DocTags with location tokens. Layout MAP is 0.27 (SmolDocling: 0.23), F1 0.86. English is primary. Japanese, Arabic and Chinese are experimental. Cyrillic is not mentioned — [HF card](https://huggingface.co/ibm-granite/granite-docling-258M)
- Docling's docs have examples for Tesseract (with automatic OCR language detection) and RapidOCR as OCR engines — [Docling docs sidebar](https://docling-project.github.io/docling/usage/supported_formats/)

**MinerU (opendatalab)**
- Current major version is 4.x (4.4 is the newest release section). It has quality tiers flash, basic, standard and advanced, and engines ONNX, PyTorch, llama.cpp, vLLM/lmdeploy/mlx. Apple Silicon GPU acceleration is supported (MPS for the PyTorch tiers, MLX in the `full` extra). Hardware: `basic` ONNX needs about 0.8 GB of downloads and 2 GB RAM and runs on CPU. `standard`/`advanced` with ONNX + llama.cpp needs about 2 GB and 8 GB RAM and runs on CPU. The PyTorch + vLLM/mlx variant needs 16 GB RAM, GPU or MPS, and 8 GB+ VRAM. Python 3.11–3.14. License is the "MinerU Open Source License (Apache 2.0 with additional conditions)" — [MinerU GitHub](https://github.com/opendatalab/MinerU)
- Layout-model history from the changelog: 0.9.0 (2024-10-31) added `doclayout_yolo`. 1.1.0 (2025-01-22) moved to `doclayout_yolo(2501)`. 1.3.0 removed layoutlmv3. **3.0.0 (2026-03-29) "completely removed the use of two AGPLv3 models (doclayoutyolo and mfd_yolov8)"** and also the CC-BY-NC-SA `layoutreader` reading-order model. 3.1.0 (2026-04-18) moved from AGPLv3 to the MinerU Open Source License. 4.4.0 mentions resizing changes in the "Torch and ONNX backends of PP-DocLayoutV2", which implies PP-DocLayoutV2 is now used — [MinerU changelog](https://opendatalab.github.io/MinerU/reference/changelog)
- OCR in the pipeline: 2.1.0 (2025-07-05) added PP-OCRv5 multilingual recognition for 37 languages including Russian. 2.6.2 (2025-10-24) moved Cyrillic to ppocr-v5. 3.4 (2026-06-18) moved to PP-OCRv6. 2.6.3 (2025-10-31) added `vlm-mlx-engine` (MLX for MinerU2.5, a stated 100–200% speedup over vlm-transformers). 4.4.6 runs PP-OCRv6 text detection on MPS — [MinerU changelog](https://opendatalab.github.io/MinerU/reference/changelog)
- **MinerU2.5** is a 1.2B VLM. It works in two stages: layout analysis on a downsampled image, then recognition of native-resolution crops — [arXiv 2509.22186](https://arxiv.org/abs/2509.22186). The HF model card's license tag is AGPL-3.0. Languages are Chinese and English. It runs at 2.12 fps on one A100 with vllm-async. Real5-OmniDocBench "Overall" is 85.61 — [HF card](https://huggingface.co/opendatalab/MinerU2.5-2509-1.2B)

**Surya / Marker (datalab-to)**
- Surya 2.5 is a **single 689M-parameter VLM** for layout, OCR and tables. Its layout score on OmniParseBench is 95.7 (Surya 2: 94.5). It runs at 4.5 pages/s on an H100 at 192 DPI (6.2 at 96 DPI). It runs on CPU and Apple Silicon through llama.cpp (`brew install llama.cpp`) or MLX, but no speed figures are published for these. On NVIDIA it uses vLLM in Docker. Weights are about 1.4 GB. It claims 90+ languages (74.9% on an internal set of 91 languages) but does not name Russian explicitly. Output has 4-point polygons plus bboxes, and blocks carry a `reading_order` / `position` field. **License: code Apache-2.0, weights modified OpenRAIL-M**, free for research, personal use and startups under $5M in funding or revenue, and "not for use that competes with the Datalab API" — [Surya GitHub](https://github.com/datalab-to/surya)

**PaddleOCR 3.x (PP-StructureV3 / PaddleOCR-VL)**
- PP-DocLayout_plus-L: RT-DETR-L, 20 classes, 83.2 mAP@0.5 on an in-house set of about 1,000 images. Trained on Chinese and English papers, PPT, magazines, contracts, **books**, exams, ancient books and reports. Apache-2.0. Standalone use is `from paddleocr import LayoutDetection; LayoutDetection(model_name="PP-DocLayout_plus-L")` — [HF card](https://huggingface.co/PaddlePaddle/PP-DocLayout_plus-L)
- PP-DocLayoutV3 has 25 categories and takes 23.77 ms on an A100, with a 126 MB model. It outputs boxes, instance-segmentation contours (`polygon_points`) and reading `order`. PP-DocLayoutV4 outputs quadrilaterals (`quad`), reading order and `warp_params` for deformation — [PaddleX layout docs](https://paddlepaddle.github.io/PaddleX/3.8/en/module_usage/tutorials/ocr_modules/layout_analysis.html)
- PP-DocLayoutV3 (in PaddleOCR-VL-1.5) moved to instance segmentation, with reading-order prediction inside the Transformer decoder — [arXiv 2601.21957](https://arxiv.org/html/2601.21957); [HF PP-DocLayoutV3](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3)
- PaddleOCR-VL-1.8 (arXiv 2612.04209, 2026-12-02) uses the 0.9B recognizer plus PP-DocLayoutV4, which "predicts quadrilateral boxes, estimates page geometry for rectification and orders elements". It scores 97.44 on OmniDocBench v1.6, 94.67 on Real5-OmniDocBench, 91.18 on Wild-OmniDocBench and 91.02 on MDPBench (17 languages), and runs at 4.34 pages/s on an A100 — [arXiv 2612.04209](https://arxiv.org/abs/2612.04209)
- PaddleOCR-VL is Apache-2.0 and supports 109 languages, **explicitly including Russian (Cyrillic)**. It claims SOTA reading order on OmniDocBench v1.0 and v1.5. The transformers example falls back to CPU — [HF PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL)

**Unstructured**
- The `hi_res` strategy takes `hi_res_model_name` = `yolox` or `detectron2_onnx`. detectron2_onnx is described as the fastest hi_res model, and `yolox_quantized` as faster than YOLOX — [Unstructured models docs](https://unstructured.readthedocs.io/en/latest/best_practices/models.html); [docs.unstructured.io](https://docs.unstructured.io/open-source/concepts/models.md)
- The Detectron2 wrapper in unstructured-inference uses faster_rcnn_R_50_FPN_3x pretrained on DocLayNet. The package is Apache-2.0 — [unstructured-inference PyPI](https://pypi.org/project/unstructured-inference)
- The `unstructuredio/yolo_x_layout` weights have no license on the model card. A user asked for one in an open discussion — [HF discussion](https://huggingface.co/unstructuredio/yolo_x_layout/discussions/1)

**LayoutParser (legacy)**
- The model zoo is Detectron2-based: PubLayNet mask_rcnn_X_101_32x8d_FPN_3x scores 88.98 mAP (recommended; other PubLayNet models were trained only on the validation split). PrimaLayout mask_rcnn_R_50 scores 69.35. TableBank scores 89.78 / 91.26 and MFD 79.68. HJDataset and NewspaperNavigator have no mAP listed. Label sets: PubLayNet {Text, Title, List, Table, Figure}; PrimaLayout {TextRegion, ImageRegion, TableRegion, MathsRegion, SeparatorRegion, OtherRegion} — [LayoutParser model zoo](https://layout-parser.readthedocs.io/en/latest/notes/modelzoo.html)

**Kraken / eScriptorium**
- Apache-2.0. It offers "fully trainable layout analysis, reading order, and character recognition". Outputs are ALTO, PageXML, abbyyXML and hOCR, with a public model repository (HTRMoPo on Zenodo) — [kraken.re](https://kraken.re/main/index.html)

### Inferences
- For a CUDA-free Mac, Docling heron/egret is the best documented: egret-m takes about 33 ms/page and heron about 44 ms/page on M3 Max MPS. An M5 Pro is likely in the same range. Layout is essentially free compared with OCR.
- DocLayout-YOLO's AGPLv3 status was serious enough that MinerU removed it. The YOLO-family (Ultralytics) license is a real concern for any non-AGPL project.
- PP-DocLayoutV4's `warp_params` and quad outputs overlap directly with the user's deskew and dewarp requirement, but I found no standalone accuracy number for it.
- Surya's weights license is fine for personal use but restricts commercial use above $5M.

### Gaps
- Docling's default OCR engine list (EasyOCR, ocrmac and others) and its Russian support could not be confirmed this session.
- No CPU or MPS timings were found for PP-DocLayout, Surya, MinerU2.5 or PaddleOCR-VL. Whether PaddlePaddle can use MPS was not verified.
- MinerU's exact current pipeline layout model (presumably PP-DocLayoutV2) is only implied by the changelog.
- Kraken: details of the blla baseline segmenter, MPS support and Cyrillic models were not retrieved, because the doc pages returned 404.
- Tesseract page segmentation (PSM modes, OSD rotation detection) was not researched with sources this session.
- No independent OmniDocBench layout-only mAP table comparing these detectors was retrieved.

## Which toolkit best fits a local Python pipeline for scanned (incl. Russian DjVu) book pages on an M5 Pro, 48 GB, without CUDA?

### Takeaway
Docling (heron or egret layout on MPS, MIT/Apache) or a standalone heron/egret detector plus a Cyrillic-capable OCR is the easiest fit. MinerU 4.x (PP-OCRv5/v6 Cyrillic, MPS/MLX, now non-AGPL) and PaddleOCR-VL (explicit Russian support, Apache-2.0) are the strongest all-in-one alternatives. PP-DocLayoutV4 is the one detector that also outputs rectification parameters.

### Cited Findings
- Docling publishes Apple MPS timings and Apache-2.0 heron weights, which can be used standalone via HF Transformers — [arXiv HTML](https://arxiv.org/html/2509.11720); [HF heron](https://huggingface.co/docling-project/docling-layout-heron)
- MinerU supports Apple Silicon MPS and MLX, has CPU-only ONNX tiers, and has Russian/Cyrillic OCR via PP-OCRv5 and later — [MinerU GitHub](https://github.com/opendatalab/MinerU); [changelog](https://opendatalab.github.io/MinerU/reference/changelog)
- PaddleOCR-VL lists Russian (Cyrillic) among its 109 languages — [HF PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL)
- Surya runs on Apple Silicon through llama.cpp or MLX. Its weights license is revenue-capped — [Surya GitHub](https://github.com/datalab-to/surya)
- granite-docling has an MLX build but does not list Cyrillic — [HF card](https://huggingface.co/ibm-granite/granite-docling-258M)

### Inferences
- Easy installs without CUDA: Docling (pip, PyTorch MPS), MinerU 4.x (ONNX or MPS tiers), Surya (pip plus brew llama.cpp), and standalone heron via transformers. Unstructured hi_res needs detectron2/onnx extras. LayoutParser needs Detectron2, which is painful on macOS and unmaintained in practice.
- DjVu input has to be rasterized first (for example with `ddjvu`), since none of these toolkits mentions DjVu input.

### Gaps
- No benchmark specifically on Russian scanned books was found for any toolkit.

## What do they return: boxes, polygons, reading order?

### Takeaway
Most return axis-aligned boxes with class labels. PP-DocLayoutV3 adds polygons and reading order, and V4 adds quads, order and warp params. Surya returns 4-point polygons with reading_order. Kraken returns baseline/line-oriented ALTO and PageXML.

### Cited Findings
- Docling heron returns labeled bboxes with scores, and the Docling pipeline adds reading order and exports JSON/DocTags — [HF heron](https://huggingface.co/docling-project/docling-layout-heron); [Docling GitHub](https://github.com/docling-project/docling)
- PP-DocLayoutV3 returns bbox + `polygon_points` + `order`. PP-DocLayoutV4 returns `quad` + order + `warp_params` — [PaddleX docs](https://paddlepaddle.github.io/PaddleX/3.8/en/module_usage/tutorials/ocr_modules/layout_analysis.html)
- Surya returns polygons, bboxes and `reading_order` — [Surya GitHub](https://github.com/datalab-to/surya)
- MinerU removed the CC-BY-NC-SA layoutreader reading-order model in 3.0.0 — [changelog](https://opendatalab.github.io/MinerU/reference/changelog)
- granite-docling returns DocTags with `<loc_*>` tokens — [HF card](https://huggingface.co/ibm-granite/granite-docling-258M)
- Kraken outputs ALTO, PageXML, abbyyXML and hOCR, including reading order — [kraken.re](https://kraken.re/main/index.html)
- LayoutParser returns Detectron2 boxes (and masks for Mask R-CNN models) — [model zoo](https://layout-parser.readthedocs.io/en/latest/notes/modelzoo.html)

### Inferences
- Unstructured returns typed elements built on detector boxes. Reading order there is heuristic (not verified).

### Gaps
- Unstructured's and Tesseract's output and reading-order details were not verified with sources.

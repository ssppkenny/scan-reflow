# Standalone layout-detection models (YOLO and DETR families) for document pages, as of 2026-12-20

Scope: detectors that take a page image and return bounding boxes with region classes. VLM parsers are out of scope, except where a detector is used as their layout stage.

**Metric warning, read first.** Results are reported in incompatible ways. Some papers give COCO mAP@0.5:0.95 and others mAP@0.5. They use different DocLayNet versions (original, "canonical", v2), different class sets (10, 11, 17, 20, 23 or 25 classes), and Paddle reports only on its own in-house test sets. Do not compare numbers across rows unless the metric, dataset and class set all match.

## Q1. Model-by-model facts: architecture, size, data, classes, accuracy, speed, license, how to run

### Takeaway
There are four families worth considering:
1. **DocLayout-YOLO**: v1 (YOLOv10-based, 2024) and a new v2 (YOLOv12-based, Oct 2026). AGPL-3.0.
2. **Ultralytics-YOLO DocLayNet fine-tunes**, up to YOLO26. Mostly AGPL-3.0, with some MIT or Apache community cards. Note that Ultralytics says trained models inherit AGPL.
3. **PaddlePaddle PP-DocLayout** V1, plus-L, V2 and V3, all RT-DETR or PicoDet based. Apache-2.0.
4. **Docling's** heron (RT-DETRv2) and egret (D-FINE). Apache-2.0.

### Cited Findings

#### A. DocLayout-YOLO v1 (opendatalab, YOLOv10-based, DocSynth-300K pretraining)
- **Hugging Face checkpoints:**
  - `juliozhao/DocLayout-YOLO-DocStructBench` (file `doclayout_yolo_docstructbench_imgsz1024.pt`; the general-purpose model)
  - `juliozhao/DocLayout-YOLO-D4LA-from_scratch`
  - `juliozhao/DocLayout-YOLO-D4LA-Docsynth300K_pretrained`
  - `juliozhao/DocLayout-YOLO-DocLayNet-from_scratch`
  - `juliozhao/DocLayout-YOLO-DocLayNet-Docsynth300K_pretrained`
  - `juliozhao/DocLayout-YOLO-DocSynth300K-pretrain` (pretraining weights only)

  Source: [GitHub README](https://github.com/opendatalab/DocLayout-YOLO)
- **Accuracy from the README.** D4LA at imgsz 1600: AP50 81.7 / mAP 69.8 from scratch, and **82.4 / 70.3** with DocSynth300K pretraining. DocLayNet at imgsz 1120: 93.0 / 77.7 from scratch, and **93.4 / 79.7** pretrained. — [GitHub README](https://github.com/opendatalab/DocLayout-YOLO)
- **Architecture and speed.** The backbone is YOLOv10-M with the GL-CRM bottleneck ("v10m++"). It runs at **85.5 FPS on a single A100**, while plain YOLOv10 runs at 144.9 FPS. The paper reports no parameter count. — [arXiv 2410.12628](https://arxiv.org/html/2410.12628)
- **Baselines in the paper (mAP / AP50).**

  | Model | D4LA | DocLayNet |
  |---|---|---|
  | YOLO-v10 | 68.6 / 80.7 | 76.2 / 93.0 |
  | DINO-4scale R50 | 64.7 / 76.9 | 77.7 / 93.5 |
  | LayoutLMv3-B | 60.0 / 72.6 | 75.4 / 92.1 |
  | DiT-Cascade-L | 68.2 / 80.1 | 72.6 / 84.9 |

  Source: [arXiv 2410.12628](https://arxiv.org/html/2410.12628)
- **DocStructBench results (mAP / AP50):** Academic 81.8 / 95.8, Textbook **73.7 / 90.3**, Market Analysis 69.4 / 79.4, Financial 90.1 / 95.9. The paper warns that its FPS figures come from different frameworks and are not strictly comparable. — [arXiv 2410.12628](https://arxiv.org/html/2410.12628)
- **DocStructBench classes (10):** Title, Plain Text, Abandon (headers, footers, page numbers and other discarded text), Figure, Figure Caption, Table, Table Caption, Table Footnote, Isolate Formula, Formula Caption. — [arXiv 2410.12628](https://arxiv.org/html/2410.12628)
- **How to run.** Install with `pip install doclayout-yolo`, then:
  ```python
  from doclayout_yolo import YOLOv10
  model = YOLOv10.from_pretrained("juliozhao/DocLayout-YOLO-DocStructBench")
  model.predict(img, imgsz=1024, conf=0.2, device=...)
  ```
  For batching you have to edit `batch_size` in `doclayout_yolo/engine/model.py`. **License: AGPL-3.0.** The README news ends in Oct 2024. — [GitHub README](https://github.com/opendatalab/DocLayout-YOLO)

#### A2. DocLayout-YOLO v2 (new, 20 Oct 2026). Supersedes v1.
- **Paper:** arXiv 2610.28171, "DocLayout-YOLO: Axis-Attentive Document Layout Detector with Mesh-Guided Synthetic Pretraining" (Zhao, Kang, Liang, Wang, He; Shanghai AI Lab). — [arXiv 2610.28171](https://arxiv.org/html/2610.28171v1)
- **Architecture.** It is built on **YOLOv12**. A new attention module, PALA (Page-Axis Layout Attention, with FlashAttention), replaces Area Attention. It is pretrained on synthetic data. — [arXiv 2610.28171](https://arxiv.org/html/2610.28171v1)
- **Source conflicts to flag:**
  - The pretraining corpus is called "MeshLayout-1M" in the paper but "DocSynth1M" in the README.
  - The M model has 19.7M parameters in the paper but 23.7M in the README.
- **Sizes and latency** (TensorRT FP16, H200, batch 1):

  | Size | Params | Latency |
  |---|---|---|
  | n | 2.2M | 1.5 ms |
  | s | 8.8M | 2.0 ms |
  | m | 23.7M (README) | 2.8 ms |
  | l | 26.5M | 4.7 ms |
  | x | 59.4M | 6.9 ms |

  At 1600 px the X model costs 1161.1 GFLOPs. — [release-v2 README](https://github.com/opendatalab/DocLayout-YOLO/tree/release-v2), [arXiv 2610.28171](https://arxiv.org/html/2610.28171v1)
- **mAP50:95 at 1600 px** (D4LA / M6Doc / HJDataset / PRIMA-LAD):

  | Size | D4LA | M6Doc | HJDataset | PRIMA-LAD |
  |---|---|---|---|---|
  | n | 67.2 | 66.2 | 93.6 | 67.7 |
  | s | 70.6 | 71.1 | 94.8 | 70.3 |
  | m | 70.7 | 73.3 | 95.3 | 71.3 |
  | l | 72.4 | 75.1 | 95.7 | 73.4 |
  | x | **72.4** | **75.5** | **96.0** | 73.1 |

  The X-size baselines are YOLOv12-X at 70.8 / 74.0 / 94.0 / 67.0 and **YOLO26-X at 70.8 / 71.3 / 95.7 / 65.8**. YOLO26-X has a latency of 6.6 ms. — [arXiv 2610.28171](https://arxiv.org/html/2610.28171v1), [release-v2 README](https://github.com/opendatalab/DocLayout-YOLO/tree/release-v2)
- **Checkpoints** are in the Hugging Face repo `juliozhao/DocLayout-YOLO`:
  - `DocLayout-YOLO-pretrain-{N..X}.pt`
  - `downstream/<D4LA|M6Doc|HJDataset|PRIMA-LAD>/<size>_DocLayout-YOLO.pt`
  - `universal/DocLayout-YOLO-universal.pt`, a general model with "22 fine-grained layout categories" that the README does not list

  The v2 models run through plain **ultralytics**: `YOLO("DocLayout-YOLO-universal.pt").predict(img, imgsz=1024, conf=0.25, iou=0.5)`. flash-attn is optional. **License: AGPL-3.0.** — [release-v2 README](https://github.com/opendatalab/DocLayout-YOLO/tree/release-v2)
- The v2 paper reports no DocLayNet numbers. — [arXiv 2610.28171](https://arxiv.org/html/2610.28171v1)

#### B. Ultralytics YOLO26 and YOLOv8–v12 DocLayNet fine-tunes
- **YOLO26 base models (Ultralytics).** The detection head is DFL-free and can run without NMS (`nms=False`). Training uses the MuSGD optimizer and STAL. The models export to ONNX, CoreML, TensorRT, OpenVINO and LiteRT. **License: AGPL-3.0 or the Ultralytics Enterprise License, and the docs say models trained on your data are AGPL-3.0 by default.** The paper is arXiv 2606.03748. — [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)

  | Model | Params | COCO mAP50-95 | CPU ONNX (EPYC 9655, 8 cores) | TensorRT FP16 (RTX PRO 6000) |
  |---|---|---|---|---|
  | YOLO26n | 2.4M | 40.9 | 5.49 ms | 0.447 ms |
  | YOLO26s | 9.5M | 48.6 | 15.83 ms | |
  | YOLO26m | 20.4M | 53.1 | 47.82 ms | |
  | YOLO26l | 24.8M | 55.0 | 59.54 ms | |
  | YOLO26x | 55.7M | 57.5 | 125.82 ms | 1.859 ms |

  Source: [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)
- **hantian/yolo-doclaynet** (GitHub: FreeOCR-AI/yolo-doclaynet). Trained on DocLayNet (dataset `hantian/doclaynet-for-yolo`) with the 11 DocLayNet classes. It reports DocLayNet **mAP50-95** ("All") for each size:

  | Family | n | s | m | l | x |
  |---|---|---|---|---|---|
  | YOLO26 | **0.774** | 0.803 | 0.810 | **0.820** | 0.819 |
  | YOLOv12 | 0.756 | 0.782 | 0.788 | 0.792 | 0.794 |
  | YOLOv11 | 0.735 | 0.767 | 0.781 | 0.793 | 0.794 |
  | YOLOv10 (n/s/m/b/l/x) | 0.730 | 0.762 | 0.780 | b 0.784, l 0.790 | 0.793 |
  | YOLOv8 | 0.718 | 0.752 | 0.775 | 0.783 | 0.787 |

  YOLO26 was added on 2026-03-10. **License: AGPL-3.0.** The "x" models are behind a donation link, and no speed figures are given. Run it with `from ultralytics import YOLO; YOLO(path)(img)`. — [FreeOCR-AI/yolo-doclaynet](https://github.com/FreeOCR-AI/yolo-doclaynet), [HF hantian/yolo-doclaynet](https://huggingface.co/hantian/yolo-doclaynet)
- **Armaggheddon/yolo26-document-layout.** YOLO26 n, s and m (`yolo26n_doc_layout.pt` and siblings), trained on DocLayNet v1.2 at **1280×1280**. The author says 640 px "caused a significant drop" for footnotes and captions. It uses the 11 DocLayNet classes, and the card recommends nano. The metrics appear only as charts, so there are no exact numbers. The card is **MIT**, but see the AGPL inheritance note under Q3. — [HF card](https://huggingface.co/Armaggheddon/yolo26-document-layout)
- **ONNX exports of that model** (medium about 82 MB, nano about 10 MB) are in `superchaintech/sc-layout-models`. — [HF](https://huggingface.co/superchaintech/sc-layout-models)
- **Armaggheddon/yolo11-document-layout:** YOLO11 n, s and m trained on DocLayNet with 11 classes. — [HF](https://huggingface.co/Armaggheddon/yolo11-document-layout)
- **Khoadev886/DocLayout-YOLO26m.** Fine-tuned on a class-balanced DocLayNet-v1.1 subset of 28k pages, at 1024 px. On 3,000 validation pages it reports mAP@50 88.1% and mAP@50-95 73.3%. Per-class mAP@50 is lowest for Footnote and Title (77.7% each). It ships FP32 ONNX (82 MB) and INT8 ONNX (21 MB). The card says Apache-2.0. This is a community result on a validation subset. — [HF](https://huggingface.co/Khoadev886/DocLayout-YOLO26m)
- **Other community repos found** (not verified in detail):
  - `malaysia-ai/YOLOv8X-DocLayNet-Full-1024-42`
  - `omoured/YOLOv10-Document-Layout-Analysis`
  - `Oblix/yolov10b-doclaynet_ONNX_document-layout-analysis`

  Source: [search results](https://huggingface.co/malaysia-ai/YOLOv8X-DocLayNet-Full-1024-42)

#### C. PaddlePaddle PP-DocLayout family (RT-DETR / PicoDet). Apache-2.0.
- **PP-DocLayout V1 paper** (arXiv 2503.17213). Training used 30k images (from Baidu image search plus DocLayNet and PubLayNet) and 500 evaluation images, with 23 classes. The L model was distilled from GOT-OCR2.0's Vary-VIT-B. **No numeric comparison with DocLayout-YOLO**, because the label sets differ. — [arXiv 2503.17213](https://arxiv.org/html/2503.17213)

  | Model | Params | mAP@0.5 (in-house set) | T4 GPU | Xeon 6271C CPU |
  |---|---|---|---|---|
  | L (RT-DETR-L, PP-HGNetV2-B4) | 30.94M | 90.4% | 13.39 ms | 759.76 ms |
  | M (PicoDet-L) | 5.65M | 75.2% | 12.73 ms | 59.82 ms |
  | S (PicoDet-S) | 1.21M | 70.9% | 8.11 ms | 14.49 ms |

  Source: [arXiv 2503.17213](https://arxiv.org/html/2503.17213)
- **PaddleOCR 3.x docs table** (mAP@0.5 on in-house sets; T4 and Xeon 6271C, normal / high-performance mode):

  | Model | mAP@0.5 | Classes | Size | GPU (ms) | CPU (ms) |
  |---|---|---|---|---|---|
  | PP-DocLayout_plus-L (RT-DETR-L) | 83.2 | 20 | 126 MB | 53.03 / 17.23 | 634.62 / 378.32 |
  | PP-DocLayout-L | 90.4 | 23 | 123.8 MB | | |
  | PP-DocLayout-M | 75.2 | 23 | 22.6 MB | | |
  | PP-DocLayout-S | 70.9 | 23 | 4.8 MB | | 18.53 / 6.29 |
  | PP-DocBlockLayout | 95.9 | 1 (block) | | | |
  | PicoDet_layout_1x (PubLayNet) | 97.8 | 5 | | | |
  | RT-DETR-H_layout_17cls | 98.3 | 17 | 470 MB | | |

  The plus-L classes are: title, text, page number, abstract, table, references, footnote, header, footer, algorithm, formula, formula number, image, seal, figure/table title, chart, aside text. The 23-class V1 set adds table of contents, figure caption, table caption, header image and footer image.

  Usage: `from paddleocr import LayoutDetection; LayoutDetection(model_name="PP-DocLayout_plus-L").predict(img, layout_nms=True)`. You can pass `engine="transformers"` or `engine="onnxruntime"`. Weights download from Hugging Face by default. — [PaddleOCR layout_detection docs](https://www.paddleocr.ai/latest/en/version3.x/module_usage/layout_detection.html)
- **PP-DocLayoutV2** (2025-10-16). The detector is RT-DETR-L (from plus-L), followed by a 6-layer pointer network that predicts **reading order**. It has 25 classes, mAP@0.5 **81.4%** on an in-house set of 1,000 images, and a 203.8 MB file. It is available in HF Transformers as `PaddlePaddle/PP-DocLayoutV2_safetensors`. — [PaddleOCR layout_analysis docs](https://www.paddleocr.ai/v3.7.0/en/version3.x/module_usage/layout_analysis.html), [Transformers docs](https://huggingface.co/docs/transformers/main/model_doc/pp_doclayout_v2)
- **PP-DocLayoutV3**, also called RT-DocLayout (arXiv 2606.23344, Jun 2026, ECCV 2026). A single RT-DETR-based query decoder does classification, boxes, masks ("multi-point" boxes, useful for skewed or warped regions) and reading order in one pass. It has **33M params, 132.1 FPS** on an A100 at batch 32, and 25 classes:

  > Paragraph Title, Image, Text, Number, Abstract, Content, Figure Title, Display Formula, Table, Reference, Doc Title, Footnote, Header, Algorithm, Footer, Seal, Chart, Formula Number, Aside Text, Reference Content, Header Image, Footer Image, Inline Formula, Vertical Text, Vision Footnote

  The paper reports **no detection mAP**, only downstream OmniDocBench parsing scores (with the PaddleOCR-VL-1.5 recognizer):

  | Layout stage | OmniDocBench v1.5 | Real5-OmniDocBench | Params | FPS |
  |---|---|---|---|---|
  | RT-DocLayout (V3) | **94.50** | **92.05** | 33M | 132.1 |
  | PP-DocLayoutV2 | 93.56 | 85.83 | 53M | 110.9 |
  | DocLayout-YOLO | 87.29 | 74.07 | 20M | 107.4 |

  Source: [arXiv 2606.23344](https://arxiv.org/html/2606.23344)
- **V3 weights and runtime.** **Apache-2.0** at `PaddlePaddle/PP-DocLayoutV3`, with `PaddlePaddle/PP-DocLayoutV3_safetensors` for Transformers. It is the layout module of PaddleOCR-VL 1.5/1.6, GLM-OCR and Xiaomi-OCR-0. Run it with `LayoutDetection(model_name="PP-DocLayoutV3")`. — [HF card](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3)
- **End-to-end speed by engine** (A100 / Xeon 6248):

  | Model | onnxruntime | paddle_static | transformers |
  |---|---|---|---|
  | V3 | 58.80 ms | 72.33 ms | 78.97 ms |
  | V2 | 25.82 ms | 42.93 ms | 69.30 ms |

  Source: [PaddleOCR layout_analysis docs](https://www.paddleocr.ai/v3.7.0/en/version3.x/module_usage/layout_analysis.html)

#### D. Docling layout models (IBM / docling-project). Apache-2.0.
- **Repo IDs** (from Docling source):
  - `docling-project/docling-layout-old` (DOCLING_LAYOUT_V2; deprecated, and Docling silently substitutes heron)
  - `docling-project/docling-layout-heron` (the default)
  - `docling-project/docling-layout-heron-101`
  - `docling-project/docling-layout-egret-medium`
  - `docling-project/docling-layout-egret-large`
  - `docling-project/docling-layout-egret-xlarge`

  Source: [layout_model_specs.py](https://raw.githubusercontent.com/docling-project/docling/main/docling/datamodel/layout_model_specs.py)
- **heron:** RT-DETRv2 with a ResNet-50vd backbone, **42.9M params**, Apache-2.0, 17 classes:

  > Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title, Document Index, Code, Checkbox-Selected, Checkbox-Unselected, Form, Key-Value Region

  Run it with transformers `RTDetrV2ForObjectDetection` and `RTDetrImageProcessor`, then `post_process_object_detection(threshold=0.6)`. — [HF card](https://huggingface.co/docling-project/docling-layout-heron)
- **Results from arXiv 2509.11720.** mAP50:95 is given as raw DocLayNet / canonical DocLayNet / DocLayNet-v2, and latency per image as A100 (batch 200) / EPYC 7763 (4 threads) / **Apple M3 Max MPS**:

  | Model | Params | Raw | Canonical | v2 | A100 | EPYC CPU | M3 Max MPS |
  |---|---|---|---|---|---|---|---|
  | heron | 42.9M | 0.699 | 0.776 | 0.751 | 0.031 s | 0.643 s | **0.044 s** |
  | heron-101 (R101vd) | 76.7M | 0.696 | **0.780** | 0.758 | 0.028 s | 0.988 s | 0.062 s |
  | egret-m (D-FINE-m, HGNetV2) | 19.5M | 0.686 | 0.765 | 0.725 | 0.024 s | **0.334 s** | **0.033 s** |
  | egret-l | 31.2M | 0.672 | 0.747 | 0.724 | | 0.472 s | 0.040 s |
  | egret-x | 62.7M | 0.671 | 0.753 | 0.727 | | 0.808 s | 0.094 s |
  | old-docling (RT-DETRv1) | 42.9M | 0.505 | 0.541 | 0.667 | | 0.603 s | 0.072 s |

  The paper notes that the original DocLayNet annotations do not match the canonical classes. — [arXiv 2509.11720](https://arxiv.org/html/2509.11720v1)
- The egret-large preprocessor resizes to 640×640. Its card says it was "trained from scratch on a mix of document datasets". — [HF egret-large](https://huggingface.co/docling-project/docling-layout-egret-large/blob/main/preprocessor_config.json)

#### E. Leaderboards and other SOTA claims
- **SOTA2 leaderboard** (third party, unverified), DocLayNet mAP@0.5:0.95: PromptDLA (DiT) 78.7 (2026.03), SwinDocSegmenter 76.9, DiT 76.4. These rows do not include the YOLO26 or DocLayout-YOLO numbers above. — [SOTA2](https://www.sota2.com/research/sota/document-layout-analysis-on-doclaynet-map-at-0-5-0-95)
- **D²RO** (arXiv 2612.03383, Dec 2026) compares reading order (Read-Order edit distance, lower is better): PP-DocLayoutV2 0.097, MinerU2.5 0.093, DocLayout-YOLO 0.349. — [D²RO](https://arxiv.org/pdf/2612.03383)

### Inferences
- **Highest DocLayNet mAP50-95 among standalone detectors:** hantian YOLO26-l at 0.820 and YOLO26-m at 0.810. These are above DocLayout-YOLO v1 (79.7) and Docling heron-101 (0.780 canonical). The evaluation pipelines differ, though, and hantian's split and protocol are not independently verified.
- **Most accurate on D4LA and M6Doc:** DocLayout-YOLO v2-X, at 72.4 and 75.5.
- **Strongest for full-page parsing with reading order:** PP-DocLayoutV3, by downstream OmniDocBench score.
- **Fastest:**
  - On GPU: YOLO26n (0.45 ms TensorRT on COCO) and DocLayout-YOLO v2-N (1.5 ms on H200).
  - On CPU: YOLO26n ONNX (5.5 ms at 640 px on COCO; document inputs at 1024–1280 px will be about 3–4× slower) and PP-DocLayout-S (6–18 ms).
  - On Apple MPS (the only measured data): egret-m at 33 ms per page.

### Gaps
- There are no detection mAP numbers for PP-DocLayoutV3 on public detection benchmarks. Paddle reports V1 and V2 mAP only on in-house sets.
- There is no DocLayNet result for DocLayout-YOLO v2, and its universal model's 22-class list is unpublished in the README.
- I found no exact figures for Armaggheddon YOLO26 (charts only) and no per-model speed for the hantian checkpoints.
- I found no dedicated public DEIM- or D-FINE-based layout fine-tunes beyond Docling egret.
- I did not verify the keremberke YOLOv8 layout repos.

## Q2. Licensing: permissive vs AGPL

### Takeaway
- **Permissive (Apache-2.0):** all PaddlePaddle PP-DocLayout models and all Docling heron and egret models, for both code and weights. They run on transformers, PaddleOCR or onnxruntime with no Ultralytics dependency.
- **AGPL-3.0:** DocLayout-YOLO v1 and v2, and hantian/yolo-doclaynet. Any Ultralytics-trained model is AGPL by default per Ultralytics.

### Cited Findings
- **DocLayout-YOLO code: AGPL-3.0** (v1 and the v2 branch). — [GitHub](https://github.com/opendatalab/DocLayout-YOLO), [release-v2](https://github.com/opendatalab/DocLayout-YOLO/tree/release-v2)
- **Ultralytics** says code and models are under "AGPL-3.0 and an Ultralytics Enterprise License", and that models you train on your own dataset are AGPL-3.0 by default. — [Ultralytics docs](https://docs.ultralytics.com/models/yolo26/)
- **hantian/yolo-doclaynet: AGPL-3.0.** — [GitHub](https://github.com/FreeOCR-AI/yolo-doclaynet)
- **Community YOLO26 cards that claim permissive licenses:** Armaggheddon is MIT ([HF](https://huggingface.co/Armaggheddon/yolo26-document-layout)) and Khoadev886 is Apache-2.0 ([HF](https://huggingface.co/Khoadev886/DocLayout-YOLO26m)).
- **PP-DocLayoutV3: Apache-2.0.** — [HF](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3)
- **Docling heron: Apache-2.0.** The paper says all checkpoints are under a "permissive license". — [HF](https://huggingface.co/docling-project/docling-layout-heron), [arXiv 2509.11720](https://arxiv.org/html/2509.11720v1)

### Inferences
- Running an Ultralytics-based model at inference time still needs the AGPL `ultralytics` or `doclayout_yolo` package. AGPL obliges you to release your source if you distribute the software or offer it over a network. For purely local or personal use this does not matter in practice.
- The MIT and Apache claims on community YOLO26 cards conflict with Ultralytics' position that trained models are AGPL. Treat them as legally uncertain.
- One possible workaround is to export to ONNX and run with onnxruntime. Ultralytics' AGPL position may still apply to the weights.

### Gaps
- There is no legal ruling on whether exported weights inherit AGPL. This is the vendor's position only.

## Q3. Class sets for book pages, and runtime on Apple Silicon (ONNX, CoreML, MPS)

### Takeaway
- **DocLayNet's 11 classes** cover book pages well: Text, Title, Section-header, Picture, Caption, Footnote, Formula, Table, List-item, Page-header, Page-footer. They have no separate page-number class; page numbers fall under Page-header or Page-footer. This set is used by the hantian, Armaggheddon and Khoadev YOLO models and by Docling heron (whose 17 classes are a superset).
- **Separate page-number and footnote classes:** the Paddle sets (20, 23 or 25 classes). These also add "Number" and "Formula Number", plus reading order in V2 and V3.
- **DocStructBench (DocLayout-YOLO v1):** "Abandon" lumps headers, footers and page numbers together, which is fine if you just discard them. Its Textbook subset is the closest to book pages (73.7 mAP).

### Cited Findings
- **DocLayNet 11 classes:** Text, Picture, Caption, Section-header, Footnote, Formula, Table, List-item, Page-header, Page-footer, Title. — [HF hantian](https://huggingface.co/hantian/yolo-doclaynet)
- **Docling heron's 17 classes** are listed in section D above. — [HF heron](https://huggingface.co/docling-project/docling-layout-heron)
- **PP-DocLayoutV3's 25 classes** include Number (page number), Footnote, Header, Footer, Display/Inline Formula, Formula Number, Vertical Text and Aside Text. — [arXiv 2606.23344](https://arxiv.org/html/2606.23344)
- **PP-DocLayout_plus-L's 20 classes** include "page number". — [PaddleOCR docs](https://www.paddleocr.ai/latest/en/version3.x/module_usage/layout_detection.html)
- **Resolution matters for small classes.** Training YOLO26 at 1280 px instead of 640 px matters for footnotes and captions. — [Armaggheddon](https://huggingface.co/Armaggheddon/yolo26-document-layout)
- **Footnote and Title are the weakest classes** in the Khoadev YOLO26m model (77.7% mAP@50 each). — [Khoadev886](https://huggingface.co/Khoadev886/DocLayout-YOLO26m)

#### Export and Apple Silicon support

| Model family | ONNX | CoreML | Apple MPS |
|---|---|---|---|
| Ultralytics YOLO26 (and the YOLO-based layout models) | Yes ([docs](https://docs.ultralytics.com/models/yolo26/)) | Yes ([docs](https://docs.ultralytics.com/models/yolo26/)) | Not mentioned on the YOLO26 page |
| Docling heron / egret | Not found | Not found | **Measured on M3 Max:** 33–94 ms per page ([arXiv 2509.11720](https://arxiv.org/html/2509.11720v1)) |
| PaddleOCR (PP-DocLayout) | `engine="onnxruntime"` built in; self-trained models need export first ([docs](https://www.paddleocr.ai/v3.7.0/en/version3.x/module_usage/layout_analysis.html)) | Not found | Not found |
| Community YOLO26 repos | Ready-made ONNX, including INT8 ([Khoadev886](https://huggingface.co/Khoadev886/DocLayout-YOLO26m), [superchaintech](https://huggingface.co/superchaintech/sc-layout-models)) | | |

### Inferences
- **Pick for a local Mac book-page pipeline with a permissive license:** Docling egret-medium (fastest measured on MPS, 0.765 canonical DocLayNet mAP) or heron (0.776). Both run through HF transformers.
- **Pick for maximum DocLayNet accuracy with small size:** an Ultralytics YOLO26 DocLayNet fine-tune (n or s at 1024–1280 px), accepting AGPL. Export it to CoreML or ONNX.
- **Pick when you need a page-number class and reading order:** PP-DocLayoutV2 or V3. V3's multi-point boxes may also help on skewed or warped pages, which is relevant to the rotation and deformation problem.
- Ultralytics generally accepts `device="mps"`. The YOLO26 page I read does not confirm this, so it is unverified here.

### Gaps
- There is no published CoreML conversion or MPS benchmark for PP-DocLayout or DocLayout-YOLO v2.
- DocLayout-YOLO v2 needs flash-attn for the PALA speedups. FlashAttention is CUDA-only, so Mac behaviour (the fallback path) is unverified.
- No benchmark is specific to book or novel pages. DocStructBench Textbook is the nearest proxy.

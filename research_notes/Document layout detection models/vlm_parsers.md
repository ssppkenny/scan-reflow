# VLM and end-to-end document parsers with layout output (state as of 2026-12-20)

Scope: vision-language and end-to-end document parsing models that emit region boxes, categories and reading order. This file covers parameter count, layout output, OmniDocBench scores, speed, license, HF repo, Apple Silicon (48 GB M5 Pro) feasibility and Cyrillic support.

Note on benchmark versions: the OmniDocBench GitHub leaderboard now shows an end-to-end table labelled **v1.6_full**. A 2026/04/30 note says v1.6 was updated to v1.7, but the table header still reads v1.6_full. Scores from model papers on v1.5 or v1.0 cannot be compared directly with v1.6 numbers. Overall = ((1 - TextEdit) x 100 + TableTEDS + FormulaCDM) / 3, so **Overall is a recognition score, not a layout score**. The only layout-specific signal in the end-to-end table is Read Order Edit.

## Which VLMs are best at layout specifically (as opposed to text recognition)?

### Takeaway
The models that lead OmniDocBench are almost all **two-stage**: a dedicated layout stage (a detector, or a VLM pass on a thumbnail) followed by crop recognition. For layout specifically, the strongest documented options are:
- PaddleOCR-VL-1.8. Its layout stage is PP-DocLayoutV4, a non-autoregressive detector that outputs categories, quadrilateral boxes, reading order and page deformation.
- MinerU2.5. Its Stage-I VLM layout pass has a reported full-page F1 of 95.9 on OmniDocBench, against 94.1 for DocLayout-YOLO.
- dots.ocr. It is the best single-pass VLM that emits bbox, category and reading-order JSON, with F1 0.845 at IoU 0.50:0.95.

Generic VLMs such as Qwen3-VL do noticeably worse when asked for layout and content at once. No public, apples-to-apples layout-mAP leaderboard of VLMs was found.

### Cited Findings

**OmniDocBench v1.6_full end-to-end leaderboard (GitHub, latest entries 2026/12/17)** — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)

| Model | Params | Overall | TextEdit | FormulaCDM | TableTEDS | ReadOrderEdit |
|---|---|---|---|---|---|---|
| Uzhi-OCR Luma 3.1 | 0.85B | 97.52 | 0.0231 | 98.81 | 96.07 | 0.1074 |
| Lingee-OCR | 1.3B | 97.49 | 0.0251 | 98.30 | 96.69 | 0.1195 |
| PaddleOCR-VL-1.8 | 0.9B | 97.43 | 0.0259 | 98.25 | 96.63 | 0.1129 |
| Ki-OCR | 1.3B | 97.27 | 0.0241 | 97.59 | 96.64 | 0.1203 |
| Sangfor-OCR | 1.2B | 97.12 | 0.0288 | 98.59 | 95.65 | 0.1174 |
| Youtu-Parsing-Omni | 5B | 97.11 | 0.026 | 96.84 | 97.13 | 0.11 |
| OXR-1.0 | 1.3B | 97.03 | 0.0244 | 96.93 | 96.61 | 0.1216 |
| TeleOCR | 1.2B | 96.91 | 0.0267 | 96.59 | 96.82 | 0.1184 |
| OvisOCR3 | 0.8B | 96.69 | 0.0258 | 97.66 | 94.99 | 0.1133 |
| MiniCPM-OCR 1.0 | 1.3B | 96.44 | 0.0316 | 98.08 | 94.40 | 0.1269 |
| PaddleOCR-VL-1.6 | 0.9B | 96.34 | 0.0326 | 97.53 | 94.76 | 0.1278 |
| MinerU2.5-Pro | 1.2B | 95.75 | 0.036 | 97.45 | 93.42 | 0.120 |
| GLM-OCR | 0.9B | 95.22 | 0.044 | 97.18 | 92.83 | 0.133 |
| PaddleOCR-VL-1.5 | 0.9B | 94.93 | 0.038 | 96.89 | 91.67 | 0.130 |
| PaddleOCR-VL | 0.9B | 94.18 | 0.040 | 95.91 | 90.65 | 0.135 |
| Qianfan-OCR | 4B | 93.90 | 0.04 | 95.08 | 90.53 | 0.13 |
| MinerU-2.5 | 1.2B | 93.04 | 0.045 | 95.77 | 87.88 | 0.130 |
| Gemini 3 Pro | - | 92.91 | 0.064 | 95.99 | 89.15 | 0.165 |
| MonkeyOCR V2 | - | 91.80 | 0.0636 | 93.50 | 88.26 | 0.1337 |
| dots.ocr | 3B | 90.77 | 0.048 | 89.95 | 87.18 | 0.138 |
| OpenDoc-0.1B | 0.1B | 90.67 | 0.049 | 93.02 | 83.88 | 0.140 |
| DeepSeek-OCR 2 | 3B | 90.25 | 0.050 | 91.84 | 83.89 | 0.144 |
| HunyuanOCR | 1B | 89.95 | 0.088 | 87.68 | 91.01 | 0.171 |
| Qwen3-VL-235B | 235B | 89.78 | 0.063 | 92.55 | 83.07 | 0.166 |
| Dolphin-v2 | 3B | 89.50 | 0.069 | 91.01 | 84.40 | 0.150 |
| MonkeyOCR-pro-3B | 3B | 88.57 | 0.074 | 88.74 | 84.35 | 0.189 |
| Dolphin-1.5 | 0.3B | 86.52 | 0.094 | 87.49 | 81.43 | 0.167 |
| MinerU-Pipeline | - | 86.47 | 0.055 | 83.07 | 81.88 | 0.153 |
| olmOCR | 7B | 85.74 | 0.139 | 88.10 | 83.00 | 0.216 |
| Nanonets-OCR-s | 3B | 83.61 | 0.108 | 81.46 | 80.18 | 0.213 |
| Marker | - | 78.44 | 0.157 | 85.24 | 65.77 | 0.243 |

- Read Order Edit, the most layout-relevant column, is best for Youtu-Parsing-Omni (0.11), Uzhi-OCR Luma 3.1 (0.1074), PaddleOCR-VL-1.8 (0.1129) and OvisOCR3 (0.1133). It is clearly worse for generalist or end-to-end models such as Qwen3-VL-235B (0.166), olmOCR (0.216) and Nanonets-OCR-s (0.213). — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)
- The OmniDocBench **layout-detection** table (v1.0 layout subset, mAP) lists only classic detectors. DocLayout-YOLO (v10m, 19.6M params) leads with 47.38 average mAP and 43.71 on Book pages. The others are SwinDocSegmenter 35.89, LayoutLMv3 28.84, GraphKD 27.10, DiT-L 26.90 and DOCX-Chain 21.27. No VLM appears in that table. — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)

**PaddleOCR-VL family (Baidu)**
- PaddleOCR-VL (0.9B) has a NaViT-style dynamic-resolution encoder and an ERNIE-4.5-0.3B LM. It is Apache-2.0 and supports 109 languages, including Russian (Cyrillic). — [HF PaddlePaddle/PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL)
- Its layout stage is PP-DocLayoutV2: an RT-DETR-based detector for localization and classification, plus a 6-layer pointer network that predicts reading order through an N x N pairwise matrix. The authors chose a separate layout model because end-to-end VLMs risk "unstable layout analysis and hallucinations" on multi-column and mixed text-graphic pages. — [arXiv 2510.14528](https://arxiv.org/html/2510.14528)
- On OmniDocBench v1.5 it scores 92.86 overall against 90.67 for MinerU2.5. Reading-order edit is 0.043 against 0.044. — [arXiv 2510.14528](https://arxiv.org/html/2510.14528)
- On its in-house set, the Cyrillic OCR edit distance is 0.109, against 0.220 for Qwen2.5-VL-72B and 0.832 for MinerU2.5. — [arXiv 2510.14528](https://arxiv.org/html/2510.14528)
- PaddleOCR-VL-1.5 claims 94.5% on OmniDocBench v1.5. — [arXiv 2601.21957](https://arxiv.org/html/2601.21957)
- PaddleOCR-VL-1.6 (1.0B safetensors, Apache-2.0) scores 96.33 on v1.6. On Real5-OmniDocBench it scores 93.19 overall, with 92.48 on the Warping subset. — [HF PaddlePaddle/PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6), [arXiv 2606.03264](https://arxiv.org/abs/2606.03264)
- **PaddleOCR-VL-1.8** (HF `PaddlePaddle/PaddleOCR-VL-1.8`, technical report December 2026) replaces the layout stage with **PP-DocLayoutV4**. That model predicts "element categories, quadrilateral boundaries, and reading order in a single forward pass" (reading order via the D²RO method). A deformation head estimates page **rotation, shear and perspective**, with optional rectification of crops before recognition (`use_layout_deform=True`, default False). It scores 97.44 overall on v1.6_full with reading-order edit 0.1131. — [PaddleOCR-VL-1.8 docs](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.8.html), [news summary](https://letsdatascience.com/news/paddleocr-vl-18-adds-layout-model-and-minority-script-suppor-19460440)

**MinerU2.5 (OpenDataLab, 1.2B)**
- The architecture is a 675M NaViT encoder (from Qwen2-VL) plus a 0.5B Qwen2 decoder. Stage I takes a fixed 1036x1036 thumbnail and predicts layout elements, **rotation** and reading order. Stage II recognizes the crops at native resolution. — [arXiv 2509.22186](https://arxiv.org/html/2509.22186)
- Layout full-page F1 (PageIoU, zero-shot, 5 coarse classes) — [arXiv 2509.22186](https://arxiv.org/html/2509.22186):
  - OmniDocBench: MinerU2.5 95.9, PP-StructureV3 94.6, DocLayout-YOLO 94.1
  - D4LA: MinerU2.5 90.2, PP-StructureV3 86.0
  - DocLayNet: MinerU2.5 94.6, PP-StructureV3 93.0
- It scores 90.67 overall on OmniDocBench (latest version at the time, i.e. v1.5), with reading-order edit 0.044. Training data is balanced Chinese-English only. — [arXiv 2509.22186](https://arxiv.org/html/2509.22186)
- MinerU2.5-Pro scores 95.75 on v1.6_full. — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)

**dots.ocr (rednote-hilab)**
- It has a 1.7B LLM; the card shows 3B total, which likely includes the vision encoder. License is MIT. It emits a single JSON in reading order with `[x1,y1,x2,y2]` boxes and 11 categories: Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title. A detection-only prompt mode is available. — [HF rednote-hilab/dots.ocr](https://huggingface.co/rednote-hilab/dots.ocr)
- Layout detection F1 is 0.845 at IoU 0.50:0.95 and 0.930 at IoU 0.50. It is evaluated on a 100-language in-house benchmark; Russian is not evaluated separately. — [HF rednote-hilab/dots.ocr](https://huggingface.co/rednote-hilab/dots.ocr)
- The card lists these limitations: failures at a very high character-to-pixel ratio (it recommends 200 DPI and at most about 11.29 MP), endless repetition on runs of "..." or "_", and that it is "not yet optimized for high-throughput processing of large PDF volumes". — [HF rednote-hilab/dots.ocr](https://huggingface.co/rednote-hilab/dots.ocr)

**Dolphin-v2 (ByteDance)**
- It is built on Qwen2.5-VL-3B (the card lists 4B params). Stage 1 classifies the page as digital or photographed and generates layout elements in reading order, across 21 categories. Stage 2 parses elements in parallel with type-specific prompts. It scores 89.45 on OmniDocBench v1.5 and supports Chinese and English. The license tag is "custom". — [HF ByteDance/Dolphin-v2](https://huggingface.co/ByteDance/Dolphin-v2)

**MonkeyOCR (Yuliang-Liu)**
- It uses a Structure-Recognition-Relation paradigm. The original 3B model uses DocLayout-YOLO for structure detection. It outputs a middle JSON with block coordinates, type, content and relations, plus a layout PDF. — [GitHub MonkeyOCR](https://github.com/Yuliang-Liu/MonkeyOCR)
- The v1 weights are for **academic or non-commercial use only**. v1 supports English and Chinese only; multilingual text is explicitly unsupported. MonkeyOCRv2 (0.7B, July 2026) is Apache-2.0 and covers 17 languages. — [GitHub MonkeyOCR](https://github.com/Yuliang-Liu/MonkeyOCR)

**DeepSeek-OCR (3B, MIT)**
- It has a `<|grounding|>` prompt mode and resolution presets Tiny 512, Small 640, Base 1024, Large 1280 and Gundam (1024 + 640 crops). It scores 73.99 on Real5-OmniDocBench, with 67.2 on the Warping subset, and 75.7 on olmOCR-bench. — [HF deepseek-ai/DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR)
- DeepSeek-OCR 2 (3B) scores 90.25 on v1.6_full. — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)

**Granite-Docling-258M / SmolDocling (IBM / HF)**
- Granite-Docling-258M is based on Idefics3, with a siglip2-base-512 encoder and a Granite 165M LM. It outputs DocTags with `<loc_N>` box tokens. Apache-2.0. — [HF ibm-granite/granite-docling-258M](https://huggingface.co/ibm-granite/granite-docling-258M)
- Its scores, against SmolDocling-256M-preview, are:

  | Metric | Granite-Docling-258M | SmolDocling-256M-preview |
  |---|---|---|
  | Layout mAP | **0.27** | 0.23 |
  | Full-page OCR edit | 0.45 | 0.48 |
  | Table TEDS | 0.97 | 0.82 |

  — [HF ibm-granite/granite-docling-258M](https://huggingface.co/ibm-granite/granite-docling-258M)
- English is primary; Japanese, Arabic and Chinese are experimental; Cyrillic is not mentioned. Granite Docling V2 (2B and 500M) is the successor line. — [HF ibm-granite/granite-docling-258M](https://huggingface.co/ibm-granite/granite-docling-258M)

**Chandra (datalab)**
- The card lists 9B params, with Qwen3-VL tags. It outputs markdown, HTML or JSON with "detailed layout information". It scores 83.1 on olmOCR-bench and supports 40+ languages. License is OpenRAIL. The successor is `datalab-to/chandra-ocr-2`. No OmniDocBench figure is given. — [HF datalab-to/chandra](https://huggingface.co/datalab-to/chandra)

**Generic VLMs (Qwen3-VL)**
- A benchmark paper reports that Qwen3-VL "performs significantly worse" when asked for parsed content and layout annotations in one prompt. The authors ran separate content and layout (JSON bbox) pipelines. — [ParseBench, arXiv 2604.08538](https://arxiv.org/pdf/2604.08538) (via search summary, not fully read)
- Qwen3-VL-235B scores 89.78 overall and 0.166 reading-order edit on v1.6_full, behind the 0.9B specialists. — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)

**olmOCR and Nanonets-OCR-s**
- Both sit near the bottom of v1.6_full for reading order: olmOCR (7B) at 85.74 overall and 0.216 read-order edit, Nanonets-OCR-s (3B) at 83.61 and 0.213. — [OmniDocBench GitHub](https://github.com/opendatalab/OmniDocBench)

### Inferences
- For a "layout boxes + categories + reading order" use case, the Overall score is a weak proxy. The architecture matters more:
  - Detector-first pipelines (PaddleOCR-VL with PP-DocLayoutV2/V3/V4, MonkeyOCR with DocLayout-YOLO) give deterministic boxes.
  - MinerU2.5's Stage I is a VLM that emits boxes on a 1036px thumbnail.
  - dots.ocr is a single-pass VLM.
- PP-DocLayoutV4 is the only component found that jointly outputs quadrilateral boxes, reading order **and page rotation/shear/perspective**. That matches the user's book-page needs (rotation and deformation) directly. It needs to be checked whether it can be run standalone, outside the PaddleX pipeline.
- MinerU2.5's Stage I also predicts rotation. That is useful, but it covers coarse rotation only, not dewarping.
- olmOCR, Nanonets-OCR-s, Chandra, GOT-OCR2 and Nougat are mainly text/markdown recognizers. For box output they are weaker or unsuitable.

### Gaps
- No public table compares VLM layout mAP (dots.ocr, MinerU2.5, PaddleOCR-VL, Qwen3-VL) with DocLayout-YOLO under one protocol. Infinity-Parser2 (arXiv 2607.07836) reportedly has an OmniDocBench layout-subset mIoU table, but the PDF was too large to fetch.
- The parameter count and category list of PP-DocLayoutV4 are not stated in the docs page I read. Its license is also not stated there; the earlier PaddleOCR-VL releases are Apache-2.0.
- I did not verify these from primary sources in this pass, so they should not be treated as sourced:
  - GOT-OCR2 (about 580M; produces plain or formatted text, with box-prompted OCR and no layout categories)
  - Nougat (about 350M, arXiv papers only, English/Latin)
  - Florence-2 (0.23B/0.77B, MIT; has `<OD>` and `<OCR_WITH_REGION>` tasks but no document-layout categories without fine-tuning)
  - SmolDocling layout details beyond the comparison above
  - Qwen2.5-VL/Qwen3-VL grounding box precision numbers
- The OmniDocBench leaderboard does not show v1.5 or v1.0 end-to-end tables anymore. The v1.5 numbers above come from each model's own paper or card.

## Are they practical compared with a fast detector for batch-processing whole books locally (48 GB M5 Pro)?

### Takeaway
Use a detector for layout and boxes; use a VLM only for recognition, or as a fallback. The 0.9–1.2B parsers run at about 1–4 pages/s on an **A100** with vLLM or FastDeploy. On Apple Silicon (mlx-vlm or llama.cpp) they will be considerably slower; no published M-series throughput was found. A 20M-param detector such as DocLayout-YOLO or PP-DocLayout runs layout in milliseconds per page.

Of the layout-capable parsers, PaddleOCR-VL, DeepSeek-OCR/OCR-2, dots.ocr (and dots.mocr), GLM-OCR and Granite-Docling have MLX or mlx-vlm paths. MinerU2.5, Dolphin, MonkeyOCR and Chandra have none documented. Several have GGUF builds.

### Cited Findings
- Throughput on a single A100, OmniDocBench v1.0, end-to-end — [arXiv 2510.14528](https://arxiv.org/html/2510.14528):

  | Model | Backend | Pages/s | Tokens/s |
  |---|---|---|---|
  | dots.ocr | vLLM | 0.35 | 533 |
  | MinerU2.5 | vLLM | 1.06 | 1648 |
  | PaddleOCR-VL | FastDeploy | 1.62 | 2486 |

- MinerU2.5 self-reports 2.12 pages/s on an A100 80G, 1.70 on an RTX 4090 48G and 4.47 on an H200 (vLLM). — [arXiv 2509.22186](https://arxiv.org/html/2509.22186)
- PaddleOCR-VL-1.8 reaches 3.22, 3.87 and 4.34 pages/s on one A100 80GB at concurrency 16, 100 and 160 (1,651 pre-rendered pages; rendering and warm-up excluded). — [PaddleOCR-VL-1.8 docs](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.8.html)
- MonkeyOCR-pro-1.2B runs at about 1.19–1.44 pages/s on a 4090 and 0.62–0.68 on a 3090. MonkeyOCR-pro-3B runs at about 0.97 on a 4090 and 0.49 on a 3090. No Apple or MPS support is mentioned. — [GitHub MonkeyOCR](https://github.com/Yuliang-Liu/MonkeyOCR)
- mlx-vlm has model-specific docs for DeepSeek-OCR, DeepSeek-OCR-2, DOTS-OCR, DOTS-MOCR, PaddleOCR-VL, GLM-OCR and Granite Docling V2, and lists Qwen2.5-VL. In the portion read, it does not mention MinerU, Florence-2, GOT-OCR, SmolDocling, Chandra, olmOCR, Nanonets or Dolphin; the page was truncated. — [mlx-vlm GitHub](https://github.com/Blaizzy/mlx-vlm)
- mlx-community publishes PaddleOCR-VL in 4-bit, 5-bit and 6-bit and PaddleOCR-VL-1.5 in 6-bit and bf16. These were converted with mlx-vlm 0.3.10. — [mlx-community/PaddleOCR-VL-1.5-6bit](https://huggingface.co/mlx-community/PaddleOCR-VL-1.5-6bit), [mlx-community/PaddleOCR-VL-4bit](https://huggingface.co/mlx-community/PaddleOCR-VL-4bit)
- A community issue lists `mlx-community/DeepSeek-OCR-8bit` as an MLX weight. — [goodmai/basalt issue #400](https://github.com/goodmai/basalt/issues/400)
- Granite-Docling has an official MLX build (`ibm-granite/granite-docling-258M-mlx`) and a Docling `GRANITEDOCLING_MLX` option. — [HF ibm-granite/granite-docling-258M](https://huggingface.co/ibm-granite/granite-docling-258M)
- The PaddleOCR-VL-1.6 card says "For macOS users, please use Docker" for the official Paddle pipeline. Quantized variants (32) usable in llama.cpp, Ollama and LM Studio are linked. — [HF PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6)
- The PaddleOCR docs navigation lists an "Apple Silicon" tutorial; I did not read its content. — [PaddleOCR-VL-1.8 docs](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.8.html)
- The dots.ocr, Dolphin-v2 and Chandra cards list GGUF quantizations for llama.cpp, Ollama and LM Studio, plus vLLM and SGLang. None mentions MLX. — [HF dots.ocr](https://huggingface.co/rednote-hilab/dots.ocr), [HF Dolphin-v2](https://huggingface.co/ByteDance/Dolphin-v2), [HF chandra](https://huggingface.co/datalab-to/chandra)

### Inferences
- A 300-page book at an assumed 0.3–1 page/s on an M5 Pro would take about 5–17 minutes per book for a 0.9B VLM. That throughput range is an assumption, not measured; the A100 figures are 1.6–4.3 pages/s with heavy batching, which MLX does not match. The 3B models (dots.ocr, DeepSeek-OCR, Dolphin-v2) would be several times slower. A YOLO-class detector would do the layout for the whole book in seconds.
- Memory is not a constraint. All the models listed except Chandra (9B) and Qwen3-VL-235B fit easily in 48 GB at bf16.
- Recommended hybrid: run the detector (or PP-DocLayoutV3/V4) for boxes, rotation and reading order, then send crops to PaddleOCR-VL-1.x via mlx-vlm for Cyrillic text. That uses the VLM only where recognition is needed.

### Gaps
- I found no measured pages/s for any of these models on Apple M-series chips.
- It is unknown whether mlx-vlm's PaddleOCR-VL port includes the PP-DocLayout layout stage. It probably covers only the 0.9B recognizer, which would mean layout must be run separately (Paddle or ONNX).
- The MLX status of MinerU2.5 and Dolphin was not confirmed. Neither appears in the part of the mlx-vlm README I read.
- A January 2026 community note said mlx-vlm did not support dots.ocr. The current mlx-vlm README lists DOTS-OCR, so support has apparently been added since. — [note4yaoo](https://github.com/uptonking/note4yaoo/blob/main/lib-ai-app-community-model-vlm-ocr.md), [mlx-vlm](https://github.com/Blaizzy/mlx-vlm)

## What are the trade-offs in hallucination, speed and box precision?

### Takeaway
- **Detectors:** deterministic boxes and no hallucination. The trade-off is fixed category sets and weaker coverage of unusual pages: OmniDocBench mAP is about 47 even for the best, DocLayout-YOLO.
- **VLM layout:** in-context reasoning about categories and reading order, and better zero-shot F1 (MinerU2.5 95.9 vs 94.1). The costs are autoregressive latency, quantized coordinate tokens, and failure modes such as repetition loops, dropped regions and invented content on dense or multi-column pages.
- **Two-stage designs** contain the hallucination problem by constraining recognition to crops. That is why they dominate the leaderboard.

### Cited Findings
- The PaddleOCR-VL authors say end-to-end approaches "can even generate hallucinations when faced with lengthy or complex layouts". They also say long autoregressive outputs bring high latency, memory use and a "risk of unstable layout analysis and hallucinations", especially on multi-column or mixed text-graphic pages. — [arXiv 2510.14528](https://arxiv.org/html/2510.14528)
- dots.ocr has documented failure modes: endless repetition on runs of special characters, and parse failure at a high character-to-pixel ratio. Pictures are not parsed. — [HF dots.ocr](https://huggingface.co/rednote-hilab/dots.ocr)
- MinerU2.5 runs layout on a downsampled 1036x1036 thumbnail, which trades box precision for speed. Recognition then uses native-resolution crops. — [arXiv 2509.22186](https://arxiv.org/html/2509.22186)
- Box precision of the single-pass VLM: dots.ocr F1 drops from 0.930 at IoU 0.5 to 0.845 at IoU 0.50:0.95. — [HF dots.ocr](https://huggingface.co/rednote-hilab/dots.ocr)
- Granite-Docling layout mAP is only 0.27 (SmolDocling 0.23), so tiny DocTags VLMs give imprecise boxes. The card says Granite "tends to avoid infinite loops more effectively" than SmolDocling. — [HF granite-docling-258M](https://huggingface.co/ibm-granite/granite-docling-258M)
- Robustness to photographed and warped pages (Real5-OmniDocBench Warping subset):

  | Model | Warping |
  |---|---|
  | PaddleOCR-VL-1.6 | 92.48 |
  | PaddleOCR-VL | 85.97 |
  | DeepSeek-OCR | 67.2 |

  — [HF PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6), [HF PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL), [HF DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR)
- PaddleOCR-VL-1.8 reports "faithful transcription" accuracy (a hallucination-related metric) rising from 10.73 in VL-1.6 to 31.41 in VL-1.8. This is vendor-reported and I did not verify it. — [news summary](https://letsdatascience.com/news/paddleocr-vl-18-adds-layout-model-and-minority-script-suppor-19460440)

### License and Cyrillic summary (from the sources above)

| Model | License | Cyrillic |
|---|---|---|
| PaddleOCR-VL / 1.5 / 1.6 | Apache-2.0 | 109 languages incl. Russian; best documented Cyrillic edit distance (0.109) |
| dots.ocr | MIT | 100-language in-house benchmark; Russian not separately reported |
| MinerU2.5 | not stated in paper | Chinese/English training; Cyrillic edit distance 0.832 per the PaddleOCR-VL paper, so effectively unusable for Russian text |
| Dolphin-v2 | custom | Chinese/English |
| MonkeyOCR v1 | weights non-commercial | Chinese/English |
| MonkeyOCRv2 | Apache-2.0 | 17 languages |
| DeepSeek-OCR | MIT | tagged multilingual |
| Granite-Docling | Apache-2.0 | no Cyrillic mention |
| Chandra | OpenRAIL | 40+ languages |

Sources: [HF PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL), [arXiv 2510.14528](https://arxiv.org/html/2510.14528), [HF dots.ocr](https://huggingface.co/rednote-hilab/dots.ocr), [HF Dolphin-v2](https://huggingface.co/ByteDance/Dolphin-v2), [GitHub MonkeyOCR](https://github.com/Yuliang-Liu/MonkeyOCR), [HF DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR), [HF granite-docling](https://huggingface.co/ibm-granite/granite-docling-258M), [HF chandra](https://huggingface.co/datalab-to/chandra)

### Inferences
- For Russian books, the PaddleOCR-VL family is the only VLM line found with an explicit, measured Cyrillic result. MinerU2.5's 0.832 Cyrillic edit distance rules it out for recognition. Its layout stage might still be usable, since layout is largely language-agnostic.
- Box precision matters for crop-based recognition and for drawing regions. A detector (DocLayout-YOLO or PP-DocLayout) at full resolution will give tighter boxes than VLM coordinate tokens produced on a thumbnail.

### Gaps
- I found no quantitative, cross-model hallucination rate for layout outputs (e.g. invented or dropped regions per page).
- I found no Cyrillic layout benchmark. Results for Russian book pages would need local testing.
- Licenses for MinerU2.5 weights and PaddleOCR-VL-1.8 were not confirmed from primary sources in this pass.

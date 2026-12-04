# End-to-End Intelligent Vision Pipeline & Agentic RAG Data Auditor

An end-to-end, reproducible AI/ML engineering pipeline for **Printed Circuit Board (PCB) & Electronic Component Detection** (`pcb_board`, `ic_chip`, `capacitor`, `resistor`, `connector`) spanning:

1. **Phase 1 (`collect_and_annotate.py`):** Automated Playwright browser scraping (≥ 150 high-resolution images), zero-shot annotation using open-source Grounding DINO (`IDEA-Research/grounding-dino-tiny`), strict COCO JSON structuring, and `jsonschema` + `pycocotools` validation.
2. **Phase 2 (`dataset.py`, `train.py`):** OpenCV geometric preprocessing pipeline (letterbox resize, normalization, unified 2×3 affine transformations adjusting boxes & masks), custom PyTorch `Dataset`/`DataLoader`, a **custom Residual CNN Detector trained from scratch** (no pre-built ResNet or off-the-shelf backbones), manual PyTorch training loop with custom composite loss, `CosineAnnealingLR`, Early Stopping, and TensorBoard/W&B tracking.
3. **Phase 3 (`llm_auditor.py`):** Qdrant vector store (`BAAI/bge-small-en-v1.5` embeddings) + Agentic RAG interface with custom Python tool calling to audit bounding box areas, suspiciously small boxes, class imbalance, and training health.

---

## Repository Structure

```text
.
├── collect_and_annotate.py    # Phase 1: Playwright scraper + zero-shot Grounding DINO -> COCO JSON
├── dataset.py                 # Phase 1.04 & 2.01: OpenCV affine pipeline + custom COCO Dataset/DataLoader
├── train.py                   # Phase 2.02-2.04: CustomResidualDetector + manual loop + TensorBoard/W&B
├── llm_auditor.py             # Phase 3: Qdrant + BAAI/bge-small-en-v1.5 + RAG + Python tool calling
├── requirements.txt           # Strictly pinned (==) dependency versions
├── .env.example               # Environment template for API keys & Qdrant/BGE settings
├── .gitignore                 # Excludes secrets, raw images, checkpoints, TensorBoard & Qdrant binaries
├── docs/                      # Phase-by-phase engineering & interview explainers
└── data/
    └── annotations_coco.json  # Validated COCO dataset (165 images, 548 annotations)
```

---

## Setup Guide

### 1. Environment & Dependencies
```bash
python -m venv venv
# Windows CMD:
venv\Scripts\activate
# Or Conda: conda activate Yenv

pip install -r requirements.txt
playwright install chromium
```

### 2. Configure `.env`
Copy `.env.example` to `.env` and set at least one free-tier LLM API key for Phase 3 (`GROQ_API_KEY` or `GEMINI_API_KEY`). Phase 1 (`grounding_dino`) and Phase 3 embeddings (`BAAI/bge-small-en-v1.5` + local Qdrant `./qdrant_db`) run completely locally at `$0.00` cost.

---

## Architecture Justification (`CustomResidualDetector` in `train.py`)

In compliance with Phase 2 requirements, **no pre-built ResNet, `torchvision.models`, or `timm` backbones** are used. Every layer in `CustomResidualDetector` (`8,749,930` trainable parameters) is constructed from `torch.nn` primitives:

1. **Stem (`7×7` stride-2 conv → `3×3` conv → `MaxPool2d`):**
   - *Why `7×7` first?* High-resolution PCB images contain fine copper traces and small SMD packages alongside full board edges; a `7×7` initial kernel captures broad local context immediately while downsampling `512×512 → 128×128` (`/4`) cleanly before deeper residual stages.
2. **Depth & Channel Progression (`4` Residual Stages: `32 → 64 → 128 → 256 → 384`):**
   - *Why 4 stages (2 `ResidualBlock`s each)?* Downsamples progressively from `/4` (`128×128`) to `/32` (`16×16`), balancing receptive field (covering large `pcb_board` instances) with spatial precision and CPU/T4 training speed on a 165-image dataset without overfitting.
3. **Skip Connections (`ResidualBlock` with Identity or `1×1` Projection):**
   - *Why skip connections?* Mitigates vanishing gradients across 16+ convolutional layers when training from scratch with Kaiming initialization, allowing earlier edge/texture features to propagate cleanly to the detection head.
4. **Bi-Scale FPN-Lite Fusion & Anchor-Free `32×32` Grid Head:**
   - Upsamples Stage 4 (`/32`, strong semantics) and sums it with a `1×1` lateral projection of Stage 3 (`/16`, finer spatial localization for small capacitors/resistors), outputting `[objectness, tx, ty, tw, th, class_logits(5)]` per cell.
5. **Custom Composite Loss (`CustomDetectionLoss`):**
   - **Objectness:** Positive-normalized Binary Focal Loss (`alpha=0.25, gamma=2.0`) so ~1,020 background grid cells do not overwhelm ~3–5 foreground cells per image.
   - **Localization:** `GIoU Loss + SmoothL1Loss` with bounded `sigmoid(tw), sigmoid(th)` parameterization.
   - **Classification:** Inverse-frequency weighted `CrossEntropyLoss(label_smoothing=0.05)` (`[0.728, 0.836, 1.06, 2.895, 1.219]`) to counter the `17.4×` class imbalance between `pcb_board` (`209`) and `resistor` (`12`).

---

## How to Run End-to-End

```bash
# Phase 1: Scrape >=150 high-res PCB images & generate validated COCO JSON
python collect_and_annotate.py --target-count 165 --annotator grounding_dino

# Phase 1.04 & 2.01: Verify OpenCV affine transformations (boxes + masks) & COCO DataLoader
python dataset.py --verify

# Phase 2: Train CustomResidualDetector from scratch with TensorBoard logging
python train.py --epochs 25 --batch-size 8 --image-size 512

# Phase 3: Ingest COCO JSON + training metrics into Qdrant (BGE) & run 3 RAG + tool-calling demos
python llm_auditor.py --ingest --demo
```

---

## End-to-End Demo Run — Logged Outputs

### Phase 1 Output (`collect_and_annotate.py`)

```text
22:50:29 | INFO | Starting Playwright scrape (3 existing, target 165, min 640x480)...
22:50:31 | INFO | [bing_large] Fetching: 'printed circuit board macro'
22:59:37 | INFO | [bing_large] candidates=210 | saved=161 (total 164/165) | too_small=36 | failed=13
...
23:00:04 | INFO | Scraping complete: 165 high-res images collected.
23:00:04 | INFO | Scrape-only mode complete: 165 images saved to data\raw_images.

23:26:52 | INFO | Loading HuggingFace Grounding DINO (IDEA-Research/grounding-dino-tiny) on cpu...
Annotating (grounding_dino): 100%|██████████████████████████| 165/165 [42:26<00:00, 15.44s/it]
loading annotations into memory...
Done (t=0.01s)
creating index...
index created!
00:11:47 | INFO | COCO validation PASSED: {
  "valid": true,
  "num_images": 165,
  "num_annotations": 548,
  "class_distribution": {
    "pcb_board": 209,
    "capacitor": 104,
    "ic_chip": 155,
    "connector": 68,
    "resistor": 12
  },
  "area_min": 3453.45,
  "area_median": 415842.09,
  "area_max": 9261800.15,
  "warnings": []
}
00:11:48 | INFO | Saved Phase 1 visual inspection grid to artifacts\phase1_sample_grid.jpg
```

### Phase 2 Output (`dataset.py --verify` & `train.py`)

```text
09:48:18 | INFO | DataLoaders ready: train_batches=35 | val_batches=7 | classes=['pcb_board', 'ic_chip', 'capacitor', 'resistor', 'connector']
09:48:18 | INFO | Dataset & OpenCV affine verification PASSED. Saved artifacts\augmentation_check\batch_augmentation_grid.jpg

08:46:47 | INFO | Training CustomResidualDetector on device=cpu (AMP=False)
08:46:47 | INFO | Classes (5): ['pcb_board', 'ic_chip', 'capacitor', 'resistor', 'connector'] | Inverse-freq weights: [0.728, 0.836, 1.06, 2.895, 1.219]
08:46:47 | INFO | CustomResidualDetector trainable parameters: 8,749,930
08:48:25 | INFO | Epoch 01/25 (94.9s) | lr=0.000600 | train_loss=18.3555 | val_loss=6.6534 | val_iou=0.319 | val_f1=0.000 [BEST]
08:49:50 | INFO | Epoch 02/25 (85.1s) | lr=0.001000 | train_loss=7.1355 | val_loss=18.3309 | val_iou=0.417 | val_f1=0.000
08:52:44 | INFO | Epoch 04/25 (84.1s) | lr=0.000982 | train_loss=5.7577 | val_loss=16.4225 | val_iou=0.359 | val_f1=0.023
08:53:53 | INFO | Epoch 05/25 (67.9s) | lr=0.000959 | train_loss=5.4588 | val_loss=5.4816 | val_iou=0.437 | val_f1=0.000 [BEST]
08:59:01 | INFO | Epoch 08/25 (153.7s) | lr=0.000843 | train_loss=5.0402 | val_loss=5.1545 | val_iou=0.514 | val_f1=0.000 [BEST]
09:04:07 | INFO | Epoch 10/25 (149.6s) | lr=0.000733 | train_loss=4.8932 | val_loss=5.0812 | val_iou=0.516 | val_f1=0.000 [BEST]
09:05:13 | INFO | Epoch 11/25 (65.7s) | lr=0.000671 | train_loss=4.6169 | val_loss=4.9676 | val_iou=0.526 | val_f1=0.000 [BEST]
09:14:29 | INFO | Epoch 15/25 (148.5s) | lr=0.000404 | train_loss=4.4029 | val_loss=4.8398 | val_iou=0.537 | val_f1=0.000 [BEST]
09:19:33 | INFO | Epoch 17/25 (149.6s) | lr=0.000277 | train_loss=4.3314 | val_loss=4.6911 | val_iou=0.547 | val_f1=0.000 [BEST]
09:24:33 | INFO | Epoch 19/25 (146.7s) | lr=0.000167 | train_loss=4.1795 | val_loss=4.6396 | val_iou=0.572 | val_f1=0.000 [BEST]
09:32:01 | INFO | Epoch 22/25 (156.7s) | lr=0.000051 | train_loss=4.0358 | val_loss=4.6091 | val_iou=0.569 | val_f1=0.000 [BEST]
09:34:35 | INFO | Epoch 23/25 (153.4s) | lr=0.000028 | train_loss=3.8843 | val_loss=4.5779 | val_iou=0.573 | val_f1=0.000 [BEST]
09:39:50 | INFO | Epoch 25/25 (153.0s) | lr=0.000010 | train_loss=3.9022 | val_loss=4.6365 | val_iou=0.567 | val_f1=0.000
09:39:50 | INFO | Training complete. Best checkpoint: checkpoints\best_model.pt | Metrics log: artifacts\training_metrics.json
```

### Phase 3 Output (`llm_auditor.py --ingest --demo`)

```text
09:56:25 | INFO | Loading BGE embedding model (BAAI/bge-small-en-v1.5)...
09:56:28 | INFO | Using local persistent Qdrant at ./qdrant_db
09:56:40 | INFO | Ingested 46 chunks into Qdrant collection 'pcb_dataset_audit' (embedder=BAAI/bge-small-en-v1.5, dim=384).

============ SCENARIO 1: Suspicious Bounding Boxes & Area Outliers =============
Retrieved Qdrant Chunks:
  - [category_ic_chip | cos=0.7529] Category Stats: ic_chip
  - [category_resistor | cos=0.7375] Category Stats: resistor
  - [category_pcb_board | cos=0.7353] Category Stats: pcb_board
  - [category_capacitor | cos=0.7343] Category Stats: capacitor
  - [category_connector | cos=0.7333] Category Stats: connector

Python Tool Calls Executed:
  1. detect_suspicious_bboxes({'limit': 15, 'max_aspect_ratio': 6, 'min_area_px': 5000, 'min_relative_area_pct': 0.25})
     -> total_flagged=5 (0.91% of dataset): pcb_0120.jpg (ann 395, connector, 4109.4px), pcb_0090.jpg (ann 301, capacitor, 3453.45px), pcb_0072.jpg (ann 232 connector 4064.7px, ann 231 capacitor 4078.84px), pcb_0043.jpg (ann 140, connector, 4885.12px).

=========== SCENARIO 2: Class Imbalance & Category Area Distribution ===========
Retrieved Qdrant Chunks:
  - [dataset_overview | cos=0.8725] COCO Dataset Overview
  - [images_chunk_7 | cos=0.7305] ...

Python Tool Calls Executed:
  1. analyze_class_imbalance({'imbalance_threshold': 3}) -> total_annotations=548, total_images=165, max_to_min_imbalance_ratio=17.42, gini_coefficient=0.3511, minority_classes=["connector", "resistor"]
  2. compute_bbox_area_statistics({'category_name': 'resistor'}) -> total_boxes=12, min=63373.14, median=159153.98, max=1060575.1
  3. compute_bbox_area_statistics({'category_name': 'pcb_board'}) -> total_boxes=209, min=25855.33, median=934171.7, max=9261800.15

========== SCENARIO 3: Training Metrics vs. Dataset Quality Diagnosis ==========
Retrieved Qdrant Chunks:
  - [training_summary | cos=0.8924] Custom CNN Training Summary
  - [training_epochs_1_5 | cos=0.7397] ...

Python Tool Calls Executed:
  1. inspect_training_vs_data_health({}) -> best_epoch=23, best_val_loss=4.57789, epoch1_val_iou=0.319 -> best_val_iou=0.573, max_val_f1_05=0.023, max_imbalance_ratio=17.42, minority_classes=["connector", "resistor"].
```

*(Full un-truncated logs are automatically written to `logs/collect_and_annotate.log`, `logs/dataset.log`, `logs/train.log`, and `logs/llm_auditor.log`.)*

---

## Private GitHub Submission Checklist

1. Create a **private** repository on GitHub.
2. Push files (`git init`, `git add .`, `git commit -m "End-to-end PCB vision pipeline and RAG data auditor"`, `git push -u origin main`). `.gitignore` ensures `.env`, `venv/`, `data/raw_images/`, `checkpoints/`, `runs/`, and `qdrant_db/` are excluded.
3. Add the evaluator's GitHub username under **Settings → Collaborators**.


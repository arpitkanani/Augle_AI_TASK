# Phase 2 Explainer: OpenCV Preprocessing, Custom CNN & Training (`dataset.py` & `train.py`)

## 1. What We Do in Phase 2
Phase 2 bridges raw COCO annotations and deep learning training from scratch across two scripts:
1. [dataset.py](file:///D:/Augle_AI_Task/dataset.py): Implements an **OpenCV transformation pipeline** (aspect-preserving resize, affine augmentations, normalization) that mathematically transforms **both bounding boxes and segmentation masks**, plus a custom PyTorch `Dataset` & `DataLoader` reading `data/annotations_coco.json`.
2. [train.py](file:///D:/Augle_AI_Task/train.py): Defines a **custom residual CNN detector from scratch** (zero off-the-shelf/pretrained backbones) and trains it via a **manual PyTorch loop** with a composite detection loss, LR scheduler, Early Stopping, and TensorBoard / W&B logging.

---

## 2. How `dataset.py` Works (Phase 1.04 & 2.01)

### A. Aspect-Preserving Letterbox Resize (`OpenCVTransformPipeline._letterbox`)
- Scales the image uniformly by `scale = min(Wt / W0, Ht / H0)` using `cv2.resize` (`INTER_AREA` when shrinking, `INTER_LINEAR` when enlarging) and pads symmetrically with `(114, 114, 114)` via `cv2.copyMakeBorder`.
- Applies the exact same `scale` and `(left, top)` padding offsets to bounding boxes `[x1, y1, x2, y2]` and binary masks (`INTER_NEAREST`).

### B. Unified 2×3 Affine Matrix Augmentation (`_build_affine_matrix` + `_transform_boxes_affine`)
- Builds a single composed homogeneous `3×3` matrix (`shift @ from_origin @ shear @ rot_scale @ flip @ to_origin`) and takes its top `2×3` slice `M` for `cv2.warpAffine`.
- **Bounding Box Geometry:** Transforms all 4 corners `(x1, y1), (x2, y1), (x2, y2), (x1, y2)` by `M`, takes the new tight axis-aligned `[min_x, min_y, max_x, max_y]`, clips to `[0, Wt] × [0, Ht]`, and drops degenerate boxes (`w < 4px`, `h < 4px`, or visible area ratio `< 0.12`).
- **Mask Geometry:** Warps each instance mask (`INTER_NEAREST`) with the identical `M`, and when a mask is present, recomputes the tightest bounding box directly from the surviving mask pixels (`np.where(wm > 0)`).
- **Normalization:** Converts BGR → RGB, scales to `[0, 1]`, normalizes using ImageNet mean/std, converts to `[C, H, W]` `float32` tensor, and converts boxes to normalized `[cx, cy, w, h]` (`0..1`) alongside pixel `boxes_xyxy`.

### C. Custom COCO Dataset & DataLoader (`COCODetectionDataset`)
- Parses `data/annotations_coco.json` directly with `json` (no `torchvision.datasets` wrapper).
- Performs a deterministic shuffled 85% / 15% `train`/`val` split (`seed=42`).
- Uses `coco_collate_fn` to stack images `[B, 3, H, W]` while preserving variable-length target dictionaries per image.

---

## 3. How `train.py` Works (Phase 2.02–2.04)

### A. Custom CNN Architecture (`CustomResidualDetector`)
Built strictly from `torch.nn` primitives (`Conv2d`, `BatchNorm2d`, `SiLU`, `MaxPool2d`, `Dropout2d`):
- **Stem:** `7×7` conv (`stride=2`, `3 -> 32`) + `3×3` conv (`32 -> 32`) + `MaxPool2d(3, stride=2)` → `/4` spatial resolution (`128×128` for `512×512` input).
- **4 Residual Stages (`ResidualBlock`):** Channel progression `32 → 64 → 128 → 256 → 384` across strides `/4, /8, /16, /32`. Each block has two `3×3` convs, `Dropout2d`, and an explicit skip connection (`Identity` or `1×1` projection conv).
- **Bi-Scale FPN-Lite Fusion:** Upsamples Stage 4 (`/32`) via bilinear interpolation, sums it with a `1×1` lateral projection of Stage 3 (`/16`), and refines with a `ResidualBlock(192, 192)`.
- **Anchor-Free Grid Detection Head:** Outputs `[B, 5 + C, S, S]` (`32×32` grid at `512×512`), predicting `(objectness, tx, ty, tw, th, class_logits)` per grid cell.

### B. Custom Composite Loss (`CustomDetectionLoss`)
1. **Cell Assignment:** Maps each ground-truth box center `(cx, cy)` to its grid cell (with 3×3 neighbor collision fallback so nearby components don't overwrite each other).
2. **Objectness Loss (`_binary_focal_loss`):** Focal Loss (`alpha=0.25, gamma=2.0`) normalized by the number of positive cells `max(1, num_pos)` so ~1,000 background cells don't drown out foreground gradients.
3. **Bounding Box Loss:** `GIoU Loss (1 - generalized_box_iou_diag)` + `SmoothL1Loss(beta=0.05)` on matched cells.
4. **Class Loss:** Inverse-frequency weighted `CrossEntropyLoss(label_smoothing=0.05)` (`compute_class_weights`) to counter the `209` (`pcb_board`) vs `12` (`resistor`) imbalance.

### C. Manual Loop, Scheduler, Early Stopping & Tracking
- Explicit `train_one_epoch` / `validate_one_epoch` loops with `zero_grad(set_to_none=True)`, optional CUDA AMP (`GradScaler`), `clip_grad_norm_(..., 5.0)`, and `optimizer.step()`.
- **LR Scheduler:** 2-epoch linear warmup (`LinearLR`) chained via `SequentialLR` into `CosineAnnealingLR`.
- **Early Stopping (`EarlyStopping`):** Monitors `val/total_loss` with `patience=8` and saves `checkpoints/best_model.pt`.
- **Tracking:** TensorBoard `SummaryWriter` logs all scalar curves + **augmented sample image grids** (Green = GT, Cyan = Model Prediction) at **every epoch checkpoint** (also saved to `artifacts/epoch_previews/epoch_XXX.jpg`), with optional `--use-wandb` for Google Colab cloud persistence.

---

## 4. Why We Designed It This Way

| Design Decision | Why It Matters |
| :--- | :--- |
| **Letterbox Resize instead of Squashing** | Preserves true aspect ratios of circular capacitors and rectangular ICs instead of distorting geometry. |
| **Single Composed Affine Matrix `M`** | Applying one matrix to image, box corners, and masks prevents cumulative interpolation drift and guarantees pixel-exact alignment. |
| **Positive-Normalized Focal Loss + Inverse-Freq Class Weights** | Without positive normalization, 99% empty grid cells overwhelm objectness gradients; without class weights, the detector ignores rare `resistor` (12) samples. |
| **`sigmoid(tw), sigmoid(th)` Box Parameterization** | Bounds predicted widths/heights smoothly in `(0, 1)`, preventing `exp()` gradient explosions during early epochs when training from scratch. |

---

## 5. What Outputs Phase 2 Produces
- **Verification Grids (`python dataset.py --verify`):**
  - `artifacts/augmentation_check/affine_mask_box_check.jpg` (mask + box affine alignment test)
  - `artifacts/augmentation_check/batch_augmentation_grid.jpg` (augmented COCO batch preview)
- **Training Outputs (`python train.py ...`):**
  - `checkpoints/best_model.pt` & `checkpoints/last_model.pt`
  - `runs/pcb_component_detector/` (TensorBoard scalars + per-epoch image logs)
  - `artifacts/epoch_previews/epoch_001.jpg ...` (per-epoch visual GT vs. prediction grids)
  - `artifacts/training_metrics.json` (epoch-by-epoch JSON log consumed by Phase 3 RAG auditor)

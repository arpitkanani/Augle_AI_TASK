"""Phase 2: Custom Residual CNN Detector, Manual Training Loop & Experiment Tracking.

Implements from scratch (NO pre-built ResNet/torchvision backbones, NO Trainer wrappers):
1. CustomResidualDetector:
   - Custom 7x7 + 3x3 stem -> 4 ResidualBlock stages with explicit skip connections
   - Bi-scale FPN-lite lateral fusion (Stage 3 + Stage 4)
   - Anchor-free 32x32 spatial grid detection head predicting [obj, tx, ty, tw, th, classes]
2. CustomDetectionLoss:
   - Binary Focal Loss (objectness) + GIoU/Smooth-L1 Loss (bbox) +
     inverse-frequency weighted Cross-Entropy Loss (classification)
3. Manual Training Loop:
   - Warmup + CosineAnnealingLR scheduler, gradient clipping, optional CUDA AMP
   - EarlyStopping saving checkpoints/best_model.pt
   - TensorBoard SummaryWriter logging scalar curves & augmented sample images at
     every epoch checkpoint (+ optional --use-wandb for cloud tracking on Colab)
   - Structured per-epoch JSON export to artifacts/training_metrics.json for Phase 3 RAG
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dotenv import load_dotenv
from torch.utils.tensorboard import SummaryWriter

from dataset import (
    COCODetectionDataset,
    OpenCVTransformPipeline,
    coco_collate_fn,
    create_dataloaders,
    denormalize_to_bgr,
    draw_detections_bgr,
)

load_dotenv()

import sys

Path("logs").mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/train.log", encoding="utf-8"),
    ],
)
LOGGER = logging.getLogger("pcb_trainer")


def set_seed(seed: int = 42) -> None:
    """Ensure full reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ConvBNAct(nn.Module):
    """Basic Conv2d + BatchNorm2d + SiLU building block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Custom residual block with explicit identity or 1x1 projection skip connection."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        dropout_p: float = 0.05,
    ) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(in_ch, out_ch, kernel_size=3, stride=stride)
        self.drop = nn.Dropout2d(p=dropout_p) if dropout_p > 0.0 else nn.Identity()
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()
        self.out_act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.conv1(x)
        out = self.drop(out)
        out = self.conv2(out)
        return self.out_act(out + residual)


class CustomResidualDetector(nn.Module):
    """Custom multi-stage Residual CNN + Bi-Scale FPN-lite Detector built from scratch."""

    def __init__(self, num_classes: int = 5, dropout_p: float = 0.05) -> None:
        super().__init__()
        self.num_classes = num_classes

        # Stem: 7x7 large receptive field (stride 2) + 3x3 refinement + MaxPool (stride 2) -> /4
        self.stem = nn.Sequential(
            ConvBNAct(3, 32, kernel_size=7, stride=2, padding=3),
            ConvBNAct(32, 32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # Custom 4-stage residual backbone
        self.stage1 = nn.Sequential(
            ResidualBlock(32, 64, stride=1, dropout_p=dropout_p),
            ResidualBlock(64, 64, stride=1, dropout_p=dropout_p),
        )  # /4
        self.stage2 = nn.Sequential(
            ResidualBlock(64, 128, stride=2, dropout_p=dropout_p),
            ResidualBlock(128, 128, stride=1, dropout_p=dropout_p),
        )  # /8
        self.stage3 = nn.Sequential(
            ResidualBlock(128, 256, stride=2, dropout_p=dropout_p),
            ResidualBlock(256, 256, stride=1, dropout_p=dropout_p),
        )  # /16 (32x32 grid for 512x512 input)
        self.stage4 = nn.Sequential(
            ResidualBlock(256, 384, stride=2, dropout_p=dropout_p),
            ResidualBlock(384, 384, stride=1, dropout_p=dropout_p),
        )  # /32 (16x16)

        # Bi-scale FPN-lite lateral fusion back onto /16 grid
        self.lat3 = ConvBNAct(256, 192, kernel_size=1, padding=0)
        self.lat4 = ConvBNAct(384, 192, kernel_size=1, padding=0)
        self.fusion = ResidualBlock(192, 192, stride=1, dropout_p=dropout_p)

        # Anchor-free spatial detection head: [obj(1), tx, ty, tw, th(4), cls(C)]
        self.head = nn.Sequential(
            ConvBNAct(192, 128, kernel_size=3, padding=1),
            nn.Conv2d(128, 5 + num_classes, kernel_size=1, stride=1, padding=0),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Initialize objectness bias low (-2.5) to stabilize early focal loss
        final_conv = self.head[-1]
        if isinstance(final_conv, nn.Conv2d) and final_conv.bias is not None:
            with torch.no_grad():
                final_conv.bias[0] = -2.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        c3 = self.stage3(x)
        c4 = self.stage4(c3)

        p4_up = F.interpolate(self.lat4(c4), size=c3.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fusion(self.lat3(c3) + p4_up)
        return self.head(fused)  # [B, 5 + C, S, S]


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert [..., 4] (cx, cy, w, h) to (x1, y1, x2, y2)."""
    cx, cy, w, h = boxes.unbind(-1)
    half_w = 0.5 * w
    half_h = 0.5 * h
    return torch.stack([cx - half_w, cy - half_h, cx + half_w, cy + half_h], dim=-1)


def generalized_box_iou_diag(pred_cxcywh: torch.Tensor, gt_cxcywh: torch.Tensor) -> torch.Tensor:
    """Compute element-wise GIoU between matched [N, 4] cxcywh boxes."""
    p = cxcywh_to_xyxy(pred_cxcywh)
    g = cxcywh_to_xyxy(gt_cxcywh)

    inter_x1 = torch.maximum(p[:, 0], g[:, 0])
    inter_y1 = torch.maximum(p[:, 1], g[:, 1])
    inter_x2 = torch.minimum(p[:, 2], g[:, 2])
    inter_y2 = torch.minimum(p[:, 3], g[:, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    area_p = (p[:, 2] - p[:, 0]).clamp(min=0.0) * (p[:, 3] - p[:, 1]).clamp(min=0.0)
    area_g = (g[:, 2] - g[:, 0]).clamp(min=0.0) * (g[:, 3] - g[:, 1]).clamp(min=0.0)
    union = (area_p + area_g - inter_area).clamp(min=1e-6)
    iou = inter_area / union

    enc_x1 = torch.minimum(p[:, 0], g[:, 0])
    enc_y1 = torch.minimum(p[:, 1], g[:, 1])
    enc_x2 = torch.maximum(p[:, 2], g[:, 2])
    enc_y2 = torch.maximum(p[:, 3], g[:, 3])
    enc_area = ((enc_x2 - enc_x1).clamp(min=0.0) * (enc_y2 - enc_y1).clamp(min=0.0)).clamp(
        min=1e-6
    )

    return iou - (enc_area - union) / enc_area


class CustomDetectionLoss(nn.Module):
    """Composite loss: Binary Focal (objectness) + GIoU/SmoothL1 (box) + Weighted CE (class)."""

    def __init__(
        self,
        num_classes: int = 5,
        class_weights: Optional[torch.Tensor] = None,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        box_weight: float = 4.0,
        obj_weight: float = 2.0,
        cls_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.box_weight = box_weight
        self.obj_weight = obj_weight
        self.cls_weight = cls_weight
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def _binary_focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.focal_alpha + (1.0 - targets) * (1.0 - self.focal_alpha)
        focal = alpha_t * ((1.0 - pt) ** self.focal_gamma) * bce
        num_pos = max(1.0, float(targets.sum().item()))
        return focal.sum() / num_pos

    def forward(
        self, preds: torch.Tensor, targets: Sequence[Dict[str, torch.Tensor]]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        bsz, _, grid_h, grid_w = preds.shape
        device = preds.device

        # Rearrange to [B, H, W, 5 + C]
        pred_map = preds.permute(0, 2, 3, 1).contiguous()
        obj_logits = pred_map[..., 0]
        raw_boxes = pred_map[..., 1:5]
        cls_logits = pred_map[..., 5:]

        obj_targets = torch.zeros((bsz, grid_h, grid_w), device=device, dtype=torch.float32)

        matched_pred_boxes: List[torch.Tensor] = []
        matched_gt_boxes: List[torch.Tensor] = []
        matched_cls_logits: List[torch.Tensor] = []
        matched_cls_targets: List[torch.Tensor] = []

        gy_grid, gx_grid = torch.meshgrid(
            torch.arange(grid_h, device=device, dtype=torch.float32),
            torch.arange(grid_w, device=device, dtype=torch.float32),
            indexing="ij",
        )

        for b_idx, tgt in enumerate(targets):
            gt_boxes = tgt["boxes"].to(device)
            gt_labels = tgt["labels"].to(device)
            if gt_boxes.numel() == 0:
                continue

            occupied: set[Tuple[int, int]] = set()
            for box, lbl in zip(gt_boxes, gt_labels):
                cx, cy, bw, bh = box.tolist()
                base_gx = int(min(grid_w - 1, max(0, math.floor(cx * grid_w))))
                base_gy = int(min(grid_h - 1, max(0, math.floor(cy * grid_h))))

                chosen_cell: Optional[Tuple[int, int]] = None
                # Handle collisions by checking immediate 3x3 neighborhood
                for dy in (0, -1, 1):
                    for dx in (0, -1, 1):
                        ny, nx = base_gy + dy, base_gx + dx
                        if 0 <= ny < grid_h and 0 <= nx < grid_w and (ny, nx) not in occupied:
                            chosen_cell = (ny, nx)
                            break
                    if chosen_cell is not None:
                        break
                if chosen_cell is None:
                    chosen_cell = (base_gy, base_gx)

                cy_i, cx_i = chosen_cell
                occupied.add(chosen_cell)
                obj_targets[b_idx, cy_i, cx_i] = 1.0

                tx, ty, tw, th = raw_boxes[b_idx, cy_i, cx_i].unbind(-1)
                pred_cx = (gx_grid[cy_i, cx_i] + torch.sigmoid(tx)) / float(grid_w)
                pred_cy = (gy_grid[cy_i, cx_i] + torch.sigmoid(ty)) / float(grid_h)
                pred_bw = torch.sigmoid(tw).clamp(min=1e-4)
                pred_bh = torch.sigmoid(th).clamp(min=1e-4)
                matched_pred_boxes.append(torch.stack([pred_cx, pred_cy, pred_bw, pred_bh]))
                matched_gt_boxes.append(box)
                matched_cls_logits.append(cls_logits[b_idx, cy_i, cx_i])
                matched_cls_targets.append(lbl)

        obj_loss = self._binary_focal_loss(obj_logits, obj_targets)

        if matched_pred_boxes:
            p_boxes = torch.stack(matched_pred_boxes, dim=0)
            g_boxes = torch.stack(matched_gt_boxes, dim=0)
            giou = generalized_box_iou_diag(p_boxes, g_boxes)
            giou_loss = (1.0 - giou).mean()
            l1_loss = F.smooth_l1_loss(p_boxes, g_boxes, beta=0.05)
            box_loss = giou_loss + l1_loss

            p_cls = torch.stack(matched_cls_logits, dim=0)
            g_cls = torch.stack(matched_cls_targets, dim=0)
            cls_loss = F.cross_entropy(
                p_cls,
                g_cls,
                weight=self.class_weights,
                label_smoothing=0.05,
            )
            mean_iou = float(giou.detach().clamp(min=0.0).mean().item())
        else:
            box_loss = preds.sum() * 0.0
            cls_loss = preds.sum() * 0.0
            mean_iou = 0.0

        total_loss = (
            self.obj_weight * obj_loss
            + self.box_weight * box_loss
            + self.cls_weight * cls_loss
        )
        metrics = {
            "total_loss": float(total_loss.detach().item()),
            "obj_loss": float(obj_loss.detach().item()),
            "box_loss": float(box_loss.detach().item()),
            "cls_loss": float(cls_loss.detach().item()),
            "mean_matched_iou": mean_iou,
        }
        return total_loss, metrics


def nms_xyxy(
    boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float
) -> torch.Tensor:
    """Pure-PyTorch Greedy Non-Maximum Suppression on [N, 4] xyxy boxes."""
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep: List[int] = []
    while order.numel() > 0:
        i = int(order[0].item())
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = torch.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = torch.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = torch.minimum(boxes[i, 3], boxes[rest, 3])
        inter = (xx2 - xx1).clamp(min=0.0) * (yy2 - yy1).clamp(min=0.0)
        area_i = (boxes[i, 2] - boxes[i, 0]).clamp(min=0.0) * (
            boxes[i, 3] - boxes[i, 1]
        ).clamp(min=0.0)
        area_r = (boxes[rest, 2] - boxes[rest, 0]).clamp(min=0.0) * (
            boxes[rest, 3] - boxes[rest, 1]
        ).clamp(min=0.0)
        iou = inter / (area_i + area_r - inter).clamp(min=1e-6)
        order = rest[iou <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


@torch.no_grad()
def decode_predictions(
    preds: torch.Tensor,
    img_w: int,
    img_h: int,
    conf_thresh: float = 0.30,
    iou_nms_thresh: float = 0.45,
    top_k: int = 25,
) -> List[Dict[str, torch.Tensor]]:
    """Decode [B, 5+C, S, S] logits into NMS-filtered pixel xyxy boxes, scores, labels."""
    bsz, _, grid_h, grid_w = preds.shape
    device = preds.device
    pred_map = preds.permute(0, 2, 3, 1).contiguous()

    gy, gx = torch.meshgrid(
        torch.arange(grid_h, device=device, dtype=torch.float32),
        torch.arange(grid_w, device=device, dtype=torch.float32),
        indexing="ij",
    )

    outputs: List[Dict[str, torch.Tensor]] = []
    for b in range(bsz):
        obj_probs = torch.sigmoid(pred_map[b, ..., 0])
        cls_probs = F.softmax(pred_map[b, ..., 5:], dim=-1)
        cls_scores, cls_ids = cls_probs.max(dim=-1)
        scores = obj_probs * cls_scores

        mask = scores >= conf_thresh
        if not mask.any():
            # Keep top few cells lightly if nothing crosses threshold for visualization
            outputs.append(
                {
                    "boxes_xyxy": torch.zeros((0, 4), dtype=torch.float32),
                    "scores": torch.zeros((0,), dtype=torch.float32),
                    "labels": torch.zeros((0,), dtype=torch.long),
                }
            )
            continue

        tx = pred_map[b, ..., 1][mask]
        ty = pred_map[b, ..., 2][mask]
        tw = pred_map[b, ..., 3][mask]
        th = pred_map[b, ..., 4][mask]

        sel_gx = gx[mask]
        sel_gy = gy[mask]
        cx = (sel_gx + torch.sigmoid(tx)) / float(grid_w) * img_w
        cy = (sel_gy + torch.sigmoid(ty)) / float(grid_h) * img_h
        bw = torch.sigmoid(tw) * img_w
        bh = torch.sigmoid(th) * img_h

        x1 = (cx - 0.5 * bw).clamp(0.0, float(img_w))
        y1 = (cy - 0.5 * bh).clamp(0.0, float(img_h))
        x2 = (cx + 0.5 * bw).clamp(0.0, float(img_w))
        y2 = (cy + 0.5 * bh).clamp(0.0, float(img_h))

        boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
        sel_scores = scores[mask]
        sel_labels = cls_ids[mask]

        keep_idx = nms_xyxy(boxes_xyxy, sel_scores, iou_nms_thresh)[:top_k]
        outputs.append(
            {
                "boxes_xyxy": boxes_xyxy[keep_idx].cpu(),
                "scores": sel_scores[keep_idx].cpu(),
                "labels": sel_labels[keep_idx].cpu(),
            }
        )
    return outputs


def compute_batch_detection_f1(
    preds_list: List[Dict[str, torch.Tensor]],
    targets: Sequence[Dict[str, torch.Tensor]],
    iou_thresh: float = 0.50,
) -> Tuple[float, float, float]:
    """Compute greedy precision, recall, and F1@0.5 across a batch."""
    tp = 0
    fp = 0
    fn = 0

    for pred, tgt in zip(preds_list, targets):
        p_boxes = pred["boxes_xyxy"]
        p_labels = pred["labels"]
        g_boxes = tgt["boxes_xyxy"].cpu()
        g_labels = tgt["labels"].cpu()

        if len(g_boxes) == 0:
            fp += len(p_boxes)
            continue
        if len(p_boxes) == 0:
            fn += len(g_boxes)
            continue

        matched_gt: set[int] = set()
        for pb, pl in zip(p_boxes, p_labels):
            best_iou = 0.0
            best_gi = -1
            for gi, (gb, gl) in enumerate(zip(g_boxes, g_labels)):
                if gi in matched_gt or int(pl.item()) != int(gl.item()):
                    continue
                ix1 = max(float(pb[0]), float(gb[0]))
                iy1 = max(float(pb[1]), float(gb[1]))
                ix2 = min(float(pb[2]), float(gb[2]))
                iy2 = min(float(pb[3]), float(gb[3]))
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_p = max(0.0, float(pb[2] - pb[0])) * max(0.0, float(pb[3] - pb[1]))
                area_g = max(0.0, float(gb[2] - gb[0])) * max(0.0, float(gb[3] - gb[1]))
                iou = inter / max(1e-6, area_p + area_g - inter)
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_iou >= iou_thresh and best_gi >= 0:
                tp += 1
                matched_gt.add(best_gi)
            else:
                fp += 1
        fn += len(g_boxes) - len(matched_gt)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2.0 * precision * recall) / max(1e-6, precision + recall)
    return precision, recall, f1


class EarlyStopping:
    """Stops training when monitored validation loss stops improving."""

    def __init__(self, patience: int = 8, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        """Update state with current val_loss; return True if new best."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def compute_class_weights(dataset: COCODetectionDataset, num_classes: int) -> torch.Tensor:
    """Compute smoothed inverse-frequency weights from training COCO annotations."""
    counts = Counter()
    for sample in dataset.samples:
        for ann in sample["annotations"]:
            idx = dataset.cat_id_to_idx.get(int(ann["category_id"]))
            if idx is not None:
                counts[idx] += 1
    freqs = np.array([max(1, counts.get(i, 1)) for i in range(num_classes)], dtype=np.float32)
    weights = np.sqrt(freqs.sum() / (num_classes * freqs))
    weights = np.clip(weights, 0.5, 4.0)
    return torch.tensor(weights, dtype=torch.float32)


def build_epoch_preview_grid(
    images: torch.Tensor,
    targets: Sequence[Dict[str, torch.Tensor]],
    preds_list: List[Dict[str, torch.Tensor]],
    class_names: Sequence[str],
    max_images: int = 4,
) -> np.ndarray:
    """Render side-by-side BGR preview grid with GT (green) and Predicted (cyan) boxes."""
    tiles: List[np.ndarray] = []
    count = min(max_images, images.shape[0])
    for i in range(count):
        bgr = denormalize_to_bgr(images[i])
        vis = draw_detections_bgr(
            bgr,
            targets[i]["boxes_xyxy"].cpu().numpy(),
            targets[i]["labels"].cpu().numpy(),
            class_names,
            masks=targets[i]["masks"].cpu().numpy()
            if targets[i]["masks"].numel() > 0
            else None,
            color=(0, 220, 90),
            prefix="GT:",
        )
        vis = draw_detections_bgr(
            vis,
            preds_list[i]["boxes_xyxy"].numpy(),
            preds_list[i]["labels"].numpy(),
            class_names,
            color=(255, 220, 0),
            prefix="P:",
        )
        tiles.append(cv2.resize(vis, (384, 384)))
    return np.hstack(tiles)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: CustomDetectionLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler],
    use_amp: bool,
) -> Dict[str, float]:
    """Manual single-epoch PyTorch training pass."""
    model.train()
    accum: Counter[str] = Counter()
    steps = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            preds = model(images)
            loss, batch_metrics = criterion(preds, targets)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        for k, v in batch_metrics.items():
            accum[k] += v
        steps += 1

    return {k: round(v / max(1, steps), 5) for k, v in accum.items()}


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: CustomDetectionLoss,
    device: torch.device,
    class_names: Sequence[str],
    preview_aug_loader: Optional[torch.utils.data.DataLoader] = None,
) -> Tuple[Dict[str, float], Optional[np.ndarray]]:
    """Manual validation pass returning metrics and an augmented preview grid."""
    model.eval()
    accum: Counter[str] = Counter()
    all_preds: List[Dict[str, torch.Tensor]] = []
    all_targets: List[Dict[str, torch.Tensor]] = []
    steps = 0
    preview_grid: Optional[np.ndarray] = None

    for images, targets in loader:
        images_dev = images.to(device, non_blocking=True)
        preds = model(images_dev)
        _, batch_metrics = criterion(preds, targets)
        for k, v in batch_metrics.items():
            accum[k] += v
        steps += 1

        decoded = decode_predictions(preds, images.shape[-1], images.shape[-2], conf_thresh=0.25)
        all_preds.extend(decoded)
        all_targets.extend(targets)

        if preview_grid is None and preview_aug_loader is None:
            preview_grid = build_epoch_preview_grid(images, targets, decoded, class_names)

    # Also log augmented training batch sample with model predictions at each epoch
    if preview_aug_loader is not None:
        aug_imgs, aug_targets = next(iter(preview_aug_loader))
        aug_preds = model(aug_imgs.to(device, non_blocking=True))
        aug_decoded = decode_predictions(
            aug_preds, aug_imgs.shape[-1], aug_imgs.shape[-2], conf_thresh=0.25
        )
        preview_grid = build_epoch_preview_grid(
            aug_imgs, aug_targets, aug_decoded, class_names
        )

    prec, rec, f1 = compute_batch_detection_f1(all_preds, all_targets, iou_thresh=0.50)
    metrics = {k: round(v / max(1, steps), 5) for k, v in accum.items()}
    metrics["precision_05"] = round(prec, 5)
    metrics["recall_05"] = round(rec, 5)
    metrics["f1_05"] = round(f1, 5)
    return metrics, preview_grid


def run_offline_self_test() -> None:
    """Verify CustomResidualDetector forward/backward, GIoU loss, and EarlyStopping."""
    LOGGER.info("Running offline Phase 2 self-test (Custom CNN + Loss + Manual Loop)...")
    set_seed(42)
    device = torch.device("cpu")
    model = CustomResidualDetector(num_classes=5).to(device)
    criterion = CustomDetectionLoss(num_classes=5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    x = torch.randn(2, 3, 256, 256, device=device)
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.25, 0.3, 0.15, 0.15]]),
            "labels": torch.tensor([0, 2], dtype=torch.long),
        },
        {
            "boxes": torch.tensor([[0.6, 0.6, 0.3, 0.25]]),
            "labels": torch.tensor([1], dtype=torch.long),
        },
    ]

    losses: List[float] = []
    for _ in range(3):
        optimizer.zero_grad()
        out = model(x)
        assert out.shape == (2, 10, 16, 16), f"Unexpected shape: {out.shape}"
        loss, _ = criterion(out, targets)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        optimizer.step()
        losses.append(float(loss.item()))

    es = EarlyStopping(patience=2)
    assert es.step(1.0) is True
    assert es.step(1.1) is False and es.should_stop is False
    assert es.step(1.2) is False and es.should_stop is True
    LOGGER.info("Offline Phase 2 self-test PASSED (losses=%s).", [round(v, 4) for v in losses])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2: Custom CNN Training & Tracking")
    parser.add_argument("--coco-json", type=Path, default=Path("data/annotations_coco.json"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/raw_images"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--tb-logdir", type=Path, default=Path("runs/pcb_component_detector"))
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=Path("artifacts/training_metrics.json"),
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=Path("artifacts/epoch_previews"),
    )
    parser.add_argument("--use-wandb", action="store_true", help="Enable W&B cloud tracking.")
    parser.add_argument("--wandb-project", type=str, default="pcb-component-detector")
    parser.add_argument("--self-test", action="store_true", help="Run offline model/loss check.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_offline_self_test()
        return

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    LOGGER.info("Training CustomResidualDetector on device=%s (AMP=%s)", device, use_amp)

    train_loader, val_loader, class_names = create_dataloaders(
        coco_json_path=args.coco_json,
        images_dir=args.images_dir,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    num_classes = len(class_names)
    class_weights = compute_class_weights(train_loader.dataset, num_classes)  # type: ignore[arg-type]
    LOGGER.info(
        "Classes (%d): %s | Inverse-freq weights: %s",
        num_classes,
        class_names,
        [round(float(w), 3) for w in class_weights.tolist()],
    )

    model = CustomResidualDetector(num_classes=num_classes).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    LOGGER.info("CustomResidualDetector trainable parameters: %s", f"{param_count:,}")

    criterion = CustomDetectionLoss(
        num_classes=num_classes, class_weights=class_weights
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    warmup_epochs = min(2, max(1, args.epochs // 10))
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.2, total_iters=warmup_epochs
    )
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs - warmup_epochs), eta_min=1e-5
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
    )

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    early_stopping = EarlyStopping(patience=args.patience)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(args.tb_logdir))

    wandb_run = None
    if args.use_wandb:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            config={
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "image_size": args.image_size,
                "lr": args.lr,
                "architecture": "CustomResidualDetector",
                "num_classes": num_classes,
                "trainable_params": param_count,
            },
        )

    history: List[Dict[str, Any]] = []
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, use_amp
        )
        val_metrics, preview_bgr = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device,
            class_names,
            preview_aug_loader=train_loader,
        )
        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        elapsed = round(time.time() - t0, 2)

        is_best = early_stopping.step(val_metrics["total_loss"])
        if is_best:
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "class_names": class_names,
                    "val_metrics": val_metrics,
                },
                args.checkpoint_dir / "best_model.pt",
            )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
            },
            args.checkpoint_dir / "last_model.pt",
        )

        # TensorBoard scalar logging
        writer.add_scalar("Loss/train_total", train_metrics["total_loss"], epoch)
        writer.add_scalar("Loss/val_total", val_metrics["total_loss"], epoch)
        writer.add_scalar("Loss/train_box", train_metrics["box_loss"], epoch)
        writer.add_scalar("Loss/val_box", val_metrics["box_loss"], epoch)
        writer.add_scalar("Loss/train_obj", train_metrics["obj_loss"], epoch)
        writer.add_scalar("Loss/train_cls", train_metrics["cls_loss"], epoch)
        writer.add_scalar("Metrics/val_mean_iou", val_metrics["mean_matched_iou"], epoch)
        writer.add_scalar("Metrics/val_f1_05", val_metrics["f1_05"], epoch)
        writer.add_scalar("LR/learning_rate", current_lr, epoch)

        preview_path = args.preview_dir / f"epoch_{epoch:03d}.jpg"
        if preview_bgr is not None:
            cv2.imwrite(str(preview_path), preview_bgr)
            preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
            writer.add_image(
                "Augmented_Samples/GT_Green_Pred_Cyan",
                preview_rgb.transpose(2, 0, 1),
                global_step=epoch,
            )

        if wandb_run is not None:
            import wandb

            log_dict: Dict[str, Any] = {
                "epoch": epoch,
                "lr": current_lr,
                **{f"train/{k}": v for k, v in train_metrics.items()},
                **{f"val/{k}": v for k, v in val_metrics.items()},
            }
            if preview_bgr is not None:
                log_dict["augmented_samples"] = wandb.Image(
                    cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Epoch {epoch} (Green=GT, Cyan=Pred)",
                )
            wandb_run.log(log_dict, step=epoch)

        epoch_record = {
            "epoch": epoch,
            "lr": round(current_lr, 7),
            "elapsed_sec": elapsed,
            "is_best": is_best,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(epoch_record)

        LOGGER.info(
            "Epoch %02d/%02d (%.1fs) | lr=%.6f | train_loss=%.4f | val_loss=%.4f | "
            "val_iou=%.3f | val_f1=%.3f%s",
            epoch,
            args.epochs,
            elapsed,
            current_lr,
            train_metrics["total_loss"],
            val_metrics["total_loss"],
            val_metrics["mean_matched_iou"],
            val_metrics["f1_05"],
            " [BEST]" if is_best else "",
        )

        # Persist metrics every epoch so Phase 3 RAG always has up-to-date logs
        metrics_payload = {
            "model_name": "CustomResidualDetector",
            "trainable_parameters": param_count,
            "device": str(device),
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "class_names": class_names,
            "best_epoch": best_epoch,
            "best_val_loss": round(early_stopping.best_loss, 5),
            "early_stopped": early_stopping.should_stop,
            "epochs_completed": epoch,
            "history": history,
        }
        args.metrics_output.write_text(
            json.dumps(metrics_payload, indent=2), encoding="utf-8"
        )

        if early_stopping.should_stop:
            LOGGER.info(
                "Early stopping triggered at epoch %d (best epoch=%d, val_loss=%.4f).",
                epoch,
                best_epoch,
                early_stopping.best_loss,
            )
            break

    writer.close()
    if wandb_run is not None:
        wandb_run.finish()
    LOGGER.info(
        "Training complete. Best checkpoint: %s | Metrics log: %s",
        args.checkpoint_dir / "best_model.pt",
        args.metrics_output,
    )


if __name__ == "__main__":
    main()

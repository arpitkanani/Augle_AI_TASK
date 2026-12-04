"""Phase 1.04 & Phase 2.01: OpenCV Preprocessing Pipeline & Custom COCO PyTorch Dataset.

Implements from scratch:
1. OpenCVTransformPipeline:
   - Aspect-preserving letterbox resize via cv2.resize + cv2.copyMakeBorder
   - Unified 2x3 affine matrix augmentations (rotation, scale, translation,
     shear, horizontal flip) via cv2.warpAffine
   - Exact geometric transformation of both bounding boxes and segmentation masks
   - RGB float32 normalization and denormalization helpers
2. COCODetectionDataset & coco_collate_fn:
   - Reads COCO JSON directly without torchvision.datasets wrappers
   - Deterministic train/val split with variable-length target collation
3. Built-in CLI verification (`python dataset.py --verify`) saving side-by-side
   original vs. affine-warped visual checks to artifacts/aug_verify/.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import sys

Path("logs").mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/dataset.log", encoding="utf-8"),
    ],
)
LOGGER = logging.getLogger("pcb_dataset")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def rasterize_coco_polygons(
    polygons: Sequence[Sequence[float]], height: int, width: int
) -> np.ndarray:
    """Rasterize COCO polygon list [[x1, y1, ...], ...] into a binary uint8 mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        if len(poly) < 6 or len(poly) % 2 != 0:
            continue
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask


def _build_affine_matrix(
    width: int,
    height: int,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    tx_frac: float = 0.0,
    ty_frac: float = 0.0,
    shear_deg: float = 0.0,
    flip_h: bool = False,
) -> np.ndarray:
    """Build a single 2x3 affine matrix combining flip, rotation, scale, shear, shift."""
    cx = width / 2.0
    cy = height / 2.0

    # Shift center to origin
    to_origin = np.array(
        [[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    from_origin = np.array(
        [[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    # Optional horizontal flip around center
    flip_mat = np.eye(3, dtype=np.float64)
    if flip_h:
        flip_mat[0, 0] = -1.0

    # Rotation + isotropic scale
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad) * scale
    sin_a = math.sin(rad) * scale
    rot_scale = np.array(
        [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    # Horizontal shear
    shear_tan = math.tan(math.radians(shear_deg))
    shear_mat = np.array(
        [[1.0, shear_tan, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    # Translation
    shift_mat = np.array(
        [
            [1.0, 0.0, tx_frac * width],
            [0.0, 1.0, ty_frac * height],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    combined = shift_mat @ from_origin @ shear_mat @ rot_scale @ flip_mat @ to_origin
    return combined[:2, :]


def _transform_boxes_affine(
    boxes_xyxy: np.ndarray,
    affine_2x3: np.ndarray,
    out_w: int,
    out_h: int,
    min_size_px: float = 4.0,
    min_area_ratio: float = 0.12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform [N, 4] xyxy boxes using a 2x3 affine matrix and return (boxes, keep_mask)."""
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=bool)

    kept_boxes: List[List[float]] = []
    keep_mask = np.zeros(len(boxes_xyxy), dtype=bool)

    for idx, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
        orig_area = max(1e-6, (x2 - x1) * (y2 - y1))
        corners = np.array(
            [
                [x1, y1, 1.0],
                [x2, y1, 1.0],
                [x2, y2, 1.0],
                [x1, y2, 1.0],
            ],
            dtype=np.float64,
        )
        warped = (affine_2x3 @ corners.T).T  # (4, 2)
        wx1 = float(np.clip(warped[:, 0].min(), 0.0, float(out_w)))
        wy1 = float(np.clip(warped[:, 1].min(), 0.0, float(out_h)))
        wx2 = float(np.clip(warped[:, 0].max(), 0.0, float(out_w)))
        wy2 = float(np.clip(warped[:, 1].max(), 0.0, float(out_h)))

        bw = wx2 - wx1
        bh = wy2 - wy1
        if bw < min_size_px or bh < min_size_px:
            continue
        if (bw * bh) / orig_area < min_area_ratio:
            continue

        keep_mask[idx] = True
        kept_boxes.append([wx1, wy1, wx2, wy2])

    if not kept_boxes:
        return np.zeros((0, 4), dtype=np.float32), keep_mask
    return np.array(kept_boxes, dtype=np.float32), keep_mask


class OpenCVTransformPipeline:
    """OpenCV resize, normalization, and affine augmentation for images, boxes & masks."""

    def __init__(
        self,
        target_size: Tuple[int, int] = (512, 512),
        augment: bool = True,
        max_rotate_deg: float = 15.0,
        scale_range: Tuple[float, float] = (0.85, 1.15),
        translate_frac: float = 0.06,
        max_shear_deg: float = 4.0,
        flip_prob: float = 0.5,
        hsv_jitter: bool = True,
        mean: Tuple[float, float, float] = IMAGENET_MEAN,
        std: Tuple[float, float, float] = IMAGENET_STD,
    ) -> None:
        self.target_h, self.target_w = target_size
        self.augment = augment
        self.max_rotate_deg = max_rotate_deg
        self.scale_range = scale_range
        self.translate_frac = translate_frac
        self.max_shear_deg = max_shear_deg
        self.flip_prob = flip_prob
        self.hsv_jitter = hsv_jitter
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)

    def _letterbox(
        self,
        image_bgr: np.ndarray,
        boxes_xyxy: np.ndarray,
        masks: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Aspect-ratio preserving OpenCV resize + border padding."""
        h0, w0 = image_bgr.shape[:2]
        scale = min(self.target_w / float(w0), self.target_h / float(h0))
        new_w = max(1, int(round(w0 * scale)))
        new_h = max(1, int(round(h0 * scale)))

        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=interp)

        pad_w = self.target_w - new_w
        pad_h = self.target_h - new_h
        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top

        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            borderType=cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

        out_boxes = boxes_xyxy.copy().astype(np.float32)
        if len(out_boxes) > 0:
            out_boxes[:, [0, 2]] = out_boxes[:, [0, 2]] * scale + left
            out_boxes[:, [1, 3]] = out_boxes[:, [1, 3]] * scale + top

        out_masks: Optional[np.ndarray] = None
        if masks is not None and len(masks) > 0:
            warped_masks: List[np.ndarray] = []
            for m in masks:
                m_res = cv2.resize(m, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                m_pad = cv2.copyMakeBorder(
                    m_res,
                    top,
                    bottom,
                    left,
                    right,
                    borderType=cv2.BORDER_CONSTANT,
                    value=0,
                )
                warped_masks.append(m_pad)
            out_masks = np.stack(warped_masks, axis=0)

        return padded, out_boxes, out_masks

    @staticmethod
    def _apply_hsv_jitter(image_bgr: np.ndarray) -> np.ndarray:
        """Mild HSV brightness/saturation augmentation using OpenCV."""
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= random.uniform(0.85, 1.15)
        hsv[:, :, 2] *= random.uniform(0.85, 1.15)
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def __call__(
        self,
        image_bgr: np.ndarray,
        boxes_xyxy: np.ndarray,
        labels: np.ndarray,
        masks: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Apply letterbox resize, affine warp (if enabled), and normalization."""
        img, boxes, inst_masks = self._letterbox(image_bgr, boxes_xyxy, masks)
        lbls = labels.copy().astype(np.int64)

        if self.augment:
            if self.hsv_jitter and random.random() < 0.7:
                img = self._apply_hsv_jitter(img)

            angle = random.uniform(-self.max_rotate_deg, self.max_rotate_deg)
            scale = random.uniform(self.scale_range[0], self.scale_range[1])
            tx = random.uniform(-self.translate_frac, self.translate_frac)
            ty = random.uniform(-self.translate_frac, self.translate_frac)
            shear = random.uniform(-self.max_shear_deg, self.max_shear_deg)
            flip_h = random.random() < self.flip_prob

            M = _build_affine_matrix(
                width=self.target_w,
                height=self.target_h,
                angle_deg=angle,
                scale=scale,
                tx_frac=tx,
                ty_frac=ty,
                shear_deg=shear,
                flip_h=flip_h,
            )

            img = cv2.warpAffine(
                img,
                M,
                (self.target_w, self.target_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(114, 114, 114),
            )

            warped_boxes, keep = _transform_boxes_affine(
                boxes, M, self.target_w, self.target_h
            )
            orig_lbls = lbls
            lbls = orig_lbls[keep] if len(orig_lbls) > 0 else orig_lbls

            if inst_masks is not None and len(inst_masks) > 0:
                kept_masks: List[np.ndarray] = []
                tight_boxes: List[List[float]] = []
                valid_lbls: List[int] = []
                warped_ptr = 0
                for idx, m in enumerate(inst_masks):
                    if not keep[idx]:
                        continue
                    fallback_box = warped_boxes[warped_ptr].tolist()
                    warped_ptr += 1

                    if np.any(m > 0):
                        wm = cv2.warpAffine(
                            m,
                            M,
                            (self.target_w, self.target_h),
                            flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0,
                        )
                        ys, xs = np.where(wm > 0)
                        if len(xs) < 16 or len(ys) < 16:
                            continue
                        mx1, mx2 = float(xs.min()), float(xs.max() + 1)
                        my1, my2 = float(ys.min()), float(ys.max() + 1)
                        if (mx2 - mx1) < 4.0 or (my2 - my1) < 4.0:
                            continue
                        kept_masks.append(wm)
                        tight_boxes.append([mx1, my1, mx2, my2])
                    else:
                        kept_masks.append(
                            np.zeros((self.target_h, self.target_w), dtype=np.uint8)
                        )
                        tight_boxes.append(fallback_box)

                    if idx < len(orig_lbls):
                        valid_lbls.append(int(orig_lbls[idx]))

                if kept_masks:
                    inst_masks = np.stack(kept_masks, axis=0)
                    boxes = np.array(tight_boxes, dtype=np.float32)
                    lbls = np.array(valid_lbls, dtype=np.int64)
                else:
                    inst_masks = np.zeros(
                        (0, self.target_h, self.target_w), dtype=np.uint8
                    )
                    boxes = np.zeros((0, 4), dtype=np.float32)
                    lbls = np.zeros((0,), dtype=np.int64)
            else:
                boxes = warped_boxes

        # Normalize BGR -> RGB float32 CHW tensor
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - self.mean) / self.std
        img_tensor = torch.from_numpy(norm.transpose(2, 0, 1)).contiguous().float()

        # Convert xyxy pixel boxes -> normalized [cx, cy, w, h] in [0, 1]
        if len(boxes) > 0:
            boxes_cxcywh = np.zeros_like(boxes, dtype=np.float32)
            boxes_cxcywh[:, 0] = ((boxes[:, 0] + boxes[:, 2]) * 0.5) / self.target_w
            boxes_cxcywh[:, 1] = ((boxes[:, 1] + boxes[:, 3]) * 0.5) / self.target_h
            boxes_cxcywh[:, 2] = (boxes[:, 2] - boxes[:, 0]) / self.target_w
            boxes_cxcywh[:, 3] = (boxes[:, 3] - boxes[:, 1]) / self.target_h
            boxes_xyxy_t = torch.from_numpy(boxes).float()
            boxes_cxcywh_t = torch.from_numpy(boxes_cxcywh).float()
            labels_t = torch.from_numpy(lbls).long()
        else:
            boxes_xyxy_t = torch.zeros((0, 4), dtype=torch.float32)
            boxes_cxcywh_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.long)

        if inst_masks is not None and len(inst_masks) > 0:
            masks_t = torch.from_numpy((inst_masks > 0).astype(np.float32))
        else:
            masks_t = torch.zeros((0, self.target_h, self.target_w), dtype=torch.float32)

        target: Dict[str, torch.Tensor] = {
            "boxes": boxes_cxcywh_t,
            "boxes_xyxy": boxes_xyxy_t,
            "labels": labels_t,
            "masks": masks_t,
        }
        return img_tensor, target


def denormalize_to_bgr(
    img_tensor: torch.Tensor,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert normalized CHW RGB tensor back to uint8 BGR numpy image for visualization."""
    arr = img_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    rgb = np.clip((arr * std_arr + mean_arr) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def draw_detections_bgr(
    image_bgr: np.ndarray,
    boxes_xyxy: Sequence[Sequence[float]],
    labels: Sequence[int],
    class_names: Sequence[str],
    masks: Optional[np.ndarray] = None,
    color: Tuple[int, int, int] = (0, 230, 90),
    prefix: str = "",
) -> np.ndarray:
    """Overlay bounding boxes, class labels, and optional masks onto a BGR image."""
    canvas = image_bgr.copy()
    if masks is not None and len(masks) > 0:
        overlay = canvas.copy()
        for m in masks:
            overlay[m > 0] = (0, 180, 255)
        canvas = cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0)

    for idx, box in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cls_id = int(labels[idx]) if idx < len(labels) else 0
        cls_name = (
            class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
        )
        text = f"{prefix}{cls_name}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            text,
            (x1 + 2, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


class COCODetectionDataset(Dataset):
    """Custom PyTorch Dataset parsing COCO JSON directly from scratch."""

    def __init__(
        self,
        coco_json_path: Path,
        images_dir: Path,
        split: str = "train",
        val_ratio: float = 0.15,
        seed: int = 42,
        transform: Optional[OpenCVTransformPipeline] = None,
    ) -> None:
        super().__init__()
        if split not in ("train", "val", "all"):
            raise ValueError(f"Invalid split '{split}'. Expected 'train', 'val', or 'all'.")

        self.coco_json_path = Path(coco_json_path)
        self.images_dir = Path(images_dir)
        self.transform = transform

        raw = json.loads(self.coco_json_path.read_text(encoding="utf-8"))
        categories = sorted(raw["categories"], key=lambda c: c["id"])
        self.class_names: List[str] = [c["name"] for c in categories]
        self.cat_id_to_idx: Dict[int, int] = {
            c["id"]: idx for idx, c in enumerate(categories)
        }

        anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
        for ann in raw["annotations"]:
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

        all_images = [
            im
            for im in raw["images"]
            if (self.images_dir / im["file_name"]).exists()
        ]
        if not all_images:
            raise FileNotFoundError(
                f"No images from {coco_json_path} found in {images_dir}"
            )

        rng = random.Random(seed)
        indices = list(range(len(all_images)))
        rng.shuffle(indices)

        val_count = max(1, int(round(len(all_images) * val_ratio))) if len(all_images) > 1 else 0
        if split == "val":
            chosen_idx = indices[:val_count]
        elif split == "train":
            chosen_idx = indices[val_count:] if val_count < len(all_images) else indices
        else:
            chosen_idx = indices

        self.samples: List[Dict[str, Any]] = []
        for idx in chosen_idx:
            im_meta = all_images[idx]
            img_id = int(im_meta["id"])
            self.samples.append(
                {
                    "image_meta": im_meta,
                    "annotations": anns_by_img.get(img_id, []),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        sample = self.samples[index]
        im_meta = sample["image_meta"]
        img_path = self.images_dir / im_meta["file_name"]
        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise IOError(f"OpenCV failed to read image: {img_path}")

        h0, w0 = image_bgr.shape[:2]
        boxes_xyxy: List[List[float]] = []
        labels: List[int] = []
        masks_list: List[np.ndarray] = []
        has_any_poly = False

        for ann in sample["annotations"]:
            x, y, bw, bh = [float(v) for v in ann["bbox"]]
            if bw <= 0 or bh <= 0:
                continue
            cls_idx = self.cat_id_to_idx.get(int(ann["category_id"]))
            if cls_idx is None:
                continue
            boxes_xyxy.append([x, y, x + bw, y + bh])
            labels.append(cls_idx)
            polys = ann.get("segmentation", [])
            if isinstance(polys, list) and polys:
                has_any_poly = True
                masks_list.append(rasterize_coco_polygons(polys, h0, w0))
            else:
                masks_list.append(np.zeros((h0, w0), dtype=np.uint8))

        boxes_arr = (
            np.array(boxes_xyxy, dtype=np.float32)
            if boxes_xyxy
            else np.zeros((0, 4), dtype=np.float32)
        )
        labels_arr = (
            np.array(labels, dtype=np.int64)
            if labels
            else np.zeros((0,), dtype=np.int64)
        )
        masks_arr = (
            np.stack(masks_list, axis=0)
            if (has_any_poly and masks_list)
            else None
        )

        if self.transform is not None:
            img_tensor, target = self.transform(
                image_bgr, boxes_arr, labels_arr, masks_arr
            )
        else:
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float()
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "boxes_xyxy": torch.from_numpy(boxes_arr).float(),
                "labels": torch.from_numpy(labels_arr).long(),
                "masks": torch.zeros((0, h0, w0), dtype=torch.float32),
            }

        target["image_id"] = torch.tensor([int(im_meta["id"])], dtype=torch.long)
        return img_tensor, target


def coco_collate_fn(
    batch: Sequence[Tuple[torch.Tensor, Dict[str, Any]]]
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """Collate variable-length object detection targets into a batch."""
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets


def create_dataloaders(
    coco_json_path: Path,
    images_dir: Path,
    image_size: Tuple[int, int] = (512, 512),
    batch_size: int = 8,
    val_ratio: float = 0.15,
    num_workers: int = 0,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Build train and val DataLoaders with OpenCV augmentation on train only."""
    train_tf = OpenCVTransformPipeline(target_size=image_size, augment=True)
    val_tf = OpenCVTransformPipeline(target_size=image_size, augment=False)

    train_ds = COCODetectionDataset(
        coco_json_path=coco_json_path,
        images_dir=images_dir,
        split="train",
        val_ratio=val_ratio,
        seed=seed,
        transform=train_tf,
    )
    val_ds = COCODetectionDataset(
        coco_json_path=coco_json_path,
        images_dir=images_dir,
        split="val",
        val_ratio=val_ratio,
        seed=seed,
        transform=val_tf,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=coco_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=coco_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, train_ds.class_names


def verify_pipeline(
    coco_json_path: Path,
    images_dir: Path,
    output_dir: Path = Path("artifacts/augmentation_check"),
) -> None:
    """Verify COCO DataLoader, OpenCV affine box+mask invariants, and save visual grids."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Geometric mask + bounding box affine invariance unit check
    sample_canvas = np.zeros((360, 480, 3), dtype=np.uint8)
    cv2.rectangle(sample_canvas, (120, 90), (300, 240), (40, 180, 90), -1)
    sample_box = np.array([[120.0, 90.0, 300.0, 240.0]], dtype=np.float32)
    sample_lbl = np.array([1], dtype=np.int64)
    sample_mask = np.zeros((1, 360, 480), dtype=np.uint8)
    sample_mask[0, 90:240, 120:300] = 1

    tf = OpenCVTransformPipeline(target_size=(512, 512), augment=True)
    for trial in range(5):
        img_t, tgt = tf(sample_canvas, sample_box, sample_lbl, sample_mask)
        assert img_t.shape == (3, 512, 512)
        assert tgt["boxes_xyxy"].shape[0] == 1, "Transformed box unexpectedly dropped"
        x1, y1, x2, y2 = tgt["boxes_xyxy"][0].tolist()
        assert 0.0 <= x1 < x2 <= 512.0 and 0.0 <= y1 < y2 <= 512.0
        assert tgt["masks"].shape == (1, 512, 512)
        if trial == 0:
            vis = draw_detections_bgr(
                denormalize_to_bgr(img_t),
                tgt["boxes_xyxy"].numpy(),
                tgt["labels"].numpy(),
                ["pcb_board", "ic_chip"],
                masks=tgt["masks"].numpy(),
            )
            cv2.imwrite(str(output_dir / "affine_mask_box_check.jpg"), vis)

    # 2. Verify real COCO JSON dataset + DataLoader
    train_loader, val_loader, class_names = create_dataloaders(
        coco_json_path=coco_json_path,
        images_dir=images_dir,
        image_size=(512, 512),
        batch_size=4,
    )
    LOGGER.info(
        "DataLoaders ready: train_batches=%d | val_batches=%d | classes=%s",
        len(train_loader),
        len(val_loader),
        class_names,
    )

    images, targets = next(iter(train_loader))
    assert images.ndim == 4 and images.shape[1:] == (3, 512, 512)

    tiles: List[np.ndarray] = []
    for i in range(images.shape[0]):
        bgr = denormalize_to_bgr(images[i])
        vis = draw_detections_bgr(
            bgr,
            targets[i]["boxes_xyxy"].numpy(),
            targets[i]["labels"].numpy(),
            class_names,
            masks=targets[i]["masks"].numpy() if targets[i]["masks"].numel() > 0 else None,
        )
        tiles.append(cv2.resize(vis, (384, 384)))

    grid = np.hstack(tiles)
    grid_path = output_dir / "batch_augmentation_grid.jpg"
    cv2.imwrite(str(grid_path), grid)
    LOGGER.info("Dataset & OpenCV affine verification PASSED. Saved %s", grid_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify custom COCO Dataset & OpenCV pipeline")
    parser.add_argument("--coco-json", type=Path, default=Path("data/annotations_coco.json"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/raw_images"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/augmentation_check"))
    parser.add_argument("--verify", action="store_true", help="Run dataset & affine verification.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.verify or True:
        verify_pipeline(args.coco_json, args.images_dir, args.output_dir)


if __name__ == "__main__":
    main()

"""Phase 3: Agentic RAG Data Auditor with Qdrant, BGE Embeddings & Tool Calling.

Implements:
1. QdrantAuditIndex:
   - Chunks COCO JSON annotations (data/annotations_coco.json) and training
     metrics logs (artifacts/training_metrics.json) into semantic documents
   - Embeds documents locally using BAAI/bge-small-en-v1.5 (SentenceTransformers)
   - Upserts and retrieves vectors via Qdrant (local ./qdrant_db or QDRANT_URL)
2. AuditToolbox:
   - Custom Python tools parsing COCO JSON & training logs directly:
     * compute_bbox_area_statistics
     * detect_suspicious_bboxes
     * analyze_class_imbalance
     * inspect_training_vs_data_health
3. AgenticDataAuditor:
   - Grounded natural-language RAG interface with multi-turn function calling
     via Groq (llama-3.3-70b-versatile) or Google Gemini (gemini-3.8-flash)
   - Built-in --demo showcasing 3 distinct tool-calling audit scenarios and
     --interactive REPL for ad-hoc dataset health queries.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv()

import sys

Path("logs").mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/llm_auditor.log", encoding="utf-8"),
    ],
)
LOGGER = logging.getLogger("pcb_rag_auditor")

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_COLLECTION = "pcb_dataset_audit"


def _prepare_hf_environment() -> None:
    """Clear stale offline flags and sanitize HF_ENDPOINT before loading BGE."""
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        os.environ["HF_HUB_OFFLINE"] = "0"
    if os.environ.get("TRANSFORMERS_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        os.environ["TRANSFORMERS_OFFLINE"] = "0"

    raw_ep = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if raw_ep:
        host = urlparse(raw_ep).hostname or ""
        try:
            socket.getaddrinfo(host, 443)
            os.environ["HF_ENDPOINT"] = raw_ep
        except socket.gaierror:
            LOGGER.warning("HF_ENDPOINT '%s' unreachable; using https://huggingface.co", host)
            os.environ.pop("HF_ENDPOINT", None)
    else:
        os.environ.pop("HF_ENDPOINT", None)


class BGEEmbedder:
    """Local dense embedder powered by BAAI/bge-small-en-v1.5 (SentenceTransformers)."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        _prepare_hf_environment()
        from sentence_transformers import SentenceTransformer

        self.model_name = (
            model_name
            or os.getenv("BGE_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
            or "BAAI/bge-small-en-v1.5"
        )
        hf_token = os.getenv("HF_TOKEN", "").strip() or None
        LOGGER.info("Loading BGE embedding model (%s)...", self.model_name)
        self.model = SentenceTransformer(self.model_name, token=hf_token)
        dim_fn = getattr(
            self.model, "get_embedding_dimension", self.model.get_sentence_embedding_dimension
        )
        self.dimension = int(dim_fn())

    def encode_documents(self, texts: List[str]) -> List[List[float]]:
        vectors = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()

    def encode_query(self, query: str) -> List[float]:
        prefixed = f"{BGE_QUERY_PREFIX}{query}"
        vec = self.model.encode(
            [prefixed], normalize_embeddings=True, show_progress_bar=False
        )[0]
        return vec.tolist()


class HashFallbackEmbedder:
    """Deterministic offline unit-test embedder (used only by --self-test)."""

    def __init__(self, dimension: int = 128) -> None:
        self.dimension = dimension
        self.model_name = "deterministic-hash-test"

    def _embed_one(self, text: str) -> List[float]:
        vec = np.zeros(self.dimension, dtype=np.float32)
        for tok in text.lower().split():
            idx = hash(tok) % self.dimension
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def encode_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]

    def encode_query(self, query: str) -> List[float]:
        return self._embed_one(query)


@dataclass
class AuditDocument:
    """Chunked document with metadata stored in Qdrant."""

    doc_id: str
    doc_type: str
    title: str
    text: str
    metadata: Dict[str, Any]


def build_audit_documents(
    coco_json_path: Path, metrics_json_path: Path
) -> List[AuditDocument]:
    """Chunk COCO JSON annotations and training metrics into retrieval documents."""
    if not coco_json_path.exists():
        raise FileNotFoundError(f"COCO JSON not found: {coco_json_path}")

    coco = json.loads(coco_json_path.read_text(encoding="utf-8"))
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"]}
    annotations = coco["annotations"]

    docs: List[AuditDocument] = []
    class_counts: Counter[str] = Counter()
    class_areas: Dict[str, List[float]] = {name: [] for name in categories.values()}
    class_rel_areas: Dict[str, List[float]] = {name: [] for name in categories.values()}
    class_aspects: Dict[str, List[float]] = {name: [] for name in categories.values()}
    class_images: Dict[str, set[int]] = {name: set() for name in categories.values()}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = {iid: [] for iid in images}

    small_outliers: List[str] = []
    for ann in annotations:
        iid = int(ann["image_id"])
        cname = categories.get(int(ann["category_id"]), "unknown")
        im = images.get(iid, {"width": 1, "height": 1, "file_name": f"img_{iid}"})
        img_area = max(1.0, float(im["width"]) * float(im["height"]))
        x, y, bw, bh = [float(v) for v in ann["bbox"]]
        area = float(ann["area"])
        rel_pct = (area / img_area) * 100.0
        aspect = max(bw / max(1e-6, bh), bh / max(1e-6, bw))

        class_counts[cname] += 1
        class_areas.setdefault(cname, []).append(area)
        class_rel_areas.setdefault(cname, []).append(rel_pct)
        class_aspects.setdefault(cname, []).append(aspect)
        class_images.setdefault(cname, set()).add(iid)
        anns_by_img.setdefault(iid, []).append(ann)

        if rel_pct < 0.25 or area < 5000.0:
            small_outliers.append(
                f"ann_id={ann['id']} ({cname}) in {im['file_name']}: "
                f"area={area:.1f}px^2 ({rel_pct:.3f}% of image), bbox={[round(v, 1) for v in ann['bbox']]}"
            )

    # 1. Global overview chunk
    max_cnt = max(class_counts.values()) if class_counts else 0
    min_cnt = min(class_counts.values()) if class_counts else 0
    imb_ratio = round(max_cnt / max(1, min_cnt), 2)
    empty_imgs = [im["file_name"] for iid, im in images.items() if not anns_by_img.get(iid)]

    overview_text = (
        f"Dataset Overview: {len(images)} images, {len(annotations)} total annotations across "
        f"{len(categories)} categories ({', '.join(categories.values())}). "
        f"Class counts: {dict(class_counts)}. Max-to-min class imbalance ratio: {imb_ratio}x. "
        f"Images with zero annotations: {len(empty_imgs)}."
    )
    docs.append(
        AuditDocument(
            doc_id="dataset_overview",
            doc_type="overview",
            title="COCO Dataset Overview",
            text=overview_text,
            metadata={"doc_type": "overview", "num_images": len(images)},
        )
    )

    # 2. Per-category statistical chunks
    for cname in categories.values():
        areas = class_areas.get(cname, [])
        rels = class_rel_areas.get(cname, [])
        aspects = class_aspects.get(cname, [])
        if areas:
            cat_text = (
                f"Category '{cname}': count={class_counts[cname]} annotations across "
                f"{len(class_images[cname])}/{len(images)} images. "
                f"Pixel area min={min(areas):.1f}, median={float(np.median(areas)):.1f}, "
                f"mean={float(np.mean(areas)):.1f}, max={max(areas):.1f} px^2. "
                f"Relative image area mean={float(np.mean(rels)):.2f}% (min={min(rels):.3f}%). "
                f"Mean aspect ratio={float(np.mean(aspects)):.2f} (max={max(aspects):.2f})."
            )
        else:
            cat_text = f"Category '{cname}': 0 annotations."
        docs.append(
            AuditDocument(
                doc_id=f"category_{cname}",
                doc_type="category_stats",
                title=f"Category Stats: {cname}",
                text=cat_text,
                metadata={"doc_type": "category_stats", "category": cname},
            )
        )

    # 3. Anomaly digest chunks
    if small_outliers:
        for i in range(0, len(small_outliers), 12):
            batch = small_outliers[i : i + 12]
            docs.append(
                AuditDocument(
                    doc_id=f"small_outliers_{i // 12 + 1}",
                    doc_type="anomaly_digest",
                    title="Small / Outlier Bounding Boxes Digest",
                    text=(
                        "Suspiciously small bounding boxes (<0.25% of image or <5000 px^2): "
                        + " | ".join(batch)
                    ),
                    metadata={"doc_type": "anomaly_digest"},
                )
            )

    # 4. Per-image grouped chunks (5 images per chunk -> ~33 chunks covering all 165 images)
    img_list = sorted(images.values(), key=lambda x: x["id"])
    for i in range(0, len(img_list), 5):
        group = img_list[i : i + 5]
        lines: List[str] = []
        for im in group:
            iid = int(im["id"])
            im_anns = anns_by_img.get(iid, [])
            cls_summary = Counter(
                categories.get(int(a["category_id"]), "unknown") for a in im_anns
            )
            min_a = min((a["area"] for a in im_anns), default=0.0)
            max_a = max((a["area"] for a in im_anns), default=0.0)
            lines.append(
                f"Image {im['file_name']} (id={iid}, {im['width']}x{im['height']}): "
                f"{len(im_anns)} boxes {dict(cls_summary)}, area_range=[{min_a:.1f}, {max_a:.1f}]"
            )
        docs.append(
            AuditDocument(
                doc_id=f"images_chunk_{i // 5 + 1}",
                doc_type="image_batch",
                title=f"Image Annotations Batch {i // 5 + 1}",
                text=" ; ".join(lines),
                metadata={
                    "doc_type": "image_batch",
                    "start_id": group[0]["id"],
                    "end_id": group[-1]["id"],
                },
            )
        )

    # 5. Training metrics chunks (from Phase 2)
    if metrics_json_path.exists():
        m = json.loads(metrics_json_path.read_text(encoding="utf-8"))
        history = m.get("history", [])
        first_ep = history[0] if history else {}
        best_ep = next((h for h in history if h.get("epoch") == m.get("best_epoch")), {})
        last_ep = history[-1] if history else {}

        train_summary = (
            f"Training Summary: model={m.get('model_name')} "
            f"({m.get('trainable_parameters', 0):,} params) on {m.get('device')}, "
            f"image_size={m.get('image_size')}, batch_size={m.get('batch_size')}, "
            f"epochs_completed={m.get('epochs_completed')}, best_epoch={m.get('best_epoch')}, "
            f"best_val_loss={m.get('best_val_loss')}, early_stopped={m.get('early_stopped')}. "
            f"Epoch 1 train_loss={first_ep.get('train', {}).get('total_loss')} -> "
            f"Final train_loss={last_ep.get('train', {}).get('total_loss')}. "
            f"Val matched IoU improved from {first_ep.get('val', {}).get('mean_matched_iou')} "
            f"to {best_ep.get('val', {}).get('mean_matched_iou')} at best epoch; "
            f"Val F1@0.5={best_ep.get('val', {}).get('f1_05')}."
        )
        docs.append(
            AuditDocument(
                doc_id="training_summary",
                doc_type="training_summary",
                title="Custom CNN Training Summary",
                text=train_summary,
                metadata={"doc_type": "training_summary"},
            )
        )

        for i in range(0, len(history), 5):
            ep_slice = history[i : i + 5]
            ep_lines = [
                f"Epoch {e['epoch']}: lr={e['lr']}, train_loss={e['train']['total_loss']} "
                f"(obj={e['train']['obj_loss']}, box={e['train']['box_loss']}, cls={e['train']['cls_loss']}), "
                f"val_loss={e['val']['total_loss']}, val_iou={e['val']['mean_matched_iou']}, "
                f"val_f1={e['val']['f1_05']}, is_best={e['is_best']}"
                for e in ep_slice
            ]
            docs.append(
                AuditDocument(
                    doc_id=f"training_epochs_{ep_slice[0]['epoch']}_{ep_slice[-1]['epoch']}",
                    doc_type="training_epochs",
                    title=f"Training Epochs {ep_slice[0]['epoch']}-{ep_slice[-1]['epoch']}",
                    text=" | ".join(ep_lines),
                    metadata={"doc_type": "training_epochs"},
                )
            )
    else:
        LOGGER.warning("Training metrics log not found at %s; ingesting COCO only.", metrics_json_path)

    return docs


class QdrantAuditIndex:
    """Manages chunk embedding (BGE) and vector storage/retrieval in Qdrant."""

    def __init__(
        self,
        embedder: Any,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        self.embedder = embedder
        self.collection_name = collection_name

        qdrant_url = os.getenv("QDRANT_URL", "").strip()
        qdrant_key = os.getenv("QDRANT_API_KEY", "").strip() or None
        qdrant_path = os.getenv("QDRANT_PATH", "./qdrant_db").strip() or "./qdrant_db"

        if qdrant_url:
            LOGGER.info("Connecting to remote Qdrant at %s", qdrant_url)
            self.client = QdrantClient(url=qdrant_url, api_key=qdrant_key)
        else:
            Path(qdrant_path).mkdir(parents=True, exist_ok=True)
            LOGGER.info("Using local persistent Qdrant at %s", qdrant_path)
            self.client = QdrantClient(path=qdrant_path)

    def ingest(self, documents: List[AuditDocument]) -> int:
        """Recreate collection and upsert BGE-embedded chunks into Qdrant."""
        if not documents:
            return 0

        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.embedder.dimension,
                distance=Distance.COSINE,
            ),
        )

        texts = [d.text for d in documents]
        vectors = self.embedder.encode_documents(texts)

        points: List[PointStruct] = []
        for doc, vec in zip(documents, vectors):
            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.doc_id))
            points.append(
                PointStruct(
                    id=point_uuid,
                    vector=vec,
                    payload={
                        "doc_id": doc.doc_id,
                        "doc_type": doc.doc_type,
                        "title": doc.title,
                        "text": doc.text,
                        **doc.metadata,
                    },
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        LOGGER.info(
            "Ingested %d chunks into Qdrant collection '%s' (embedder=%s, dim=%d).",
            len(points),
            self.collection_name,
            self.embedder.model_name,
            self.embedder.dimension,
        )
        return len(points)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve top-k grounded chunks from Qdrant for a natural-language query."""
        if not self.client.collection_exists(self.collection_name):
            raise RuntimeError(
                f"Qdrant collection '{self.collection_name}' does not exist. Run with --ingest first."
            )
        q_vec = self.embedder.encode_query(query)
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=q_vec,
            limit=top_k,
        )
        results: List[Dict[str, Any]] = []
        for pt in resp.points:
            payload = pt.payload or {}
            results.append(
                {
                    "doc_id": payload.get("doc_id", ""),
                    "doc_type": payload.get("doc_type", ""),
                    "title": payload.get("title", ""),
                    "score": round(float(pt.score), 4),
                    "text": payload.get("text", ""),
                }
            )
        return results

    def close(self) -> None:
        """Close Qdrant client cleanly before Python interpreter shutdown."""
        try:
            self.client.close()
        except Exception:
            pass


class AuditToolbox:
    """Custom Python analytical tools invoked by the LLM over COCO JSON & training logs."""

    def __init__(self, coco_json_path: Path, metrics_json_path: Path) -> None:
        self.coco_json_path = Path(coco_json_path)
        self.metrics_json_path = Path(metrics_json_path)
        self._coco = json.loads(self.coco_json_path.read_text(encoding="utf-8"))
        self._cat_map: Dict[int, str] = {
            int(c["id"]): c["name"] for c in self._coco["categories"]
        }
        self._img_map: Dict[int, Dict[str, Any]] = {
            int(im["id"]): im for im in self._coco["images"]
        }

    def compute_bbox_area_statistics(
        self, category_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """Parse COCO JSON and compute pixel & relative bounding box area statistics."""
        target_cat = category_name.strip().lower() if category_name else None
        areas_px: List[float] = []
        rel_pcts: List[float] = []
        per_cat: Dict[str, List[float]] = {}

        for ann in self._coco["annotations"]:
            cname = self._cat_map.get(int(ann["category_id"]), "unknown")
            if target_cat and cname.lower() != target_cat:
                continue
            im = self._img_map.get(int(ann["image_id"]), {"width": 1, "height": 1})
            img_area = max(1.0, float(im["width"]) * float(im["height"]))
            area = float(ann["area"])
            areas_px.append(area)
            rel_pcts.append((area / img_area) * 100.0)
            per_cat.setdefault(cname, []).append(area)

        if not areas_px:
            return {
                "category_filter": target_cat or "all",
                "count": 0,
                "message": "No annotations matched the requested category.",
            }

        arr = np.array(areas_px, dtype=np.float64)
        rel_arr = np.array(rel_pcts, dtype=np.float64)
        by_category_summary = {
            k: {
                "count": len(v),
                "min_px": round(float(min(v)), 2),
                "median_px": round(float(np.median(v)), 2),
                "mean_px": round(float(np.mean(v)), 2),
                "max_px": round(float(max(v)), 2),
            }
            for k, v in sorted(per_cat.items())
        }
        return {
            "category_filter": target_cat or "all",
            "total_boxes": int(len(arr)),
            "pixel_area": {
                "min": round(float(arr.min()), 2),
                "p10": round(float(np.percentile(arr, 10)), 2),
                "median": round(float(np.median(arr)), 2),
                "mean": round(float(arr.mean()), 2),
                "p90": round(float(np.percentile(arr, 90)), 2),
                "max": round(float(arr.max()), 2),
            },
            "relative_image_area_pct": {
                "min": round(float(rel_arr.min()), 4),
                "median": round(float(np.median(rel_arr)), 4),
                "mean": round(float(rel_arr.mean()), 4),
                "max": round(float(rel_arr.max()), 4),
            },
            "by_category": by_category_summary,
        }

    def detect_suspicious_bboxes(
        self,
        min_area_px: float = 5000.0,
        min_relative_area_pct: float = 0.25,
        max_aspect_ratio: float = 6.0,
        limit: int = 15,
    ) -> Dict[str, Any]:
        """Identify suspiciously small, sliver-aspect, or boundary-violating boxes."""
        flagged: List[Dict[str, Any]] = []
        reason_counts: Counter[str] = Counter()

        for ann in self._coco["annotations"]:
            im = self._img_map.get(int(ann["image_id"]))
            if im is None:
                continue
            img_w, img_h = float(im["width"]), float(im["height"])
            img_area = max(1.0, img_w * img_h)
            x, y, bw, bh = [float(v) for v in ann["bbox"]]
            area = float(ann["area"])
            rel_pct = (area / img_area) * 100.0
            aspect = max(bw / max(1e-6, bh), bh / max(1e-6, bw))

            reasons: List[str] = []
            if area < min_area_px:
                reasons.append(f"small_px_area(<{min_area_px:.0f})")
            if rel_pct < min_relative_area_pct:
                reasons.append(f"tiny_relative_area(<{min_relative_area_pct:.2f}%)")
            if aspect > max_aspect_ratio:
                reasons.append(f"extreme_aspect_ratio(>{max_aspect_ratio:.1f})")
            if x < 0 or y < 0 or x + bw > img_w + 1e-2 or y + bh > img_h + 1e-2:
                reasons.append("out_of_bounds")

            if reasons:
                for r in reasons:
                    reason_counts[r.split("(")[0]] += 1
                flagged.append(
                    {
                        "annotation_id": int(ann["id"]),
                        "image_id": int(ann["image_id"]),
                        "file_name": im["file_name"],
                        "category": self._cat_map.get(int(ann["category_id"]), "unknown"),
                        "bbox_xywh": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
                        "area_px": round(area, 2),
                        "relative_area_pct": round(rel_pct, 4),
                        "aspect_ratio": round(aspect, 2),
                        "reasons": reasons,
                    }
                )

        flagged.sort(key=lambda item: item["relative_area_pct"])
        return {
            "thresholds": {
                "min_area_px": min_area_px,
                "min_relative_area_pct": min_relative_area_pct,
                "max_aspect_ratio": max_aspect_ratio,
            },
            "total_flagged": len(flagged),
            "flagged_pct_of_dataset": round(
                (len(flagged) / max(1, len(self._coco["annotations"]))) * 100.0, 2
            ),
            "reason_breakdown": dict(reason_counts),
            "top_suspicious_boxes": flagged[:limit],
        }

    def analyze_class_imbalance(
        self, imbalance_threshold: float = 3.0
    ) -> Dict[str, Any]:
        """Compute per-class distribution, Gini index, and imbalance ratios."""
        counts: Counter[str] = Counter()
        img_sets: Dict[str, set[int]] = {name: set() for name in self._cat_map.values()}
        for cname in self._cat_map.values():
            counts[cname] = 0

        for ann in self._coco["annotations"]:
            cname = self._cat_map.get(int(ann["category_id"]), "unknown")
            counts[cname] += 1
            img_sets.setdefault(cname, set()).add(int(ann["image_id"]))

        total_anns = max(1, sum(counts.values()))
        total_imgs = max(1, len(self._img_map))
        max_count = max(counts.values()) if counts else 0
        min_nonzero = min((c for c in counts.values() if c > 0), default=1)

        # Gini coefficient of class counts
        vals = sorted(counts.values())
        n = len(vals)
        gini = 0.0
        if n > 0 and sum(vals) > 0:
            cum = sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(vals))
            gini = cum / (n * sum(vals))

        breakdown: List[Dict[str, Any]] = []
        minority_classes: List[str] = []
        for cname, cnt in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
            ratio_vs_max = round(max_count / max(1, cnt), 2)
            is_minority = ratio_vs_max >= imbalance_threshold
            if is_minority:
                minority_classes.append(cname)
            breakdown.append(
                {
                    "category": cname,
                    "annotation_count": cnt,
                    "share_pct": round((cnt / total_anns) * 100.0, 2),
                    "image_coverage_pct": round(
                        (len(img_sets.get(cname, set())) / total_imgs) * 100.0, 2
                    ),
                    "imbalance_ratio_vs_majority": ratio_vs_max,
                    "is_minority_under_threshold": is_minority,
                }
            )

        return {
            "total_annotations": sum(counts.values()),
            "total_images": len(self._img_map),
            "max_to_min_imbalance_ratio": round(max_count / max(1, min_nonzero), 2),
            "gini_coefficient": round(gini, 4),
            "minority_classes": minority_classes,
            "class_breakdown": breakdown,
        }

    def inspect_training_vs_data_health(self) -> Dict[str, Any]:
        """Correlate Phase 2 training curves with Phase 1 dataset characteristics."""
        if not self.metrics_json_path.exists():
            return {"error": f"Training metrics file missing: {self.metrics_json_path}"}

        m = json.loads(self.metrics_json_path.read_text(encoding="utf-8"))
        history = m.get("history", [])
        if not history:
            return {"error": "Training metrics history is empty."}

        first = history[0]
        last = history[-1]
        best = next(
            (h for h in history if h.get("epoch") == m.get("best_epoch")), last
        )
        imbalance = self.analyze_class_imbalance()
        area_stats = self.compute_bbox_area_statistics()

        return {
            "model_name": m.get("model_name"),
            "trainable_parameters": m.get("trainable_parameters"),
            "device": m.get("device"),
            "epochs_completed": m.get("epochs_completed"),
            "best_epoch": m.get("best_epoch"),
            "early_stopped": m.get("early_stopped"),
            "loss_trajectory": {
                "epoch1_train_loss": first["train"]["total_loss"],
                "final_train_loss": last["train"]["total_loss"],
                "epoch1_val_loss": first["val"]["total_loss"],
                "best_val_loss": best["val"]["total_loss"],
                "final_val_loss": last["val"]["total_loss"],
            },
            "detection_metrics": {
                "epoch1_val_iou": first["val"]["mean_matched_iou"],
                "best_val_iou": best["val"]["mean_matched_iou"],
                "best_val_f1_05": best["val"]["f1_05"],
                "max_val_f1_05_seen": max(h["val"]["f1_05"] for h in history),
            },
            "data_health_factors": {
                "max_imbalance_ratio": imbalance["max_to_min_imbalance_ratio"],
                "minority_classes": imbalance["minority_classes"],
                "median_box_area_px": area_stats["pixel_area"]["median"],
                "min_box_area_px": area_stats["pixel_area"]["min"],
            },
        }

    def tool_schemas_openai(self) -> List[Dict[str, Any]]:
        """OpenAI/Groq JSON tool declarations."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "compute_bbox_area_statistics",
                    "description": (
                        "Parse the COCO JSON annotations and compute exact pixel area and "
                        "relative image area statistics, optionally filtered by category_name."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "category_name": {
                                "type": "string",
                                "description": (
                                    "Optional category filter: pcb_board, ic_chip, "
                                    "capacitor, resistor, or connector."
                                ),
                            }
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "detect_suspicious_bboxes",
                    "description": (
                        "Identify suspiciously small, sliver-aspect, or out-of-bounds "
                        "bounding boxes in the COCO JSON dataset."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "min_area_px": {
                                "type": "number",
                                "description": "Minimum pixel area threshold (default 5000).",
                            },
                            "min_relative_area_pct": {
                                "type": "number",
                                "description": "Minimum relative image area % (default 0.25).",
                            },
                            "max_aspect_ratio": {
                                "type": "number",
                                "description": "Maximum allowed aspect ratio (default 6.0).",
                            },
                            "limit": {
                                "type": "integer",
                                "description": "Max suspicious boxes to return (default 15).",
                            },
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "analyze_class_imbalance",
                    "description": (
                        "Compute exact annotation counts, share %, image coverage, Gini "
                        "coefficient, and imbalance ratios across all COCO categories."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "imbalance_threshold": {
                                "type": "number",
                                "description": "Ratio vs majority class to flag minority (default 3.0).",
                            }
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "inspect_training_vs_data_health",
                    "description": (
                        "Inspect CustomResidualDetector training metrics alongside dataset "
                        "imbalance and scale statistics to diagnose convergence and F1."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                    },
                },
            },
        ]

    def tool_schemas_gemini(self) -> List[Dict[str, Any]]:
        """Gemini Interactions API flat function tool declarations."""
        return [
            {"type": "function", **item["function"]}
            for item in self.tool_schemas_openai()
        ]

    def execute(self, name: str, arguments: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Dispatch a tool call safely and return JSON-serializable dict."""
        args = arguments or {}
        dispatch: Dict[str, Callable[..., Dict[str, Any]]] = {
            "compute_bbox_area_statistics": self.compute_bbox_area_statistics,
            "detect_suspicious_bboxes": self.detect_suspicious_bboxes,
            "analyze_class_imbalance": self.analyze_class_imbalance,
            "inspect_training_vs_data_health": self.inspect_training_vs_data_health,
        }
        if name not in dispatch:
            return {"error": f"Unknown tool: {name}"}
        try:
            return dispatch[name](**args)
        except Exception as exc:
            return {"error": f"Tool '{name}' failed: {exc}"}


class AgenticDataAuditor:
    """Grounded RAG + multi-turn Python Tool Calling auditor over Qdrant."""

    SYSTEM_PROMPT = (
        "You are a senior ML Data Quality & Computer Vision Auditor. "
        "You receive retrieved semantic chunks from a Qdrant vector store indexing a COCO PCB "
        "dataset and PyTorch training logs, PLUS access to custom Python analytical tools. "
        "Whenever a question asks for exact bounding box areas, suspiciously small boxes, "
        "class imbalance, or training metric correlations, ALWAYS call the relevant Python "
        "tools first rather than guessing numbers. NEVER invent example image IDs or mock JSON; "
        "cite ONLY exact doc_ids from Qdrant and exact fields/values returned by the Python tools."
    )

    def __init__(
        self,
        index: QdrantAuditIndex,
        toolbox: AuditToolbox,
        provider: str = "auto",
        top_k: int = 5,
    ) -> None:
        self.index = index
        self.toolbox = toolbox
        self.top_k = top_k
        self.provider = self._resolve_provider(provider)

    @staticmethod
    def _resolve_provider(provider: str) -> str:
        has_groq = bool(os.getenv("GROQ_API_KEY", "").strip())
        has_gemini = bool(os.getenv("GEMINI_API_KEY", "").strip())
        has_azure = bool(
            os.getenv("AZURE_OPENAI_API_KEY", "").strip()
            and os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
        )
        if provider == "auto":
            if has_groq:
                return "groq"
            if has_gemini:
                return "gemini"
            if has_azure:
                return "azure"
            raise EnvironmentError(
                "Set GROQ_API_KEY, GEMINI_API_KEY, or AZURE_OPENAI_* in .env to run the LLM auditor."
            )
        if provider == "groq" and not has_groq:
            raise EnvironmentError("GROQ_API_KEY must be set in .env for --provider groq.")
        if provider == "gemini" and not has_gemini:
            raise EnvironmentError("GEMINI_API_KEY must be set in .env for --provider gemini.")
        if provider == "azure" and not has_azure:
            raise EnvironmentError(
                "AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT must be set in .env for --provider azure."
            )
        return provider

    @staticmethod
    def _candidate_groq_models(client: Any) -> List[str]:
        """Discover active chat/tool-calling models on the user's Groq account."""
        preferred = [
            "openai/gpt-oss-120b",
            "qwen/qwen3.8-27b",
            "qwen/qwen3-32b",
            "openai/gpt-oss-20b",
            "meta-llama/llama-4-maverick-17b-128e-instruct",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "llama-3.1-8b-instant",
        ]
        env_model = os.getenv("GROQ_MODEL", "").strip()
        try:
            listed = [
                m.id
                for m in client.models.list().data
                if not any(
                    bad in m.id.lower()
                    for bad in ("whisper", "tts", "guard", "orpheus", "playai", "embed")
                )
            ]
        except Exception:
            listed = []

        ordered: List[str] = []
        if env_model:
            ordered.append(env_model)
        for p in preferred:
            if (not listed or p in listed) and p not in ordered:
                ordered.append(p)
        for m_id in listed:
            if m_id not in ordered:
                ordered.append(m_id)
        return ordered or preferred

    def _run_groq(
        self, user_query: str, context_block: str, max_turns: int = 5
    ) -> Tuple[str, List[Dict[str, Any]]]:
        from groq import Groq

        client = Groq(api_key=os.getenv("GROQ_API_KEY", "").strip())
        candidate_models = self._candidate_groq_models(client)
        last_err: Optional[Exception] = None

        for model in candidate_models[:5]:
            messages: List[Dict[str, Any]] = [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Retrieved Qdrant Context:\n{context_block}\n\n"
                        f"User Question: {user_query}"
                    ),
                },
            ]
            tool_trace: List[Dict[str, Any]] = []
            try:
                for _ in range(max_turns):
                    resp = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        tools=self.toolbox.tool_schemas_openai(),
                        tool_choice="auto",
                        temperature=0.1,
                        max_tokens=2500,
                    )
                    msg = resp.choices[0].message
                    if not msg.tool_calls:
                        return (msg.content or "").strip(), tool_trace

                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.content or "",
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in msg.tool_calls
                            ],
                        }
                    )

                    for tc in msg.tool_calls:
                        try:
                            parsed_args = json.loads(tc.function.arguments or "{}")
                        except json.JSONDecodeError:
                            parsed_args = {}
                        result = self.toolbox.execute(tc.function.name, parsed_args)
                        tool_trace.append(
                            {
                                "tool": tc.function.name,
                                "args": parsed_args,
                                "result": result,
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(result),
                            }
                        )

                return "Max tool-calling turns reached.", tool_trace
            except Exception as exc:
                last_err = exc
                LOGGER.warning("Groq model '%s' failed (%s); trying next active model...", model, exc)

        raise RuntimeError(f"Groq failed across models {candidate_models[:5]}: {last_err}")

    def _run_gemini(
        self, user_query: str, context_block: str, max_turns: int = 5
    ) -> Tuple[str, List[Dict[str, Any]]]:
        from google import genai

        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", "").strip())
        model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
        history: List[Dict[str, Any]] = [
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"{self.SYSTEM_PROMPT}\n\n"
                            f"Retrieved Qdrant Context:\n{context_block}\n\n"
                            f"User Question: {user_query}"
                        ),
                    }
                ],
            }
        ]
        tool_trace: List[Dict[str, Any]] = []
        gemini_tools = self.toolbox.tool_schemas_gemini()

        for _ in range(max_turns):
            interaction = client.interactions.create(
                model=model,
                store=False,
                input=history,
                tools=gemini_tools,
            )
            for step in interaction.steps:
                history.append(step.model_dump())

            fc_steps = [s for s in interaction.steps if s.type == "function_call"]
            if not fc_steps:
                return (interaction.output_text or "").strip(), tool_trace

            for fc in fc_steps:
                args = dict(fc.arguments or {})
                result = self.toolbox.execute(fc.name, args)
                tool_trace.append({"tool": fc.name, "args": args, "result": result})
                history.append(
                    {
                        "type": "function_result",
                        "name": fc.name,
                        "call_id": fc.id,
                        "result": [{"type": "text", "text": json.dumps(result)}],
                    }
                )

        return "Max tool-calling turns reached.", tool_trace

    def _run_azure(
        self,
        user_query: str,
        context_block: str,
        max_turns: int = 5,
        max_budget_usd: float = 0.50,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        from openai import AzureOpenAI

        client = AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY", "").strip(),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", "").strip(),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview").strip(),
        )
        deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.4-nano").strip()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Retrieved Qdrant Context:\n{context_block}\n\n"
                    f"User Question: {user_query}"
                ),
            },
        ]
        tool_trace: List[Dict[str, Any]] = []
        total_in = 0
        total_out = 0

        for _ in range(max_turns):
            est_cost = (total_in / 1_000_000.0) * 0.20 + (total_out / 1_000_000.0) * 1.25
            if est_cost >= max_budget_usd:
                raise RuntimeError(f"Azure safety budget guard (${max_budget_usd:.2f}) reached.")

            resp = client.chat.completions.create(
                model=deployment,
                messages=messages,
                tools=self.toolbox.tool_schemas_openai(),
                tool_choice="auto",
                max_completion_tokens=1500,
            )
            if resp.usage is not None:
                total_in += resp.usage.prompt_tokens or 0
                total_out += resp.usage.completion_tokens or 0

            msg = resp.choices[0].message
            if not msg.tool_calls:
                est_cost = (total_in / 1_000_000.0) * 0.20 + (total_out / 1_000_000.0) * 1.25
                LOGGER.info(
                    "Azure (%s) query usage | in=%d | out=%d | est_cost=$%.6f USD",
                    deployment,
                    total_in,
                    total_out,
                    est_cost,
                )
                return (msg.content or "").strip(), tool_trace

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )
            for tc in msg.tool_calls:
                try:
                    parsed_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    parsed_args = {}
                result = self.toolbox.execute(tc.function.name, parsed_args)
                tool_trace.append(
                    {"tool": tc.function.name, "args": parsed_args, "result": result}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    }
                )

        return "Max tool-calling turns reached.", tool_trace

    def ask(self, query: str) -> Dict[str, Any]:
        """Retrieve Qdrant chunks, run LLM + tool calling, and return structured audit."""
        chunks = self.index.search(query, top_k=self.top_k)
        context_block = "\n".join(
            f"- [{c['doc_id']} | score={c['score']}] {c['text']}" for c in chunks
        )

        providers = [self.provider]
        if self.provider == "groq" and os.getenv("GEMINI_API_KEY", "").strip():
            providers.append("gemini")
        elif self.provider == "gemini" and os.getenv("GROQ_API_KEY", "").strip():
            providers.append("groq")

        last_err: Optional[Exception] = None
        for prov in providers:
            try:
                if prov == "groq":
                    answer, trace = self._run_groq(query, context_block)
                elif prov == "azure":
                    answer, trace = self._run_azure(query, context_block)
                else:
                    answer, trace = self._run_gemini(query, context_block)
                return {
                    "query": query,
                    "provider": prov,
                    "retrieved_chunks": chunks,
                    "tool_calls": trace,
                    "answer": answer,
                }
            except Exception as exc:
                last_err = exc
                LOGGER.warning("Provider '%s' failed (%s); trying fallback if any...", prov, exc)

        raise RuntimeError(f"All configured LLM providers failed: {last_err}")


def print_audit_report(res: Dict[str, Any], scenario_label: str = "") -> None:
    """Pretty-print RAG retrieval, tool calls, and LLM answer to stdout and log file."""
    header = f" {scenario_label} " if scenario_label else " AUDIT REPORT "
    lines: List[str] = [
        "",
        "=" * 80,
        f"{header:=^80}",
        f"Query ({res['provider']}): {res['query']}",
        "",
        "Retrieved Qdrant Chunks:",
    ]
    for c in res["retrieved_chunks"]:
        lines.append(f"  - [{c['doc_id']} | cos={c['score']}] {c['title']}")
    lines.append("")
    lines.append("Python Tool Calls Executed:")
    if not res["tool_calls"]:
        lines.append("  (none)")
    for idx, tc in enumerate(res["tool_calls"], start=1):
        preview = json.dumps(tc["result"])
        if len(preview) > 280:
            preview = preview[:280] + "..."
        lines.append(f"  {idx}. {tc['tool']}({tc['args']}) -> {preview}")
    lines.append("")
    lines.append("Auditor Answer:")
    lines.append(res["answer"])
    lines.append("=" * 80)

    report = "\n".join(lines)
    print(report)
    with Path("logs/llm_auditor.log").open("a", encoding="utf-8") as log_f:
        log_f.write(report + "\n")


def run_demo(auditor: AgenticDataAuditor) -> None:
    """Execute 3 distinct RAG + tool-calling scenarios required by Phase 3."""
    scenarios = [
        (
            "SCENARIO 1: Suspicious Bounding Boxes & Area Outliers",
            (
                "Audit our COCO dataset for suspiciously small or extreme-aspect-ratio "
                "bounding boxes (below 5000 px^2 or 0.25% of image area, or aspect ratio > 6). "
                "Use the Python tools to list exact counts and top affected images."
            ),
        ),
        (
            "SCENARIO 2: Class Imbalance & Category Area Distribution",
            (
                "Analyze class imbalance across all 5 PCB categories (pcb_board, ic_chip, "
                "capacitor, resistor, connector) and compare bounding box area statistics "
                "for resistor vs pcb_board."
            ),
        ),
        (
            "SCENARIO 3: Training Metrics vs. Dataset Quality Diagnosis",
            (
                "Inspect our CustomResidualDetector training metrics (loss trajectory, "
                "val_iou, val_f1) alongside dataset health. Why did val_iou reach 0.573 "
                "while val_f1 stayed near 0.02, and what dataset fixes should we prioritize?"
            ),
        ),
    ]
    for title, prompt in scenarios:
        res = auditor.ask(prompt)
        print_audit_report(res, scenario_label=title)


def run_offline_self_test(coco_json: Path, metrics_json: Path) -> None:
    """Verify Qdrant chunking, indexing, retrieval, and all 4 Python tools offline."""
    LOGGER.info("Running offline Phase 3 self-test (Qdrant + chunking + 4 tools)...")
    docs = build_audit_documents(coco_json, metrics_json)
    assert len(docs) >= 6, f"Expected >=6 chunks, got {len(docs)}"

    toolbox = AuditToolbox(coco_json, metrics_json)
    area_res = toolbox.compute_bbox_area_statistics()
    small_res = toolbox.detect_suspicious_bboxes()
    imb_res = toolbox.analyze_class_imbalance()
    train_res = toolbox.inspect_training_vs_data_health()

    assert area_res["total_boxes"] > 0
    assert "total_flagged" in small_res
    assert imb_res["max_to_min_imbalance_ratio"] >= 1.0
    assert "loss_trajectory" in train_res or "error" in train_res

    # Test Qdrant in-memory indexing + retrieval
    os.environ.pop("QDRANT_URL", None)
    test_client = QdrantClient(location=":memory:")
    embedder = HashFallbackEmbedder(dimension=128)
    idx = QdrantAuditIndex.__new__(QdrantAuditIndex)
    idx.embedder = embedder
    idx.collection_name = "self_test_col"
    idx.client = test_client

    count = idx.ingest(docs)
    hits = idx.search("class imbalance resistor pcb_board", top_k=3)
    assert count == len(docs) and len(hits) == 3

    LOGGER.info(
        "Offline Phase 3 self-test PASSED | chunks=%d | total_boxes=%d | flagged_boxes=%d | imbalance=%.2fx",
        count,
        area_res["total_boxes"],
        small_res["total_flagged"],
        imb_res["max_to_min_imbalance_ratio"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3: Agentic RAG Data Auditor (Qdrant + BGE + Tool Calling)"
    )
    parser.add_argument("--coco-json", type=Path, default=Path("data/annotations_coco.json"))
    parser.add_argument(
        "--metrics-json", type=Path, default=Path("artifacts/training_metrics.json")
    )
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    parser.add_argument(
        "--provider",
        type=str,
        default="auto",
        choices=["auto", "groq", "gemini", "azure"],
        help="LLM backend for RAG + tool calling (default: auto picks groq, gemini, or azure).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Chunk COCO JSON & training metrics, embed with BGE, and index in Qdrant.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run 3 scripted tool-calling & RAG audit scenarios.",
    )
    parser.add_argument("--query", type=str, default="", help="Run a single RAG query.")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive natural-language audit CLI.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline Qdrant + tool-execution verification without external LLM APIs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_offline_self_test(args.coco_json, args.metrics_json)
        return

    embedder = BGEEmbedder()
    index = QdrantAuditIndex(embedder=embedder, collection_name=args.collection)
    try:
        if args.ingest:
            docs = build_audit_documents(args.coco_json, args.metrics_json)
            index.ingest(docs)

        if not (args.demo or args.query or args.interactive):
            if args.ingest:
                LOGGER.info("Ingestion complete. Pass --demo, --query, or --interactive to audit.")
                return
            args.demo = True

        toolbox = AuditToolbox(args.coco_json, args.metrics_json)
        auditor = AgenticDataAuditor(
            index=index,
            toolbox=toolbox,
            provider=args.provider,
            top_k=args.top_k,
        )

        if args.demo:
            run_demo(auditor)

        if args.query:
            res = auditor.ask(args.query)
            print_audit_report(res, scenario_label="CUSTOM AUDIT QUERY")

        if args.interactive:
            print("\nInteractive PCB Data Auditor ready (type 'exit' to quit).")
            while True:
                try:
                    q = input("\nAudit Query> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not q or q.lower() in ("exit", "quit"):
                    break
                res = auditor.ask(q)
                print_audit_report(res, scenario_label="INTERACTIVE AUDIT")
    finally:
        index.close()


if __name__ == "__main__":
    main()

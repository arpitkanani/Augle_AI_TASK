# Problem Statement, Requirements & End-to-End Architecture

## 1. The Problem We Are Solving

Manual dataset creation is slow and expensive, yet training a computer vision model from raw web images fails if:
1. Images are low-resolution, duplicated, or corrupted.
2. Annotations do not follow a strict machine-readable standard (COCO JSON).
3. Geometric data augmentations (rotation, scaling, flipping) desynchronize images from their bounding boxes and masks.
4. Training is blind (no loss/IoU tracking, no visual check of augmented samples, no handling of class imbalance).
5. Dataset defects (tiny boxes, extreme class skew, bad labels) go unnoticed during training.

**Goal of this project:** Build an **end-to-end, self-auditing vision pipeline** from scratch for **Printed Circuit Board (PCB) & Electronic Component Detection** across 5 classes (`pcb_board`, `ic_chip`, `capacitor`, `resistor`, `connector`):
- **Phase 1:** Automatically scrape ≥ 150 high-resolution images with Playwright, zero-shot annotate them into strict COCO JSON, and validate schema + geometry.
- **Phase 2:** Preprocess images, boxes, and masks mathematically with OpenCV, build a custom PyTorch `Dataset`/`DataLoader`, design a **custom CNN from scratch** (no ResNet/off-the-shelf backbones), train it with a manual PyTorch loop, and log metrics + augmented images to TensorBoard / W&B.
- **Phase 3:** Build an **Agentic RAG Data Auditor** (`llm_auditor.py`) using Qdrant + `BAAI/bge-small-en-v1.5` embeddings + Python tool calling to audit dataset health and explain training behavior.

---

## 2. Evaluation Criteria Mapping (from Assignment PDF)

| Criterion | Weight | How Our Codebase Addresses It |
| :--- | :---: | :--- |
| **Data Engineering & Geometry** | **25%** | Exact 2×3 OpenCV affine matrix applied consistently to images, 4 box corners, and masks; strict `jsonschema` + `pycocotools` COCO JSON validation. |
| **Deep Learning Architecture** | **30%** | Custom `CustomResidualDetector` (7×7 stem, 4 residual stages with skip connections, bi-scale FPN-lite fusion), positive-normalized Focal + GIoU + inverse-frequency CE loss, manual loop with `grad_clip`, `CosineAnnealingLR`, and `EarlyStopping`. |
| **LLM & Agentic Logic** | **25%** | *(Upcoming Phase 3)* Qdrant vector store with `BAAI/bge-small-en-v1.5`, grounded RAG retrieval over COCO JSON + training metrics, and custom Python tools for area & class imbalance auditing. |
| **Software Engineering** | **20%** | Clean decoupled classes/functions, PEP-8 style, type hints, pinned `requirements.txt`, `.gitignore` hygiene, and deterministic seeds. |

---

## 3. End-to-End Pipeline Diagram

```mermaid
flowchart LR
    A["collect_and_annotate.py<br/>Playwright + Grounding DINO"] --> B["data/raw_images/ (165 imgs)<br/>data/annotations_coco.json (548 boxes)"]
    B --> C["dataset.py<br/>OpenCV Affine + Custom Dataset"]
    C --> D["train.py<br/>CustomResidualDetector + Manual Loop"]
    D --> E["checkpoints/best_model.pt<br/>runs/ (TensorBoard)<br/>artifacts/training_metrics.json"]
    B --> F["llm_auditor.py (Phase 3)<br/>Qdrant + BGE + Tool Calling"]
    E --> F
```

---

## 4. Interview Talking Points: Why These Tech Choices?

- **Why PCB & Electronic Components?** PCBs naturally contain multi-scale objects—large boards (`pcb_board`), medium chips/connectors (`ic_chip`, `connector`), and tiny passive components (`capacitor`, `resistor`)—which produces realistic class imbalance (`209` vs `12`) for Phase 3's auditor to diagnose.
- **Why Grounding DINO (`IDEA-Research/grounding-dino-tiny`) by default?** It is an open-source foundational vision-language detector (matching PDF Phase 1.02 directly), costs **$0.00**, avoids API rate limits/credit burn, and caches weights in `~/.cache/huggingface/` outside git.
- **Why Custom Residual CNN + Anchor-Free Grid Head?** Gives full control over receptive field (`7×7` stem), gradient flow (`ResidualBlock` skip connections), and multi-scale fusion (Stage 3 + Stage 4) without touching pre-built `torchvision.models`.
- **Why Qdrant + `BAAI/bge-small-en-v1.5` (Phase 3)?** Qdrant runs locally with zero server setup (`./qdrant_db`) while supporting metadata filtering, and `BAAI/bge-small-en-v1.5` provides strong local semantic embeddings at zero API cost.

# Phase 3 Explainer: Agentic RAG Data Auditor (`llm_auditor.py`)

## 1. What We Do in Phase 3
In [llm_auditor.py](file:///D:/Augle_AI_Task/llm_auditor.py), we build an **Agentic RAG Data Auditor** that combines semantic retrieval over dataset/training documents with live Python tool execution:
1. **Ingest & Chunk:** Parses `data/annotations_coco.json` (165 images, 548 annotations) and `artifacts/training_metrics.json` (25 training epochs) into semantic chunks.
2. **Embed & Store:** Embeds all chunks locally using **`BAAI/bge-small-en-v1.5`** (`SentenceTransformer`) and stores them in **Qdrant** (`./qdrant_db` local persistent store or `QDRANT_URL`).
3. **Grounded RAG + Python Tool Calling:** Lets users query dataset health in natural language while giving the LLM (`Groq` `llama-3.3-70b-versatile` or `Gemini` `gemini-3.8-flash`) custom Python tools to compute exact JSON statistics rather than hallucinating numbers.

---

## 2. How We Do It (Code Architecture)

### Step A — Structured Chunking (`build_audit_documents`)
Instead of dumping a giant raw 9,400-line JSON file into one prompt, `build_audit_documents` creates 5 typed chunk groups:
- `overview`: Global counts, class distribution, max-to-min imbalance ratio, empty-image count.
- `category_stats` (5 chunks): Per-class annotation count, image coverage, pixel area distribution, mean aspect ratio.
- `anomaly_digest`: Pre-flagged small/outlier bounding boxes (`<0.25%` image area or `<5000 px²`).
- `image_batch` (33 chunks, 5 images each): Covers every image in the 165-image dataset (`file_name`, resolution, box count, area range).
- `training_summary` & `training_epochs`: Model architecture stats, best epoch, loss curve, IoU/F1 progression.

### Step B — BGE Embeddings + Qdrant Vector Store (`BGEEmbedder`, `QdrantAuditIndex`)
- **Embedding Model:** `BAAI/bge-small-en-v1.5` (384 dimensions, normalized L2 embeddings for cosine similarity).
- **BGE Query Prefix:** Uses the official BGE retrieval prefix `"Represent this sentence for searching relevant passages: "` on queries while embedding document chunks unprefixed.
- **Qdrant Storage:** Uses `QdrantClient(path="./qdrant_db")` by default (zero Docker/server setup) with `Distance.COSINE` and deterministic UUIDv5 point IDs (`doc_id`).

### Step C — Custom Python Tools (`AuditToolbox`)
1. `compute_bbox_area_statistics(category_name)`: Parses COCO JSON directly to compute min/p10/median/mean/p90/max pixel area and relative image area %.
2. `detect_suspicious_bboxes(min_area_px, min_relative_area_pct, max_aspect_ratio, limit)`: Flags tiny boxes, extreme aspect-ratio slivers, or out-of-bounds boxes with exact `annotation_id`, `image_id`, and `file_name`.
3. `analyze_class_imbalance(imbalance_threshold)`: Computes class counts, share %, image coverage %, Gini coefficient, and imbalance ratio vs. majority class.
4. `inspect_training_vs_data_health()`: Reads `artifacts/training_metrics.json` alongside COCO JSON to correlate `val_loss` / `val_iou` / `val_f1` with class imbalance and box scales.

### Step D — Multi-Turn Agentic Loop (`AgenticDataAuditor`)
- Retrieves top-k (`k=5`) Qdrant chunks for each user question.
- Sends retrieved context + JSON tool schemas to Groq (`llama-3.3-70b-versatile`) or Gemini (`gemini-3.8-flash`).
- Executes every `tool_call` / `function_call` locally in Python, feeds the exact JSON output back into the conversation, and repeats until the model synthesizes a grounded answer citing both retrieved `doc_id`s and exact tool metrics.

---

## 3. Why We Designed It This Way

| Design Decision | Why It Matters |
| :--- | :--- |
| **RAG + Tool Calling Together (Not RAG Alone)** | Vector search excels at retrieving semantic context (which images/epochs are relevant), whereas LLMs cannot accurately compute medians, Gini coefficients, or bounding box areas across 548 JSON objects via text alone—Python tools guarantee exact math. |
| **`BAAI/bge-small-en-v1.5` + Local Qdrant** | Runs 100% locally on CPU at `$0.00` API cost with fast 384-dim cosine search and zero external database setup. |
| **3 Distinct Demo Scenarios (`--demo`)** | Satisfies and exceeds the PDF's ≥ 2 tool-call scenario requirement: (1) suspiciously small/sliver boxes, (2) class imbalance & area comparison, and (3) training convergence vs. data quality diagnosis. |

---

## 4. Expected Outputs
- Persistent Qdrant database under `./qdrant_db`
- Terminal trace showing retrieved Qdrant chunks (`doc_id` + cosine score), executed Python tool calls (`compute_bbox_area_statistics`, `detect_suspicious_bboxes`, `analyze_class_imbalance`, `inspect_training_vs_data_health`), and grounded engineering recommendations.

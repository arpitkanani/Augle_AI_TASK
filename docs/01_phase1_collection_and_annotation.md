# Phase 1 Explainer: Automated Collection & Zero-Shot Annotation (`collect_and_annotate.py`)

## 1. What We Do in Phase 1
In [collect_and_annotate.py](file:///D:/Augle_AI_Task/collect_and_annotate.py), we automate dataset creation from raw web pages to a validated COCO JSON dataset:
1. Scrape **≥ 150 high-resolution PCB images** (`>= 640×480`) using Playwright browser automation.
2. Run **zero-shot object detection** (without manually drawing a single box) across 5 target classes: `pcb_board`, `ic_chip`, `capacitor`, `resistor`, and `connector`.
3. Export annotations strictly in **COCO JSON** format and validate schema + geometry compliance before Phase 2.

---

## 2. How We Do It (Step-by-Step Code Architecture)

### Step A — Browser Automation (`PlaywrightPCBScraper`)
- **Tooling:** `playwright.async_api` driving headless Chromium with a realistic `User-Agent` and viewport (`1440×900`).
- **Multi-Source Extraction:**
  - `_collect_bing_image_urls`: Queries Bing Images with `qft=+filterui:imagesize-large`, scrolls to load results, and parses the JSON payload inside `a.iusc[m]` to extract direct full-resolution `"murl"` image links.
  - `_collect_wikimedia_category_urls`: Fallback scraper targeting MediaWiki category galleries (`Category:Printed_circuit_boards`, `Category:Motherboards`, etc.), upgrading `/thumb/` URLs via `_upgrade_wikimedia_url` to full original resolution.
  - `_collect_openverse_urls`: Additional open-license fallback.
- **Quality & Deduplication Gates (`_download_and_validate`):**
  - Rejects files `< 10 KB` or corrupted bytes that fail `PIL.Image.open(...).convert("RGB")`.
  - Computes **SHA-256** hash of raw bytes to eliminate duplicate images across queries.
  - Enforces minimum resolution (`width >= 640` and `height >= 480`).
  - Persists every downloaded image as `pcb_0001.jpg ...` in `data/raw_images/` and logs provenance in `data/scrape_manifest.json` (allowing safe resume).

### Step B — Zero-Shot Auto-Labeling (`BaseAnnotator` Hierarchy)
- **Default Backend (`GroundingDINOAnnotator`):**
  - Loads open-source HuggingFace `IDEA-Research/grounding-dino-tiny` (+ optional `facebook/sam-vit-base` for pixel masks converted to COCO polygons via `cv2.findContours` + `cv2.approxPolyDP` in `mask_to_coco_polygons`).
  - Queries the image with text prompts `[["pcb board", "ic chip", "capacitor", "resistor", "connector"]]`.
  - Maps raw text outputs to canonical class IDs (`1..5`) via `normalize_label` and clamps pixel boxes `[x, y, w, h]` strictly within `[0, img_w] × [0, img_h]` via `xyxy_to_coco_bbox`.
- **Optional API Backends (with safety guards):**
  - `GeminiAnnotator` (`google-genai`), `GroqAnnotator` (`qwen/qwen3.8-27b`), `HybridAnnotator` (`gemini -> groq -> grounding_dino`), and `AzureOpenAIAnnotator` (`gpt-5.4-nano`, guarded behind `--confirm-paid-azure` + `--max-budget-usd`).
- **Incremental Resume Cache (`append_annotation_cache`):**
  - Appends each image's detections immediately to `data/.annotation_cache_<backend>.jsonl` so interrupted runs resume without recomputing completed images.

### Step C — COCO JSON Structuring & Validation (`annotate_and_build_coco`, `validate_coco_json`)
- Outputs `data/annotations_coco.json` containing all 5 required top-level COCO keys: `info`, `licenses`, `categories`, `images`, and `annotations`.
- `validate_coco_json` verifies:
  1. JSON Schema compliance via `jsonschema.validate(..., COCO_JSON_SCHEMA)`.
  2. Unique `image_id` and `annotation_id` values, and matching `(width, height)` on disk.
  3. Geometric bounds (`w > 0`, `h > 0`, `x >= 0`, `y >= 0`, `x + w <= width`, `y + h <= height`, `area > 0`).
  4. Native load compatibility with `pycocotools.coco.COCO`.
- `render_sample_grid` saves a 12-tile annotated visual grid (`artifacts/annotation_preview_grid.jpg` / `artifacts/phase1_sample_grid.jpg`) for human inspection.

---

## 3. Why We Designed It This Way

| Design Decision | Why It Matters |
| :--- | :--- |
| **Parsing `a.iusc[m]` on Bing Images + Wikimedia Categories** | Single-page React apps like Unsplash/MediaSearch often block bots or serve tiny thumbnails (`< 400px`). Extracting `murl` with `imagesize-large` reliably yields high-res photos without paid APIs. |
| **SHA-256 Deduplication** | Different search queries return identical photos under different URLs; deduplicating prevents train/val data leakage in Phase 2. |
| **Grounding DINO as Default (`$0.00`)** | Satisfies the PDF's open-source foundational model requirement while guaranteeing zero accidental cloud API spend. |
| **Strict Bounds + `pycocotools` Validation** | Even a 1-pixel negative coordinate or zero-area box crashes downstream training losses (`GIoU`) and `pycocotools` evaluators. |

---

## 4. Actual Output Achieved on Your Machine

Running `--scrape-only` followed by `--skip-scrape --annotator grounding_dino` produced:
- **Scraped Images:** `165` unique high-resolution PCB images saved to `data/raw_images/` (`data/scrape_manifest.json`).
- **COCO Dataset (`data/annotations_coco.json`):**
  - `valid`: `true`
  - `num_images`: `165`
  - `num_annotations`: `548`
  - `class_distribution`: `pcb_board: 209`, `ic_chip: 155`, `capacitor: 104`, `connector: 68`, `resistor: 12`
  - `area_min`: `3453.45` px², `area_median`: `415842.09` px², `area_max`: `9261800.15` px²
  - `warnings`: `[]`
- **Visual Grid:** Saved and inspected at `artifacts/phase1_sample_grid.jpg` (confirming tight alignment on ICs, capacitors, connectors, resistors, and boards).

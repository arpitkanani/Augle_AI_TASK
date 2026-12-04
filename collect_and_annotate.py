"""Phase 1: Automated High-Resolution PCB Collection & Zero-Shot COCO Annotation.

Implements:
1. Async Playwright web scraper collecting >= 150 high-resolution PCB and
   electronic component images with PIL decode verification and SHA-256 dedup.
2. Pluggable zero-shot auto-labeling backends:
   - HuggingFace open-source Grounding DINO (+ optional SAM masks, default: $0.00)
   - Google Gemini free-tier multimodal object detection (google-genai)
   - Groq free-tier multimodal vision (qwen/qwen3.8-27b)
   - Hybrid free API + Grounding DINO fallback mode
   - Optional Azure OpenAI (gpt-5.4-nano, requires --confirm-paid-azure guard)
3. Strict COCO JSON generation, JSON Schema + pycocotools validation, and a
   visual inspection grid saved to artifacts/phase1_sample_grid.jpg.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import random
import re
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote_plus

import cv2
import jsonschema
import numpy as np
import requests
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from pycocotools.coco import COCO
from tqdm import tqdm

load_dotenv()

Path("logs").mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/collect_and_annotate.log", encoding="utf-8"),
    ],
)
LOGGER = logging.getLogger("pcb_data_pipeline")

# Deterministic target categories (1-indexed per COCO convention)
TARGET_CATEGORIES: List[Dict[str, Any]] = [
    {"id": 1, "name": "pcb_board", "supercategory": "electronics"},
    {"id": 2, "name": "ic_chip", "supercategory": "electronics"},
    {"id": 3, "name": "capacitor", "supercategory": "electronics"},
    {"id": 4, "name": "resistor", "supercategory": "electronics"},
    {"id": 5, "name": "connector", "supercategory": "electronics"},
]

CATEGORY_NAME_TO_ID: Dict[str, int] = {
    cat["name"]: cat["id"] for cat in TARGET_CATEGORIES
}
CATEGORY_ID_TO_NAME: Dict[int, str] = {
    cat["id"]: cat["name"] for cat in TARGET_CATEGORIES
}

# Normalize varied zero-shot model labels into the 5 canonical classes
LABEL_SYNONYMS: Dict[str, str] = {
    "pcb": "pcb_board",
    "pcb board": "pcb_board",
    "pcb_board": "pcb_board",
    "circuit board": "pcb_board",
    "printed circuit board": "pcb_board",
    "motherboard": "pcb_board",
    "logic board": "pcb_board",
    "ic": "ic_chip",
    "ic chip": "ic_chip",
    "ic_chip": "ic_chip",
    "integrated circuit": "ic_chip",
    "microchip": "ic_chip",
    "microcontroller": "ic_chip",
    "processor": "ic_chip",
    "chip": "ic_chip",
    "capacitor": "capacitor",
    "electrolytic capacitor": "capacitor",
    "ceramic capacitor": "capacitor",
    "smd capacitor": "capacitor",
    "resistor": "resistor",
    "smd resistor": "resistor",
    "through hole resistor": "resistor",
    "connector": "connector",
    "pin header": "connector",
    "header": "connector",
    "port": "connector",
    "usb port": "connector",
    "socket": "connector",
    "terminal block": "connector",
}

PCB_SEARCH_QUERIES: List[str] = [
    "printed circuit board macro",
    "electronic circuit board components",
    "motherboard pcb close up",
    "arduino circuit board capacitors resistors",
    "integrated circuit chip pcb",
    "power supply circuit board",
    "microcontroller circuit board solder",
    "graphics card pcb components",
    "amplifier circuit board",
    "electronics circuit board top view",
]

WIKIMEDIA_PCB_CATEGORIES: List[str] = [
    "Category:Printed_circuit_boards",
    "Category:Motherboards",
    "Category:Integrated_circuits",
    "Category:Capacitors",
    "Category:Resistors",
    "Category:Electronic_connectors",
    "Category:Arduino",
    "Category:Raspberry_Pi",
]

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

COCO_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["info", "licenses", "images", "annotations", "categories"],
    "properties": {
        "info": {"type": "object"},
        "licenses": {"type": "array"},
        "categories": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["id", "name", "supercategory"],
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "name": {"type": "string", "minLength": 1},
                    "supercategory": {"type": "string"},
                },
            },
        },
        "images": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["id", "file_name", "width", "height"],
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "file_name": {"type": "string", "minLength": 1},
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                },
            },
        },
        "annotations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "id",
                    "image_id",
                    "category_id",
                    "bbox",
                    "area",
                    "iscrowd",
                    "segmentation",
                ],
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "image_id": {"type": "integer", "minimum": 1},
                    "category_id": {"type": "integer", "minimum": 1},
                    "bbox": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number"},
                    },
                    "area": {"type": "number", "exclusiveMinimum": 0},
                    "iscrowd": {"type": "integer", "enum": [0, 1]},
                    "segmentation": {"type": "array"},
                },
            },
        },
    },
}


@dataclass
class Detection:
    """Single detected object in pixel coordinates."""

    label: str
    bbox_xywh: List[float]  # [x, y, width, height] in pixels
    score: float = 1.0
    segmentation: List[List[float]] = field(default_factory=list)


@dataclass
class TokenUsageStats:
    """Tracks token counts and Azure gpt-5.4-nano estimated USD cost."""

    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    requests_count: int = 0

    # Azure OpenAI Global Standard pricing for gpt-5.4-nano ($ per 1M tokens)
    INPUT_PRICE_PER_M: float = 0.20
    CACHED_PRICE_PER_M: float = 0.02
    OUTPUT_PRICE_PER_M: float = 1.25

    def add(self, prompt: int, completion: int, cached: int = 0) -> None:
        self.prompt_tokens += max(0, prompt)
        self.cached_tokens += max(0, cached)
        self.completion_tokens += max(0, completion)
        self.requests_count += 1

    @property
    def total_cost_usd(self) -> float:
        uncached_in = max(0, self.prompt_tokens - self.cached_tokens)
        in_cost = (uncached_in / 1_000_000.0) * self.INPUT_PRICE_PER_M
        cached_cost = (self.cached_tokens / 1_000_000.0) * self.CACHED_PRICE_PER_M
        out_cost = (self.completion_tokens / 1_000_000.0) * self.OUTPUT_PRICE_PER_M
        return in_cost + cached_cost + out_cost


def normalize_label(raw_label: str) -> Optional[str]:
    """Map raw zero-shot text labels onto our canonical 5 PCB classes."""
    cleaned = re.sub(r"[^a-z0-9_ ]+", " ", raw_label.lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned in LABEL_SYNONYMS:
        return LABEL_SYNONYMS[cleaned]
    for key, canonical in LABEL_SYNONYMS.items():
        if key in cleaned:
            return canonical
    return None


def encode_image_b64(
    image_path: Path, max_dim: int = 1280
) -> Tuple[str, int, int]:
    """Load an image, resize for API efficiency if huge, return (b64_jpg, orig_w, orig_h)."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        scale = min(1.0, max_dim / float(max(orig_w, orig_h)))
        if scale < 1.0:
            new_size = (max(1, int(orig_w * scale)), max(1, int(orig_h * scale)))
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
        return b64_str, orig_w, orig_h


def norm1000_to_coco_bbox(
    box_2d: Sequence[float], img_w: int, img_h: int, min_side: float = 4.0
) -> Optional[List[float]]:
    """Convert [ymin, xmin, ymax, xmax] in [0, 1000] to clipped pixel [x, y, w, h]."""
    if len(box_2d) != 4:
        return None
    ymin, xmin, ymax, xmax = [float(v) for v in box_2d]
    x1 = max(0.0, min(float(img_w), (xmin / 1000.0) * img_w))
    y1 = max(0.0, min(float(img_h), (ymin / 1000.0) * img_h))
    x2 = max(0.0, min(float(img_w), (xmax / 1000.0) * img_w))
    y2 = max(0.0, min(float(img_h), (ymax / 1000.0) * img_h))
    w = x2 - x1
    h = y2 - y1
    if w < min_side or h < min_side:
        return None
    return [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)]


def xyxy_to_coco_bbox(
    box_xyxy: Sequence[float], img_w: int, img_h: int, min_side: float = 4.0
) -> Optional[List[float]]:
    """Convert pixel [xmin, ymin, xmax, ymax] to clipped COCO [x, y, w, h]."""
    if len(box_xyxy) != 4:
        return None
    x1 = max(0.0, min(float(img_w), float(box_xyxy[0])))
    y1 = max(0.0, min(float(img_h), float(box_xyxy[1])))
    x2 = max(0.0, min(float(img_w), float(box_xyxy[2])))
    y2 = max(0.0, min(float(img_h), float(box_xyxy[3])))
    w = x2 - x1
    h = y2 - y1
    if w < min_side or h < min_side:
        return None
    return [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)]


def mask_to_coco_polygons(mask: np.ndarray, min_area: float = 16.0) -> List[List[float]]:
    """Extract COCO polygon lists [x1, y1, x2, y2, ...] from a binary mask."""
    uint8_mask = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        uint8_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons: List[List[float]] = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        epsilon = 0.005 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        flat = approx.reshape(-1, 2).astype(float).flatten().tolist()
        if len(flat) >= 6:
            polygons.append([round(v, 2) for v in flat])
    return polygons


def polygon_area(poly: Sequence[float]) -> float:
    """Shoelace formula for a flat [x1, y1, x2, y2, ...] polygon."""
    if len(poly) < 6 or len(poly) % 2 != 0:
        return 0.0
    xs = np.array(poly[0::2], dtype=np.float64)
    ys = np.array(poly[1::2], dtype=np.float64)
    return float(
        0.5 * abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))
    )


class PlaywrightPCBScraper:
    """Async Playwright scraper collecting high-resolution PCB images."""

    SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".webp")

    def __init__(
        self,
        output_dir: Path,
        manifest_path: Path,
        target_count: int = 165,
        min_width: int = 640,
        min_height: int = 480,
        headless: bool = True,
    ) -> None:
        self.output_dir = output_dir
        self.manifest_path = manifest_path
        self.target_count = target_count
        self.min_width = min_width
        self.min_height = min_height
        self.headless = headless
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _upgrade_wikimedia_url(url: str) -> str:
        """Convert small Wikimedia thumbnail URLs into original high-res URLs."""
        if "upload.wikimedia.org" not in url:
            return url
        if "/thumb/" in url:
            # e.g. .../commons/thumb/a/bc/File.jpg/320px-File.jpg -> .../commons/a/bc/File.jpg
            without_thumb = url.replace("/thumb/", "/", 1)
            original = re.sub(r"/[^/]+$", "", without_thumb)
            return original
        return url

    @staticmethod
    def _upgrade_unsplash_url(url: str) -> str:
        """Ensure Unsplash photo URLs request high resolution (>=1280px wide)."""
        if "images.unsplash.com/photo-" not in url:
            return url
        base = url.split("?")[0]
        return f"{base}?w=1280&q=85&auto=format&fit=crop"

    def _load_existing_manifest(self) -> Tuple[List[Dict[str, Any]], set[str], set[str]]:
        """Resume safely if images were already downloaded."""
        records: List[Dict[str, Any]] = []
        seen_hashes: set[str] = set()
        seen_urls: set[str] = set()

        if self.manifest_path.exists():
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                for rec in data.get("images", []):
                    img_path = self.output_dir / rec["file_name"]
                    if img_path.exists():
                        records.append(rec)
                        seen_hashes.add(rec["sha256"])
                        seen_urls.add(rec["source_url"])
            except Exception as exc:
                LOGGER.warning("Could not parse existing manifest: %s", exc)

        # Also hash any manually placed images in output_dir
        known_files = {r["file_name"] for r in records}
        for path in sorted(self.output_dir.iterdir()):
            if path.suffix.lower() not in self.SUPPORTED_EXTS:
                continue
            if path.name in known_files:
                continue
            try:
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen_hashes:
                    continue
                with Image.open(io.BytesIO(raw)) as img:
                    w, h = img.size
                if w >= self.min_width and h >= self.min_height:
                    records.append(
                        {
                            "file_name": path.name,
                            "source_url": f"local://{path.name}",
                            "source_site": "local",
                            "query": "existing",
                            "width": w,
                            "height": h,
                            "sha256": digest,
                        }
                    )
                    seen_hashes.add(digest)
            except Exception:
                continue

        return records, seen_hashes, seen_urls

    async def _collect_wikimedia_category_urls(
        self, page: Any, category: str
    ) -> List[str]:
        """Scrape high-resolution image URLs from Wikimedia Commons category galleries."""
        cat_url = f"https://commons.wikimedia.org/wiki/{category}"
        urls: List[str] = []
        try:
            await page.goto(cat_url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(1200)
            raw_srcs = await page.evaluate(
                """() => {
                    const out = [];
                    document.querySelectorAll('li.gallerybox img, .mw-category-generated img').forEach(img => {
                        const s = img.getAttribute('src') || img.getAttribute('data-src') || '';
                        if (s.includes('upload.wikimedia.org')) out.push(s);
                    });
                    return out;
                }"""
            )
            for src in raw_srcs:
                full = src if src.startswith("http") else f"https:{src}"
                lower = full.lower().split("?")[0]
                if any(
                    lower.endswith(ext)
                    for ext in (".svg", ".svg.png", ".tif", ".tiff", ".webm", ".ogv", ".gif")
                ):
                    continue
                if "/thumb/" in full or any(lower.endswith(ext) for ext in self.SUPPORTED_EXTS):
                    urls.append(self._upgrade_wikimedia_url(full))
        except Exception as exc:
            LOGGER.warning("Wikimedia category scrape failed for '%s': %s", category, exc)
        return list(dict.fromkeys(urls))

    async def _collect_bing_image_urls(
        self, page: Any, query: str, max_scrolls: int = 4
    ) -> List[str]:
        """Scrape high-resolution original image URLs from Bing Images (imagesize-large)."""
        search_url = (
            "https://www.bing.com/images/search"
            f"?q={quote_plus(query)}&qft=+filterui:imagesize-large&form=IRFLTR"
        )
        urls: List[str] = []
        try:
            await page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(1500)
            for _ in range(max_scrolls):
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await page.wait_for_timeout(900)
                see_more = page.locator(".btn_seemore")
                if await see_more.count() > 0:
                    try:
                        await see_more.first.click(timeout=1500)
                        await page.wait_for_timeout(1000)
                    except Exception:
                        pass

            raw_murls = await page.evaluate(
                """() => {
                    const out = [];
                    document.querySelectorAll('a.iusc').forEach(el => {
                        const m = el.getAttribute('m');
                        if (!m) return;
                        try {
                            const parsed = JSON.parse(m);
                            if (parsed.murl && parsed.murl.startsWith('http')) {
                                out.push(parsed.murl);
                            }
                        } catch (e) {}
                    });
                    return out;
                }"""
            )
            for url in raw_murls:
                lower = url.lower().split("?")[0]
                if any(lower.endswith(ext) for ext in (".svg", ".gif", ".ico")):
                    continue
                urls.append(url)
        except Exception as exc:
            LOGGER.warning("Bing Images scrape failed for '%s': %s", query, exc)
        return list(dict.fromkeys(urls))

    async def _collect_openverse_urls(
        self, page: Any, query: str, max_scrolls: int = 3
    ) -> List[str]:
        """Use Playwright to scrape open-licensed image URLs from Openverse."""
        search_url = f"https://openverse.org/search/image?q={quote_plus(query)}"
        urls: List[str] = []
        try:
            await page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(1800)
            for _ in range(max_scrolls):
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await page.wait_for_timeout(900)

            raw_srcs = await page.evaluate(
                """() => {
                    const out = [];
                    document.querySelectorAll('img').forEach(img => {
                        const s = img.currentSrc || img.getAttribute('src') || '';
                        if (s.startsWith('http') && !s.includes('openverse.org/static')) {
                            out.push(s);
                        }
                    });
                    return out;
                }"""
            )
            urls.extend(raw_srcs)
        except Exception as exc:
            LOGGER.warning("Openverse scrape failed for '%s': %s", query, exc)
        return list(dict.fromkeys(urls))

    async def _download_and_validate(
        self,
        context: Any,
        url: str,
        site: str,
        query: str,
        index_num: int,
        seen_hashes: set[str],
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Download image bytes, verify RGB decode + resolution + SHA-256 uniqueness."""
        raw_bytes: Optional[bytes] = None
        headers = {
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        }
        try:
            resp = await context.request.get(url, headers=headers, timeout=20000)
            if resp.ok:
                raw_bytes = await resp.body()
        except Exception:
            raw_bytes = None

        if raw_bytes is None:
            try:
                r = requests.get(url, headers=headers, timeout=15)
                if r.status_code == 200:
                    raw_bytes = r.content
            except Exception:
                return None, "http_error"

        if not raw_bytes or len(raw_bytes) < 10_000:
            return None, "http_error"

        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest in seen_hashes:
            return None, "duplicate"

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                rgb = img.convert("RGB")
                w, h = rgb.size
                if w < self.min_width or h < self.min_height:
                    return None, "too_small"
                file_name = f"pcb_{index_num:04d}.jpg"
                save_path = self.output_dir / file_name
                rgb.save(save_path, format="JPEG", quality=92)
        except Exception:
            return None, "decode_error"

        seen_hashes.add(digest)
        return {
            "file_name": file_name,
            "source_url": url,
            "source_site": site,
            "query": query,
            "width": w,
            "height": h,
            "sha256": digest,
        }, "saved"

    async def scrape(self) -> List[Dict[str, Any]]:
        """Execute Playwright collection until >= target_count images are saved."""
        from playwright.async_api import async_playwright

        records, seen_hashes, seen_urls = self._load_existing_manifest()
        if len(records) >= self.target_count:
            LOGGER.info(
                "Found %d existing high-res images (target %d). Skipping scrape.",
                len(records),
                self.target_count,
            )
            self._save_manifest(records)
            return records

        LOGGER.info(
            "Starting Playwright scrape (%d existing, target %d, min %dx%d)...",
            len(records),
            self.target_count,
            self.min_width,
            self.min_height,
        )

        next_idx = len(records) + 1
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=self.headless,
                args=["--disable-blink-features=AutomationControlled"],
            )
            context = await browser.new_context(
                user_agent=DEFAULT_USER_AGENT,
                viewport={"width": 1440, "height": 900},
            )
            page = await context.new_page()

            tasks: List[Tuple[str, Any, str]] = [
                ("bing_large", self._collect_bing_image_urls, q)
                for q in PCB_SEARCH_QUERIES
            ] + [
                ("wikimedia_cat", self._collect_wikimedia_category_urls, cat)
                for cat in WIKIMEDIA_PCB_CATEGORIES
            ] + [
                ("openverse", self._collect_openverse_urls, q)
                for q in PCB_SEARCH_QUERIES[:4]
            ]

            for site_name, collector, query in tasks:
                if len(records) >= self.target_count:
                    break
                LOGGER.info("[%s] Fetching: '%s'", site_name, query)
                candidate_urls = await collector(page, query)
                stats: Counter[str] = Counter()
                for url in candidate_urls:
                    if len(records) >= self.target_count:
                        break
                    if url in seen_urls:
                        stats["seen_url"] += 1
                        continue
                    seen_urls.add(url)
                    rec, status = await self._download_and_validate(
                        context, url, site_name, query, next_idx, seen_hashes
                    )
                    stats[status] += 1
                    if rec is not None:
                        records.append(rec)
                        next_idx += 1
                        if len(records) % 15 == 0:
                            self._save_manifest(records)
                    await asyncio.sleep(random.uniform(0.08, 0.20))

                self._save_manifest(records)
                LOGGER.info(
                    "[%s] candidates=%d | saved=%d (total %d/%d) | too_small=%d | failed=%d",
                    site_name,
                    len(candidate_urls),
                    stats["saved"],
                    len(records),
                    self.target_count,
                    stats["too_small"],
                    stats["http_error"] + stats["decode_error"],
                )

            await browser.close()

        self._save_manifest(records)
        LOGGER.info("Scraping complete: %d high-res images collected.", len(records))
        return records

    def _save_manifest(self, records: List[Dict[str, Any]]) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "count": len(records),
            "images": records,
        }
        self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class BaseAnnotator(ABC):
    """Abstract base class for zero-shot object detection / segmentation annotators."""

    def __init__(self) -> None:
        self.usage = TokenUsageStats()

    @abstractmethod
    def detect(self, image_path: Path) -> List[Detection]:
        """Detect target PCB components in image_path and return Detection list."""


class AzureOpenAIAnnotator(BaseAnnotator):
    """Zero-shot PCB component detector powered by Azure OpenAI (gpt-5.4-nano)."""

    SYSTEM_PROMPT = (
        "You are an expert computer vision annotator inspecting Printed Circuit Boards (PCBs). "
        "Detect visible electronic components and the PCB itself accurately. "
        "Allowed labels strictly: pcb_board, ic_chip, capacitor, resistor, connector. "
        "Return tight 2D bounding boxes as [ymin, xmin, ymax, xmax] scaled to integers 0..1000. "
        "Limit to at most 20 most prominent, clearly visible objects."
    )

    JSON_SCHEMA: Dict[str, Any] = {
        "name": "pcb_detections",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "detections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {
                                "type": "string",
                                "enum": [
                                    "pcb_board",
                                    "ic_chip",
                                    "capacitor",
                                    "resistor",
                                    "connector",
                                ],
                            },
                            "box_2d": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "description": "[ymin, xmin, ymax, xmax] normalized 0-1000",
                            },
                            "confidence": {"type": "number"},
                        },
                        "required": ["label", "box_2d", "confidence"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["detections"],
            "additionalProperties": False,
        },
    }

    def __init__(self, max_retries: int = 4) -> None:
        super().__init__()
        from openai import AzureOpenAI

        api_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview").strip()
        self.deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.4-nano").strip()

        if not api_key or not endpoint:
            raise EnvironmentError(
                "AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT must be set in .env "
                "when using --annotator azure."
            )

        self.client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version,
        )
        self.max_retries = max_retries

    def detect(self, image_path: Path) -> List[Detection]:
        b64_img, orig_w, orig_h = encode_image_b64(image_path, max_dim=1280)
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Detect all prominent pcb_board, ic_chip, capacitor, resistor, "
                            "and connector instances in this image."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_img}",
                            "detail": "high",
                        },
                    },
                ],
            },
        ]

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.deployment,
                    messages=messages,
                    response_format={"type": "json_schema", "json_schema": self.JSON_SCHEMA},
                    max_completion_tokens=2048,
                )
                if resp.usage is not None:
                    cached = 0
                    details = getattr(resp.usage, "prompt_tokens_details", None)
                    if details is not None:
                        cached = getattr(details, "cached_tokens", 0) or 0
                    self.usage.add(
                        resp.usage.prompt_tokens or 0,
                        resp.usage.completion_tokens or 0,
                        cached,
                    )

                content = resp.choices[0].message.content or "{}"
                parsed = json.loads(content)
                detections: List[Detection] = []
                for item in parsed.get("detections", []):
                    label = normalize_label(str(item.get("label", "")))
                    if label is None:
                        continue
                    bbox = norm1000_to_coco_bbox(item.get("box_2d", []), orig_w, orig_h)
                    if bbox is None:
                        continue
                    score = float(max(0.0, min(1.0, item.get("confidence", 0.9))))
                    detections.append(Detection(label=label, bbox_xywh=bbox, score=score))
                return detections
            except Exception as exc:
                last_err = exc
                wait_s = (2 ** attempt) + random.uniform(0.2, 0.8)
                LOGGER.warning(
                    "Azure OpenAI attempt %d/%d failed for %s: %s (retrying in %.1fs)",
                    attempt + 1,
                    self.max_retries,
                    image_path.name,
                    exc,
                    wait_s,
                )
                time.sleep(wait_s)

        LOGGER.error("Azure OpenAI failed permanently on %s: %s", image_path.name, last_err)
        return []


class GroundingDINOAnnotator(BaseAnnotator):
    """Open-source HuggingFace Grounding DINO (+ optional SAM) zero-shot annotator."""

    TEXT_PROMPT = "pcb board. ic chip. capacitor. resistor. connector."

    def __init__(
        self,
        dino_model_id: str = "IDEA-Research/grounding-dino-tiny",
        sam_model_id: str = "facebook/sam-vit-base",
        use_sam: bool = False,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ) -> None:
        super().__init__()
        # Ensure HuggingFace Hub downloads are not blocked by stale offline env flags or trailing spaces
        if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
            LOGGER.warning("Clearing HF_HUB_OFFLINE env var so Grounding DINO can download.")
            os.environ["HF_HUB_OFFLINE"] = "0"
        if os.environ.get("TRANSFORMERS_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
            os.environ["TRANSFORMERS_OFFLINE"] = "0"

        raw_endpoint = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
        if raw_endpoint:
            import socket
            from urllib.parse import urlparse

            host = urlparse(raw_endpoint).hostname or ""
            try:
                socket.getaddrinfo(host, 443)
                os.environ["HF_ENDPOINT"] = raw_endpoint
            except socket.gaierror:
                LOGGER.warning(
                    "HF_ENDPOINT host '%s' failed DNS lookup; falling back to https://huggingface.co",
                    host,
                )
                os.environ.pop("HF_ENDPOINT", None)
        else:
            os.environ.pop("HF_ENDPOINT", None)

        import huggingface_hub.constants as hf_constants
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        hf_constants.HF_HUB_OFFLINE = False
        if os.environ.get("HF_ENDPOINT"):
            hf_constants.ENDPOINT = os.environ["HF_ENDPOINT"]
        hf_token = os.getenv("HF_TOKEN", "").strip() or None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.use_sam = use_sam

        LOGGER.info("Loading HuggingFace Grounding DINO (%s) on %s...", dino_model_id, self.device)
        try:
            self.processor = AutoProcessor.from_pretrained(
                dino_model_id, local_files_only=False, token=hf_token
            )
            self.dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                dino_model_id, local_files_only=False, token=hf_token
            ).to(self.device)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load '{dino_model_id}' from HuggingFace Hub: {exc}\n"
                "Troubleshooting:\n"
                "  1) Check internet / firewall access to https://huggingface.co\n"
                "  2) If huggingface.co is blocked, set HF_ENDPOINT=https://hf-mirror.com in .env\n"
                "  3) Or run free API annotation instead: "
                "python collect_and_annotate.py --skip-scrape --annotator gemini"
            ) from exc
        self.dino_model.eval()

        self.sam_processor = None
        self.sam_model = None
        if self.use_sam:
            from transformers import SamModel, SamProcessor

            LOGGER.info("Loading HuggingFace SAM (%s) on %s...", sam_model_id, self.device)
            self.sam_processor = SamProcessor.from_pretrained(
                sam_model_id, local_files_only=False, token=hf_token
            )
            self.sam_model = SamModel.from_pretrained(
                sam_model_id, local_files_only=False, token=hf_token
            ).to(self.device)
            self.sam_model.eval()

    def detect(self, image_path: Path) -> List[Detection]:
        import inspect
        import torch

        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            orig_w, orig_h = rgb.size

        text_queries = [["pcb board", "ic chip", "capacitor", "resistor", "connector"]]
        inputs = self.processor(images=rgb, text=text_queries, return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            outputs = self.dino_model(**inputs)

        post_fn = self.processor.post_process_grounded_object_detection
        sig_params = inspect.signature(post_fn).parameters
        threshold_kw = "threshold" if "threshold" in sig_params else "box_threshold"
        post_kwargs: Dict[str, Any] = {
            threshold_kw: self.box_threshold,
            "text_threshold": self.text_threshold,
            "target_sizes": [(orig_h, orig_w)],
        }
        results = post_fn(outputs, inputs.input_ids, **post_kwargs)[0]

        boxes_xyxy = results["boxes"].cpu().numpy()
        scores = results["scores"].cpu().numpy()
        raw_labels = results.get("text_labels", results.get("labels", []))

        detections: List[Detection] = []
        valid_xyxy: List[List[float]] = []

        for box, score, raw_lbl in zip(boxes_xyxy, scores, raw_labels):
            canonical = normalize_label(str(raw_lbl))
            if canonical is None:
                continue
            coco_box = xyxy_to_coco_bbox(box.tolist(), orig_w, orig_h)
            if coco_box is None:
                continue
            detections.append(
                Detection(label=canonical, bbox_xywh=coco_box, score=round(float(score), 4))
            )
            valid_xyxy.append([float(v) for v in box.tolist()])

        if self.use_sam and detections and self.sam_processor and self.sam_model:
            try:
                sam_inputs = self.sam_processor(
                    rgb, input_boxes=[valid_xyxy[:15]], return_tensors="pt"
                ).to(self.device)
                with torch.no_grad():
                    sam_out = self.sam_model(**sam_inputs)
                masks = self.sam_processor.image_processor.post_process_masks(
                    sam_out.pred_masks.cpu(),
                    sam_inputs["original_sizes"].cpu(),
                    sam_inputs["reshaped_input_sizes"].cpu(),
                )[0]
                for idx in range(min(len(detections), masks.shape[0])):
                    best_mask = masks[idx, 0].numpy() > 0.0
                    polys = mask_to_coco_polygons(best_mask)
                    if polys:
                        detections[idx].segmentation = polys
            except Exception as exc:
                LOGGER.warning("SAM mask refinement skipped for %s: %s", image_path.name, exc)

        return detections


class GeminiAnnotator(BaseAnnotator):
    """Google Gemini free-tier multimodal object detection via google-genai."""

    def __init__(self, model_name: str = "gemini-3.8-flash", max_retries: int = 4) -> None:
        super().__init__()
        from google import genai
        from pydantic import BaseModel, Field

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY must be set in .env for --annotator gemini.")

        class _BBoxItem(BaseModel):
            box_2d: List[int] = Field(
                description="[ymin, xmin, ymax, xmax] normalized to 0-1000"
            )
            label: str = Field(
                description="One of: pcb_board, ic_chip, capacitor, resistor, connector"
            )
            confidence: float = Field(default=0.9)

        class _BBoxResponse(BaseModel):
            boxes: List[_BBoxItem]

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.schema_cls = _BBoxResponse
        self.max_retries = max_retries

    def detect(self, image_path: Path) -> List[Detection]:
        b64_img, orig_w, orig_h = encode_image_b64(image_path, max_dim=1280)
        prompt = (
            "Detect all prominent printed circuit board objects in the image using ONLY labels: "
            "pcb_board, ic_chip, capacitor, resistor, connector. "
            "Return tight bounding boxes as [ymin, xmin, ymax, xmax] normalized to 0-1000."
        )
        for attempt in range(self.max_retries):
            try:
                interaction = self.client.interactions.create(
                    model=self.model_name,
                    input=[
                        {"type": "text", "text": prompt},
                        {"type": "image", "data": b64_img, "mime_type": "image/jpeg"},
                    ],
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": self.schema_cls.model_json_schema(),
                    },
                )
                parsed = self.schema_cls.model_validate_json(interaction.output_text)
                detections: List[Detection] = []
                for item in parsed.boxes:
                    canonical = normalize_label(item.label)
                    if canonical is None:
                        continue
                    bbox = norm1000_to_coco_bbox(item.box_2d, orig_w, orig_h)
                    if bbox is None:
                        continue
                    detections.append(
                        Detection(
                            label=canonical,
                            bbox_xywh=bbox,
                            score=float(max(0.0, min(1.0, item.confidence))),
                        )
                    )
                return detections
            except Exception as exc:
                wait_s = (2 ** attempt) + random.uniform(0.3, 1.0)
                LOGGER.warning(
                    "Gemini attempt %d/%d failed on %s: %s",
                    attempt + 1,
                    self.max_retries,
                    image_path.name,
                    exc,
                )
                time.sleep(wait_s)
        return []


class GroqAnnotator(BaseAnnotator):
    """Groq free-tier vision object detection fallback (qwen/qwen3.8-27b)."""

    def __init__(self, model_name: str = "qwen/qwen3.8-27b", max_retries: int = 3) -> None:
        super().__init__()
        from groq import Groq

        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY must be set in .env for --annotator groq.")
        self.client = Groq(api_key=api_key)
        self.model_name = model_name
        self.max_retries = max_retries

    def detect(self, image_path: Path) -> List[Detection]:
        b64_img, orig_w, orig_h = encode_image_b64(image_path, max_dim=1024)
        prompt = (
            'Return ONLY valid JSON: {"detections": [{"label": "...", "box_2d": [ymin, xmin, ymax, xmax], "confidence": 0.9}]}. '
            "Allowed labels: pcb_board, ic_chip, capacitor, resistor, connector. "
            "Coordinates must be integers 0..1000."
        )
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                                },
                            ],
                        }
                    ],
                    response_format={"type": "json_object"},
                    max_tokens=1500,
                )
                content = resp.choices[0].message.content or "{}"
                parsed = json.loads(content)
                detections: List[Detection] = []
                for item in parsed.get("detections", []):
                    canonical = normalize_label(str(item.get("label", "")))
                    if canonical is None:
                        continue
                    bbox = norm1000_to_coco_bbox(item.get("box_2d", []), orig_w, orig_h)
                    if bbox is None:
                        continue
                    detections.append(
                        Detection(
                            label=canonical,
                            bbox_xywh=bbox,
                            score=float(max(0.0, min(1.0, item.get("confidence", 0.85)))),
                        )
                    )
                return detections
            except Exception as exc:
                time.sleep((2 ** attempt) + 0.5)
                LOGGER.warning("Groq attempt %d failed on %s: %s", attempt + 1, image_path.name, exc)
        return []


class HybridAnnotator(BaseAnnotator):
    """Chains primary annotator (Azure / Grounding DINO) with available API fallbacks."""

    def __init__(self, backends: List[BaseAnnotator]) -> None:
        super().__init__()
        if not backends:
            raise ValueError("HybridAnnotator requires at least one initialized backend.")
        self.backends = backends

    def detect(self, image_path: Path) -> List[Detection]:
        for backend in self.backends:
            dets = backend.detect(image_path)
            if dets:
                return dets
        return []


def build_annotator(mode: str, confirm_paid_azure: bool = False) -> BaseAnnotator:
    """Factory creating the requested annotation backend."""
    if mode == "azure":
        if not confirm_paid_azure:
            raise PermissionError(
                "Azure OpenAI is disabled by default to protect your credits. "
                "Use default --annotator grounding_dino (free open-source) or "
                "--annotator gemini / groq, or pass --confirm-paid-azure explicitly."
            )
        return AzureOpenAIAnnotator()
    if mode == "grounding_dino":
        return GroundingDINOAnnotator(use_sam=False)
    if mode == "grounding_dino_sam":
        return GroundingDINOAnnotator(use_sam=True)
    if mode == "gemini":
        return GeminiAnnotator()
    if mode == "groq":
        return GroqAnnotator()
    if mode == "hybrid":
        chain: List[BaseAnnotator] = []
        if os.getenv("GEMINI_API_KEY"):
            chain.append(GeminiAnnotator())
        if os.getenv("GROQ_API_KEY"):
            chain.append(GroqAnnotator())
        chain.append(GroundingDINOAnnotator(use_sam=False))
        return HybridAnnotator(chain)
    raise ValueError(f"Unsupported annotator mode: {mode}")


def load_annotation_cache(cache_path: Path) -> Dict[str, List[Detection]]:
    """Load previously cached per-image detections to enable resume."""
    cached: Dict[str, List[Detection]] = {}
    if not cache_path.exists():
        return cached
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            dets = [
                Detection(
                    label=d["label"],
                    bbox_xywh=d["bbox_xywh"],
                    score=float(d.get("score", 1.0)),
                    segmentation=d.get("segmentation", []),
                )
                for d in row.get("detections", [])
            ]
            cached[row["file_name"]] = dets
        except Exception:
            continue
    return cached


def append_annotation_cache(
    cache_path: Path, file_name: str, detections: List[Detection]
) -> None:
    """Persist per-image detections incrementally."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "file_name": file_name,
        "detections": [
            {
                "label": d.label,
                "bbox_xywh": d.bbox_xywh,
                "score": d.score,
                "segmentation": d.segmentation,
            }
            for d in detections
        ],
    }
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def annotate_and_build_coco(
    images_dir: Path,
    coco_output_path: Path,
    cache_path: Path,
    annotator: BaseAnnotator,
    annotator_name: str,
    api_delay: float = 0.0,
    max_budget_usd: float = 0.50,
) -> Dict[str, Any]:
    """Run zero-shot annotation over scraped images and write strict COCO JSON."""
    image_files = sorted(
        p
        for p in images_dir.iterdir()
        if p.suffix.lower() in PlaywrightPCBScraper.SUPPORTED_EXTS
    )
    if not image_files:
        raise FileNotFoundError(f"No images found in {images_dir}")

    cached = load_annotation_cache(cache_path)
    coco_images: List[Dict[str, Any]] = []
    coco_annotations: List[Dict[str, Any]] = []

    ann_id = 1
    for img_id, img_path in enumerate(
        tqdm(image_files, desc=f"Annotating ({annotator_name})"), start=1
    ):
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        coco_images.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": int(img_w),
                "height": int(img_h),
                "date_captured": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            }
        )

        if img_path.name in cached:
            detections = cached[img_path.name]
        else:
            if (
                isinstance(annotator, AzureOpenAIAnnotator)
                and annotator.usage.total_cost_usd >= max_budget_usd
            ):
                LOGGER.warning(
                    "Azure budget guard ($%.2f) reached; stopping further API calls.",
                    max_budget_usd,
                )
                break
            detections = annotator.detect(img_path)
            append_annotation_cache(cache_path, img_path.name, detections)
            if api_delay > 0 and isinstance(
                annotator,
                (AzureOpenAIAnnotator, GeminiAnnotator, GroqAnnotator, HybridAnnotator),
            ):
                time.sleep(api_delay)

        for det in detections:
            cat_id = CATEGORY_NAME_TO_ID.get(det.label)
            if cat_id is None:
                continue
            # Clamp strictly inside image bounds
            x, y, w, h = det.bbox_xywh
            x = max(0.0, min(float(img_w - 1), float(x)))
            y = max(0.0, min(float(img_h - 1), float(y)))
            w = max(0.0, min(float(img_w) - x, float(w)))
            h = max(0.0, min(float(img_h) - y, float(h)))
            if w < 4.0 or h < 4.0:
                continue

            seg_polys = [p for p in det.segmentation if len(p) >= 6 and len(p) % 2 == 0]
            if seg_polys:
                area = sum(polygon_area(p) for p in seg_polys)
                if area <= 0.0:
                    area = w * h
            else:
                area = w * h

            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cat_id,
                    "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                    "area": round(float(area), 2),
                    "segmentation": seg_polys,
                    "iscrowd": 0,
                    "score": round(float(det.score), 4),
                }
            )
            ann_id += 1

    coco_payload: Dict[str, Any] = {
        "info": {
            "description": "Printed Circuit Board (PCB) Component Detection Dataset",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "contributor": f"Automated Pipeline ({annotator_name})",
            "date_created": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        },
        "licenses": [
            {
                "id": 1,
                "name": "Open Research / Educational Use",
                "url": "https://creativecommons.org/licenses/by/4.0/",
            }
        ],
        "categories": TARGET_CATEGORIES,
        "images": coco_images,
        "annotations": coco_annotations,
    }

    coco_output_path.parent.mkdir(parents=True, exist_ok=True)
    coco_output_path.write_text(json.dumps(coco_payload, indent=2), encoding="utf-8")

    if isinstance(annotator, AzureOpenAIAnnotator) or annotator.usage.requests_count > 0:
        LOGGER.info(
            "Azure OpenAI Usage | requests=%d | prompt_tokens=%d (cached=%d) | "
            "completion_tokens=%d | estimated_cost=$%.4f USD",
            annotator.usage.requests_count,
            annotator.usage.prompt_tokens,
            annotator.usage.cached_tokens,
            annotator.usage.completion_tokens,
            annotator.usage.total_cost_usd,
        )

    return coco_payload


def validate_coco_json(
    coco_path: Path, images_dir: Path, min_images: int = 150
) -> Dict[str, Any]:
    """Strictly validate COCO JSON schema, geometry bounds, and pycocotools load."""
    if not coco_path.exists():
        raise FileNotFoundError(f"COCO file not found: {coco_path}")

    data = json.loads(coco_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=data, schema=COCO_JSON_SCHEMA)

    errors: List[str] = []
    warnings: List[str] = []

    images = data["images"]
    annotations = data["annotations"]
    categories = data["categories"]

    if len(images) < min_images:
        warnings.append(
            f"Image count {len(images)} is below target minimum of {min_images}."
        )

    cat_ids = {c["id"] for c in categories}
    img_map: Dict[int, Dict[str, Any]] = {}
    for im in images:
        iid = im["id"]
        if iid in img_map:
            errors.append(f"Duplicate image id: {iid}")
        img_map[iid] = im
        img_file = images_dir / im["file_name"]
        if not img_file.exists():
            errors.append(f"Missing image file on disk: {img_file}")
        else:
            with Image.open(img_file) as pil_im:
                w, h = pil_im.size
            if w != im["width"] or h != im["height"]:
                errors.append(
                    f"Dimension mismatch for {im['file_name']}: "
                    f"COCO=({im['width']}x{im['height']}) vs disk=({w}x{h})"
                )

    seen_ann_ids: set[int] = set()
    class_counts: Counter[str] = Counter()
    areas: List[float] = []

    for ann in annotations:
        aid = ann["id"]
        if aid in seen_ann_ids:
            errors.append(f"Duplicate annotation id: {aid}")
        seen_ann_ids.add(aid)

        if ann["image_id"] not in img_map:
            errors.append(f"Annotation {aid} references unknown image_id {ann['image_id']}")
            continue
        if ann["category_id"] not in cat_ids:
            errors.append(
                f"Annotation {aid} references unknown category_id {ann['category_id']}"
            )
            continue

        im_meta = img_map[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            errors.append(f"Annotation {aid} has non-positive bbox size: {ann['bbox']}")
        if x < -1e-3 or y < -1e-3:
            errors.append(f"Annotation {aid} has negative bbox origin: {ann['bbox']}")
        if x + w > im_meta["width"] + 1e-2 or y + h > im_meta["height"] + 1e-2:
            errors.append(
                f"Annotation {aid} bbox {ann['bbox']} exceeds image "
                f"({im_meta['width']}x{im_meta['height']})"
            )
        if ann["area"] <= 0:
            errors.append(f"Annotation {aid} has non-positive area: {ann['area']}")

        for poly in ann.get("segmentation", []):
            if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
                errors.append(f"Annotation {aid} has malformed polygon segmentation.")

        cat_name = CATEGORY_ID_TO_NAME.get(ann["category_id"], str(ann["category_id"]))
        class_counts[cat_name] += 1
        areas.append(float(ann["area"]))

    # Verify compatibility with pycocotools
    try:
        coco_api = COCO(str(coco_path))
        _ = coco_api.getImgIds()
    except Exception as exc:
        errors.append(f"pycocotools failed to load COCO JSON: {exc}")

    if errors:
        raise ValueError(
            f"COCO validation FAILED with {len(errors)} error(s):\n- "
            + "\n- ".join(errors[:15])
        )

    summary = {
        "valid": True,
        "num_images": len(images),
        "num_annotations": len(annotations),
        "class_distribution": dict(class_counts),
        "area_min": round(min(areas), 2) if areas else 0.0,
        "area_median": round(float(np.median(areas)), 2) if areas else 0.0,
        "area_max": round(max(areas), 2) if areas else 0.0,
        "warnings": warnings,
    }
    LOGGER.info("COCO validation PASSED: %s", json.dumps(summary, indent=2))
    return summary


def render_sample_grid(
    coco_path: Path,
    images_dir: Path,
    output_path: Path,
    max_samples: int = 12,
    tile_size: Tuple[int, int] = (480, 360),
) -> None:
    """Save a 4-column visual grid of annotated samples for quick manual inspection."""
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in data["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    # Prefer images that actually have annotations
    candidates = [im for im in data["images"] if anns_by_img.get(im["id"])]
    if not candidates:
        candidates = data["images"]
    chosen = candidates[:max_samples]
    if not chosen:
        return

    palette = {
        1: (0, 200, 100),    # pcb_board
        2: (255, 80, 80),    # ic_chip
        3: (80, 160, 255),   # capacitor
        4: (255, 200, 40),   # resistor
        5: (210, 90, 255),   # connector
    }

    cols = 4
    rows = (len(chosen) + cols - 1) // cols
    tw, th = tile_size
    canvas = Image.new("RGB", (cols * tw, rows * th), color=(20, 22, 28))

    for idx, im_meta in enumerate(chosen):
        img_path = images_dir / im_meta["file_name"]
        if not img_path.exists():
            continue
        with Image.open(img_path) as pil_im:
            rgb = pil_im.convert("RGB")
        sx = tw / float(im_meta["width"])
        sy = th / float(im_meta["height"])
        resized = rgb.resize((tw, th), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(resized)

        for ann in anns_by_img.get(im_meta["id"], []):
            x, y, w, h = ann["bbox"]
            cid = ann["category_id"]
            color = palette.get(cid, (255, 255, 255))
            label = CATEGORY_ID_TO_NAME.get(cid, str(cid))
            x1, y1 = x * sx, y * sy
            x2, y2 = (x + w) * sx, (y + h) * sy
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            draw.text((x1 + 3, max(0.0, y1 - 12)), label, fill=color)

        r, c = divmod(idx, cols)
        canvas.paste(resized, (c * tw, r * th))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="JPEG", quality=90)
    LOGGER.info("Saved Phase 1 visual inspection grid to %s", output_path)


def run_offline_self_test() -> None:
    """Create synthetic PCB-like images in a temp dir and verify COCO builder + validator."""
    LOGGER.info("Running offline Phase 1 self-test (COCO schema + validator + grid)...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        img_dir = tmp_path / "raw_images"
        img_dir.mkdir()
        coco_path = tmp_path / "annotations_coco.json"
        cache_path = tmp_path / ".cache.jsonl"
        grid_path = tmp_path / "sample_grid.jpg"

        class _SyntheticAnnotator(BaseAnnotator):
            def detect(self, image_path: Path) -> List[Detection]:
                return [
                    Detection("pcb_board", [20.0, 20.0, 600.0, 440.0], 0.98),
                    Detection("ic_chip", [180.0, 140.0, 120.0, 110.0], 0.94),
                    Detection("capacitor", [380.0, 220.0, 40.0, 60.0], 0.89),
                ]

        for i in range(1, 5):
            arr = np.full((480, 640, 3), 40 * i % 200, dtype=np.uint8)
            Image.fromarray(arr).save(img_dir / f"pcb_{i:04d}.jpg")

        annotate_and_build_coco(
            images_dir=img_dir,
            coco_output_path=coco_path,
            cache_path=cache_path,
            annotator=_SyntheticAnnotator(),
            annotator_name="synthetic_self_test",
        )
        summary = validate_coco_json(coco_path, img_dir, min_images=4)
        render_sample_grid(coco_path, img_dir, grid_path)
        assert summary["valid"] is True
        assert summary["num_images"] == 4
        assert summary["num_annotations"] == 12
        assert grid_path.exists()
    LOGGER.info("Offline Phase 1 self-test PASSED.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1: Playwright PCB Scraper & Zero-Shot COCO Annotator"
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/raw_images"),
        help="Directory to store scraped high-resolution images.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("data/scrape_manifest.json"),
        help="Path to Playwright scrape metadata JSON.",
    )
    parser.add_argument(
        "--output-coco",
        type=Path,
        default=Path("data/annotations_coco.json"),
        help="Output path for validated COCO JSON annotations.",
    )
    parser.add_argument(
        "--sample-grid",
        type=Path,
        default=Path("artifacts/annotation_preview_grid.jpg"),
        help="Output path for visual bounding-box inspection grid.",
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=165,
        help="Minimum number of high-resolution images to scrape (assignment requires >=150).",
    )
    parser.add_argument("--min-width", type=int, default=640)
    parser.add_argument("--min-height", type=int, default=480)
    parser.add_argument(
        "--annotator",
        type=str,
        default="grounding_dino",
        choices=[
            "grounding_dino",
            "grounding_dino_sam",
            "gemini",
            "groq",
            "hybrid",
            "azure",
        ],
        help="Zero-shot foundation model backend (default: free open-source grounding_dino).",
    )
    parser.add_argument(
        "--scrape-only",
        action="store_true",
        help="Only run Playwright scraping and exit before loading any annotation model.",
    )
    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="Skip Playwright scraping and annotate existing images in --images-dir.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate existing --output-coco without scraping or annotating.",
    )
    parser.add_argument(
        "--confirm-paid-azure",
        action="store_true",
        help="Explicit opt-in required if --annotator azure is selected.",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=0.50,
        help="Hard USD stop guard when --annotator azure --confirm-paid-azure is used.",
    )
    parser.add_argument(
        "--api-delay",
        type=float,
        default=1.0,
        help="Delay in seconds between API calls for rate-limited free-tier backends.",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Run Playwright Chromium in visible headed mode for debugging.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline synthetic COCO build & validation self-test.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.self_test:
        run_offline_self_test()
        return

    if args.validate_only:
        validate_coco_json(args.output_coco, args.images_dir, min_images=150)
        render_sample_grid(args.output_coco, args.images_dir, args.sample_grid)
        return

    if not args.skip_scrape:
        scraper = PlaywrightPCBScraper(
            output_dir=args.images_dir,
            manifest_path=args.manifest_path,
            target_count=args.target_count,
            min_width=args.min_width,
            min_height=args.min_height,
            headless=not args.headed,
        )
        records = asyncio.run(scraper.scrape())
        if args.scrape_only:
            LOGGER.info(
                "Scrape-only mode complete: %d images saved to %s.",
                len(records),
                args.images_dir,
            )
            return

    annotator = build_annotator(
        args.annotator, confirm_paid_azure=args.confirm_paid_azure
    )
    cache_path = args.output_coco.parent / f".annotation_cache_{args.annotator}.jsonl"
    annotate_and_build_coco(
        images_dir=args.images_dir,
        coco_output_path=args.output_coco,
        cache_path=cache_path,
        annotator=annotator,
        annotator_name=args.annotator,
        api_delay=args.api_delay,
        max_budget_usd=args.max_budget_usd,
    )
    validate_coco_json(args.output_coco, args.images_dir, min_images=150)
    render_sample_grid(args.output_coco, args.images_dir, args.sample_grid)


if __name__ == "__main__":
    main()

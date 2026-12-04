"""Phase 1: automated collection (Playwright) and zero-shot annotation.

Stages
------
1. ``scrape``   - drive a headless Chromium with Playwright over Wikimedia
                  Commons search results, download >= N high-resolution images
                  and drop near-duplicates (average hash).
2. ``annotate`` - run Grounding DINO (open-vocabulary boxes) followed by SAM
                  (box-prompted masks) and write a strict COCO JSON file, which
                  is schema-validated before the script exits successfully.

Example::

    python collect_and_annotate.py all --target 180 --out-dir data
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import quote, urljoin

import cv2
import numpy as np

from coco_utils import (
    box_iou_xyxy,
    mask_to_polygons,
    save_json,
    validate_coco,
    xyxy_to_xywh,
)

LOGGER = logging.getLogger("collect_and_annotate")

DEFAULT_QUERIES = (
    "industrial robot arm",
    "robotic arm manipulator",
    "KUKA robot",
    "ABB industrial robot",
    "articulated robot welding",
    "SCARA robot",
    "robot gripper end effector",
    "collaborative robot cobot",
)
DEFAULT_PROMPTS = ("robot arm", "gripper")
USER_AGENT = (
    "AugleInternAssignmentBot/1.0 "
    "(educational dataset curation; contact: set-your-email@example.com)"
)
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
DIMENSION_RE = re.compile(r"([\d,\.\u202f\s]+)\s*[×x]\s*([\d,\.\u202f\s]+)\s*pixels")


# --------------------------------------------------------------------------- #
# Stage 1: scraping
# --------------------------------------------------------------------------- #
def average_hash(image_bgr: np.ndarray, size: int = 8) -> int:
    """64-bit perceptual average hash used to discard near-duplicate images."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    bits = (small > small.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Number of differing bits between two integer hashes."""
    return bin(hash_a ^ hash_b).count("1")


def parse_dimensions(text: str) -> tuple[int, int] | None:
    """Extract ``(width, height)`` from a Commons file-info string."""
    match = DIMENSION_RE.search(text)
    if not match:
        return None
    digits = [re.sub(r"\D", "", grp) for grp in match.groups()]
    if not all(digits):
        return None
    return int(digits[0]), int(digits[1])


@dataclass
class ScrapeConfig:
    """Settings for the Playwright scraper."""

    out_dir: Path
    queries: tuple[str, ...] = DEFAULT_QUERIES
    target: int = 180
    min_long_side: int = 1000
    min_short_side: int = 600
    max_save_side: int = 1600
    base_url: str = "https://commons.wikimedia.org"
    page_size: int = 100
    max_pages_per_query: int = 5
    delay_s: float = 0.7
    dedup_hamming: int = 4
    headless: bool = True


@dataclass
class ScrapedImage:
    """Metadata persisted for every downloaded image (attribution trail)."""

    file_name: str
    source_page: str
    original_url: str
    original_size: tuple[int, int]
    query: str
    ahash: int = field(default=0, repr=False)


class CommonsScraper:
    """Scrape images from Wikimedia Commons with Playwright.

    Commons content is freely licensed but requires attribution; the source
    page of every image (which lists author + licence) is stored in the
    manifest produced by :meth:`run`.
    """

    def __init__(self, config: ScrapeConfig):
        self.cfg = config
        self.images_dir = config.out_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.results: list[ScrapedImage] = []
        self._seen_pages: set[str] = set()
        self._hashes: list[int] = []

    # ---- page helpers ---------------------------------------------------- #
    def _search_url(self, query: str, offset: int) -> str:
        return (
            f"{self.cfg.base_url}/w/index.php?search={quote(query)}"
            f"&title=Special:Search&profile=images&fulltext=1"
            f"&limit={self.cfg.page_size}&offset={offset}&ns6=1"
        )

    @staticmethod
    def _collect_file_links(page) -> list[str]:
        """Return unique ``/wiki/File:...`` hrefs found in the results page."""
        hrefs = page.eval_on_selector_all(
            "#mw-content-text a[href*='/wiki/File:']",
            "els => els.map(e => e.getAttribute('href'))",
        )
        unique: list[str] = []
        for href in hrefs:
            if href and href not in unique:
                unique.append(href)
        return unique

    def _parse_file_page(self, page) -> tuple[str, tuple[int, int] | None] | None:
        """Return ``(original_url, size_or_None)`` from a File: page.

        Tries the "Original file" link first, then the main image link. The
        pixel size is read from ``.fileInfo`` when present; otherwise ``None``
        and the real size is checked after downloading.
        """
        href = None
        for selector in (".fullMedia a.internal", ".fullImageLink a"):
            link = page.locator(selector).first
            if link.count():
                href = link.get_attribute("href")
                if href:
                    break
        if not href:
            return None
        info = page.locator(".fileInfo").first
        text = info.inner_text() if info.count() else ""
        return urljoin(self.cfg.base_url, href), parse_dimensions(text)

    def _download(self, request_ctx, url: str) -> bytes | None:
        for attempt in range(3):
            resp = request_ctx.get(url, headers={"User-Agent": USER_AGENT})
            if resp.status == 200:
                return resp.body()
            if resp.status == 429:
                time.sleep(2.0 * (attempt + 1))
                continue
            LOGGER.warning("HTTP %s for %s", resp.status, url)
            return None
        return None

    def _accept(self, payload: bytes) -> tuple[np.ndarray, tuple[int, int]] | None:
        """Decode, resolution-check and de-duplicate one downloaded image.

        Returns the (possibly down-scaled) image and its original ``(w, h)``.
        """
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        h, w = image.shape[:2]
        if max(h, w) < self.cfg.min_long_side or min(h, w) < self.cfg.min_short_side:
            return None
        digest = average_hash(image)
        if any(
            hamming_distance(digest, old) <= self.cfg.dedup_hamming
            for old in self._hashes
        ):
            LOGGER.info("near-duplicate skipped")
            return None
        self._hashes.append(digest)
        scale = self.cfg.max_save_side / max(h, w)
        if scale < 1.0:
            image = cv2.resize(
                image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        return image, (w, h)

    # ---- main loop --------------------------------------------------------- #
    def run(self) -> list[ScrapedImage]:
        """Scrape until ``target`` images are stored or queries are exhausted."""
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=self.cfg.headless)
            context = browser.new_context(user_agent=USER_AGENT)
            page = context.new_page()
            try:
                for query in self.cfg.queries:
                    if len(self.results) >= self.cfg.target:
                        break
                    self._scrape_query(page, context.request, query)
            finally:
                browser.close()
        manifest = [
            {**vars(r), "original_size": list(r.original_size), "ahash": str(r.ahash)}
            for r in self.results
        ]
        save_json(manifest, self.cfg.out_dir / "scrape_manifest.json")
        LOGGER.info("stored %d images in %s", len(self.results), self.images_dir)
        return self.results

    def _scrape_query(self, page, request_ctx, query: str) -> None:
        for page_idx in range(self.cfg.max_pages_per_query):
            if len(self.results) >= self.cfg.target:
                return
            page.goto(self._search_url(query, page_idx * self.cfg.page_size))
            page.wait_for_load_state("domcontentloaded")
            links = self._collect_file_links(page)
            if not links:
                return
            for href in links:
                if len(self.results) >= self.cfg.target:
                    return
                self._process_link(page, request_ctx, href, query)
                time.sleep(self.cfg.delay_s)

    def _process_link(self, page, request_ctx, href: str, query: str) -> None:
        page_url = urljoin(self.cfg.base_url, href)
        if page_url in self._seen_pages:
            return
        self._seen_pages.add(page_url)
        if not page_url.lower().endswith(ALLOWED_EXTENSIONS):
            return
        # The search page is revisited later, so use a second tab for files.
        file_page = page.context.new_page()
        try:
            file_page.goto(page_url)
            file_page.wait_for_load_state("domcontentloaded")
            parsed = self._parse_file_page(file_page)
        except Exception as exc:  # noqa: BLE001 - network/DOM errors are skipped
            LOGGER.warning("failed to parse %s: %s", page_url, exc)
            return
        finally:
            file_page.close()
        if parsed is None:
            return
        url, advertised = parsed
        if advertised and max(advertised) < self.cfg.min_long_side:
            return  # cheap pre-filter before downloading
        payload = self._download(request_ctx, url)
        if payload is None:
            return
        accepted = self._accept(payload)
        if accepted is None:
            return
        image, (width, height) = accepted
        name = f"img_{len(self.results):04d}.jpg"
        cv2.imwrite(str(self.images_dir / name), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.results.append(
            ScrapedImage(
                file_name=name,
                source_page=page_url,
                original_url=url,
                original_size=(width, height),
                query=query,
                ahash=self._hashes[-1],
            )
        )
        LOGGER.info("[%d/%d] %s", len(self.results), self.cfg.target, name)


# --------------------------------------------------------------------------- #
# Stage 2: zero-shot annotation
# --------------------------------------------------------------------------- #
@dataclass
class Detection:
    """One auto-labelled object in absolute pixel coordinates."""

    box_xyxy: tuple[float, float, float, float]
    label: str
    score: float
    mask: np.ndarray | None = None  # (H, W) uint8


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Greedy non-maximum suppression; returns kept indices (score order)."""
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size:
        best = int(order[0])
        keep.append(best)
        if order.size == 1:
            break
        ious = box_iou_xyxy(boxes[best], boxes[order[1:]])
        order = order[1:][ious <= iou_thr]
    return keep


SPECIAL_TOKENS = {"sep", "cls", "unk", "pad", "mask"}


def _words(text: str) -> set[str]:
    """Lower-case alphanumeric words, ignoring punctuation / special tokens."""
    return set(re.findall(r"[a-z0-9]+", text.lower())) - SPECIAL_TOKENS


def match_label_to_prompt(label: str, prompts: tuple[str, ...]) -> str | None:
    """Map Grounding DINO's returned text span back to one of our prompts.

    Scores each prompt by the fraction of its words found in the span. A span
    that is equally close to several prompts (e.g. a merged
    ``"robot arm gripper"``) is ambiguous and returns ``None`` (dropped).
    """
    label = label.strip().lower()
    if label in prompts:
        return label
    words = _words(label)
    scores = []
    for prompt in prompts:
        prompt_words = _words(prompt)
        scores.append(
            len(words & prompt_words) / len(prompt_words) if prompt_words else 0.0
        )
    best = max(scores, default=0.0)
    if best == 0.0:
        return None
    winners = [p for p, sc in zip(prompts, scores) if sc == best]
    return winners[0] if len(winners) == 1 else None


class GroundingDinoSamLabeler:
    """Open-vocabulary detection (Grounding DINO) + box-prompted masks (SAM)."""

    def __init__(
        self,
        dino_id: str = "IDEA-Research/grounding-dino-tiny",
        sam_id: str | None = "facebook/sam-vit-base",
        device: str | None = None,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        max_boxes: int = 10,
    ):
        import torch
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
        )

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_boxes = max_boxes
        self.dino_proc = AutoProcessor.from_pretrained(dino_id)
        self.dino = (
            AutoModelForZeroShotObjectDetection.from_pretrained(dino_id)
            .to(self.device)
            .eval()
        )
        self.sam = self.sam_proc = None
        if sam_id:
            from transformers import SamModel, SamProcessor

            self.sam_proc = SamProcessor.from_pretrained(sam_id)
            self.sam = SamModel.from_pretrained(sam_id).to(self.device).eval()

    def _detect(self, image_rgb: np.ndarray, prompts: tuple[str, ...]):
        torch = self.torch
        text = " ".join(f"{p}." for p in prompts)
        inputs = self.dino_proc(images=image_rgb, text=text, return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            outputs = self.dino(**inputs)
        h, w = image_rgb.shape[:2]
        kwargs = {"text_threshold": self.text_threshold, "target_sizes": [(h, w)]}
        try:
            result = self.dino_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=self.box_threshold, **kwargs
            )[0]
        except TypeError:  # older transformers used ``box_threshold``
            result = self.dino_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=self.box_threshold, **kwargs
            )[0]
        labels = result.get("text_labels") or result["labels"]
        boxes = result["boxes"].cpu().numpy()
        scores = result["scores"].cpu().numpy()
        return boxes, scores, [str(lbl) for lbl in labels]

    def _segment(self, image_rgb: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
        torch = self.torch
        inputs = self.sam_proc(
            image_rgb, input_boxes=[boxes.tolist()], return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            outputs = self.sam(**inputs, multimask_output=False)
        masks = self.sam_proc.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0]
        return [m[0].numpy().astype(np.uint8) for m in masks]

    def __call__(
        self, image_rgb: np.ndarray, prompts: tuple[str, ...]
    ) -> list[Detection]:
        boxes, scores, raw_labels = self._detect(image_rgb, prompts)
        labels = [match_label_to_prompt(lbl, prompts) for lbl in raw_labels]
        keep = [i for i, lbl in enumerate(labels) if lbl is not None]
        if not keep:
            return []
        boxes, scores = boxes[keep], scores[keep]
        labels = [labels[i] for i in keep]
        top = np.argsort(-scores)[: self.max_boxes]
        boxes, scores = boxes[top], scores[top]
        labels = [labels[i] for i in top]
        masks: list[np.ndarray | None] = [None] * len(boxes)
        if self.sam is not None:
            masks = self._segment(image_rgb, boxes)
        return [
            Detection(tuple(map(float, b)), lbl, float(s), m)
            for b, lbl, s, m in zip(boxes, labels, scores, masks)
        ]


@dataclass
class CurationConfig:
    """Post-detection quality filters (the 'advanced curation' step)."""

    prompts: tuple[str, ...] = DEFAULT_PROMPTS
    min_score: float = 0.35
    nms_iou: float = 0.6
    min_rel_area: float = 0.002
    max_rel_area: float = 0.98
    min_mask_fill: float = 0.15  # mask area / box area


def curate_detections(
    dets: list[Detection], width: int, height: int, cfg: CurationConfig
) -> list[Detection]:
    """Filter by score/size/mask quality, then per-class NMS."""
    kept: list[Detection] = []
    for det in dets:
        x1, y1, x2, y2 = det.box_xyxy
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        box_area = max(x2 - x1, 0) * max(y2 - y1, 0)
        rel = box_area / float(width * height)
        if det.score < cfg.min_score or not cfg.min_rel_area <= rel <= cfg.max_rel_area:
            continue
        if det.mask is not None:
            fill = float(det.mask.sum()) / max(box_area, 1.0)
            if fill < cfg.min_mask_fill:
                continue
        kept.append(
            Detection(
                (float(x1), float(y1), float(x2), float(y2)),
                det.label,
                det.score,
                det.mask,
            )
        )
    final: list[Detection] = []
    for label in {d.label for d in kept}:
        group = [d for d in kept if d.label == label]
        boxes = np.array([d.box_xyxy for d in group])
        scores = np.array([d.score for d in group])
        final.extend(group[i] for i in nms_xyxy(boxes, scores, cfg.nms_iou))
    return sorted(final, key=lambda d: -d.score)


class CocoBuilder:
    """Incrementally assemble a strictly-compliant COCO dictionary.

    Detection confidences are *not* part of the COCO ground-truth schema, so
    they are kept in a sidecar mapping (``annotation_scores.json``).
    """

    def __init__(self, category_names: tuple[str, ...], description: str):
        self.categories = [
            {"id": i + 1, "name": name, "supercategory": "object"}
            for i, name in enumerate(category_names)
        ]
        self._cat_id = {c["name"]: c["id"] for c in self.categories}
        self.images: list[dict] = []
        self.annotations: list[dict] = []
        self.scores: dict[int, float] = {}
        self._description = description

    def add_image(self, file_name: str, width: int, height: int) -> int:
        image_id = len(self.images) + 1
        self.images.append(
            {"id": image_id, "file_name": file_name, "width": width, "height": height}
        )
        return image_id

    def add_detection(self, image_id: int, det: Detection) -> int | None:
        img = self.images[image_id - 1]
        x1, y1, x2, y2 = det.box_xyxy
        polygons: list[list[float]] = []
        if det.mask is not None:
            polygons = mask_to_polygons(det.mask)
            if not polygons:
                return None
            area = float(det.mask.sum())
            xs = np.concatenate([np.array(p)[0::2] for p in polygons])
            ys = np.concatenate([np.array(p)[1::2] for p in polygons])
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        else:
            area = float((x2 - x1) * (y2 - y1))
        x1, x2 = np.clip([x1, x2], 0, img["width"])
        y1, y2 = np.clip([y1, y2], 0, img["height"])
        if x2 - x1 < 1 or y2 - y1 < 1 or area <= 0:
            return None
        ann_id = len(self.annotations) + 1
        self.annotations.append(
            {
                "id": ann_id,
                "image_id": image_id,
                "category_id": self._cat_id[det.label],
                "bbox": [round(v, 2) for v in xyxy_to_xywh((x1, y1, x2, y2))],
                "area": round(area, 2),
                "iscrowd": 0,
                "segmentation": [[round(v, 2) for v in p] for p in polygons],
            }
        )
        self.scores[ann_id] = round(det.score, 4)
        return ann_id

    def to_dict(self) -> dict:
        return {
            "info": {
                "description": self._description,
                "version": "1.0",
                "year": datetime.now(timezone.utc).year,
                "date_created": datetime.now(timezone.utc).isoformat(),
            },
            "licenses": [],
            "images": self.images,
            "annotations": self.annotations,
            "categories": self.categories,
        }


def draw_preview(image_bgr: np.ndarray, dets: list[Detection]) -> np.ndarray:
    """Overlay boxes and masks for quick human QA of the auto-labels."""
    canvas = image_bgr.copy()
    palette = [(40, 180, 40), (40, 40, 220), (220, 140, 40), (180, 40, 180)]
    for i, det in enumerate(dets):
        colour = palette[i % len(palette)]
        if det.mask is not None:
            overlay = canvas.copy()
            overlay[det.mask > 0] = colour
            canvas = cv2.addWeighted(overlay, 0.4, canvas, 0.6, 0)
        x1, y1, x2, y2 = map(int, det.box_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(
            canvas,
            f"{det.label} {det.score:.2f}",
            (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            colour,
            1,
            cv2.LINE_AA,
        )
    return canvas


Labeler = Callable[[np.ndarray, tuple], "list[Detection]"]


def annotate_images(
    image_dir: Path,
    out_json: Path,
    labeler: Labeler,
    curation: CurationConfig,
    preview_dir: Path | None = None,
    preview_limit: int = 20,
) -> dict:
    """Label every image in ``image_dir`` and write validated COCO JSON.

    Images without any surviving detection are excluded from the dataset and
    listed in the report (they are usually irrelevant search results).
    """
    builder = CocoBuilder(curation.prompts, "Zero-shot auto-labelled robot arms")
    skipped: list[str] = []
    paths = sorted(
        p for p in image_dir.iterdir() if p.suffix.lower() in ALLOWED_EXTENSIONS
    )
    for idx, path in enumerate(paths, 1):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            skipped.append(path.name)
            continue
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        dets = curate_detections(labeler(rgb, curation.prompts), w, h, curation)
        if not dets:
            skipped.append(path.name)
            continue
        image_id = builder.add_image(path.name, w, h)
        written = [d for d in dets if builder.add_detection(image_id, d)]
        if not written:  # all detections degenerate -> drop the image again
            builder.images.pop()
            skipped.append(path.name)
            continue
        if preview_dir is not None and len(builder.images) <= preview_limit:
            preview_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(preview_dir / path.name), draw_preview(bgr, written))
        LOGGER.info(
            "[%d/%d] %s -> %d objects", idx, len(paths), path.name, len(written)
        )
    coco = builder.to_dict()
    if not coco["images"]:
        raise RuntimeError(
            f"No object was detected in any of the {len(paths)} images in "
            f"{image_dir}. Check the prompts, lower --box-threshold, or make "
            "sure the scrape stage produced relevant images."
        )
    errors = validate_coco(coco, image_dir=image_dir)
    if errors:
        raise ValueError("COCO validation failed:\n  - " + "\n  - ".join(errors[:20]))
    save_json(coco, out_json)
    save_json(builder.scores, out_json.with_name("annotation_scores.json"))
    report = {
        "images_total": len(paths),
        "images_annotated": len(coco["images"]),
        "images_skipped": skipped,
        "annotations": len(coco["annotations"]),
        "validation": "passed",
    }
    save_json(report, out_json.with_name("annotation_report.json"))
    LOGGER.info("COCO validation passed: %s", report)
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["scrape", "annotate", "all"])
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--target",
        type=int,
        default=180,
        help="images to scrape (assignment minimum is 150)",
    )
    parser.add_argument("--queries", nargs="+", default=list(DEFAULT_QUERIES))
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=list(DEFAULT_PROMPTS),
        help="Grounding DINO phrases == COCO categories",
    )
    parser.add_argument("--dino-id", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--sam-id", default="facebook/sam-vit-base")
    parser.add_argument(
        "--no-sam", action="store_true", help="boxes only (skip SAM masks)"
    )
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument(
        "--base-url",
        default="https://commons.wikimedia.org",
        help="MediaWiki site to scrape (default: Wikimedia Commons)",
    )
    parser.add_argument(
        "--min-long-side",
        type=int,
        default=1000,
        help="minimum original long side in px (high-res filter)",
    )
    parser.add_argument(
        "--min-short-side",
        type=int,
        default=600,
        help="minimum original short side in px",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.7,
        help="seconds to wait between page loads (politeness)",
    )
    parser.add_argument(
        "--headed", action="store_true", help="show the browser window while scraping"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.stage in ("scrape", "all"):
        scraper = CommonsScraper(
            ScrapeConfig(
                out_dir=args.out_dir,
                queries=tuple(args.queries),
                target=args.target,
                headless=not args.headed,
                base_url=args.base_url,
                min_long_side=args.min_long_side,
                min_short_side=args.min_short_side,
                delay_s=args.delay,
            )
        )
        scraped = scraper.run()
        if len(scraped) < 150:
            LOGGER.warning(
                "only %d images scraped (< 150 required); add "
                "queries or relax --min sizes",
                len(scraped),
            )
    if args.stage in ("annotate", "all"):
        prompts = tuple(p.lower() for p in args.prompts)
        labeler = GroundingDinoSamLabeler(
            dino_id=args.dino_id,
            sam_id=None if args.no_sam else args.sam_id,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
        )
        annotate_images(
            args.out_dir / "images",
            args.out_dir / "annotations.json",
            labeler,
            CurationConfig(prompts=prompts, min_score=args.box_threshold),
            preview_dir=args.out_dir / "preview",
        )


if __name__ == "__main__":
    main()

"""Phase 3: agentic RAG auditor for the COCO dataset and training metrics.

Pipeline
--------
1. *Ingest*  - COCO JSON + ``metrics.jsonl`` are converted into semantically
   meaningful text chunks (dataset summary, per-class stats, per-image
   annotation tables, per-epoch metric windows).
2. *Embed*   - chunks are embedded (sentence-transformers, TF-IDF fallback)
   and stored in an exact cosine-similarity vector store.
3. *Retrieve* - each question retrieves the top-k chunks that ground the answer.
4. *Act*     - the LLM may call custom Python tools that compute exact
   statistics over the *whole* JSON (areas, tiny boxes, class balance,
   duplicates, training health) instead of guessing from retrieved snippets.

Backends: ``anthropic`` (Claude tool use), ``openai`` (function calling) and
``mock`` (keyword router, no LLM - only for offline plumbing tests).

Example::

    python llm_auditor.py --coco data/annotations.json \
        --metrics runs/armnet/metrics.jsonl --backend anthropic --demo
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from coco_utils import box_iou_xyxy, load_json, save_json, xywh_to_xyxy

LOGGER = logging.getLogger("llm_auditor")

SYSTEM_PROMPT = (
    "You are a meticulous computer-vision dataset auditor. You are given "
    "retrieved context chunks (each tagged like [coco:summary]) from a COCO "
    "annotation file and a training-metrics log. Rules: (1) ground every "
    "claim in the retrieved chunks or in tool results; cite chunk ids in "
    "square brackets; (2) never estimate dataset-wide numbers from a few "
    "chunks - call the provided tools for exact statistics; (3) if the data "
    "cannot answer the question, say so; (4) finish with concrete, prioritised "
    "recommendations. Be concise."
)


# --------------------------------------------------------------------------- #
# Annotation table + statistics helpers
# --------------------------------------------------------------------------- #
def build_annotation_table(coco: dict) -> list[dict[str, Any]]:
    """Flatten COCO annotations into rows with derived geometry features."""
    images = {img["id"]: img for img in coco["images"]}
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    rows = []
    for ann in coco["annotations"]:
        img = images.get(ann["image_id"])
        if img is None:
            continue
        x, y, w, h = (float(v) for v in ann["bbox"])
        area = w * h
        rows.append(
            {
                "ann_id": ann["id"],
                "image_id": ann["image_id"],
                "file": img["file_name"],
                "category": cats.get(ann["category_id"], str(ann["category_id"])),
                "bbox": [x, y, w, h],
                "w": w,
                "h": h,
                "bbox_area": area,
                "mask_area": float(ann.get("area", area)),
                "rel_area": area / float(img["width"] * img["height"]),
                "aspect": max(w / h, h / w) if min(w, h) > 0 else math.inf,
                "out_of_bounds": bool(
                    x < -1
                    or y < -1
                    or x + w > img["width"] + 1
                    or y + h > img["height"] + 1
                ),
            }
        )
    return rows


def describe(values: list[float] | np.ndarray) -> dict[str, float]:
    """min / percentiles / mean / max summary rounded for readability."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0}
    p5, p25, p50, p75, p95 = np.percentile(arr, [5, 25, 50, 75, 95])
    return {
        "count": int(arr.size),
        "min": round(float(arr.min()), 4),
        "p5": round(float(p5), 4),
        "p25": round(float(p25), 4),
        "median": round(float(p50), 4),
        "mean": round(float(arr.mean()), 4),
        "p75": round(float(p75), 4),
        "p95": round(float(p95), 4),
        "max": round(float(arr.max()), 4),
    }


def load_metrics(path: str | Path) -> list[dict[str, Any]]:
    """Read per-epoch metrics from JSONL (or a JSON list)."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _loss_key(row: dict[str, Any], prefix: str) -> str | None:
    for key in (f"{prefix}_total", f"{prefix}_loss"):
        if key in row:
            return key
    return None


# --------------------------------------------------------------------------- #
# Tools (the functions the LLM can call)
# --------------------------------------------------------------------------- #
class AuditTools:
    """Deterministic analytics over the COCO JSON and metrics log."""

    def __init__(self, coco: dict, metrics: list[dict[str, Any]] | None = None):
        self.coco = coco
        self.metrics = metrics or []
        self.rows = build_annotation_table(coco)

    # ---- tool 1 ----------------------------------------------------------- #
    def compute_bbox_area_stats(self, category: str | None = None) -> dict:
        """Area statistics (pixels and fraction of image) for bounding boxes."""
        names = sorted({r["category"] for r in self.rows})
        if category is not None and category not in names:
            return {"error": f"unknown category '{category}'", "categories": names}
        targets = [category] if category else names
        out = {}
        for name in targets:
            rows = [r for r in self.rows if r["category"] == name]
            out[name] = {
                "bbox_area_px": describe([r["bbox_area"] for r in rows]),
                "relative_area": describe([r["rel_area"] for r in rows]),
                "aspect_ratio": describe([r["aspect"] for r in rows]),
            }
        overall = describe([r["bbox_area"] for r in self.rows])
        return {"per_category": out, "overall_bbox_area_px": overall}

    # ---- tool 2 ----------------------------------------------------------- #
    def find_suspicious_boxes(
        self,
        min_relative_area: float = 0.002,
        min_side_px: float = 8.0,
        max_aspect_ratio: float = 15.0,
        limit: int = 10,
    ) -> dict:
        """Flag tiny, sliver-shaped or out-of-bounds boxes."""
        flagged = []
        for r in self.rows:
            flags = []
            if r["rel_area"] < min_relative_area:
                flags.append("tiny_relative_area")
            if min(r["w"], r["h"]) < min_side_px:
                flags.append("tiny_side")
            if r["aspect"] > max_aspect_ratio:
                flags.append("extreme_aspect_ratio")
            if r["out_of_bounds"]:
                flags.append("out_of_bounds")
            if flags:
                flagged.append({**r, "flags": flags})
        flagged.sort(key=lambda r: r["rel_area"])
        counts: dict[str, int] = {}
        for r in flagged:
            for flag in r["flags"]:
                counts[flag] = counts.get(flag, 0) + 1
        return {
            "thresholds": {
                "min_relative_area": min_relative_area,
                "min_side_px": min_side_px,
                "max_aspect_ratio": max_aspect_ratio,
            },
            "total_annotations": len(self.rows),
            "flagged_annotations": len(flagged),
            "flagged_fraction": round(len(flagged) / max(len(self.rows), 1), 4),
            "counts_by_flag": counts,
            "worst_examples": [
                {
                    "annotation_id": r["ann_id"],
                    "file": r["file"],
                    "category": r["category"],
                    "bbox_xywh": [round(v, 1) for v in r["bbox"]],
                    "relative_area": round(r["rel_area"], 5),
                    "flags": r["flags"],
                }
                for r in flagged[:limit]
            ],
        }

    # ---- tool 3 ----------------------------------------------------------- #
    def class_balance(self) -> dict:
        """Per-class counts, imbalance ratio and normalised entropy."""
        counts = {c["name"]: 0 for c in self.coco["categories"]}
        images_with: dict[str, set] = {name: set() for name in counts}
        for r in self.rows:
            counts[r["category"]] += 1
            images_with[r["category"]].add(r["image_id"])
        total = sum(counts.values())
        probs = np.array([v / total for v in counts.values()]) if total else np.zeros(1)
        nonzero = probs[probs > 0]
        entropy = float(-(nonzero * np.log(nonzero)).sum())
        max_entropy = math.log(len(counts)) if len(counts) > 1 else 1.0
        low, high = min(counts.values()), max(counts.values())
        ratio = None if low == 0 else round(high / low, 3)
        if low == 0:
            verdict = "severe: at least one class has no annotations"
        elif ratio <= 1.5:
            verdict = "balanced"
        elif ratio <= 3:
            verdict = "moderate imbalance"
        else:
            verdict = "severe imbalance"
        return {
            "annotations_per_class": counts,
            "images_containing_class": {k: len(v) for k, v in images_with.items()},
            "fraction_per_class": {
                k: round(v / total, 4) if total else 0.0 for k, v in counts.items()
            },
            "imbalance_ratio_max_over_min": ratio,
            "normalized_entropy": round(entropy / max_entropy, 4) if total else 0.0,
            "verdict": verdict,
        }

    # ---- tool 4 ----------------------------------------------------------- #
    def find_duplicate_boxes(self, iou_threshold: float = 0.9, limit: int = 10):
        """Find same-class, same-image box pairs with IoU above a threshold."""
        by_image: dict[tuple, list[dict]] = {}
        for r in self.rows:
            by_image.setdefault((r["image_id"], r["category"]), []).append(r)
        pairs = []
        for group in by_image.values():
            boxes = np.array([xywh_to_xyxy(r["bbox"]) for r in group])
            for i in range(len(group) - 1):
                ious = box_iou_xyxy(boxes[i], boxes[i + 1 :])
                for off, iou in enumerate(ious):
                    if iou >= iou_threshold:
                        other = group[i + 1 + off]
                        pairs.append((float(iou), group[i], other))
        pairs.sort(key=lambda p: -p[0])
        return {
            "iou_threshold": iou_threshold,
            "duplicate_pairs": len(pairs),
            "examples": [
                {
                    "file": a["file"],
                    "category": a["category"],
                    "annotation_ids": [a["ann_id"], b["ann_id"]],
                    "iou": round(iou, 4),
                }
                for iou, a, b in pairs[:limit]
            ],
        }

    # ---- tool 5 ----------------------------------------------------------- #
    def summarize_training_metrics(self) -> dict:
        """Best epoch, generalisation gap, trend, plateau/overfit/NaN flags."""
        rows = self.metrics
        if not rows:
            return {"error": "no training metrics were loaded"}
        val_key, train_key = _loss_key(rows[0], "val"), _loss_key(rows[0], "train")
        if val_key is None or train_key is None:
            return {
                "error": "metrics lack train/val loss columns",
                "columns": sorted(rows[0]),
            }
        val = np.array([r[val_key] for r in rows], dtype=np.float64)
        train = np.array([r[train_key] for r in rows], dtype=np.float64)
        best = int(np.nanargmin(val))
        window = min(5, len(rows))
        slope_val = float(np.polyfit(np.arange(window), val[-window:], 1)[0])
        slope_train = float(np.polyfit(np.arange(window), train[-window:], 1)[0])
        rel_change = abs(val[-1] - val[-window]) / max(abs(val[-window]), 1e-12)
        flags = []
        if not np.isfinite(val).all() or not np.isfinite(train).all():
            flags.append("non_finite_loss")
        if len(rows) > window and slope_val > 0 and slope_train < 0:
            flags.append("possible_overfitting (val rising while train falls)")
        if len(rows) > window and rel_change < 0.01:
            flags.append("plateau (<1% val-loss change over last 5 epochs)")
        if val[-1] > 1.05 * val[best]:
            flags.append("final_val_loss_worse_than_best")
        ap_key = next((k for k in ("val_ap50", "val_map") if k in rows[0]), None)
        result = {
            "epochs_logged": len(rows),
            "best_epoch": int(rows[best].get("epoch", best + 1)),
            "best_val_loss": round(float(val[best]), 4),
            "final_train_loss": round(float(train[-1]), 4),
            "final_val_loss": round(float(val[-1]), 4),
            "generalisation_gap_final": round(float(val[-1] - train[-1]), 4),
            "val_loss_slope_last_epochs": round(slope_val, 5),
            "train_loss_slope_last_epochs": round(slope_train, 5),
            "flags": flags or ["none"],
        }
        if ap_key:
            ap = np.array([r[ap_key] for r in rows], dtype=np.float64)
            result["best_val_ap50"] = round(float(np.nanmax(ap)), 4)
            result["final_val_ap50"] = round(float(ap[-1]), 4)
        return result

    # ---- dispatch --------------------------------------------------------- #
    def call(self, name: str, arguments: dict[str, Any] | None) -> dict:
        """Execute a tool by name; errors are returned, never raised."""
        func = getattr(self, name, None)
        if name not in TOOL_NAMES or func is None:
            return {"error": f"unknown tool '{name}'", "available": TOOL_NAMES}
        try:
            return func(**(arguments or {}))
        except TypeError as exc:
            return {"error": f"bad arguments for {name}: {exc}"}
        except Exception as exc:  # noqa: BLE001 - surface to the LLM
            return {"error": f"{type(exc).__name__}: {exc}"}


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "compute_bbox_area_stats",
        "description": (
            "Parse the COCO JSON and compute exact bounding-box area "
            "statistics (pixels, fraction of image, aspect ratio), per class."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "Optional class name filter.",
                }
            },
        },
    },
    {
        "name": "find_suspicious_boxes",
        "description": (
            "Scan every annotation for suspiciously small boxes (relative "
            "area or side length), extreme aspect ratios or out-of-bounds "
            "boxes. Returns counts and the worst examples."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "min_relative_area": {
                    "type": "number",
                    "description": "Box/image area fraction.",
                },
                "min_side_px": {"type": "number"},
                "max_aspect_ratio": {"type": "number"},
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "name": "class_balance",
        "description": (
            "Count annotations and images per class; report imbalance ratio, "
            "normalised entropy and a verdict."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "find_duplicate_boxes",
        "description": (
            "Find near-duplicate annotations (same image and class, IoU above "
            "a threshold)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "iou_threshold": {"type": "number"},
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "name": "summarize_training_metrics",
        "description": (
            "Analyse the training log: best epoch, generalisation gap, loss "
            "trends and overfitting/plateau/NaN flags."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
]
TOOL_NAMES = [spec["name"] for spec in TOOL_SPECS]
SEARCH_TOOL_SPEC = {
    "name": "search_context",
    "description": (
        "Retrieve additional context chunks (dataset summary, per-image "
        "annotation tables, epoch windows) relevant to a query."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "k": {"type": "integer", "description": "chunks (<=8)"},
        },
        "required": ["query"],
    },
}


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    """A retrievable text unit with provenance metadata."""

    chunk_id: str
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def build_coco_chunks(coco: dict, images_per_chunk: int = 8) -> list[Chunk]:
    """Create summary, per-class and per-image-window chunks from COCO JSON."""
    rows = build_annotation_table(coco)
    images = sorted(coco["images"], key=lambda i: i["id"])
    chunks: list[Chunk] = []
    sizes = [(i["width"], i["height"]) for i in images]
    per_img: dict[int, list[dict]] = {i["id"]: [] for i in images}
    for r in rows:
        per_img[r["image_id"]].append(r)
    counts = [len(v) for v in per_img.values()]
    cat_counts = {c["name"]: 0 for c in coco["categories"]}
    for r in rows:
        cat_counts[r["category"]] += 1
    info = coco.get("info", {})
    chunks.append(
        Chunk(
            "coco:summary",
            "coco_summary",
            (
                f"Dataset summary ({info.get('description', 'COCO dataset')}). "
                f"{len(images)} images, {len(rows)} annotations, "
                f"{len(cat_counts)} categories {list(cat_counts)}. "
                f"Annotations per image: mean {np.mean(counts):.2f}, "
                f"min {min(counts)}, max {max(counts)}; images without annotations: "
                f"{sum(1 for c in counts if c == 0)}. "
                f"Image widths {min(s[0] for s in sizes)}-"
                f"{max(s[0] for s in sizes)} px, "
                f"heights {min(s[1] for s in sizes)}-"
                f"{max(s[1] for s in sizes)} px. "
                f"Annotations per class: {cat_counts}. "
                f"Overall bbox area px: {describe([r['bbox_area'] for r in rows])}."
            ),
            {"images": len(images), "annotations": len(rows)},
        )
    )
    for name in cat_counts:
        sel = [r for r in rows if r["category"] == name]
        chunks.append(
            Chunk(
                f"coco:category:{name}",
                "coco_category",
                (
                    f"Class '{name}': {len(sel)} annotations in "
                    f"{len({r['image_id'] for r in sel})} images. "
                    f"bbox area px {describe([r['bbox_area'] for r in sel])}; "
                    f"relative area (fraction of image) "
                    f"{describe([r['rel_area'] for r in sel])}; "
                    f"aspect ratio {describe([r['aspect'] for r in sel])}."
                ),
                {"category": name},
            )
        )
    for start in range(0, len(images), images_per_chunk):
        window = images[start : start + images_per_chunk]
        lines = []
        for img in window:
            anns = per_img[img["id"]]
            desc = (
                "; ".join(
                    f"ann {a['ann_id']} {a['category']} bbox_xywh="
                    f"{[round(v) for v in a['bbox']]} area={a['bbox_area']:.0f}px "
                    f"({100 * a['rel_area']:.2f}% of image)"
                    for a in anns
                )
                or "no annotations"
            )
            lines.append(
                f"Image {img['id']} {img['file_name']} "
                f"{img['width']}x{img['height']}: {desc}."
            )
        first, last = window[0]["id"], window[-1]["id"]
        chunks.append(
            Chunk(
                f"coco:images:{first}-{last}",
                "coco_images",
                "\n".join(lines),
                {"image_ids": [first, last]},
            )
        )
    return chunks


def build_metrics_chunks(
    metrics: list[dict[str, Any]], epochs_per_chunk: int = 5
) -> list[Chunk]:
    """Summary chunk plus windows of per-epoch metrics."""
    if not metrics:
        return []
    summary = AuditTools(
        {"images": [], "annotations": [], "categories": []}, metrics
    ).summarize_training_metrics()
    chunks = [
        Chunk(
            "metrics:summary",
            "metrics_summary",
            f"Training summary: {json.dumps(summary)}",
            summary,
        )
    ]
    keys = [k for k in metrics[0] if k not in ("epoch_time_s",)]
    for start in range(0, len(metrics), epochs_per_chunk):
        window = metrics[start : start + epochs_per_chunk]
        lines = []
        for row in window:
            parts = ", ".join(
                f"{k}={row[k]:.4g}" if isinstance(row[k], float) else f"{k}={row[k]}"
                for k in keys
                if k in row and k != "epoch"
            )
            lines.append(f"Epoch {row.get('epoch')}: {parts}")
        first, last = window[0].get("epoch"), window[-1].get("epoch")
        chunks.append(
            Chunk(
                f"metrics:epochs:{first}-{last}",
                "metrics_epochs",
                "\n".join(lines),
                {"epochs": [first, last]},
            )
        )
    return chunks


# --------------------------------------------------------------------------- #
# Embeddings + vector store
# --------------------------------------------------------------------------- #
class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Dense semantic embeddings (downloads the model on first use)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> None:
        return None

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)


class TfidfEmbedder:
    """Lexical TF-IDF vectors; offline fallback with no model download."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.name = "tfidf"
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[\w\-]+\b",
        )

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        mat = self.vectorizer.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.maximum(norms, 1e-12)


def make_embedder(kind: str = "auto") -> Embedder:
    """Create an embedder; ``auto`` tries sentence-transformers, then TF-IDF."""
    if kind == "tfidf":
        return TfidfEmbedder()
    if kind in ("sbert", "auto"):
        try:
            return SentenceTransformerEmbedder()
        except Exception as exc:  # noqa: BLE001 - offline / missing model
            if kind == "sbert":
                raise
            LOGGER.warning(
                "sentence-transformers unavailable (%s); "
                "falling back to TF-IDF embeddings",
                exc,
            )
            return TfidfEmbedder()
    raise ValueError(f"unknown embedder: {kind}")


class VectorStore:
    """Exact cosine-similarity store (normalised vectors + dot product).

    For the few hundred chunks produced by a dataset audit, brute-force exact
    search is faster and simpler than an ANN index, with no recall loss.
    """

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def build(self, chunks: list[Chunk]) -> None:
        texts = [c.text for c in chunks]
        self.embedder.fit(texts)
        self.chunks = list(chunks)
        self.matrix = self.embedder.embed(texts)

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        q = self.embedder.embed([query])[0]
        scores = self.matrix @ q
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.matrix)
        save_json([vars(c) for c in self.chunks], directory / "chunks.json")

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder) -> "VectorStore":
        directory = Path(directory)
        store = cls(embedder)
        store.matrix = np.load(directory / "embeddings.npy")
        store.chunks = [Chunk(**c) for c in load_json(directory / "chunks.json")]
        return store


# --------------------------------------------------------------------------- #
# LLM backends
# --------------------------------------------------------------------------- #
Dispatch = Callable[[str, dict], dict]


@dataclass
class ToolCall:
    name: str
    arguments: dict
    result: dict


class AnthropicBackend:
    """Claude tool-use loop (``tool_use`` / ``tool_result`` blocks)."""

    name = "anthropic"

    def __init__(
        self,
        model: str | None = None,
        client: Any = None,
        max_tokens: int = 1500,
        max_steps: int = 6,
    ):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("AUDITOR_MODEL", "claude-sonnet-5-5")
        self.max_tokens, self.max_steps = max_tokens, max_steps

    def run(
        self, system: str, user: str, tools: list[dict], dispatch: Dispatch
    ) -> tuple[str, list[ToolCall]]:
        messages: list[dict] = [{"role": "user", "content": user}]
        calls: list[ToolCall] = []
        for _ in range(self.max_steps):
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                tools=tools,
                messages=messages,
            )
            if resp.stop_reason != "tool_use":
                text = "".join(b.text for b in resp.content if b.type == "text")
                return text.strip(), calls
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                result = dispatch(block.name, dict(block.input))
                calls.append(ToolCall(block.name, dict(block.input), result))
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result),
                        "is_error": "error" in result,
                    }
                )
            messages.append({"role": "user", "content": results})
        raise RuntimeError(f"no final answer after {self.max_steps} tool rounds")


class OpenAIBackend:
    """OpenAI function-calling loop (``tool_calls`` / ``role=tool``)."""

    name = "openai"

    def __init__(
        self, model: str | None = None, client: Any = None, max_steps: int = 6
    ):
        if client is None:
            from openai import OpenAI

            client = OpenAI()
        self.client = client
        self.model = model or os.environ.get("AUDITOR_MODEL", "gpt-4o-mini")
        self.max_steps = max_steps

    def run(
        self, system: str, user: str, tools: list[dict], dispatch: Dispatch
    ) -> tuple[str, list[ToolCall]]:
        oa_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in tools
        ]
        messages: list[dict] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        calls: list[ToolCall] = []
        for _ in range(self.max_steps):
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=oa_tools
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return (msg.content or "").strip(), calls
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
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
                args = json.loads(tc.function.arguments or "{}")
                result = dispatch(tc.function.name, args)
                calls.append(ToolCall(tc.function.name, args, result))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    }
                )
        raise RuntimeError(f"no final answer after {self.max_steps} tool rounds")


class MockBackend:
    """Keyword router that *simulates* tool selection. NOT an LLM.

    Exists so the retrieval, tool dispatch and logging plumbing can be tested
    offline and deterministically; answers are templated from tool output.
    """

    name = "mock"
    ROUTES = [
        (
            ("small", "tiny", "suspicious", "sliver", "outlier"),
            "find_suspicious_boxes",
            {},
        ),
        (("imbalance", "balance", "class distribution"), "class_balance", {}),
        (("area", "size distribution"), "compute_bbox_area_stats", {}),
        (("duplicate", "overlap"), "find_duplicate_boxes", {}),
        (
            ("train", "loss", "overfit", "epoch", "metric", "plateau"),
            "summarize_training_metrics",
            {},
        ),
    ]

    def run(
        self, system: str, user: str, tools: list[dict], dispatch: Dispatch
    ) -> tuple[str, list[ToolCall]]:
        question = user.rsplit("Question:", 1)[-1].lower()
        calls = []
        for keywords, tool, args in self.ROUTES:
            if any(k in question for k in keywords):
                calls.append(ToolCall(tool, args, dispatch(tool, args)))
        if not calls:
            return (
                "[mock] No tool matched; see the retrieved context chunks "
                "for grounding."
            ), calls
        lines = ["[mock backend - templated, not LLM-written]"]
        for call in calls:
            lines.append(f"- {call.name}: {json.dumps(call.result)[:600]}")
        return "\n".join(lines), calls


# --------------------------------------------------------------------------- #
# The auditor
# --------------------------------------------------------------------------- #
@dataclass
class AuditResponse:
    question: str
    answer: str
    retrieved: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return vars(self)


class DataAuditor:
    """RAG + tool-calling orchestration over the dataset and metrics."""

    def __init__(
        self,
        coco_path: str | Path,
        metrics_path: str | Path | None,
        backend: Any,
        embedder: Embedder | None = None,
        top_k: int = 5,
    ):
        self.coco = load_json(coco_path)
        self.metrics = load_metrics(metrics_path) if metrics_path else []
        self.tools = AuditTools(self.coco, self.metrics)
        self.backend = backend
        self.top_k = top_k
        self.store = VectorStore(embedder or make_embedder("auto"))
        self.store.build(
            build_coco_chunks(self.coco) + build_metrics_chunks(self.metrics)
        )
        LOGGER.info(
            "indexed %d chunks with %s",
            len(self.store.chunks),
            self.store.embedder.name,
        )

    def _dispatch(self, name: str, args: dict) -> dict:
        if name == "search_context":
            hits = self.store.search(
                str(args.get("query", "")), min(int(args.get("k", 4)), 8)
            )
            return {
                "chunks": [
                    {"chunk_id": c.chunk_id, "score": round(s, 3), "text": c.text}
                    for c, s in hits
                ]
            }
        return self.tools.call(name, args)

    @staticmethod
    def _format_context(hits: list[tuple[Chunk, float]]) -> str:
        blocks = [f"[{c.chunk_id}] (similarity {s:.2f})\n{c.text}" for c, s in hits]
        return "<retrieved_context>\n" + "\n\n".join(blocks) + "\n</retrieved_context>"

    def ask(self, question: str) -> AuditResponse:
        """Retrieve grounding chunks, then let the LLM reason and call tools."""
        hits = self.store.search(question, self.top_k)
        user = f"{self._format_context(hits)}\n\nQuestion: {question}"
        answer, calls = self.backend.run(
            SYSTEM_PROMPT, user, TOOL_SPECS + [SEARCH_TOOL_SPEC], self._dispatch
        )
        return AuditResponse(
            question=question,
            answer=answer,
            retrieved=[{"chunk_id": c.chunk_id, "score": round(s, 3)} for c, s in hits],
            tool_calls=[
                {"name": c.name, "arguments": c.arguments, "result": c.result}
                for c in calls
            ],
            backend=getattr(self.backend, "name", "custom"),
        )


DEMO_QUESTIONS = [
    "Are there any suspiciously small bounding boxes in the dataset? "
    "Show the worst offenders.",
    "Is the dataset class-imbalanced? What should I do about it?",
    "How did training go - any signs of overfitting or a plateau?",
    "Compare the bounding-box area distribution of each class and check "
    "for duplicate annotations.",
]


def run_demo(auditor: DataAuditor, out_dir: Path) -> list[AuditResponse]:
    """Run the demo questions, print them and persist JSON + Markdown logs."""
    responses = []
    md = [
        "# Auditor demo log",
        f"\nBackend: `{auditor.backend.name}`  \n"
        f"Embedder: `{auditor.store.embedder.name}`\n",
    ]
    for question in DEMO_QUESTIONS:
        resp = auditor.ask(question)
        responses.append(resp)
        tool_names = [c["name"] for c in resp.tool_calls]
        print(
            f"\nQ: {question}\n  retrieved: "
            f"{[r['chunk_id'] for r in resp.retrieved]}\n  tools: {tool_names}\n"
            f"A: {resp.answer}\n"
        )
        md += [
            f"## Q: {question}",
            "",
            f"**Retrieved chunks:** {', '.join(r['chunk_id'] for r in resp.retrieved)}",
            "",
            f"**Tool calls:** {tool_names or 'none'}",
            "",
        ]
        for call in resp.tool_calls:
            payload = {
                "tool": call["name"],
                "args": call["arguments"],
                "result": call["result"],
            }
            md += [f"```json\n{json.dumps(payload, indent=2)[:2500]}\n```", ""]
        md += ["**Answer:**", "", resp.answer, ""]
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json([r.to_dict() for r in responses], out_dir / "auditor_demo.json")
    (out_dir / "auditor_demo.md").write_text("\n".join(md), encoding="utf-8")
    return responses


def make_backend(name: str, model: str | None) -> Any:
    """Create an LLM backend, failing early with an actionable message."""
    needs_key = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
    if name in needs_key and not os.environ.get(needs_key[name]):
        raise SystemExit(
            f"{needs_key[name]} is not set. Export it, or run offline with "
            "--backend mock (keyword router, not an LLM)."
        )
    if name == "anthropic":
        return AnthropicBackend(model=model)
    if name == "openai":
        return OpenAIBackend(model=model)
    if name == "mock":
        return MockBackend()
    raise ValueError(f"unknown backend: {name}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coco", default="data/annotations.json")
    parser.add_argument("--metrics", default="runs/armnet/metrics.jsonl")
    parser.add_argument(
        "--backend", choices=["anthropic", "openai", "mock"], default="anthropic"
    )
    parser.add_argument(
        "--model", default=None, help="override model id (or set AUDITOR_MODEL)"
    )
    parser.add_argument(
        "--embedder", choices=["auto", "sbert", "tfidf"], default="auto"
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="run demo questions")
    mode.add_argument("--query", help="ask a single question")
    mode.add_argument("--interactive", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if not Path(args.coco).is_file():
        raise SystemExit(f"{args.coco} not found - run the Phase 1 pipeline first.")
    metrics = args.metrics if Path(args.metrics).exists() else None
    if metrics is None:
        LOGGER.warning(
            "metrics log %s not found; training questions disabled", args.metrics
        )
    auditor = DataAuditor(
        args.coco,
        metrics,
        make_backend(args.backend, args.model),
        make_embedder(args.embedder),
        args.top_k,
    )
    auditor.store.save(args.out_dir / "vector_store")
    if args.query:
        resp = auditor.ask(args.query)
        print(json.dumps(resp.to_dict(), indent=2))
    elif args.interactive:
        while True:
            try:
                question = input("audit> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question in ("", "exit", "quit"):
                break
            print(auditor.ask(question).answer)
    else:
        run_demo(auditor, args.out_dir)


if __name__ == "__main__":
    main()

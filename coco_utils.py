"""Shared COCO helpers: JSON IO, mask <-> polygon conversion and validation.

Only light dependencies (numpy, OpenCV) are imported here so that every stage
of the pipeline (scraping, training, auditing) can reuse the same code.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

COCO_TOP_LEVEL_REQUIRED = ("images", "annotations", "categories")
BOUNDS_TOLERANCE_PX = 1.0


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def load_json(path: str | Path) -> Any:
    """Read a JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(obj: Any, path: str | Path, indent: int | None = 2) -> None:
    """Write ``obj`` as JSON, creating parent directories when needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=indent)


# --------------------------------------------------------------------------- #
# Mask <-> polygon
# --------------------------------------------------------------------------- #
def mask_to_polygons(
    mask: np.ndarray, min_area_px: float = 16.0, epsilon_frac: float = 0.002
) -> list[list[float]]:
    """Convert a binary mask to COCO polygons (flat ``[x1, y1, x2, y2, ...]``).

    Args:
        mask: ``(H, W)`` array, non-zero pixels are foreground.
        min_area_px: contours smaller than this are discarded as speckle.
        epsilon_frac: Douglas-Peucker tolerance as a fraction of the contour
            perimeter (0 disables simplification).

    Returns:
        A list of polygons; each has at least 3 vertices (6 numbers).
    """
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area_px:
            continue
        if epsilon_frac > 0:
            eps = epsilon_frac * cv2.arcLength(contour, True)
            contour = cv2.approxPolyDP(contour, eps, True)
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue
        polygons.append([float(v) for v in points.reshape(-1)])
    return polygons


def polygons_to_mask(
    polygons: list[list[float]], height: int, width: int
) -> np.ndarray:
    """Rasterise COCO polygons into a ``uint8`` ``(H, W)`` binary mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        pts = np.round(np.asarray(poly, dtype=np.float64).reshape(-1, 2))
        cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
    return mask


def polygon_area(points: np.ndarray) -> float:
    """Absolute polygon area via the shoelace formula; ``points`` is ``(N, 2)``."""
    if len(points) < 3:
        return 0.0
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def xyxy_to_xywh(box: tuple[float, float, float, float]) -> list[float]:
    """Convert ``(x1, y1, x2, y2)`` to COCO ``[x, y, w, h]``."""
    x1, y1, x2, y2 = box
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def xywh_to_xyxy(box: list[float]) -> tuple[float, float, float, float]:
    """Convert COCO ``[x, y, w, h]`` to ``(x1, y1, x2, y2)``."""
    x, y, w, h = box
    return (float(x), float(y), float(x + w), float(y + h))


def box_iou_xyxy(box_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """IoU between one box ``(4,)`` and many boxes ``(M, 4)`` (xyxy)."""
    boxes_b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    ix1 = np.maximum(box_a[0], boxes_b[:, 0])
    iy1 = np.maximum(box_a[1], boxes_b[:, 1])
    ix2 = np.minimum(box_a[2], boxes_b[:, 2])
    iy2 = np.minimum(box_a[3], boxes_b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = max(box_a[2] - box_a[0], 0) * max(box_a[3] - box_a[1], 0)
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0, None) * np.clip(
        boxes_b[:, 3] - boxes_b[:, 1], 0, None
    )
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _check_images(images: list, errors: list[str]) -> dict[int, dict]:
    by_id: dict[int, dict] = {}
    for pos, img in enumerate(images):
        tag = f"images[{pos}]"
        if not isinstance(img, dict):
            errors.append(f"{tag}: must be an object")
            continue
        img_id = img.get("id")
        if not isinstance(img_id, int) or isinstance(img_id, bool):
            errors.append(f"{tag}: 'id' must be an int")
        elif img_id in by_id:
            errors.append(f"{tag}: duplicate image id {img_id}")
        else:
            by_id[img_id] = img
        if not isinstance(img.get("file_name"), str) or not img["file_name"]:
            errors.append(f"{tag}: 'file_name' must be a non-empty string")
        for key in ("width", "height"):
            val = img.get(key)
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                errors.append(f"{tag}: '{key}' must be a positive int")
    return by_id


def _check_categories(categories: list, errors: list[str]) -> set[int]:
    ids: set[int] = set()
    for pos, cat in enumerate(categories):
        tag = f"categories[{pos}]"
        if not isinstance(cat, dict):
            errors.append(f"{tag}: must be an object")
            continue
        cat_id = cat.get("id")
        if not isinstance(cat_id, int) or isinstance(cat_id, bool):
            errors.append(f"{tag}: 'id' must be an int")
        elif cat_id in ids:
            errors.append(f"{tag}: duplicate category id {cat_id}")
        else:
            ids.add(cat_id)
        if not isinstance(cat.get("name"), str) or not cat["name"]:
            errors.append(f"{tag}: 'name' must be a non-empty string")
    return ids


def _check_segmentation(seg: Any, img: dict | None, tag: str, errors: list[str]):
    if isinstance(seg, dict):  # RLE: only structural check
        if "counts" not in seg or "size" not in seg:
            errors.append(f"{tag}: RLE segmentation needs 'counts' and 'size'")
        return
    if not isinstance(seg, list):
        errors.append(f"{tag}: 'segmentation' must be a list or RLE dict")
        return
    for p_idx, poly in enumerate(seg):
        ptag = f"{tag}.segmentation[{p_idx}]"
        if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2:
            errors.append(f"{ptag}: polygon needs an even count of >= 6 numbers")
            continue
        if not all(_is_number(v) for v in poly):
            errors.append(f"{ptag}: polygon contains non-numeric values")
            continue
        if img is not None:
            xs, ys = poly[0::2], poly[1::2]
            tol = BOUNDS_TOLERANCE_PX
            if (
                min(xs) < -tol
                or min(ys) < -tol
                or max(xs) > img["width"] + tol
                or max(ys) > img["height"] + tol
            ):
                errors.append(f"{ptag}: vertices fall outside the image")


def _check_annotations(
    anns: list,
    images: dict[int, dict],
    cat_ids: set[int],
    errors: list[str],
) -> None:
    seen: set[int] = set()
    for pos, ann in enumerate(anns):
        tag = f"annotations[{pos}]"
        if not isinstance(ann, dict):
            errors.append(f"{tag}: must be an object")
            continue
        ann_id = ann.get("id")
        if not isinstance(ann_id, int) or isinstance(ann_id, bool):
            errors.append(f"{tag}: 'id' must be an int")
        elif ann_id in seen:
            errors.append(f"{tag}: duplicate annotation id {ann_id}")
        else:
            seen.add(ann_id)
        img = images.get(ann.get("image_id"))
        if img is None:
            errors.append(f"{tag}: image_id {ann.get('image_id')!r} not in images")
        if ann.get("category_id") not in cat_ids:
            errors.append(
                f"{tag}: category_id {ann.get('category_id')!r} not in categories"
            )
        bbox = ann.get("bbox")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not all(_is_number(v) for v in bbox)
        ):
            errors.append(f"{tag}: 'bbox' must be [x, y, w, h] numbers")
        else:
            x, y, w, h = bbox
            if w <= 0 or h <= 0:
                errors.append(f"{tag}: bbox width/height must be > 0")
            if img is not None:
                tol = BOUNDS_TOLERANCE_PX
                if (
                    x < -tol
                    or y < -tol
                    or x + w > img["width"] + tol
                    or y + h > img["height"] + tol
                ):
                    errors.append(f"{tag}: bbox falls outside the image")
        area = ann.get("area")
        if not _is_number(area) or area <= 0:
            errors.append(f"{tag}: 'area' must be a number > 0")
        if ann.get("iscrowd") not in (0, 1):
            errors.append(f"{tag}: 'iscrowd' must be 0 or 1")
        if "segmentation" in ann:
            _check_segmentation(ann["segmentation"], img, tag, errors)


def validate_coco(
    data: dict, image_dir: str | Path | None = None, max_errors: int = 200
) -> list[str]:
    """Validate a COCO detection/segmentation dictionary.

    Checks required keys, id uniqueness, referential integrity, bbox/polygon
    sanity and bounds, and (optionally) that every image file exists.

    Returns:
        A list of human-readable problems; empty when the file is compliant.
    """
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["root must be a JSON object"]
    for key in COCO_TOP_LEVEL_REQUIRED:
        if not isinstance(data.get(key), list):
            errors.append(f"missing or non-list top-level key '{key}'")
    if errors:
        return errors
    images = _check_images(data["images"], errors)
    cat_ids = _check_categories(data["categories"], errors)
    _check_annotations(data["annotations"], images, cat_ids, errors)
    if image_dir is not None:
        root = Path(image_dir)
        for img in images.values():
            if isinstance(img.get("file_name"), str):
                if not (root / img["file_name"]).is_file():
                    errors.append(f"image file not found: {img['file_name']}")
    return errors[:max_errors]


def assert_valid_coco(path: str | Path, image_dir: str | Path | None = None):
    """Load ``path`` and raise ``ValueError`` listing problems if non-compliant."""
    data = load_json(path)
    errors = validate_coco(data, image_dir=image_dir)
    if errors:
        preview = "\n  - ".join(errors[:20])
        raise ValueError(
            f"{path} failed COCO validation ({len(errors)} problems):\n  - {preview}"
        )
    return data

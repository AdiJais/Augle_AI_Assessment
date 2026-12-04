"""Custom PyTorch dataset for COCO annotations with OpenCV preprocessing.

Geometry conventions
--------------------
* Every geometric operation is a 3x3 homogeneous matrix. The *same* matrix is
  applied to the image (``cv2.warpAffine``) and to annotation coordinates
  (:func:`transform_points`), so pixels and labels cannot drift apart.
* Instance masks are produced by transforming the polygons and clipping them
  *exactly* to the frame (Sutherland-Hodgman) before rasterising; boxes are
  the tight extent of the clipped polygons (never a loose rotated-corner box).
* Annotations whose visible area falls below ``min_visibility`` are dropped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from coco_utils import load_json, polygon_area

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PAD_VALUE = 114


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PreprocessConfig:
    """All preprocessing / augmentation hyper-parameters."""

    input_size: int = 256
    output_stride: int = 4
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    # affine augmentation ranges
    max_rotation_deg: float = 15.0
    scale_range: tuple[float, float] = (0.75, 1.25)
    translate_frac: float = 0.10
    max_shear_deg: float = 5.0
    hflip_prob: float = 0.5
    # photometric augmentation
    brightness_delta: float = 0.2
    contrast_range: tuple[float, float] = (0.8, 1.2)
    # annotation filtering
    min_visibility: float = 0.35
    min_box_side: float = 2.0
    # target encoding
    max_objects: int = 64
    gaussian_min_overlap: float = 0.7


# --------------------------------------------------------------------------- #
# Geometry primitives
# --------------------------------------------------------------------------- #
def translation_matrix(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def letterbox_params(width: int, height: int, size: int) -> tuple[int, int, int, int]:
    """Aspect-preserving fit into ``size x size``.

    Returns ``(new_w, new_h, pad_left, pad_top)`` using integer pixel sizes.
    """
    scale = min(size / width, size / height)
    new_w = max(1, min(size, int(round(width * scale))))
    new_h = max(1, min(size, int(round(height * scale))))
    return new_w, new_h, (size - new_w) // 2, (size - new_h) // 2


def letterbox_matrix(width: int, height: int, size: int) -> np.ndarray:
    """3x3 matrix equivalent to :func:`letterbox_image` (exact, per-axis)."""
    new_w, new_h, left, top = letterbox_params(width, height, size)
    return np.array(
        [[new_w / width, 0, left], [0, new_h / height, top], [0, 0, 1]],
        dtype=np.float64,
    )


def letterbox_image(image: np.ndarray, size: int) -> np.ndarray:
    """Resize with ``INTER_AREA`` (anti-aliased) and pad to a square canvas."""
    height, width = image.shape[:2]
    new_w, new_h, left, top = letterbox_params(width, height, size)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, image.shape[2]), PAD_VALUE, dtype=image.dtype)
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def hflip_matrix(size: int) -> np.ndarray:
    """Horizontal mirror ``x' = size - x`` as a 3x3 matrix."""
    return np.array([[-1, 0, size], [0, 1, 0], [0, 0, 1]], dtype=np.float64)


def affine_matrix(
    size: int,
    angle_deg: float,
    scale: float,
    shear_deg: float,
    tx: float,
    ty: float,
) -> np.ndarray:
    """Rotation + isotropic scale + x-shear + translation about the centre."""
    theta = math.radians(angle_deg)
    cos, sin = math.cos(theta), math.sin(theta)
    rot_scale = scale * np.array([[cos, -sin], [sin, cos]], dtype=np.float64)
    shear = np.array([[1.0, math.tan(math.radians(shear_deg))], [0.0, 1.0]])
    linear = rot_scale @ shear
    centre = size / 2.0
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :2] = linear
    matrix[:2, 2] = np.array([centre + tx, centre + ty]) - linear @ np.array(
        [centre, centre]
    )
    return matrix


def sample_augmentation_matrix(
    rng: np.random.Generator, cfg: PreprocessConfig
) -> np.ndarray:
    """Draw a random flip + affine matrix (output-canvas coordinates)."""
    size = cfg.input_size
    matrix = affine_matrix(
        size,
        angle_deg=rng.uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg),
        scale=rng.uniform(*cfg.scale_range),
        shear_deg=rng.uniform(-cfg.max_shear_deg, cfg.max_shear_deg),
        tx=rng.uniform(-cfg.translate_frac, cfg.translate_frac) * size,
        ty=rng.uniform(-cfg.translate_frac, cfg.translate_frac) * size,
    )
    if rng.random() < cfg.hflip_prob:
        matrix = matrix @ hflip_matrix(size)
    return matrix


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 3x3 matrix to ``(N, 2)`` points."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homog = np.hstack([points, np.ones((len(points), 1))])
    out = homog @ matrix.T
    return out[:, :2] / out[:, 2:3]


def clip_polygon_to_rect(
    polygon: np.ndarray, x_min: float, y_min: float, x_max: float, y_max: float
) -> np.ndarray:
    """Sutherland-Hodgman clipping of a polygon against an axis-aligned rect.

    Returns an ``(M, 2)`` array (possibly empty).
    """
    edges = (
        (0, x_min, True),  # keep x >= x_min
        (0, x_max, False),  # keep x <= x_max
        (1, y_min, True),  # keep y >= y_min
        (1, y_max, False),  # keep y <= y_max
    )
    output = [tuple(p) for p in np.asarray(polygon, dtype=np.float64)]
    for axis, bound, keep_greater in edges:
        if not output:
            break
        previous = output
        output = []

        def inside(pt, axis=axis, bound=bound, keep_greater=keep_greater):
            return pt[axis] >= bound if keep_greater else pt[axis] <= bound

        for idx, current in enumerate(previous):
            prev_pt = previous[idx - 1]
            if inside(current):
                if not inside(prev_pt):
                    output.append(_intersect(prev_pt, current, axis, bound))
                output.append(current)
            elif inside(prev_pt):
                output.append(_intersect(prev_pt, current, axis, bound))
    return np.asarray(output, dtype=np.float64).reshape(-1, 2)


def _intersect(p0, p1, axis: int, bound: float) -> tuple[float, float]:
    """Intersection of segment p0-p1 with the line ``coord[axis] == bound``."""
    denom = p1[axis] - p0[axis]
    t = 0.0 if denom == 0 else (bound - p0[axis]) / denom
    return (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))


def annotation_polygons(ann: dict) -> list[np.ndarray]:
    """Polygons of a COCO annotation; falls back to the bbox rectangle."""
    segmentation = ann.get("segmentation")
    polys = []
    if isinstance(segmentation, list):
        for flat in segmentation:
            if len(flat) >= 6:
                polys.append(np.asarray(flat, dtype=np.float64).reshape(-1, 2))
    if not polys:
        x, y, w, h = ann["bbox"]
        polys = [np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])]
    return polys


def transform_instance(
    polygons: list[np.ndarray], matrix: np.ndarray, size: int
) -> tuple[list[np.ndarray], np.ndarray | None, float]:
    """Transform + clip one instance to the ``size x size`` frame.

    Returns:
        ``(clipped_polygons, box_xyxy, visibility)`` where ``visibility`` is
        ``clipped_area / unclipped_area`` (0 when fully outside the frame).
    """
    full_area = 0.0
    clipped_polys: list[np.ndarray] = []
    clipped_area = 0.0
    for poly in polygons:
        moved = transform_points(poly, matrix)
        full_area += polygon_area(moved)
        clipped = clip_polygon_to_rect(moved, 0.0, 0.0, float(size), float(size))
        if len(clipped) >= 3 and polygon_area(clipped) > 0:
            clipped_polys.append(clipped)
            clipped_area += polygon_area(clipped)
    if not clipped_polys or full_area <= 0:
        return [], None, 0.0
    pts = np.vstack(clipped_polys)
    box = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])
    return clipped_polys, box, clipped_area / full_area


def rasterize_polygons(polys: list[np.ndarray], size: int) -> np.ndarray:
    """Binary ``(size, size)`` uint8 mask from float polygons."""
    mask = np.zeros((size, size), dtype=np.uint8)
    for poly in polys:
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    return mask


def warp_image(image: np.ndarray, matrix: np.ndarray, size: int) -> np.ndarray:
    """Warp an RGB image with ``matrix`` (linear interpolation, gray border)."""
    return cv2.warpAffine(
        image,
        matrix[:2],
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(PAD_VALUE,) * 3,
    )


def photometric_jitter(
    image: np.ndarray, rng: np.random.Generator, cfg: PreprocessConfig
) -> np.ndarray:
    """Random brightness/contrast jitter (geometry-neutral)."""
    alpha = rng.uniform(*cfg.contrast_range)
    beta = rng.uniform(-cfg.brightness_delta, cfg.brightness_delta) * 255.0
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def normalize_image(image: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """uint8 HWC RGB -> float32 CHW, mean/std normalised."""
    arr = image.astype(np.float32) / 255.0
    arr = (arr - np.asarray(cfg.mean, np.float32)) / np.asarray(cfg.std, np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def denormalize_image(tensor: torch.Tensor, cfg: PreprocessConfig) -> np.ndarray:
    """Inverse of :func:`normalize_image` -> uint8 HWC RGB (for logging)."""
    mean = torch.tensor(cfg.mean, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(cfg.std, device=tensor.device).view(3, 1, 1)
    arr = (tensor.detach() * std + mean).clamp(0, 1) * 255.0
    return arr.byte().permute(1, 2, 0).cpu().numpy()


# --------------------------------------------------------------------------- #
# CenterNet-style target encoding
# --------------------------------------------------------------------------- #
def gaussian_radius(height: float, width: float, min_overlap: float = 0.7) -> float:
    """Largest radius s.t. a box shifted by it still has IoU >= min_overlap.

    Closed-form solution of the three corner-shift cases (CornerNet / CenterNet).
    """
    a1, b1 = 1.0, height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(max(b1**2 - 4 * a1 * c1, 0.0))) / 2
    a2, b2 = 4.0, 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    r2 = (b2 + math.sqrt(max(b2**2 - 4 * a2 * c2, 0.0))) / 2
    a3, b3 = 4 * min_overlap, -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    r3 = (b3 + math.sqrt(max(b3**2 - 4 * a3 * c3, 0.0))) / 2
    return min(r1, r2, r3)


def draw_gaussian(heatmap: np.ndarray, centre: tuple[int, int], radius: int):
    """Splat a 2-D Gaussian (peak 1) onto ``heatmap`` using an element-wise max."""
    diameter = 2 * radius + 1
    sigma = diameter / 6.0
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    gauss = np.exp(-(coords[None, :] ** 2 + coords[:, None] ** 2) / (2 * sigma**2))
    cx, cy = centre
    h, w = heatmap.shape
    left, right = min(cx, radius), min(w - cx, radius + 1)
    top, bottom = min(cy, radius), min(h - cy, radius + 1)
    region = heatmap[cy - top : cy + bottom, cx - left : cx + right]
    patch = gauss[radius - top : radius + bottom, radius - left : radius + right]
    if min(region.shape) > 0 and min(patch.shape) > 0:
        np.maximum(region, patch, out=region)


def encode_targets(
    boxes: np.ndarray,
    labels: np.ndarray,
    masks: np.ndarray,
    num_classes: int,
    cfg: PreprocessConfig,
) -> dict[str, torch.Tensor]:
    """Build heatmap / size / offset / segmentation targets at output stride."""
    stride = cfg.output_stride
    out = cfg.input_size // stride
    heatmap = np.zeros((num_classes, out, out), dtype=np.float32)
    wh = np.zeros((cfg.max_objects, 2), dtype=np.float32)
    offset = np.zeros((cfg.max_objects, 2), dtype=np.float32)
    index = np.zeros(cfg.max_objects, dtype=np.int64)
    reg_mask = np.zeros(cfg.max_objects, dtype=np.float32)
    for k, (box, label) in enumerate(zip(boxes[: cfg.max_objects], labels)):
        fx1, fy1, fx2, fy2 = box / stride
        bw, bh = fx2 - fx1, fy2 - fy1
        if bw <= 0 or bh <= 0:
            continue
        cx, cy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
        ix = int(np.clip(math.floor(cx), 0, out - 1))
        iy = int(np.clip(math.floor(cy), 0, out - 1))
        radius = max(0, int(gaussian_radius(bh, bw, cfg.gaussian_min_overlap)))
        draw_gaussian(heatmap[int(label)], (ix, iy), radius)
        wh[k] = (bw, bh)
        offset[k] = (cx - ix, cy - iy)
        index[k] = iy * out + ix
        reg_mask[k] = 1.0
    if len(masks):
        union = (masks.max(axis=0) > 0).astype(np.float32)
    else:
        union = np.zeros((cfg.input_size, cfg.input_size), np.float32)
    seg = cv2.resize(union, (out, out), interpolation=cv2.INTER_AREA)[None]
    return {
        "heatmap": torch.from_numpy(heatmap),
        "wh": torch.from_numpy(wh),
        "offset": torch.from_numpy(offset),
        "index": torch.from_numpy(index),
        "reg_mask": torch.from_numpy(reg_mask),
        "seg": torch.from_numpy(seg),
    }


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class CocoDetectionDataset(Dataset):
    """Reads a COCO JSON file *from scratch* (no pycocotools).

    Each item is a dict with the normalised image tensor, pixel-space boxes,
    contiguous labels, instance masks and (optionally) dense training targets.
    """

    def __init__(
        self,
        ann_file: str | Path,
        image_dir: str | Path,
        config: PreprocessConfig | None = None,
        image_ids: list[int] | None = None,
        train: bool = False,
        seed: int = 0,
        encode: bool = True,
    ):
        self.cfg = config or PreprocessConfig()
        self.image_dir = Path(image_dir)
        self.train = train
        self.encode = encode
        self.rng = np.random.default_rng(seed)
        coco = load_json(ann_file)
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        self.class_names = [c["name"] for c in cats]
        self.cat_to_idx = {c["id"]: i for i, c in enumerate(cats)}
        self.images = {img["id"]: img for img in coco["images"]}
        self.anns_by_image: dict[int, list[dict]] = {i: [] for i in self.images}
        for ann in coco["annotations"]:
            if ann.get("iscrowd", 0) == 0 and ann["image_id"] in self.images:
                self.anns_by_image[ann["image_id"]].append(ann)
        ids = sorted(self.images) if image_ids is None else list(image_ids)
        unknown = [i for i in ids if i not in self.images]
        if unknown:
            raise KeyError(f"unknown image ids: {unknown[:5]}")
        self.image_ids = ids

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def __len__(self) -> int:
        return len(self.image_ids)

    def load_image(self, image_id: int) -> np.ndarray:
        """Read an image as RGB uint8."""
        path = self.image_dir / self.images[image_id]["file_name"]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"could not read image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def build_matrix(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(total_matrix, augmentation_matrix)`` for one sample.

        ``total = augmentation @ letterbox``; the augmentation is the identity
        when ``train`` is False.
        """
        base = letterbox_matrix(width, height, self.cfg.input_size)
        aug = (
            sample_augmentation_matrix(self.rng, self.cfg) if self.train else np.eye(3)
        )
        return aug @ base, aug

    def __getitem__(self, idx: int) -> dict[str, Any]:
        cfg = self.cfg
        image_id = self.image_ids[idx]
        info = self.images[image_id]
        image = self.load_image(image_id)
        height, width = image.shape[:2]
        if (width, height) != (info["width"], info["height"]):
            raise ValueError(
                f"{info['file_name']}: file is {width}x{height} but JSON says "
                f"{info['width']}x{info['height']}"
            )
        total, aug = self.build_matrix(width, height)
        canvas = letterbox_image(image, cfg.input_size)
        if self.train:
            canvas = warp_image(canvas, aug, cfg.input_size)
            canvas = photometric_jitter(canvas, self.rng, cfg)

        boxes, labels, masks = [], [], []
        for ann in self.anns_by_image[image_id]:
            polys, box, visibility = transform_instance(
                annotation_polygons(ann), total, cfg.input_size
            )
            if box is None or visibility < cfg.min_visibility:
                continue
            if min(box[2] - box[0], box[3] - box[1]) < cfg.min_box_side:
                continue
            boxes.append(box)
            labels.append(self.cat_to_idx[ann["category_id"]])
            masks.append(rasterize_polygons(polys, cfg.input_size))
        size = cfg.input_size
        boxes_np = np.asarray(boxes, np.float32).reshape(-1, 4)
        labels_np = np.asarray(labels, np.int64)
        masks_np = np.stack(masks) if masks else np.zeros((0, size, size), np.uint8)
        sample: dict[str, Any] = {
            "image": torch.from_numpy(normalize_image(canvas, cfg)),
            "boxes": torch.from_numpy(boxes_np),
            "labels": torch.from_numpy(labels_np),
            "masks": torch.from_numpy(masks_np),
            "image_id": image_id,
            "matrix": torch.from_numpy(total.astype(np.float32)),
        }
        if self.encode:
            sample["targets"] = encode_targets(
                boxes_np, labels_np, masks_np, self.num_classes, cfg
            )
        return sample


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack fixed-size tensors; keep variable-size ones as lists."""
    out: dict[str, Any] = {
        "image": torch.stack([b["image"] for b in batch]),
        "boxes": [b["boxes"] for b in batch],
        "labels": [b["labels"] for b in batch],
        "masks": [b["masks"] for b in batch],
        "image_id": [b["image_id"] for b in batch],
    }
    if "targets" in batch[0]:
        out["targets"] = {
            key: torch.stack([b["targets"][key] for b in batch])
            for key in batch[0]["targets"]
        }
    return out


def worker_init_fn(worker_id: int) -> None:
    """Re-seed each DataLoader worker's augmentation RNG deterministically.

    ``torch.initial_seed()`` already derives from the loader's generator, so
    runs are reproducible while different workers/epochs differ.
    """
    info = torch.utils.data.get_worker_info()
    if info is not None:
        info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)


def draw_annotations(
    image: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    scores: np.ndarray | None = None,
    masks: np.ndarray | None = None,
) -> np.ndarray:
    """Draw boxes (and optional masks) on an RGB uint8 image copy."""
    canvas = image.copy()
    palette = [(60, 200, 60), (230, 60, 60), (60, 120, 240), (240, 190, 40)]
    if masks is not None and len(masks):
        overlay = canvas.copy()
        for i, mask in enumerate(masks):
            overlay[mask > 0] = palette[int(labels[i]) % len(palette)]
        canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
    for i, box in enumerate(np.asarray(boxes).reshape(-1, 4)):
        colour = palette[int(labels[i]) % len(palette)]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 1)
        text = class_names[int(labels[i])]
        if scores is not None:
            text += f" {float(scores[i]):.2f}"
        cv2.putText(
            canvas,
            text,
            (x1, max(y1 - 3, 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            colour,
            1,
            cv2.LINE_AA,
        )
    return canvas

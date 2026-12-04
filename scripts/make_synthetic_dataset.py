"""Generate a tiny synthetic robot-arm-like dataset for offline smoke tests.

The synthetic scenes are *not* a substitute for the real scraped dataset; they
only let the whole pipeline (annotation -> COCO -> training -> auditing) be
exercised without network access or model downloads. Annotation goes through
the production :func:`collect_and_annotate.annotate_images` with a stub labeler
that returns the known ground-truth masks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect_and_annotate import (  # noqa: E402
    CurationConfig,
    Detection,
    annotate_images,
)

PROMPTS = ("robot arm", "gripper")


def _arm_polygon(rng, w, h):
    cx, cy = rng.uniform(0.25 * w, 0.75 * w), rng.uniform(0.25 * h, 0.75 * h)
    length = rng.uniform(0.25, 0.5) * min(w, h)
    thick = rng.uniform(0.04, 0.09) * min(w, h)
    ang = rng.uniform(0, np.pi)
    d = np.array([np.cos(ang), np.sin(ang)])
    n = np.array([-d[1], d[0]])
    a, b = np.array([cx, cy]) - d * length / 2, np.array([cx, cy]) + d * length / 2
    pts = np.array([a + n * thick, b + n * thick, b - n * thick, a - n * thick])
    return pts, b


def make_scene(rng, w, h):
    """Return an image and a list of ground-truth Detections."""
    base = rng.integers(60, 200, 3)
    yy = np.linspace(0, 1, h)[:, None, None]
    img = (base[None, None] * (0.7 + 0.3 * yy)).repeat(w, axis=1)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    dets = []
    for _ in range(int(rng.integers(1, 3))):
        poly, tip = _arm_polygon(rng, w, h)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        colour = tuple(int(c) for c in rng.integers(0, 255, 3))
        img[mask > 0] = colour
        x, y, bw, bh = cv2.boundingRect(mask)
        dets.append(Detection((x, y, x + bw, y + bh), "robot arm", 0.9, mask))
        gm = np.zeros((h, w), np.uint8)
        radius = int(0.03 * min(w, h)) + 3
        cv2.circle(gm, tuple(int(v) for v in tip), radius, 1, -1)
        img[gm > 0] = (255 - np.array(colour)).tolist()
        gx, gy, gw, gh = cv2.boundingRect(gm)
        dets.append(Detection((gx, gy, gx + gw, gy + gh), "gripper", 0.8, gm))
    return img, dets


def build(out_dir: Path, count: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    truth: dict[str, list[Detection]] = {}
    for i in range(count):
        w, h = (int(v) for v in rng.choice([(640, 480), (800, 600), (512, 512)]))
        img, dets = make_scene(rng, w, h)
        name = f"img_{i:04d}.jpg"
        cv2.imwrite(str(image_dir / name), img)
        truth[name] = dets
    names = iter(sorted(truth))  # annotate_images iterates files in sorted order

    def stub(_rgb, _prompts):
        return truth[next(names)]

    annotate_images(
        image_dir,
        out_dir / "annotations.json",
        stub,
        CurationConfig(prompts=PROMPTS, min_score=0.3),
        preview_dir=out_dir / "preview",
        preview_limit=5,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data_synthetic"))
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build(args.out_dir, args.count, args.seed)

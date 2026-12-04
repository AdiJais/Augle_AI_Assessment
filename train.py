"""Phase 2: train a from-scratch CNN detector (+ mask head) on the COCO data.

Architecture: ``ArmNet`` - a residual encoder (strides 2..32) with an FPN-style
top-down decoder that produces dense predictions at stride 4:

* centre heatmap (one channel per class), box size and sub-pixel offset
  (CenterNet formulation), and
* an auxiliary foreground-segmentation head that exploits the SAM masks.

Everything below (model, loss, scheduler, early stopping, AP metric, training
loop, tracking) is implemented manually - no Trainer wrappers, no pretrained or
off-the-shelf backbones.

Example::

    python train.py --ann data/annotations.json --image-dir data/images
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from coco_utils import assert_valid_coco, box_iou_xyxy, load_json, save_json
from dataset import (
    CocoDetectionDataset,
    PreprocessConfig,
    collate_fn,
    denormalize_image,
    draw_annotations,
    worker_init_fn,
)

LOGGER = logging.getLogger("train")


# --------------------------------------------------------------------------- #
# Configuration / reproducibility
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    ann_file: str = "data/annotations.json"
    image_dir: str = "data/images"
    run_dir: str = "runs"
    run_name: str = "armnet"
    epochs: int = 60
    batch_size: int = 16
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    min_lr_ratio: float = 0.02
    grad_clip: float = 5.0
    patience: int = 12
    min_delta: float = 1e-3
    val_fraction: float = 0.2
    input_size: int = 256
    base_width: int = 32
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    amp: bool = False
    tracker: str = "tensorboard"  # tensorboard | wandb | none
    wandb_project: str = "augle-armnet"
    num_vis: int = 8
    score_thr: float = 0.3
    topk: int = 20


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed python/numpy/torch (+CUDA) and request deterministic kernels."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class ConvBNAct(nn.Sequential):
    """Conv(bias-free) -> BatchNorm -> ReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, stride, kernel // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    """Basic 2x(3x3) residual block with a projection shortcut when needed."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvBNAct(in_ch, out_ch, 3, stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.shortcut(x))


def _stage(in_ch: int, out_ch: int, blocks: int) -> nn.Sequential:
    layers = [ResidualBlock(in_ch, out_ch, stride=2)]
    layers += [ResidualBlock(out_ch, out_ch) for _ in range(blocks - 1)]
    return nn.Sequential(*layers)


def _head(in_ch: int, out_ch: int, bias: float = 0.0) -> nn.Sequential:
    final = nn.Conv2d(in_ch, out_ch, 1)
    nn.init.constant_(final.bias, bias)
    return nn.Sequential(ConvBNAct(in_ch, in_ch, 3), final)


class ArmNet(nn.Module):
    """Residual encoder + FPN decoder with four dense prediction heads."""

    def __init__(self, num_classes: int, base_width: int = 32):
        super().__init__()
        w = base_width
        self.stem = nn.Sequential(  # stride 2, 5x5 for a wider early receptive field
            ConvBNAct(3, w, kernel=5, stride=2), ConvBNAct(w, w, 3)
        )
        self.stage1 = _stage(w, 2 * w, blocks=2)  # stride 4
        self.stage2 = _stage(2 * w, 4 * w, blocks=2)  # stride 8
        self.stage3 = _stage(4 * w, 8 * w, blocks=2)  # stride 16
        self.stage4 = _stage(8 * w, 8 * w, blocks=2)  # stride 32
        fpn = 2 * w
        self.lateral = nn.ModuleList(
            nn.Conv2d(c, fpn, 1) for c in (2 * w, 4 * w, 8 * w, 8 * w)
        )
        self.smooth = nn.ModuleList(ConvBNAct(fpn, fpn, 3) for _ in range(3))
        # -2.19 == logit(0.1): start with a low foreground prior (stable focal loss)
        self.heatmap = _head(fpn, num_classes, bias=-2.19)
        self.size = _head(fpn, 2)
        self.offset = _head(fpn, 2)
        self.seg = _head(fpn, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # Small final-layer weights (biases are set explicitly in ``_head``).
        for head in (self.heatmap, self.size, self.offset, self.seg):
            nn.init.normal_(head[-1].weight, std=0.01)
        # Zero-init the last BN of each residual branch: blocks start as identity.
        for module in self.modules():
            if isinstance(module, ResidualBlock):
                nn.init.zeros_(module.conv2[1].weight)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.stem(x)
        c2 = self.stage1(x)
        c3 = self.stage2(c2)
        c4 = self.stage3(c3)
        c5 = self.stage4(c4)
        p = self.lateral[3](c5)
        for idx, feat in ((2, c4), (1, c3), (0, c2)):
            p = F.interpolate(p, size=feat.shape[-2:], mode="nearest")
            p = self.smooth[idx](p + self.lateral[idx](feat))
        return {
            "heatmap": self.heatmap(p),
            "wh": self.size(p),
            "offset": self.offset(p),
            "seg": self.seg(p),
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def gather_at_index(feature: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``(B, C, H, W)`` + ``(B, K)`` flat indices -> ``(B, K, C)``."""
    b, c, h, w = feature.shape
    flat = feature.view(b, c, h * w).permute(0, 2, 1)
    return flat.gather(1, index.unsqueeze(-1).expand(-1, -1, c))


def focal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Penalty-reduced pixel-wise focal loss (CornerNet/CenterNet variant)."""
    pred = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg_weight = torch.pow(1 - target, 4)
    pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos
    neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weight * (1 - pos)
    num_pos = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """L1 averaged over valid (object) slots only."""
    mask = mask.unsqueeze(-1)
    return (torch.abs(pred - target) * mask).sum() / (
        mask.sum() * pred.shape[-1] + 1e-4
    )


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0):
    probs = torch.sigmoid(logits).flatten(1)
    target = target.flatten(1)
    inter = (probs * target).sum(1)
    return (1 - (2 * inter + eps) / (probs.sum(1) + target.sum(1) + eps)).mean()


class DetectionLoss(nn.Module):
    """Weighted sum of focal(heatmap) + L1(size) + L1(offset) + BCE/Dice(seg)."""

    def __init__(self, hm_w=1.0, wh_w=0.1, off_w=1.0, seg_w=1.0):
        super().__init__()
        self.weights = {"hm": hm_w, "wh": wh_w, "off": off_w, "seg": seg_w}

    def forward(self, out: dict[str, torch.Tensor], tgt: dict[str, torch.Tensor]):
        parts = {
            "hm": focal_loss(out["heatmap"], tgt["heatmap"]),
            "wh": masked_l1(
                gather_at_index(out["wh"], tgt["index"]), tgt["wh"], tgt["reg_mask"]
            ),
            "off": masked_l1(
                gather_at_index(out["offset"], tgt["index"]),
                tgt["offset"],
                tgt["reg_mask"],
            ),
        }
        seg_bce = F.binary_cross_entropy_with_logits(out["seg"], tgt["seg"])
        parts["seg"] = seg_bce + dice_loss(out["seg"], tgt["seg"])
        parts["total"] = sum(self.weights[k] * parts[k] for k in self.weights)
        return parts


# --------------------------------------------------------------------------- #
# Decoding and metrics
# --------------------------------------------------------------------------- #
@torch.no_grad()
def decode_predictions(
    out: dict[str, torch.Tensor], stride: int, topk: int = 20
) -> list[dict[str, np.ndarray]]:
    """Peak extraction (3x3 max-pool NMS) -> per-image boxes in input pixels."""
    heat = torch.sigmoid(out["heatmap"])
    peaks = (F.max_pool2d(heat, 3, 1, 1) == heat).float() * heat
    b, c, h, w = peaks.shape
    k = min(topk, c * h * w)
    scores, flat = peaks.view(b, -1).topk(k)
    cls = torch.div(flat, h * w, rounding_mode="floor")
    pix = flat % (h * w)
    ys = torch.div(pix, w, rounding_mode="floor").float()
    xs = (pix % w).float()
    wh = gather_at_index(out["wh"], pix).clamp(min=0)
    off = gather_at_index(out["offset"], pix)
    cx, cy = (xs + off[..., 0]) * stride, (ys + off[..., 1]) * stride
    half_w, half_h = wh[..., 0] * stride / 2, wh[..., 1] * stride / 2
    boxes = torch.stack([cx - half_w, cy - half_h, cx + half_w, cy + half_h], -1)
    return [
        {
            "boxes": boxes[i].cpu().numpy(),
            "scores": scores[i].cpu().numpy(),
            "labels": cls[i].cpu().numpy(),
        }
        for i in range(b)
    ]


def average_precision(
    preds: list[dict[str, np.ndarray]],
    gts: list[dict[str, np.ndarray]],
    num_classes: int,
    iou_thr: float = 0.5,
) -> dict[str, Any]:
    """Pascal-VOC style all-point-interpolated AP@IoU, averaged over classes."""
    per_class: dict[int, float] = {}
    for cls in range(num_classes):
        n_gt = sum(int((g["labels"] == cls).sum()) for g in gts)
        if n_gt == 0:
            continue
        dets = [
            (float(s), img, box)
            for img, p in enumerate(preds)
            for box, s, lab in zip(p["boxes"], p["scores"], p["labels"])
            if lab == cls
        ]
        dets.sort(key=lambda d: -d[0])
        used = {
            i: np.zeros(int((g["labels"] == cls).sum()), bool)
            for i, g in enumerate(gts)
        }
        tp = np.zeros(len(dets))
        for n, (_, img, box) in enumerate(dets):
            gt_boxes = gts[img]["boxes"][gts[img]["labels"] == cls]
            if len(gt_boxes) == 0:
                continue
            ious = box_iou_xyxy(np.asarray(box, np.float64), gt_boxes)
            best = int(ious.argmax())
            if ious[best] >= iou_thr and not used[img][best]:
                tp[n] = 1
                used[img][best] = True
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(1 - tp)
        recall = cum_tp / n_gt
        precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        mrec = np.concatenate([[0.0], recall, [1.0]])
        mpre = np.concatenate([[0.0], precision, [0.0]])
        for i in range(len(mpre) - 2, -1, -1):  # monotone precision envelope
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        per_class[cls] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    mean_ap = float(np.mean(list(per_class.values()))) if per_class else 0.0
    return {"map": mean_ap, "per_class": per_class}


# --------------------------------------------------------------------------- #
# Scheduler / early stopping
# --------------------------------------------------------------------------- #
def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> LambdaLR:
    """Linear warm-up followed by cosine decay, stepped once per iteration."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


class EarlyStopping:
    """Stop when the monitored value has not improved for ``patience`` epochs."""

    def __init__(self, patience: int, min_delta: float = 0.0, mode: str = "min"):
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience, self.min_delta, self.mode = patience, min_delta, mode
        self.best: float | None = None
        self.bad_epochs = 0
        self.improved = False

    def step(self, value: float) -> bool:
        """Record ``value``; return True when training should stop."""
        if not math.isfinite(value):
            self.improved = False
            self.bad_epochs += 1
        else:
            sign = -1.0 if self.mode == "min" else 1.0
            better = self.best is None or (sign * (value - self.best) > self.min_delta)
            self.improved = better
            if better:
                self.best, self.bad_epochs = value, 0
            else:
                self.bad_epochs += 1
        return self.bad_epochs >= self.patience


# --------------------------------------------------------------------------- #
# Experiment tracking
# --------------------------------------------------------------------------- #
def make_image_grid(images: list[np.ndarray], columns: int = 4) -> np.ndarray:
    """Tile equally-sized HWC uint8 images into one grid image."""
    if not images:
        return np.zeros((1, 1, 3), np.uint8)
    h, w, c = images[0].shape
    rows = math.ceil(len(images) / columns)
    grid = np.zeros((rows * h, columns * w, c), np.uint8)
    for i, img in enumerate(images):
        r, col = divmod(i, columns)
        grid[r * h : (r + 1) * h, col * w : (col + 1) * w] = img
    return grid


class Tracker:
    """Thin facade over TensorBoard / Weights & Biases / no-op."""

    def __init__(
        self,
        backend: str,
        log_dir: Path,
        run_name: str,
        config: dict,
        wandb_project: str = "augle-armnet",
    ):
        self.backend = backend
        self._writer = None
        self._wandb = None
        if backend == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            self._writer = SummaryWriter(log_dir=str(log_dir / "tensorboard"))
        elif backend == "wandb":
            import wandb

            wandb.init(
                project=wandb_project, name=run_name, config=config, dir=str(log_dir)
            )
            self._wandb = wandb
        elif backend != "none":
            raise ValueError(f"unknown tracker: {backend}")

    def scalars(self, step: int, values: dict[str, float]) -> None:
        if self._writer is not None:
            for key, val in values.items():
                self._writer.add_scalar(key, val, step)
        elif self._wandb is not None:
            self._wandb.log(values, step=step)

    def images(self, tag: str, images: list[np.ndarray], step: int) -> None:
        if not images:
            return
        if self._writer is not None:
            self._writer.add_image(
                tag, make_image_grid(images), step, dataformats="HWC"
            )
        elif self._wandb is not None:
            self._wandb.log({tag: [self._wandb.Image(im) for im in images]}, step=step)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
        if self._wandb is not None:
            self._wandb.finish()


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #
def split_image_ids(
    image_ids: list[int], val_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Deterministic shuffled train/val split (at least one val image)."""
    ids = sorted(image_ids)
    order = np.random.default_rng(seed).permutation(len(ids))
    n_val = max(1, int(round(len(ids) * val_fraction)))
    val = sorted(ids[i] for i in order[:n_val])
    train = sorted(ids[i] for i in order[n_val:])
    if not train:
        raise ValueError("dataset too small for the requested validation split")
    return train, val


def build_loaders(cfg: TrainConfig, device: torch.device):
    pre = PreprocessConfig(input_size=cfg.input_size)
    ids = [img["id"] for img in load_json(cfg.ann_file)["images"]]
    train_ids, val_ids = split_image_ids(ids, cfg.val_fraction, cfg.seed)
    kw = dict(ann_file=cfg.ann_file, image_dir=cfg.image_dir, config=pre)
    train_ds = CocoDetectionDataset(
        image_ids=train_ids, train=True, seed=cfg.seed, **kw
    )
    val_ds = CocoDetectionDataset(image_ids=val_ids, train=False, **kw)
    viz_ds = CocoDetectionDataset(
        image_ids=train_ids, train=True, seed=cfg.seed + 1, encode=False, **kw
    )
    gen = torch.Generator().manual_seed(cfg.seed)
    loader_kw = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        worker_init_fn=worker_init_fn,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg.num_workers > 0,
    )
    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        generator=gen,
        drop_last=len(train_ds) > cfg.batch_size,
        **loader_kw,
    )
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    return train_loader, val_loader, viz_ds, pre


def to_device(batch: dict[str, Any], device: torch.device):
    images = batch["image"].to(device, non_blocking=True)
    targets = {k: v.to(device, non_blocking=True) for k, v in batch["targets"].items()}
    return images, targets


# --------------------------------------------------------------------------- #
# Train / eval steps
# --------------------------------------------------------------------------- #
def amp_context(device: torch.device, enabled: bool):
    """fp16 autocast on CUDA when AMP is on; otherwise a no-op context."""
    if enabled:
        return torch.autocast(device_type=device.type, dtype=torch.float16)
    return contextlib.nullcontext()


def train_one_epoch(
    model, loader, criterion, optimizer, scheduler, scaler, device, cfg: TrainConfig
) -> dict[str, float]:
    model.train()
    sums: dict[str, float] = {}
    seen = 0
    grad_norm = 0.0
    for batch in loader:
        images, targets = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with amp_context(device, scaler.is_enabled()):
            raw = model(images)
        out = {k: v.float() for k, v in raw.items()}  # loss in fp32
        losses = criterion(out, targets)
        if not torch.isfinite(losses["total"]):
            raise FloatingPointError(f"non-finite loss: {losses}")
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)  # clip true (unscaled) gradients
        grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        n = images.shape[0]
        seen += n
        for key, val in losses.items():
            sums[key] = sums.get(key, 0.0) + float(val.detach()) * n
    result = {f"train_{k}": v / seen for k, v in sums.items()}
    result["grad_norm"] = grad_norm
    return result


@torch.no_grad()
def evaluate(
    model, loader, criterion, device, cfg: TrainConfig, num_classes: int, stride: int
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    seen = 0
    preds, gts = [], []
    for batch in loader:
        images, targets = to_device(batch, device)
        out = {k: v.float() for k, v in model(images).items()}
        losses = criterion(out, targets)
        n = images.shape[0]
        seen += n
        for key, val in losses.items():
            sums[key] = sums.get(key, 0.0) + float(val) * n
        batch_preds = decode_predictions(out, stride, cfg.topk)
        preds.extend(batch_preds)
        gts.extend(
            {"boxes": b.numpy(), "labels": lab.numpy()}
            for b, lab in zip(batch["boxes"], batch["labels"])
        )
    result = {f"val_{k}": v / seen for k, v in sums.items()}
    ap = average_precision(preds, gts, num_classes)
    result["val_ap50"] = ap["map"]
    for cls, val in ap["per_class"].items():
        result[f"val_ap50_class{cls}"] = val
    return result


@torch.no_grad()
def render_samples(model, viz_ds, val_ds, pre, device, cfg, class_names, epoch):
    """Augmented training samples (with GT) and val predictions as RGB images."""
    aug_imgs = []
    for i in range(min(cfg.num_vis, len(viz_ds))):
        s = viz_ds[i]  # fresh random augmentation at every call
        aug_imgs.append(
            draw_annotations(
                denormalize_image(s["image"], pre),
                s["boxes"].numpy(),
                s["labels"].numpy(),
                class_names,
                masks=s["masks"].numpy(),
            )
        )
    model.eval()
    pred_imgs = []
    for i in range(min(cfg.num_vis, len(val_ds))):
        s = val_ds[i]
        out = {k: v.float() for k, v in model(s["image"][None].to(device)).items()}
        det = decode_predictions(out, pre.output_stride, cfg.topk)[0]
        keep = det["scores"] >= cfg.score_thr
        pred_imgs.append(
            draw_annotations(
                denormalize_image(s["image"], pre),
                det["boxes"][keep],
                det["labels"][keep],
                class_names,
                scores=det["scores"][keep],
            )
        )
    return aug_imgs, pred_imgs


# --------------------------------------------------------------------------- #
# Main fit loop
# --------------------------------------------------------------------------- #
def fit(cfg: TrainConfig) -> dict[str, Any]:
    """Run training; returns the summary dict (also written to disk)."""
    if not Path(cfg.ann_file).is_file():
        raise FileNotFoundError(
            f"{cfg.ann_file} not found. Build the dataset first: "
            "python collect_and_annotate.py all  (or run scripts/smoke_test.py)"
        )
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    run_dir = Path(cfg.run_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    assert_valid_coco(cfg.ann_file, cfg.image_dir)  # schema gate before training
    save_json(asdict(cfg), run_dir / "config.json")

    train_loader, val_loader, viz_ds, pre = build_loaders(cfg, device)
    class_names = viz_ds.class_names
    model = ArmNet(len(class_names), cfg.base_width).to(device)
    LOGGER.info(
        "device=%s params=%.2fM train=%d val=%d",
        device,
        count_parameters(model) / 1e6,
        len(train_loader.dataset),
        len(val_loader.dataset),
    )
    criterion = DetectionLoss().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    steps_per_epoch = len(train_loader)
    scheduler = build_scheduler(
        optimizer,
        cfg.epochs * steps_per_epoch,
        cfg.warmup_epochs * steps_per_epoch,
        cfg.min_lr_ratio,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    stopper = EarlyStopping(cfg.patience, cfg.min_delta, mode="min")
    tracker = Tracker(
        cfg.tracker, run_dir, cfg.run_name, asdict(cfg), cfg.wandb_project
    )
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("")  # fresh log per run
    best = {"epoch": 0, "val_loss": float("inf"), "val_ap50": 0.0}
    stopped_early = False
    start = time.time()

    try:
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()
            train_m = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                scheduler,
                scaler,
                device,
                cfg,
            )
            val_m = evaluate(
                model,
                val_loader,
                criterion,
                device,
                cfg,
                len(class_names),
                pre.output_stride,
            )
            record = {
                "epoch": epoch,
                **train_m,
                **val_m,
                "lr": optimizer.param_groups[0]["lr"],
                "epoch_time_s": time.time() - t0,
            }
            with open(metrics_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            tracker.scalars(epoch, {k: v for k, v in record.items() if k != "epoch"})
            aug, pred = render_samples(
                model, viz_ds, val_loader.dataset, pre, device, cfg, class_names, epoch
            )
            tracker.images("train/augmented_samples", aug, epoch)
            tracker.images("val/predictions", pred, epoch)

            should_stop = stopper.step(record["val_total"])
            ckpt = {
                "model": model.state_dict(),
                "epoch": epoch,
                "config": asdict(cfg),
                "class_names": class_names,
                "optimizer": optimizer.state_dict(),
            }
            torch.save(ckpt, run_dir / "last.pt")
            if stopper.improved:
                best = {
                    "epoch": epoch,
                    "val_loss": record["val_total"],
                    "val_ap50": record["val_ap50"],
                }
                torch.save(ckpt, run_dir / "best.pt")
            LOGGER.info(
                "epoch %03d | train %.4f | val %.4f | AP50 %.3f | lr %.2e%s",
                epoch,
                record["train_total"],
                record["val_total"],
                record["val_ap50"],
                record["lr"],
                " *" if stopper.improved else "",
            )
            if should_stop:
                stopped_early = True
                LOGGER.info(
                    "early stopping: no val-loss gain for %d epochs", cfg.patience
                )
                break
    finally:
        tracker.close()
    summary = {
        "best_epoch": best["epoch"],
        "best_val_loss": best["val_loss"],
        "best_val_ap50": best["val_ap50"],
        "epochs_run": epoch,
        "stopped_early": stopped_early,
        "parameters": count_parameters(model),
        "train_images": len(train_loader.dataset),
        "val_images": len(val_loader.dataset),
        "class_names": class_names,
        "device": str(device),
        "wall_time_s": round(time.time() - start, 1),
    }
    save_json(summary, run_dir / "summary.json")
    return summary


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, value in asdict(defaults).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(
                flag, action=argparse.BooleanOptionalAction, default=value
            )
        else:
            parser.add_argument(flag, type=type(value), default=value)
    return TrainConfig(**vars(parser.parse_args(argv)))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    summary = fit(parse_args(argv))
    LOGGER.info("summary: %s", json.dumps(summary))


if __name__ == "__main__":
    main()

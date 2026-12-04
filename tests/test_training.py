"""Training-component tests: model, loss, decoding, metrics, scheduler."""

import numpy as np
import pytest
import torch

from dataset import CocoDetectionDataset, PreprocessConfig, collate_fn
from train import (
    ArmNet,
    DetectionLoss,
    EarlyStopping,
    TrainConfig,
    average_precision,
    build_scheduler,
    decode_predictions,
    fit,
    split_image_ids,
)


def _batch(root, n=4, size=128):
    ds = CocoDetectionDataset(
        root / "annotations.json",
        root / "images",
        PreprocessConfig(input_size=size),
        train=False,
    )
    return collate_fn([ds[i] for i in range(n)])


def test_forward_shapes(synthetic_dataset):
    model = ArmNet(num_classes=2, base_width=8)
    out = model(_batch(synthetic_dataset)["image"])
    assert out["heatmap"].shape == (4, 2, 32, 32)
    assert out["wh"].shape == out["offset"].shape == (4, 2, 32, 32)
    assert out["seg"].shape == (4, 1, 32, 32)


def test_all_parameters_receive_finite_gradients(synthetic_dataset):
    torch.manual_seed(0)
    batch = _batch(synthetic_dataset)
    model = ArmNet(2, base_width=8)
    losses = DetectionLoss()(model(batch["image"]), batch["targets"])
    losses["total"].backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
    # zero-init residual BN gammas must still get gradient (so they can learn)
    assert model.stage1[0].conv2[1].weight.grad.abs().sum() > 0


def test_can_overfit_one_batch(synthetic_dataset):
    torch.manual_seed(0)
    batch = _batch(synthetic_dataset, n=4)
    model = ArmNet(2, base_width=8)
    criterion = DetectionLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        opt.zero_grad()
        loss = criterion(model(batch["image"]), batch["targets"])["total"]
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.5 * first


def test_decode_inverts_target_encoding(synthetic_dataset):
    """Feeding ideal logits built from the targets must return the GT boxes."""
    batch = _batch(synthetic_dataset, n=3)
    tg = batch["targets"]
    b, c, h, w = tg["heatmap"].shape
    wh_map = torch.zeros(b, 2, h, w)
    off_map = torch.zeros(b, 2, h, w)
    for i in range(b):
        for k in range(int(tg["reg_mask"][i].sum())):
            iy, ix = divmod(int(tg["index"][i, k]), w)
            wh_map[i, :, iy, ix] = tg["wh"][i, k]
            off_map[i, :, iy, ix] = tg["offset"][i, k]
    out = {
        "heatmap": torch.where(tg["heatmap"] == 1, 10.0, -10.0),
        "wh": wh_map,
        "offset": off_map,
    }
    dets = decode_predictions(out, stride=4, topk=10)
    for i, det in enumerate(dets):
        keep = det["scores"] > 0.9
        gt = batch["boxes"][i].numpy()
        assert keep.sum() == len(gt)
        for box in gt:
            assert np.abs(det["boxes"][keep] - box).sum(axis=1).min() < 1e-3


def test_average_precision_cases():
    gt = [{"boxes": np.array([[0, 0, 10, 10.0]]), "labels": np.array([0])}]
    perfect = [
        {
            "boxes": np.array([[0, 0, 10, 10.0]]),
            "scores": np.array([0.9]),
            "labels": np.array([0]),
        }
    ]
    assert average_precision(perfect, gt, 1)["map"] == pytest.approx(1.0)
    empty = [
        {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "labels": np.zeros(0, int)}
    ]
    assert average_precision(empty, gt, 1)["map"] == 0.0
    fp_first = [
        {
            "boxes": np.array([[50, 50, 60, 60.0], [0, 0, 10, 10.0]]),
            "scores": np.array([0.9, 0.5]),
            "labels": np.array([0, 0]),
        }
    ]
    assert average_precision(fp_first, gt, 1)["map"] == pytest.approx(0.5)
    wrong_cls = [
        {
            "boxes": np.array([[0, 0, 10, 10.0]]),
            "scores": np.array([0.9]),
            "labels": np.array([1]),
        }
    ]
    assert average_precision(wrong_cls, gt, 2)["map"] == 0.0


def test_scheduler_warmup_then_cosine():
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = build_scheduler(opt, total_steps=100, warmup_steps=10, min_lr_ratio=0.1)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[5] < lrs[9] <= 1.0 + 1e-9
    assert lrs[10] == pytest.approx(1.0)
    assert all(a >= b - 1e-12 for a, b in zip(lrs[10:], lrs[11:]))
    assert lrs[-1] == pytest.approx(0.1, abs=0.01)


def test_early_stopping_logic():
    es = EarlyStopping(patience=3, min_delta=0.01, mode="min")
    assert [es.step(v) for v in (1.0, 0.8, 0.805, 0.8, 0.81)] == [
        False,
        False,
        False,
        False,
        True,
    ]
    assert es.best == pytest.approx(0.8)
    es2 = EarlyStopping(patience=2)
    assert es2.step(float("nan")) is False and es2.step(float("nan")) is True
    es3 = EarlyStopping(patience=2, mode="max")
    es3.step(0.5)
    assert es3.step(0.6) is False and es3.improved


def test_split_is_disjoint_and_deterministic():
    ids = list(range(1, 51))
    t1, v1 = split_image_ids(ids, 0.2, seed=1)
    t2, v2 = split_image_ids(ids, 0.2, seed=1)
    assert (t1, v1) == (t2, v2) and not set(t1) & set(v1)
    assert len(v1) == 10 and sorted(t1 + v1) == ids


def test_fit_end_to_end_logs_tensorboard_images(synthetic_dataset, tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    cfg = TrainConfig(
        ann_file=str(synthetic_dataset / "annotations.json"),
        image_dir=str(synthetic_dataset / "images"),
        run_dir=str(tmp_path),
        run_name="t",
        epochs=2,
        batch_size=4,
        input_size=128,
        base_width=8,
        patience=5,
        num_vis=4,
    )
    summary = fit(cfg)
    assert summary["epochs_run"] == 2 and (tmp_path / "t" / "best.pt").exists()
    acc = EventAccumulator(
        str(tmp_path / "t" / "tensorboard"), size_guidance={"images": 0}
    )
    acc.Reload()
    tags = acc.Tags()
    assert "train/augmented_samples" in tags["images"]
    assert len(acc.Images("train/augmented_samples")) == 2  # one per epoch
    assert "val_total" in tags["scalars"] and "val_ap50" in tags["scalars"]
    lines = (tmp_path / "t" / "metrics.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2


def test_fit_is_reproducible(synthetic_dataset, tmp_path):
    import json

    def run(name):
        cfg = TrainConfig(
            ann_file=str(synthetic_dataset / "annotations.json"),
            image_dir=str(synthetic_dataset / "images"),
            run_dir=str(tmp_path),
            run_name=name,
            epochs=2,
            batch_size=4,
            input_size=128,
            base_width=8,
            tracker="none",
            seed=7,
        )
        fit(cfg)
        rows = (tmp_path / name / "metrics.jsonl").read_text().splitlines()
        return [json.loads(r)["train_total"] for r in rows]

    assert run("r1") == run("r2")

"""Geometry and COCO-format correctness tests."""

import copy

import cv2
import numpy as np
import pytest

from coco_utils import (
    load_json,
    mask_to_polygons,
    polygon_area,
    polygons_to_mask,
    validate_coco,
)
from collect_and_annotate import (
    Detection,
    average_hash,
    hamming_distance,
    match_label_to_prompt,
    nms_xyxy,
    parse_dimensions,
)
from dataset import (
    CocoDetectionDataset,
    PreprocessConfig,
    affine_matrix,
    clip_polygon_to_rect,
    collate_fn,
    encode_targets,
    gaussian_radius,
    hflip_matrix,
    letterbox_image,
    letterbox_matrix,
    transform_instance,
    transform_points,
    warp_image,
)


# ----------------------------- COCO validation ------------------------------ #
def test_generated_dataset_is_valid(synthetic_dataset):
    data = load_json(synthetic_dataset / "annotations.json")
    assert validate_coco(data, image_dir=synthetic_dataset / "images") == []


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda d: d["annotations"][0].update(bbox=[0, 0, -5, 10]), "width/height"),
        (lambda d: d["annotations"][0].update(image_id=9999), "not in images"),
        (lambda d: d["annotations"][0].update(category_id=77), "not in categories"),
        (
            lambda d: d["annotations"][1].update(id=d["annotations"][0]["id"]),
            "duplicate",
        ),
        (lambda d: d["annotations"][0].update(bbox=[0, 0, 10**6, 5]), "outside"),
        (lambda d: d["annotations"][0].update(segmentation=[[1, 2, 3]]), "polygon"),
        (lambda d: d.pop("categories"), "categories"),
    ],
)
def test_validator_catches_corruption(synthetic_dataset, mutate, fragment):
    data = copy.deepcopy(load_json(synthetic_dataset / "annotations.json"))
    mutate(data)
    errors = validate_coco(data)
    assert errors and any(fragment in e for e in errors), errors


# --------------------------- masks / polygons ------------------------------- #
def test_mask_polygon_roundtrip_iou():
    mask = np.zeros((120, 160), np.uint8)
    cv2.ellipse(mask, (80, 60), (40, 22), 30, 0, 360, 1, -1)
    rebuilt = polygons_to_mask(mask_to_polygons(mask), 120, 160)
    iou = (mask & rebuilt).sum() / (mask | rebuilt).sum()
    assert iou > 0.95


def test_polygon_area_shoelace():
    square = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], float)
    assert polygon_area(square) == pytest.approx(12.0)


def test_clip_polygon_half_outside():
    square = np.array([[-5, 0], [5, 0], [5, 10], [-5, 10]], float)
    clipped = clip_polygon_to_rect(square, 0, 0, 10, 10)
    assert polygon_area(clipped) == pytest.approx(50.0)
    far = clip_polygon_to_rect(square + 100, 0, 0, 10, 10)
    assert len(far) == 0


# ------------------- image warp and annotation consistency ------------------ #
def _scene(width=400, height=300):
    """White rotated rectangle on black; returns image, polygon, mask."""
    poly = np.array([[120, 90], [300, 120], [285, 200], [105, 170]], float)
    img = np.zeros((height, width, 3), np.uint8)
    cv2.fillPoly(img, [np.round(poly).astype(np.int32)], (255, 255, 255))
    return img, poly


def _box_of_white(image):
    gray = (image.sum(axis=2) > 600).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(gray)
    return np.array([x, y, x + w, y + h], float)


def test_letterbox_matrix_matches_image():
    img, poly = _scene()
    size = 128
    canvas = letterbox_image(img, size)
    _, box, vis = transform_instance([poly], letterbox_matrix(400, 300, size), size)
    assert vis == pytest.approx(1.0)
    assert np.abs(box - _box_of_white(canvas)).max() <= 2.0


@pytest.mark.parametrize("seed", range(8))
def test_random_affine_box_tracks_pixels(seed):
    rng = np.random.default_rng(seed)
    size = 256
    img, poly = _scene()
    canvas = letterbox_image(img, size)
    aug = affine_matrix(
        size,
        angle_deg=rng.uniform(-20, 20),
        scale=rng.uniform(0.8, 1.2),
        shear_deg=rng.uniform(-6, 6),
        tx=rng.uniform(-15, 15),
        ty=rng.uniform(-15, 15),
    )
    if seed % 2:
        aug = aug @ hflip_matrix(size)
    total = aug @ letterbox_matrix(400, 300, size)
    warped = warp_image(canvas, aug, size)
    polys, box, vis = transform_instance([poly], total, size)
    assert vis == pytest.approx(1.0, abs=1e-6)
    # Tolerance covers two sequential bilinear resamples + threshold.
    assert np.abs(box - _box_of_white(warped)).max() <= 2.5
    # Rasterised polygon mask agrees with the warped pixels.
    from dataset import rasterize_polygons

    mask = rasterize_polygons(polys, size)
    truth = (warped.sum(axis=2) > 600).astype(np.uint8)
    iou = (mask & truth).sum() / (mask | truth).sum()
    assert iou > 0.93


def test_partial_visibility_and_clipping():
    size = 100
    poly = np.array([[40, 10], [80, 10], [80, 50], [40, 50]], float)
    shift = np.array([[1, 0, 40], [0, 1, 0], [0, 0, 1]], float)  # half leaves frame
    _, box, vis = transform_instance([poly], shift, size)
    assert vis == pytest.approx(0.5)
    assert box[2] == pytest.approx(size)  # clipped to frame, not 100+
    _, none_box, none_vis = transform_instance([poly], shift @ shift @ shift, size)
    assert none_box is None and none_vis == 0.0


def test_transform_points_inverse_roundtrip():
    m = affine_matrix(256, 12, 1.1, 3, 5, -4)
    pts = np.random.default_rng(0).uniform(0, 256, (20, 2))
    back = transform_points(transform_points(pts, m), np.linalg.inv(m))
    assert np.allclose(back, pts, atol=1e-9)


# ------------------------------- dataset ------------------------------------ #
def _dataset(root, train, seed=0, **cfg):
    return CocoDetectionDataset(
        root / "annotations.json",
        root / "images",
        PreprocessConfig(input_size=128, **cfg),
        train=train,
        seed=seed,
    )


def test_sample_contract_and_mask_box_consistency(synthetic_dataset):
    ds = _dataset(synthetic_dataset, train=True)
    for i in range(len(ds)):
        s = ds[i]
        assert s["image"].shape == (3, 128, 128) and s["image"].dtype.is_floating_point
        n = len(s["boxes"])
        assert s["masks"].shape == (n, 128, 128) and len(s["labels"]) == n
        for box, mask in zip(s["boxes"].numpy(), s["masks"].numpy()):
            assert (
                (box[0] >= 0) and (box[2] <= 128) and (box[1] >= 0) and (box[3] <= 128)
            )
            x, y, w, h = cv2.boundingRect(mask)
            assert np.abs(box - np.array([x, y, x + w, y + h])).max() <= 2.0


def test_eval_mode_is_deterministic_and_train_is_seeded(synthetic_dataset):
    a = _dataset(synthetic_dataset, train=False)[0]["image"]
    b = _dataset(synthetic_dataset, train=False)[0]["image"]
    assert torch_equal(a, b)
    t1 = _dataset(synthetic_dataset, train=True, seed=5)[0]["image"]
    t2 = _dataset(synthetic_dataset, train=True, seed=5)[0]["image"]
    t3 = _dataset(synthetic_dataset, train=True, seed=6)[0]["image"]
    assert torch_equal(t1, t2) and not torch_equal(t1, t3)


def torch_equal(a, b):
    import torch

    return bool(torch.equal(a, b))


def test_collate_and_targets(synthetic_dataset):
    ds = _dataset(synthetic_dataset, train=False)
    batch = collate_fn([ds[0], ds[1]])
    assert batch["image"].shape == (2, 3, 128, 128)
    tg = batch["targets"]
    assert tg["heatmap"].shape == (2, 2, 32, 32)
    assert tg["seg"].shape == (2, 1, 32, 32)
    # every object has exactly one unit peak in the heatmap of its class
    n_obj = int(tg["reg_mask"][0].sum())
    assert int((tg["heatmap"][0] == 1.0).sum()) <= n_obj  # overlaps can merge peaks
    assert int((tg["heatmap"][0] == 1.0).sum()) >= 1


def test_encode_targets_peak_location_and_size():
    cfg = PreprocessConfig(input_size=128)
    boxes = np.array([[40.0, 20.0, 80.0, 60.0]], np.float32)
    masks = np.zeros((1, 128, 128), np.uint8)
    masks[0, 20:60, 40:80] = 1
    t = encode_targets(boxes, np.array([1]), masks, 2, cfg)
    peak = np.unravel_index(t["heatmap"][1].numpy().argmax(), (32, 32))
    assert peak == (10, 15)  # centre (60, 40) / stride 4
    assert t["heatmap"][0].sum() == 0
    assert t["wh"][0].tolist() == [10.0, 10.0]
    assert t["index"][0].item() == 10 * 32 + 15
    assert t["seg"].sum().item() == pytest.approx(100.0)


def test_gaussian_radius_monotonic():
    assert gaussian_radius(10, 10) < gaussian_radius(40, 40)
    assert gaussian_radius(10, 10) > 0


# --------------------------- annotation helpers ----------------------------- #
def test_nms_and_label_matching():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    keep = nms_xyxy(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert keep == [0, 2]
    assert match_label_to_prompt("robot arm", ("robot arm", "gripper")) == "robot arm"
    assert match_label_to_prompt("gripper tool", ("robot arm", "gripper")) == "gripper"
    assert match_label_to_prompt("cat", ("robot arm", "gripper")) is None
    prompts = ("robot arm", "gripper")
    assert match_label_to_prompt("robot arm.", prompts) == "robot arm"
    assert match_label_to_prompt("gripper. [SEP]", prompts) == "gripper"
    assert match_label_to_prompt("arm", prompts) == "robot arm"
    assert match_label_to_prompt("robot arm gripper", prompts) is None  # ambiguous


def test_parse_dimensions_and_hash():
    assert parse_dimensions("(4,000 × 3,000 pixels, file size: 2 MB)") == (4000, 3000)
    assert parse_dimensions("no dims") is None
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    noisy = np.clip(img.astype(int) + 2, 0, 255).astype(np.uint8)
    other = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    assert hamming_distance(average_hash(img), average_hash(noisy)) <= 4
    assert hamming_distance(average_hash(img), average_hash(other)) > 4
    assert isinstance(Detection((0, 0, 1, 1), "x", 0.5), Detection)

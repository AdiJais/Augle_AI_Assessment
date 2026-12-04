# Auditor demo log

Backend: `mock`  
Embedder: `tfidf`

## Q: Are there any suspiciously small bounding boxes in the dataset? Show the worst offenders.

**Retrieved chunks:** coco:summary, coco:category:robot arm, coco:category:gripper, coco:images:1-8, coco:images:9-16

**Tool calls:** ['find_suspicious_boxes']

```json
{
  "tool": "find_suspicious_boxes",
  "args": {},
  "result": {
    "thresholds": {
      "min_relative_area": 0.002,
      "min_side_px": 8.0,
      "max_aspect_ratio": 15.0
    },
    "total_annotations": 184,
    "flagged_annotations": 0,
    "flagged_fraction": 0.0,
    "counts_by_flag": {},
    "worst_examples": []
  }
}
```

**Answer:**

[mock backend - templated, not LLM-written]
- find_suspicious_boxes: {"thresholds": {"min_relative_area": 0.002, "min_side_px": 8.0, "max_aspect_ratio": 15.0}, "total_annotations": 184, "flagged_annotations": 0, "flagged_fraction": 0.0, "counts_by_flag": {}, "worst_examples": []}

## Q: Is the dataset class-imbalanced? What should I do about it?

**Retrieved chunks:** coco:summary, coco:category:robot arm, coco:category:gripper, coco:images:1-8, coco:images:9-16

**Tool calls:** ['class_balance']

```json
{
  "tool": "class_balance",
  "args": {},
  "result": {
    "annotations_per_class": {
      "robot arm": 92,
      "gripper": 92
    },
    "images_containing_class": {
      "robot arm": 60,
      "gripper": 60
    },
    "fraction_per_class": {
      "robot arm": 0.5,
      "gripper": 0.5
    },
    "imbalance_ratio_max_over_min": 1.0,
    "normalized_entropy": 1.0,
    "verdict": "balanced"
  }
}
```

**Answer:**

[mock backend - templated, not LLM-written]
- class_balance: {"annotations_per_class": {"robot arm": 92, "gripper": 92}, "images_containing_class": {"robot arm": 60, "gripper": 60}, "fraction_per_class": {"robot arm": 0.5, "gripper": 0.5}, "imbalance_ratio_max_over_min": 1.0, "normalized_entropy": 1.0, "verdict": "balanced"}

## Q: How did training go - any signs of overfitting or a plateau?

**Retrieved chunks:** metrics:summary, coco:images:57-60, coco:images:41-48, coco:images:25-32, coco:images:9-16

**Tool calls:** ['summarize_training_metrics']

```json
{
  "tool": "summarize_training_metrics",
  "args": {},
  "result": {
    "epochs_logged": 40,
    "best_epoch": 36,
    "best_val_loss": 1.805,
    "final_train_loss": 1.4987,
    "final_val_loss": 1.8144,
    "generalisation_gap_final": 0.3157,
    "val_loss_slope_last_epochs": 0.00115,
    "train_loss_slope_last_epochs": -0.00085,
    "flags": [
      "possible_overfitting (val rising while train falls)",
      "plateau (<1% val-loss change over last 5 epochs)"
    ],
    "best_val_ap50": 0.5752,
    "final_val_ap50": 0.5332
  }
}
```

**Answer:**

[mock backend - templated, not LLM-written]
- summarize_training_metrics: {"epochs_logged": 40, "best_epoch": 36, "best_val_loss": 1.805, "final_train_loss": 1.4987, "final_val_loss": 1.8144, "generalisation_gap_final": 0.3157, "val_loss_slope_last_epochs": 0.00115, "train_loss_slope_last_epochs": -0.00085, "flags": ["possible_overfitting (val rising while train falls)", "plateau (<1% val-loss change over last 5 epochs)"], "best_val_ap50": 0.5752, "final_val_ap50": 0.5332}

## Q: Compare the bounding-box area distribution of each class and check for duplicate annotations.

**Retrieved chunks:** coco:summary, coco:category:robot arm, coco:category:gripper, coco:images:57-60, coco:images:41-48

**Tool calls:** ['compute_bbox_area_stats', 'find_duplicate_boxes']

```json
{
  "tool": "compute_bbox_area_stats",
  "args": {},
  "result": {
    "per_category": {
      "gripper": {
        "bbox_area_px": {
          "count": 92,
          "min": 1054.0,
          "p5": 1156.0,
          "p25": 1156.0,
          "median": 1296.0,
          "mean": 1370.8043,
          "p75": 1413.0,
          "p95": 1764.0,
          "max": 1764.0
        },
        "relative_area": {
          "count": 92,
          "min": 0.0034,
          "p5": 0.0037,
          "p25": 0.0037,
          "median": 0.0038,
          "mean": 0.0043,
          "p75": 0.0049,
          "p95": 0.0049,
          "max": 0.0049
        },
        "aspect_ratio": {
          "count": 92,
          "min": 1.0,
          "p5": 1.0,
          "p25": 1.0,
          "median": 1.0,
          "mean": 1.0011,
          "p75": 1.0,
          "p95": 1.0,
          "max": 1.0968
        }
      },
      "robot arm": {
        "bbox_area_px": {
          "count": 92,
          "min": 7049.0,
          "p5": 12768.95,
          "p25": 18802.0,
          "median": 25372.0,
          "mean": 27233.8152,
          "p75": 33118.5,
          "p95": 49239.2,
          "max": 67404.0
        },
        "relative_area": {
          "count": 92,
          "min": 0.0229,
          "p5": 0.0379,
          "p25": 0.0615,
          "median": 0.084,
          "mean": 0.084,
          "p75": 0.1047,
          "p95": 0.1319,
          "max": 0.1738
        },
        "aspect_ratio": {
          "count": 92,
          "min": 1.0161,
          "p5": 1.0408,
          "p25": 1.1826,
          "median": 1.4538,
          "mean": 1.6198,
          "p75": 1.8355,
          "p95": 2.75,
          "max": 3.5179
        }
      }
    },
    "overall_bbox_area_px": {
      "count": 184,
      "min": 1054.0,
      "p5": 1156.0,
      "p25": 1296.0,
      "median": 4406.5,
      "mean": 14302.3098,
      "p75": 25290.0,
      "p95": 44125.2,
      "max": 67404.0
    }
  }
}
```

```json
{
  "tool": "find_duplicate_boxes",
  "args": {},
  "result": {
    "iou_threshold": 0.9,
    "duplicate_pairs": 0,
    "examples": []
  }
}
```

**Answer:**

[mock backend - templated, not LLM-written]
- compute_bbox_area_stats: {"per_category": {"gripper": {"bbox_area_px": {"count": 92, "min": 1054.0, "p5": 1156.0, "p25": 1156.0, "median": 1296.0, "mean": 1370.8043, "p75": 1413.0, "p95": 1764.0, "max": 1764.0}, "relative_area": {"count": 92, "min": 0.0034, "p5": 0.0037, "p25": 0.0037, "median": 0.0038, "mean": 0.0043, "p75": 0.0049, "p95": 0.0049, "max": 0.0049}, "aspect_ratio": {"count": 92, "min": 1.0, "p5": 1.0, "p25": 1.0, "median": 1.0, "mean": 1.0011, "p75": 1.0, "p95": 1.0, "max": 1.0968}}, "robot arm": {"bbox_area_px": {"count": 92, "min": 7049.0, "p5": 12768.95, "p25": 18802.0, "median": 25372.0, "mean": 272
- find_duplicate_boxes: {"iou_threshold": 0.9, "duplicate_pairs": 0, "examples": []}

"""Evaluation metrics for methane plume detection and segmentation.

Follows the project evaluation contract:
- Classification metrics: precision, recall, F1, balanced accuracy, plus AUROC/AUPRC
  only when continuous score arrays and both classes are present.
- Segmentation metrics: IoU, Dice (pixel F1), pixel recall, pixel precision, and
  false-positive rate (FPR), computed both per-sample and in aggregate.
- Quantification metrics (MAE, RMSE, MAPE, Pearson R) remain disabled until
  emission-rate ground truth and units are verified against real dataset files.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_scores: Sequence[float] | np.ndarray | None = None,
) -> dict[str, float | None]:
    """Compute binary scene-level classification metrics.

    AUROC and AUPRC are computed only when ``y_scores`` is supplied AND both
    positive (1) and negative (0) classes appear in ``y_true``. Otherwise they
    are returned as ``None`` rather than a placeholder numeric score.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=np.int64).ravel()
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true_arr.shape} vs y_pred {y_pred_arr.shape}"
        )
    if y_true_arr.size == 0:
        raise ValueError("y_true and y_pred must be non-empty.")

    unique_true = np.unique(y_true_arr)
    has_both_classes = len(unique_true) >= 2

    metrics: dict[str, float | None] = {
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(y_true_arr, y_pred_arr))
            if has_both_classes
            else None
        ),
    }

    if y_scores is not None:
        y_scores_arr = np.asarray(y_scores, dtype=np.float64).ravel()
        if y_scores_arr.shape != y_true_arr.shape:
            raise ValueError(
                f"Shape mismatch: y_true {y_true_arr.shape} vs y_scores {y_scores_arr.shape}"
            )
        if has_both_classes:
            metrics["auroc"] = float(roc_auc_score(y_true_arr, y_scores_arr))
            metrics["auprc"] = float(average_precision_score(y_true_arr, y_scores_arr))
        else:
            metrics["auroc"] = None
            metrics["auprc"] = None

    return metrics


def _confusion_counts(mask_true: np.ndarray, mask_pred: np.ndarray) -> tuple[int, int, int, int]:
    """Return pixel-level (tp, fp, fn, tn) counts for binary masks."""
    gt = np.asarray(mask_true).astype(bool)
    pr = np.asarray(mask_pred).astype(bool)
    if gt.shape != pr.shape:
        raise ValueError(f"Mask shape mismatch: true {gt.shape} vs pred {pr.shape}")

    tp = int(np.logical_and(gt, pr).sum())
    fp = int(np.logical_and(~gt, pr).sum())
    fn = int(np.logical_and(gt, ~pr).sum())
    tn = int(np.logical_and(~gt, ~pr).sum())
    return tp, fp, fn, tn


def metrics_from_counts(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
    smooth: float = 0.0,
) -> dict[str, float | int]:
    """Compute exact segmentation metrics from pixel confusion counts.

    Edge cases when ``smooth == 0.0``:
    - If ``tp + fp + fn == 0`` (both ground-truth and predicted masks are empty),
      ``iou = 1.0`` and ``dice = 1.0`` (exact empty match).
    - If ``tp + fn == 0`` (no ground-truth plume pixels), ``pixel_recall = 0.0``
      when ``fp > 0`` else ``1.0``.
    - If ``fp + tn == 0`` (all pixels are positive), ``false_positive_rate = 0.0``.
    """
    union = tp + fp + fn
    denom_dice = 2 * tp + fp + fn
    denom_recall = tp + fn
    denom_precision = tp + fp
    denom_fpr = fp + tn

    if smooth > 0.0:
        iou = (tp + smooth) / (union + smooth)
        dice = (2.0 * tp + smooth) / (denom_dice + smooth)
        pixel_recall = (tp + smooth) / (denom_recall + smooth)
        pixel_precision = (tp + smooth) / (denom_precision + smooth)
        fpr = (fp + smooth) / (denom_fpr + smooth)
    else:
        iou = 1.0 if union == 0 else tp / union
        dice = 1.0 if denom_dice == 0 else (2.0 * tp) / denom_dice
        pixel_recall = (1.0 if fp == 0 else 0.0) if denom_recall == 0 else tp / denom_recall
        pixel_precision = (1.0 if fn == 0 else 0.0) if denom_precision == 0 else tp / denom_precision
        fpr = 0.0 if denom_fpr == 0 else fp / denom_fpr

    return {
        "iou": float(iou),
        "dice": float(dice),
        "pixel_recall": float(pixel_recall),
        "pixel_precision": float(pixel_precision),
        "false_positive_rate": float(fpr),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def compute_segmentation_metrics(
    mask_true: np.ndarray,
    mask_pred: np.ndarray,
    smooth: float = 0.0,
) -> dict[str, float | int]:
    """Compute pixel-level segmentation metrics: IoU, Dice, Recall, Precision, and FPR."""
    tp, fp, fn, tn = _confusion_counts(mask_true, mask_pred)
    return metrics_from_counts(tp=tp, fp=fp, fn=fn, tn=tn, smooth=smooth)


def compute_dataset_segmentation_metrics(
    samples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute both per-sample and aggregate (micro + macro) segmentation metrics.

    Each element of ``samples`` must provide ``sample_id``, ``mask_true``, and
    ``mask_pred`` (and optionally ``prob_map`` or ``scene_score`` and metadata).
    """
    if not samples:
        raise ValueError("samples must be non-empty.")

    per_sample: list[dict[str, Any]] = []
    total_tp = total_fp = total_fn = total_tn = 0

    scene_true: list[int] = []
    scene_pred: list[int] = []
    scene_scores: list[float] = []
    has_scores = True

    for item in samples:
        sample_id = str(item["sample_id"])
        gt = np.asarray(item["mask_true"]).astype(bool)
        pr = np.asarray(item["mask_pred"]).astype(bool)
        m = compute_segmentation_metrics(gt, pr, smooth=0.0)

        total_tp += int(m["tp"])
        total_fp += int(m["fp"])
        total_fn += int(m["fn"])
        total_tn += int(m["tn"])

        gt_has_plume = int(gt.any())
        pr_has_plume = int(pr.any())
        scene_true.append(gt_has_plume)
        scene_pred.append(pr_has_plume)

        score = item.get("scene_score")
        if score is None and item.get("prob_map") is not None:
            score = float(np.asarray(item["prob_map"], dtype=np.float64).max())
        if score is not None:
            scene_scores.append(float(score))
        else:
            has_scores = False

        row = {
            "sample_id": sample_id,
            "has_plume_true": gt_has_plume,
            "has_plume_pred": pr_has_plume,
            "scene_score": float(score) if score is not None else None,
            "gt_plume_pixels": int(gt.sum()),
            "pred_plume_pixels": int(pr.sum()),
            **m,
        }
        for meta_key in ("plume_strength", "qplume", "split", "sensor", "dataset_name"):
            if meta_key in item:
                row[meta_key] = item[meta_key]
        per_sample.append(row)

    micro = metrics_from_counts(
        tp=total_tp, fp=total_fp, fn=total_fn, tn=total_tn, smooth=0.0
    )

    macro = {
        "iou": float(np.mean([r["iou"] for r in per_sample])),
        "dice": float(np.mean([r["dice"] for r in per_sample])),
        "pixel_recall": float(np.mean([r["pixel_recall"] for r in per_sample])),
        "pixel_precision": float(np.mean([r["pixel_precision"] for r in per_sample])),
        "false_positive_rate": float(np.mean([r["false_positive_rate"] for r in per_sample])),
    }

    plume_only = [r for r in per_sample if r["has_plume_true"] == 1]
    macro_plume_only = (
        {
            "iou": float(np.mean([r["iou"] for r in plume_only])),
            "dice": float(np.mean([r["dice"] for r in plume_only])),
            "pixel_recall": float(np.mean([r["pixel_recall"] for r in plume_only])),
            "pixel_precision": float(np.mean([r["pixel_precision"] for r in plume_only])),
            "false_positive_rate": float(
                np.mean([r["false_positive_rate"] for r in plume_only])
            ),
            "count": len(plume_only),
        }
        if plume_only
        else None
    )

    scene_cls = compute_classification_metrics(
        scene_true,
        scene_pred,
        y_scores=scene_scores if has_scores else None,
    )

    return {
        "sample_count": len(per_sample),
        "positive_scene_count": int(sum(scene_true)),
        "negative_scene_count": int(len(scene_true) - sum(scene_true)),
        "micro_segmentation": micro,
        "macro_segmentation": macro,
        "macro_plume_only": macro_plume_only,
        "scene_classification": scene_cls,
        "per_sample": per_sample,
    }


def compute_quantification_metrics(*_args: Any, **_kwargs: Any) -> dict[str, float]:
    """Disabled in Phase 1 until emission-rate ground truth and units are verified."""
    raise NotImplementedError(
        "Quantification metrics (MAE, RMSE, MAPE, Pearson R) are disabled until "
        "verified emission-rate targets, wind assumptions, and units are approved."
    )

"""Independent evaluator that joins saved predictions to ground truth by sample_id."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_dataset_segmentation_metrics


def save_prediction_record(
    predictions_dir: Path,
    sample_id: str,
    prob_map: np.ndarray,
    threshold: float,
    run_id: str,
    mask_pred: np.ndarray | None = None,
) -> dict[str, Any]:
    """Save a single sample's prediction array (.npz) and return its index row."""
    predictions_dir.mkdir(parents=True, exist_ok=True)
    prob = np.asarray(prob_map, dtype=np.float32)
    if prob.ndim == 3 and prob.shape[0] == 1:
        prob = prob[0]
    if mask_pred is None:
        pred_bin = (prob >= threshold).astype(np.uint8)
    else:
        pred_bin = np.asarray(mask_pred, dtype=np.uint8)
        if pred_bin.ndim == 3 and pred_bin.shape[0] == 1:
            pred_bin = pred_bin[0]

    npz_name = f"{sample_id}.npz"
    np.savez_compressed(
        predictions_dir / npz_name,
        prob_map=prob,
        mask_pred=pred_bin,
    )
    return {
        "sample_id": sample_id,
        "run_id": run_id,
        "threshold": float(threshold),
        "scene_score_max": float(prob.max()) if prob.size else 0.0,
        "scene_score_p99": float(np.percentile(prob, 99)) if prob.size else 0.0,
        "pred_plume_pixels": int(pred_bin.sum()),
        "prediction_file": npz_name,
    }


def evaluate_saved_predictions(
    predictions_dir: Path,
    ground_truth_by_id: Mapping[str, Mapping[str, Any]],
    threshold: float | None = None,
    output_dir: Path | None = None,
    metadata_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate saved predictions strictly joined by sample_id (never row order).

    Parameters
    ----------
    predictions_dir:
        Directory containing ``predictions_index.csv`` and ``<sample_id>.npz`` files.
    ground_truth_by_id:
        Mapping ``sample_id -> {"mask_true": np.ndarray, ...optional metadata...}``.
    threshold:
        If provided, re-thresholds ``prob_map >= threshold``; otherwise uses stored
        ``mask_pred`` from the ``.npz`` file.
    output_dir:
        If provided, writes ``metrics.json`` and ``per_sample_metrics.csv``.
    """
    index_path = predictions_dir / "predictions_index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing predictions index: {index_path}")

    pred_df = pd.read_csv(index_path)
    if "sample_id" not in pred_df.columns:
        raise ValueError("predictions_index.csv must contain a 'sample_id' column.")

    joined_samples: list[dict[str, Any]] = []
    missing_gt: list[str] = []

    for row in pred_df.to_dict(orient="records"):
        sample_id = str(row["sample_id"])
        if sample_id not in ground_truth_by_id:
            missing_gt.append(sample_id)
            continue

        npz_path = predictions_dir / str(row["prediction_file"])
        with np.load(npz_path) as data:
            prob_map = data["prob_map"]
            mask_pred = (
                (prob_map >= threshold).astype(np.uint8)
                if threshold is not None
                else data["mask_pred"]
            )

        gt_entry = ground_truth_by_id[sample_id]
        gt_mask = np.asarray(gt_entry["mask_true"])
        if gt_mask.ndim == 3 and gt_mask.shape[0] == 1:
            gt_mask = gt_mask[0]

        sample_record: dict[str, Any] = {
            "sample_id": sample_id,
            "mask_true": gt_mask,
            "mask_pred": mask_pred,
            "prob_map": prob_map,
            "scene_score": float(row.get("scene_score_max", prob_map.max())),
        }
        for key in ("plume_strength", "qplume", "split", "sensor", "dataset_name"):
            if key in gt_entry:
                sample_record[key] = gt_entry[key]
        joined_samples.append(sample_record)

    if not joined_samples:
        raise ValueError("No predictions matched ground_truth_by_id by sample_id.")

    overall = compute_dataset_segmentation_metrics(joined_samples)

    # Stratified evaluation by plume_strength when verified metadata exists
    by_strength: dict[str, Any] = {}
    strength_groups: dict[str, list[dict[str, Any]]] = {}
    for item in joined_samples:
        label = item.get("plume_strength")
        if label is not None and str(label) != "nan":
            strength_groups.setdefault(str(label), []).append(item)

    for strength_name, group in sorted(strength_groups.items()):
        group_metrics = compute_dataset_segmentation_metrics(group)
        by_strength[strength_name] = {
            "sample_count": group_metrics["sample_count"],
            "micro_segmentation": group_metrics["micro_segmentation"],
            "macro_segmentation": group_metrics["macro_segmentation"],
            "scene_classification": group_metrics["scene_classification"],
        }

    per_sample = overall.pop("per_sample")
    report: dict[str, Any] = {
        "status": "team_measured",
        "matched_samples": len(joined_samples),
        "missing_ground_truth_ids": missing_gt,
        "threshold_override": threshold,
        **(dict(metadata_extra) if metadata_extra else {}),
        **overall,
        "by_plume_strength": by_strength,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metrics.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        pd.DataFrame(per_sample).to_csv(
            output_dir / "per_sample_metrics.csv", index=False
        )

    return {**report, "per_sample": per_sample}

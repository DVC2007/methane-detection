"""Hand-checked unit tests for classification, segmentation, and saved-prediction evaluation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.evaluator import evaluate_saved_predictions, save_prediction_record
from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_dataset_segmentation_metrics,
    compute_quantification_metrics,
    compute_segmentation_metrics,
)


def test_classification_metrics_exact_values() -> None:
    # TP=2, FP=1, FN=1, TN=2 -> P=2/3, R=2/3, F1=2/3, BA=2/3
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 1, 0, 0])
    y_scores = np.array([0.9, 0.8, 0.4, 0.6, 0.2, 0.1])

    metrics = compute_classification_metrics(y_true, y_pred, y_scores=y_scores)
    assert metrics["precision"] == pytest.approx(2.0 / 3.0)
    assert metrics["recall"] == pytest.approx(2.0 / 3.0)
    assert metrics["f1"] == pytest.approx(2.0 / 3.0)
    assert metrics["balanced_accuracy"] == pytest.approx(2.0 / 3.0)
    # 8 out of 9 concordant positive-negative pairs -> AUROC = 8/9
    assert metrics["auroc"] == pytest.approx(8.0 / 9.0)
    assert metrics["auprc"] is not None and 0.8 < metrics["auprc"] <= 1.0


def test_classification_metrics_single_class_disables_ranking_metrics() -> None:
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0, 1, 0])
    y_scores = np.array([0.1, 0.7, 0.2])

    metrics = compute_classification_metrics(y_true, y_pred, y_scores=y_scores)
    assert metrics["auroc"] is None
    assert metrics["auprc"] is None
    assert metrics["balanced_accuracy"] is None


def test_segmentation_metrics_exact_hand_checked() -> None:
    # 2x3 grid:
    # gt:   [[1, 1, 0], [1, 0, 0]]  -> 3 positives, 3 negatives
    # pred: [[1, 0, 1], [1, 0, 0]]  -> TP=2, FP=1, FN=1, TN=2
    mask_true = np.array([[1, 1, 0], [1, 0, 0]], dtype=np.uint8)
    mask_pred = np.array([[1, 0, 1], [1, 0, 0]], dtype=np.uint8)

    metrics = compute_segmentation_metrics(mask_true, mask_pred)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tn"] == 2
    assert metrics["iou"] == pytest.approx(2.0 / 4.0)  # 0.5
    assert metrics["dice"] == pytest.approx(4.0 / 6.0)  # 2/3
    assert metrics["pixel_recall"] == pytest.approx(2.0 / 3.0)
    assert metrics["pixel_precision"] == pytest.approx(2.0 / 3.0)
    assert metrics["false_positive_rate"] == pytest.approx(1.0 / 3.0)


def test_segmentation_metrics_empty_masks() -> None:
    empty = np.zeros((4, 4), dtype=np.uint8)
    one_pixel = np.zeros((4, 4), dtype=np.uint8)
    one_pixel[0, 0] = 1

    exact_empty = compute_segmentation_metrics(empty, empty)
    assert exact_empty["iou"] == 1.0
    assert exact_empty["dice"] == 1.0
    assert exact_empty["false_positive_rate"] == 0.0

    false_alarm = compute_segmentation_metrics(empty, one_pixel)
    assert false_alarm["iou"] == 0.0
    assert false_alarm["dice"] == 0.0
    assert false_alarm["false_positive_rate"] == pytest.approx(1.0 / 16.0)


def test_quantification_metrics_disabled() -> None:
    with pytest.raises(NotImplementedError):
        compute_quantification_metrics([100.0], [110.0])


def test_dataset_evaluator_joins_by_sample_id_not_row_order(tmp_path: Path) -> None:
    preds_dir = tmp_path / "predictions"
    # Save predictions in reverse order (s2 then s1)
    r2 = save_prediction_record(
        preds_dir,
        sample_id="s2",
        prob_map=np.zeros((2, 2), dtype=np.float32),
        threshold=0.5,
        run_id="test_run",
    )
    r1 = save_prediction_record(
        preds_dir,
        sample_id="s1",
        prob_map=np.array([[0.9, 0.8], [0.1, 0.2]], dtype=np.float32),
        threshold=0.5,
        run_id="test_run",
    )
    pd.DataFrame([r2, r1]).to_csv(preds_dir / "predictions_index.csv", index=False)

    # Ground truth matches s1 (top row positive) and s2 (all zeros)
    gt = {
        "s1": {
            "mask_true": np.array([[1, 1], [0, 0]], dtype=np.uint8),
            "plume_strength": "strong",
        },
        "s2": {
            "mask_true": np.zeros((2, 2), dtype=np.uint8),
            "plume_strength": "no_plume",
        },
    }

    report = evaluate_saved_predictions(
        preds_dir,
        gt,
        output_dir=tmp_path / "eval_out",
    )
    assert report["matched_samples"] == 2
    assert report["micro_segmentation"]["iou"] == pytest.approx(1.0)
    assert report["micro_segmentation"]["dice"] == pytest.approx(1.0)
    assert report["scene_classification"]["f1"] == pytest.approx(1.0)
    assert report["scene_classification"]["auroc"] == pytest.approx(1.0)
    assert "strong" in report["by_plume_strength"]
    assert (tmp_path / "eval_out" / "metrics.json").is_file()
    assert (tmp_path / "eval_out" / "per_sample_metrics.csv").is_file()

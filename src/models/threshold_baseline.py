"""Non-DL matched-filter threshold baseline on STARCOP mag1c enhancement maps.

Follows Playbook Oct 13-16 rule:
- Tunes threshold strictly on the validation split (never on test).
- Evaluates saved predictions independently via sample_id join.
- Writes full run artifacts under results/<run_id>/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F

from src.data.reader_starcop import MAG1C_CLIP_MAX, load_raw_mag1c
from src.evaluation.evaluator import evaluate_saved_predictions, save_prediction_record
from src.evaluation.metrics import compute_segmentation_metrics
from src.utils.config import load_config
from src.utils.reproducibility import get_git_commit, set_seed


def _load_split_records(
    manifest_path: Path,
    split_file: Path,
    split: str,
    repo_root: Path,
    target_size: int | None,
) -> list[dict[str, Any]]:
    manifest_df = pd.read_csv(manifest_path)
    splits_df = pd.read_csv(split_file)
    merged = manifest_df.merge(
        splits_df[["sample_id", "split"]],
        on="sample_id",
        how="inner",
        suffixes=("_manifest", ""),
    )
    sub = merged[merged["split"] == split].reset_index(drop=True)
    records: list[dict[str, Any]] = []
    for row in sub.to_dict(orient="records"):
        scene_dir = repo_root / str(row["file_reference"])
        mag1c = load_raw_mag1c(scene_dir)
        with rasterio.open(scene_dir / "labelbinary.tif") as src:
            mask = (src.read(1) > 0).astype(np.uint8)
        if target_size is not None and (mag1c.shape[0] != target_size or mag1c.shape[1] != target_size):
            m_t = torch.from_numpy(mag1c)[None, None, :, :]
            mag1c = (
                F.interpolate(m_t, size=(target_size, target_size), mode="bilinear", align_corners=False)
                .squeeze()
                .numpy()
                .astype(np.float32)
            )
            gt_t = torch.from_numpy(mask.astype(np.float32))[None, None, :, :]
            mask = (
                F.interpolate(gt_t, size=(target_size, target_size), mode="nearest")
                .squeeze()
                .numpy()
                > 0.5
            ).astype(np.uint8)
        records.append(
            {
                "sample_id": str(row["sample_id"]),
                "mag1c": mag1c,
                "mask_true": mask,
                "plume_strength": str(row.get("plume_strength", "unknown")),
                "qplume": None if pd.isna(row.get("qplume")) else float(row["qplume"]),
                "split": split,
                "sensor": str(row.get("sensor", "AVIRIS-NG")),
                "dataset_name": str(row.get("dataset_name", "STARCOP")),
            }
        )
    return records


def run_threshold_baseline(
    config_path: Path,
    repo_root: Path = Path("."),
    run_id: str | None = None,
) -> Path:
    """Tune mag1c threshold on val split and evaluate on val and test splits."""
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    target_size = cfg["data"].get("target_size")
    manifest_path = repo_root / cfg["data"]["manifest"]
    split_file = repo_root / cfg["data"]["split_file"]
    candidate_thresholds = cfg["model"].get(
        "candidate_thresholds_ppmm",
        [150, 200, 250, 300, 350, 400, 500, 600, 750, 900, 1100],
    )

    run_name = run_id or datetime.now().strftime("mag1c_threshold_%Y%m%d_%H%M%S")
    run_dir = repo_root / "results" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    shutil.copy2(config_path, run_dir / "config.yaml")
    (run_dir / "seed.txt").write_text(f"{seed}\n", encoding="utf-8")

    val_records = _load_split_records(manifest_path, split_file, "val", repo_root, target_size)
    test_records = _load_split_records(manifest_path, split_file, "test", repo_root, target_size)

    # Tune threshold strictly on validation micro-Dice
    sweep_log: list[dict[str, float]] = []
    best_thresh = float(candidate_thresholds[0])
    best_val_dice = -1.0

    for thresh in candidate_thresholds:
        tp = fp = fn = tn = 0
        for rec in val_records:
            pred = (rec["mag1c"] >= float(thresh)).astype(np.uint8)
            m = compute_segmentation_metrics(rec["mask_true"], pred)
            tp += int(m["tp"])
            fp += int(m["fp"])
            fn += int(m["fn"])
            tn += int(m["tn"])
        denom = 2 * tp + fp + fn
        val_dice = (2.0 * tp / denom) if denom > 0 else 0.0
        val_iou = (tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
        sweep_log.append(
            {
                "threshold_ppmm": float(thresh),
                "val_micro_dice": float(val_dice),
                "val_micro_iou": float(val_iou),
            }
        )
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_thresh = float(thresh)

    prob_thresh = best_thresh / MAG1C_CLIP_MAX
    checkpoint_info = {
        "model_type": "mag1c_threshold_baseline",
        "best_threshold_ppmm": best_thresh,
        "equivalent_norm_threshold": prob_thresh,
        "best_val_micro_dice": best_val_dice,
        "val_sweep": sweep_log,
        "git_commit": get_git_commit(repo_root),
        "command": " ".join(sys.argv),
        "seed": seed,
    }
    (run_dir / "checkpoint.json").write_text(
        json.dumps(checkpoint_info, indent=2), encoding="utf-8"
    )

    # Save and independently evaluate predictions on both val and test
    for split_name, records in (("val", val_records), ("test", test_records)):
        preds_dir = run_dir / f"predictions_{split_name}"
        index_rows = []
        gt_by_id = {}
        for rec in records:
            prob_map = np.clip(rec["mag1c"] / MAG1C_CLIP_MAX, 0.0, 1.0).astype(np.float32)
            pred_bin = (rec["mag1c"] >= best_thresh).astype(np.uint8)
            index_rows.append(
                save_prediction_record(
                    predictions_dir=preds_dir,
                    sample_id=rec["sample_id"],
                    prob_map=prob_map,
                    threshold=prob_thresh,
                    run_id=run_name,
                    mask_pred=pred_bin,
                )
            )
            gt_by_id[rec["sample_id"]] = rec
        pd.DataFrame(index_rows).to_csv(preds_dir / "predictions_index.csv", index=False)

        evaluate_saved_predictions(
            predictions_dir=preds_dir,
            ground_truth_by_id=gt_by_id,
            output_dir=run_dir / f"eval_{split_name}",
            metadata_extra={
                "run_id": run_name,
                "model_name": "mag1c_threshold_baseline",
                "split": split_name,
                "seed": seed,
                "git_commit": checkpoint_info["git_commit"],
                "best_threshold_ppmm": best_thresh,
            },
        )

    print(
        f"[Threshold Baseline] run_id={run_name} | best_threshold={best_thresh:.1f} ppm*m "
        f"| val_micro_dice={best_val_dice:.4f}"
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run STARCOP mag1c threshold baseline.")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/starcop_threshold_baseline.yaml")
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()
    run_threshold_baseline(config_path=args.config, repo_root=args.repo_root, run_id=args.run_id)


if __name__ == "__main__":
    main()

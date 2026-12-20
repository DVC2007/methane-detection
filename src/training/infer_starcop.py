"""Standalone checkpoint inference and independent sample_id evaluation for STARCOP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.reader_starcop import CHANNEL_PRESETS, StarcopSegmentationDataset
from src.evaluation.evaluator import evaluate_saved_predictions, save_prediction_record
from src.models.unet import CompactUNet
from src.utils.config import load_config
from src.utils.reproducibility import get_git_commit, resolve_device, set_seed


def _resolve_in_channels(cfg: dict[str, Any]) -> int:
    channels_spec = cfg["data"].get("channels", "rgb_mag1c")
    if isinstance(channels_spec, str):
        return len(CHANNEL_PRESETS[channels_spec])
    return len(channels_spec)


def load_model_from_checkpoint(
    checkpoint_path: Path,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[CompactUNet, dict[str, Any]]:
    """Instantiate CompactUNet from config and load saved weights safely."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    in_channels = int(cfg["model"].get("in_channels") or _resolve_in_channels(cfg))
    base_channels = int(cfg["model"].get("base_channels", 24))
    dropout = float(cfg["model"].get("dropout", 0.1))

    model = CompactUNet(
        in_channels=in_channels,
        base_channels=base_channels,
        out_channels=1,
        dropout=dropout,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def run_inference_from_checkpoint(
    run_dir: Path,
    split: str = "test",
    repo_root: Path = Path("."),
    checkpoint_name: str = "checkpoint_best.pt",
    threshold: float | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Reload saved checkpoint, save per-sample predictions, and evaluate independently."""
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.yaml")
    seed = int((run_dir / "seed.txt").read_text(encoding="utf-8").strip())
    set_seed(seed)

    device_str = device_override or cfg["training"].get("device", "auto")
    device = resolve_device(device_str)

    ckpt_path = run_dir / checkpoint_name
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model, ckpt = load_model_from_checkpoint(ckpt_path, cfg, device)

    dataset = StarcopSegmentationDataset(
        manifest_path=repo_root / cfg["data"]["manifest"],
        split_file=repo_root / cfg["data"]["split_file"],
        split=split,
        repo_root=repo_root,
        channels=cfg["data"].get("channels", "rgb_mag1c"),
        target_size=cfg["data"].get("target_size", 256),
        augment=False,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    eval_threshold = (
        float(threshold)
        if threshold is not None
        else float(cfg.get("evaluation", {}).get("threshold", 0.5))
    )

    preds_dir = run_dir / f"predictions_{split}"
    index_rows: list[dict[str, Any]] = []
    gt_by_id: dict[str, dict[str, Any]] = {}

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            sample_id = str(batch["sample_id"][0])
            image = batch["image"].to(device)
            mask_true = batch["mask"][0, 0].numpy().astype(np.uint8)

            logits = model(image)
            prob_map = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)

            row_meta = dataset.get_row(idx)
            index_rows.append(
                save_prediction_record(
                    predictions_dir=preds_dir,
                    sample_id=sample_id,
                    prob_map=prob_map,
                    threshold=eval_threshold,
                    run_id=run_dir.name,
                )
            )
            gt_by_id[sample_id] = {
                "mask_true": mask_true,
                "plume_strength": str(row_meta.get("plume_strength", "unknown")),
                "qplume": None
                if pd.isna(row_meta.get("qplume"))
                else float(row_meta["qplume"]),
                "split": split,
                "sensor": str(row_meta.get("sensor", "AVIRIS-NG")),
                "dataset_name": str(row_meta.get("dataset_name", "STARCOP")),
            }

    pd.DataFrame(index_rows).to_csv(preds_dir / "predictions_index.csv", index=False)

    report = evaluate_saved_predictions(
        predictions_dir=preds_dir,
        ground_truth_by_id=gt_by_id,
        output_dir=run_dir / f"eval_{split}",
        metadata_extra={
            "run_id": run_dir.name,
            "model_name": cfg["model"].get("name", "compact_unet"),
            "experiment_group": cfg.get("experiment_group", cfg["model"].get("name", "unet")),
            "split": split,
            "seed": seed,
            "threshold": eval_threshold,
            "best_epoch": int(ckpt.get("epoch", -1)),
            "git_commit": get_git_commit(repo_root),
            "checkpoint": str(ckpt_path.name),
        },
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run standalone STARCOP inference from a saved checkpoint."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test", choices=("train", "val", "test"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--checkpoint", type=str, default="checkpoint_best.pt")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    report = run_inference_from_checkpoint(
        run_dir=args.run_dir,
        split=args.split,
        repo_root=args.repo_root,
        checkpoint_name=args.checkpoint,
        threshold=args.threshold,
        device_override=args.device,
    )
    seg = report["micro_segmentation"]
    cls = report["scene_classification"]
    print(
        f"[Inference {args.split}] run_id={args.run_dir.name} | "
        f"micro_IoU={seg['iou']:.4f} | micro_Dice={seg['dice']:.4f} | "
        f"pixel_recall={seg['pixel_recall']:.4f} | FPR={seg['false_positive_rate']:.5f} | "
        f"scene_F1={cls['f1']:.4f}"
    )


if __name__ == "__main__":
    main()

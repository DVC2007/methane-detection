"""Reproducible training pipeline for STARCOP baseline U-Net, SW-CL, and ablation runs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.reader_starcop import CHANNEL_PRESETS, StarcopSegmentationDataset
from src.evaluation.metrics import metrics_from_counts
from src.models.unet import BCEDiceLoss, CompactUNet, FocalDiceLoss
from src.training.curriculum import CurriculumConfig, WeakPlumeCurriculumScheduler
from src.training.infer_starcop import run_inference_from_checkpoint
from src.utils.config import load_config
from src.utils.reproducibility import get_git_commit, resolve_device, set_seed


def _build_loss(cfg: dict[str, Any]) -> torch.nn.Module:
    loss_cfg = cfg["training"].get("loss", {})
    loss_name = str(loss_cfg.get("name", "bce_dice")).lower()
    if loss_name == "bce_dice":
        return BCEDiceLoss(
            bce_weight=float(loss_cfg.get("bce_weight", 0.5)),
            dice_weight=float(loss_cfg.get("dice_weight", 0.5)),
            pos_weight=float(loss_cfg.get("pos_weight", 5.0)),
        )
    if loss_name == "focal_dice":
        return FocalDiceLoss(
            gamma=float(loss_cfg.get("gamma", 2.0)),
            alpha=float(loss_cfg.get("alpha", 0.75)),
            focal_weight=float(loss_cfg.get("focal_weight", 0.5)),
            dice_weight=float(loss_cfg.get("dice_weight", 0.5)),
        )
    raise ValueError(f"Unsupported loss name: {loss_name}")


def _evaluate_loader_micro(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    tp = fp = fn = tn = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            logits = model(images)
            loss = criterion(logits, masks)
            total_loss += float(loss.item())
            n_batches += 1

            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).to(torch.uint8)
            gt = (masks >= 0.5).to(torch.uint8)

            tp += int(((preds == 1) & (gt == 1)).sum().item())
            fp += int(((preds == 1) & (gt == 0)).sum().item())
            fn += int(((preds == 0) & (gt == 1)).sum().item())
            tn += int(((preds == 0) & (gt == 0)).sum().item())

    m = metrics_from_counts(tp=tp, fp=fp, fn=fn, tn=tn, smooth=0.0)
    return {
        "loss": total_loss / max(n_batches, 1),
        "micro_iou": float(m["iou"]),
        "micro_dice": float(m["dice"]),
        "pixel_recall": float(m["pixel_recall"]),
        "pixel_precision": float(m["pixel_precision"]),
        "fpr": float(m["false_positive_rate"]),
    }


def _select_overfit_indices(dataset: StarcopSegmentationDataset, count: int) -> list[int]:
    """Select a tiny subset containing plume scenes for deliberate overfit testing."""
    pos_idx = dataset.df.index[dataset.df["has_plume"] == 1].tolist()
    neg_idx = dataset.df.index[dataset.df["has_plume"] == 0].tolist()
    chosen = pos_idx[: max(1, count - 1)]
    if len(chosen) < count:
        chosen.extend(neg_idx[: count - len(chosen)])
    if len(chosen) < count:
        for i in range(len(dataset)):
            if i not in chosen:
                chosen.append(i)
            if len(chosen) >= count:
                break
    return chosen[:count]


def train_starcop(
    config_path: Path,
    repo_root: Path = Path("."),
    seed_override: int | None = None,
    run_id: str | None = None,
    overfit_subset: int | None = None,
    epochs_override: int | None = None,
    device_override: str | None = None,
) -> Path:
    """Train a STARCOP segmentation model from YAML config and save all run artifacts."""
    cfg = load_config(config_path)
    if seed_override is not None:
        cfg["seed"] = int(seed_override)
    if epochs_override is not None:
        cfg["training"]["epochs"] = int(epochs_override)
    if device_override is not None:
        cfg["training"]["device"] = str(device_override)

    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg["training"].get("device", "auto"))

    exp_name = str(cfg.get("experiment_group", cfg["model"].get("name", "unet")))
    suffix = f"_overfit{overfit_subset}" if overfit_subset else ""
    run_name = run_id or datetime.now().strftime(f"{exp_name}_s{seed}{suffix}_%Y%m%d_%H%M%S")
    run_dir = repo_root / "results" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    # Persist exact resolved config & seed
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "seed.txt").write_text(f"{seed}\n", encoding="utf-8")

    manifest_path = repo_root / cfg["data"]["manifest"]
    split_file = repo_root / cfg["data"]["split_file"]
    channels_spec = cfg["data"].get("channels", "rgb_mag1c")
    target_size = cfg["data"].get("target_size", 256)
    augment = bool(cfg["training"].get("augment", True)) and (overfit_subset is None)

    full_train_ds = StarcopSegmentationDataset(
        manifest_path=manifest_path,
        split_file=split_file,
        split="train",
        repo_root=repo_root,
        channels=channels_spec,
        target_size=target_size,
        augment=augment,
    )

    if overfit_subset is not None:
        subset_idx = _select_overfit_indices(full_train_ds, overfit_subset)
        train_ds = StarcopSegmentationDataset(
            manifest_path=manifest_path,
            split_file=split_file,
            split="train",
            repo_root=repo_root,
            channels=channels_spec,
            target_size=target_size,
            augment=False,
            indices=subset_idx,
        )
        val_ds = train_ds
    else:
        train_ds = full_train_ds
        val_ds = StarcopSegmentationDataset(
            manifest_path=manifest_path,
            split_file=split_file,
            split="val",
            repo_root=repo_root,
            channels=channels_spec,
            target_size=target_size,
            augment=False,
        )

    in_channels = (
        len(CHANNEL_PRESETS[channels_spec])
        if isinstance(channels_spec, str)
        else len(channels_spec)
    )
    cfg["model"]["in_channels"] = in_channels
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )

    model = CompactUNet(
        in_channels=in_channels,
        base_channels=int(cfg["model"].get("base_channels", 24)),
        out_channels=1,
        dropout=float(cfg["model"].get("dropout", 0.1)),
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = _build_loss(cfg)

    lr = float(cfg["training"].get("learning_rate", 1e-3))
    weight_decay = float(cfg["training"].get("weight_decay", 1e-4))
    epochs = int(cfg["training"].get("epochs", 25))
    batch_size = int(cfg["training"].get("batch_size", 8))
    threshold = float(cfg.get("evaluation", {}).get("threshold", 0.5))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler_lr = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05
    )

    # Configure optional Weak-Plume Curriculum Learning (SW-CL) or static ablation sampler
    curr_raw = cfg["training"].get("curriculum", {})
    use_weighted_sampler = bool(curr_raw.get("use_sampler", False)) and (overfit_subset is None)
    weak_loss_weight = float(curr_raw.get("weak_loss_weight", 1.0))

    curriculum: WeakPlumeCurriculumScheduler | None = None
    if use_weighted_sampler:
        curr_cfg = CurriculumConfig(
            enabled=bool(curr_raw.get("enabled", True)),
            warmup_fraction=float(curr_raw.get("warmup_fraction", 0.30)),
            weak_sample_weight=float(curr_raw.get("weak_sample_weight", 2.0)),
            strong_sample_weight=float(curr_raw.get("strong_sample_weight", 1.0)),
            background_sample_weight=float(curr_raw.get("background_sample_weight", 0.8)),
        )
        curriculum = WeakPlumeCurriculumScheduler(
            plume_strengths=train_ds.df["plume_strength"].tolist(),
            difficulty_scores=train_ds.df["difficulty_score"].fillna(0.5).tolist(),
            config=curr_cfg,
        )

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    print(
        f"[Train] run_id={run_name} | device={device} | params={param_count:,} | "
        f"train={len(train_ds)} | val={len(val_ds)} | epochs={epochs} | seed={seed}"
    )

    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    best_val_dice = -1.0
    best_epoch = 0

    for epoch in range(epochs):
        model.train()
        if curriculum is not None:
            sampler = curriculum.build_sampler(epoch=epoch, total_epochs=epochs, seed=seed)
            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=0,
            )
        else:
            gen = torch.Generator().manual_seed(seed + epoch)
            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                generator=gen,
                num_workers=0,
            )

        epoch_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            sample_weights = None
            if weak_loss_weight != 1.0:
                strengths = batch["plume_strength"]
                w_list = [weak_loss_weight if s == "weak" else 1.0 for s in strengths]
                sample_weights = torch.tensor(w_list, dtype=torch.float32, device=device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks, sample_weights=sample_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler_lr.step()
        train_loss = epoch_loss / max(n_batches, 1)
        val_stats = _evaluate_loader_micro(
            model, val_loader, criterion, device=device, threshold=threshold
        )

        row = {
            "epoch": epoch + 1,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_stats["loss"], 5),
            "val_micro_iou": round(val_stats["micro_iou"], 5),
            "val_micro_dice": round(val_stats["micro_dice"], 5),
            "val_pixel_recall": round(val_stats["pixel_recall"], 5),
            "val_fpr": round(val_stats["fpr"], 6),
        }
        history.append(row)

        if val_stats["micro_dice"] >= best_val_dice:
            best_val_dice = val_stats["micro_dice"]
            best_epoch = epoch + 1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": best_epoch,
                    "seed": seed,
                    "val_micro_dice": best_val_dice,
                    "val_micro_iou": val_stats["micro_iou"],
                    "in_channels": in_channels,
                },
                run_dir / "checkpoint_best.pt",
            )

        if (epoch + 1) == 1 or (epoch + 1) % max(1, epochs // 5) == 0 or (epoch + 1) == epochs:
            print(
                f"  Epoch {epoch + 1:02d}/{epochs} | train_loss={train_loss:.4f} | "
                f"val_loss={val_stats['loss']:.4f} | val_dice={val_stats['micro_dice']:.4f} | "
                f"val_iou={val_stats['micro_iou']:.4f}"
            )

    runtime_sec = time.perf_counter() - t0
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)

    if curriculum is not None:
        (run_dir / "curriculum_log.json").write_text(
            json.dumps(curriculum.history, indent=2), encoding="utf-8"
        )

    metadata = {
        "run_id": run_name,
        "experiment_group": exp_name,
        "model_name": cfg["model"].get("name", "compact_unet"),
        "seed": seed,
        "device": str(device),
        "trainable_parameters": param_count,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "overfit_subset": overfit_subset,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_micro_dice": round(float(best_val_dice), 5),
        "runtime_seconds": round(float(runtime_sec), 2),
        "git_commit": get_git_commit(repo_root),
        "command": " ".join(sys.argv),
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    # Run independent checkpoint-reload inference & evaluation on val and test (unless overfit mode)
    if overfit_subset is None:
        for split_name in ("val", "test"):
            rep = run_inference_from_checkpoint(
                run_dir=run_dir,
                split=split_name,
                repo_root=repo_root,
                device_override=str(device),
            )
            seg = rep["micro_segmentation"]
            cls = rep["scene_classification"]
            print(
                f"  [Eval {split_name}] micro_Dice={seg['dice']:.4f} | "
                f"micro_IoU={seg['iou']:.4f} | pixel_recall={seg['pixel_recall']:.4f} | "
                f"FPR={seg['false_positive_rate']:.5f} | scene_F1={cls['f1']:.4f}"
            )
    else:
        print(
            f"[Overfit Check] Finished {epochs} epochs on {overfit_subset} samples | "
            f"best_train_dice={best_val_dice:.4f} (runtime={runtime_sec:.1f}s)"
        )

    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train STARCOP segmentation pipeline.")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/starcop_unet_baseline.yaml")
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--overfit-subset", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    train_starcop(
        config_path=args.config,
        repo_root=args.repo_root,
        seed_override=args.seed,
        run_id=args.run_id,
        overfit_subset=args.overfit_subset,
        epochs_override=args.epochs,
        device_override=args.device,
    )


if __name__ == "__main__":
    main()

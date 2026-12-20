"""Unit tests for CompactUNet, losses, Weak-Plume Curriculum Learning, threshold baseline, and feasibility gates."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.data.build_manifest import build_starcop_manifest_and_splits
from src.models.threshold_baseline import run_threshold_baseline
from src.models.unet import BCEDiceLoss, CompactUNet, FocalDiceLoss
from src.physics.feasibility import run_feasibility_gates
from src.training.curriculum import CurriculumConfig, WeakPlumeCurriculumScheduler
from src.training.train_starcop import train_starcop
from tests.test_data_reader import _create_fake_starcop_scene


def test_compact_unet_forward_and_losses() -> None:
    model = CompactUNet(in_channels=4, base_channels=8, out_channels=1, dropout=0.1)
    x = torch.rand(2, 4, 32, 32)
    y = (torch.rand(2, 1, 32, 32) > 0.85).float()

    logits = model(x)
    assert logits.shape == (2, 1, 32, 32)

    bce_dice = BCEDiceLoss()
    focal_dice = FocalDiceLoss()
    weights = torch.tensor([1.0, 2.0])

    l1 = bce_dice(logits, y, sample_weights=weights)
    l2 = focal_dice(logits, y, sample_weights=weights)
    assert torch.isfinite(l1) and l1.item() >= 0.0
    assert torch.isfinite(l2) and l2.item() >= 0.0


def test_weak_plume_curriculum_progression_and_ablation() -> None:
    strengths = ["strong", "no_plume", "weak", "weak"]
    difficulties = [0.1, 0.0, 0.5, 0.9]

    # Enabled curriculum: epoch 0 warmup suppresses hard weak plumes; final epoch activates them
    sched = WeakPlumeCurriculumScheduler(
        plume_strengths=strengths,
        difficulty_scores=difficulties,
        config=CurriculumConfig(enabled=True, warmup_fraction=0.3, weak_sample_weight=2.0),
    )
    w_early, info_early = sched.compute_epoch_weights(epoch=0, total_epochs=10)
    w_late, info_late = sched.compute_epoch_weights(epoch=9, total_epochs=10)

    assert info_early["phase"] == "phase1_strong_warmup"
    assert info_late["phase"] == "phase2_weak_curriculum"
    assert w_early[3] < w_late[3]
    assert w_late[3] == pytest.approx(2.0)

    # Disabled ablation: static weights from epoch 0
    ablation = WeakPlumeCurriculumScheduler(
        plume_strengths=strengths,
        difficulty_scores=difficulties,
        config=CurriculumConfig(enabled=False, weak_sample_weight=2.0),
    )
    w_ab0, info_ab0 = ablation.compute_epoch_weights(epoch=0, total_epochs=10)
    assert info_ab0["phase"] == "static_ablation"
    assert w_ab0[3] == pytest.approx(2.0)


def test_end_to_end_threshold_and_unet_cpu_pipeline(tmp_path: Path) -> None:
    raw_root = tmp_path / "data" / "raw" / "STARCOP"
    specs = [
        ("ang20190920t100000_r0", 80, 1400.0),
        ("ang20190921t110000_r0", 20, 450.0),
        ("ang20190922t120000_r0", 0, 0.0),
        ("ang20190923t130000_r0", 100, 1500.0),
        ("ang20190924t140000_r0", 16, 400.0),
        ("ang20190925t150000_r0", 0, 0.0),
        ("ang20190926t160000_r0", 64, 1200.0),
    ]
    for name, px, peak in specs:
        _create_fake_starcop_scene(raw_root / name, size=32, plume_pixels=px, peak_mag1c=peak)

    manifest_path = tmp_path / "manifests" / "manifest.csv"
    splits_path = tmp_path / "manifests" / "splits.csv"
    build_starcop_manifest_and_splits(
        data_root=raw_root,
        repo_root=tmp_path,
        manifest_out=manifest_path,
        splits_out=splits_path,
        qc_report_out=tmp_path / "reports" / "qc.md",
        overlays_dir=tmp_path / "reports" / "overlays",
        seed=42,
    )

    # 1. Threshold baseline config & run
    thresh_cfg = tmp_path / "configs" / "thresh.yaml"
    thresh_cfg.parent.mkdir(parents=True, exist_ok=True)
    thresh_cfg.write_text(
        yaml.safe_dump(
            {
                "seed": 42,
                "data": {
                    "manifest": "manifests/manifest.csv",
                    "split_file": "manifests/splits.csv",
                    "target_size": 32,
                },
                "model": {"candidate_thresholds_ppmm": [200, 500, 900]},
            }
        ),
        encoding="utf-8",
    )
    t_dir = run_threshold_baseline(thresh_cfg, repo_root=tmp_path, run_id="thresh_test")
    assert (t_dir / "eval_test" / "metrics.json").is_file()

    # 2. CompactUNet SW-CL mini CPU run (2 epochs)
    unet_cfg = tmp_path / "configs" / "swcl.yaml"
    unet_cfg.write_text(
        yaml.safe_dump(
            {
                "experiment_group": "swcl_test",
                "seed": 42,
                "data": {
                    "manifest": "manifests/manifest.csv",
                    "split_file": "manifests/splits.csv",
                    "channels": "rgb_mag1c",
                    "target_size": 32,
                },
                "model": {"name": "compact_unet", "base_channels": 8, "dropout": 0.0},
                "training": {
                    "epochs": 2,
                    "batch_size": 2,
                    "learning_rate": 0.01,
                    "device": "cpu",
                    "augment": False,
                    "loss": {"name": "focal_dice"},
                    "curriculum": {"use_sampler": True, "enabled": True, "weak_loss_weight": 1.5},
                },
                "evaluation": {"threshold": 0.5},
            }
        ),
        encoding="utf-8",
    )
    u_dir = train_starcop(unet_cfg, repo_root=tmp_path, run_id="unet_swcl_test")
    assert (u_dir / "checkpoint_best.pt").is_file()
    assert (u_dir / "curriculum_log.json").is_file()
    assert (u_dir / "eval_test" / "metrics.json").is_file()
    assert (u_dir / "eval_test" / "per_sample_metrics.csv").is_file()

    # 3. Feasibility gates should cleanly return NO-GO when wind and secondary sensor are absent
    gates = run_feasibility_gates(manifest_path=manifest_path, inventory_path=tmp_path / "missing.csv")
    assert gates["quantification"]["decision"] == "NO-GO"
    assert gates["cross_sensor"]["decision"] == "NO-GO"

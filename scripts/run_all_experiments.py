"""Reproducible end-to-end experiment runner for STARCOP methane plume detection.

Executes the full Playbook experimental ladder on the frozen flight-grouped split:
1. Manifest, leak-free flight splits, QC report & 10 overlays
2. Baseline 0: mag1c matched-filter threshold (tuned strictly on val)
3. Deliberate tiny-subset overfit verification check (4 scenes)
4. Spectral Context Baseline: 1-channel mag1c-only CompactUNet (seed 42)
5. Baseline 1: 4-channel RGB+mag1c CompactUNet (seeds 42, 123)
6. Proposed SW-CL: Weak-Plume Curriculum Learning (seeds 42, 123)
7. Ablation: No-Curriculum Focal-Dice static weighting (seeds 42, 123)
8. Independent report, curves, error gallery, operational triage & preview export
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.build_manifest import build_starcop_manifest_and_splits
from src.evaluation.report_generator import generate_evaluation_report
from src.models.threshold_baseline import run_threshold_baseline
from src.physics.feasibility import run_feasibility_gates
from src.training.train_starcop import train_starcop


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full STARCOP experiment suite.")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/STARCOP"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument("--skip-manifest", action="store_true")
    args = parser.parse_args()

    root = args.repo_root.resolve()

    if not args.skip_manifest:
        print("=== Step 1: Building STARCOP manifest, flight-grouped splits & QC overlays ===")
        build_starcop_manifest_and_splits(
            data_root=root / args.data_root,
            repo_root=root,
            manifest_out=root / "manifests" / "manifest.csv",
            splits_out=root / "manifests" / "splits.csv",
            qc_report_out=root / "reports" / "data_quality_report.md",
            overlays_dir=root / "reports" / "figures" / "qc_overlays",
            seed=42,
        )

    print("\n=== Step 2: Baseline 0 — mag1c Matched-Filter Threshold ===")
    run_threshold_baseline(
        config_path=root / "configs" / "starcop_threshold_baseline.yaml",
        repo_root=root,
        run_id="01_mag1c_threshold_s42",
    )

    print("\n=== Step 3: Deliberate Tiny-Subset Overfit Sanity Check ===")
    train_starcop(
        config_path=root / "configs" / "starcop_unet_baseline.yaml",
        repo_root=root,
        seed_override=42,
        run_id="00_overfit_sanity_check",
        overfit_subset=4,
        epochs_override=30,
    )

    print("\n=== Step 4: Spectral Context Experiment — mag1c-only 1-channel U-Net ===")
    train_starcop(
        config_path=root / "configs" / "starcop_mag1c_only_unet.yaml",
        repo_root=root,
        seed_override=args.seeds[0],
        run_id=f"02_mag1c_only_unet_s{args.seeds[0]}",
        epochs_override=args.epochs,
    )

    for seed in args.seeds:
        print(f"\n=== Step 5: Baseline 1 — RGB+mag1c CompactUNet (seed={seed}) ===")
        train_starcop(
            config_path=root / "configs" / "starcop_unet_baseline.yaml",
            repo_root=root,
            seed_override=seed,
            run_id=f"03_unet_baseline_s{seed}",
            epochs_override=args.epochs,
        )

        print(f"\n=== Step 6: Proposed SW-CL — Weak-Plume Curriculum Learning (seed={seed}) ===")
        train_starcop(
            config_path=root / "configs" / "starcop_swcl.yaml",
            repo_root=root,
            seed_override=seed,
            run_id=f"04_swcl_curriculum_s{seed}",
            epochs_override=args.epochs,
        )

        print(f"\n=== Step 7: Ablation — No-Curriculum Static Focal-Dice (seed={seed}) ===")
        train_starcop(
            config_path=root / "configs" / "starcop_ablation_no_curriculum.yaml",
            repo_root=root,
            seed_override=seed,
            run_id=f"05_ablation_no_curriculum_s{seed}",
            epochs_override=args.epochs,
        )

    print("\n=== Step 8: Generating Measured Results Report, Figures, Error Gallery & Previews ===")
    generate_evaluation_report(
        results_dir=root / "results",
        manifest_path=root / "manifests" / "manifest.csv",
        repo_root=root,
        report_out=root / "reports" / "measured_results.md",
        figures_dir=root / "reports" / "figures",
        split="test",
    )

    print("\n=== Step 9: Running Programmatic Cross-Sensor & Quantification Feasibility Gates ===")
    gates = run_feasibility_gates(
        manifest_path=root / "manifests" / "manifest.csv",
        inventory_path=root / "manifests" / "dataset_inventory.csv",
    )
    print(json.dumps(gates, indent=2))
    print("\nAll experiments and reports completed successfully.")


if __name__ == "__main__":
    main()

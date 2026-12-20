"""Non-interactive evaluation report, curves, and error gallery generator.

Reads only saved run artifacts from results/<run_id>/ (never training memory).
Explicitly separates team-measured numbers (with run_id provenance) from
literature-reported baselines and research proposal targets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.data.reader_starcop import load_raw_mag1c, load_rgb_preview
from src.evaluation.operational_triage import (
    evaluate_triage_operating_point,
    load_saved_run_samples,
    sweep_triage_curve,
)


def discover_evaluated_runs(results_dir: Path, split: str = "test") -> list[dict[str, Any]]:
    """Load all run directories under results/ that have eval_<split>/metrics.json."""
    runs: list[dict[str, Any]] = []
    if not results_dir.is_dir():
        return runs
    for run_dir in sorted(results_dir.iterdir()):
        metrics_path = run_dir / f"eval_{split}" / "metrics.json"
        per_sample_path = run_dir / f"eval_{split}" / "per_sample_metrics.csv"
        if not (run_dir.is_dir() and metrics_path.is_file()):
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        per_sample_df = pd.read_csv(per_sample_path) if per_sample_path.is_file() else pd.DataFrame()
        meta_path = run_dir / "run_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        runs.append(
            {
                "run_id": run_dir.name,
                "run_dir": run_dir,
                "metrics": metrics,
                "per_sample": per_sample_df,
                "metadata": meta,
            }
        )
    return runs


def _extract_strength_metric(metrics: dict[str, Any], strength: str, key: str) -> float | None:
    block = metrics.get("by_plume_strength", {}).get(strength)
    if not block:
        return None
    return block.get("micro_segmentation", {}).get(key)


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    return f"{val:.{digits}f}"


def plot_model_comparison(runs: list[dict[str, Any]], out_path: Path) -> None:
    """Plot overall and strong/weak segmentation Dice & IoU across evaluated runs."""
    labels = []
    micro_dice = []
    micro_iou = []
    weak_dice = []
    strong_dice = []

    for r in runs:
        m = r["metrics"]
        labels.append(r["run_id"])
        micro_dice.append(m["micro_segmentation"]["dice"])
        micro_iou.append(m["micro_segmentation"]["iou"])
        weak_dice.append(_extract_strength_metric(m, "weak", "dice") or 0.0)
        strong_dice.append(_extract_strength_metric(m, "strong", "dice") or 0.0)

    x = np.arange(len(labels))
    width = 0.20

    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 1.8), 5.2))
    ax.bar(x - 1.5 * width, micro_dice, width, label="Overall Micro Dice (F1)")
    ax.bar(x - 0.5 * width, micro_iou, width, label="Overall Micro IoU")
    ax.bar(x + 0.5 * width, strong_dice, width, label="Strong-Plume Dice")
    ax.bar(x + 1.5 * width, weak_dice, width, label="Weak-Plume Dice")

    ax.set_ylabel("Score (0–1)")
    ax.set_title("STARCOP Held-Out Test Performance (Team-Measured)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pr_roc_curves(runs: list[dict[str, Any]], out_path: Path) -> bool:
    """Plot scene-level ROC and PR curves when both classes and scores exist."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    plotted = False

    for r in runs:
        df = r["per_sample"]
        if df.empty or "has_plume_true" not in df.columns or "scene_score" not in df.columns:
            continue
        sub = df.dropna(subset=["has_plume_true", "scene_score"])
        y_true = sub["has_plume_true"].astype(int).to_numpy()
        y_score = sub["scene_score"].astype(float).to_numpy()
        if len(np.unique(y_true)) < 2:
            continue

        fpr, tpr, _ = roc_curve(y_true, y_score)
        auroc = roc_auc_score(y_true, y_score)
        axes[0].plot(fpr, tpr, label=f"{r['run_id']} (AUROC={auroc:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_score)
        auprc = average_precision_score(y_true, y_score)
        axes[1].plot(rec, prec, label=f"{r['run_id']} (AUPRC={auprc:.3f})")
        plotted = True

    if not plotted:
        plt.close(fig)
        return False

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("Scene-Level ROC Curve (Held-Out Test)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower right")

    axes[1].set_title("Scene-Level Precision-Recall Curve (Held-Out Test)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7, loc="lower left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_training_curves(runs: list[dict[str, Any]], out_path: Path) -> bool:
    """Plot training loss and validation micro-Dice curves for neural runs."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    plotted = False

    for r in runs:
        hist_path = r["run_dir"] / "training_history.csv"
        if not hist_path.is_file():
            continue
        hist = pd.read_csv(hist_path)
        if hist.empty:
            continue
        axes[0].plot(hist["epoch"], hist["train_loss"], label=f"{r['run_id']} (train)")
        axes[0].plot(hist["epoch"], hist["val_loss"], linestyle="--", alpha=0.75, label=f"{r['run_id']} (val)")
        axes[1].plot(hist["epoch"], hist["val_micro_dice"], marker="o", markersize=2.5, label=r["run_id"])
        plotted = True

    if not plotted:
        plt.close(fig)
        return False

    axes[0].set_title("Loss Curves (Train vs Validation)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=6.5)

    axes[1].set_title("Validation Micro-Dice Progression")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Micro-Dice")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_error_gallery(
    best_run: dict[str, Any],
    manifest_df: pd.DataFrame,
    repo_root: Path,
    out_path: Path,
    split: str = "test",
) -> bool:
    """Generate a visual TP/FP/FN/weak-plume error gallery for a saved run."""
    df = best_run["per_sample"].copy()
    if df.empty:
        return False

    merged = df.merge(
        manifest_df[["sample_id", "file_reference"]], on="sample_id", how="inner"
    )
    if merged.empty:
        return False

    categories: list[tuple[str, pd.Series]] = []

    strong_tp = merged[(merged["has_plume_true"] == 1) & (merged["plume_strength"] == "strong")].sort_values(
        "dice", ascending=False
    )
    if not strong_tp.empty:
        categories.append(("Best Strong Plume (TP)", strong_tp.iloc[0]))

    weak_tp = merged[(merged["has_plume_true"] == 1) & (merged["plume_strength"] == "weak")].sort_values(
        "dice", ascending=False
    )
    if not weak_tp.empty:
        categories.append(("Best Weak Plume (TP)", weak_tp.iloc[0]))

    fn_cases = merged[merged["has_plume_true"] == 1].sort_values("dice", ascending=True)
    if not fn_cases.empty:
        categories.append(("Hardest Missed / Low-Dice Plume (FN)", fn_cases.iloc[0]))

    fp_cases = merged[merged["has_plume_true"] == 0].sort_values("fp", ascending=False)
    if not fp_cases.empty:
        categories.append(("Worst Background False Positive (FP)", fp_cases.iloc[0]))

    if not categories:
        return False

    preds_dir = best_run["run_dir"] / f"predictions_{split}"
    n_rows = len(categories)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14.5, 3.4 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (title, row) in enumerate(categories):
        sid = str(row["sample_id"])
        scene_dir = repo_root / str(row["file_reference"])
        npz_path = preds_dir / f"{sid}.npz"
        with np.load(npz_path) as data:
            prob_map = data["prob_map"]
            pred_mask = data["mask_pred"]

        rgb = load_rgb_preview(scene_dir)
        mag1c = load_raw_mag1c(scene_dir)
        with rasterio.open(scene_dir / "labelbinary.tif") as src:
            gt_mask = (src.read(1) > 0).astype(np.uint8)

        # Resize visual panels to match prediction resolution if needed
        if rgb.shape[:2] != prob_map.shape:
            import torch
            import torch.nn.functional as F

            h, w = prob_map.shape
            rgb = (
                F.interpolate(
                    torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )
                .squeeze(0)
                .permute(1, 2, 0)
                .numpy()
            )
            mag1c = (
                F.interpolate(
                    torch.from_numpy(mag1c)[None, None, :, :],
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )
                .squeeze()
                .numpy()
            )
            gt_mask = (
                F.interpolate(
                    torch.from_numpy(gt_mask.astype(np.float32))[None, None, :, :],
                    size=(h, w),
                    mode="nearest",
                )
                .squeeze()
                .numpy()
                > 0.5
            ).astype(np.uint8)

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(f"{title}\n{sid[:24]}", fontsize=8.5)
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(np.clip(mag1c, 0, 2000), cmap="inferno")
        axes[row_idx, 1].set_title("mag1c Enhancement (ppm·m)", fontsize=8.5)
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(prob_map, cmap="viridis", vmin=0.0, vmax=1.0)
        axes[row_idx, 2].set_title(
            f"Pred Prob (max={prob_map.max():.2f})", fontsize=8.5
        )
        axes[row_idx, 2].axis("off")

        # Overlay: green=TP, red=FP, blue=FN
        overlay = rgb.copy()
        tp_m = (gt_mask == 1) & (pred_mask == 1)
        fp_m = (gt_mask == 0) & (pred_mask == 1)
        fn_m = (gt_mask == 1) & (pred_mask == 0)
        overlay[tp_m] = 0.35 * overlay[tp_m] + 0.65 * np.array([0.0, 1.0, 0.2])
        overlay[fp_m] = 0.35 * overlay[fp_m] + 0.65 * np.array([1.0, 0.15, 0.15])
        overlay[fn_m] = 0.35 * overlay[fn_m] + 0.65 * np.array([0.15, 0.4, 1.0])
        axes[row_idx, 3].imshow(np.clip(overlay, 0, 1))
        axes[row_idx, 3].set_title(
            f"G=TP R=FP B=FN | Dice={row['dice']:.3f}, IoU={row['iou']:.3f}",
            fontsize=8.5,
        )
        axes[row_idx, 3].axis("off")

    fig.suptitle(
        f"Error Analysis Gallery — Run: {best_run['run_id']} (Held-Out {split})",
        fontsize=11,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return True


def export_test_previews(
    manifest_df: pd.DataFrame,
    repo_root: Path,
    previews_dir: Path,
    split: str = "test",
    preview_size: int = 256,
) -> int:
    """Save lightweight RGB + mag1c + GT mask previews so Streamlit works even after raw data cleanup."""
    import torch
    import torch.nn.functional as F

    sub = manifest_df[manifest_df["split"] == split] if "split" in manifest_df.columns else manifest_df
    previews_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for row in sub.to_dict(orient="records"):
        sid = str(row["sample_id"])
        scene_dir = repo_root / str(row["file_reference"])
        if not scene_dir.is_dir():
            continue
        rgb = load_rgb_preview(scene_dir)
        mag1c = load_raw_mag1c(scene_dir)
        with rasterio.open(scene_dir / "labelbinary.tif") as src:
            gt_mask = (src.read(1) > 0).astype(np.uint8)

        if rgb.shape[:2] != (preview_size, preview_size):
            rgb = (
                F.interpolate(
                    torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0),
                    size=(preview_size, preview_size),
                    mode="bilinear",
                    align_corners=False,
                )
                .squeeze(0)
                .permute(1, 2, 0)
                .numpy()
            )
            mag1c = (
                F.interpolate(
                    torch.from_numpy(mag1c)[None, None, :, :],
                    size=(preview_size, preview_size),
                    mode="bilinear",
                    align_corners=False,
                )
                .squeeze()
                .numpy()
            )
            gt_mask = (
                F.interpolate(
                    torch.from_numpy(gt_mask.astype(np.float32))[None, None, :, :],
                    size=(preview_size, preview_size),
                    mode="nearest",
                )
                .squeeze()
                .numpy()
                > 0.5
            ).astype(np.uint8)

        rgb_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        mag_f16 = np.clip(mag1c, 0.0, 4000.0).astype(np.float16)
        np.savez_compressed(
            previews_dir / f"{sid}.npz",
            rgb=rgb_u8,
            mag1c=mag_f16,
            gt_mask=gt_mask,
        )
        count += 1
    return count


def plot_operational_triage(
    runs: list[dict[str, Any]],
    out_path: Path,
    split: str = "test",
    min_plume_pixels: int = 15,
) -> tuple[bool, list[dict[str, Any]]]:
    """Plot leak-capture vs false-alarm truck-roll tradeoff across evaluated runs."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    plotted = False
    summary_rows: list[dict[str, Any]] = []

    for r in runs:
        samples = load_saved_run_samples(r["run_dir"], split=split)
        if not samples:
            continue
        curve = sweep_triage_curve(samples, min_plume_pixels=min_plume_pixels)
        if curve.empty:
            continue

        op50 = evaluate_triage_operating_point(
            samples, prob_threshold=0.50, min_plume_pixels=min_plume_pixels
        )
        summary_rows.append({"run_id": r["run_id"], **op50})

        axes[0].plot(
            100.0 * curve["clean_site_false_alarm_rate"],
            100.0 * curve["overall_capture_rate"].fillna(0),
            marker="o",
            markersize=3.5,
            label=r["run_id"],
        )
        axes[1].plot(
            100.0 * curve["clean_site_false_alarm_rate"],
            100.0 * curve["weak_capture_rate"].fillna(0),
            marker="s",
            markersize=3.5,
            label=r["run_id"],
        )
        plotted = True

    if not plotted:
        plt.close(fig)
        return False, []

    for ax, title, ylabel in (
        (axes[0], "All Leaks Caught vs. False-Alarm Truck Rolls", "Overall Leak Capture (%)"),
        (axes[1], "Early Weak Leaks Caught vs. False-Alarm Truck Rolls", "Weak-Leak Capture (%)"),
    ):
        ax.set_title(title)
        ax.set_xlabel("Clean-Site False-Alarm Dispatch Rate (%)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-2, 102)
        ax.set_ylim(-2, 105)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True, summary_rows


def generate_evaluation_report(
    results_dir: Path,
    manifest_path: Path,
    repo_root: Path,
    report_out: Path,
    figures_dir: Path,
    split: str = "test",
) -> Path:
    """Generate complete Markdown results report and figures from saved runs."""
    runs = discover_evaluated_runs(results_dir, split=split)
    if not runs:
        raise FileNotFoundError(
            f"No evaluated runs with eval_{split}/metrics.json found in {results_dir}"
        )

    manifest_df = pd.read_csv(manifest_path)
    export_test_previews(
        manifest_df=manifest_df,
        repo_root=repo_root,
        previews_dir=results_dir / "previews",
        split=split,
    )

    # Sort runs by held-out micro_Dice descending to select best for gallery
    runs_sorted = sorted(
        runs,
        key=lambda r: r["metrics"]["micro_segmentation"]["dice"],
        reverse=True,
    )
    best_run = runs_sorted[0]

    plot_model_comparison(runs, figures_dir / "model_comparison.png")
    has_curves = plot_pr_roc_curves(runs, figures_dir / "pr_roc_curves.png")
    has_train = plot_training_curves(runs, figures_dir / "training_curves.png")
    has_triage, triage_rows = plot_operational_triage(
        runs, figures_dir / "operational_triage.png", split=split
    )
    has_gallery = plot_error_gallery(
        best_run=best_run,
        manifest_df=manifest_df,
        repo_root=repo_root,
        out_path=figures_dir / "error_gallery.png",
        split=split,
    )

    # Build Markdown comparison table
    lines = [
        "# Team-Measured Evaluation Report (STARCOP Held-Out Test Split)",
        "",
        "> **Scientific Integrity Notice:** Every metric in Section 1 is **team-measured** directly from saved prediction `.npz` files joined by `sample_id` on the frozen flight-grouped test split. Literature baselines and research targets are kept in a separate table in Section 3 and are never mixed with team-measured results.",
        "",
        "## 1. Team-Measured Model Comparison (`split = test`)",
        "",
        "| Run ID | Method / Group | Seed | Commit | Micro Dice (F1) | Micro IoU | Pixel Recall | FPR | Strong Dice | Weak Dice | Scene F1 | Scene AUROC | Scene AUPRC |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in runs:
        m = r["metrics"]
        seg = m["micro_segmentation"]
        cls = m["scene_classification"]
        strong_d = _extract_strength_metric(m, "strong", "dice")
        weak_d = _extract_strength_metric(m, "weak", "dice")
        group = m.get("experiment_group", m.get("model_name", "unknown"))
        seed = m.get("seed", "n/a")
        commit = m.get("git_commit", "n/a")
        lines.append(
            f"| `{r['run_id']}` | `{group}` | {seed} | `{commit}` | "
            f"{_fmt(seg['dice'])} | {_fmt(seg['iou'])} | {_fmt(seg['pixel_recall'])} | "
            f"{_fmt(seg['false_positive_rate'], 5)} | {_fmt(strong_d)} | {_fmt(weak_d)} | "
            f"{_fmt(cls['f1'])} | {_fmt(cls.get('auroc'))} | {_fmt(cls.get('auprc'))} |"
        )

    # Group mean +/- std across seeds
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        g = r["metrics"].get("experiment_group", r["metrics"].get("model_name", "unknown"))
        grouped.setdefault(g, []).append(r["metrics"])

    lines.extend(
        [
            "",
            "## 2. Multi-Seed Aggregate Summary (Team-Measured)",
            "",
            "| Experiment Group | Seeds | Mean Micro Dice | Mean Micro IoU | Mean Weak-Plume Dice | Mean Strong-Plume Dice | Mean Scene F1 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for g, mlist in grouped.items():
        dices = [m["micro_segmentation"]["dice"] for m in mlist]
        ious = [m["micro_segmentation"]["iou"] for m in mlist]
        weaks = [
            v for m in mlist if (v := _extract_strength_metric(m, "weak", "dice")) is not None
        ]
        strongs = [
            v for m in mlist if (v := _extract_strength_metric(m, "strong", "dice")) is not None
        ]
        sf1s = [m["scene_classification"]["f1"] for m in mlist]

        def _ms(vals: list[float]) -> str:
            if not vals:
                return "n/a"
            if len(vals) == 1:
                return f"{vals[0]:.4f}"
            return f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"

        lines.append(
            f"| `{g}` | {len(mlist)} | {_ms(dices)} | {_ms(ious)} | "
            f"{_ms(weaks)} | {_ms(strongs)} | {_ms(sf1s)} |"
        )

    if triage_rows:
        lines.extend(
            [
                "",
                "## 2b. Operational Alert-Triage Summary (`threshold = 0.50`, `min_plume_pixels = 15`)",
                "",
                "> Detection capture and false-alarm rates below are **team-measured** on the held-out test split. Illustrative net operational value assumes \$2,500 per false-alarm field dispatch, \$25,000 avoided loss/penalty per caught strong leak, and \$5,000 per caught weak leak (configurable in the Streamlit simulator).",
                "",
                "| Run ID | Strong Caught | Weak Caught (Early) | False-Alarm Truck Rolls | Dispatch Precision | Scenario Net Value* |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for tr in triage_rows:
            s_str = (
                f"{100.0 * tr['strong_capture_rate']:.1f}% ({tr['strong_caught']}/{tr['strong_total']})"
                if tr["strong_capture_rate"] is not None
                else "n/a"
            )
            w_str = (
                f"{100.0 * tr['weak_capture_rate']:.1f}% ({tr['weak_caught']}/{tr['weak_total']})"
                if tr["weak_capture_rate"] is not None
                else "n/a"
            )
            fa_str = f"{tr['false_dispatches']} ({100.0 * tr['clean_site_false_alarm_rate']:.1f}%)"
            lines.append(
                f"| `{tr['run_id']}` | {s_str} | {w_str} | {fa_str} | "
                f"{100.0 * tr['dispatch_precision']:.1f}% | \${tr['net_operational_value_usd']:,.0f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Literature Benchmarks & Proposal Targets (NOT Team-Measured)",
            "",
            "| Source | Dataset / Subset | Label | Reported / Target Metric | Note |",
            "| :--- | :--- | :--- | :--- | :--- |",
            "| HyperSTARCOP (Růžička et al., 2023) | Full STARCOP (3,208 scenes, 512×512) | **Literature-Reported** | F1 = 81.96% (strong plumes), AUPRC = 51.99% | Trained on full 60.8 GB Zenodo corpus; not directly comparable to subset runs without full corpus training. |",
            "| Research Proposal (Section 2 & 8.2) | Full STARCOP | **Proposal Target** | F1 > 85–87%, weak recall > 70% | Long-term research target; requires full corpus & compute scale. |",
            "",
            "## 4. Generated Figures",
            "",
            f"- Model comparison bar chart: `{(figures_dir / 'model_comparison.png').relative_to(repo_root)}`",
        ]
    )
    if has_triage:
        lines.append(
            f"- Operational leak-capture vs. false-alarm truck-roll curves: `{(figures_dir / 'operational_triage.png').relative_to(repo_root)}`"
        )
    if has_curves:
        lines.append(
            f"- Scene-level ROC & PR curves: `{(figures_dir / 'pr_roc_curves.png').relative_to(repo_root)}`"
        )
    if has_train:
        lines.append(
            f"- Training & validation curves: `{(figures_dir / 'training_curves.png').relative_to(repo_root)}`"
        )
    if has_gallery:
        lines.append(
            f"- TP/FP/FN & weak-plume error gallery (`{best_run['run_id']}`): `{(figures_dir / 'error_gallery.png').relative_to(repo_root)}`"
        )

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation report and figures.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--manifest", type=Path, default=Path("manifests/manifest.csv"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--report-out", type=Path, default=Path("reports/measured_results.md"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()

    out = generate_evaluation_report(
        results_dir=args.results_dir,
        manifest_path=args.manifest,
        repo_root=args.repo_root,
        report_out=args.report_out,
        figures_dir=args.figures_dir,
        split=args.split,
    )
    print(f"Evaluation report generated at: {out}")


if __name__ == "__main__":
    main()

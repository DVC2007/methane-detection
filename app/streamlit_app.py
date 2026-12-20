"""Local Streamlit demonstration dashboard for Methane Leak Detection.

Features two tabs:
1. Visual Scene Inspector — browse real AVIRIS-NG RGB, mag1c, predicted probability,
   and Ground-Truth vs Predicted overlays (works even after raw GeoTIFF cleanup via
   lightweight exported previews in results/previews/).
2. Operational Alert-Triage & Cost-Avoidance Simulator — tune alert threshold &
   minimum plume area to balance catching strong/weak leaks early against costly
   false-alarm field dispatches, and export a Prioritized Field Dispatch Queue.

Falls back cleanly to app/mock_results.json on a fresh checkout without raw data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.evaluation.operational_triage import (
    OperationalCostAssumptions,
    build_dispatch_queue,
    evaluate_triage_operating_point,
    load_saved_run_samples,
    sweep_triage_curve,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
MANIFEST_PATH = REPO_ROOT / "manifests" / "manifest.csv"
MOCK_PATH = REPO_ROOT / "app" / "mock_results.json"


def _list_available_runs() -> list[Path]:
    if not RESULTS_DIR.is_dir():
        return []
    return sorted(
        [
            p
            for p in RESULTS_DIR.iterdir()
            if p.is_dir() and (p / "eval_test" / "metrics.json").is_file()
        ]
    )


def _render_mock_mode() -> None:
    st.warning(
        "No evaluated real runs found under `results/<run_id>/eval_test/metrics.json`. "
        "Displaying self-contained `app/mock_results.json` preview (no live model inference)."
    )
    mock = json.loads(MOCK_PATH.read_text(encoding="utf-8"))
    st.json(mock)

    grid = np.zeros((64, 64), dtype=np.float32)
    yy, xx = np.mgrid[0:64, 0:64]
    plume = np.exp(-(((yy - 28) ** 2) / 40.0 + ((xx - 34) ** 2) / 90.0))
    grid = np.clip(plume, 0.0, 1.0)
    mask = (grid > 0.45).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    axes[0].imshow(grid, cmap="inferno")
    axes[0].set_title("Mock Enhancement / Probability Map")
    axes[0].axis("off")
    axes[1].imshow(mask, cmap="autumn")
    axes[1].set_title("Mock Binary Mask")
    axes[1].axis("off")
    st.pyplot(fig)
    plt.close(fig)


def _load_scene_visuals(
    sample_id: str, manifest_df: pd.DataFrame | None
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    preview_npz = RESULTS_DIR / "previews" / f"{sample_id}.npz"
    if preview_npz.is_file():
        try:
            with np.load(preview_npz) as data:
                rgb = data["rgb"].astype(np.float32) / 255.0
                mag1c = data["mag1c"].astype(np.float32)
                gt_mask = data["gt_mask"].astype(np.uint8)
            return rgb, mag1c, gt_mask
        except Exception:
            pass

    if manifest_df is None or manifest_df.empty:
        return None, None, None
    matches = manifest_df[manifest_df["sample_id"] == sample_id]
    if matches.empty:
        return None, None, None
    scene_dir = REPO_ROOT / str(matches.iloc[0]["file_reference"])
    if not scene_dir.is_dir():
        return None, None, None
    try:
        import rasterio
        from src.data.reader_starcop import load_raw_mag1c, load_rgb_preview

        rgb = load_rgb_preview(scene_dir)
        mag1c = load_raw_mag1c(scene_dir)
        with rasterio.open(scene_dir / "labelbinary.tif") as src:
            gt_mask = (src.read(1) > 0).astype(np.uint8)
        return rgb, mag1c, gt_mask
    except Exception:
        return None, None, None


def _render_triage_tab(run_dir: Path) -> None:
    st.subheader("Operational Alert-Triage & Cost-Avoidance Simulator")
    st.caption(
        "Balances catching methane leaks early (avoiding lost gas + regulatory penalties) "
        "against false-alarm field dispatches (truck rolls). Detection rates are **team-measured** "
        "on the held-out test split; dollar figures use the user-configurable assumptions below."
    )

    samples = load_saved_run_samples(run_dir, split="test")
    if not samples:
        st.info("No saved `.npz` predictions available for triage simulation.")
        return

    c1, c2 = st.columns(2)
    prob_thresh = c1.slider("Alert Probability Threshold", 0.10, 0.95, 0.50, 0.05)
    min_pixels = c2.slider("Minimum Plume Area (pixels to trigger dispatch)", 1, 150, 15, 5)

    with st.expander("Configure Operational Cost Assumptions (Illustrative USD Parameters)", expanded=False):
        e1, e2, e3 = st.columns(3)
        dispatch_cost = e1.number_input("False-Alarm Truck Roll Cost ($)", value=2500, step=500)
        strong_val = e2.number_input("Avoided Loss per Strong Leak ($)", value=25000, step=2500)
        weak_val = e3.number_input("Avoided Loss per Early Weak Leak ($)", value=5000, step=1000)

    costs = OperationalCostAssumptions(
        false_alarm_dispatch_cost_usd=float(dispatch_cost),
        strong_leak_avoided_loss_usd=float(strong_val),
        weak_leak_avoided_loss_usd=float(weak_val),
    )

    op = evaluate_triage_operating_point(
        samples, prob_threshold=prob_thresh, min_plume_pixels=min_pixels, costs=costs
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    strong_pct = (
        f"{100.0 * op['strong_capture_rate']:.1f}% ({op['strong_caught']}/{op['strong_total']})"
        if op["strong_capture_rate"] is not None
        else "n/a"
    )
    weak_pct = (
        f"{100.0 * op['weak_capture_rate']:.1f}% ({op['weak_caught']}/{op['weak_total']})"
        if op["weak_capture_rate"] is not None
        else "n/a"
    )
    k1.metric("Strong Leaks Caught", strong_pct)
    k2.metric("Weak Leaks Caught Early", weak_pct)
    k3.metric("False-Alarm Truck Rolls", f"{op['false_dispatches']} ({100.0 * op['clean_site_false_alarm_rate']:.1f}%)")
    k4.metric("Dispatch Precision", f"{100.0 * op['dispatch_precision']:.1f}%")
    k5.metric("Est. Net Operational Value*", f"${op['net_operational_value_usd']:,.0f}")

    # Tradeoff curve across thresholds
    curve_df = sweep_triage_curve(samples, min_plume_pixels=min_pixels, costs=costs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    axes[0].plot(curve_df["prob_threshold"], 100 * curve_df["strong_capture_rate"].fillna(0), marker="o", label="Strong Leak Capture %")
    axes[0].plot(curve_df["prob_threshold"], 100 * curve_df["weak_capture_rate"].fillna(0), marker="s", label="Weak Leak Capture %")
    axes[0].plot(curve_df["prob_threshold"], 100 * curve_df["clean_site_false_alarm_rate"], marker="^", linestyle="--", label="False-Alarm Truck Roll %")
    axes[0].axvline(prob_thresh, color="gray", linestyle=":", label=f"Selected ({prob_thresh:.2f})")
    axes[0].set_title("Leak Capture vs. False-Alarm Rate")
    axes[0].set_xlabel("Alert Probability Threshold")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_ylim(-2, 105)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(curve_df["prob_threshold"], curve_df["net_operational_value_usd"] / 1000.0, marker="o", color="tab:green")
    axes[1].axvline(prob_thresh, color="gray", linestyle=":")
    axes[1].set_title("Scenario Net Value vs. Threshold (*Illustrative Costs)")
    axes[1].set_xlabel("Alert Probability Threshold")
    axes[1].set_ylabel("Net Operational Value ($K)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Prioritized Field Dispatch Queue")
    queue_df = build_dispatch_queue(samples, prob_threshold=prob_thresh, min_plume_pixels=min_pixels)
    st.dataframe(queue_df, use_container_width=True)
    st.download_button(
        label="Download Dispatch Queue CSV",
        data=queue_df.to_csv(index=False).encode("utf-8"),
        file_name=f"dispatch_queue_{run_dir.name}_t{int(prob_thresh*100)}.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(page_title="Methane Plume Detection & Triage", layout="wide")
    st.title("Satellite Methane Plume Detection & Operational Triage")
    st.caption(
        "Reads saved predictions and metrics from `results/<run_id>/`. "
        "Every detection metric is traceable to a saved run ID, seed, and config."
    )

    runs = _list_available_runs()
    if not runs:
        _render_mock_mode()
        return

    run_names = [r.name for r in runs]
    selected_name = st.sidebar.selectbox("Select Saved Run ID", run_names)
    run_dir = RESULTS_DIR / selected_name

    metrics: dict[str, Any] = json.loads(
        (run_dir / "eval_test" / "metrics.json").read_text(encoding="utf-8")
    )
    per_sample_df = pd.read_csv(run_dir / "eval_test" / "per_sample_metrics.csv")
    manifest_df = pd.read_csv(MANIFEST_PATH) if MANIFEST_PATH.is_file() else None

    st.sidebar.markdown("### Run Provenance")
    st.sidebar.write(f"**Model:** `{metrics.get('model_name', 'n/a')}`")
    st.sidebar.write(f"**Experiment:** `{metrics.get('experiment_group', 'n/a')}`")
    st.sidebar.write(f"**Split:** `{metrics.get('split', 'test')}`")
    st.sidebar.write(f"**Seed:** `{metrics.get('seed', 'n/a')}`")
    st.sidebar.write(f"**Commit:** `{metrics.get('git_commit', 'n/a')}`")
    st.sidebar.write(f"**Status:** `{metrics.get('status', 'team_measured')}`")

    seg = metrics["micro_segmentation"]
    cls = metrics["scene_classification"]
    cols = st.columns(5)
    cols[0].metric("Micro Dice (F1)", f"{seg['dice']:.4f}")
    cols[1].metric("Micro IoU", f"{seg['iou']:.4f}")
    cols[2].metric("Pixel Recall", f"{seg['pixel_recall']:.4f}")
    cols[3].metric("Pixel FPR", f"{seg['false_positive_rate']:.5f}")
    cols[4].metric("Scene F1", f"{cls['f1']:.4f}")

    tab_inspect, tab_triage = st.tabs(
        ["Visual Scene Inspector", "Operational Alert-Triage & Cost-Avoidance"]
    )

    with tab_inspect:
        by_str = metrics.get("by_plume_strength", {})
        if by_str:
            st.subheader("Performance by Plume Strength (Held-Out Test)")
            rows = []
            for s_name, block in by_str.items():
                ms = block["micro_segmentation"]
                rows.append(
                    {
                        "plume_strength": s_name,
                        "scenes": block["sample_count"],
                        "micro_dice": round(ms["dice"], 4),
                        "micro_iou": round(ms["iou"], 4),
                        "pixel_recall": round(ms["pixel_recall"], 4),
                        "fpr": round(ms["false_positive_rate"], 5),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

        st.subheader("Per-Sample Visual Inspection")
        strength_filter = st.selectbox(
            "Filter by Plume Strength",
            ["all"] + sorted(per_sample_df["plume_strength"].dropna().unique().tolist()),
        )
        filtered = (
            per_sample_df
            if strength_filter == "all"
            else per_sample_df[per_sample_df["plume_strength"] == strength_filter]
        )
        sample_id = st.selectbox("Select Scene (`sample_id`)", filtered["sample_id"].tolist())
        sample_row = filtered[filtered["sample_id"] == sample_id].iloc[0]

        npz_path = run_dir / "predictions_test" / f"{sample_id}.npz"
        with np.load(npz_path) as data:
            prob_map = data["prob_map"]
            pred_mask = data["mask_pred"]

        rgb, mag1c, gt_mask = _load_scene_visuals(sample_id, manifest_df)

        st.write(
            f"**Scene:** `{sample_id}` | **Strength:** `{sample_row['plume_strength']}` | "
            f"**Dice:** `{sample_row['dice']:.4f}` | **IoU:** `{sample_row['iou']:.4f}` | "
            f"**GT px:** `{int(sample_row['gt_plume_pixels'])}` | **Pred px:** `{int(sample_row['pred_plume_pixels'])}`"
        )

        fig, axes = plt.subplots(1, 4 if rgb is not None else 2, figsize=(14, 3.8))
        if rgb is not None and mag1c is not None and gt_mask is not None:
            axes[0].imshow(rgb)
            axes[0].set_title("AVIRIS-NG RGB")
            axes[0].axis("off")

            axes[1].imshow(np.clip(mag1c, 0, 2000), cmap="inferno")
            axes[1].set_title("mag1c (ppm·m)")
            axes[1].axis("off")

            axes[2].imshow(prob_map, cmap="viridis", vmin=0.0, vmax=1.0)
            axes[2].set_title("Predicted Probability")
            axes[2].axis("off")

            axes[3].imshow(gt_mask, cmap="Blues", alpha=0.6)
            axes[3].imshow(
                np.ma.masked_where(pred_mask == 0, pred_mask), cmap="autumn", alpha=0.65
            )
            axes[3].set_title("Blue=GT | Orange=Predicted")
            axes[3].axis("off")
        else:
            axes[0].imshow(prob_map, cmap="viridis", vmin=0.0, vmax=1.0)
            axes[0].set_title("Predicted Probability")
            axes[0].axis("off")

            axes[1].imshow(pred_mask, cmap="autumn")
            axes[1].set_title("Predicted Binary Mask")
            axes[1].axis("off")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("Full Per-Sample Metrics Table"):
            st.dataframe(per_sample_df, use_container_width=True)

    with tab_triage:
        _render_triage_tab(run_dir)


if __name__ == "__main__":
    main()

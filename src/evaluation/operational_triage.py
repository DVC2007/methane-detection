"""Operational Alert-Triage & Economic Cost-Avoidance analysis for methane monitoring.

Translates pixel-level segmentation probability maps into actionable field-dispatch
decisions for energy operators and regulators:
- Sweeps probability threshold & minimum plume-pixel area filters on saved predictions.
- Computes Strong-Leak Capture Rate, Weak-Leak Early-Warning Capture Rate,
  Clean-Site False-Alarm Rate (unnecessary truck rolls), and Dispatch Precision.
- Evaluates a transparent, user-configurable operational cost model (explicitly
  labelled as illustrative operational parameters, NOT sensor-measured revenue/fines).
- Produces a prioritized Field Dispatch Queue (CRITICAL / ELEVATED / MONITOR / CLEAR).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OperationalCostAssumptions:
    """User-configurable operational economics (USD per event — illustrative parameters)."""

    false_alarm_dispatch_cost_usd: float = 2500.0
    strong_leak_avoided_loss_usd: float = 25000.0
    weak_leak_avoided_loss_usd: float = 5000.0


def evaluate_triage_operating_point(
    samples: Sequence[Mapping[str, Any]],
    prob_threshold: float,
    min_plume_pixels: int = 15,
    costs: OperationalCostAssumptions | None = None,
) -> dict[str, Any]:
    """Evaluate scene-level alert triage and net operational value at a given operating point.

    Each item in ``samples`` needs ``sample_id``, ``prob_map`` (2D float array),
    ``has_plume_true`` (0/1), and ``plume_strength`` ('strong', 'weak', 'no_plume').
    """
    cost_cfg = costs or OperationalCostAssumptions()

    strong_total = strong_caught = 0
    weak_total = weak_caught = 0
    clean_total = false_dispatches = 0
    total_alerts = 0
    true_alerts = 0

    for item in samples:
        prob = np.asarray(item["prob_map"], dtype=np.float32)
        pred_pixels = int((prob >= prob_threshold).sum())
        alerted = pred_pixels >= min_plume_pixels

        strength = str(item.get("plume_strength", "unknown"))
        has_plume = int(item["has_plume_true"]) == 1

        if alerted:
            total_alerts += 1
            if has_plume:
                true_alerts += 1

        if strength == "strong":
            strong_total += 1
            if alerted:
                strong_caught += 1
        elif strength == "weak":
            weak_total += 1
            if alerted:
                weak_caught += 1
        elif not has_plume:
            clean_total += 1
            if alerted:
                false_dispatches += 1

    strong_capture = (strong_caught / strong_total) if strong_total > 0 else None
    weak_capture = (weak_caught / weak_total) if weak_total > 0 else None
    overall_plume_total = strong_total + weak_total
    overall_capture = (
        (strong_caught + weak_caught) / overall_plume_total
        if overall_plume_total > 0
        else None
    )
    false_alarm_rate = (false_dispatches / clean_total) if clean_total > 0 else 0.0
    dispatch_precision = (true_alerts / total_alerts) if total_alerts > 0 else 1.0

    gross_savings = (
        strong_caught * cost_cfg.strong_leak_avoided_loss_usd
        + weak_caught * cost_cfg.weak_leak_avoided_loss_usd
    )
    wasted_dispatch_cost = false_dispatches * cost_cfg.false_alarm_dispatch_cost_usd
    net_operational_value = gross_savings - wasted_dispatch_cost

    return {
        "prob_threshold": float(prob_threshold),
        "min_plume_pixels": int(min_plume_pixels),
        "total_scenes": len(samples),
        "total_alerts": int(total_alerts),
        "true_alerts": int(true_alerts),
        "false_dispatches": int(false_dispatches),
        "strong_total": int(strong_total),
        "strong_caught": int(strong_caught),
        "strong_capture_rate": strong_capture,
        "weak_total": int(weak_total),
        "weak_caught": int(weak_caught),
        "weak_capture_rate": weak_capture,
        "overall_capture_rate": overall_capture,
        "clean_site_false_alarm_rate": float(false_alarm_rate),
        "dispatch_precision": float(dispatch_precision),
        "gross_avoided_loss_usd": float(gross_savings),
        "false_dispatch_cost_usd": float(wasted_dispatch_cost),
        "net_operational_value_usd": float(net_operational_value),
        "cost_assumptions": asdict(cost_cfg),
    }


def sweep_triage_curve(
    samples: Sequence[Mapping[str, Any]],
    thresholds: Sequence[float] = (0.15, 0.25, 0.35, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90),
    min_plume_pixels: int = 15,
    costs: OperationalCostAssumptions | None = None,
) -> pd.DataFrame:
    """Evaluate operational triage metrics across a grid of alert thresholds."""
    rows = [
        evaluate_triage_operating_point(
            samples=samples,
            prob_threshold=float(t),
            min_plume_pixels=min_plume_pixels,
            costs=costs,
        )
        for t in thresholds
    ]
    return pd.DataFrame(rows)


def build_dispatch_queue(
    samples: Sequence[Mapping[str, Any]],
    prob_threshold: float = 0.5,
    min_plume_pixels: int = 15,
) -> pd.DataFrame:
    """Rank scenes into an actionable Field Dispatch Queue (CRITICAL -> CLEAR)."""
    rows: list[dict[str, Any]] = []
    for item in samples:
        prob = np.asarray(item["prob_map"], dtype=np.float32)
        active = prob >= prob_threshold
        pred_pixels = int(active.sum())
        max_conf = float(prob.max()) if prob.size else 0.0
        mean_active_conf = float(prob[active].mean()) if pred_pixels > 0 else 0.0
        # Integrated probability mass acts as a monotonic severity proxy
        severity_index = float(prob[active].sum()) if pred_pixels > 0 else 0.0

        if pred_pixels >= max(min_plume_pixels * 8, 120) and max_conf >= max(prob_threshold, 0.75):
            tier = "CRITICAL"
            action = "Immediate field crew dispatch & shut-in check"
        elif pred_pixels >= min_plume_pixels:
            tier = "ELEVATED"
            action = "Schedule OGI inspection (likely early/weak leak)"
        elif pred_pixels >= max(3, min_plume_pixels // 3):
            tier = "MONITOR"
            action = "Flag for next overpass confirmation (no truck roll)"
        else:
            tier = "CLEAR"
            action = "No action required"

        rows.append(
            {
                "sample_id": str(item["sample_id"]),
                "priority_tier": tier,
                "recommended_action": action,
                "pred_plume_pixels": pred_pixels,
                "max_confidence": round(max_conf, 4),
                "mean_plume_confidence": round(mean_active_conf, 4),
                "severity_index": round(severity_index, 2),
                "ground_truth_strength": str(item.get("plume_strength", "unknown")),
                "has_plume_true": int(item.get("has_plume_true", -1)),
            }
        )

    tier_rank = {"CRITICAL": 0, "ELEVATED": 1, "MONITOR": 2, "CLEAR": 3}
    df = pd.DataFrame(rows)
    df["_rank"] = df["priority_tier"].map(tier_rank)
    df = df.sort_values(by=["_rank", "severity_index"], ascending=[True, False]).drop(
        columns=["_rank"]
    )
    return df.reset_index(drop=True)


def load_saved_run_samples(run_dir: Path, split: str = "test") -> list[dict[str, Any]]:
    """Load saved probability maps and ground-truth labels for a run directory."""
    per_sample_path = run_dir / f"eval_{split}" / "per_sample_metrics.csv"
    preds_dir = run_dir / f"predictions_{split}"
    df = pd.read_csv(per_sample_path)
    out: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        sid = str(row["sample_id"])
        npz_path = preds_dir / f"{sid}.npz"
        if not npz_path.is_file():
            continue
        with np.load(npz_path) as data:
            prob_map = data["prob_map"]
        out.append(
            {
                "sample_id": sid,
                "prob_map": prob_map,
                "has_plume_true": int(row["has_plume_true"]),
                "plume_strength": str(row.get("plume_strength", "unknown")),
            }
        )
    return out

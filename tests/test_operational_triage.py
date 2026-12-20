"""Unit tests for the Operational Alert-Triage & Economic Cost-Avoidance engine."""

import numpy as np
import pytest

from src.evaluation.operational_triage import (
    OperationalCostAssumptions,
    build_dispatch_queue,
    evaluate_triage_operating_point,
    sweep_triage_curve,
)


def _mock_samples() -> list[dict]:
    strong_map = np.zeros((32, 32), dtype=np.float32)
    strong_map[5:20, 5:20] = 0.92  # 225 px

    weak_map = np.zeros((32, 32), dtype=np.float32)
    weak_map[10:15, 10:15] = 0.62  # 25 px

    clean_noisy = np.zeros((32, 32), dtype=np.float32)
    clean_noisy[0:2, 0:2] = 0.55  # 4 px (small artifact filtered out by min_plume_pixels=15)

    clean_fp = np.zeros((32, 32), dtype=np.float32)
    clean_fp[0:6, 0:6] = 0.40  # 36 px at 0.40 (triggers FP at t=0.35, clear at t=0.50)

    return [
        {"sample_id": "s_strong", "prob_map": strong_map, "has_plume_true": 1, "plume_strength": "strong"},
        {"sample_id": "s_weak", "prob_map": weak_map, "has_plume_true": 1, "plume_strength": "weak"},
        {"sample_id": "s_clean_ok", "prob_map": clean_noisy, "has_plume_true": 0, "plume_strength": "no_plume"},
        {"sample_id": "s_clean_fp", "prob_map": clean_fp, "has_plume_true": 0, "plume_strength": "no_plume"},
    ]


def test_triage_operating_point_and_cost_economics() -> None:
    samples = _mock_samples()
    costs = OperationalCostAssumptions(
        false_alarm_dispatch_cost_usd=2500.0,
        strong_leak_avoided_loss_usd=25000.0,
        weak_leak_avoided_loss_usd=5000.0,
    )

    # At threshold=0.50, min_plume_pixels=15 -> catches strong + weak, 0 false dispatches!
    res = evaluate_triage_operating_point(samples, prob_threshold=0.50, min_plume_pixels=15, costs=costs)
    assert res["strong_capture_rate"] == pytest.approx(1.0)
    assert res["weak_capture_rate"] == pytest.approx(1.0)
    assert res["false_dispatches"] == 0
    assert res["clean_site_false_alarm_rate"] == pytest.approx(0.0)
    assert res["dispatch_precision"] == pytest.approx(1.0)
    assert res["net_operational_value_usd"] == pytest.approx(30000.0)

    # At threshold=0.35 -> clean_fp triggers a false dispatch (-$2,500)
    res_low = evaluate_triage_operating_point(samples, prob_threshold=0.35, min_plume_pixels=15, costs=costs)
    assert res_low["false_dispatches"] == 1
    assert res_low["clean_site_false_alarm_rate"] == pytest.approx(0.5)
    assert res_low["net_operational_value_usd"] == pytest.approx(27500.0)


def test_sweep_and_dispatch_queue_ordering() -> None:
    samples = _mock_samples()
    curve = sweep_triage_curve(samples, thresholds=(0.35, 0.50, 0.80), min_plume_pixels=15)
    assert len(curve) == 3

    queue = build_dispatch_queue(samples, prob_threshold=0.50, min_plume_pixels=15)
    assert queue.iloc[0]["sample_id"] == "s_strong"
    assert queue.iloc[0]["priority_tier"] == "CRITICAL"
    assert queue.iloc[1]["sample_id"] == "s_weak"
    assert queue.iloc[1]["priority_tier"] == "ELEVATED"
    assert queue.iloc[-1]["priority_tier"] == "CLEAR"

"""Feasibility gates for Cross-Sensor Transfer (CSAN) and Emission Quantification (IME/CSF).

Per Playbook Nov 2-5 rules:
- Never fabricate cross-sensor or quantification metrics when required inputs
  (harmonized secondary sensor data, aligned wind speed U_eff, or verified
  emission-rate ground truth + units) are unavailable.
- Check prerequisites programmatically against verified manifests and emit a
  structured GO / NO-GO decision report.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class FeasibilityGateResult:
    stream: str
    decision: str  # "GO" or "NO-GO"
    checks: dict[str, bool]
    blocking_reasons: list[str]
    scoped_fallback: str


def evaluate_quantification_feasibility(manifest_path: Path) -> FeasibilityGateResult:
    """Verify whether IME/CSF or DL emission quantification prerequisites are satisfied."""
    checks = {
        "manifest_exists": manifest_path.is_file(),
        "verified_qplume_present": False,
        "verified_wind_speed_present": False,
        "verified_units_and_crs_present": False,
    }
    reasons: list[str] = []

    if manifest_path.is_file():
        df = pd.read_csv(manifest_path)
        if "qplume" in df.columns and df["qplume"].notna().any():
            checks["verified_qplume_present"] = True
        else:
            reasons.append("No verified emission-rate target column (`qplume`) populated in manifest.")

        wind_cols = [c for c in ("wind_u", "wind_v", "wind_speed_ms", "u10", "v10") if c in df.columns]
        if wind_cols and df[wind_cols].notna().all(axis=1).any():
            checks["verified_wind_speed_present"] = True
        else:
            reasons.append(
                "STARCOP scenes do not bundle aligned ERA5 10m wind vectors (u, v); "
                "IME/CSF flux Q = (U_eff / L) * IME cannot be computed without verified U_eff."
            )

        if "crs" in df.columns and (df["crs"].astype(str) != "unknown").any():
            checks["verified_units_and_crs_present"] = True
        else:
            reasons.append("Geospatial CRS / pixel area scaling not verified across scenes.")
    else:
        reasons.append(f"Manifest not found at {manifest_path}.")

    decision = "GO" if all(checks.values()) else "NO-GO"
    return FeasibilityGateResult(
        stream="Emission Rate Quantification (IME / CSF / PI-ERR)",
        decision=decision,
        checks=checks,
        blocking_reasons=reasons,
        scoped_fallback=(
            "Keep MAE, RMSE, MAPE, and Pearson R disabled in Phase 1/2 code; "
            "publish the IME/CSF prerequisite checklist and documented wind-alignment "
            "limitation rather than emitting unverified flux numbers."
        ),
    )


def evaluate_cross_sensor_feasibility(
    manifest_path: Path,
    inventory_path: Path,
) -> FeasibilityGateResult:
    """Verify whether Cross-Sensor Transfer (CSAN) prerequisites are satisfied."""
    checks = {
        "primary_sensor_verified": False,
        "secondary_sensor_opened_and_indexed": False,
        "harmonization_protocol_verified": False,
    }
    reasons: list[str] = []

    if manifest_path.is_file():
        df = pd.read_csv(manifest_path)
        sensors = sorted(df["sensor"].dropna().unique().tolist()) if "sensor" in df.columns else []
        checks["primary_sensor_verified"] = len(sensors) >= 1
        checks["secondary_sensor_opened_and_indexed"] = len(sensors) >= 2
        if len(sensors) < 2:
            reasons.append(
                f"Only {len(sensors)} sensor(s) currently indexed in manifest ({sensors}); "
                "cross-sensor evaluation requires at least 2 opened sensors with aligned label schemas."
            )
    else:
        reasons.append(f"Manifest not found at {manifest_path}.")

    if inventory_path.is_file():
        inv = pd.read_csv(inventory_path)
        opened = inv[inv["sample_opened"].astype(str).str.lower() == "yes"]
        if len(opened) < 2:
            reasons.append(
                f"Dataset inventory shows only {len(opened)} opened dataset(s); "
                "secondary target datasets (e.g., MARS-EMIT, MARS-PRISMA, CH4Net) are not yet verified open."
            )

    if not checks["secondary_sensor_opened_and_indexed"]:
        reasons.append(
            "Cross-sensor spectral harmonization (AVIRIS-NG 5m hyperspectral -> Sentinel-2 20m / EMIT 60m) "
            "cannot be empirically validated until a secondary target dataset is opened."
        )

    decision = "GO" if all(checks.values()) else "NO-GO"
    return FeasibilityGateResult(
        stream="Cross-Sensor Generalization (CSAN)",
        decision=decision,
        checks=checks,
        blocking_reasons=reasons,
        scoped_fallback=(
            "Document the CSAN spectral-alignment and zero/few-shot protocol as a scoped Phase 3 design "
            "and report current results strictly within AVIRIS-NG (STARCOP) flight-grouped generalization."
        ),
    )


def run_feasibility_gates(
    manifest_path: Path = Path("manifests/manifest.csv"),
    inventory_path: Path = Path("manifests/dataset_inventory.csv"),
) -> dict[str, Any]:
    """Run both feasibility gates and return structured JSON-serializable output."""
    q_res = evaluate_quantification_feasibility(manifest_path)
    cs_res = evaluate_cross_sensor_feasibility(manifest_path, inventory_path)
    return {
        "quantification": asdict(q_res),
        "cross_sensor": asdict(cs_res),
    }


if __name__ == "__main__":
    print(json.dumps(run_feasibility_gates(), indent=2))

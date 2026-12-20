# Feasibility Gate: Cross-Sensor Generalization & Emission Quantification

**Generated per Playbook Nov 2–5 Gate Rules**
Programmatic verifier: `python -m src.physics.feasibility`

## 1. Emission Rate Quantification (IME / CSF / PI-ERR) — **NO-GO (Scoped Limitation)**

### Prerequisites Checked
1. **Verified plume mask & geospatial pixel scale (`CRS`):** Satisfied on STARCOP GeoTIFFs (`EPSG:32613`, ~5 m GSD).
2. **Verified source-rate ground truth (`qplume` with units in kg h⁻¹):** Present in Zenodo STARCOP CSV metadata for subsets containing `qplume`.
3. **Aligned 10 m wind speed (`U_eff`, m s⁻¹) and wind direction (`u, v`):** **BLOCKED.** STARCOP scene directories do not bundle ERA5 or local anemometer wind fields.

### Why Quantification Numbers Are Not Emitted
Both Integrated Mass Enhancement (`Q = (U_eff / L) * IME`) and Cross-Sectional Flux (`CSF`) scale linearly with effective wind speed `U_eff`, which already contributes 30–50% uncertainty even when aligned reanalysis data are present. Substituting an unverified constant wind speed would violate project research integrity rules by fabricating physical flux estimates.

### Required Next Steps to Unlock (Future Phase)
- Fetch spatiotemporally matched ERA5 10 m `(u10, v10)` vectors using each STARCOP scene's CRS centroid and ISO UTC timestamp (`parse_flight_id_and_time`), or verify access and units on **S2MetNet** (7,000 Sentinel-2 scenes with explicit 1–10 m s⁻¹ wind speed metadata).
- Unlock `compute_quantification_metrics` in `src/evaluation/metrics.py` with explicit unit assertions (`kg h^-1`) and uncertainty bounds.

---

## 2. Cross-Sensor Generalization (CSAN) — **NO-GO (Scoped Design)**

### Prerequisites Checked
1. **Primary sensor verified open & indexed:** Satisfied — AVIRIS-NG (`STARCOP`).
2. **Secondary sensor verified open & indexed with compatible labels:** **BLOCKED.** Candidate target datasets (`MARS-EMIT`, `MARS-PRISMA`, `MARS-EnMAP`, `CH4Net`, `MethaneSet`) have not yet been opened and schema-verified locally.
3. **Documented spectral & spatial harmonization protocol:** **BLOCKED** pending opened target sensor files.

### Scoped Cross-Sensor Transfer Protocol (Ready for Phase 3)
Once a secondary dataset (e.g., `MARS-EMIT` at 60 m or `CH4Net` Sentinel-2 at 20 m) is verified open:
1. Map sensor-specific CH₄ absorption windows (~1650 nm and ~2300 nm) + matched-filter enhancement into a shared normalized channel contract without leaking target-test statistics.
2. Freeze the AVIRIS-NG `CompactUNet` encoder, insert lightweight bottleneck adapter layers (CSAN), and evaluate zero-shot (`k = 0`) and few-shot (`k ∈ {16, 64}`) held-out target Dice/IoU on a target-flight/scene-grouped split.

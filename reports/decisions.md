# Project Decisions

Use this file for decisions affecting architecture, datasets, splits, models, and scope.

### 2026-10-12 — Lock STARCOP (AVIRIS-NG) as Primary Dataset & Scoped Zenodo Subset

- **Owner:** Team Leader / Data Lead
- **Decision:** Lock **STARCOP** (Zenodo `10.5281/zenodo.7863343`, `CC-BY-NC-4.0`) as the primary Phase 1/2 dataset using `STARCOP_test.zip` (~5.37 GB, ~342 real AVIRIS-NG scenes with `qplume` metadata) for local Apple M4 MPS development and benchmarking.
- **Alternatives considered:**
  - Full 60.8 GB Zenodo STARCOP corpus (exceeds fast turnaround storage/download budget for local iteration).
  - `STARCOP_mini` (~30 scenes; too small for statistically meaningful flight-grouped train/val/test splits and weak/strong stratification).
  - MARS-EMIT (not yet verified open with sample notebook).
- **Evidence or source:** Verified STARCOP GeoTIFF inspection in `notebooks/01_inspect_starcop.ipynb.ipynb` and Zenodo record `7863343` file inventory.
- **Consequence for code/data:** `src/data/reader_starcop.py` uses `rgb_mag1c` (4 channels: 640/550/460 nm TOA + `mag1c`) at `256x256`; `manifests/splits.csv` enforces zero `flight_id` overlap across `train`/`val`/`test`. All team-measured metrics must explicitly state they were measured on this scoped flight-grouped subset and must not be compared directly as apples-to-apples against full-corpus literature numbers.
- **Review date:** Phase 2 Evidence Review.

### 2026-10-12 — Select Weak-Plume Curriculum Learning (SW-CL) as Primary Advanced Experiment (NO-GO on Wind Conditioning for STARCOP)

- **Owner:** Methodology Lead / Team Leader
- **Decision:** Switch primary advanced experiment from FiLM Wind-Conditioned U-Net to **Weak-Plume Curriculum Learning (SW-CL)** (`configs/starcop_swcl.yaml`) paired with a single-component **No-Curriculum Ablation** (`configs/starcop_ablation_no_curriculum.yaml`).
- **Alternatives considered:** FiLM Wind-Conditioned U-Net / WC-TransUNet.
- **Evidence or source:** Verified inspection of STARCOP scene directories confirms ERA5 10 m wind vectors `(u, v)` are **not** bundled with STARCOP scenes (`wind = None`). Conversely, STARCOP provides binary masks, `mag1c` enhancement SNR, and `qplume` emission-rate metadata needed to build a verified weak-plume difficulty curriculum.
- **Consequence for code/data:** Baseline `CompactUNet`, `SW-CL`, and `Ablation (No Curriculum)` share the identical architecture (`base_channels=24`, 4 input channels), flight-grouped split, seeds (`42`, `123`), augmentations, epochs, and independent `sample_id` evaluator.
- **Review date:** Phase 2 Evidence Review.

### 2026-10-12 — Feasibility Gate NO-GO on Cross-Sensor Transfer & Emission Quantification

- **Owner:** Evaluation Lead / Data Lead
- **Decision:** Keep emission quantification metrics (MAE, RMSE, MAPE, Pearson R) disabled (`NotImplementedError`) and mark Cross-Sensor Transfer (CSAN) and IME/CSF Quantification as **NO-GO (scoped design + documented limitation)** unless aligned ERA5 wind and a verified secondary sensor dataset are added.
- **Alternatives considered:** Estimating flux with assumed constant wind speed (rejected per scientific integrity rule: would produce unverified numbers).
- **Evidence or source:** Programmatic check via `src/physics/feasibility.py` against `manifests/manifest.csv` and `manifests/dataset_inventory.csv`.
- **Consequence for code/data:** Documented in `reports/feasibility_cross_sensor_quantification.md`; zero fabricated flux or cross-sensor numbers in reports or dashboard.
- **Review date:** Before final presentation.

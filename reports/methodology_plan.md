# Methodology and Advanced Experiment Plan

**Owner:** Methodology Lead (Updated after real STARCOP schema verification)

## 1. Go / No-Go Data Verification Summary

| Candidate Advanced Method | Required Verified Inputs | Verified in STARCOP? | Decision |
| :--- | :--- | :--- | :--- |
| **Weak-Plume Curriculum Learning (SW-CL)** | `[C, H, W]` image, `[1, H, W]` binary mask, verified `qplume` / plume-strength metadata | **YES** (`mag1c.tif`, 8 TOA bands, `labelbinary.tif`, `qplume` / area-SNR metadata) | **GO (Primary)** |
| **FiLM Wind-Conditioned U-Net / WC-TransUNet** | Spatially & temporally aligned ERA5 10 m wind vectors `(u, v)` per scene | **NO** (not bundled in STARCOP scene folders; `wind = None`) | **NO-GO (Deferred until ERA5 / MARS-EMIT verified)** |
| **Cross-Sensor Adapter Network (CSAN)** | ≥2 opened sensors + documented spectral harmonization protocol | **NO** (only AVIRIS-NG STARCOP verified open) | **NO-GO (Scoped Design)** |
| **Physics-Informed Emission Regression (PI-ERR)** | Verified emission-rate targets + aligned wind speed `U_eff` + units | **NO** (wind speed missing) | **NO-GO (Scoped Design)** |

## 2. Controlled Experimental Matrix (Identical Split, Seeds & Evaluator)

All models below run on the exact same frozen flight-grouped STARCOP split (`manifests/splits.csv`), same resolution (`256x256`), same seeds (`42`, `123`), and same independent `sample_id`-joined evaluator (`src/evaluation/evaluator.py`):

| Experiment Group | Config File | Architecture | Loss Function | Sampling Strategy | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline 0** | `configs/starcop_threshold_baseline.yaml` | `mag1c` threshold (tuned strictly on `val`) | n/a | n/a | Non-DL matched-filter physical baseline |
| **Baseline 1** | `configs/starcop_unet_baseline.yaml` | `CompactUNet` (`in=4`, `base=24`) | `BCEDiceLoss` (`pos_weight=5.0`) | Uniform random shuffle | Standard deep-learning baseline |
| **Proposed (SW-CL)** | `configs/starcop_swcl.yaml` | `CompactUNet` (`in=4`, `base=24`) | `FocalDiceLoss` (`gamma=2.0`, `weak_loss_weight=1.5`) | **Two-phase progressive curriculum** (`Phase 1` strong+bg warmup → `Phase 2` difficulty-gated weak-plume ramp) | Tests whether emission-aware curriculum improves weak-plume segmentation without harming strong-plume or FPR |
| **Ablation (No Curriculum)** | `configs/starcop_ablation_no_curriculum.yaml` | `CompactUNet` (`in=4`, `base=24`) | `FocalDiceLoss` (`gamma=2.0`, `weak_loss_weight=1.5`) | Static weighted sampling from Epoch 1 (no progressive gating) | Single-component ablation isolating the effect of the progressive curriculum schedule vs. Focal-Dice + static reweighting |

## 3. Claim Separation (Scientific Integrity)

- **Literature-supported facts:** Curriculum learning can improve convergence on imbalanced tasks (Bengio et al., 2009); HyperSTARCOP uses AVIRIS-NG RGB + `mag1c` inputs on STARCOP (Růžička et al., 2023).
- **Hypothesis under test:** Progressive difficulty scheduling (strong warmup followed by difficulty-gated weak-plume ramp) improves held-out weak-plume micro-Dice/IoU compared with both standard U-Net training and static reweighting alone.
- **Measured evidence:** Reported exclusively in `reports/measured_results.md` after runs complete, traced to saved `results/<run_id>/` artifacts.

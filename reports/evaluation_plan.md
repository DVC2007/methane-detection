# Evaluation Plan and Metric Contract

**Owner:** Evaluation Lead

## 1. Primary Metric per Dataset & Split Policy

- **Primary Dataset:** STARCOP (AVIRIS-NG, scoped `STARCOP_test.zip` flight-grouped split).
- **Primary Segmentation Metric:** **Micro Dice (Pixel F1)** across the held-out `test` split, reported alongside **Micro IoU**, **Pixel Recall**, **Pixel Precision**, **False Positive Rate (FPR)**, and **Macro (per-sample) Dice/IoU**.
- **Stratified Reporting:** Results are automatically grouped by verified `plume_strength` (`strong`, `weak`, `no_plume`) in `eval_test/metrics.json`.
- **Threshold Policy:** Fixed probability threshold `0.5` for neural models (and strictly validation-tuned ppm·m threshold for the `mag1c` matched-filter baseline). Test metrics are **never** used for model selection or threshold tuning.
- **Join Policy:** Independent evaluator (`src/evaluation/evaluator.py`) reads saved `<sample_id>.npz` prediction files from disk and joins to ground truth strictly by `sample_id` (never by row order).

## 2. Classification Metrics (Scene-Level Plume Presence)

Computed from scene-level binary presence (`mask.any()`) and continuous `scene_score_max = prob_map.max()`:
- **Precision, Recall, F1-Score:** Evaluated at the operating threshold.
- **Balanced Accuracy, AUROC, AUPRC:** Computed **only** when continuous score arrays and both positive and negative classes are present; returned as `null` (`None`) otherwise.

## 3. Segmentation Metrics (Pixel-Level Plume Extent)

Implemented in `src/evaluation/metrics.py` and verified with exact hand-checked unit tests in `tests/test_metrics.py`:
- **IoU (Jaccard Index):** `TP / (TP + FP + FN)` (exact empty-mask match returns `1.0`).
- **Dice Coefficient (Pixel F1):** `2*TP / (2*TP + FP + FN)`.
- **Pixel Recall:** `TP / (TP + FN)`.
- **Pixel Precision:** `TP / (TP + FP)`.
- **False Positive Rate (FPR):** `FP / (FP + TN)`.

## 4. Quantification Metrics (Disabled by Feasibility Gate)

- **MAE, RMSE, MAPE, Pearson R** remain explicitly disabled (`compute_quantification_metrics` raises `NotImplementedError`) until verified emission-rate ground truth, units, and aligned wind speeds `U_eff` are confirmed.

## 5. Visualization & Error Analysis Deliverables

Generated non-interactively from saved run folders via `python -m src.evaluation.report_generator`:
- Model comparison bar chart (`reports/figures/model_comparison.png`)
- Scene-level ROC & Precision-Recall curves (`reports/figures/pr_roc_curves.png`)
- Training & validation trajectories (`reports/figures/training_curves.png`)
- TP (strong), TP (weak), FN (missed plume), and FP (background false alarm) visual contact sheet (`reports/figures/error_gallery.png`)
- Interactive local run inspector (`streamlit run app/streamlit_app.py`)

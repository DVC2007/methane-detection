# Member 4 Complete Guide — R Sanjeev Prasad (Evaluation, Triage & Demo Lead)

> **How to use this document:**
> 1. **For you (Sanjeev):** Follow Sections 1–6 step-by-step. You own the **final proof, industry money-saving angle, and live presentation demo** — making sure every number is bulletproof and visually unforgettable!
> 2. **For your GenAI assistant (ChatGPT, Claude, Gemini, Cursor, Copilot):** Always **paste Section 2 ("Master GenAI Context Prompt") FIRST** before asking for code, charts, or UI tweaks. This keeps every metric strictly truthful and traceable to real saved run IDs.

---

## 1. Your Role, Boundaries & Dependencies

- **Owner:** R Sanjeev Prasad (`Member 4 — Evaluation, Triage & Demo Lead`)
- **Why your role is critical:** You turn raw model outputs into **independent scientific evidence** (metrics, ROC/PR curves, TP/FP/FN galleries) AND **real-world industry impact** (our Operational Alert-Triage & Truck-Roll Cost-Avoidance Simulator in Streamlit!).
- **Files YOU Own (safe to edit on your branches):**
  - `src/evaluation/metrics.py`
  - `src/evaluation/evaluator.py`
  - `src/evaluation/operational_triage.py`
  - `src/evaluation/report_generator.py`
  - `src/physics/feasibility.py`
  - `app/streamlit_app.py`, `app/mock_results.json`
  - `tests/test_metrics.py`, `tests/test_operational_triage.py`
  - `reports/evaluation_plan.md`, `reports/measured_results.md`, `reports/feasibility_cross_sensor_quantification.md`, `reports/figures/`
- **Files You READ Only (do NOT edit without Team Leader approval):**
  - `src/data/*` (Madhav), `src/models/*` & `src/training/*` (Arnav/Vedant).
- **Dependencies:** Receive verified metadata from Madhav (who also co-reviews your units/feasibility notes) and saved `results/<run_id>/` prediction folders from Arnav and Vedant.
- **Your Reviewers:** Team Leader + Madhav (Member 1).

---

## 2. Copy-Paste Master GenAI Context Prompt (Paste This Into ChatGPT/Claude/Gemini/Cursor FIRST!)

```text
You are assisting R Sanjeev Prasad, Member 4 (Evaluation, Triage & Demo Lead) on a 5-person second-year student research team building a Satellite Methane Leak Detection ML pipeline (repo: `methane-detection`).

STRICT ROLE & MODULE BOUNDARIES:
- Sanjeev owns ONLY: `src/evaluation/*`, `src/physics/feasibility.py`, `app/*`, `tests/test_metrics.py`, `tests/test_operational_triage.py`, `reports/evaluation_plan.md`, `reports/measured_results.md`, `reports/feasibility_cross_sensor_quantification.md`, and `reports/figures/*`.
- Do NOT edit `src/data/*`, `src/models/*`, or `src/training/*` without Team Leader approval.
- Never work directly on `main`; always branch as `sanjeev/<task-name>`.

EVALUATION & SCIENTIFIC INTEGRITY CONTRACT:
- Independent evaluation (`src/evaluation/evaluator.py`): reads saved `<sample_id>.npz` files from `results/<run_id>/predictions_<split>/` and joins to ground truth strictly by `sample_id` (NEVER row order!).
- Primary segmentation metric: Micro Dice (Pixel F1), reported alongside Micro IoU, Pixel Recall, Pixel Precision, FPR, Macro Dice/IoU, and scene-level F1 / Balanced Accuracy / AUROC / AUPRC (AUROC/AUPRC MUST return `None` if only 1 class is present — never a fake `0.0`).
- Stratified reporting: automatically grouped by `plume_strength` (`strong`, `weak`, `no_plume`).
- Quantification metrics (`compute_quantification_metrics`): MUST stay disabled (`NotImplementedError`) until verified emission-rate targets + aligned wind speeds `U_eff` + units exist (`src/physics/feasibility.py`).
- Operational Alert-Triage (`src/evaluation/operational_triage.py`): translates saved probability maps into Strong/Weak Leak Capture Rate, Clean-Site False-Alarm Truck-Roll Rate, Dispatch Precision, Prioritized Dispatch Queue (`CRITICAL`/`ELEVATED`/`MONITOR`/`CLEAR`), and illustrative Net Operational Value ($). Always label dollar inputs as user-configurable operational assumptions (NOT sensor measurements!).
- Streamlit App (`app/streamlit_app.py`): must work in two modes: (1) real saved `results/<run_id>/` (reading lightweight `results/previews/<sample_id>.npz` so it works even after `data/raw/` is deleted!), and (2) fallback to `app/mock_results.json` on a fresh checkout with zero live-training dependency.

HOW TO HELP SANJEEV:
1. Explain every metric, plot, and triage formula in plain English before editing code.
2. Always verify metric code with exact hand-calculated tiny arrays in `pytest`.
3. Never invent measured metrics or mix literature baselines with team-measured results.
```

---

## 3. Zero-to-Ready Local Setup (First-Time Walkthrough)

**macOS / Linux:**
```bash
git checkout main
git pull origin main
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt -r requirements-app.txt
pytest -q
```

**Windows (PowerShell):**
```powershell
git checkout main
git pull origin main
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt -r requirements-app.txt
pytest -q
```

*(Note: `-r requirements-app.txt` installs `streamlit` so you can run the interactive dashboard locally!)*

---

## 4. Plain-English Walkthrough of Your Owned Files

1. **`src/evaluation/metrics.py`**
   - Computes exact pixel confusion counts (`TP`, `FP`, `FN`, `TN`) → `iou`, `dice`, `pixel_recall`, `pixel_precision`, `false_positive_rate` (handling empty-mask edge cases cleanly).
   - Computes scene-level classification metrics (`precision`, `recall`, `f1`, `balanced_accuracy`, `auroc`, `auprc` — returning `None` if a split only has one class).
   - Keeps `compute_quantification_metrics` intentionally raising `NotImplementedError` per our scientific feasibility gate.
2. **`src/evaluation/evaluator.py`**
   - Reads `predictions_index.csv` + `<sample_id>.npz`, joins strictly by `sample_id`, computes overall + `by_plume_strength` (`strong`, `weak`, `no_plume`) summaries, and writes `metrics.json` + `per_sample_metrics.csv`.
3. **`src/evaluation/operational_triage.py` (Industry Money-Saving Engine)**
   - Sweeps probability threshold & minimum plume pixel area (`min_plume_pixels`) across saved test predictions.
   - Measures **Strong Leaks Caught**, **Weak Leaks Caught Early**, **Unnecessary Truck Rolls (False Alarms)**, **Dispatch Precision**, and illustrative **Net Operational Value (\$)**, plus builds a ranked **Field Dispatch Queue** (`CRITICAL → CLEAR`).
4. **`src/evaluation/report_generator.py`**
   - One-command generator creating `reports/measured_results.md`, `model_comparison.png`, `pr_roc_curves.png`, `training_curves.png`, `operational_triage.png`, `error_gallery.png` (Green=TP, Red=FP, Blue=FN), AND lightweight `results/previews/<sample_id>.npz` so Streamlit still renders real satellite scenes even after the 11 GB raw data is deleted!
5. **`app/streamlit_app.py`**
   - Two-tab interactive web app: **Tab 1: Visual Scene Inspector** and **Tab 2: Operational Alert-Triage & Cost-Avoidance Simulator** (with live sliders + downloadable Dispatch Queue CSV!).
6. **`src/physics/feasibility.py`**
   - Programmatically inspects `manifests/manifest.csv` and `manifests/dataset_inventory.csv` and emits structured `GO / NO-GO` decisions for Cross-Sensor Transfer (CSAN) and Emission Quantification (IME/CSF).

---

## 5. Step-by-Step Task Roadmap

### Task 1 (Day 1 — Easy Starter PR, ~30 min): "Accuracy Trap" Unit Test & Streamlit Mock Check
- **Branch:**
  ```bash
  git checkout main && git pull origin main
  git checkout -b sanjeev/task1-eval-and-demo-check
  ```
- **What to do:**
  1. Run your existing test suites:
     ```bash
     pytest -q tests/test_metrics.py tests/test_operational_triage.py
     ```
  2. Add 1 hand-checked unit test `test_accuracy_trap_on_rare_plume()` to `tests/test_metrics.py`:
     - Build a `10×10` ground-truth mask with just **1 positive plume pixel** (`gt[5, 5] = 1`) and an **all-zeros prediction** (`pred = np.zeros((10, 10))`).
     - Assert `tp == 0`, `fn == 1`, `tn == 99`, pixel accuracy `(tp + tn) / 100 == 0.99`, while `iou == 0.0` and `dice == 0.0`!
  3. Test the Streamlit app in mock mode (no raw data needed!):
     ```bash
     streamlit run app/streamlit_app.py
     ```
     Take 1 screenshot proving it opens cleanly in your browser (press `Ctrl+C` in terminal to stop it).
  4. Add a short note to `reports/daily_handover.md`.
- **Copy-Paste Prompt for Your GenAI (Task 1):**
  ```text
  Using the Master Context Prompt above, help me complete Task 4A:
  1. Look at my attached `tests/test_metrics.py`.
  2. Write a clean pytest function `test_accuracy_trap_on_rare_plume()` using a 10x10 mask with 1 positive pixel and an all-zeros prediction, verifying pixel accuracy is 0.99 while IoU and Dice are 0.0.
  3. Give me the exact `pytest` command to verify it passes.
  ```
- **Verify & Submit:**
  ```bash
  pytest -q
  git add tests/test_metrics.py reports/daily_handover.md
  git commit -m "test(eval): add hand-checked accuracy trap test and verify Streamlit mock UI"
  git push -u origin sanjeev/task1-eval-and-demo-check
  ```
  Open a Pull Request into `main` with your Streamlit mock screenshot attached.

---

### Task 2 (Day 6 — Core Deliverable, ~45 min): Generate Full Report, Charts, Error Gallery & Previews
- **Prerequisite:** Arnav's baseline runs (`01`–`03`) and Vedant's SW-CL + Ablation runs (`04`–`05`) are saved under `results/`.
- **Commands:**
  ```bash
  python -m src.evaluation.report_generator \
    --results-dir results \
    --manifest manifests/manifest.csv \
    --report-out reports/measured_results.md \
    --figures-dir reports/figures \
    --split test

  python -m src.physics.feasibility
  ```
- **What to inspect & verify:**
  1. Open `reports/measured_results.md` and confirm every row in Section 1 & 2 has a real `run_id`, `seed`, and `git_commit`, and Section 3 clearly separates Literature/Targets.
  2. Visually inspect all 5 generated PNG figures in `reports/figures/`:
     - `model_comparison.png`
     - `pr_roc_curves.png`
     - `training_curves.png`
     - `operational_triage.png`
     - `error_gallery.png`
  3. Verify lightweight previews were exported under `results/previews/`.

---

### Task 3 (Days 7–9 — Failure Forensics & Live Demo Polish, ~1 hr)
1. Launch `streamlit run app/streamlit_app.py` with the real saved runs.
2. Walk the team through **Tab 1 (Visual Scene Inspector)** on the 10 worst FP/FN test scenes to compile `reports/failure_taxonomy.md` (categorizing what fooled the AI: bright roofs, roads, terrain edges, ultra-faint plumes).
3. Test **Tab 2 (Operational Alert-Triage & Cost-Avoidance Simulator)**: drag the threshold & cost sliders, verify the Prioritized Field Dispatch Queue (`CRITICAL → CLEAR`), and test downloading the CSV!
4. Have Madhav co-review `reports/feasibility_cross_sensor_quantification.md` and units/assumptions.
5. Take 3 backup screenshots of the live Streamlit dashboard for Demo Day slides in case Wi-Fi/projector glitches occur!

---

## 6. Your 2-Minute Demo Day Script Outline
1. **Bulletproof Evaluation:** Explain independent `sample_id`-joined disk evaluation, Micro Dice/IoU, and why Accuracy lies on <1% plumes.
2. **Error Gallery & Failure Forensics:** Show `reports/figures/error_gallery.png` (Green=TP, Red=FP, Blue=FN) and share 2 real failure causes your team diagnosed by inspecting real satellite scenes.
3. **Live Industry Triage Demo (The Showstopper!):** Open `streamlit run app/streamlit_app.py` → Tab 2, drag the Alert Threshold slider live, show how operators trade off catching early weak leaks vs. avoiding \$2,500 false-alarm truck rolls, and show the ranked `CRITICAL → CLEAR` Field Dispatch Queue!
4. **Honest Limitations:** Close with the programmatic `NO-GO` feasibility check (`src/physics/feasibility.py`) explaining clearly what ERA5 wind + secondary sensors unlock in Phase 3.

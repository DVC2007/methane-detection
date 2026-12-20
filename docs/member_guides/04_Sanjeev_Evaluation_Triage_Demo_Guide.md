# Member 4 Complete Handbook — R Sanjeev Prasad (Evaluation, Triage & Demo Lead)

> **Start here, Sanjeev!**
> - **Part 1 (Pages 1–2)** explains *everything* you will be doing in plain, everyday English — zero intimidating jargon. Read this first so you understand why **your role is the bridge between classroom AI and a real-world, money-saving industry product!**
> - **Part 2** gives you every exact command, file explanation, Git step, task instruction, and **copy-paste GenAI prompt** (for ChatGPT, Claude, Gemini, Cursor, or Copilot) so you can crush every deliverable smoothly.

---

# PART 1: What You Actually Do in This Project (Plain-English Deep Dive)

## The Big Picture: You Are the Independent Judge, Investigator & Product Designer
Think about what happens at the end of most student AI projects: someone puts one vague number like *"96% accuracy!"* on a slide, nobody knows if the number is trustworthy, and nobody can tell how a real company would ever use it.

**Your job is to make sure our project is the exact opposite of that.** You wear three awesome hats:
1. **The Independent Judge:** You grade Arnav's and Vedant's models strictly from saved prediction files on disk — using fair, honest metrics that can't be tricked by empty background pixels.
2. **The Failure Investigator:** You build visual "report cards" (charts and side-by-side satellite error galleries) showing *exactly* where the AI nailed a big leak, nailed a faint leak, missed a leak, or got fooled by a shiny rooftop!
3. **The Industry Product Designer:** You turn raw AI probability maps into our team's **standout real-world showcase** — an interactive web dashboard (**Streamlit**) that helps oil & gas operators balance catching expensive leaks early against avoiding costly false-alarm field trips!

## Why Normal "Accuracy" Lies (and What Your Metrics Actually Measure)
Picture a `512×512` satellite photo containing 262,144 pixels. A real methane leak might cover only **1,500 pixels** — less than **0.6%** of the photo!

If a completely broken AI simply predicts *"no methane anywhere"* (all zeros), it gets **99.4% pixel accuracy** while missing 100% of real methane leaks! That is called the **Accuracy Trap**, and your very first starter task writes a tiny automated test proving it.

Instead, your grading code (`metrics.py` & `evaluator.py`) reports metrics that **cannot be tricked**:
- **IoU (Overlap Score):** Take the pixels where our predicted gas cloud overlaps the true gas cloud, and divide by the combined area of both clouds (`0.0` = total miss, `1.0` = exact trace).
- **Dice Score (Pixel F1 — our Primary Metric):** Balances two goals at once — catching real methane pixels AND not painting false alarms on clean ground.
- **Pixel Recall:** Out of all actual methane pixels, what % did we catch? (Especially important for faint weak leaks!)
- **False Positive Rate (FPR):** Out of all clean background pixels, what % did we wrongly flag as methane? Must stay super low!
- **Strong vs. Weak Breakdown:** Instead of hiding weak-plume mistakes inside one average, your evaluator automatically grades **Strong Leaks**, **Weak Leaks**, and **Clean No-Plume Sites** separately!

And notice one super-smart rule in your `evaluator.py`: it **never** grades predictions by assuming Row 1 matches Row 1. It joins every predicted `.npz` file to its ground truth strictly by **`sample_id`** — making silent ordering bugs impossible!

## Your Industry Showcase: Turning AI Into Real-World Dollar Savings
This is what will make judges and recruiters sit up and pay attention during your demo!

In the real oil, gas, and climate-monitoring industry (under laws like the **EU Methane Act** and **U.S. EPA Waste Emissions Charge** of \$900–\$1,500 per metric ton of methane):
- **Missing a leak (False Negative)** costs a company wasted sellable natural gas **plus** huge regulatory penalties — and a small weak leak left unfixed can turn into a giant super-emitter.
- **Triggering a false alarm (False Positive)** costs a company **\$1,500–\$5,000 per truck roll** to send a field technician with an optical gas-imaging camera out to a completely clean site because a shiny roof fooled the satellite detector!

Your **Operational Alert-Triage Engine** (`operational_triage.py`) + **Tab 2 of your Streamlit app** (`streamlit_app.py`) lets an operator slide two real-world knobs live on screen:
1. **Alert Confidence Threshold** (*"how sure must the AI be before we dispatch a crew?"*), and
2. **Minimum Plume Size in pixels** (*"ignore tiny 3-pixel noise specks!"*).

Instantly, your dashboard computes:
- **% of Strong Leaks Caught**, **% of Weak Leaks Caught Early**, **Unnecessary Truck Rolls**, **Dispatch Precision**, and an **Illustrative Net Operational Value (\$)** (clearly labelled as user-adjustable cost assumptions — never fake sensor measurements!), PLUS a ranked **Field Dispatch Queue** (`CRITICAL` → `ELEVATED` → `MONITOR` → `CLEAR`) that a crew supervisor can download as a CSV!

## Your Scientific Honesty Shield (Feasibility Gates)
Finally, you own `src/physics/feasibility.py` — a short automated audit script that checks our verified manifest and prints honest **NO-GO** gates for Emission Rate Quantification (`kg/h`, blocked because STARCOP has no wind speed) and Cross-Sensor Transfer (blocked until a 2nd satellite sensor is opened). **Madhav (Member 1)** co-reviews this with you so our final slides are 100% scientifically bulletproof.

## How Your Work Connects to Your Teammates
- **From Madhav (Member 1):** You read his verified `manifests/manifest.csv` and co-review geospatial units/limitations with him.
- **From Arnav (Member 2) & Vedant (Member 3):** Their training runs automatically save predictions under `results/<run_id>/`. Your `report_generator.py` reads ALL their runs at once, exports lightweight preview images (`results/previews/` so Streamlit works even after we delete the 11 GB raw dataset!), and builds every slide-ready chart and table!

---

# PART 2: Exact Execution Manual, Commands & GenAI Guide

## 1. Your Strict File Boundaries
- **Files YOU Own (safe to edit on your branches):**
  - `src/evaluation/metrics.py`, `src/evaluation/evaluator.py`, `src/evaluation/operational_triage.py`, `src/evaluation/report_generator.py`
  - `src/physics/feasibility.py`
  - `app/streamlit_app.py`, `app/mock_results.json`
  - `tests/test_metrics.py`, `tests/test_operational_triage.py`
  - `reports/evaluation_plan.md`, `reports/measured_results.md`, `reports/feasibility_cross_sensor_quantification.md`, `reports/figures/`
- **Files You READ Only (do NOT edit without Team Leader approval):**
  - `src/data/*` (Madhav), `src/models/*` & `src/training/*` (Arnav/Vedant).

---

## 2. Copy-Paste Master GenAI Context Prompt
Paste this block FIRST into **ChatGPT, Claude, Gemini, Cursor, or Copilot** whenever asking for help:

```text
You are assisting R Sanjeev Prasad, Member 4 (Evaluation, Triage & Demo Lead) on a 5-person second-year student research team building a Satellite Methane Leak Detection ML pipeline (repo: `methane-detection`).

STRICT ROLE & MODULE BOUNDARIES:
- Sanjeev owns ONLY: `src/evaluation/*`, `src/physics/feasibility.py`, `app/*`, `tests/test_metrics.py`, `tests/test_operational_triage.py`, `reports/evaluation_plan.md`, `reports/measured_results.md`, `reports/feasibility_cross_sensor_quantification.md`, and `reports/figures/*`.
- Do NOT edit `src/data/*`, `src/models/*`, or `src/training/*` without Team Leader approval.
- Never work directly on `main`; always branch as `sanjeev/<task-name>`.

EVALUATION & SCIENTIFIC INTEGRITY CONTRACT:
- Independent evaluation (`src/evaluation/evaluator.py`): reads saved `<sample_id>.npz` files from `results/<run_id>/predictions_<split>/` and joins to ground truth strictly by `sample_id` (NEVER row order!).
- Primary segmentation metric: Micro Dice (Pixel F1), reported alongside Micro IoU, Pixel Recall, Pixel Precision, FPR, Macro Dice/IoU, and scene-level F1 / Balanced Accuracy / AUROC / AUPRC (AUROC/AUPRC MUST return `None` when only 1 class exists — never a fake `0.0`).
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

*(Installing `-r requirements-app.txt` adds `streamlit` for your interactive web dashboard!)*

---

## 4. Plain-English Code Map of Your Files

- **`src/evaluation/metrics.py`**: Exact pixel confusion matrix (`TP`, `FP`, `FN`, `TN`) → IoU, Dice, Recall, Precision, FPR + scene-level classification metrics + disabled quantification stub.
- **`src/evaluation/evaluator.py`**: Joins saved `.npz` predictions to ground truth strictly by `sample_id` and writes `metrics.json` + `per_sample_metrics.csv`.
- **`src/evaluation/operational_triage.py`**: Threshold & min-area sweep, truck-roll cost scenario calculator, and prioritized Field Dispatch Queue (`CRITICAL → CLEAR`).
- **`src/evaluation/report_generator.py`**: Generates `reports/measured_results.md`, 5 presentation PNGs (`model_comparison.png`, `pr_roc_curves.png`, `training_curves.png`, `operational_triage.png`, `error_gallery.png`), and lightweight `results/previews/`.
- **`app/streamlit_app.py`**: Two-tab local interactive dashboard (Visual Scene Inspector + Operational Alert-Triage Simulator) with mock fallback (`app/mock_results.json`).
- **`src/physics/feasibility.py`**: Programmatic GO/NO-GO auditor for Cross-Sensor Transfer & Flux Quantification.

---

## 5. Step-by-Step Tasks & How to Execute Each One

### Task 1 (Day 1 — Easy Warmup PR, ~30 min): "Accuracy Trap" Unit Test & Streamlit Mock Check
**Goal:** Verify your metric & triage tests, prove the Accuracy Trap in code, and confirm the Streamlit dashboard launches cleanly on your laptop!

1. **Create your branch:**
   ```bash
   git checkout main && git pull origin main
   git checkout -b sanjeev/task1-eval-and-demo-check
   ```
2. **Run your test suites:**
   ```bash
   pytest -q tests/test_metrics.py tests/test_operational_triage.py
   ```
3. **Add 1 hand-checked unit test:** Add `test_accuracy_trap_on_rare_plume()` to `tests/test_metrics.py`:
   - Create a `10×10` ground-truth mask with just **1 positive pixel** (`gt[5, 5] = 1`) and an **all-zeros prediction** (`pred = np.zeros((10, 10), dtype=np.uint8)`).
   - Assert `tp == 0`, `fn == 1`, `tn == 99`, pixel accuracy `(tp + tn) / 100 == 0.99`, while `iou == 0.0` and `dice == 0.0`!
4. **Test Streamlit mock mode:**
   ```bash
   streamlit run app/streamlit_app.py
   ```
   Take 1 screenshot showing the mock viewer rendered cleanly in your browser (press `Ctrl+C` in terminal to stop it).
5. **Log your work:** Add a brief entry to `reports/daily_handover.md`.
6. **Copy-Paste Prompt for Your GenAI (Task 1):**
   ```text
   Using the Master Context Prompt above, help me complete Task 1:
   1. Look at my attached `tests/test_metrics.py`.
   2. Write a clean pytest function `test_accuracy_trap_on_rare_plume()` using a 10x10 mask with 1 positive pixel and an all-zeros prediction, verifying pixel accuracy is 0.99 while IoU and Dice are 0.0.
   3. Give me the exact `pytest` command to verify it passes.
   ```
7. **Verify & open PR:**
   ```bash
   pytest -q
   git add tests/test_metrics.py reports/daily_handover.md
   git commit -m "test(eval): add hand-checked accuracy trap test and verify Streamlit mock UI"
   git push -u origin sanjeev/task1-eval-and-demo-check
   ```
   Open a Pull Request into `main` on GitHub and attach your Streamlit mock screenshot!

---

### Task 2 (Day 6 — Core Deliverable, ~45 min): Generate Measured Report, Charts, Error Gallery & Previews
**Prerequisite:** Arnav's baseline runs (`01`–`03`) and Vedant's SW-CL + Ablation runs (`04`–`05`) are saved under `results/`.

```bash
python -m src.evaluation.report_generator \
  --results-dir results \
  --manifest manifests/manifest.csv \
  --report-out reports/measured_results.md \
  --figures-dir reports/figures \
  --split test

python -m src.physics.feasibility
```
**What to verify:**
1. Open `reports/measured_results.md` — confirm every row has a real `run_id`, `seed`, and `git_commit`, and that Section 3 keeps literature values & targets strictly separate.
2. Open all 5 PNGs in `reports/figures/` (`model_comparison.png`, `pr_roc_curves.png`, `training_curves.png`, `operational_triage.png`, `error_gallery.png`) and confirm every axis, title, and legend is crisp and readable.
3. Confirm lightweight previews exist in `results/previews/`.

---

### Task 3 (Days 7–9 — Failure Forensics & Live Demo Rehearsal, ~1 hr)
1. Launch `streamlit run app/streamlit_app.py` with the real runs.
2. Lead the team's 20-minute **Failure-Mode Forensics** review on the 10 worst FP/FN scenes and compile `reports/failure_taxonomy.md` (grouping failures into categories like *Bright Metallic Rooftops*, *Highways/Edges*, *Ultra-Faint Low-SNR Plumes*).
3. Rehearse **Tab 2 (Operational Alert-Triage & Cost-Avoidance Simulator)** — drag the threshold slider, explain how minimizing false-alarm truck rolls saves real operational budget, export a sample Dispatch Queue CSV, and save 3 backup screenshots for Demo Day slides!
4. Have **Madhav** co-review `reports/feasibility_cross_sensor_quantification.md` and units/limitations.

---

## 6. Your 2-Minute Demo Day Script & Judge Q&A Prep
- **Your 4 slide bullets:** (1) Independent `sample_id`-joined evaluation & why Accuracy lies on <1% plumes; (2) Real error gallery (`Green=TP, Red=FP, Blue=FN`) + our human-inspected Failure-Mode Taxonomy; (3) **Live Streamlit Tab-2 Demo** — dragging the alert threshold slider to balance early weak-leak capture vs. \$2,500 truck rolls and showing the `CRITICAL → CLEAR` Field Dispatch Queue; (4) Honest programmatic `NO-GO` feasibility gate for wind/flux!
- **Likely judge question:** *"Are those dollar savings in your dashboard real audited revenue?"*
  - **Your answer:** *"No — and we label that explicitly right on screen! The detection and false-alarm rates are 100% team-measured on our held-out STARCOP test split, while the dollar inputs are transparent, operator-configurable scenario parameters (like typical OGI truck-roll costs and EPA/EU penalty ranges) so an energy company can plug in their own exact site costs."*

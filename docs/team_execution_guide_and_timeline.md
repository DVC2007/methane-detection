# Methane Detection ML — Team Execution Guide, Timeline & Easy Starter Tasks

**Team Roster & Locked Roles**
- **Team Leader (Coordinator):** Integration, PR reviews, milestone gates, decision log (`reports/decisions.md`), final narrative.
- **Member 1 — Madhav Mishra (Data & Geospatial Lead):** STARCOP GeoTIFF reader, manifest, leak-free flight splits, QC overlays, `data/README.md`.
- **Member 2 — Arnav (Baseline Model & Training Lead):** `mag1c` threshold baseline, `CompactUNet`, 4-scene overfit test, 2-seed training, checkpoints.
- **Member 3 — Vedant (Methodology & Robustness Lead):** Weak-Plume Curriculum Learning (`SW-CL`), `FocalDiceLoss`, single-variable ablation, false-positive analysis.
- **Member 4 — R Sanjeev Prasad (Evaluation, Triage & Demo Lead):** Exact metrics, independent `sample_id` evaluator, PR/ROC curves, error gallery, operational truck-roll triage, Streamlit dashboard.

---

## Ground Rules (Every Task, Every Teammate)

1. **Never edit `main` directly.** Always branch off `main` (e.g., `madhav/task1-data-card`, `arnav/task1-overfit-check`).
2. **One small PR = one clear change.** Keep PRs under ~150 lines whenever possible so reviews take 5 minutes.
3. **Always run `pytest -q` before pushing.** Every PR must pass automated tests.
4. **Never commit raw datasets (`data/raw/`), model checkpoints (`*.pt`), or large results (`results/`).**
5. **Scientific honesty:** Never tune on `test`; never mix literature baselines, targets, and team-measured numbers; every reported score must cite its `run_id`, `seed`, and `git_commit`.

---

## Master 10-Day Timeline (Sequenced to Avoid Blockers)

| Day | Phase | Active Owners | Main Objective | Concrete Deliverable / Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Day 1** | Warmup (Easy PRs) | **All 4 Members** | Zero-risk starter PRs (setup, inspection, small tests/docs) | 4 small PRs merged; everyone comfortable with Git + `pytest -q` |
| **Day 2** | Data Lock | **Madhav (M1)** + Leader | Unpack STARCOP, build manifest & flight-grouped splits, inspect 10 QC overlays | `manifests/manifest.csv`, `manifests/splits.csv`, `reports/data_quality_report.md`, 0% flight leakage |
| **Day 3** | Baseline Sanity | **Arnav (M2)** + **Sanjeev (M4)** | Run `mag1c` threshold baseline + 4-scene overfit check; verify evaluator | `01_mag1c_threshold_s42` eval JSON + `00_overfit_sanity_check` proving loss drops near 0 |
| **Day 4** | Baseline Training | **Arnav (M2)** + **Madhav (M1)** | Train `mag1c`-only 1-ch U-Net + 4-ch `CompactUNet` baseline (seeds `42`, `123`) | Saved checkpoints & test predictions for `02_mag1c_only` and `03_unet_baseline` |
| **Day 5** | Curriculum & Ablation | **Vedant (M3)** + **Arnav (M2)** | Train SW-CL (`configs/starcop_swcl.yaml`) + No-Curriculum Ablation (seeds `42`, `123`) | Paired runs `04_swcl_curriculum` & `05_ablation_no_curriculum` on identical frozen split |
| **Day 6** | Eval & Triage Figures | **Sanjeev (M4)** + **Vedant (M3)** | Generate comparison tables, ROC/PR curves, error gallery, operational triage curves & previews | `reports/measured_results.md`, `reports/figures/*.png`, `results/previews/` |
| **Day 7** | Failure-Mode Forensics | **All 4 Members** | Launch Streamlit app; inspect top 10 FP/FN scenes & write Failure-Mode Taxonomy | `reports/failure_taxonomy.md` (human-verified diagnosis of rooftops, roads, faint plumes) |
| **Day 8** | Feasibility & Freeze | **Madhav (M1)** + **Sanjeev (M4)** + Leader | Run `python -m src.physics.feasibility`; finalize `reports/phase1_handover.md` & reproducibility report | All NO-GO limitations documented; clean `main` branch verified |
| **Day 9** | Clean-Clone Rehearsal | **All + Leader** | Clean checkout test (`pytest -q` + `streamlit run app/streamlit_app.py`) + slide deck | Slide deck + 2-min script per member + backup screenshots |
| **Day 10** | Final Presentation | **Whole Team** | Live demo walkthrough + Q&A | Presentation complete; raw 11 GB dataset safely deleted locally |

---

## Easy Starter Tasks (Days 1–2 — Assign Immediately!)

These starter tasks are intentionally **small, low-risk, and crystal clear (~30–45 min each)** so every teammate gets an early win before heavier training starts.

### Member 1 — Madhav Mishra (Data & Geospatial Lead)
- **Easy Starter Task 1A — Verify Data Policy & Inventory Hygiene (~30 min)**
  - **Branch:** `madhav/task1-data-audit`
  - **What to do:**
    1. Read `data/README.md` and `manifests/dataset_inventory.csv`.
    2. Verify that STARCOP's Zenodo DOI (`10.5281/zenodo.7863343`), dataset licence (`CC-BY-NC-4.0`), and verified band names (`TOA_AVIRIS_{460..2360}nm.tif`, `mag1c.tif`, `labelbinary.tif`) match `src/data/reader_starcop.py`.
    3. Add a short "Data Hygiene Checklist" section (5 bullets) at the bottom of `data/README.md` reminding teammates how to verify `NaN` counts, CRS, and mask values `{0, 1}`.
  - **Verify:** Run `pytest -q tests/test_data_reader.py` → all tests pass.
  - **Done looks like:** Clean PR opened into `main` with test screenshot and 3-line summary in `reports/daily_handover.md`.

- **Core Follow-Up Task 1B (Day 2) — Build Real STARCOP Manifest, Flight Splits & Visual QC (~45 min)**
  - **Command:**
    ```bash
    python -m src.data.build_manifest --data-root data/raw/STARCOP
    ```
  - **What to do:** Visually open all 10 PNGs in `reports/figures/qc_overlays/` and record Pass/Fail (do the yellow masks line up cleanly with bright `mag1c` plumes?) inside `reports/data_quality_report.md`. Confirm zero `flight_id` overlap across `train`/`val`/`test`.

---

### Member 2 — Arnav (Baseline Model & Training Lead)
- **Easy Starter Task 2A — Smoke Test & Checkpoint Reload Verification (~30 min)**
  - **Branch:** `arnav/task1-smoke-verify`
  - **What to do:**
    1. Run the toy smoke test: `python -m src.training.train_toy`
    2. Run checkpoint verification: `python -m src.training.check_checkpoint`
    3. Inspect `configs/starcop_unet_baseline.yaml` and add 1 tiny unit test in `tests/test_smoke.py` verifying that `configs/starcop_unet_baseline.yaml` loads cleanly and has `in_channels == 4` and `seed == 42`.
  - **Verify:** Run `pytest -q` → all tests pass.
  - **Done looks like:** PR opened with terminal output showing checkpoint reload + passing tests.

- **Core Follow-Up Task 2B (Days 3–4) — Run Baselines & Overfit Sanity Check (~1.5 hrs, mostly GPU wait)**
  - **Commands:**
    ```bash
    # 1. Physics matched-filter baseline (val-tuned)
    python -m src.models.threshold_baseline --config configs/starcop_threshold_baseline.yaml --run-id 01_mag1c_threshold_s42

    # 2. Deliberate 4-scene overfit sanity check
    python -m src.training.train_starcop --config configs/starcop_unet_baseline.yaml --overfit-subset 4 --epochs 30 --run-id 00_overfit_sanity_check

    # 3. Spectral context check (mag1c only) & 2-seed RGB+mag1c U-Net baselines
    python -m src.training.train_starcop --config configs/starcop_mag1c_only_unet.yaml --seed 42 --run-id 02_mag1c_only_unet_s42
    python -m src.training.train_starcop --config configs/starcop_unet_baseline.yaml --seed 42 --run-id 03_unet_baseline_s42
    python -m src.training.train_starcop --config configs/starcop_unet_baseline.yaml --seed 123 --run-id 03_unet_baseline_s123
    ```
  - **Done looks like:** Overfit check proves train Dice climbs > 0.85 on 4 scenes; saved `eval_test/metrics.json` for all baseline runs; short handover note with run IDs and runtimes.

---

### Member 3 — Vedant (Methodology & Robustness Lead)
- **Easy Starter Task 3A — Curriculum Schedule Dry-Run & Config Diff Audit (~30 min)**
  - **Branch:** `vedant/task1-curriculum-audit`
  - **What to do:**
    1. Compare `configs/starcop_swcl.yaml` vs. `configs/starcop_ablation_no_curriculum.yaml` side-by-side and confirm **only ONE flag differs** (`curriculum.enabled: true` vs. `false`) while architecture, learning rate, seeds, and `FocalDiceLoss` are 100% identical.
    2. Add 1 small test in `tests/test_models_and_curriculum.py` verifying that `starcop_swcl.yaml` and `starcop_ablation_no_curriculum.yaml` have identical `model`, `data`, and `loss` blocks and differ only on `curriculum.enabled`.
  - **Verify:** Run `pytest -q tests/test_models_and_curriculum.py` → all tests pass.
  - **Done looks like:** PR merged guaranteeing a 100% fair single-variable ablation before training even begins!

- **Core Follow-Up Task 3B (Days 5–6) — Run SW-CL & No-Curriculum Ablation (2 Seeds Each)**
  - **Commands:**
    ```bash
    python -m src.training.train_starcop --config configs/starcop_swcl.yaml --seed 42 --run-id 04_swcl_curriculum_s42
    python -m src.training.train_starcop --config configs/starcop_swcl.yaml --seed 123 --run-id 04_swcl_curriculum_s123
    python -m src.training.train_starcop --config configs/starcop_ablation_no_curriculum.yaml --seed 42 --run-id 05_ablation_no_curriculum_s42
    python -m src.training.train_starcop --config configs/starcop_ablation_no_curriculum.yaml --seed 123 --run-id 05_ablation_no_curriculum_s123
    ```
  - **Done looks like:** Compare Weak-Plume Dice, Strong-Plume Dice, and FPR across Baseline vs. SW-CL vs. Ablation and document the honest verdict (whether SW-CL won, tied, or lost!) in `reports/methodology_plan.md`.

---

### Member 4 — R Sanjeev Prasad (Evaluation, Triage & Demo Lead)
- **Easy Starter Task 4A — Hand-Checked Metric Edge Case & Streamlit Mock Preview (~30 min)**
  - **Branch:** `sanjeev/task1-eval-and-demo-check`
  - **What to do:**
    1. Run `pytest -q tests/test_metrics.py tests/test_operational_triage.py`.
    2. Add 1 small hand-calculated test in `tests/test_metrics.py` for an **all-zeros prediction** on a 10×10 patch with 1 plume pixel — asserting Accuracy = `0.99`, IoU = `0.0`, Dice = `0.0` (the "Accuracy Trap" proof!).
    3. Launch `streamlit run app/streamlit_app.py` in mock mode and take 1 screenshot proving the dashboard opens cleanly with zero training dependencies.
  - **Verify:** `pytest -q` passes + screenshot attached to PR.

- **Core Follow-Up Task 4B (Days 6–8) — Generate Final Report, Figures, Error Gallery & Feasibility Gate**
  - **Commands:**
    ```bash
    python -m src.evaluation.report_generator --results-dir results --manifest manifests/manifest.csv
    python -m src.physics.feasibility
    streamlit run app/streamlit_app.py
    ```
  - **What to do:** Verify every number in `reports/measured_results.md` traces to a real `run_id`, inspect `reports/figures/*.png`, and run the interactive Operational Alert-Triage simulator with Madhav co-reviewing units/limitations.

---

### Team Leader (You) — Daily 10-Minute Check-In Checklist
- **Before merging ANY PR:**
  1. Check `git diff` — did they stay inside their assigned files?
  2. Did `pytest -q` pass in GitHub Actions / locally?
  3. Are there zero raw data files, `.pt` checkpoints, or unverified metrics?
- **Milestone Lock Points:**
  - **End of Day 2:** Approve `manifests/splits.csv` & 10 QC overlays in `reports/decisions.md`.
  - **End of Day 4:** Approve Arnav's baseline run IDs so Vedant trains on the exact same frozen split.
  - **End of Day 7:** Lead a 20-minute team review inside Streamlit to write `reports/failure_taxonomy.md` (the #1 differentiator for judges!).
  - **End of Day 9:** Clean-clone rehearsal + assign each member their 2-minute presentation slide section.

---

## Presentation Division (10 Minutes Total — Everyone Speaks!)
1. **Team Leader (2 min):** Climate urgency (86× CO₂), EPA/EU Methane Act stakes, problem statement & why we enforced zero-leakage and honest NO-GO feasibility gates.
2. **Madhav (2 min):** STARCOP AVIRIS-NG data schema (`RGB + mag1c`), NaN/clipping normalization, flight-grouped splitting, and real QC overlays.
3. **Arnav (2 min):** Physics `mag1c` threshold baseline vs. `mag1c`-only vs. 4-ch `CompactUNet`, 4-scene overfit proof, and 2-seed reproducibility.
4. **Vedant (2 min):** Weak-Plume Curriculum Learning (`SW-CL`) vs. single-variable No-Curriculum Ablation — honest measured impact on faint leaks.
5. **Sanjeev (2 min):** Live Streamlit demo — Visual Scene Inspector + **Operational Alert-Triage & Truck-Roll Cost-Avoidance Simulator** + failure-mode taxonomy.

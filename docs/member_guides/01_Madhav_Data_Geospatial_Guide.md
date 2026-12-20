# Member 1 Complete Handbook — Madhav Mishra (Data & Geospatial Lead)

> **Start here, Madhav!**
> - **Part 1 (Pages 1–2)** explains *everything* you will be doing in plain, everyday English — zero scary jargon. Read this first so you genuinely understand why your role is the foundation of the whole project.
> - **Part 2** gives you every exact command, Git step, file explanation, task instruction, and **copy-paste GenAI prompt** (for ChatGPT, Claude, Gemini, Cursor, or Copilot) so you never get stuck.

---

# PART 1: What You Actually Do in This Project (Plain-English Deep Dive)

## The Big Picture: Why Your Role Matters More Than Almost Anything Else
Imagine our team is opening a restaurant and trying to win a cooking competition. Arnav and Vedant are the chefs building and improving the recipes (the AI models), and Sanjeev is the food critic and presentation designer (evaluation and demo app). **You are the Head Ingredient Inspector and Kitchen Librarian.**

If the ingredients coming into the kitchen are spoiled, mislabeled, missing half their pieces, or secretly copied from the judges' tasting menu, *it doesn't matter how brilliant the chefs are* — the whole dish fails, or worse, gets disqualified.

In Machine Learning, **bad data silently ruins everything.** Most student AI projects fail or produce fake, embarrassing results not because their neural network was bad, but because nobody carefully inspected the raw satellite files, cleaned broken pixels, checked if the labels actually lined up with the pictures, or prevented "exam cheating" (data leakage). **Your entire job is to make sure our team's data is 100% clean, verified, honest, and easy for everyone else to load.**

## What Are We Actually Looking At? (Without Heavy Jargon)
Methane gas leaks from oil pipelines, refineries, storage tanks, and landfills are completely invisible to a normal camera. If you take a regular photo from an airplane or satellite, you just see roads, grass, roofs, and desert.

To "see" methane, NASA flew a specialized camera (**AVIRIS-NG**) on an airplane over industrial areas. Instead of taking just a normal 3-color photo (Red, Green, Blue), that camera measured hundreds of narrow bands of invisible infrared light — because methane gas absorbs infrared light at very specific wavelengths. Scientists took those infrared measurements, ran a physics formula on them, and created a dataset called **STARCOP**.

Each "scene" (one square patch of ground) in STARCOP is actually a folder containing several separate image files:
1. **Normal color layers (Red, Green, Blue):** So the AI can see what is on the ground — highways, shiny metal rooftops, storage tanks, fields. Without these, the AI can't tell a real gas cloud apart from a shiny roof!
2. **The methane heat-map (`mag1c`):** A physics map showing where methane *might* be concentrated. Bright glowing clouds are often real leaks — *but* shiny rooftops, solar panels, and camera noise also light up brightly here.
3. **The human-verified answer key (`labelbinary`):** A black-and-white mask drawn by experts where white (`1`) means *"yes, there is a real methane leak on this exact pixel"* and black (`0`) means *"clean background."*
4. **A preview image (`label_rgba`):** Just a colored picture made for humans to look at. **Important rule:** we NEVER feed this preview picture into the AI model, because it has the answer painted onto it!

## What You Will Actually Be Doing Day-to-Day
Your work breaks down into **five clear, concrete responsibilities**:

### 1. Verifying What We Have (and What We Don't)
Before anyone writes an AI model, you double-check the facts about the dataset: where it came from (official Zenodo archive), what licence it uses (non-commercial research licence `CC-BY-NC-4.0`), what files actually exist inside each scene folder, and what is *missing*.

For example, our original research proposal talked about using **wind speed and wind direction** to help detect plumes and calculate how many kilograms of methane leak per hour. When we inspected real STARCOP folders, we discovered **wind files are NOT included inside STARCOP scenes.** Because you verify what's real instead of guessing, the whole team avoids wasting a week building code for wind data we don't have — and we honestly document that limitation for our professors!

### 2. Turning Messy Folders Into Clean, Uniform Stacks
Raw satellite files are messy:
- Some pixels have broken/missing numbers (called `NaN` — "Not a Number"). Just **one single `NaN` pixel** can crash an entire neural network training run! Your data loader automatically spots and cleans them to `0.0` and logs how many it fixed.
- Different layers have wildly different number scales (color light is between `0` and `1`, while the methane heat-map goes from `0` up to `2,000+`). Your code clips extreme spikes and brings every layer onto a clean `0.0` to `1.0` scale so the AI learns smoothly.
- Images are shrunk cleanly from `512×512` to `256×256` so Arnav and Vedant can train quickly on normal laptops — using smooth blending for the satellite photo, **but strictly sharp block-copying (nearest-neighbor) for the black-and-white answer mask** so `0`s and `1`s never turn into blurry decimals like `0.43`.

### 3. Building the "Master Inventory" and Preventing Exam Cheating (Zero Data Leakage!)
This is one of the coolest things you'll talk about in our final presentation.

Think of training an AI like preparing a student for a final exam:
- **Train (~65% of scenes):** Practice homework the AI studies from.
- **Validation (~15% of scenes):** Practice mock tests used to pick the best saved model.
- **Test (~20% of scenes):** The locked final exam the AI never sees until grading day.

Here's the trap almost every beginner falls into: an airplane takes **10–20 nearby photos during the same flight**. If you randomly shuffle all photos and put Tile #1 from Flight A in Homework (`train`) and Tile #2 from Flight A in the Final Exam (`test`), the AI sees almost the exact same desert, sunlight angle, and camera streaks — so it gets a fake high score by memorizing the background!

Your splitter (`build_manifest.py`) reads the **airplane flight ID** baked into every folder name (like `ang20190923t174142`) and forces **every single photo from the same flight to stay in the exact same pile.** It even runs an automatic check guaranteeing **0% overlap** between flights across Train, Val, and Test.

### 4. Doing the "Human Eyeball Check" (Visual Quality Control)
Code can run without errors and still have silly mistakes (like a mask flipped upside down or mismatched with the wrong photo). Your job includes generating **10 side-by-side check pictures** showing the normal color ground photo, the methane heat-map, and the yellow answer key laid on top — and **personally looking at all 10 with your own eyes** to sign off *"Pass / Fail."*

### 5. Protecting the Team From Dishonest Physics Claims (Your Co-Review Duty)
Later in the project, you pair up with **Sanjeev (Member 4)** to double-check units, map coordinates, and our **Feasibility Gate** — confirming we never publish fake emission rates (`kg/h`) or fake cross-sensor scores without real verified wind or second-satellite data.

## How Your Work Connects to Your Teammates
- **To Arnav (Member 2):** You hand him the locked `manifests/manifest.csv` and `manifests/splits.csv` plus the clean PyTorch loader (`StarcopSegmentationDataset`). He plugs them straight into his U-Net without worrying about file paths or broken pixels.
- **To Vedant (Member 3):** Your manifest calculates each scene's `plume_strength` (`strong`, `weak`, or `no_plume`) and `difficulty_score`. Vedant's "Easy-to-Hard" curriculum uses your exact column to decide which leaks to show early vs. late!
- **To Sanjeev (Member 4):** Your verified ground-truth labels, `sample_id`s, and strong/weak tags power all of Sanjeev's charts, error galleries, and live Streamlit demo!
- **To the Team Leader:** You report any missing files, broken scenes, or dataset risks immediately so scope stays realistic.

---

# PART 2: Exact Execution Manual, Commands & GenAI Guide

## 1. Your Strict File Boundaries
- **Files YOU Own (safe to edit on your branches):**
  - `data/README.md`
  - `manifests/dataset_inventory.csv`, `manifests/manifest.csv`, `manifests/splits.csv`
  - `src/data/schema.py`, `src/data/reader_starcop.py`, `src/data/build_manifest.py`
  - `tests/test_data_reader.py`
  - `reports/data_quality_report.md`, `reports/figures/qc_overlays/`
- **Files You READ Only (do NOT edit without Team Leader approval):**
  - `src/models/*` (Arnav), `src/training/*` (Arnav/Vedant), `src/evaluation/*` & `app/*` (Sanjeev).

---

## 2. Copy-Paste Master GenAI Context Prompt
Whenever you open **ChatGPT, Claude, Gemini, Cursor, or Copilot** to help with your tasks, **paste this exact block FIRST** before asking your question:

```text
You are assisting Madhav Mishra, Member 1 (Data & Geospatial Lead) on a 5-person second-year student research team building a Satellite Methane Leak Detection ML pipeline (repo: `methane-detection`).

STRICT ROLE & MODULE BOUNDARIES:
- Madhav owns ONLY: `data/README.md`, `manifests/*`, `src/data/schema.py`, `src/data/reader_starcop.py`, `src/data/build_manifest.py`, `tests/test_data_reader.py`, and `reports/data_quality_report.md`.
- Do NOT edit `src/models/*`, `src/training/*`, `src/evaluation/*`, or `app/*` unless explicitly approved by the Team Leader.
- Never work on `main`; always create a focused branch like `madhav/<task-name>`.
- Never commit raw satellite GeoTIFFs (`data/raw/`), `.pt` checkpoints, or `results/` to Git.

VERIFIED DATASET & CANONICAL CONTRACT (STARCOP AVIRIS-NG):
- Primary Dataset: STARCOP (Zenodo DOI 10.5281/zenodo.7863343; dataset licence CC-BY-NC-4.0; code GPL-3.0).
- Verified files per scene folder: 8 TOA bands (`TOA_AVIRIS_{460,550,640,2004,2109,2310,2350,2360}nm.tif`), `mag1c.tif` (ppm*m), `labelbinary.tif` (uint8 in {0, 1}), and `label_rgba.tif` (visualization ONLY — never model input).
- Wind vectors: ERA5 wind is NOT bundled inside STARCOP scenes (`wind = None` in `CanonicalSample`). Do NOT invent wind columns or assume wind files exist.
- Canonical Sample Contract (`src/data/schema.py`):
  - `image`: `np.ndarray`, `float32`, shape `[C, H, W]` (default preset `rgb_mag1c` = 4 channels: 640nm, 550nm, 460nm, `mag1c`), finite (NaN/Inf replaced with 0.0).
  - `mask`: `np.ndarray`, `uint8`, shape `[1, H, W]`, values strictly `{0, 1}`. Resizing MUST use nearest-neighbor (`mode="nearest"`), never bilinear.
  - `metadata`: dict with `sample_id`, `dataset_name`, `sensor`, `split`, `flight_id`, `scene_dir`, `crs`, `transform`, `acquisition_time`, `preprocess_version`, `channels`.
- Normalization (`starcop_v1`): TOA bands clipped `[0.0, 1.0]`; `mag1c` clipped `[0.0, 2000.0]` ppm*m and scaled to `[0.0, 1.0]`.
- Split Policy: Strictly flight-grouped by `flight_id` (`angYYYYMMDDtHHMMSS`) with programmatic assertion of ZERO flight overlap across `train`, `val`, and `test`.

HOW TO HELP MADHAV:
1. Explain every concept and assumption in plain English BEFORE writing code.
2. List the exact file(s) to edit, make small clean changes, and give exact verification commands (`pytest -q tests/test_data_reader.py`).
3. Never invent dataset paths, URLs, sample counts, or test outputs. Flag missing data or schema mismatches immediately.
```

---

## 3. Zero-to-Ready Local Setup (First-Time Walkthrough)

Run these commands once from inside the `methane-detection/` folder:

**macOS / Linux:**
```bash
git checkout main
git pull origin main
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pytest -q
```

**Windows (PowerShell):**
```powershell
git checkout main
git pull origin main
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
```

**What "Success" looks like:** `20 passed` in green at the bottom of your terminal.
- **If `rasterio` fails to install:** Check `python --version` — use Python 3.10 or 3.11 and make sure `pip install --upgrade pip` ran first.
- **If you see `No module named src`:** Make sure your terminal is inside the top-level `methane-detection/` directory and run scripts with `python -m ...` (never `python src/...`).

---

## 4. Plain-English Code Map of Your Files

- **`src/data/schema.py`**: Defines `CanonicalSample` and `validate()` — our strict quality gate checking shapes, dtypes, finite values, `{0, 1}` masks, and required metadata.
- **`src/data/reader_starcop.py`**: Reads real STARCOP `.tif` bands via `rasterio`, extracts `flight_id` + UTC timestamp, normalizes bands (`starcop_v1`), resizes cleanly (`bilinear` for image, `nearest` for mask), and exposes `StarcopSegmentationDataset` for PyTorch.
- **`src/data/build_manifest.py`**: Scans `data/raw/STARCOP`, joins official `qplume` emission rates if present, classifies `strong` / `weak` / `no_plume`, computes `difficulty_score`, assigns zero-leakage flight-grouped splits, generates `reports/data_quality_report.md`, and saves 10 visual QC overlays.
- **`tests/test_data_reader.py`**: Generates tiny 32×32 fake GeoTIFFs in a temporary folder (including an injected `NaN`!) so `pytest` tests your whole pipeline offline in ~2 seconds.

---

## 5. Step-by-Step Tasks & How to Execute Each One

### Task 1 (Day 1 — Easy Warmup PR, ~30 min): Data Policy Audit & Hygiene Checklist
**Goal:** Get comfortable with Git branches, verify our data documentation matches the real reader code, and merge your first clean PR!

1. **Create your branch:**
   ```bash
   git checkout main && git pull origin main
   git checkout -b madhav/task1-data-audit
   ```
2. **Read & compare:** Open `data/README.md`, `manifests/dataset_inventory.csv`, and `src/data/reader_starcop.py`. Check that the Zenodo DOI (`10.5281/zenodo.7863343`), licence (`CC-BY-NC-4.0`), channel names (`TOA_640nm`, `TOA_550nm`, `TOA_460nm`, `mag1c`), and clipping bounds (`[0, 1]` and `[0, 2000]`) match 100%.
3. **Make one small edit:** Add a clear **5-bullet "Data Hygiene Checklist"** at the bottom of `data/README.md` covering: (a) raw data stays in `data/raw/` (never committed), (b) NaN/Inf sanitization, (c) CRS verification, (d) binary `{0, 1}` mask check with nearest-neighbor resize, and (e) zero `flight_id` overlap across splits.
4. **Log your work:** Add a short dated entry to `reports/daily_handover.md` (and `reports/ai_usage.md` if you used GenAI).
5. **Copy-Paste Prompt for Your GenAI (if you want AI help on Task 1):**
   ```text
   Using the Master Context Prompt above, help me complete Task 1:
   1. Review my attached `data/README.md` and `src/data/reader_starcop.py` and confirm every band name, clipping range, and licence detail matches.
   2. Draft a crisp 5-bullet "Data Hygiene Checklist" to append to `data/README.md`.
   3. Give me the exact verification command to run before pushing.
   ```
6. **Verify & open PR:**
   ```bash
   pytest -q tests/test_data_reader.py
   git status
   git add data/README.md reports/daily_handover.md reports/ai_usage.md
   git commit -m "docs(data): verify STARCOP data card and add hygiene checklist"
   git push -u origin madhav/task1-data-audit
   ```
   Go to GitHub → click **Compare & pull request** → paste your `pytest` output in the PR description → request review from Team Leader.

---

### Task 2 (Day 2 — Core Role Deliverable, ~45–60 min): Build Real Manifest, Flight Splits & 10 Visual QC Checks
**Goal:** Index all real STARCOP scenes, lock leak-free flight splits, and personally inspect 10 visual overlays so Arnav & Vedant can start training.

1. **Create branch:** `git checkout main && git pull origin main && git checkout -b madhav/task2-manifest-and-qc`
2. **Run manifest & QC builder** (once Team Leader confirms `data/raw/STARCOP/` is unpacked locally):
   ```bash
   python -m src.data.build_manifest --data-root data/raw/STARCOP
   pytest -q tests/test_data_reader.py
   ```
3. **Inspect the numbers:** Open `reports/data_quality_report.md` and check:
   - Total indexed scenes & unique flights.
   - Pixel class balance (confirm plume pixels are ~0.5–2% of pixels).
   - Confirm `train`, `val`, and `test` each contain `strong`, `weak`, and `no_plume` scenes with **0 shared flights**.
4. **Eyeball check all 10 overlays:** Open every PNG in `reports/figures/qc_overlays/`. Confirm the yellow label mask aligns tightly with bright plumes in `mag1c`. Append a **"Manual Visual QC Sign-Off (10/10)"** table to `reports/data_quality_report.md`.
5. **Copy-Paste Prompt for Your GenAI (Task 2):**
   ```text
   I ran `python -m src.data.build_manifest --data-root data/raw/STARCOP`.
   Here is `reports/data_quality_report.md`: [PASTE HERE].
   1. Flag any red flags in NaN counts, skipped scenes, class balance, or split counts.
   2. Draft a clean "Manual Visual QC Sign-Off" table for the 10 overlay PNGs.
   3. Write a 4-line handover note for Arnav (Member 2) confirming the split is frozen and ready.
   ```
6. **Commit ONLY safe files (NEVER `data/raw/`!):**
   ```bash
   git status
   git add manifests/manifest.csv manifests/splits.csv reports/data_quality_report.md reports/figures/qc_overlays/ reports/daily_handover.md
   git commit -m "feat(data): build STARCOP manifest, zero-leakage flight splits, and visual QC sign-off"
   git push -u origin madhav/task2-manifest-and-qc
   ```

---

### Task 3 (Days 7–8 — Failure Forensics & Feasibility Co-Review, ~45 min)
1. Join the team inside `streamlit run app/streamlit_app.py` to examine the 10 worst False Positives & False Negatives and note any surface/data causes in `reports/failure_taxonomy.md`.
2. Run `python -m src.physics.feasibility`, verify it honestly outputs `NO-GO` for quantification & cross-sensor until wind/2nd-sensor data is verified, and co-review Sanjeev's `reports/feasibility_cross_sensor_quantification.md`.
3. Add your Member 1 block to `reports/phase1_handover.md`.

---

## 6. Your 2-Minute Demo Day Script & Judge Q&A Prep
- **Your 4 slide bullets:** (1) What AVIRIS-NG `RGB + mag1c` shows; (2) Cleaning NaNs, scaling `[0, 2000] → [0, 1]`, and nearest-neighbor mask resizing; (3) **Zero-leakage flight-grouped splitting** + 2 real QC overlay pictures; (4) Honest explanation of why STARCOP's missing ERA5 wind drove our scope choices.
- **Likely judge question:** *"Why not split randomly like standard Kaggle competitions?"*
  - **Your answer:** *"Because one airplane flight captures adjacent tiles over the exact same terrain and lighting. Random splitting leaks background context into the test set and fakes high accuracy. Grouping by `flight_id` guarantees our test scores measure real generalization to unseen flights."*

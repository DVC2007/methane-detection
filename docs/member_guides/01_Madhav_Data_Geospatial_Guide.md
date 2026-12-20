# Member 1 Complete Guide — Madhav Mishra (Data & Geospatial Lead)

> **How to use this document:**
> 1. **For you (Madhav):** Read Sections 1–6 step-by-step. Every terminal command, Git step, and concept is explained from scratch.
> 2. **For your GenAI assistant (ChatGPT, Claude, Gemini, Cursor, Copilot):** Whenever you ask an AI for help, **copy and paste Section 2 ("Master GenAI Context Prompt") FIRST**, then attach the relevant file and your terminal output. This prevents the AI from guessing wrong schemas, breaking other teammates' files, or violating our research rules.

---

## 1. Your Role, Boundaries & Dependencies

- **Owner:** Madhav Mishra (`Member 1 — Data & Geospatial Lead`)
- **Why your role is critical:** Every downstream module (Arnav's U-Net, Vedant's Curriculum Learning, and Sanjeev's Evaluator & Streamlit app) reads the exact canonical tensors, manifests, and flight-grouped splits that you own and verify.
- **Files YOU Own (safe to edit on your branches):**
  - `data/README.md`
  - `manifests/dataset_inventory.csv`, `manifests/manifest.csv`, `manifests/splits.csv`
  - `src/data/schema.py`
  - `src/data/reader_starcop.py`
  - `src/data/build_manifest.py`
  - `tests/test_data_reader.py`
  - `reports/data_quality_report.md`
  - `reports/figures/qc_overlays/`
- **Files You READ Only (do NOT edit without Team Leader approval):**
  - `src/models/*` (Arnav), `src/training/*` (Arnav/Vedant), `src/evaluation/*` & `app/*` (Sanjeev).
- **Your Secondary Duty (Co-Review):** Review Sanjeev's (Member 4) geospatial units, CRS notes, and physics feasibility limitations (`src/physics/feasibility.py`).
- **Your Reviewers:** Team Leader + Arnav (Member 2).

---

## 2. Copy-Paste Master GenAI Context Prompt (Paste This Into ChatGPT/Claude/Gemini/Cursor FIRST!)

```text
You are assisting Madhav Mishra, Member 1 (Data & Geospatial Lead) on a 5-person second-year student research team building a Satellite Methane Leak Detection ML pipeline (repo: `methane-detection`).

STRICT ROLE & MODULE BOUNDARIES:
- Madhav owns ONLY: `data/README.md`, `manifests/*`, `src/data/schema.py`, `src/data/reader_starcop.py`, `src/data/build_manifest.py`, `tests/test_data_reader.py`, and `reports/data_quality_report.md`.
- Do NOT edit `src/models/*`, `src/training/*`, `src/evaluation/*`, or `app/*` unless explicitly asked by the Team Leader.
- Never work on `main`; always create a branch like `madhav/<task-name>`.
- Never commit raw satellite GeoTIFFs (`data/raw/`), `.pt` checkpoints, or `results/` to Git.

VERIFIED DATASET & CANONICAL CONTRACT (STARCOP AVIRIS-NG):
- Primary Dataset: STARCOP (Zenodo DOI 10.5281/zenodo.7863343; dataset licence CC-BY-NC-4.0; code GPL-3.0).
- Verified files per scene folder: 8 TOA bands (`TOA_AVIRIS_{460,550,640,2004,2109,2310,2350,2360}nm.tif`), `mag1c.tif` (ppm*m), `labelbinary.tif` (uint8 in {0, 1}), and `label_rgba.tif` (visualization ONLY — never model input).
- Wind vectors: ERA5 wind is NOT bundled inside STARCOP scenes (`wind = None` in `CanonicalSample`). Do NOT invent wind columns or assume wind files exist.
- Canonical Sample Contract (`src/data/schema.py`):
  - `image`: `np.ndarray`, `float32`, shape `[C, H, W]` (default preset `rgb_mag1c` = 4 channels: 640nm, 550nm, 460nm, `mag1c`), all finite (NaN/Inf replaced with 0.0).
  - `mask`: `np.ndarray`, `uint8`, shape `[1, H, W]`, values strictly `{0, 1}`. Resizing MUST use nearest-neighbor (`mode="nearest"`), never bilinear.
  - `metadata`: dict with `sample_id`, `dataset_name`, `sensor`, `split`, `flight_id`, `scene_dir`, `crs`, `transform`, `acquisition_time`, `preprocess_version`, `channels`.
- Normalization (`starcop_v1`): TOA bands clipped `[0.0, 1.0]`; `mag1c` clipped `[0.0, 2000.0]` ppm*m and scaled to `[0.0, 1.0]`.
- Split Policy: Strictly flight-grouped by `flight_id` (`angYYYYMMDDtHHMMSS`) with programmatic assertion of ZERO flight overlap between `train`, `val`, and `test`.

HOW TO HELP MADHAV:
1. Explain every concept and assumption in plain English BEFORE writing code.
2. List the exact file(s) to edit, make small clean changes, and give exact verification commands (`pytest -q tests/test_data_reader.py`).
3. Never invent dataset paths, URLs, sample counts, or test outputs. Flag missing data or schema mismatches immediately.
```

---

## 3. Zero-to-Ready Local Setup (First-Time Walkthrough)

Run these commands once inside the repository root (`methane-detection/`):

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

**Expected result:** You should see `20 passed` (or all tests green).
- **Common Fix #1 (`rasterio` install error):** Make sure you are on Python 3.10 or 3.11 (`python --version`) and have upgraded `pip` first.
- **Common Fix #2 (`No module named src`):** Always run commands from the repository root (`methane-detection/`) using `python -m ...` (not `python src/...`).

---

## 4. Plain-English Walkthrough of Your Owned Files

1. **`src/data/schema.py` (`CanonicalSample`)**
   - Acts as the **data contract** between you and Arnav/Vedant.
   - `validate()` checks that `image` is `float32 [C, H, W]` with zero `NaN/Inf`, `mask` is `uint8 [1, H, W]` with values strictly `{0, 1}`, and all required metadata keys exist. If any GeoTIFF is broken, it fails loudly here instead of silently poisoning training.
2. **`src/data/reader_starcop.py`**
   - `parse_flight_id_and_time(scene_name)`: pulls `ang20190923t174142` and ISO timestamp from the folder name.
   - `normalize_channel(arr, channel)`: replaces `NaN/Inf` with `0.0`, clips `mag1c` to `[0, 2000]` ppm·m and scales to `[0, 1]`, clips TOA bands to `[0, 1]`.
   - `read_starcop_scene(...)`: opens the `.tif` files with `rasterio`, checks every band has the exact same `(H, W)`, resizes images with `bilinear` and masks with `nearest`, and returns a validated `CanonicalSample`.
   - `StarcopSegmentationDataset`: PyTorch `Dataset` that reads **only** versioned `manifests/manifest.csv` + `manifests/splits.csv` (never random ad-hoc folders!) and applies identical flips/90° rotations to image + mask when `augment=True`.
3. **`src/data/build_manifest.py`**
   - Scans `data/raw/STARCOP`, joins official `qplume` CSV values if present, classifies each scene as `strong` (`qplume >= 1000`), `weak` (`0 < qplume < 1000`), or `no_plume`, computes `difficulty_score` for Vedant's curriculum learning, groups flights strictly into `train`/`val`/`test` with zero flight leakage, writes `manifests/manifest.csv`, `manifests/splits.csv`, `reports/data_quality_report.md`, and saves 10 RGB + `mag1c` + mask visual QC PNGs!
4. **`tests/test_data_reader.py`**
   - Builds tiny 32×32 fake GeoTIFFs inside `tmp_path` (including an injected `NaN`!) so `pytest` verifies your entire reader and zero-leakage split logic offline in seconds without needing the 5.4 GB dataset.

---

## 5. Step-by-Step Task Roadmap

### Task 1 (Day 1 — Easy Starter PR, ~30 min): Data Policy Audit & Hygiene Checklist
- **Branch:**
  ```bash
  git checkout main && git pull origin main
  git checkout -b madhav/task1-data-audit
  ```
- **What to do:**
  1. Read `data/README.md`, `manifests/dataset_inventory.csv`, and `src/data/reader_starcop.py`.
  2. Confirm that the Zenodo DOI (`10.5281/zenodo.7863343`), dataset licence (`CC-BY-NC-4.0`), and 4 default input channels (`TOA_640nm`, `TOA_550nm`, `TOA_460nm`, `mag1c`) documented in `data/README.md` match the code in `src/data/reader_starcop.py`.
  3. Add a short **5-bullet "Data Hygiene Checklist"** at the bottom of `data/README.md` covering: (a) raw data stays in `data/raw/` (gitignored), (b) NaN/Inf sanitization, (c) CRS check, (d) binary mask `{0, 1}` verification, and (e) zero `flight_id` overlap across splits.
  4. Add 1 short entry in `reports/daily_handover.md` and `reports/ai_usage.md` (if you used AI).
- **Copy-Paste Prompt for Your GenAI (Task 1):**
  ```text
  Using the Master Context Prompt above, help me complete Task 1A:
  1. Review my attached `data/README.md` and `src/data/reader_starcop.py` and confirm all channel names, clipping ranges, and licence notes match.
  2. Draft a concise 5-bullet "Data Hygiene Checklist" to append to `data/README.md`.
  3. Tell me the exact `pytest` command to verify nothing broke.
  ```
- **Verify & Submit:**
  ```bash
  pytest -q tests/test_data_reader.py
  git status
  git add data/README.md reports/daily_handover.md reports/ai_usage.md
  git commit -m "docs(data): verify STARCOP data card and add hygiene checklist"
  git push -u origin madhav/task1-data-audit
  ```
  Open a Pull Request into `main` on GitHub and tag the Team Leader.

---

### Task 2 (Day 2 — Core Role Deliverable, ~45–60 min): Build Real Manifest, Flight Splits & Visual QC
- **Prerequisite:** Team Leader confirms `data/raw/STARCOP/` is unpacked locally (or shares the generated `manifests/manifest.csv`, `manifests/splits.csv`, and `reports/figures/qc_overlays/`).
- **Branch:** `madhav/task2-manifest-and-qc`
- **Commands:**
  ```bash
  python -m src.data.build_manifest --data-root data/raw/STARCOP
  pytest -q tests/test_data_reader.py
  ```
- **What you must verify with your own eyes (human verification!):**
  1. Open `reports/data_quality_report.md` and check:
     - Total indexed scenes and unique AVIRIS-NG flights.
     - Pixel class balance (confirm plume pixels are ~0.5–2% of total pixels).
     - Split table: `train`, `val`, and `test` each have `strong`, `weak`, and `no_plume` scenes, and **unique flights per split have zero overlap**.
  2. Open all **10 PNG images** in `reports/figures/qc_overlays/` and visually confirm:
     - Do the yellow ground-truth masks sit directly on top of bright `mag1c` plumes?
     - Are any scenes corrupt, blank, or shifted?
  3. Append a short **"Manual Visual QC Sign-Off (10/10 Overlays)"** table to `reports/data_quality_report.md` noting Pass/Fail for each overlay.
- **Copy-Paste Prompt for Your GenAI (Task 2):**
  ```text
  I just ran `python -m src.data.build_manifest --data-root data/raw/STARCOP`.
  Here is the contents of `reports/data_quality_report.md`: [PASTE HERE].
  1. Check if there are any red flags in class balance, NaN counts, skipped scenes, or split distribution.
  2. Draft a concise "Manual Visual QC Sign-Off" checklist table I can fill in after inspecting the 10 overlay PNGs.
  3. Confirm what I should hand over to Member 2 (Arnav) so he can lock the frozen split.
  ```
- **What to commit (and NEVER commit):**
  - **DO commit:** `manifests/manifest.csv`, `manifests/splits.csv`, `reports/data_quality_report.md`, and the small PNGs in `reports/figures/qc_overlays/`.
  - **NEVER commit:** anything inside `data/raw/`! Check `git status` before committing.

---

### Task 3 (Days 7–8 — Co-Review, Failure Forensics & Feasibility Sign-Off, ~45 min)
1. **Failure Forensics (with whole team):** Open the Streamlit viewer (`streamlit run app/streamlit_app.py`), look at the worst False Positives/False Negatives, and check whether any failures came from data issues (e.g., bright rooftop reflectors, edge clipping, or missing bands).
2. **Co-Review Sanjeev's Feasibility Gate:** Run:
   ```bash
   python -m src.physics.feasibility
   ```
   Verify that `quantification` and `cross_sensor` honestly report `"decision": "NO-GO"` (since ERA5 wind vectors and a secondary sensor are not yet verified in `manifests/manifest.csv`), and review `reports/feasibility_cross_sensor_quantification.md`.
3. **Final Handover:** Fill in your Member 1 section in `reports/phase1_handover.md`.

---

## 6. Your 2-Minute Demo Day Script Outline
When presenting your slice on Demo Day, cover these 4 punchy points:
1. **The Sensor & Schema:** Explain what AVIRIS-NG hyperspectral imagery gives us (`RGB` for ground context + `mag1c` methane enhancement in `ppm·m` + binary masks) and how we cleaned NaNs and normalized channels deterministically (`starcop_v1`).
2. **Preventing Data Leakage:** Show why random tile splits leak nearby terrain from the same flight line, and how our `flight_id`-grouped split guarantees **0% flight overlap**.
3. **Visual Proof:** Show 2–3 real overlays from `reports/figures/qc_overlays/` (1 strong plume, 1 faint weak plume).
4. **Honest Data Limits:** Briefly note why ERA5 wind is absent in STARCOP — motivating our pivot to Weak-Plume Curriculum Learning and our honest NO-GO on flux estimation.

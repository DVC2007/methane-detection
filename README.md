# Methane Leak Detection with Machine Learning

This repository contains our 5-person student research project for detecting methane plumes from hyperspectral satellite/airborne imagery (**STARCOP — AVIRIS-NG**) and turning pixel-level detections into actionable operational alert-triage decisions.

## Project goals

- Build a reproducible, leak-free (**flight-grouped**) STARCOP data pipeline (`src/data/`).
- Establish a non-DL physics baseline (`mag1c` matched-filter threshold) and a reproducible 2-seed `CompactUNet` baseline (`src/models/`, `src/training/`).
- Test **Weak-Plume Curriculum Learning (`SW-CL`)** against a single-variable **No-Curriculum Ablation** on the exact same split, seeds, and independent `sample_id`-joined evaluator (`src/evaluation/`).
- Translate saved predictions into an interactive **Operational Alert-Triage & Truck-Roll Cost-Avoidance Dashboard** (`app/streamlit_app.py`).
- Enforce strict scientific integrity: programmatic NO-GO feasibility gates (`src/physics/feasibility.py`) for unverified wind/flux or cross-sensor claims, and clear separation of literature benchmarks, targets, and team-measured results.

## Team guides & onboarding

- **Interactive ML Bootcamp (open offline in Chrome/Safari):** [docs/ml_learning_roadmap.html](docs/ml_learning_roadmap.html)
- **Master 10-Day Timeline & Leader Guide:** [docs/team_execution_guide_and_timeline.md](docs/team_execution_guide_and_timeline.md)
- **Individual Member Guides (with GenAI Context Prompts):**
  - Member 1 — Madhav Mishra (Data & Geospatial): [docs/member_guides/01_Madhav_Data_Geospatial_Guide.md](docs/member_guides/01_Madhav_Data_Geospatial_Guide.md)
  - Member 2 — Arnav (Baseline & Training): [docs/member_guides/02_Arnav_Baseline_Training_Guide.md](docs/member_guides/02_Arnav_Baseline_Training_Guide.md)
  - Member 3 — Vedant (Methodology & Ablation): [docs/member_guides/03_Vedant_Methodology_Ablation_Guide.md](docs/member_guides/03_Vedant_Methodology_Ablation_Guide.md)
  - Member 4 — R Sanjeev Prasad (Evaluation, Triage & Demo): [docs/member_guides/04_Sanjeev_Evaluation_Triage_Demo_Guide.md](docs/member_guides/04_Sanjeev_Evaluation_Triage_Demo_Guide.md)

## Team workflow

1. Never work directly on `main`.
2. Create a focused branch such as `madhav/task1-data-audit` or `arnav/task1-smoke-verify`.
3. Make small commits that explain one change.
4. Run `pytest -q` locally and confirm all tests pass.
5. Push the branch and open a pull request into `main` for review.

Full instructions are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Local setup

### 1. Create a Python environment (Python 3.10 or 3.11 recommended)

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

To also run the local Streamlit dashboard:

```bash
pip install -r requirements-app.txt
```

### 3. Run automated tests

From the repository root:

```bash
pytest -q
```

### 4. Run the toy training smoke test (CPU-only, no raw data needed)

```bash
python -m src.training.train_toy
python -m src.training.check_checkpoint
```

### 5. Run the Streamlit dashboard (works in mock mode without raw data)

```bash
streamlit run app/streamlit_app.py
```

### 6. Run the full STARCOP pipeline (once raw STARCOP data is placed under `data/raw/STARCOP/`)

See [data/README.md](data/README.md) for official Zenodo download steps, then run:

```bash
python -m scripts.run_all_experiments --data-root data/raw/STARCOP
```

## Repository map

- `data/` — local data policy & Zenodo acquisition notes (raw files gitignored).
- `manifests/` — dataset inventory, versioned sample manifest, and flight-grouped splits.
- `configs/` — YAML experiment configs (threshold, `mag1c`-only, U-Net baseline, SW-CL, ablation).
- `docs/` — interactive ML roadmap, team timeline, and individual member guides.
- `notebooks/` — dataset inspection and exploration.
- `src/` — implementation modules (`data/`, `models/`, `training/`, `evaluation/`, `physics/`, `utils/`).
- `app/` — Streamlit run inspector and operational alert-triage simulator.
- `scripts/` — resumable Zenodo downloader, leader checks, and end-to-end experiment runner.
- `results/` — local training-run artifacts (gitignored).
- `reports/` — handovers, methodology/evaluation plans, feasibility gates, and decisions.
- `tests/` — automated CPU-compatible unit and integration checks.

## Data and research integrity

Do not commit raw satellite data, credentials, API keys, model checkpoints (`*.pt`), or large generated files. Read [data/README.md](data/README.md) before adding data.

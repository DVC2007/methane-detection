# Member 2 Complete Guide — Arnav (Baseline Model & Training Lead)

> **How to use this document:**
> 1. **For you (Arnav):** Follow Sections 1–6 step-by-step. Every PyTorch concept, config flag, and command is laid out cleanly so you can run, debug, and verify every baseline with confidence.
> 2. **For your GenAI assistant (ChatGPT, Claude, Gemini, Cursor, Copilot):** Always **paste Section 2 ("Master GenAI Context Prompt") FIRST** before asking for code or debugging help. That keeps the AI locked to our exact data contract, configs, and reproducibility rules.

---

## 1. Your Role, Boundaries & Dependencies

- **Owner:** Arnav (`Member 2 — Baseline Model & Training Lead`)
- **Why your role is critical:** You build the **scientific yardstick** that everything else is judged against. Without a rock-solid physics threshold baseline, a verified 4-scene overfit proof, and a repeatable 2-seed `CompactUNet` baseline, nobody can prove whether our advanced method actually improved anything!
- **Files YOU Own (safe to edit on your branches):**
  - `src/models/threshold_baseline.py`
  - `src/models/unet.py` (`CompactUNet`, `BCEDiceLoss`)
  - `src/models/toy_segmentation.py`
  - `src/training/train_toy.py`, `src/training/check_checkpoint.py`
  - `src/training/train_starcop.py`, `src/training/infer_starcop.py`
  - `src/utils/reproducibility.py`, `src/utils/config.py`
  - `configs/base.yaml`, `configs/starcop_threshold_baseline.yaml`, `configs/starcop_mag1c_only_unet.yaml`, `configs/starcop_unet_baseline.yaml`
  - `tests/test_smoke.py`
- **Files You READ Only (do NOT edit without Team Leader approval):**
  - `src/data/*` (Madhav), `src/training/curriculum.py` & `configs/starcop_swcl.yaml` (Vedant), `src/evaluation/*` & `app/*` (Sanjeev).
- **Dependencies:** Consume Madhav's `manifests/manifest.csv` + `manifests/splits.csv`; hand off saved prediction folders (`results/<run_id>/`) to Vedant and Sanjeev.
- **Your Reviewers:** Team Leader + Sanjeev (Member 4).

---

## 2. Copy-Paste Master GenAI Context Prompt (Paste This Into ChatGPT/Claude/Gemini/Cursor FIRST!)

```text
You are assisting Arnav, Member 2 (Baseline Model & Training Lead) on a 5-person second-year student research team building a Satellite Methane Leak Detection ML pipeline (repo: `methane-detection`).

STRICT ROLE & MODULE BOUNDARIES:
- Arnav owns ONLY: `src/models/threshold_baseline.py`, `src/models/unet.py`, `src/models/toy_segmentation.py`, `src/training/train_toy.py`, `src/training/check_checkpoint.py`, `src/training/train_starcop.py`, `src/training/infer_starcop.py`, `src/utils/*`, baseline YAML configs (`configs/base.yaml`, `configs/starcop_threshold_baseline.yaml`, `configs/starcop_mag1c_only_unet.yaml`, `configs/starcop_unet_baseline.yaml`), and `tests/test_smoke.py`.
- Do NOT edit `src/data/*`, `src/training/curriculum.py`, `src/evaluation/*`, or `app/*` without Team Leader approval.
- Never work directly on `main`; always branch as `arnav/<task-name>`.
- Never commit `results/`, `*.pt` checkpoints, or raw satellite data to Git.

VERIFIED ARCHITECTURE & TRAINING CONTRACT:
- Input tensors from `StarcopSegmentationDataset`: `image` float32 `[B, C, H, W]` (`C=4` for `rgb_mag1c` or `C=1` for `mag1c_only`, `H=W=256`), `mask` float32 `[B, 1, 256, 256]` binary `{0, 1}`.
- Model (`CompactUNet` in `src/models/unet.py`): 4-stage U-Net (`base_channels=24`, `dropout=0.1`), output logits `[B, 1, H, W]` (no sigmoid inside `forward()`).
- Device selection (`src/utils/reproducibility.py`): `cuda` -> Apple Silicon `mps` -> `cpu` fallback. All unit tests in `pytest` MUST run fast on CPU.
- Run artifacts contract (`results/<run_id>/`): every run saves `config.yaml`, `seed.txt`, `checkpoint_best.pt` (selected strictly on `val` micro-Dice — NEVER `test`!), `training_history.csv`, `run_metadata.json`, `predictions_val/`, `predictions_test/`, `eval_val/metrics.json`, and `eval_test/metrics.json`.
- Scientific rules: NEVER tune hyperparameters or thresholds on `test`. NEVER report numbers that were not produced by reloading a saved checkpoint on disk (`infer_starcop.py`).

HOW TO HELP ARNAV:
1. Explain tensor shapes, loss behavior, and training concepts in plain English before proposing code.
2. Keep changes minimal, config-driven (YAML), and seeded.
3. Always provide exact verification commands (`pytest -q`, training CLI, or checkpoint reload check).
4. Never invent metrics, runtimes, or benchmark scores.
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

Check your compute device (CUDA / Apple MPS / CPU):
```bash
python -c "from src.utils.reproducibility import get_device; print('Active device:', get_device())"
```

---

## 4. Plain-English Walkthrough of Your Owned Files

1. **`src/models/threshold_baseline.py` (Baseline 0 — Non-DL Physics Rule)**
   - Loads raw `mag1c.tif` (`ppm·m`), tries candidate cutoffs `[150, 200, ..., 1100]` **strictly on the `val` split**, picks the threshold with the best validation micro-Dice, saves `checkpoint.json` + predictions on `val` and `test`, and evaluates via Sanjeev's `evaluate_saved_predictions`.
   - *Why it matters:* Shows exactly what a non-ML matched-filter cutoff achieves before deep learning!
2. **`src/models/unet.py` (`CompactUNet` & `BCEDiceLoss`)**
   - 4-level Encoder (`24 → 48 → 96 → 192` channels) + 3 transposed-conv Decoder stages with skip connections + `1×1` output head returning raw **logits** `[B, 1, 256, 256]`.
   - `BCEDiceLoss` combines weighted binary cross-entropy (`pos_weight=5.0`) + Soft Dice loss so the network doesn't cheat by predicting all zeros on <1% methane pixels.
3. **`src/training/train_starcop.py`**
   - Reads any YAML config, sets fixed seeds (`set_seed`), runs `AdamW` + `CosineAnnealingLR` + gradient clipping (`max_norm=2.0`), saves `checkpoint_best.pt` strictly on best `val` micro-Dice, logs `training_history.csv` + `run_metadata.json`, and automatically runs `infer_starcop.py` to grade the reloaded checkpoint on `val` and `test`.
   - Supports `--overfit-subset 4` for the mandatory Playbook overfit sanity test!
4. **`src/training/infer_starcop.py`**
   - Proves reproducibility: instantiates a fresh `CompactUNet`, loads `checkpoint_best.pt` from disk with `model.eval()` and `torch.no_grad()`, saves per-scene `.npz` predictions, and invokes the independent `sample_id` evaluator.

---

## 5. Step-by-Step Task Roadmap

### Task 1 (Day 1 — Easy Starter PR, ~30 min): Smoke Test, Checkpoint Reload & Config Unit Test
- **Branch:**
  ```bash
  git checkout main && git pull origin main
  git checkout -b arnav/task1-smoke-verify
  ```
- **What to do:**
  1. Run the CPU synthetic smoke test and verify checkpoint reload:
     ```bash
     python -m src.training.train_toy
     python -m src.training.check_checkpoint
     ```
  2. Open `configs/starcop_unet_baseline.yaml` and verify its keys (`dataset_name`, `channels`, `in_channels`, `epochs`, `seed`, `loss`).
  3. Add 1 tiny unit test function `test_starcop_baseline_config_is_valid()` to `tests/test_smoke.py` checking that `configs/starcop_unet_baseline.yaml` loads cleanly with `in_channels == 4`, `seed == 42`, and `loss.name == "bce_dice"`.
  4. Record your verification output in `reports/daily_handover.md`.
- **Copy-Paste Prompt for Your GenAI (Task 1):**
  ```text
  Using the Master Context Prompt above, help me complete Task 2A:
  1. Look at my attached `tests/test_smoke.py` and `configs/starcop_unet_baseline.yaml`.
  2. Write a clean 10-line pytest function `test_starcop_baseline_config_is_valid()` to append to `tests/test_smoke.py`.
  3. Give me the exact `pytest -q` command to verify it passes.
  ```
- **Verify & Submit:**
  ```bash
  pytest -q
  git add tests/test_smoke.py reports/daily_handover.md
  git commit -m "test(baseline): verify STARCOP baseline YAML config contract"
  git push -u origin arnav/task1-smoke-verify
  ```
  Open a Pull Request into `main`.

---

### Task 2 (Day 3 — Sanity Gates, ~30 min): Threshold Baseline + 4-Scene Deliberate Overfit Proof
- **Prerequisite:** Madhav's `manifests/manifest.csv` and `manifests/splits.csv` are ready and `data/raw/STARCOP/` is unpacked locally.
- **Commands:**
  ```bash
  # 1. Physics matched-filter baseline
  python -m src.models.threshold_baseline \
    --config configs/starcop_threshold_baseline.yaml \
    --run-id 01_mag1c_threshold_s42

  # 2. Deliberate 4-scene overfit sanity check (MUST memorize 4 scenes!)
  python -m src.training.train_starcop \
    --config configs/starcop_unet_baseline.yaml \
    --overfit-subset 4 \
    --epochs 30 \
    --run-id 00_overfit_sanity_check
  ```
- **What to check:**
  - In `00_overfit_sanity_check`, verify `best_train_dice` climbs strongly (e.g., > 0.80–0.90) and `train_loss` drops steadily toward 0. If it stays flat, STOP and debug before full training!
  - Open `results/01_mag1c_threshold_s42/eval_test/metrics.json` and note the `best_threshold_ppmm`, `micro_dice`, `micro_iou`, and `false_positive_rate`.

---

### Task 3 (Day 4 — Core Baseline Runs, ~15–25 min on GPU/MPS): Spectral Context + 2-Seed U-Net Baselines
- **Commands:**
  ```bash
  # Spectral Context Baseline: 1-channel mag1c only (tests if RGB cuts false alarms!)
  python -m src.training.train_starcop \
    --config configs/starcop_mag1c_only_unet.yaml \
    --seed 42 \
    --run-id 02_mag1c_only_unet_s42

  # Core DL Baseline (Seed 42)
  python -m src.training.train_starcop \
    --config configs/starcop_unet_baseline.yaml \
    --seed 42 \
    --run-id 03_unet_baseline_s42

  # Core DL Baseline (Seed 123 — proves repeatability!)
  python -m src.training.train_starcop \
    --config configs/starcop_unet_baseline.yaml \
    --seed 123 \
    --run-id 03_unet_baseline_s123
  ```
- **Reproducibility spot-check:** Re-run standalone inference once on `03_unet_baseline_s42` and confirm it produces identical metrics:
  ```bash
  python -m src.training.infer_starcop --run-dir results/03_unet_baseline_s42 --split test
  ```
- **Copy-Paste Prompt for Your GenAI (Task 3 Analysis):**
  ```text
  Here are the real `eval_test/metrics.json` files from my runs:
  - Threshold baseline (`01_mag1c_threshold_s42`): [PASTE JSON]
  - mag1c-only U-Net (`02_mag1c_only_unet_s42`): [PASTE JSON]
  - RGB+mag1c U-Net seed 42 (`03_unet_baseline_s42`): [PASTE JSON]
  - RGB+mag1c U-Net seed 123 (`03_unet_baseline_s123`): [PASTE JSON]
  Summarize: (1) How much did deep learning beat the physics threshold? (2) Did adding RGB surface context reduce FPR compared to mag1c-only? (3) How consistent are seeds 42 and 123? Cite exact run IDs and do not invent any numbers.
  ```
- **Handover:** Share the exact run IDs and metrics summary in `reports/daily_handover.md` so Vedant (Member 3) can beat your baseline on the exact same frozen split, and Sanjeev (Member 4) can generate plots!

---

## 6. Your 2-Minute Demo Day Script Outline
1. **Why Start Simple:** Show the non-DL `mag1c` threshold baseline (tuned strictly on `val`) — proving we didn't assume deep learning wins without testing a physical rule first.
2. **Engineering Rigor:** Mention the 4-scene overfit sanity test, `RGB + mag1c` vs. `mag1c`-only spectral comparison, and standalone checkpoint reload verification.
3. **Baseline Architecture & Results:** Briefly walk through `CompactUNet` + `BCEDiceLoss` across 2 random seeds (`42`, `123`) and state the exact team-measured Micro Dice, IoU, and Weak vs. Strong gap — setting up Vedant's curriculum learning pitch!

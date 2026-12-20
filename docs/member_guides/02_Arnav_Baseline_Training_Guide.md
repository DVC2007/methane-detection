# Member 2 Complete Handbook — Arnav (Baseline Model & Training Lead)

> **Start here, Arnav!**
> - **Part 1 (Pages 1–2)** explains *everything* you will be doing in clear, everyday English — zero intimidating jargon. Read this first so you understand why every great ML project lives or dies by its baseline.
> - **Part 2** gives you every exact command, PyTorch walkthrough, Git step, task instruction, and **copy-paste GenAI prompt** (for ChatGPT, Claude, Gemini, Cursor, or Copilot) so you can execute smoothly from Day 1 to Demo Day.

---

# PART 1: What You Actually Do in This Project (Plain-English Deep Dive)

## The Big Picture: Why Your Role Is the Backbone of the Entire Project
Imagine a sports team trying out a fancy new training technique to run faster. If nobody ever timed how fast the athletes ran *before* the new technique — or if the stopwatch was broken — nobody could ever prove the new technique worked!

**You are the Lead Builder and Stopwatch Owner.** Before Vedant tests our advanced research idea (Weak-Plume Curriculum Learning), **you build and run the clean, trustworthy, repeatable baseline detectors** that prove:
1. Our training code has zero silent bugs,
2. Deep learning actually beats a simple non-AI physics rule,
3. Adding normal color (RGB) satellite bands actually helps cut false alarms compared to looking at the methane map alone, and
4. Any teammate can reload your saved model from disk and get the **exact same predictions** every single time.

## What You Will Actually Be Building & Running (In Plain English)
Instead of jumping straight into one mysterious black-box model, you run a smart **3-step ladder** where every step teaches us something concrete:

### Step A — The Simple "No-AI" Physics Rule (`threshold_baseline.py`)
Remember STARCOP already includes a physics methane heat-map (`mag1c`, measured in `ppm·m`). Before training any neural network, we ask the most honest question in science:
> *"What if we skip AI completely and just say: any pixel brighter than X ppm·m is a methane leak?"*

Your threshold baseline tests several cutoffs (`150, 200, ..., 1100 ppm·m`) **only on the practice exam (`val` split)**, picks the best cutoff, and grades it on the locked final exam (`test` split). Why? Because if a deep learning model barely beats a 5-line cutoff rule, you want to know! And when your U-Net *does* crush the cutoff rule (especially by ignoring shiny metallic rooftops and highways that fool simple thresholds), you have rock-solid proof that deep learning was worth building.

### Step B — The "4-Scene Memorization Sanity Check" (`--overfit-subset 4`)
Here is a secret trick senior ML engineers at Google and OpenAI use before wasting hours training a big model:
Take just **4 satellite images**, turn off random data augmentations, and force the neural network to study those exact 4 images over and over for 30 rounds.
- **If the code is healthy:** The model should easily memorize those 4 scenes, and its error should drop near zero.
- **If the error stays stuck:** Something is silently broken (like flipped masks, wrong channel scaling, or a frozen learning rate) — and you caught it in 30 seconds instead of wasting hours!

### Step C — Comparing "Methane-Only" vs. "Color + Methane" (`CompactUNet`, 2 Random Seeds)
Next, you train our core deep-learning segmentation model — **`CompactUNet`**.
Think of a U-Net like an artist tracing a faint gas cloud on a map:
- First, the left side of the "U" (**Encoder**) zooms *out* to see the big picture (*"Wait — that bright straight line is a highway, not a drifting gas plume!"*).
- Next, the right side of the "U" (**Decoder**) zooms back *in* while peeking at sharp copies of the original edges (**Skip Connections**) to draw an exact pixel-by-pixel outline of the methane plume.

You train **two** super-informative baseline experiments:
1. **`mag1c`-only U-Net (1 channel):** Sees *only* the methane heat-map, blind to normal colors.
2. **`RGB + mag1c` U-Net (4 channels, run twice with seeds `42` and `123`):** Sees *both* the ground features (roofs, roads, tanks) AND the methane map!

Why run it **twice with two different random seeds (`42` and `123`)**? Because neural networks start with random initial weights. Running two seeds proves your score is genuinely repeatable and not a lucky dice roll! And because we never peek at the final exam (`test`) during training, your script automatically saves the best checkpoint strictly based on the **practice exam (`val`)** — then reloads that saved `.pt` file from disk to generate official test predictions.

## What Breaks If Your Part Goes Wrong (and How We Prevent It)
- **Forgetting `model.eval()` / `torch.no_grad()` during testing:** Leaves training randomness turned on and scrambles predictions. (`infer_starcop.py` locks this properly!)
- **Picking the best epoch using the `test` split:** That is silent cheating (overfitting to the exam). Our code only ever looks at `val` during training.
- **Using plain accuracy loss on <1% plume pixels:** The model cheats by predicting all zeros. That's why your baseline uses **`BCEDiceLoss`** (penalizing missed plume pixels + directly rewarding mask overlap).

## How Your Work Connects to Your Teammates
- **From Madhav (Member 1):** You read his locked `manifests/manifest.csv` and `manifests/splits.csv` via `StarcopSegmentationDataset`.
- **To Vedant (Member 3):** Your `CompactUNet` architecture, training loop, and 2-seed baseline scores become Vedant's exact yardstick. He will NOT change your U-Net — he will only upgrade the training strategy (Weak-Plume Curriculum Learning) so the comparison is 100% fair!
- **To Sanjeev (Member 4):** Every run you execute saves a clean folder under `results/<run_id>/` containing config, seed, predictions, and metrics JSON. Sanjeev's report generator and Streamlit dashboard read your exact folders!

---

# PART 2: Exact Execution Manual, Commands & GenAI Guide

## 1. Your Strict File Boundaries
- **Files YOU Own (safe to edit on your branches):**
  - `src/models/threshold_baseline.py`, `src/models/unet.py`, `src/models/toy_segmentation.py`
  - `src/training/train_toy.py`, `src/training/check_checkpoint.py`, `src/training/train_starcop.py`, `src/training/infer_starcop.py`
  - `src/utils/reproducibility.py`, `src/utils/config.py`
  - `configs/base.yaml`, `configs/starcop_threshold_baseline.yaml`, `configs/starcop_mag1c_only_unet.yaml`, `configs/starcop_unet_baseline.yaml`
  - `tests/test_smoke.py`
- **Files You READ Only (do NOT edit without Team Leader approval):**
  - `src/data/*` (Madhav), `src/training/curriculum.py` & `configs/starcop_swcl.yaml` (Vedant), `src/evaluation/*` & `app/*` (Sanjeev).

---

## 2. Copy-Paste Master GenAI Context Prompt
Paste this block FIRST into **ChatGPT, Claude, Gemini, Cursor, or Copilot** whenever asking for help:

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
- Scientific rules: NEVER tune hyperparameters or thresholds on `test`. NEVER report numbers not produced by reloading a saved checkpoint on disk (`infer_starcop.py`).

HOW TO HELP ARNAV:
1. Explain tensor shapes, loss behavior, and training concepts in plain English before writing code.
2. Keep changes minimal, YAML-driven, and seeded.
3. Always give exact verification commands (`pytest -q`, training CLI, or checkpoint reload check).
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

Check your hardware acceleration (CUDA GPU / Apple Silicon MPS / CPU):
```bash
python -c "from src.utils.reproducibility import get_device; print('Active device:', get_device())"
```

---

## 4. Plain-English Code Map of Your Files

- **`src/models/threshold_baseline.py`**: Sweeps `mag1c` cutoffs strictly on `val`, saves best cutoff in `checkpoint.json`, evaluates saved predictions on `val` and `test`.
- **`src/models/unet.py`**: Contains `CompactUNet` (Encoder `24→48→96→192` + Decoder + Skip Connections + `1×1` logit head), `BCEDiceLoss` (Baseline 1), and `FocalDiceLoss` (used by Vedant).
- **`src/training/train_starcop.py`**: Full YAML-driven training loop with `AdamW`, `CosineAnnealingLR`, gradient clipping (`max_norm=2.0`), `--overfit-subset` mode, best-val checkpointing, and automatic disk-reload evaluation.
- **`src/training/infer_starcop.py`**: Loads `checkpoint_best.pt` cleanly on disk, writes `<sample_id>.npz` predictions, and invokes Sanjeev's independent evaluator.
- **`src/utils/reproducibility.py`**: Sets Python/NumPy/PyTorch seeds and selects `cuda` → `mps` → `cpu` safely.

---

## 5. Step-by-Step Tasks & How to Execute Each One

### Task 1 (Day 1 — Easy Warmup PR, ~30 min): Smoke Test, Checkpoint Reload & Config Unit Test
**Goal:** Verify your local PyTorch environment works end-to-end and merge your first clean PR!

1. **Create your branch:**
   ```bash
   git checkout main && git pull origin main
   git checkout -b arnav/task1-smoke-verify
   ```
2. **Run the CPU toy smoke test & verify reload:**
   ```bash
   python -m src.training.train_toy
   python -m src.training.check_checkpoint
   ```
   Confirm `check_checkpoint` prints `Checkpoint loaded successfully!` and `Output shape: torch.Size([4, 1, 32, 32])`.
3. **Add 1 tiny unit test:** Inspect `configs/starcop_unet_baseline.yaml` and add `test_starcop_baseline_config_is_valid()` to `tests/test_smoke.py` verifying `in_channels == 4`, `seed == 42`, and `loss.name == "bce_dice"`.
4. **Log your work:** Add a short entry to `reports/daily_handover.md`.
5. **Copy-Paste Prompt for Your GenAI (Task 1):**
   ```text
   Using the Master Context Prompt above, help me complete Task 1:
   1. Look at my attached `tests/test_smoke.py` and `configs/starcop_unet_baseline.yaml`.
   2. Write a clean 10-line pytest function `test_starcop_baseline_config_is_valid()` to append to `tests/test_smoke.py`.
   3. Give me the exact `pytest -q` command to verify it passes.
   ```
6. **Verify & open PR:**
   ```bash
   pytest -q
   git status
   git add tests/test_smoke.py reports/daily_handover.md
   git commit -m "test(baseline): verify STARCOP baseline YAML config contract"
   git push -u origin arnav/task1-smoke-verify
   ```
   Open a Pull Request into `main` on GitHub with your `check_checkpoint` and `pytest` output.

---

### Task 2 (Day 3 — Sanity Gates, ~30 min): Threshold Baseline & 4-Scene Deliberate Overfit Check
**Prerequisite:** Madhav's frozen `manifests/manifest.csv` and `manifests/splits.csv` are ready and `data/raw/STARCOP/` is unpacked locally.

```bash
# 1. Physics matched-filter baseline (val-tuned, evaluated on test)
python -m src.models.threshold_baseline \
  --config configs/starcop_threshold_baseline.yaml \
  --run-id 01_mag1c_threshold_s42

# 2. Deliberate 4-scene overfit sanity check
python -m src.training.train_starcop \
  --config configs/starcop_unet_baseline.yaml \
  --overfit-subset 4 \
  --epochs 30 \
  --run-id 00_overfit_sanity_check
```
- **What "Pass" looks like:** In `00_overfit_sanity_check`, train loss drops sharply toward 0 and `best_train_dice` climbs high (e.g. > 0.80). If not, stop and debug before Task 3!

---

### Task 3 (Day 4 — Core Baselines, ~15–25 min on GPU/MPS): Spectral Context + 2-Seed `CompactUNet`
```bash
# 1-channel mag1c-only U-Net (proves whether RGB surface context reduces false alarms!)
python -m src.training.train_starcop \
  --config configs/starcop_mag1c_only_unet.yaml \
  --seed 42 \
  --run-id 02_mag1c_only_unet_s42

# 4-channel RGB+mag1c CompactUNet baseline (2 seeds for repeatability)
python -m src.training.train_starcop \
  --config configs/starcop_unet_baseline.yaml \
  --seed 42 \
  --run-id 03_unet_baseline_s42

python -m src.training.train_starcop \
  --config configs/starcop_unet_baseline.yaml \
  --seed 123 \
  --run-id 03_unet_baseline_s123

# Standalone reload check (proves exact reproducibility from disk!)
python -m src.training.infer_starcop --run-dir results/03_unet_baseline_s42 --split test
```
- **Copy-Paste Prompt for Your GenAI (Task 3 Analysis):**
  ```text
  Here are the real `eval_test/metrics.json` files from my runs:
  - Threshold baseline (`01_mag1c_threshold_s42`): [PASTE JSON]
  - mag1c-only U-Net (`02_mag1c_only_unet_s42`): [PASTE JSON]
  - RGB+mag1c U-Net seed 42 (`03_unet_baseline_s42`): [PASTE JSON]
  - RGB+mag1c U-Net seed 123 (`03_unet_baseline_s123`): [PASTE JSON]
  Summarize: (1) How much did deep learning beat the physics cutoff? (2) Did adding RGB cut FPR compared to mag1c-only? (3) How close are seeds 42 and 123? Cite exact run IDs and do not invent numbers.
  ```
- **Handover:** Record all run IDs, runtimes, and observations in `reports/daily_handover.md` and `reports/phase1_handover.md` so Vedant and Sanjeev can build directly on your results!

---

## 6. Your 2-Minute Demo Day Script & Judge Q&A Prep
- **Your 4 slide bullets:** (1) Why we started with a non-DL `mag1c` physics cutoff; (2) Our 4-scene overfit proof & `mag1c`-only vs. `RGB + mag1c` comparison; (3) `CompactUNet` + `BCEDiceLoss` 2-seed baseline scores; (4) Highlighting the remaining **weak-plume gap** that hands off directly to Vedant!
- **Likely judge question:** *"Why use a compact 4-stage U-Net instead of a massive 300M-parameter Vision Transformer?"*
  - **Your answer:** *"With a few hundred real satellite scenes, a 300M-parameter transformer massively overfits and requires datacenter GPUs. `CompactUNet` trains reproducibly across multiple seeds in minutes on local hardware while preserving crisp pixel boundaries via skip connections."*

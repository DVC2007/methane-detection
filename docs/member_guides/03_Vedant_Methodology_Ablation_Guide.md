# Member 3 Complete Handbook — Vedant (Methodology & Robustness Lead)

> **Start here, Vedant!**
> - **Part 1 (Pages 1–2)** explains *everything* you will be doing in clear, everyday English — zero scary jargon. Read this first so you understand what makes your work the **true research novelty** of our project!
> - **Part 2** gives you every exact command, curriculum walkthrough, Git step, task instruction, and **copy-paste GenAI prompt** (for ChatGPT, Claude, Gemini, Cursor, or Copilot) so your controlled experiments are scientifically airtight.

---

# PART 1: What You Actually Do in This Project (Plain-English Deep Dive)

## The Big Picture: Why Your Role Is What Makes This Real Research (Not Just a Tutorial)
Almost anyone can download a dataset and train a standard U-Net (Arnav's baseline). What turns a college assignment into an **actual research project** is asking:
> *"Where does the standard AI fail — and can we design a smarter way to teach it, then scientifically PROVE whether our idea actually worked?"*

**You are the Lead Scientist and Coach.** You own our team's core research hypothesis, design the fair experiment to test it, and report the honest verdict.

## The Real-World Problem You Are Solving: "Invisible Small Leaks"
When methane leaks from oil and gas sites, **giant "super-emitter" leaks** (`>1,000 kg/h`) glow super brightly on satellite heat-maps. Standard AI models learn to spot these massive clouds easily because they produce huge training signals.

**Here's the catch:** In the real world, **most leak sites are smaller, fainter "weak leaks"** (`<1,000 kg/h`). And if you catch a weak leak *early*, a repair crew can tighten a valve before it blows up into a massive, expensive super-emitter!

During normal random training, faint weak leaks get drowned out:
1. Over 99% of pixels in every photo are clean background,
2. The giant strong plumes dominate the error signal, and
3. Throwing confusing, barely-visible faint plumes at a brand-new neural network on Day 1 confuses its early feature detectors!

## Why We Chose "Easy-to-Hard" Learning (and Honestly Said NO to Wind Conditioning)
If you read our original research proposal, you'll see two cool ideas:
1. **Wind Conditioning** (feeding wind speed & direction into the neural net), and
2. **Weak-Plume Curriculum Learning (`SW-CL`)** (teaching the AI easy-to-hard).

When Madhav inspected the real STARCOP folders, we found **wind vectors are NOT bundled inside STARCOP scenes.** Instead of faking wind numbers or getting stuck for weeks, we made a mature scientific pivot:
- Mark Wind Conditioning honestly as **NO-GO until verified ERA5 wind is added**, and
- Make **Weak-Plume Curriculum Learning (`SW-CL`)** our primary advanced research experiment — because STARCOP *does* give us verified masks, `mag1c` brightness, and emission-rate (`qplume`) difficulty metadata!

## How Your Two Big Ideas Work (In Everyday English)

### Idea 1 — Teach the AI Like a Human Student (Two-Phase Curriculum)
Imagine teaching a medical student to read X-rays. You don't hand them the hardest, blurriest, nearly invisible hairline fractures on Day 1! You teach them in two stages:
- **Phase 1 (First 30% of training — "Warmup"):** You show the U-Net mostly **big, unmistakable strong plumes** plus **clean no-plume scenes** (roads, roofs, desert). The AI quickly locks in the true shape of a methane cloud and learns to ignore shiny rooftops.
- **Phase 2 (Remaining 70% of training — "Weak-Plume Ramp"):** Now that the AI knows what real plumes look like, you smoothly unlock harder and fainter **weak plumes** ordered by their difficulty score (`0.35 → 1.00`), and show weak plumes **more frequently (`2.2×`)** so they aren't drowned out!

You also switch from standard BCE loss to **Focal + Dice Loss (`FocalDiceLoss`)**, which tells the AI: *"Stop spending effort on easy background pixels you already get 99% right — focus your energy on the hard, faint leak pixels!"*

### Idea 2 — The "Fairness Check" (Single-Variable Ablation!)
Here is the question every sharp professor or interviewer will immediately ask you:
> *"Wait a second, Vedant — you changed TWO things at once (you added Focal Loss + extra weak-plume weight, AND you added the Easy-to-Hard order). How do you know the Easy-to-Hard order actually helped instead of just Focal Loss?"*

**That is why you run an Ablation Study!**
You create an exact twin config (`starcop_ablation_no_curriculum.yaml`) that keeps the **exact same U-Net**, **exact same split**, **exact same 2 seeds (`42`, `123`)**, **exact same `FocalDiceLoss`**, and **exact same `2.2×` weak-plume weight** — and **flips ONE single switch (`curriculum.enabled: false`)** so weak plumes appear right from Epoch 1!

Now whatever happens is **100% genuine science**:
- If `SW-CL` beats both Baseline AND Ablation on weak plumes → you proved the Easy-to-Hard order itself helped!
- If Ablation ties or beats `SW-CL` → you proved Focal-Dice + reweighting did the heavy lifting (not epoch ordering) — **and honest negative/nuanced results get massive respect from professors and researchers!**

## How Your Work Connects to Your Teammates
- **From Madhav (Member 1):** You rely on his verified `plume_strength` (`strong`/`weak`/`no_plume`) and `difficulty_score` columns in `manifests/manifest.csv`.
- **From Arnav (Member 2):** You reuse his exact `CompactUNet` architecture, `train_starcop.py`, and frozen splits without touching his baseline code!
- **To Sanjeev (Member 4):** You hand over your saved `results/04_swcl_curriculum_*` and `results/05_ablation_no_curriculum_*` folders so Sanjeev plots all 4 methods side-by-side on the exact same grading scale!

---

# PART 2: Exact Execution Manual, Commands & GenAI Guide

## 1. Your Strict File Boundaries
- **Files YOU Own (safe to edit on your branches):**
  - `src/training/curriculum.py`
  - `configs/starcop_swcl.yaml`, `configs/starcop_ablation_no_curriculum.yaml`
  - `reports/methodology_plan.md`
  - `tests/test_models_and_curriculum.py`
- **Files You READ Only (do NOT edit without Team Leader approval):**
  - `src/data/*` (Madhav), `src/models/unet.py` & `src/training/train_starcop.py` (Arnav — architecture must remain identical for fair comparison!), `src/evaluation/*` & `app/*` (Sanjeev).

---

## 2. Copy-Paste Master GenAI Context Prompt
Paste this block FIRST into **ChatGPT, Claude, Gemini, Cursor, or Copilot** whenever asking for help:

```text
You are assisting Vedant, Member 3 (Methodology & Robustness Lead) on a 5-person second-year student research team building a Satellite Methane Leak Detection ML pipeline (repo: `methane-detection`).

STRICT ROLE & MODULE BOUNDARIES:
- Vedant owns ONLY: `src/training/curriculum.py`, `configs/starcop_swcl.yaml`, `configs/starcop_ablation_no_curriculum.yaml`, `reports/methodology_plan.md`, and `tests/test_models_and_curriculum.py`.
- Do NOT edit `src/data/*`, `src/evaluation/*`, or `app/*`. Do NOT alter `CompactUNet` architecture in `src/models/unet.py` during controlled comparisons (architecture MUST stay identical to Arnav's baseline for fair apples-to-apples comparison!).
- Never work directly on `main`; always branch as `vedant/<task-name>`.

WHY WE CHOSE SW-CL (AND DEFERRED WIND CONDITIONING):
- Verified inspection of STARCOP confirms ERA5 10m wind vectors `(u, v)` are NOT bundled in STARCOP scenes (`wind = None`). Wind conditioning is honestly marked NO-GO until aligned ERA5 / MARS-EMIT data is verified.
- STARCOP provides verified binary masks, `mag1c` enhancement SNR, and `qplume` emission-rate metadata — enabling **Weak-Plume Curriculum Learning (SW-CL)** (`Methodology 2`).

CONTROLLED EXPERIMENT CONTRACT:
- Baseline (`configs/starcop_unet_baseline.yaml`): `CompactUNet` (`base_channels=24`), `BCEDiceLoss`, uniform sampling.
- Proposed SW-CL (`configs/starcop_swcl.yaml`): IDENTICAL `CompactUNet`, `FocalDiceLoss` (`gamma=2.0`, `alpha=0.75`), `weak_loss_weight=1.5`, + **Two-Phase Progressive Curriculum** (`curriculum.enabled: true`):
  - Phase 1 (first 30% of epochs): strong plumes + clean background warmup (`difficulty_ceiling = 0.35`).
  - Phase 2 (remaining 70% of epochs): difficulty ceiling ramps `0.35 -> 1.00`, progressively unlocking harder weak plumes up to `weak_sample_weight = 2.2`.
- Single-Variable Ablation (`configs/starcop_ablation_no_curriculum.yaml`): IDENTICAL to SW-CL in EVERY field EXCEPT `curriculum.enabled: false` (static weak weights from Epoch 1, no progressive difficulty gating).
- Scientific Integrity: Report whatever actually happens honestly (even if SW-CL ties or loses on a metric!). Never tune on `test`.

HOW TO HELP VEDANT:
1. Explain curriculum learning, focal loss, and ablation design in plain English before changing code.
2. Keep every experimental comparison strictly controlled (same split, same seeds `42` & `123`, same epochs, same evaluator).
3. Always provide exact `pytest` and training commands. Never invent results.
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

---

## 4. Plain-English Code Map of Your Files

- **`src/training/curriculum.py`**: Implements `WeakPlumeCurriculumScheduler`. Every epoch it calculates sampling weights for each training tile based on `plume_strength` and `difficulty_score`, returns a seeded PyTorch `WeightedRandomSampler`, and records the exact schedule into `results/<run_id>/curriculum_log.json`.
- **`configs/starcop_swcl.yaml`**: Full config for Proposed `SW-CL` (`curriculum.enabled: true`, `FocalDiceLoss`).
- **`configs/starcop_ablation_no_curriculum.yaml`**: Exact single-variable twin (`curriculum.enabled: false`, everything else identical).
- **`tests/test_models_and_curriculum.py`**: Verifies Phase 1 warmup suppresses ultra-faint weak plumes, Phase 2 ramps them to `2.0–2.2×`, and static ablation stays constant from Epoch 1.

---

## 5. Step-by-Step Tasks & How to Execute Each One

### Task 1 (Day 1 — Easy Warmup PR, ~30 min): Single-Variable Ablation Fairness Test
**Goal:** Lock in an automated guardrail proving our SW-CL and Ablation configs are 100% fair before training starts!

1. **Create your branch:**
   ```bash
   git checkout main && git pull origin main
   git checkout -b vedant/task1-curriculum-audit
   ```
2. **Compare the two YAML twins:** Open `configs/starcop_swcl.yaml` and `configs/starcop_ablation_no_curriculum.yaml` side-by-side and confirm only `experiment_group`, `model.name`, and `curriculum.enabled` differ.
3. **Add 1 clean pytest check:** Append `test_swcl_and_ablation_configs_differ_only_in_curriculum_flag()` to `tests/test_models_and_curriculum.py` asserting that `data`, `model.base_channels`, `training.loss`, `training.epochs`, and `training.learning_rate` are identical, while `swcl` has `curriculum.enabled is True` and `ablation` has `curriculum.enabled is False`.
4. **Log your work:** Add a brief entry to `reports/daily_handover.md`.
5. **Copy-Paste Prompt for Your GenAI (Task 1):**
   ```text
   Using the Master Context Prompt above, help me complete Task 1:
   1. Inspect my attached `configs/starcop_swcl.yaml`, `configs/starcop_ablation_no_curriculum.yaml`, and `tests/test_models_and_curriculum.py`.
   2. Write a clean pytest function `test_swcl_and_ablation_configs_differ_only_in_curriculum_flag()` that verifies both configs share identical data, model capacity, epochs, learning rate, and loss, differing only on `curriculum.enabled`.
   3. Give me the exact `pytest` command to run.
   ```
6. **Verify & open PR:**
   ```bash
   pytest -q tests/test_models_and_curriculum.py
   git add tests/test_models_and_curriculum.py reports/daily_handover.md
   git commit -m "test(methodology): enforce single-variable ablation parity between SW-CL configs"
   git push -u origin vedant/task1-curriculum-audit
   ```
   Open a Pull Request into `main` on GitHub.

---

### Task 2 (Day 5 — Core Research Runs, ~20–30 min on GPU/MPS): Run SW-CL & Ablation (2 Seeds Each)
**Prerequisite:** Madhav's frozen split and Arnav's baseline run IDs (`03_unet_baseline_s42`, `s123`) are complete.

```bash
# Proposed SW-CL (2 seeds)
python -m src.training.train_starcop --config configs/starcop_swcl.yaml --seed 42 --run-id 04_swcl_curriculum_s42
python -m src.training.train_starcop --config configs/starcop_swcl.yaml --seed 123 --run-id 04_swcl_curriculum_s123

# Single-Variable No-Curriculum Ablation (2 seeds)
python -m src.training.train_starcop --config configs/starcop_ablation_no_curriculum.yaml --seed 42 --run-id 05_ablation_no_curriculum_s42
python -m src.training.train_starcop --config configs/starcop_ablation_no_curriculum.yaml --seed 123 --run-id 05_ablation_no_curriculum_s123
```

**What to inspect immediately:**
1. Open `results/04_swcl_curriculum_s42/curriculum_log.json` — verify Phase 1 ran for epochs 1–7 (`difficulty_ceiling = 0.35`) and Phase 2 smoothly ramped to `1.00` by epoch 25.
2. Compare `eval_test/metrics.json` across `03_unet_baseline`, `04_swcl_curriculum`, and `05_ablation_no_curriculum` on: **Overall Micro Dice/IoU**, **Weak-Plume Dice & Pixel Recall**, **Strong-Plume Dice**, and **FPR**.

**Copy-Paste Prompt for Your GenAI (Task 2 Honest Scientific Verdict):**
```text
Here are our real 2-seed `eval_test/metrics.json` files (identical CompactUNet & flight-grouped split):
- Baseline (`03_unet_baseline_s42` & `s123`): [PASTE]
- SW-CL (`04_swcl_curriculum_s42` & `s123`): [PASTE]
- Ablation No-Curriculum (`05_ablation_no_curriculum_s42` & `s123`): [PASTE]
Write an honest 2-paragraph "Measured Experimental Verdict" for `reports/methodology_plan.md` comparing Overall Dice/IoU, Weak-Plume Dice/Recall, Strong-Plume Dice, and FPR. Clearly state what improved, what didn't, and cite every `run_id`. Never exaggerate or invent numbers.
```

---

### Task 3 (Days 7–8 — Weak-Plume Failure Forensics & Handover, ~45 min)
1. Open Sanjeev's Streamlit viewer (`streamlit run app/streamlit_app.py`) and compare `03_unet_baseline_s42` vs. `04_swcl_curriculum_s42` specifically on `weak` plumes.
2. Document 3–4 concrete weak-plume wins and shared failure cases in `reports/failure_taxonomy.md`.
3. Update `reports/methodology_plan.md` and `reports/phase1_handover.md` via PR.

---

## 6. Your 2-Minute Demo Day Script & Judge Q&A Prep
- **Your 4 slide bullets:** (1) Why we pivoted honestly from wind conditioning (no ERA5 wind in STARCOP) to **Weak-Plume Curriculum Learning (`SW-CL`)**; (2) How Phase 1 strong warmup → Phase 2 weak-plume ramp + `FocalDiceLoss` works; (3) Our 1-switch No-Curriculum Ablation proving strict experimental control; (4) Our honest 2-seed measured results on weak vs. strong leaks!
- **Likely judge question:** *"What if your curriculum only gave a small improvement or matched the ablation?"*
  - **Your answer:** *"That's exactly why we ran a single-variable ablation across two seeds! Showing quantitatively how much gain came from `FocalDiceLoss` + sample weighting versus the progressive epoch schedule gives a completely honest, reproducible scientific finding instead of hype."*

# Member 3 Complete Guide — Vedant (Methodology & Robustness Lead)

> **How to use this document:**
> 1. **For you (Vedant):** Follow Sections 1–6 step-by-step. You own the core **research novelty** of this project: **Weak-Plume Curriculum Learning (`SW-CL`)** and its **single-variable No-Curriculum Ablation**.
> 2. **For your GenAI assistant (ChatGPT, Claude, Gemini, Cursor, Copilot):** Always **paste Section 2 ("Master GenAI Context Prompt") FIRST** before asking for ideas, code, or analysis. This guarantees fair controlled experiments and prevents unscientific shortcuts.

---

## 1. Your Role, Boundaries & Dependencies

- **Owner:** Vedant (`Member 3 — Methodology & Robustness Lead`)
- **Why your role is critical:** Standard segmentation models are dominated by giant super-emitters and often miss faint weak leaks (`<1,000 kg/h`). You test a principled research hypothesis — **does progressive easy-to-hard curriculum training improve weak-plume segmentation without harming strong plumes or exploding false alarms?** — and prove whether the curriculum schedule itself caused any change via a clean ablation!
- **Files YOU Own (safe to edit on your branches):**
  - `src/training/curriculum.py`
  - `configs/starcop_swcl.yaml`
  - `configs/starcop_ablation_no_curriculum.yaml`
  - `reports/methodology_plan.md`
  - `tests/test_models_and_curriculum.py`
- **Files You READ Only (do NOT edit without Team Leader approval):**
  - `src/data/*` (Madhav), `src/models/unet.py` & `src/training/train_starcop.py` (Arnav — coordinate via Team Leader if you ever want a model tweak!), `src/evaluation/*` & `app/*` (Sanjeev).
- **Dependencies:** Wait for Madhav's frozen `manifests/splits.csv` (with `plume_strength` and `difficulty_score`) and Arnav's stable `CompactUNet` baseline run IDs.
- **Your Reviewers:** Team Leader + Arnav (Member 2).

---

## 2. Copy-Paste Master GenAI Context Prompt (Paste This Into ChatGPT/Claude/Gemini/Cursor FIRST!)

```text
You are assisting Vedant, Member 3 (Methodology & Robustness Lead) on a 5-person second-year student research team building a Satellite Methane Leak Detection ML pipeline (repo: `methane-detection`).

STRICT ROLE & MODULE BOUNDARIES:
- Vedant owns ONLY: `src/training/curriculum.py`, `configs/starcop_swcl.yaml`, `configs/starcop_ablation_no_curriculum.yaml`, `reports/methodology_plan.md`, and `tests/test_models_and_curriculum.py`.
- Do NOT modify `src/data/*`, `src/evaluation/*`, or `app/*`. Do NOT alter `CompactUNet` architecture in `src/models/unet.py` during controlled comparisons (architecture MUST stay identical to Arnav's baseline for fair apples-to-apples comparison!).
- Never work directly on `main`; always branch as `vedant/<task-name>`.

WHY WE CHOSE SW-CL (AND DEFERRED WIND CONDITIONING):
- Verified inspection of STARCOP confirms ERA5 10m wind vectors `(u, v)` are NOT bundled in STARCOP scenes (`wind = None`). Therefore FiLM / Wind Cross-Attention is marked NO-GO until aligned ERA5 / MARS-EMIT data is verified.
- STARCOP DOES provide verified masks, `mag1c` enhancement SNR, and `qplume` emission-rate metadata — enabling **Weak-Plume Curriculum Learning (SW-CL)** (`Methodology 2` in our Research Proposal).

CONTROLLED EXPERIMENT CONTRACT:
- Baseline (`configs/starcop_unet_baseline.yaml`): `CompactUNet` (`base_channels=24`), `BCEDiceLoss`, uniform sampling.
- Proposed SW-CL (`configs/starcop_swcl.yaml`): IDENTICAL `CompactUNet`, `FocalDiceLoss` (`gamma=2.0`, `alpha=0.75`), `weak_loss_weight=1.5`, + **Two-Phase Progressive Curriculum** (`curriculum.enabled: true`):
  - Phase 1 (first 30% of epochs): strong plumes + clean background warmup (`difficulty_ceiling = 0.35`).
  - Phase 2 (remaining 70% of epochs): difficulty ceiling ramps linearly `0.35 -> 1.00`, progressively unlocking harder weak plumes with `weak_sample_weight = 2.2`.
- Single-Variable Ablation (`configs/starcop_ablation_no_curriculum.yaml`): IDENTICAL to SW-CL in EVERY field EXCEPT `curriculum.enabled: false` (static weak weights from Epoch 1, no progressive difficulty gating).
- Scientific Integrity: Report whatever actually happens honestly (even if SW-CL ties or loses to the ablation on a metric — honest negative/mixed findings are great science!). Never tune on `test`.

HOW TO HELP VEDANT:
1. Explain curriculum learning, focal loss, and ablation logic in plain English before changing code.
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

## 4. Plain-English Walkthrough of Your Owned Files

1. **`src/training/curriculum.py` (`WeakPlumeCurriculumScheduler`)**
   - Takes every training scene's `plume_strength` (`strong`, `weak`, `no_plume`) and `difficulty_score` (`0.0 = easy`, `1.0 = ultra-faint weak leak`).
   - `compute_epoch_weights(epoch, total_epochs)`:
     - When `enabled=True` (**SW-CL**): during **Phase 1** (`epoch / total <= 0.30`), focuses on strong plumes (`1.0×`) and clean backgrounds (`0.8×`) while keeping hard weak plumes gated low (`0.0125×`). During **Phase 2**, expands `difficulty_ceiling` smoothly from `0.35 → 1.00` and ramps active weak plumes up to `2.2×` sampling weight!
     - When `enabled=False` (**Ablation**): assigns static weights (`2.2×` weak, `1.0×` strong, `0.8×` background) from Epoch 1 with zero progressive gating.
   - `build_sampler(...)`: returns a seeded PyTorch `WeightedRandomSampler` and logs every epoch's progression into `results/<run_id>/curriculum_log.json` for auditability!
2. **`configs/starcop_swcl.yaml` & `configs/starcop_ablation_no_curriculum.yaml`**
   - Controlled YAML twins: identical architecture, data preset, batch size, learning rate, augmentations, epochs, and `FocalDiceLoss` — differing **only** on `curriculum.enabled`.
3. **`reports/methodology_plan.md`**
   - Your living research record separating: (a) literature facts, (b) your hypothesis, and (c) team-measured evidence.

---

## 5. Step-by-Step Task Roadmap

### Task 1 (Day 1 — Easy Starter PR, ~30 min): Single-Variable Ablation Fairness Test
- **Branch:**
  ```bash
  git checkout main && git pull origin main
  git checkout -b vedant/task1-curriculum-audit
  ```
- **What to do:**
  1. Open `configs/starcop_swcl.yaml` and `configs/starcop_ablation_no_curriculum.yaml` side-by-side and inspect every setting.
  2. Add 1 clean pytest function `test_swcl_and_ablation_configs_differ_only_in_curriculum_flag()` to `tests/test_models_and_curriculum.py` that loads both YAMLs and asserts:
     - `swcl["data"] == ablation["data"]`
     - `swcl["training"]["loss"] == ablation["training"]["loss"]`
     - `swcl["model"]["base_channels"] == ablation["model"]["base_channels"]`
     - `swcl["training"]["curriculum"]["enabled"] is True` and `ablation["training"]["curriculum"]["enabled"] is False`
  3. Log your task completion in `reports/daily_handover.md`.
- **Copy-Paste Prompt for Your GenAI (Task 1):**
  ```text
  Using the Master Context Prompt above, help me complete Task 3A:
  1. Inspect my attached `configs/starcop_swcl.yaml`, `configs/starcop_ablation_no_curriculum.yaml`, and `tests/test_models_and_curriculum.py`.
  2. Write a clean pytest function `test_swcl_and_ablation_configs_differ_only_in_curriculum_flag()` that guarantees our ablation changes ONLY `curriculum.enabled` (keeping data, architecture, epochs, lr, and FocalDiceLoss identical).
  3. Give me the exact `pytest` command to verify.
  ```
- **Verify & Submit:**
  ```bash
  pytest -q tests/test_models_and_curriculum.py
  git add tests/test_models_and_curriculum.py reports/daily_handover.md
  git commit -m "test(methodology): enforce single-variable ablation parity between SW-CL configs"
  git push -u origin vedant/task1-curriculum-audit
  ```
  Open a Pull Request into `main`.

---

### Task 2 (Day 5 — Core Research Runs, ~20–30 min on GPU/MPS): Run SW-CL & Ablation (2 Seeds Each)
- **Prerequisite:** Madhav's frozen splits & Arnav's baseline run IDs (`03_unet_baseline_s42`, `03_unet_baseline_s123`) are complete.
- **Commands:**
  ```bash
  # Proposed Weak-Plume Curriculum Learning (2 seeds)
  python -m src.training.train_starcop \
    --config configs/starcop_swcl.yaml \
    --seed 42 \
    --run-id 04_swcl_curriculum_s42

  python -m src.training.train_starcop \
    --config configs/starcop_swcl.yaml \
    --seed 123 \
    --run-id 04_swcl_curriculum_s123

  # Single-Variable Ablation: Same Focal-Dice & static weights, progressive curriculum OFF (2 seeds)
  python -m src.training.train_starcop \
    --config configs/starcop_ablation_no_curriculum.yaml \
    --seed 42 \
    --run-id 05_ablation_no_curriculum_s42

  python -m src.training.train_starcop \
    --config configs/starcop_ablation_no_curriculum.yaml \
    --seed 123 \
    --run-id 05_ablation_no_curriculum_s123
  ```
- **What to inspect right after running:**
  1. Open `results/04_swcl_curriculum_s42/curriculum_log.json` and confirm Phase 1 transitioned cleanly to Phase 2 at Epoch 8 (`30%` of 25 epochs) and `difficulty_ceiling` reached `1.0` by Epoch 25.
  2. Compare `eval_test/metrics.json` across `03_unet_baseline`, `04_swcl_curriculum`, and `05_ablation_no_curriculum` specifically on:
     - **Overall Micro Dice & Micro IoU**
     - **Weak-Plume Dice & Pixel Recall** (`by_plume_strength.weak`)
     - **Strong-Plume Dice** (`by_plume_strength.strong` — check we didn't regress on strong leaks!)
     - **False Positive Rate (FPR)** (check we didn't inflate false alarms!)
- **Copy-Paste Prompt for Your GenAI (Task 2 Scientific Verdict):**
  ```text
  Here are the real `eval_test/metrics.json` files from our controlled 2-seed comparison (same split, same CompactUNet):
  - Baseline (`03_unet_baseline_s42` & `s123`): [PASTE]
  - SW-CL (`04_swcl_curriculum_s42` & `s123`): [PASTE]
  - Ablation No-Curriculum (`05_ablation_no_curriculum_s42` & `s123`): [PASTE]
  Write an honest, evidence-backed 2-paragraph "Measured Experimental Verdict" for `reports/methodology_plan.md` comparing overall Dice/IoU, Weak-Plume Dice/Recall, Strong-Plume Dice, and FPR. State clearly what helped, what didn't, and cite every `run_id`. Never exaggerate or invent numbers.
  ```

---

### Task 3 (Days 7–8 — Failure-Mode Robustness Analysis, ~45 min)
1. Open Sanjeev's Streamlit dashboard (`streamlit run app/streamlit_app.py`) and compare `03_unet_baseline_s42` vs. `04_swcl_curriculum_s42` on the hardest **weak plumes**.
2. Contribute 3–4 concrete examples to the team's `reports/failure_taxonomy.md` showing cases where SW-CL caught a faint leak the baseline missed (and cases where *both* still failed, e.g., ultra-low SNR or edge truncation).
3. Update `reports/methodology_plan.md` and `reports/phase1_handover.md` via PR.

---

## 6. Your 2-Minute Demo Day Script Outline
1. **Why We Pivoted Scientifically:** Explain that we checked STARCOP first, saw ERA5 wind was absent, and pivoted honestly to **Weak-Plume Curriculum Learning (`SW-CL`)** instead of faking wind vectors.
2. **How SW-CL Works:** Explain Phase 1 (strong + background warmup) → Phase 2 (difficulty-gated weak-plume ramp) + `FocalDiceLoss` in 30 seconds.
3. **Why Our Ablation Matters:** Show our 1-flag ablation (`starcop_ablation_no_curriculum.yaml`) proving we isolated the curriculum schedule itself rather than conflating it with Focal Loss.
4. **Honest Measured Takeaway:** Present the real 2-seed comparison table (Baseline vs. SW-CL vs. Ablation) on Weak Plumes, Strong Plumes, and FPR!

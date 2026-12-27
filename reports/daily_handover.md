# Daily handover

Copy this section for each working day so another member can continue without a meeting.

## YYYY-MM-DD

- Member/owner:
- Branch and latest commit:
- Completed today:
- Evidence produced:
- Commands that work:
- Current blocker:
- Assumption needing verification:
- Next exact action:
- Help needed from:

## 2026-12-21

- Member/owner: Madhav Mishra (Member 1 — Data & Geospatial Lead)
- Branch and latest commit: madhav/task1-data-audit / a1c612b
- Completed today: Inspected the STARCOP data card, dataset inventory, reader, manifest builder, and Git ignore rules. Verified the documented DOI, dataset licence, and default four-channel preset against the project files. Added the Data Hygiene Checklist to data/README.md.
- Evidence produced: Source-code inspection of src/data/reader_starcop.py and src/data/build_manifest.py; verified raw-data ignore rules and flight-overlap assertions.
- Commands that work: Get-Content, git status, git remote -v, git branch.
- Current blocker: Data-reader tests have not yet been run for this task.
- Assumption needing verification: Raw mask values and CRS consistency must be checked against actual scene files; the current reader does not explicitly enforce these checks.
- Next exact action: Run pytest -q tests/test_data_reader.py and record the result.
- Help needed from: None currently.

## 2026-12-27
### Arnav (Member 2) - Task 1 Smoke & Config Verification
- Member/owner: Arnav (Member 2 — Baseline Model & Training Lead)
- Branch and latest commit: `arnav/task1-smoke-verify` (`test(baseline): verify STARCOP baseline YAML config contract`)
- Completed today: Synced local repo with `origin/main`, installed updated dependencies (`requirements.txt`), verified CPU toy training and checkpoint reload (`train_toy.py` / `check_checkpoint.py`), and added `test_starcop_baseline_config_is_valid()` to `tests/test_smoke.py` verifying `model.in_channels == 4`, `seed == 42`, and `training.loss.name == "bce_dice"`.
- Evidence produced: `pytest -q` passes (21 passed) on CPU; `check_checkpoint.py` prints `Checkpoint loaded successfully!` and `Output shape: torch.Size([4, 1, 32, 32])`.
- Commands that work: `python -m src.training.train_toy`, `python -m src.training.check_checkpoint`, `pytest -q`
- Current blocker: None for Task 1.
- Assumption needing verification: `manifests/manifest.csv`, `manifests/splits.csv`, and unpacked `data/raw/STARCOP/` are ready locally before starting Task 2.
- Next exact action: Push `arnav/task1-smoke-verify` and open a PR into `main`; once manifests and data are ready, run Task 2 (`threshold_baseline.py` and `--overfit-subset 4` sanity check).
- Help needed from: Team Leader (review and merge `arnav/task1-smoke-verify` PR); Madhav (confirm frozen `manifests/manifest.csv` and `manifests/splits.csv` are ready for Task 2).


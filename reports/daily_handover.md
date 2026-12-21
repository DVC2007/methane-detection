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

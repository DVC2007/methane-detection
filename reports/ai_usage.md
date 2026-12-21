# AI assistance record

AI may explain concepts, suggest structure, generate small code drafts, write tests, improve wording, and help debug reproduced errors. Students must decide the research question, dataset suitability, labels, preprocessing, evaluation design, and interpretation. Never ask AI to invent measurements, citations, data sources, model performance, or field observations. Verify generated code with tests and a small manual example. Do not paste credentials, personal information, or restricted data into AI tools.

## Entry template

### YYYY-MM-DD — Short description

- Person:
- Tool:
- Prompt or purpose:
- Files affected:
- What AI suggested:
- What the student changed or rejected:
- How it was verified:
- Remaining risk:

### 2026-12-21 — STARCOP data card verification and hygiene checklist

- Person: Madhav Mishra
- Tool: ChatGPT
- Prompt or purpose: Help inspect STARCOP dataset documentation and reader implementation, verify documented metadata and preprocessing behavior, and draft a data hygiene checklist.
- Files affected: data/README.md, reports/daily_handover.md
- What AI suggested: A five-point checklist covering raw-data protection, NaN/Inf sanitization, CRS verification, binary mask validation, and flight split leakage.
- What the student changed or rejected: Reviewed the suggestions against the actual repository code and retained manual verification requirements where automatic enforcement was absent.
- How it was verified: Inspected .gitignore, src/data/reader_starcop.py, and src/data/build_manifest.py.
- Remaining risk: Actual raw scene mask values and CRS consistency have not yet been manually inspected. Tests are pending.


# hrafm-1.4 – Mic-Hackathon 3, Challenge 1.4 (TU Wien team: Swathi Dutt, Muhammed Musthaq)

Goal: determine molecular structures (atoms + connectivity, esp. slightly out-of-plane side groups) from
HR-AFM frequency-shift (df) images and tunnelling-current (I) maps, with statistical confidence.
Challenge owners: Percy Zahl (BNL), Eric Altman (Yale). Submission: Thu 17 Dec 2026.

## Layout
- `src/hrafm/` – io (GXSM .nc, PNG), analysis (scan window, LoG, matching, crop location), simulate (ppafm),
  rank (physics ranking), generate (v22 candidate generator), agent (Claude agent + tools), evaluate (metrics),
  cost_guard (token budget ledger), models (model roles).
- `scripts/` – build_benchmark.py, run_eval.py (main harness), oracle_rank.py, split_cdxml.py, inspect_nc.py,
  show_segmentation.py, benchmark_report.py (Muhammed).
- `data/raw/HRAFM-exp-images` – symlink to Zahl's data (git-ignored). Zahl's PNG crops `*-FreqXLogr*.png` are
  expert crops, LoG-filtered; `afm-scores.json` gives per-image verdict (good/close/far) and pixel size dx.
- `references/` – known_molecules.csv (exact refs), pitch_structures.csv (Zahl's CDXML, NOT ground truth:
  carbon cores only), benchmark_cases.csv (dev/test split), label_fixes.csv (manual fixes), elements.json.
- `results/eval/<run>/` – predictions.jsonl, per_case.csv, summary.md/json, reliability.png.

## Rules
- Never commit `.env`, `config/pricing.json`, `data/raw/`, zip files or `*.crdownload`. Check `git status` first.
- Every Claude API call goes through `cost_guard.Guard` (budget ledger). Do a `--dry-run` before paid runs.
- Run `pytest -q` after every code change; keep all tests green. Add a test for new behaviour.
- Keep old behaviour as baseline behind flags (e.g. `--generator`); don't silently change scoring.
- Scoring: exact refs = exact structure (InChIKey); expert refs = carbon core only (Zahl). Report CIs; never
  claim accuracy beyond what the cases support. Expert = agreement with Zahl, not truth.
- Don't tune on the test split. Dev for tuning, test for reporting.

## Key commands
- `make benchmark` – rebuild references/benchmark_cases.csv
- `python scripts/run_eval.py --predictor agent [--generator] --split dev --kinds exact --per-folder 2 --quality data/raw/HRAFM-exp-images/afm-scores.json --name <run>`
- `python scripts/oracle_rank.py --per-folder 1` – physics-only check (no API)
- `make split-cdxml CDXML=data/raw/HRAFM-exp-images/CPTsample/CDXMLs`

## Status (16 Dec evening)
- Physics oracle: true structure ranked 1st in 2/3 known molecules, 2nd in 1/3 (TOAT-Cl-2Br lost to TOAT).
- Claude-only proposals: 0/3 exact (m1c); weak link = candidate generation -> v22 generator (`--generator`).
- Current map is located in Zahl's crop and given to the agent (v21); evidence labels + abstention in output.
- Open: m3_generator result, side-group per-site table, expert benchmark (13 scans), calibration, per-molecule
  Clopper-Pearson stats, meteorite runs (best folders: Meteorite-04, 02b, 05, 03, 02), slides.

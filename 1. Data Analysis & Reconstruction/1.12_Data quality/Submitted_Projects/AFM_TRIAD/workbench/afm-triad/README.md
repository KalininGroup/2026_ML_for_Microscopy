# AFM TRIAD Workbench v1.0.0

Local, offline scientific workbench for Microscopy Hackathon 3 Challenges **2.10** (SIMULATE), **1.12** (ASSESS) and **1.14** (RECONSTRUCT). The workbench is an integration layer; it is not a fourth research project and has no platform-level poster.

## Use the portable build (Windows x64, recommended for reviewers)
1. Download `AFM-TRIAD-Windows-x64-Portable.zip` from the v1.0.0 GitHub Release.
2. Extract to any writable folder (paths with spaces are supported).
3. Double-click `AFM-TRIAD.exe`. No Python/Node.js install, API key, or internet connection is needed. The server binds to loopback only (127.0.0.1).
4. Close cleanly via **About & limitations → Quit AFM TRIAD** (or use the shutdown control) so the local process exits.

Bundled demo inputs in the app (`demo/assess_demo.npz`, `demo/reconstruct_demo.npz`, synthetic SIMULATE nominal) are **synthetic software demonstration inputs and are not experimental data**. Real, authorized Nanosurf `.nhf` files can be loaded in ASSESS and RECONSTRUCT (the interactive RECONSTRUCT upload path uses a small training subset and is a demonstration procedure, not the full grouped study).

## Run from source (Python 3.11)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ..\..\requirements.txt
.\.venv\Scripts\python.exe -m pip install -e ..\..\shared-tools\afm_nhf_io
.\.venv\Scripts\python.exe launcher.py     # serves the local UI on 127.0.0.1 and prints the chosen port
```
Expected workspace layout: `shared-tools/afm_nhf_io` next to `workbench/afm-triad` and `challenges/` (as in this repository).

## Modules
| Module | Challenge | Reuses | Notes |
|---|---|---|---|
| SIMULATE | 2.10 | `challenges/challenge-2.10` configs/engine logic via `triad_core.py` | 160×160 in-app preview raster (standalone study uses 256×256 full raster); synthetic illustrative parameters |
| ASSESS | 1.12 | quality scoring/calibration configs (`configs/quality/`) | Loads real NHF scans or bundled synthetic demo `.npz`; cohort-median calibration |
| RECONSTRUCT | 1.14 | reconstruction pipeline and selected trained artifacts | Real NHF upload mode is a small-subset demonstration; full grouped study lives in `challenges/challenge-1.14` |

Every module can export CSV/JSON figures/tables and a self-contained HTML scientific report; exported artifacts were opened and checked during acceptance.

## Tests
- `tests/acceptance_test.py` — portable acceptance harness (43/43 PASS on the final ZIP extracted under a fresh path with spaces with restricted PATH; loopback-only; all modules; numerical consistency against standalone values; exports; validation errors; clean shutdown).
- `tests/run_environment_benchmark.py` — Environment A (source launcher) vs Environment B (frozen portable exe) 3-run sequential benchmark with actual NHF inputs + synthetic SIMULATE; 18/18 runs ok, A==B numerically exact.
- `tests/cors_file_server.py` — helper used only to serve exported local HTML for visual evidence capture; not part of the app.

## Evidence and reports
See repository `reports/` and `presentation/`:
- `TRIAD-WORKBENCH-EXECUTION-REPORT.md` / `.pdf`
- `TRIAD-ENVIRONMENT-COMPARISON.csv`, `TRIAD-MODULE-VALIDATION-SUMMARY.csv`
- `TRIAD-SCIENTIFIC-CONSISTENCY-REPORT.md`, `TRIAD-PORTABLE-ACCEPTANCE-REPORT.md`, `TRIAD-MODEL-EXECUTION-AND-FAILOVER-LOG.md`

## Known limitations (must be disclosed with any use)
- **Genuine clean Windows VM/Sandbox test: NOT TESTED.** No Sandbox/VM was available without elevation/installation; restricted-PATH portable runtime testing is separate evidence and is not equivalent.
- SIMULATE in-app preview is 160×160 vs standalone 256×256; only synthetic illustrative parameters.
- Interactive RECONSTRUCT uploaded-NHF mode is a small-subset demonstration procedure, not the full grouped held-out study.
- No voiceover audio file was recorded for the presentation; subtitle timings are provisional.
- Raw NHF datasets are not redistributed (redistribution permission unestablished); only synthetic demo inputs are bundled.

## Third-party notices
See `packaging/README.txt` and `packaging/THIRD-PARTY-NOTICES.txt`. Runtime libraries retain their own licences. No API keys or credentials are included.

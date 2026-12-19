# Source code guide

## Command-line scripts (`src/`)

| Script | What it does | Main inputs → outputs |
|---|---|---|
| `run_afm.py` | Runs the AFM correlative pipeline on one or more fields | `PIGEON_DATA` → `<out>/<field>/`, `REPORT.md` |
| `export_afm_to_eds.py` | Puts AFM height from one field onto the native EDS grid | AFM field + EDS registration NPZ → `Brass_team_inputs/` |
| `run_brass_preview.py` | End-to-end brass run: EDS checkpoint, AFM, two AFM placements, EDS-informed plans, unified map, manifest | raw data or checkpoint → `results/brass` |
| `run_request_planner.py` | Turns a supported request into a frozen ROI plan, optionally revealed afterwards | brass run → `results/request` |
| `report_eds_evidence.py` | EDS-only evidence for each planned ROI, independent of AFM coverage | brass run + plan → CSV |
| `run_adaptive_replay.py` | Budgeted conditional replay of the frozen plan | plan → `results/replay` |
| `run_replay_viewer.py` | Offline HTML step-through of a replay, checked against a rerun | plan + replay → HTML |
| `run_measurement_benchmark.py` | Budget-matched comparison of selection policies | brass run → `results/benchmark` |
| `run_material_planner.py` | Native-channel planning previews for polymer and wire fields | AFM baselines → `results/material` |
| `run_pigeon_assistant.py` | Local web UI (127.0.0.1:8765) for human review of the planners | runs above → `results/assistant_runs` |

## Package `afmflow` (`src/afmflow/`)

| Module | Responsibility | Key names |
|---|---|---|
| `config` | Per-field channel roles, file paths and parameters | `FIELDS`, `DEFAULTS` |
| `io` | Loading images/arrays with JSON sidecars, scan geometry, unit conversion, dataset discovery | `Grid`, `load`, `resolve_base`, `same_grid` |
| `core` | All sample-agnostic processing: levelling, noise, features, registration and its check, decisions, stability, BSD geometry, entropy tiles, landmarks | `level`, `detect`, `match_register`, `registration_check`, `registration_flag`, `decision_table`, `stability`, `bsd_geometry` |
| `pipeline` | Orchestrates one field and writes its outputs | `run_field`, `registration_evidence_provenance` |
| `report` | One function per figure; each saves a PNG and closes it | `decision_fig`, `alignment_fig`, … |
| `eds_bridge` | Area-weighted AFM → EDS-cell resampling with coverage | `load_afm_field`, `load_eds_grid`, `afm_to_eds_grid` |
| `brass_preview` | Matches AFM and EDS candidates under both placements; unified decision map | `match_candidates`, `plot_decision_map` |
| `request_planner` | Request parsing, ROI selection, post-hoc reveal | `parse_request`, `plan`, `reveal_plan` |
| `adaptive_replay` | Credit-budgeted conditional replay with input hashing | `replay`, `validate` |
| `measurement_benchmark` | Policy benchmark on common retrospective support | `benchmark`, `select` |
| `material_planner` | Field-specific channel policies for non-brass samples | `POLICIES`, `score_channels`, `rank_regions` |

Conventions: lengths in µm unless a name ends in `_nm`; a transform `T = (sx, sy, tx, ty)` maps AFM pixels to
reference pixels as `ref_px = s · afm_px + t`.

## Other folders

| Path | Content |
|---|---|
| `examples/synthetic_demo.py` | Data-free planning example |
| `tests/` | Unit, contract and (marked `data`) field tests |
| `AFM_test/afm_out_pipeline/` | Committed example output for all fields |
| `EDS/` | Brass EDS processing (peaks, phases, EDS↔SEM registration, ML, planning), executed by `run_brass_preview.py` |
| `Figures/` | Brass figures used in this documentation |
| `docs/` | This documentation |

Full signatures and docstrings: {doc}`api`.

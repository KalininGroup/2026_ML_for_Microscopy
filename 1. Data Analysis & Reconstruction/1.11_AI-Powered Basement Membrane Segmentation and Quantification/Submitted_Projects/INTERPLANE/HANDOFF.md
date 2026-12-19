# Handoff

Updated 2026-12-17. The recorded demo and its results are in [design/DEMO.md](design/DEMO.md). Scope is in [design/SCOPE.md](design/SCOPE.md), the harness
contract in [design/CONTRACT.md](design/CONTRACT.md) and the user's decisions in
[design/DECISIONS.md](design/DECISIONS.md).

## Verified (tested on this machine)

| What | Evidence |
|---|---|
| Source readers | All 13 manifest TEM fields: array SHA-256 and NeXus nm calibration. All 8 SBF-SEM files (0025–0031 plus the 0031 drawing): file SHA-256, 4068 × 4638 at 7 nm |
| Encoder | Final-block tokens bit-identical to the earlier cache (T05). Blocks 6 and 12 extracted in one pass on the stride-112 grid, about 90 s per field on CPU |
| W+E overlap heads | `python -m interplane reproduce linear`: all 9 fields match the recorded Dice exactly; five-region **43.5856%** |
| Joint centerline heads | `python -m interplane reproduce joint`: all 9 fields match exactly; five-region **48.8068%** (precision 54.61%, recall 53.23%) |
| Harness contract | `tests/test_harness.py`: roles, order, budgets, request → approve, dispute and discovery consultations, indeterminate closure, numeric-rule validation, freezing, ledger hash chain, MCP listing and errors |
| SBF-SEM evidence | `evidence` verb: translation registration of all 7 native planes (peak z 59–84), run lengths of the 0031 drawing, fragment floor 476 nm (runs below hold 1.6% of 98.4 µm) |
| Correction registry | `config/corrections.json`: hysteresis, minimum size, retraining with SBF-SEM 0031, each with its citation; propagated labels behind a switch (off). Anything else is refused (`tests/test_reliability.py`) |
| Study loop | `corrections`, `evidence`, `trial` (training folds only, budgeted, headed, live `progress` events), `submit_rule` (only passing trials; freeze, then held-out once per digest). One ledger per study: `.state/harness/<study.id>.sqlite` |
| Retraining | `interplane/training.py`: rule and control both retrained per fold through the same code (134 s per fold on CPU), content-addressed cache |
| 2D → 3D → 2D verbs | `uncertainties` (recurring problems from predictions: 1,069 of 1,159 pieces < 1 µm), `sbf_sites` (15 gaps, 8 short runs in the 0031 drawing), `follow` (site → registered plane, harness-derived outcome; registration sign checked on plane 0029: 0.82 vs 0.69 with the sign reversed), `literature` (Valency MCP Bond through the Codex CLI; refuses local ids), `report_discovery`, `apply_to_collection`. Unit-tested and smoke-tested on real data; not yet in a recorded run |
| Collection | All 46 TEM fields registered (`scripts/register_collection.py`): array SHA-256 and NeXus calibration; 33 new fields have role `unannotated` |
| Morphology | `interplane/morphology.py`: length, thickness (image FWHM every 200 nm), interruptions, continuity per field; `tests/test_morphology.py` |
| Held-out results | Hysteresis 0.5 · 476 nm: Dice 48.81 → 49.36% (+0.55 pp); 476 nm alone: 47.87% (−0.94). Both cut interruption error against the drawing from 16.7 to 1.6–1.7 per 10 µm. T40 worsens in both (DEMO §6) |
| Live autonomous runs | Headless Claude Code, study tools only: `registry-2` (883 s, live retraining), `registry-4` (63 s), `registry-5` (47 s), all recorded (DEMO §5) |
| Interfaces on 8788 | `/` dashboard, `/microscopy` workspace (Import, native tiles, Segmentation and Correction overlays), Study view (Start run, live agent steps, trials with verdicts, held-out measurements, ledger), `/presentation/`; checked in Chrome |
| Triage | Runs on full fields with held-out joint segmentation; profiles at native pitch ([CONTRACT §8](design/CONTRACT.md) for results) |

## Not yet working or not yet verified

1. **Calibrating the classes (blocks actionable cases).** The uncalibrated
   criteria give mostly `multilaminated` or `unclassified` at fine pitch and
   `indeterminate` at coarse pitch. To fix this, scale the profile window and
   smoothing to the segmented membrane width in nm, then calibrate thresholds
   per pitch on training-region drawings.
2. **Per-site 3D engine:** study runs navigate the block with `sbf_sites` and
   `follow` (`interplane/navigate.py`). The case-level verbs that would match a
   TEM site to SBF-SEM counterparts (`counterparts`, `step`) still return
   *not available*: TEM and SBF-SEM are different samples.
3. **T40/T46 regression:** both submitted corrections remove faint true membrane
   in T46. No registered correction fixes it yet (see DEMO §6).
4. **46-field collection:** registered. Tokens for the 33 new fields are being
   encoded; `apply_to_collection` needs them before it can measure every field.
5. **Retraining reproduces the saved heads to 0.002 Dice points, not bit for bit**
   (48.805% vs 48.807%), so a retraining trial is always compared with a
   control retrained in the same run.
6. **Navigation head:** neighbouring SBF-SEM planes are segmented by a head trained on the nine
   annotated TEM fields plus the 0031 drawing; within 0031 it marks membrane across most drawn gaps,
   so a "closed" gap can also mean the drawing stopped, not that the sheet continues.
7. **Propagated labels:** the switch exists and is refused while off; the
   propagation itself is not implemented.
8. **UI:** dispositions are in [design/UI_AUDIT.md](design/UI_AUDIT.md). Not yet
   ported: Method and Challenge pages, research areas and literature, Studio 3D.
   The presentation's TEM chapters still use the earlier display crops.
9. **Demo media** (`design/demo/`) is git-ignored: it shows unpublished NOMAD
   images. Earlier recordings are kept under `.state/archive/demo-*`.
10. **CI:** the rewritten workflow has not run on GitHub yet.

## Commands

```sh
uv sync --locked
uv run python -m interplane fetch --sbf          # verify or download sources and encoder weights
uv run python -m interplane encode               # tokens for the 9 marked fields
uv run python -m interplane reproduce joint      # exact reproduction check
uv run python -m interplane import-lung          # register the verified lung subset in the workspace
uv run python -m interplane serve                # http://127.0.0.1:8788/ dashboard, /microscopy, study
uv run python -m interplane mcp                  # model verbs over MCP (used by .mcp.json)
uvx --with playwright python scripts/record_demo.py --trials 4  # start a live run and record it
uv run python -m interplane pending              # researcher: open consultations and requests
uv run python -m interplane case answer '{"consultation":"q-…","choice":"fused","note":"…"}'
uv run pytest -q
python scripts/check_docs.py
```

## Local state (`.state/`, git-ignored)

`inputs/nomad/` (TEM_nxs_files, SEM_nxs_files), `weights/`, `tokens/` (about
360 MB per field), `runs/` (score maps, retraining cache, agent runs per study), `harness/<study>.sqlite`
(one ledger per study), `archive/` (earlier ledgers and recordings). `features/` holds the earlier stride-224 cache and is no
longer needed, since `tokens/` supersedes it.

## History

This repository's earlier workspace (SBF-only tracking on crops) is kept
byte-for-byte in `archive/`. The harness was developed in
`basement-membrane-segmentation` (package `bmseg`) and moved here as the
`interplane` package on 2026-12-17. That repository keeps its interfaces, which
are being rerouted to this service.

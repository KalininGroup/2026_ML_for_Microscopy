# Running guide

All commands run from the repository root with the virtual environment active and `PIGEON_DATA` set
(see {doc}`installation`). Every runner prints `--help`.

## 1. AFM correlative pipeline — `src/run_afm.py`

```bash
python src/run_afm.py --check                       # only verify that every field's data is found
python src/run_afm.py --fields brass --fast         # quick run of one field
python src/run_afm.py --out afm_out_pipeline        # all five fields -> REPORT.md + figures
```

| Option | Meaning |
|---|---|
| `--root PATH` | dataset root (default: `$PIGEON_DATA`) |
| `--fields ...` | any of `brass polymer_fine polymer_broad wire_afm wire_700um_survey` (default: all) |
| `--out DIR` | output folder (default `afm_out_pipeline`) |
| `--fast` | skip the slow BSD-geometry and landmark steps |
| `--check` | check data paths, then exit |
| `--fail-fast` | stop at the first failing field |

**Exit codes:** `0` all fields ran · `1` a field failed (see `<out>/<field>/error.log`) · `2` data not found.

Output: `<out>/REPORT.md`, `<out>/summary_all_fields.csv`, and one folder per field (described in {doc}`pipeline`).

## 2. Brass end-to-end preview — `src/run_brass_preview.py`

Runs AFM + EDS together in a new folder and never overwrites existing results.

```bash
# from raw data (builds a fresh EDS checkpoint inside the run folder)
python src/run_brass_preview.py --root "$PIGEON_DATA" --eds-root "$EDS_ROOT" \
  --prepare-eds --historical-offset-um 1.62 -0.23 --out results/brass

# or reuse an existing EDS checkpoint and AFM field
python src/run_brass_preview.py --root "$PIGEON_DATA" --eds-root "$EDS_ROOT" \
  --afm-field afm_out_pipeline/brass --out results/brass
```

Inspect `run_manifest.json`, `unified_decision_map_preview.png`, `candidate_match_sensitivity.csv` and `plan05/`.

## 3. Measurement planning on brass

| Step | Command |
|---|---|
| Freeze a request plan (then reveal) | `python src/run_request_planner.py --run results/brass --out results/request --request "Find Cu-rich regions with notable surface relief and recommend where to measure roughness" --budget 5 --exploration 2 --reveal` |
| EDS-only evidence for the plan | `python src/report_eds_evidence.py --run results/brass --plan results/request --out results/eds_evidence.csv` |
| Budgeted conditional replay | `python src/run_adaptive_replay.py --plan results/request --credits 10 --eds-cost 1 --afm-cost 2 --out results/replay` |
| Offline HTML viewer of the replay | `python src/run_replay_viewer.py --plan results/request --replay results/replay --out results/replay.html` |
| Budget-matched benchmark vs. baselines | `python src/run_measurement_benchmark.py --run results/brass --budget 5 --random-repeats 1000 --seed 42 --out results/benchmark` |

The plan and its SHA-256 hash are written **before** any measured evidence is revealed, so the reveal cannot change the
selection. Details and interpretation: {doc}`PIGEON_QUICKSTART` and {doc}`PIGEON_EVIDENCE`.

## 4. Other materials and the local assistant

```bash
for field in polymer_fine polymer_broad wire_afm wire_700um_survey; do
  python src/run_afm.py --fields "$field" --out "results/transfer_baseline/$field" || break
done
python src/run_material_planner.py --root "$PIGEON_DATA" --baseline results/transfer_baseline \
  --field all --budget 5 --out results/material

python src/run_pigeon_assistant.py --root "$PIGEON_DATA" --baseline results/transfer_baseline \
  --brass-run results/brass --out results/assistant_runs     # open http://127.0.0.1:8765, stop with Ctrl+C
```

## 5. Tests

```bash
python -m pytest -q -m "not data"   # software tests, no data needed
python -m pytest -q -ra             # adds the five field tests (needs all packages under PIGEON_DATA)
```

The field tests use `--fast` processing, so BSD geometry and landmarks are skipped; check the skip count.

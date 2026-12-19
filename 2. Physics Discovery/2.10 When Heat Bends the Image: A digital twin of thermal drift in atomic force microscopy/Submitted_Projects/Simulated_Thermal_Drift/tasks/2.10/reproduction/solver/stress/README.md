# Extra stress test of the frozen 2.10 correction

**Extra test run AFTER the final result. Simulation only: nothing was tested on a real instrument.**
It does not replace the headline (108 to 6.3 nm) and the correction was not changed or retuned. Rules, sizes and decision words were written in [PLAN.md](PLAN.md) before the final run; the code is frozen in [FREEZE.txt](FREEZE.txt) (hash of `PLAN.md`, `sim.py`, `core.py`, `stress.py`, `analyze.py`, `twin.py`, `worlds.py`, `estimators.py`); the final run was made once. The full account is [REPORT.md](REPORT.md), facts for the paper in [FACTS_FOR_PAPER.md](FACTS_FOR_PAPER.md).

"swarm210" in `PLAN.md`, `REPORT.md` and code comments is the working name of the original frozen first test (`../final.py`, `../FREEZE.txt`). `PLAN.md` and the code are frozen byte for byte, so these words were not edited.

## Run it

One entry command for the whole 2.10 package, from the folder above this one:

```sh
uv run reproduce.py     # about 15 s. Includes everything below.
```

Its stress part (`python3 stress/rebuild.py`, `stress/repro.py`, `stress/verify.py`, about 8 s together) does this and writes this:

| Step | What it does | Writes |
|---|---|---|
| `rebuild.py` | checks that the frozen files still hash to `FREEZE.txt` and that `twin.py`, `worlds.py`, `estimators.py` equal the originals of the frozen first test; rebuilds all tables from the saved summary; redraws the figure | `results/tables.md`, `fig_stress.png` |
| `repro.py` | replays the ORIGINAL setting (same seed, 40 instruments, 3 calibration runs, 4 programmes) with the original simulator: 108.0 and 6.31 nm, equal to the saved replay and to `../results/final_summary.json` | `out/repro_rerun.json` |
| `verify.py` | 8 checks of the new simulator (no break equals the old simulator, independent solver, energy balance, 1D chains, mesh change, idle instrument, offset, lag) | `results/verify.txt` |

**Do not run `python3 stress.py final`.** It would run the whole final test again (84,320 rows) and write `results/final_cases.csv`. That file (14 MB, sha256 and row count in `results/final_cases_NOT_INCLUDED.txt`) is not part of the package; the saved summary `results/final_summary.json` was computed from it with `analyze.py` and checked to be byte-identical when rebuilt.

## What it shows (all from `results/final_summary.json`; 40 instruments x 4 temperature programmes = 160 scans per row, scan at the start of a temperature hold)

- **Replay of the headline:** 108.0 nm without correction, 6.31 nm with it. The new unbroken control on 40 other random instruments: 124.6 [108.0, 141.8] to 6.0 [4.9, 7.2] nm.
- **Holds for realistic physics changes** (error at most about twice the control): heat links and expansion changing with temperature 6.2 nm (three times stronger 8.0, six times 11.2), radiation and convection 5.6 (three times the area 4.9), drifting room 8.1 (strong 11.2), warm start 9.9 nm (30 min rest), many small pieces instead of lumps 6.0 / 5.8, heater pick-up and constant offsets 6.0 to 10.7. All together: 10.0 nm, DEGRADES (median 10.5 % of the drift left, just over the 10 % limit).
- **Breaks when the sensors change after calibration:** lag of the main sensor appearing after calibration 5 s: 15.8 nm, 10 s: 31 nm, 20 s: 61 nm (all DEGRADES), 40 s: 111 nm (BREAKS, no correction 125 nm); all four sensors 60 s: 157 nm, worse than no correction. If the lag was present during calibration: 8.2 nm (one sensor), 23 nm (all four).
- **Loses on accuracy to re-visits that cost extra time per scan, needs no calibration:** control, correction 6.0 nm at 0 s extra per scan against 2.05 nm for re-visits every 64 s interpolated after the scan (+180 s per scan) and 1.22 nm for waiting 10 min then 2 re-visits (+640 s). It beats waiting 10 min alone (16.7 nm, +600 s), 2 re-visits with a straight line (45.6 nm, +40 s) and live re-visits (35.3 nm, +180 s).
- **Calibration costs 3.15 h of instrument time once** (mean 11,343 s of the three runs). Re-visit time (20 s each) is an assumption.
- Planned cases: 17 HOLDS, 4 DEGRADES, 1 BREAKS (words defined in `PLAN.md`).

## Limits

Sizes of the changes are my assumptions (reasons in `PLAN.md`). Only temperature holds, scans at the start of the hold. Sensor faults sit on the main sensor or on all four (a worst case, not a random one). Re-visits are ideal apart from 0.3 to 0.5 nm noise and the assumed 20 s. Two cases lie at the 10 % limit (M2: median 9.9 % left, HOLDS; A1: 10.5 %, DEGRADES). No creep, no tip wear. Part sizes and heat links of the twin are assumed round values.

## Files

`PLAN.md` (rules, written first) · `FREEZE.txt` · `sim.py` (simulator with the breaks) · `core.py` · `stress.py` (cases, runner) · `analyze.py` (decision words) · `twin.py`, `worlds.py`, `estimators.py` (copies of the originals) · `verify.py` · `repro.py` · `rebuild.py` · `fig.py` · `fig_stress.png` · `results/final_summary.json` · `results/repro.json`, `results/repro_cases.csv` · `results/verify.txt` · `results/tables.md` · `results/dev_*` were debugging runs on 12 other instruments and are not included.

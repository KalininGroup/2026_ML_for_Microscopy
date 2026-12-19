# Task 3.6 · Nanotube diameter distributions · reproducibility pack

<!-- release-reference -->
[Measured implementation and run instructions](https://github.com/pitfa19/mic-hackathon-3/tree/8884e4ff550541702a32f940514c6fdf3c54ba35/tasks/3.6-frane/solutions/frane) · [Offline evidence check](replay.py)

Simulation only. This pack recomputes the reported public-replay comparison from the 25 saved per-specimen errors. It does **not** re-run the imaging agent, simulator or organizer scorer. Python 3.10+ and the standard library are enough.

```sh
python3 replay.py        # no arguments; any working directory
```

Expected: the full 25-row table, the recomputed statistics below, then `PASS` and a scope statement. Any change to `evidence/rows.json` or to a recomputed value stops the script with `FAIL` and exit code 1, also under `python -O` (explicit checks, no `assert`).

## What the replay shows

Mean diameter-distribution Wasserstein error in nm (lower is better), organizer scorer values as saved, three decimals per specimen. One nonblind replay on the 25 public evaluation specimens; 60 s of simulated microscope time per specimen for the imaging estimators (computation excluded), zero for the log rule.

| Comparison (n = 25) | Log rule | v1 (images + log) | v2 (post hoc) |
|---|---:|---:|---:|
| Mean error | 0.430 (0.42964) | 0.152 (0.1524) | 0.169 (0.1688) |
| Median error | 0.290 | 0.089 | 0.110 |
| Paired reduction vs log, mean (SE) | — | 0.277 (0.083) | 0.261 (0.084) |
| Better / worse than log | — | 19 / 6 | 17 / 8 |

- v1 is worse than the log rule on S12, S14, S16, S18, S20, S21 (largest: S16 0.290 → 0.607, S12 0.010 → 0.237). v2 versus v1: 11 better, 12 worse, 2 tied.
- Excluding S15 and S24 (opened in full by an earlier agent), n = 23: 0.391 versus 0.158, 17 better, 6 worse.
- The three largest gains (S15, S1, S9) make up 49% of the total; without them the mean reduction is 0.162 nm.
- Saved paired bootstrap range for v1 versus log: 0.124–0.441 nm. It is **recorded, not recomputed** (the bootstrap seed is not saved). The standard error above is recomputed.
- All 25 individual errors are printed by the script and stored in `evidence/rows.json`.

Saved summaries only (no per-specimen rows in this pack; the script checks them for internal consistency): 27 training recipes with six tuning cases excluded, 200-point local scorer — own images alone 0.551, log alone 0.502, combined v1 0.172 nm. 1000-point sensitivity, nominal / coefficient 10% high / 10% low — log 0.503 / 0.896 / 0.748, v1 0.171 / 0.663 / 0.584, v2 0.193 / 0.428 / 0.316 nm.

**Separate zero-image control (Fabijan).** Rescaling a catalyst-only prior is reported to reduce mean error from 0.867207 to 0.566006 nm (−0.301201, 15 better, 10 worse, 25 public specimens) with no images. It is printed as a reported control only: its per-specimen score files were not located, pairing and scorer identity with the rows above are unverified, so it is neither pooled nor ranked against them, and no part of the difference to 0.566006 is an imaging gain.

## Limitations

- **Not blind.** The recipes are public; S15 and S24 were opened in full earlier.
- **Log-line assumption.** Both the baseline and v1 read the first recipe line (reactor log) as lab knowledge without separate organizer confirmation. If that use is disallowed, both log-based comparisons lose eligibility; no image-only public result exists.
- **Fitted prior.** The proportional form (median main diameter ≈ 0.85 × catalyst size) was chosen after inspecting all 33 training recipes and fitted on all 33 for the replay (the other 32 in training comparisons). It is a property of this generator, not experimentally validated. A 10% too-high coefficient raises v1 error to 0.663 nm on the 27 training recipes.
- **v2 is post hoc.** It followed inspection of results and its allowed loss was doubled from 0.02 to 0.04 nm after the first choice failed; v1 stays primary.
- **Imaging.** Magnification, exposure, focus, survey pattern and the 60 s budget were set by hand. Lone tubes below 1 nm are mostly missed, one specimen varies by about 0.20 nm between runs, and length is unreliable.
- **Image dependence is not isolated.** The log rule and v1 differ in inference as well as inputs; no public image-substitution test exists.
- **Scope.** Simulation only; no hidden test, real microscope, repeatability or time-optimality result. The score measures neither acquisition time nor length.

## Full code versus offline replay

| | Offline replay (this folder) | Full code (not in this folder) |
|---|---|---|
| Content | `replay.py`, saved numeric errors, digests | frozen agent and estimators (`tem36/frozen/`), `organiser_run.py`, recipe and scope wrappers |
| Needs | Python 3.10+ | Python 3.11+, NumPy, SciPy, Matplotlib; for live imaging the `temtwin` simulator wheel built from tem_sim and the public training folder from tem_cnt_data; the organizer scorer |
| Reproduces | The arithmetic of the reported comparison | New estimates for a folder of specimens (`organiser_run.py --train --specimens --out`, default v1) |
| Status | Verified in an isolated copy | Not re-run in this review. A fresh install and live run are unverified |

## Source availability and redistribution gaps

Status: full source exists in the owner's local release folder but **nothing is published here**; no public repository link is recorded, and the owner's own review items are still open.

1. **Licence of the code.** No licence for the agent code is recorded. The live path imports the GPL-3.0-or-later `temtwin` wheel (tem_sim) and uses data from tem_cnt_data (also GPL-3.0-or-later per the release notes); whether a combined distribution needs GPL terms is an owner and licensing decision.
2. **Not bundled, so not reproducible from this folder alone:** simulator, organizer scorer, the 33 training recipes, public specimens, raw measurements and the training tables behind the control rows.
3. **Per-specimen rows missing** for the 27 training controls and the sensitivity grid; only summaries are saved in the public release evidence.
4. **Fabijan control:** the repository holds the script and a results note but no prior/scaled score files; pairing and identical-scorer claims are unverified, and the script needs the separate organizer kit.
5. **Log-use permission** was inferred, not confirmed by the organizers.
6. **Provenance still open:** earlier audit dates, software and AI credits, team names, approved links.

## Files

| File | Role |
|---|---|
| `replay.py` | Verifies the rows file by SHA-256, recomputes the statistics, prints PASS and scope |
| `evidence/rows.json` | 25 × 3 saved errors, saved summaries, reported-only control rows |
| `evidence/source-digests.json` | SHA-256 of the saved source files (not bundled) |
| `ATTRIBUTION.md` | Credits and open items |
| `SHA256SUMS.txt` | SHA-256 of every file here except itself (`shasum -a 256 -c SHA256SUMS.txt`) |

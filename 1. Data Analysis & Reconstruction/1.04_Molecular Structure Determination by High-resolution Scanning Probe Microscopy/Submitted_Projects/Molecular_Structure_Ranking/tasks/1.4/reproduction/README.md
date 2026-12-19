# Task 1.4 reproduction: molecular structure from AFM scans plus a formula (SIMULATION ONLY)

Everything here is derived from a **simulated** test of 12 molecules. No microscope images, raw photos, credentials or personal metadata are included.

## Replay (about a second, no install)
```
python3 replay.py
```
Python 3.10+ standard library only. No arguments, any working directory, no network, writes nothing.
It verifies the SHA-256 of `data/cases.csv` and `data/rows.csv`, recounts the result from 504 saved candidate rows, and prints `PASS` or `FAIL` (exit code 0 or non-zero). `python3 -O replay.py` behaves identically (no `assert` is used).

Expected last lines: 11 of 12 true molecules ranked first (exact 95 % interval 62 to 100 %); **10 of 12 with a credible fit** (misfit below 0.85); one poor fit (case 5, misfit 1.867); one miss (case 2, true molecule never simulated); controls chance 1.23, energy alone 1, picture alone 10.

## Files
| Path | What |
|---|---|
| `replay.py` | the replay |
| `data/cases.csv` | 12 cases: formula, SMILES of the simulated test molecule, estimated number of formula-compatible structures, id of the true candidate, search seconds |
| `data/rows.csv` | 504 scored candidates: image misfit `s`, xTB energy `e` (Hartree), combined score `j` (ranking uses `j`). Rounded for compactness (`s`, `j` to 8 decimals, `e` to 6); every place and count was checked identical to the unrounded source values |
| `tools/extract_rows.py` | optional: rebuilds the two CSVs from the unpacked release JSON files (not run by the replay) |
| `EVIDENCE.md`, `ATTRIBUTION.md` | claims with sources and limits; credits |

## What this replay shows and does not show
- Shows: the saved simulated scores are internally consistent with the headline counts, and the data files were not altered after packaging.
- Does not show: that the search or simulator produce those scores. It does not re-run ppafm, the candidate search or the energies.
- Tamper evidence: editing either CSV changes its digest and the replay fails. Editing `replay.py` itself cannot be detected from inside it; compare `replay.py` with the SHA-256 you were given with this bundle.

## Honest scope
- Test scans and fits come from the same simulator family (ppafm). This is not an accuracy on real scans.
- 12 molecules is a small sample; the 95 % interval (62 to 100 %) is wide.
- "Places" count only candidates that were fully simulated (2 to 175 per case), not every structure that fits the formula; the compatible-structure counts are estimates.
- Two cases (5 and 8) had only two allowed structures; the 11/12 includes them.
- Case 5 won with a poor fit (misfit 1.867), which is why credible is 10, not 11. Case 2 was a miss: a wrong molecule fitted well (misfit 0.24), so a good fit is not proof.
- Scores are not calibrated probabilities.

## Deeper-run recipe (not executed for this bundle)
1. Get the upstream simulation archive (`1.4-simulation.zip`, contains `release/`) and check it: `sha256sum -c SHA256SUMS.txt` inside `release/`. Digests in that file cover code, figures and results.
2. Recount from the original JSON: `python3 -m venv .venv; .venv/bin/pip install -r requirements.txt` (numpy, scipy, matplotlib, rdkit; pinned versions in the release, Python 3.12), then `.venv/bin/python code/check_results.py` (expects `CHECK PASSED`). To confirm the CSVs here, run `python3 tools/extract_rows.py <release_dir> <new_dir>` and compare digests with `data/`.
3. Re-run the search on one saved case: `pip install -r requirements-search.txt` (ppafm 0.4.1 compiles C++, plus tblite, pyopencl), `. code/env.sh`, `.venv/bin/python code/rank_one.py` (case 7, C16H10O; about 5 min first start plus about 1 min on an old laptop, under 400 MB).
4. Regenerating all 12 simulated cases needs `code/fresh.py`/`final.py` and test molecules from SMILES files of the RDKit repository (`code/real_mols.py`); the saved log shows 26 to 1295 s per case on the original machine. Expect hours, not minutes.

## Gaps
- Steps 2 to 4 were **not run** for this bundle; a clean dependency install is unverified in the source handoff too.
- The simulation scans (`.npz`) and figures are not in this bundle, so misfit values cannot be re-derived here.
- No real-scan evidence is claimed or included.
- Code licence, author/team, data credits and helper provenance are still to be confirmed by the owner.
- The paper was not compiled and no video exists in the source handoff.

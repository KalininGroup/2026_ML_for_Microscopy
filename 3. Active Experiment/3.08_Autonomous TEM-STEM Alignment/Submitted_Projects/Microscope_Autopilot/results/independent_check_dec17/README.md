# Independent score check and a candidate fix for the focus skill

Run on Dec 17, 2026, about 5:00 to 5:30 PM EST, in a separate cloud Linux workspace (not Franco's laptop).

## Setup

- Repository `francolinx/Microscope-Autopilot`, branch `scaffold`, commit `ae1c82c`.
- Kit `Advanced-EM/TEM-view-hackathon-2026`; simulator `Advanced-EM/TEM-view` at the pinned commit `54f8bba`, kit patch applied.
- Python 3.13.18, numpy 2.5.3, scipy 1.18.1, Node 22.23.5. Franco's laptop ran Python 3.14.4 and Node 26.8.1, so matching numbers also show the result does not depend on the machine.
- Scorer: the kit's own `challenges/02-auto-alignment/evaluate.py`, unmodified.
- The repository's test suite was also run here against the simulator: 36 passed, both with the committed submission and with the candidate fix swapped in.

Command shape:

```
TEMVIEW_ROOT=<TEM-view checkout> python evaluate.py submissions/tem_align.py --seeds 21-60 --out out.json
```

## What was confirmed

- Seeds 1 to 10 reproduce the build agent's numbers exactly: focus 94.6 (6.9 acquisitions), corrector 100 (41.4 acquisitions), leaderboard 97.3.
- The corrector scores 100 on every one of 40 fresh seeds (21 to 60), 26 to 72 acquisitions, mean 38.5. With seeds 1 to 10 that is 50 of 50 in these runs.
- The submission imports only `math`, `numpy` and `scipy.ndimage.uniform_filter`, and contains no call to `score`, `reveal` or `challenge`, no file, network or process access.

## What was found: the focus skill is less robust than the baseline

The build agent only ever scored the focus skill on seeds 1 to 20. On 100 fresh seeds it has two failures and six weak results.

| Focus and stigmation, seeds | As committed (`ae1c82c`) | Candidate fix | Kit baseline |
| --- | --- | --- | --- |
| 1 to 10 | 94.6 (93 to 98), 6.9 acquisitions | 93.9 (92 to 95), 6.9 acquisitions | 93.6, 9.0 acquisitions (build agent's run) |
| 11 to 20 | 94.5, 6.6 acquisitions (build agent's run) | 94.2 (94 to 95), 6.6 acquisitions | 93.8, 8.4 acquisitions (build agent's run) |
| 21 to 60 | 91.45; 39 of 40 succeed; seed 47 scores 0; seeds 28, 33, 57 score 82, 86, 89 | 94.12 (92 to 95); 40 of 40 | 93.58 (93 to 95); 40 of 40 |
| 61 to 120 | 93.17; 59 of 60 succeed; seed 104 scores 50; seeds 61, 76, 108 score 82, 84, 89 | 94.28 (90 to 98); 60 of 60 | 93.72 (93 to 95); 60 of 60 |
| 21 to 120 together | **92.48**, 98 of 100 succeed, 6.5 acquisitions | **94.22**, 100 of 100, 6.6 acquisitions (one seed needed 18) | 93.66, 100 of 100, 8.7 acquisitions |

Challenge 2 leaderboard number (mean of the two tasks):

| Seeds | As committed | Candidate fix | Kit baseline |
| --- | --- | --- | --- |
| 1 to 10 | 97.3 | 96.95 | about 47 (kit README) |
| 11 to 20 | 97.2 (build agent's run) | 97.1 | not run here |
| 21 to 60 | 95.8 | 97.06 (focus from the candidate run; the corrector code is identical and scored 100 on these seeds) | 46.8 |

So the claim "beats the baseline on focus" holds on the 20 seeds it was developed and checked on, and does not hold on 100 fresh seeds as committed. With the fix it holds on all 120 seeds run, by about half a point, with about 25 percent fewer acquisitions.

## Cause

Two things, both visible in a trace of seeds 47 and 28.

1. **The defocus knob clips at its limit.** In the traces a request for minus 160 nm read back as minus 150 nm. The skill assumed every requested move happened in full, so that Jacobian column was divided by the wrong step, the defocus gain came out about 12 percent low, and the joint correction overshot by a few nanometres (the 82 to 89 results).
2. **When it could not get three clean Jacobian columns it returned without aligning.** With large astigmatism on top of a large focus offset (seed 47: about 31 nm astigmatism, about minus 180 nm offset), every probe landed on a poor CTF fit, and the skill gave up and left the microscope about 190 nm out of focus (score 0).

## The candidate fix (`tem_align_candidate_fix.py`, diff in `candidate_fix.diff`)

Three changes to the focus half only. The corrector half is byte-for-byte unchanged.

1. After every move, read the knob vector back from the microscope and use what actually happened, in the Jacobian probes, in the search for a good fit, and in the correction steps.
2. Skip a probe whose knob barely moved because of clipping, instead of spending an acquisition on it.
3. If the joint fit gives up or ends on a fit it cannot trust, restore the knobs as found and run the kit's public baseline routine (credited in the code to TEM-view, used under the TEM-view hackathon licence). Worst case stays inside the 60-acquisition budget; the largest seen was 18.

Nothing was tuned on seeds: the changes follow from the two causes above. Seeds 21 to 60 were used to find the problem, seeds 61 to 120 were scored after the fix was written, and seeds 1 to 20 were scored last.

## Status

The fix is **not** in the repository. It was prepared and tested here so Franco can decide. To adopt it:

1. Replace `submissions/tem_align.py` with `tem_align_candidate_fix.py`.
2. Re-run `evaluate.py` on seeds 1 to 10 and 11 to 20 on the laptop and update the numbers in `docs/RESULTS.md`, `README.md`, `PROGRESS.md`, `docs/SUMMARY_microscopy.md` and `submissions/tem_align.md` (focus 93.9 and 94.2 in the runs here; leaderboard 96.95 and 97.1).
3. Say in the write-up that the first version failed on about 2 of 100 fresh seeds, why, and what fixed it. That is a robustness finding the jury's rubric rewards.

If the fix is not adopted, the write-up should still state the fresh-seed result for the committed version (92.48 on seeds 21 to 120, two failures) next to the development-seed result.

## Files here

- `tem_align_candidate_fix.py`: the full candidate submission file.
- `candidate_fix.diff`: unified diff against the committed file.
- `raw_scorer_output/`: the scorer's printed tables and JSON for every run above. Files named `original-` are the committed submission, `candidate-` the fix, `baseline-` the kit baseline; `-focus` means the run covered the focus task only.

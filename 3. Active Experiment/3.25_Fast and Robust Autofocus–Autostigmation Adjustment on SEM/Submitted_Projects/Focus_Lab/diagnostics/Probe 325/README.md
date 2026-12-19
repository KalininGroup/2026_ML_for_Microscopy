# SEM control · What happens when the first move uses a reconstructed probe?

[Two-page report](Probe%20report.pdf) · [Inspect the images and commands offline](Inspect.html) · [Analysis plan](Protocol.md) · [Run record](protocol.lock.json) · [Decision](results/decision.json)

Rohitdutt Pujari · FAU Erlangen · 16 December 2026 · Private supplement for Microscopy Hackathon 3, challenge 3.25

**The first move looked better with a simulated input.** At 3,424 starting positions we tested the same trained controller twice. In one run both focus probes were recorded images. In the other we replaced the outward probe at the same setpoint with a reconstruction for the first prediction only. The mean remaining error fell from **3.967 to 3.465 lattice steps**. Each of seven dates showed a decrease, though the size of that decrease varied considerably.

This answers a specific question about the controller’s first decision. A real instrument cannot supply a matching image for a simulated position beyond the recorded grid. We therefore moved the test **one layer inward**. Do not subtract these estimates from the earlier all-start results or infer a physical improvement from substituting a reconstruction.

## What was paired

1. Keep all 40 SEM-FASTGym V1.0 volumes. Start at focus ±(h − 1) with both stigmators strictly inside the cube of half-width h. The 13, 25 and 2 volumes of widths 7, 9 and 11 contribute 50, 98 and 162 positions apiece.
2. Fit the released beam model inside each volume, using its centre spectrum as the offline reference. A restricted image reader explicitly blocks all outer-layer reads during fitting and reconstruction. We checked 11,658 inner images, including 40 centre references. All 13,688 outer images were withheld from calibration. A separate reader checked recorded images and features against the previous study.
3. Retrain 64 extremely randomized trees on the other six dates, with the original settings and seed. Supply the original ordered focus pair or change only the outward descriptor in the regressor. The controller receives no absolute coordinates or boundary flag. The search cache keeps the original scores. Repeated visits use the same original responses. Later commands can differ because the controller reached a different state.
4. Calculate the absolute remaining offset on each of focus, X and Y, then sum the three. The effect is the simulated-input residual minus the recorded-input residual. A negative value means the first command landed closer. Outcomes use equal weights for starts within each volume, volumes within each date and the seven dates. Counts pool all starts. One grid step has different physical meaning across axes and fields.

## Primary finding

| Acquisition date | Volumes | Starts | Recorded | Simulated | Change |
|---|---:|---:|---:|---:|---:|
| 29 March | 7 | 350 | 2.240 | 2.071 | −0.169 |
| 3 April | 6 | 300 | 2.543 | 2.333 | −0.210 |
| 24 August | 2 | 324 | 6.123 | 5.818 | −0.306 |
| 27 August | 2 | 196 | 4.066 | 4.005 | −0.061 |
| 8 October | 7 | 686 | 5.606 | 3.566 | −2.041 |
| 29 October | 7 | 686 | 3.809 | 3.499 | −0.310 |
| 31 October | 9 | 882 | 3.382 | 2.963 | −0.420 |
| **Equal-date mean** | **40 total** | **3,424 total** | **3.967** | **3.465** | **−0.502** |

The sensitivity rule required a magnitude of at least 0.10 step, six dates in the same direction and sign stability after leaving out any date. All three conditions held. The cutoff is an exploratory research choice. The dates may share specimens. Neither the dates nor the thousands of paired starts support a claim about a new material.

* The first command changed at 2,015 starts (58.85%). Error fell at 1,263, rose at 546 and stayed equal at 1,615. In 206 cases the command changed but its total error stayed the same. The pooled median change is zero. The equal-date average absolute change is 0.894 step.
* The 8 October group contributed 58% of the sum of the signed date effects. Its removal reduced the mean change to −0.246. All leave-one-date-out results range from −0.576 to −0.246. The three volumes with a positive mean were 08, 14 and 36. Mean changes by axis were −0.177 for focus, −0.151 for X and −0.174 for Y.
* Equal volume weighting gives −0.585 step. Pooling starts gives −0.647. Those are different estimands. See the [complete table](results/overall.csv), [paired data](results/primary_pairs.csv), [volume](results/volume.csv), [date](results/date.csv) and [leave-one-date-out](results/leave_one_out.csv) files.
* Among 40 finite fits, the optimizer ended abnormally for volume 02. An identical refit reproduced the same warning and returned the same parameters. That does not establish convergence. The planned primary analysis kept it. Excluding that volume gave −0.496 step. See [the fit log](inputs/vol_02/audit.json).
* Four extra noise draws gave −0.507, −0.504, −0.514 and −0.507 step. Comparing simulated draw 1 against draw 0 changed 10.08% of commands under equal-date weighting, with a mean shift of −0.005 step. The five draws share their source images and calibration.

## After the first move

Both searches followed the same initial correction protocol. Exact stops require all three coordinates at the expert setting within 25 charged images. Valid budget stops count. Exits and timeouts fail. See [pooled totals](results/sums.csv).

| Search schedule | Recorded | Simulated | Change (pp) | Newly exact | Lost exact | Exits, recorded → simulated |
|---|---:|---:|---:|---:|---:|---:|
| Unit steps | 74.65% | 78.08% | +3.43 | 254 | 112 | 23 → 10 |
| Two then one | 67.17% | 71.62% | +4.44 | 346 | 183 | 187 → 27 |

On 3 April, both final rates fell despite the better average first move. For unit steps the final gain also reversed on 29 October. Dropping 8 October leaves +1.18 and +3.19 percentage points respectively. These secondary results cannot replace the original predeclared 25-image comparison.

**Exploratory ranking check.** On this subset, training-selected search alone scored 74.71% with dates equally weighted. The unit-step hybrid scored 74.65% on the recorded first pair and 78.08% after substitution. That apparent reversal starts from a difference of just 0.06 point. It disappears with equal-volume weighting (77.64%, 79.54% and 82.79% respectively). The comparison also changes the search schedule. It cannot establish a robust winner.

## How this relates to the original 25,346 starts

The [earlier trajectories](results/strata.csv) used the original default margin. The first pair can contain a synthetic probe on 5,808 focus-face starts. With equal volume weights, unit-step corrections gained 32.73 points on those starts and 15.98 points elsewhere. On the 4,162 starts two or more steps from every face, the unit-step pair instead lost 3.24 points and the coarse-to-fine pair lost 7.14. These groups differ in difficulty and distance to the expert. The layer profile cannot establish a cause.

A real initial probe pair did not remove the earlier schedule interaction. Within the 3,424 test starts, the difference between the paired schedule gains was 18.19 points with equal date weights before substitution. The simulated first input changed that difference by −1.02 points. This descriptive comparison leaves room for later synthetic frames and cached scores. It does not isolate a complete mechanism.

## Post hoc focus-direction check

The independent review flagged a direction reversal in volume 21. We looked through all 80 volume sides and found two where every recorded pair generated an outward focus command. They were the positive-focus sides of volumes 21 and 24, both acquired on 8 October. Across their 98 starts the recorded input produced 98 outward focus commands. The primary simulated input produced 90 inward and eight zero commands. None of the four other noise draws produced an outward focus command on these 98 starts.

![First focus commands in two selected volumes and the full comparison counts.](Focus%20moves.svg)

Across all 3,424 starts the number of outward focus commands fell from 260 to 41. **Removing the 8 October group leaves 35 versus 34 in 2,738 starts.** The visual example is unusual. The signed three-axis effect remained negative without that group. A first command moving outward in focus alone need not worsen the other two axes or prevent recovery by the end.

[Every side and draw](results/direction.csv) · [Named subsets and complements](results/direction_summary.csv) · [Counting script](direction.py). These are follow-up descriptions selected after viewing the results. The [direct image check](raw_check.py) read the dataset’s label index and original PNG files independently of both feature caches, rerendered draw 0 and matched all 6,848 primary commands. It uses the same feature function and learning algorithm. It is an implementation check, not an independent experiment.

## Scientific boundaries and next control

The reconstruction inherits structure from the starting image and uses a centre-referenced model. The observed change could involve shared structure, blur, correlated noise, or specimen-specific model mismatch. We have no measured counterpart for the first step outside the grid. We also lack a specimen map and hardware evidence. The result supports an input-sensitivity claim for the tested algorithm.

Use a separate test for target symmetry. Keep physical targets fixed while moving the supported observation windows. Match starts and travel costs and supply only recorded images. Include a competent geometry-only baseline with the same access to boundary information. A mere renaming of coordinates cannot remove the midpoint shortcut. Test any new controller on a disjoint specimen group before claiming generalization.

## Reproduce the checks

**Quick audit.** Extract the archive and run from its root using Python 3.12 or later. This requires only the standard library. The audit checks locked code and inputs, recomputes the signed differences from raw actions, replays movement paths and checks the decision.

```sh
python -I -B audit.py
```

The independent arithmetic check covers 3,424 paired starts, 41,088 trajectories (two schedules and six input settings) and 640 native simulator comparisons (four starts per volume × two schedules × two branches). The stored earlier per-start archives contain final receipts. The first jump was reconstructed from the pinned real features and controller, checked against the original jump function and independently computed from the trees. The unmodified replay matched every earlier final receipt for these two arms. The native sample also checked actual command paths, image hashes and terminal outcomes.

**Full replay.** Use the matching Travel Limits archive, revision `441d0c1`, Python 3.12.12, its `control-study/requirements.txt` and the [40 original volumes](https://doi.org/10.5281/zenodo.25042491). Point SEM_DATA at the directory containing volumes.csv. Use a fresh copy of the supplement scripts, input folder and lock in a new directory without a results directory. With PowerShell, replace the three example paths first.

```powershell
$env:TRAVEL_ROOT = 'D:\Studies\travel-limits'
$env:SEM_DATA = 'D:\Studies\sem_fastgym_v1'
$env:SEM_WORK = 'D:\Studies\margin-replay'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -I -B "$env:TRAVEL_ROOT\margin-study\cache.py"
python -I -B seal.py check
python -I -B run_pairs.py
python -I -B summarize.py
python -I -B layers.py
python -I -B audit.py
python -I -B audit_render.py
python -I -B raw_check.py
python -I -B direction.py
python -I -B direction_plot.py
python -I -B viewer.py
```

Stop on any error. The gate checks exact original cache and code hashes. A new platform, numerical library or cache build may differ. Never bypass these checks to claim byte identity. For a separate new calibration run, copy only the study scripts and Protocol.md into a new directory. Run prepare.py, then seal.py before run_pairs.py. The new timestamp is a reproduction record. It does not replace the original lock. The supplied audit_render.py separately reconstructs each of the 17,120 simulated draws and checks the image digest and feature vector. It repeats the flagged optimizer fit on volume 02. To rebuild the locked comparison, the original inputs are sufficient.

The original evidence lives in inputs/vol_*/ and results/. Input tables include exact coordinates, draw IDs, seeds and hashes. In result tables, draw −1 means recorded, 0 means the primary simulated draw, and 1 through 4 are repeat draws. The repeat01 row compares draw 1 with draw 0. The columns ending in _pp use percentage points. Other rates use fractions. The first action is shared by the two follow-up schedules. No motion is counted twice in the primary statistic.

[Source and methods](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) · [Renderer](https://github.com/zzy-kevin/SEM-FASTGym/blob/95d5048c8623050ba747a8a16940952c23c87350/sem_fastgym/oob_synth.py#L381-L395) · [Data credit](https://doi.org/10.5281/zenodo.25042491). Recorded images and reconstructed examples use Zhang et al., SEM-FASTGym V1.0 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This paired test followed the earlier SEM pilot. No physical microscope was operated.


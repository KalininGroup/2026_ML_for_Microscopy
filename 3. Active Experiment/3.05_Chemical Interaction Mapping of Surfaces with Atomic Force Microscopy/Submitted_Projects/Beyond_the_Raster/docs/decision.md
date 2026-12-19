# Does a good map get a small energy difference right?

**Not necessarily.** On the same CoPc volume, the fixed scan passed the whole-map
test on 12/12 new noise draws but reversed the center–ring ordering on all 12.
Moving 72 of the 300 readings toward regional decisions recovered the ordering on
12/12, **but passed the map test on 0/12**. A fixed geometric stencil also
recovered the sign at 15 s. The distinction emerged earlier: at the secondary
10 s checkpoint, the active design matched the sign 10/12 times versus 0/12
for the stencil. This is a comparison of noise runs on one molecule.

## What the test measures

The [exploratory result](../results/regions.json) on the original six runs
motivated the choice of region and design. We then [froze the regional comparison](../decision_protocol.json)
in commit `1baf620` before testing four methods on paired noise seeds 2001–2012.
This is a new noise sample, **not** an unseen molecule or an independent
measurement of chemical energy. The comparator is the project's dense inversion
of the processed clean frequency-shift volume, not direct energy ground truth.

At the closest measured plane (relative *z* = 0 Å), the gap is the **arithmetic
mean** of total potential in a disk minus that in an annulus. On the 64 × 64
grid, the disk contains 32 pixels within 1 Å of (9.95, 9.95) Å; the annulus
contains 284 pixels at radii greater than 1 and at most 3 Å. The dense value is
**+3.406 meV**: the center has higher potential. A spatially constant offset
cancels. The masks are geometric proxies, not assignments to atoms or bonds.
A zero estimate does not count as sign agreement.

The separate [whole-map test](../protocol.json) requires all three conditions:
total RMSE ≤ 50 meV across *z* = 0, 1, 2, 4, 8 Å; plane-demeaned contrast RMSE
≤ 12.5 meV across 0, 1, 2 Å; and contrast error below that of a flat prediction.
Pixels and listed heights carry equal weight. These are engineering thresholds,
not an official scoring rule. A small disk can contribute little to pooled RMSE.

## Matched 15-second comparison

Each row summarizes 12 complete sessions, not 12 pixels. Energies and errors
are in meV; ± denotes sample SD across noise draws. The final columns give
mean pooled RMSEs and the count passing the whole-map test.

| Method | Center − ring | Bias | MAE | Right sign | Total | Contrast | Map passes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed | −1.297 ± 0.646 | −4.702 | 4.702 | 0/12 | 19.714 | 12.417 | 12/12 |
| Sobol | −3.185 ± 0.624 | −6.591 | 6.591 | 0/12 | 19.176 | 12.652 | 0/12 |
| Targeted stencil | +1.585 ± 0.551 | −1.820 | 1.820 | 12/12 | 20.797 | 13.795 | 0/12 |
| Active | +2.337 ± 0.807 | −1.069 | 1.069 | 12/12 | 20.674 | 13.553 | 0/12 |

The prespecified paired change in absolute error, **active minus fixed**, was
**−3.633 meV** (95% paired *t* interval −4.138 to −3.129). The exact two-sided
95% binomial intervals for 12/12 and 0/12 are 73.5–100% and 0–26.5%.
Even active's 95% interval for its **mean estimate** (+1.824 to +2.849 meV)
misses the dense value: reproducible sign is not unbiased energy estimation.

### What changes between scans

All methods use the [same metered session](../src/afm/measure.py), unchanged
TipVoxel, nominal noisy scenario and [reconstruction](../src/afm/reconstruct.py).
One unobserved reset starts each session. Each of three packets visits the same
15 heights in order. Per plane, the first dwell is 135 ms and the remaining
dwells are 35 ms: 45 long and 255 short readings, exactly **15 simulated seconds**.
There is no early stop, uncounted scout, or charge for XY travel or compute in
this simulator. At matched reading index the arms share noise draws, not
necessarily XY sites or instrument states.

- **Fixed** uses the original greedy reduction of integrated spatial variance
  on a 19 × 19 candidate grid. **Sobol** uses an independently scrambled
  low-discrepancy sequence per plane (seed 31337 + plane index).
- **Targeted** replaces the last four positions at each of the six closest
  planes (0, 0.5, 1, 1.6, 2.3, 3.2 Å) in each packet. The other positions
  retain the fixed sequence's prefix. Its 12 extra sites per plane interlace
  four positions each at radii √0.5, √3 and √7 Å.
- **Active** shares the targeted first packet. After 100 and 200 paid readings
  it estimates center–ring and center–corners gaps from the current map.
  Corners have both coordinate offsets ≥ 7.5 Å in absolute value. It chooses
  the next local sites greedily from concentric circles and corner positions,
  conditioning on earlier locations, the planned general sites for that plane
  and any new local sites already chosen. Only previous packets supply signal
  values. Of 72 reserved readings, **24 are initial stencil sites and 48 are
  feedback-selected**. There were 11 distinct full XY schedules across the 12
  active runs, versus one apiece for the other designs.

The [active score](../src/afm/decision.py) ranks each candidate by the sum, over
the two gaps, of its expected reduction in gap variance divided by the current
squared gap plus the plane's gap variance and a small numerical floor. It uses
ordinary kriging with an unknown intercept, a Matérn-3/2 spatial kernel, the
observed plane's estimated signal power and the linear energy sensitivity of
that height. This favors uncertain, small differences. It is a design
heuristic, **not** a calibrated probability of correct ordering. No dense
values or scores enter site selection or estimation.

### When does feedback help?

These are **prespecified secondary checkpoints of the same paired scans**,
not additional experiments or a test of an online stopping rule. The last
column is the prespecified 15 s regional endpoint.

| Design | Sign at 5 s (100) | Sign at 10 s (200) | Mean ΔU at 10 s | MAE at 10 s | Sign at 15 s (300) |
|:--|--:|--:|--:|--:|--:|
| Fixed | 0/12 | 0/12 | −5.02 meV | 8.42 meV | 0/12 |
| Scrambled Sobol | 3/12 | 0/12 | −3.87 meV | 7.27 meV | 0/12 |
| Geometric stencil | 0/12 | 0/12 | −2.26 meV | 5.66 meV | 12/12 |
| Active | 0/12 | **10/12** | +1.20 meV | 2.21 meV | 12/12 |

The two regional designs share the first 100 readings. At 200 their site
choices differ, and neither passes the whole-map test. The exact two-sided
95% interval for 10/12 is **51.6–97.9%**. It describes variation under the
assumed noise model, not the probability of a true chemical ordering.
There is no claim of a guaranteed 5 s saving or a unique best stopping time.

[Replay one plan](https://uegn.github.io/chemical-interaction-mapping-afm/?view=feedback) · [Inspect the 10 s trials](https://uegn.github.io/chemical-interaction-mapping-afm/?view=decision&seconds=10)

**Audit of all 576 feedback choices.** For each active run we recomputed the
two plans from the first 100 or 200 readings alone, generating general coverage
sites with the fixed policy. Only after ranking candidates did we compare the
result to the later commands. All 12 runs × 2 plans × 6 heights × 4 choices
agreed to 10⁻¹⁰ Å. The [audit](../run_evidence.py) checks the archived
coordinate hashes and intermediate gaps too. The [replay data](../results/evidence.json)
retain candidate coordinates and priorities for seed 2001. The displayed
priorities are relative to the best remaining candidate in each step; they
cannot be compared as absolute gains between steps.

### Can a repeat scan reuse an earlier trajectory?

We [specified the repeat-scan control](../reuse_protocol.json) in commit
`91ff27a` after seeing the 10 s result and before running these 36 sessions.
The geometric stencil and active policy differ in site choice, not just
whether they use feedback. A closer control reuses an active trajectory
from **another noise run on this very same volume**.

We matched seeds 5101–5112 in order to the twelve previous active scans
(2001–2012), without selecting by score. For each new seed we ran the
geometric design, live active policy and that seed’s assigned trajectory.
All three got identical first batches and new observations at every site.
The reused arm received coordinates and dwell times only. Its planning
cost was an **earlier 15 s / 300-reading scan** per schedule; the table
reports repeat costs only. This is not a cold-start baseline.

| Repeat design | 10 s sign | 10 s MAE | 15 s sign | 15 s MAE | 15 s contrast RMSE | 15 s map passes |
|:--|--:|--:|--:|--:|--:|--:|
| Geometric | 0/12 | 5.867 | 12/12 | 1.796 | 13.817 | 0/12 |
| Live active | 11/12 | 2.223 | 12/12 | 1.189 | 13.534 | 0/12 |
| Reused active sites | 12/12 | 2.304 | 12/12 | 1.073 | 13.562 | 0/12 |

Errors in meV. The primary 10 s comparison had one discordant pair:
reused alone agreed once, live alone never. Live and reused schedules
differed in all 12 pairs by 10 s. At 15 s all three arms agreed in every
run. No whole-map passes occurred at either checkpoint.

Live minus reused absolute gap error averaged **−0.080 meV** at 10 s
(95% paired *t* interval −0.457 to +0.296) and **+0.116 meV** at 15 s
(−0.247 to +0.479). These descriptive intervals support neither a clear
advantage for fresh feedback nor an equivalence claim. They condition on
this set of prior trajectories and one processed molecule. The result does
not justify applying a stored trajectory to a new molecule, registry or tip.

[Inspect the paired outcomes](../results/reuse.json) · [Compare repeat and original scans](https://uegn.github.io/chemical-interaction-mapping-afm/?view=decision&seconds=10)

### Post hoc grid and centering checks

Using the same logs and inversion, we reevaluated both predicted and dense
potentials on the stored 0.1 Å grid as well as the 0.3 Å scoring grid. No
controller saw these results. The additional pixels are **not** independent
measurements or noise draws.

| Centered masks, z = 0 Å | Dense ΔU | Contribution above 5 Å | Active sign at 10 s | Active sign at 15 s |
|:--|--:|--:|--:|--:|
| Scoring grid, 0.3 Å | +3.406 meV | +1.374 meV | 10/12 | 12/12 |
| Stored grid, 0.1 Å | +2.478 meV | +0.419 meV | 10/12 | 12/12 |

The contribution above 5 Å is the difference between integration cutoffs
of 30 and 5 Å **at the same observation height**, not the potential at 5 Å.
Weak lateral variations in the tail matter. These processed data do not tell
us how much of that variation comes from the specimen versus preprocessing.

We also shifted the disk and annulus together by ±0.1, ±0.3 or ±0.5 Å
along one axis at a time. For the four 0.3 Å shifts on the scoring grid, the
reference spans +1.92 to +6.18 meV, and 15 s active agreement remains 12/12.
With a [−0.5 Å x shift](https://uegn.github.io/chemical-interaction-mapping-afm/?view=physics&offset=10),
the reference is −0.13 meV on the scoring grid but +0.44 meV on the stored
grid. Active agrees 1/12 versus 11/12, respectively. A sign close to zero
is a fragile target. Moving masks tests the region definition, **not drift**.

The [spectroscopy view](https://uegn.github.io/chemical-interaction-mapping-afm/?view=spectra) asks a different question:
at z = 0, U(10, 10) − U(12, 10) = **−12.85 meV** in the dense inversion.
Those two pixels are not the disk and annulus means. We do not interpret
either contrast as an adsorption energy or a bond assignment.

### Other secondary checks

- Changing the outer radius to 2.5 Å gave active 12/12, but 3.5 Å gave 7/12.
  All methods recovered the much larger center–corners sign (−84.043 meV).
  Active's center–corners MAE was **9.908** versus **2.410** for fixed.
- Reconstructing the same logs without PLL correction raised active's mean
  contrast RMSE from 13.553 to 13.903 meV but lowered its ring MAE from
  1.069 to 0.819 meV. This replays the measurements, **not** what the
  controller would have chosen without correction.

## Separate post-primary allocation sweep

After seeing that trade-off, we [specified a follow-up](../balance_protocol.json)
in commit `283f371` before collecting 60 more sessions (paired seeds
2201–2212). At each near plane in each packet we reserved *k* of the final
positions, hence 18*k* readings overall. The first packet takes the first *k*
stencil sites; later packets make *k* successive active choices, conditional on
each arm's own history. The endpoints are the unchanged fixed and active
policies. No other parameters, thresholds or cost changed.

**Joint** means both a correct sign and a map pass **in the same run**.
The intermediate allocations achieved neither a joint success nor a map pass
on any of these seeds. Even the smallest nonzero allocation had a best
contrast RMSE of 12.517 meV, narrowly above 12.5. Total error was below
50 meV in every run.

| Slots | Reserved reads | Mean gap | MAE | Right sign | Total | Contrast | Map passes | Joint |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | −1.199 | 4.605 | 1/12 | 21.505 | 12.407 | 12/12 | 1/12 |
| 1 | 18 | −0.242 | 3.648 | 5/12 | 21.612 | 12.605 | 0/12 | 0/12 |
| 2 | 36 | +1.983 | 1.630 | 12/12 | 21.674 | 12.647 | 0/12 | 0/12 |
| 3 | 54 | +1.367 | 2.070 | 11/12 | 21.865 | 12.935 | 0/12 | 0/12 |
| 4 | 72 | +2.063 | 1.415 | 12/12 | 22.247 | 13.544 | 0/12 | 0/12 |

At 36 reserved readings, the paired changes versus fixed were −2.975 meV in
absolute ring error (95% *t* interval −3.493 to −2.457) and +0.240 meV in
contrast RMSE (+0.211 to +0.268). More reserved readings did not monotonically
improve the sign or MAE. The joint 95% exact interval is 0.2–38.5% for fixed
and 0–26.5% **per** nonzero allocation. These small, descriptive comparisons
do not establish impossibility, an optimal allocation, or transfer to another
specimen. No multiplicity adjustment was made. The cohorts are not pooled,
and uncertainty over simulated noise excludes model and specimen uncertainty.

### How much does the 12.5 meV limit matter?

This is an **exploratory re-score after seeing the results**. Keep the original
50 meV total limit, the flat-map comparison and the same center–ring sign test.
Change only the near-contrast limit, and check all conditions together in each
of the 60 [saved trials](../results/balance.json). No scans are added.

| Contrast limit | 0 reserved | 18 | 36 | 54 | 72 |
|---|---:|---:|---:|---:|---:|
| **12.50 meV (original)** | 1/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| 12.75 meV | 1/12 | 5/12 | 12/12 | 0/12 | 0/12 |
| 13.00 meV | 1/12 | 5/12 | 12/12 | 10/12 | 0/12 |
| 14.00 meV | 1/12 | 5/12 | 12/12 | 11/12 | 12/12 |

The increase in error is real for these runs. Whether that increase disqualifies
a map depends on the intended use. The [interactive chart](https://uegn.github.io/chemical-interaction-mapping-afm/?view=decision)
recomputes the counts; these alternatives do not replace the prespecified result.

## Reproduce

From the repository root, use the [project setup](../README.md) and pinned
external inputs. The runners verify the dataset hash and simulator checkout.

```sh
python run_decision.py --workers 5
python run_evidence.py  # post hoc, reads the 48 saved logs and original HDF5
python run_reuse.py --workers 5  # 36 new sessions using the decision schedules as controls
python run_balance.py --workers 5
python -m pytest tests/test_decision.py tests/test_explorer.py -q
```

The decision and balance runners accept `--stage acquire` to generate the ignored per-session
logs and `--stage score` to validate and score existing matching logs offline.
The [regional results](../results/decision.json) and [sweep results](../results/balance.json)
include trial-level gaps, map errors, coordinate hashes, protocol copies and
paired summaries. One run of each study uses 14,400 and 18,000 readings,
respectively. Tests use fixtures and committed summaries, not the external
dataset.

To acquire a standalone map **without computing a reference or scores**:

```sh
python scan.py --method active --seed 2001 --seconds 15 --heights 0 1 2
python scan.py --method targeted --seed 2001 --seconds 15 --heights 0 1 2
```

Both regional methods accept 5, 10 or 15 s and export the matching prefix
to `runs/` as a JSON command/reading history plus NPZ arrays in eV. Output
heights select reconstruction planes, not acquisition heights. Use `fixed`
for the original whole-map objective; `adaptive` is the separate
plane-allocation and early-stopping policy, not this regional controller.

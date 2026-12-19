# B log: features

B's decision log for `src/ch_team/features.py`, kept so the end-of-hackathon decision summary
can be written from it directly. Append-only: entries are only ever added at the bottom. A
reversed decision gets a new entry that says `Supersedes B-n`; the old entry is never edited.

Every entry has the same fields, in this order:

- **Decision.** One sentence: what B decided (or found). The summary quotes this line.
- **Why / alternatives.** The reasoning, and what was ruled out or deferred (said plainly).
- **If wrong.** What breaks, and for whom, if this decision turns out to be wrong.
- **Run.** Exact command and seed. Commands are scripts in the repo, re-runnable as written.
- **Numbers.** Synthetic benchmark metrics (easy/medium/hard near-hit, per-profile, cover2s,
  runtime). Anything not measured is written as *not measured*, never estimated.
- **Breaks / Task 3.** Failure modes seen, and what might not carry over to real STM data.

Decisions that shape the whole team entry also go in `docs/decisions.md` as D-nnn; the entry
here names it. Environment for all runs: `./scripts/setup.sh` venv (Python 3.12), Apple
Silicon Mac.

---

### B-1 · 2026-12-15 · Install `uv` from PyPI, not Homebrew

**Decision.** Work around `setup.sh`'s `brew install uv` by installing `uv` with pip.

**Why / alternatives.** On this machine (macOS 14.8, arm64) Homebrew started building Python
3.15.3 from source as a dependency of `uv`; after ~9 min it was still downloading the source
tarball, so it was stopped. Waiting it out was ruled out (unbounded time). With pip-installed
`uv`, setup completed in ~2 min (dataset: 1649 files in 81 s).

**If wrong.** Low stakes: a different `uv` build could resolve packages differently from
teammates'. Checked: project tests pass (10/10).

**Run.**
```
python3 -m pip install --user uv
export PATH="$HOME/.local/bin:$PATH"
./scripts/setup.sh
./.venv/bin/python -m pytest -q        # 10 passed
```
Seed: n/a.

**Numbers.** n/a (no benchmark run).

**Breaks / Task 3.** Anyone on an older macOS may hit the same stall. `setup.sh` is not B's
file (D owns the repo per README); not changed here. To tell the team.

---

### B-2 · 2026-12-15 · Do not assume resets sit at integer filling

**Decision.** B's reset detection will not assume resets occur at (or near) integer ν.

**Why / alternatives.** Plotted one cascade (`th1.00_w0.7_xi10_eps10`) three ways: clean
theory, easy/noisy-tip, hard/miscalibrated. The cascade is a repeating slide → pin near 0 mV →
jump-back-up pattern. On the clean map, read by eye: pinned windows at roughly
ν ∈ [−1.8, −1.45], [−0.78, −0.4], [0.38, 0.75]; resets at roughly ν ≈ −1.33 and −0.25. Those
are not integers. A independently found the same (D-023: only 17 % of large jumps within 0.1 of
an integer). Ruled out: snapping detected resets to the nearest integer.

**If wrong.** If resets are integer-anchored on most cascades, B is throwing away a strong
prior and detection will be noisier than it needs to be. One cascade only, so this is checked
again when B measures many items.

**Run.** `./.venv/bin/python scripts/b_first_look.py --seed 7001 --out /tmp/ch_plots`
(clean = seed 7001, easy = 7002, hard = 7003).

**Numbers.** None measured; all positions above are by eye, ±0.1 in ν.

**Breaks / Task 3.** Some columns hold two bands of similar brightness (one fading, one
appearing), which any "follow the bright stripe" method has to handle.

---

### B-3 · 2026-12-15 · Build features on a per-column band energy (v1: brightest row)

**Decision.** All three features (resets, pinned windows, branch energies) are derived from one
sequence: the band energy in each gate column. v1 takes the brightest row per column
(`band_energy_per_column`, `src/ch_team/features.py`).

**Why / alternatives.** One shared sequence means the three features can't contradict each
other, and it can be checked by eye against the map. Resets = large upward steps, pinned
windows = runs near 0 mV, branch energies = the values. Brightest-row is the simplest version.
Deferred, not ruled out: smoothed peak-finding per column (handles two bands) and tracking the
stripe from column to column (stops flipping).

**If wrong.** Every B feature inherits the error: fake or shifted resets go into the task-1
figures and into the `Features.vector` that C matches on. The near-0 flipping below is already
an instance.

**Run.** `./.venv/bin/python scripts/b_band_dots.py --level easy --profile noisy-tip --seed 7002`
(true axes, `it.axes.nu`, so detector error is separate from A's axis error).
Jump count: upward steps > 15 mV in the same output (inline, same seed).

**Numbers.** One item only (n=1), so not a benchmark:
- upward steps > 15 mV at ν ≈ −3.00, −2.47, −1.32, −0.05, +0.16, +1.32, +2.47, +3.00
  (sizes 19–28 mV).
- −1.32 agrees with the by-eye reset (−1.33, B-2). The by-eye reset at −0.25 is instead
  reported at −0.05, plus a spurious one at +0.16.
- runtime 0.024 ms for 75 columns.
- near-hit, per-profile, cover2s: *not measured* (features feed no matcher yet).

**Breaks / Task 3.**
- **Flipping near ν = 0**: two equally bright bands; output alternates −12.6 / +15.4 / −18.2 /
  +9.8 mV over ν = −0.1…0.2, creating fake resets and moving the real one by ~0.2 in ν.
- **Far left (ν < −2.5)**: follows the bright blob near 0 mV, not the upper stripe.
- Not yet tried on medium/hard, other profiles, other cascades, or real STM maps. Real maps have
  background slopes and tip artefacts that argmax will pick up; expect worse.
- Next: stop the flipping (stripe tracking or peak-finding), then measure on many items.

---

### B-4 · 2026-12-15 · Track one band through the columns (Viterbi) instead of argmax

**Decision.** `band_energy_per_column` now follows a single band from column to column with
dynamic programming (`method="track"`, the new default). v1 is kept as `method="argmax"` so the
two can be compared on identical items. Partly supersedes B-3 (the method, not the decision to
build on one per-column sequence).

**Why / alternatives.** B-3's flipping comes from two bands of near-equal brightness overlapping
(ν ≈ −0.32…+0.32 on seed 7002: old branch fading −4.6 → −21.4 mV, new one entering +21 → +5 mV,
brightness 0.94–1.0 each). Any per-column rule has to pick one independently in every column,
so it flickers. Tracking makes a flip cost two moves and a real reset one. Path score =
brightness (each column scaled to max 1) minus: 0.03/mV sliding down, 0.1/mV moving up ≤ 3 mV,
flat 0.5 for any bigger upward move (a reset). Costs were **chosen by hand, not tuned**.
Deferred: per-column peak-finding feeding the tracker (only peaks as candidate energies), and
tuning the three costs.

**If wrong.** The tracker can stick to the wrong band for many columns if that band is brighter
along the way (it optimises the whole path), which would hide or shift a reset more
systematically than v1's one-column flips. Everything downstream (resets, pinned windows,
branch energies, C's vector) inherits it.

**Run.**
```
./.venv/bin/python scripts/b_bench_band.py --n 10 --seed 7300          # paired benchmark
./.venv/bin/python scripts/b_band_dots.py --level easy --profile noisy-tip --seed 7002   # plot
```
Benchmark: 10 items per (level, profile) cell, all 3 levels × 4 profiles = 120 items, each
cell seed 7300 + 10·level + profile, true axes, both methods on the same items.
Reference for "agree" = same method on a noise-free, distortion-free render of the same cascade.

**Numbers.** (n=120, paired; JUMP = 15 mV, TOL = 0.15 in ν)

| method | flips/item | resets/item | agree | ms/item |
|---|---|---|---|---|
| argmax (v1) | 0.38 | 7.02 | 0.937 | 0.02 |
| track (v2) | **0.03** | 6.58 | 0.898 | 3.25 |

Paired flips/item, track − argmax: **−0.35 [95 % CI −0.49, −0.22]**.
Per cell, track flips/item ≤ 0.20 everywhere (argmax 0.10–0.70); argmax agree 0.82–0.99,
track 0.77–0.95, both lowest on hard/mixed. Full per-cell table: rerun the command above.
On seed 7002 (B-3's item): v1's resets at ν ≈ ±3.00 were one-column spikes (up then straight
back down), not resets; track removes them and the extra one near 0, and keeps ±1.32, ±2.47.
near-hit, per-profile near-hit, cover2s: *not measured* (features feed no matcher yet).

**Breaks / Task 3.**
- **Lower self-consistency, and where:** of the unmatched resets, track has 94 of 160 at
  |ν| < 0.5 (argmax 39 of 108). The reset inside the ν ≈ 0 overlap is ambiguous (onset of the
  new band at ≈ −0.3, or fade of the old one at ≈ +0.3), and noise moves the tracker's switch
  point within it. Away from ν = 0 track is no worse (|ν| ≥ 2: 60 vs 69 unmatched).
  → `find_resets` needs an explicit definition for overlapping branches, not "where the
  tracker switches". Measured by an inline diagnostic over the same 120 items, not a script yet.
- "agree" rewards *consistent* artefacts: v1's flips at ν ≈ 0 recur in the noise-free render
  too, so they count as agreement. It is not an accuracy metric; there is no reset ground truth.
- Small steps (~4 mV) at ν ≈ ±2.9 on seed 7002 might be real resets that the 15 mV threshold
  misses. Unchecked.
- 3.25 ms/item is ~150× slower than argmax; irrelevant at current scale (120 items in ~0.4 s).
- Still nothing on real STM data.

---

### B-5 · 2026-12-15 · `find_resets`: reset = midpoint of new-branch onset and old-branch fade

**Decision.** A reset is an upward step > 15 mV in the tracked band (B-4). Its position is the
midpoint between where the new branch first appears (onset) and where the old one is last
visible (fade); `find_resets` also returns onset, fade, overlap width, jump size, and the B-4
switch position (`switch_nu`) so the rule can be changed downstream without rerunning.

**Why / alternatives.** B-4 showed the tracker's switch point wanders inside overlapping-branch
regions. Onset and fade are both visible in the map, so their midpoint should move less with
noise. Alternatives: *switch point* (B-4 behaviour, the baseline below); *onset only* or *fade
only* (not measured; each is one-sided, so a broadened map shifts it one way). Branch-following
uses per-column peaks (`scipy.signal.find_peaks`, height ≥ 0.15, prominence ≥ 0.1 of the column
max) and allows ≤ 10 mV of slide and ≤ 3 mV of reverse wiggle per column; values hand-picked,
not tuned.

**If wrong.** Reset positions feed task-1 figures and C's vector. On hard/mixed the rule is
measurably worse than the switch point (below), so on the hardest items the features would be
slightly noisier than with B-4's rule. If C finds mixed-profile items dominate the misses,
`switch_nu` is the fallback.

**Run.**
```
./.venv/bin/python scripts/b_bench_resets.py --n 10 --seed 7300    # same 120 items as B-4
./.venv/bin/python scripts/b_bench_resets.py --n 40 --seed 7400    # 480 fresh items
```
True axes. Both rules on identical items. Known-answer checks (inline, not yet in `tests/`):
clean jump → reset exactly between the two columns; symmetric 2-column overlap → onset −0.158,
fade +0.158, reset 0.000.

**Numbers.** sym_err = distance from −x to the nearest reset (pseudo-experiments are mirror
symmetric, D-023), so it measures accuracy without ground truth. Lower is better.

| run | rule | sym_err | unpaired (>0.15) | agree | resets/item | ms/item |
|---|---|---|---|---|---|---|
| n=120, seed 7300 | switch | 0.070 | 0.101 | 0.898 | 6.58 | 3.19 |
| | midpoint | 0.059 | 0.086 | 0.898 | 6.58 | 3.86 |
| n=480, seed 7400 | switch | 0.068 | 0.098 | **0.920** | 6.49 | 3.30 |
| | **midpoint** | **0.052** | **0.072** | 0.906 | 6.49 | 3.99 |

Paired per-item sym_err, midpoint − switch: −0.013 [95 % CI −0.020, −0.004] (n=120);
**−0.018 [−0.022, −0.014] (n=480)**.
Hard cells at n=480 (sym_err switch → midpoint; agree switch → midpoint):
noisy-tip 0.086 → 0.057, 0.93 → 0.94; warm-broad 0.046 → 0.036, **0.87 → 0.80**;
miscalibrated 0.059 → 0.042, 0.97 → 0.96; mixed **0.134 → 0.150**, 0.80 → 0.77.
near-hit, cover2s: *not measured* (no matcher consumes resets yet).

**Breaks / Task 3.**
- **Do-no-harm (D-027) is not fully met.** Better on symmetry overall and in 3 of 4 hard cells,
  but worse on hard/mixed (sym_err +0.016) and on hard/warm-broad agreement (−0.07), both
  persisting at n=40 per cell. Likely cause (untested): broadening (warm-broad, mixed) changes
  how far a fading branch stays above the peak threshold, so onset/fade move relative to the
  noise-free reference. A width-independent threshold might fix it.
- "agree" compares with the noise-free render, which has no broadening, so on warm-broad it may
  partly penalise a real effect rather than an error. Not separated yet.
- Same 15 mV threshold as B-4: small steps (~4 mV, B-4) are still not counted.
- Real STM maps: mirror symmetry is only approximate there (D-023), so sym_err is a synthetic-
  only check. Branch-following thresholds untested on real data.

---

### B-6 · 2026-12-15 · `find_pinned_windows`: band within ±5 mV of 0 for ≥ 2 columns

**Decision.** A pinned window is a run of ≥ 2 consecutive columns where the tracked band (B-4)
is within ±5 mV of 0, never spanning a reset. Returns start, end, width, centre, slope, n_cols.

**Why / alternatives.** Simplest rule that reads straight off the band energy. Tolerance 3 vs
5 mV compared on identical items: 5 mV wins overall and most on miscalibrated/mixed, where the
bias offset (`dE0`, `gamma_tip`, up to ~±1 meV at hard) pushes the band out of a ±3 mV window.
Not tried: tol > 5 (risks swallowing the sliding part), a slope-based rule, a 1-column minimum.

**If wrong.** Window positions/widths feed task-1 figures and C's vector. Too wide a tolerance
would merge sliding columns into windows and overstate widths; too narrow splits windows on
offset maps.

**Run.** `./.venv/bin/python scripts/b_bench_pinned.py --n 40 --seed 7400 --tols 3,5`
(480 items, true axes). Known-answer check inline (not yet in `tests/`): hand-made band gives
windows at ν [−0.6, −0.2] and [0.0, 0.4], as the rule specifies.

**Numbers.** (sym_c = mirror error of window centres, lower is better; see script docstring)

| tol | sym_c | sym_w | unpaired | agree | win/item | ms/item |
|---|---|---|---|---|---|---|
| 3 mV | 0.058 | 0.056 | 0.039 | 0.940 | 7.30 | 3.45 |
| **5 mV** | **0.033** | **0.044** | **0.025** | **0.963** | 7.46 | 3.43 |

Paired per-item sym_c, 5 − 3: **−0.032 [95 % CI −0.044, −0.022]**, n=480. sym_c improves in
all 12 cells; biggest at hard/miscalibrated 0.205 → 0.090 and hard/mixed 0.183 → 0.132.
near-hit, cover2s: *not measured*.

**Breaks / Task 3.**
- Agreement dips slightly on warm-broad at every level (0.98 → 0.97, 0.97 → 0.95, 0.93 → 0.91);
  within what n=40 per cell can resolve, but it is the only cell type that moves the wrong way.
- hard/mixed is still the worst cell (sym_c 0.132, agree 0.86), as for resets in B-5.
- Depends on 0 mV being the real Fermi level. A's axis fit (or its profiling over the bias
  axis, D-031) has to remove the offset first on real data; on raw real maps windows may shift.

---

### B-7 · 2026-12-15 · `branch_energies`: read top/bottom where branches appear and fade

**Decision.** A branch is one tooth of the sawtooth, between two resets. Its top is the new
branch's energy where it first appears (B-5 onset), its bottom the old branch's energy where it
last shows (B-5 fade). Edge branches cut off by the map are returned with NaN for the missing
end and `complete=False`. `find_resets` now also returns these energies, plus the switch-column
versions for comparison.

**Why / alternatives.** Same measurement as the reset position (B-5), so resets and energies
cannot disagree about where a branch ends. Alternative compared: read energies at the tracker's
switch columns (`use="switch"`), which in an overlap cuts the old branch short and the new one
late. Not tried: fitting a curve to each branch and evaluating it at the ends.

**If wrong.** Energies feed task-1 figures and C's vector. On broadened maps the onset/fade
ends are measured further out than on clean maps (below), so tops/bottoms there would be
biased outward relative to theory templates.

**Run.** `./.venv/bin/python scripts/b_bench_branches.py --n 40 --seed 7400` (480 items, true
axes, both readouts from the same `find_resets` call). Known-answer check inline: clean jump →
bottom −10, top 20 mV exactly; 2-column overlap → bottom −17 (old branch at fade), top 26.5
(new branch at onset), as specified.

**Numbers.** mV, lower is better. mirror = particle-hole symmetry error (includes any bias
offset, equally for both); vs_clean = difference from the noise-free render.

| readout | mirror mean (median) | vs_clean mean (median) |
|---|---|---|
| switch | 2.25 (0.80) | 1.66 (0.80) |
| **onset_fade** | **1.31 (0.40)** | **1.59** (0.80) |

Paired per-item mirror, onset_fade − switch: **−1.04 mV [95 % CI −1.21, −0.89]**, n=480.
Mirror improves in all 12 cells. find_resets 4.01 ms/item. near-hit, cover2s: *not measured*.

**Breaks / Task 3.**
- vs_clean is **worse** with onset_fade in 3 cells: medium/mixed 2.11 → 2.64, hard/warm-broad
  1.85 → 2.40, hard/mixed 3.44 → 3.60 mV. Same broadened profiles as B-5's regression, same
  likely cause (broadening keeps a fading branch above the peak threshold longer). Now seen in
  two features, so it is worth fixing at the source (`_peaks` threshold) rather than per feature.
- hard/mixed worst on both metrics (~3–3.6 mV), as in B-5 and B-6.
- Real maps: energies are only as good as A's bias-axis correction; the mirror check does not
  exist there.

---

### B-8 · 2026-12-15 · `features()`: 46-number vector, one slot per reset cluster

**Decision.** `Features.vector` has a fixed layout of 46 numbers (`feature_names()`):
7 reset slots × (ν, top, bottom, overlap width), 8 window slots × (centre, width), then
n_resets, n_windows. Each reset goes in the slot of its cluster (`RESET_CENTRES` = −3.4, −2.5,
−1.4, 0, 1.3, 2.4, 3.3; edges halfway between); windows go in the 8 gaps between those
centres. Empty slot = NaN. Collision: keep the bigger jump / the wider window.
`parts` holds the full lists for task-1 figures and the collision counts.

**Why / alternatives.** C reads the vector by position (`interfaces.py`), so a slot must mean
the same thing on every item. Across all 86 theory cascades (noise-free) resets fall in 7 tight
clusters, and every cascade has 5 or 7 of them (19 × 5, 4 × 6, 63 × 7), so one slot per cluster
is natural. Alternative compared: *sorted + NaN-padded*, where one missed reset shifts every
later entry. Not tried: sampling the band energy on a fixed ν grid (always fills, but is a
template, not features).

**If wrong.** If A's fitted axes shift resets by more than ~0.5 in ν, they land in the wrong
slot and C compares the wrong numbers. C's matcher must handle NaN (empty slots); C still has to be told.

**Run.**
```
./.venv/bin/python scripts/b_bench_vector.py --n 40 --seed 7400     # paired, 480 items, true axes
```
Cluster centres: inline histogram of `find_resets` over all 86 noise-free theory renders
(seed 0), 0.25-wide bins. Check: `features()` on seed 7002 gives 46 entries matching 46 names,
mirror-symmetric slots, and `from_pseudo` gives the identical vector.

**Numbers.** Agreement with the noise-free render, entry by entry (NaN=NaN counts as agreeing):

| layout | reset positions | window centres |
|---|---|---|
| sorted + padded | 0.859 | 0.884 |
| **slots** | **0.896** | **0.946** |

Paired per-item reset agreement, slots − sorted: **+0.037 [95 % CI +0.023, +0.053]**, n=480.
Biggest gain hard/mixed: resets 0.607 → 0.754, windows 0.475 → 0.800. Collisions: 16 resets and
32 windows dropped over 480 items. features() 11.7 ms/item. near-hit, cover2s: *not measured*.

**Breaks / Task 3.**
- Slightly worse than sorted in 2 cells: hard/miscalibrated resets 0.961 → 0.950, medium/
  noisy-tip windows 0.994 → 0.988. Small; recorded, not chased.
- Weakest cells hard/warm-broad and hard/mixed (resets 0.76/0.75), the broadening issue of
  B-5/B-7 again.
- Measured with true axes. With A's fitted axes, slot assignment depends on their accuracy.
- Cluster centres come from IPT theory. Real samples (and QMC, which moves resets later, per
  `prior_art.md`) may sit off these centres; check before trusting slots on task 3.
- The band is tracked 3 times per call (each helper re-tracks); 11.7 ms is fine for now.

---

### B-9 · 2026-12-15 · B's features leave Task 2; Day 2 goes to Task 1 and Task 3

**Decision.** B's `Features.vector` is not used for Task 2 (near-hit). B's Day 2 work is the
Task 1 comparison figures and running the features on the real STM samples for Task 3, then
pairing with C on feature ablations (which cascade features drive the real fits).

**Why / alternatives.** C's sync message (branch `c/inference` @ `d6e6046`) reports Task 2 at
1.000 near-hit from the map + 5-axis search + warm-broad template bank (C's figures, not
re-measured by B: 1200/1200 paired, 0/360 misses at 2.6× broadening, 60/60 exact on dev).
That matches D-015/D-030: with good axes the matcher saturates, so adding B's vector cannot
raise near-hit and could add noise. C keeps the 46-slot layout (B-8) as-is for Task 1/3 use and
will handle NaN masking and ν-vs-mV scaling. Alternative ruled out: keep improving the vector
for matching (e.g. the broadening fix from B-5/B-7) ahead of Task 1/3 — deprioritised, not
dropped; it still matters for how reliable the Task 1 figures are on broadened maps.

**If wrong.** If C's 1.000 does not hold on the hidden test split, there is no feature-based
fallback ready for Task 2. B's vector would need validating as a matcher input then, starting
from B-8's agreement numbers (0.896 resets / 0.946 windows overall, ~0.75 on hard warm-broad
and hard/mixed).

**Run.** None by B. Source: C's message; branch and commit verified to exist with
`git fetch && git log --oneline -1 d6e6046`.

**Numbers.** *not measured* by B (C's numbers quoted above, attributed).

**Breaks / Task 3.** Real data (`wong2020`, `oh2021`, `choi2021natphys`) is untested with any B
feature so far. Real maps are only approximately mirror symmetric (D-023), so B's sym checks do
not carry over; RESET_CENTRES come from IPT theory and may not fit real resets (B-8).

---

### B-10 · 2026-12-15 · `from_theory()`: render undistorted, then the same code as experiments

**Decision.** `from_theory(name)` renders the theory cascade with `nuisance_off()`, no noise, on
the pseudo-experiment grid, and passes it through `from_pseudo`, so theory and experiment
features come from one code path.

**Why / alternatives.** Task 1 compares experiment and theory side by side; any difference in
how the two are measured would show up as a fake physical difference. Alternative not taken:
reading features off the raw `TheoryCascade` arrays (finer ν and energy grid, but a different
input shape and resolution from every experiment).

**If wrong.** The render is IPT through the organisers' forward model at their grid
resolution; anything the forward model smooths away is invisible in both. Fine for comparing
to pseudo-experiments; for real data (Task 3) it is "theory as the instrument would see it",
which is what the figure should say.

**Run.** Inline: `from_theory` on all 86 cascades from `ch.theory_index()`; seed 0 for the
(noise-free) render. Default axes reproduce the true ν of an undistorted render exactly (max
error 0.0).

**Numbers.** 86/86 give 46 entries; 20.9 ms/cascade; deterministic (repeat call identical);
collisions dropped 3 resets, 4 windows over 86 cascades. Easy/noisy-tip seed 7002 vs its own
cascade: reset-ν slots differ by 0.000. near-hit, cover2s: *not measured* (n/a, B-9).

**Breaks / Task 3.** None seen on synthetic data. Real-sample comparison untested.

---

### B-11 · 2026-12-15 · Failure: B's features do not work on raw real STM maps; `prepare_real` candidate

**Decision.** Real maps go through `prepare_real` (crop to |bias| ≤ 40 mV and |ν| ≤ 3.8,
subtract each row's median over gate, subtract a 6 mV Gaussian-smoothed copy along bias, clip
at 0) before feature extraction. Candidate only: not validated, not used by `features()`
automatically. For Task 1 the same step must be applied to theory renders, so both sides are
measured the same way.

**Why / alternatives.** First run of B's features on real data (authors' ν calibration). Raw,
the tracker follows the bright remote-band regions near |ν| = 4 and the broad background, not
the cascade: Wong 2020 gives only 2 "resets" at ν −3.93 / +3.99 (band edges), Choi 2021 none.
Viewed by eye (plot below), the cascade lines are faint on a bright background. After
`prepare_real` the lines stand out and the tracker follows them. Alternatives not tried:
per-column normalisation only, a second-derivative (curvature) map, which STM papers often use
to sharpen peaks.

**If wrong.** Background subtraction can create or remove features: a 6 mV high-pass suppresses
anything broader than ~6 mV, and the row-median step removes features present at all gates.
Any Task 1 statement about real-vs-theory differences could then be an artefact of the
preprocessing, unless theory is put through the identical step.

**Run.** `./.venv/bin/python scripts/b_real_first_look.py` (numbers);
`... --plot /tmp/ch_plots/real.png` (map + tracked band). No randomness, no seed.
Panels: wong2020/fig1c_low_res, oh2021/fig1c, choi2021natphys/fig4a.

**Numbers.** Resets found (ν), raw → prepared:
- wong2020: −3.93, 3.99 → 0.40, 1.67
- oh2021: −3.90, −0.09, 3.72, 4.04 → −2.99, −0.05, 2.22, 2.22
- choi2021natphys: none → −2.04, 0.24, 3.67
Windows found, prepared: wong 4, oh 4, choi 7. No ground truth for real data; correctness
*not measured*. near-hit, cover2s: n/a.

**Breaks / Task 3.**
- By eye, all three maps show a clear reset at ν ≈ 0 (band jumps from ≈ −20 to ≈ +20 mV). The
  prepared detector reports it for oh2021 (−0.05) and choi (0.24), but for wong2020 only as 0.40.
- oh2021 reports the same reset twice (2.22, 2.22): two up-steps close together map to the same
  onset/fade. A bug to fix (merge resets with identical onset and fade).
- Real morphology differs from IPT pseudo-experiments: e.g. oh2021 shows a band pinned near 0
  for ν ≈ −3…−2, sliding to −24 mV by ν = 0, then pinned near +2 mV for ν ≈ 0.5…2. Detector
  thresholds (15 mV jump, 5 mV window) were set on IPT renders and may not suit this.
- Real maps are not mirror symmetric (D-023), so B's sym checks cannot validate any of this.

---

### B-12 · 2026-12-15 · Merge duplicate resets that share onset and fade

**Decision.** If two nearby up-steps lead `find_resets` to the same onset and fade, they are one
reset; keep the bigger jump. Fixes the duplicate found on oh2021 in B-11.

**Why / alternatives.** Two reports of one physical reset inflate counts and can steal a slot in
`features()`. Alternative: merge resets closer than some Δν (needs a new threshold); the
identical-onset-and-fade test needs none.

**If wrong.** Two genuinely distinct resets whose branches happen to share onset and fade would
be merged into one. Not observed.

**Run.** `./.venv/bin/python scripts/b_bench_resets.py --n 40 --seed 7400` (same 480 items as
B-5) and `./.venv/bin/python scripts/b_real_first_look.py`.

**Numbers.** Synthetic, midpoint rule, before (B-5) → after: sym_err 0.052 → 0.051, unpaired
0.072 → 0.070, agree 0.906 → 0.907, resets/item 6.49 → 6.48 (so duplicates also occurred,
rarely, on synthetic data). oh2021 prepared resets: −2.99, −0.05, 2.22, 2.22 → −2.99, −0.05,
2.22. near-hit, cover2s: *not measured*.

**Breaks / Task 3.** None seen.

---

### B-13 · 2026-12-15 · Task 1 figure: real STM features against the whole IPT grid

**Decision.** Task 1 compares each real cascade's features with the features of all 86 IPT
cascades (grey distribution), not with one chosen cascade. Both sides go through the identical
pipeline: `prepare_real` then `features()`. Panels: wong2020/fig1c_low_res, oh2021/fig1c,
choi2021natphys/fig4a, ν from each panel's own calibration.

**Why / alternatives.** Showing whether the experiment lies inside what IPT can produce at all
answers "where does theory work, where does it fail" without depending on a fit. Alternatives:
the cascade at the measured twist angle (the task says to use the angle only as a check), or
C's best fit per sample (most direct, waits on C; can be added on Day 2).

**If wrong.** If the detector misses real features (it finds fewer resets on real data than on
IPT), a "theory fails here" reading could be a detection failure instead. Each claim needs
checking against the map (`maps.png`) before it goes in the writeup.

**Run.** `./.venv/bin/python scripts/b_task1_figures.py --out figures/b_task1` (deterministic,
theory rendered with seed 0, no noise). Writes `features_vs_theory.png`, `maps.png`,
`task1_numbers.txt`.

**Numbers.** (from `figures/b_task1/task1_numbers.txt`)
- Pinned-window width, median: IPT **0.42** (5–95 % 0.21–0.99, n=634 windows); wong2020
  **0.69**, oh2021 **1.02**, choi2021 **0.64**. All three experiments are wider than the IPT
  median, consistent with the organisers' note that IPT narrows pinned windows.
- Reset at ν ≈ 0: IPT −0.05…+0.05 (5–95 %); experiments −0.05 (oh), 0.24 (choi), 0.40 (wong).
- Hole side: choi reset at −2.04 vs IPT cluster −2.89…−2.16 (median −2.47), i.e. IPT resets
  earlier; oh2021 −2.99 vs IPT −3.67…−3.03, just outside. Electron side: oh2021 2.22 inside
  IPT's 2.01…2.62.
- Resets found per sample: 2–3 (real) vs 5–7 (IPT).
near-hit, cover2s: n/a.

**Breaks / Task 3.**
- Fewer real resets is most likely the detector (thresholds tuned on IPT, B-11), not physics.
  Not established either way.
- IPT branch energies pile up at ±40 mV: that is `prepare_real`'s crop, not physics. The
  energy row needs a wider crop for theory, or a statement in the caption.
- One panel per sample; wong2020 fig1c_high_res and the AB-site panels (wong fig3a/b) unused.
- QMC references (`theory/qmc`) not yet compared; that is the direct test of "IPT narrows
  windows / moves resets earlier".

---

### B-14 · 2026-12-16 · Rejected: column density is not why real maps give few resets

**Decision.** Do not bin real maps down to the pseudo-experiment column count. The missing
resets on real data have another cause; the working hypothesis is now that real maps carry
several branches at once and the single-path tracker (B-4) follows only one.

**Why / alternatives.** Hypothesis from B-11/B-13: real maps have 460–490 columns (Δν ≈ 0.017)
vs 75 on pseudo-experiments, so a reset might be smeared over several columns and never exceed
the 15 mV step. Tested by binning to 300/150/76 columns. Result against it: (1) wong2020 already
has 72 columns (Δν 0.106) and still gives only 2 resets; (2) binning oh2021/choi2021 does not
add resets, it only makes them unstable (choi's 0.24 disappears at 300 columns, a −0.9 one
appears). The 15 mV threshold is not the limit either: every up-step of the tracked band above
it is already reported (largest steps 18–57 mV). The tracked path simply has few big jumps.

**If wrong.** If smearing does matter at some intermediate density not tested, a binned
variant could still help; the test covered 76–300 columns only.

**Run.** `./.venv/bin/python scripts/b_real_column_test.py` (deterministic).

**Numbers.** Resets (ν) by column count:
- wong2020 (72 native): 0.40, 1.67
- oh2021: 460 → −2.99, −0.05, 2.22 · 300 → −2.90, −0.05, 1.45, 2.22 · 150 → −0.08, 2.22 ·
  76 → −0.05, 1.44
- choi2021: 489 → −2.04, 0.24, 3.67 · 300 → −2.05, −0.91 · 150 → −2.03, −0.89, 3.51 ·
  76 → −2.75, −0.95, 3.54
near-hit, cover2s: n/a.

**Breaks / Task 3.** Blocks A's ask (same-device lever arm from finite-bias resets on Wong
fig1c + Oh fig1f) until resets are found reliably. Next candidate fix: detect resets on every
visible branch (per-column peaks, onset of new branches at the top) instead of one tracked path.
Also open: some real maps may genuinely show fewer large resets than IPT; cannot separate yet.

---

### B-15 · 2026-12-16 · Multi-branch reset detection: finds missed resets, but unstable on real data

**Decision.** Add `find_branches` and `find_resets(method="branches")`: link every per-column
peak into branches (slide-down window per unit ν, so it works on 75- and 500-column maps), and
call a reset wherever a branch appears more than 15 mV above an existing one (position =
midpoint of onset and the replaced branch's fade, as in B-5). **Opt-in only; the default stays
`method="track"`.** Not adopted, because on real data the result depends strongly on thresholds
and there is no ground truth to pick them.

**Why / alternatives.** B-14 pointed at the single tracked path as the reason real maps give few
resets. Multi-branch detection tests that. Alternatives not yet tried: tuning thresholds on the
synthetic benchmark (objective, but synthetic noise is not real noise); requiring each new
branch to be bright relative to the column; a curvature (second-derivative) map instead of raw
peaks.

**If wrong.** If the thresholds are picked by eye on real maps, Task 1/3 statements about reset
positions would reflect the choice of threshold, not the data.

**Run.** `./.venv/bin/python scripts/b_real_branch_sweep.py` (deterministic). Spot checks
inline: clean synthetic jump → reset at ν = 0.000; pseudo seed 7002, track vs branches:
−2.42, −1.11, 0.00, 1.16, 2.37 vs −3.11, −1.11, 0.00, 1.16, 2.37.

**Numbers.** Resets found on the real panels (wong / oh / choi) by setting (prominence, min
branch length in ν): (0.1, 0.15) → 12 / 23 / 16; (0.2, 0.3) → 10 / 14 / 7;
(0.3, 0.3) → 7 / 9 / 6; (0.3, 0.5) → 3 / 7 / 5. Single-path tracker for comparison: 2 / 3 / 3.
The visible ν ≈ 0 reset on wong2020 (missed by the tracker, B-11) appears at −0.07, 0.0 or
0.3 depending on the setting. Synthetic paired benchmark: *not measured* yet.

**Breaks / Task 3.**
- The count moves from 3 to 23 across reasonable settings: real maps contain many short, weak
  peak chains that qualify as "a branch appearing above another". Without a ground truth this
  cannot be tuned honestly on the real maps themselves.
- On pseudo seed 7002 one reset moved (−2.42 → −3.11), so do-no-harm on synthetic is not shown.
- A's same-device lever-arm test (Wong fig1c + Oh fig1f) stays blocked.

---

### B-16 · 2026-12-16 · Residuals of C's best matches per real panel ("which features the fit misses")

**Decision.** B owns the per-sample "which features does the fit miss" column (A's ask). For
each real panel, compare the features of the map with the features of C's best-match cascade,
both through the identical `prepare_real` → `features()` pipeline, and report data − theory
for pinned-window widths/centres, reset positions and branch energies, under **both** axis
choices C offered (fitted + de-shifted, and authors' calibration). Output:
`docs/b_fit_residuals.csv`.

**Why / alternatives.** Reporting both axis choices shows which residuals are robust and which
come from the axes. Alternative: fitted axes only (what the fit saw) — rejected because
`gamma_tip` sits at its ±2.5 bound on 3 of 5 STM panels (C, A: misspecification), so the
de-shift itself may create the residual.

**If wrong.** With 0–3 matched resets per panel, reset and branch-energy residuals rest on one
or two features each; any claim from them is anecdotal.

**Run.** `git show origin/c/inference:docs/c_real_matches.csv > /tmp/c_real_matches_dd36d28.csv`
then `./.venv/bin/python scripts/b_fit_residuals.py --matches /tmp/c_real_matches_dd36d28.csv
--out docs/b_fit_residuals.csv`. C's table at `c/inference` @ `dd36d28`, 'pinned' rows,
C's `cascade` column (for choi2021 that is the top-1 mode th1.08_eps10, not the box estimate).
Match radius 0.3 in ν. Deterministic.

**Numbers.** Pinned-window width, median data − theory (matched/data windows), fitted | authors:
wong fig1c_low_res **+1.75** (1/2) | **−0.32** (3/4); wong fig1c_high_res +0.24 (2/2) | +0.12
(3/3); wong fig3a +0.41 (4/4) | +0.14 (4/4); oh fig1c **−0.69** (3/4) | **+0.94** (3/4); choi
fig4a −0.05 (3/4) | +0.46 (4/7). Data wider than theory in 7 of 10; sign flips with the axis
choice on 2 of 5 panels. Resets matched: 0–3 per panel (fitted axes: 0 on wong low_res, wong
high_res, choi). Bottom-energy difference at matched resets negative in 6 of 9 (−20 … +10 mV).
zhang2026 fig1b (planar tunnelling, not STM): no windows found, 1 reset (shift +0.07).
near-hit, cover2s: n/a.

**Breaks / Task 3.**
- **Axis choice dominates on 2 of 5 STM panels** (oh2021: −0.69 vs +0.94; wong low_res: +1.75
  vs −0.32). Those panels' residuals cannot be attributed to the cascade model until the axes
  are settled; this is itself worth reporting as a finding about `gamma_tip` misspecification.
- The robust part, both axes agreeing: wong fig1c_high_res and wong fig3a windows are wider
  in the data than in the best match (+0.12…+0.41), in line with B-13 and the organisers' note
  that IPT narrows windows.
- Reset residuals inherit B-11/B-14/B-15: too few resets detected on real maps to say much.

---

### B-17 · 2026-12-16 · Residuals rerun on C's common ±40 mV fits: the sign flips disappear

**Decision.** Use C's ±40 mV pinned table as the primary basis for the residual column
(`docs/b_fit_residuals_40mV.csv`); keep B-16's full-window file for comparison. Supersedes
B-16 as the primary result, not its method.

**Why / alternatives.** A showed the best match depends on the bias window (ε 4 → 10 on Wong
fig1c); C refit all panels on |E| ≤ 40 mV. `prepare_real` already crops to ±40 mV, so fits
and features now see the same window.

**If wrong.** If the ±40 mV window cuts off something the fit needs (remote-band onsets beyond
40 mV), the matches are worse, not better, and so are these residuals.

**Run.** `git show c382b4c:docs/c_real_matches_40mV.csv > /tmp/c_real_matches_40mV_c382b4c.csv`
then `./.venv/bin/python scripts/b_fit_residuals.py --matches /tmp/c_real_matches_40mV_c382b4c.csv
--out docs/b_fit_residuals_40mV.csv`. C's table at `c/inference` @ `c382b4c`. Deterministic.

**Numbers.** Best matches now: th1.08_w0.7_xi10_eps10 for wong fig1c_low_res, fig1c_high_res,
fig3a and choi fig4a; th1.08_w0.7_xi10_eps8 for oh fig1c. Pinned-window width, median data −
theory (matched/data windows), fitted | authors:
wong fig1c_low_res — (0/2) | +0.47 (2/4); wong fig1c_high_res −0.00 (2/2) | +0.22 (3/3);
wong fig3a +0.23 (4/5) | +0.14 (4/4); oh fig1c — (0/3) | +0.94 (3/4); choi fig4a +0.64 (3/4)
| +0.46 (4/7). Every matched case is ≥ 0 (data wider or equal); **no sign flips** (B-16 had 2).
Resets matched 0–3 per panel. near-hit, cover2s: n/a.

**Breaks / Task 3.**
- Under fitted axes, wong fig1c_low_res and oh fig1c windows no longer match any theory window
  within 0.3 ν (0/2, 0/3): the de-shift moves them away. Under authors' axes they all match.
- Four of five STM panels now share one best-match cascade (corner θ 1.08 / ε 10 / w0w1 0.7),
  A's corner finding. "Data windows wider than the match" is then partly "wider than that one
  corner cascade" — the comparison has less spread than it looks.
- Reset residuals still anecdotal (B-11–B-15).

---

### B-18 · 2026-12-16 · Task 1 write-up: lead with pinned windows, claim nothing on other resets

**Decision.** `docs/task1_compare.md` states one firm result (real pinned windows are wider than
IPT's, against the grid and against each best match), one agreement (the ν ≈ 0 reset), and
explicitly no claim on other resets or branch energies. Teammates' fit-corner and strained-QMC
findings are quoted as context, attributed, not as B's results.

**Why / alternatives.** The judges score the argument (organisers' docs). The window result is
supported by two independent comparisons (B-13 grid, B-17 best match) and survives the axis
choice on the ±40 mV fits; the reset and energy results rest on 0–3 detected features per map
(B-11, B-14, B-15). Alternative: report all features with equal weight — rejected, it would
present detector noise as physics.

**If wrong.** If the wider windows come from `prepare_real` rather than the data, the headline is
an artefact; it is applied identically to theory, which protects the comparison but not the
absolute widths. Not yet checked with a second preprocessing.

**Run.** No new computation; all numbers taken from B-13 (`figures/b_task1/task1_numbers.txt`)
and B-17 (`docs/b_fit_residuals_40mV.csv`), cross-checked against those files when writing.

**Numbers.** *not measured* (no new run).

**Breaks / Task 3.** Window widths under a second, independent preprocessing (e.g. curvature
map) would make the headline much stronger; not done.

---

### B-19 · 2026-12-16 · The "wider real windows" result survives a second cleaning only for Oh 2021

**Decision.** Downgrade the Task 1 headline: real pinned windows are robustly wider than IPT's
only for oh2021/fig1c; for Wong 2020 and Choi 2021 the result depends on how the map is cleaned,
so it is a hint, not a finding. `prepare_curvature` (−d²/dE² with 2 mV smoothing, sharing only
the crop with `prepare_real`) is kept as the cross-check.

**Why / alternatives.** B-18 flagged that the headline could come from `prepare_real`. Repeating
the B-13 and B-17 comparisons with an independent cleaning tests that. Alternative rejected:
keep whichever cleaning gives the clearer result — that would be choosing the method by its
answer.

**If wrong.** If curvature is simply the worse cleaning on real data (it amplifies noise and
matches fewer windows: choi 1/6), the original headline may be right after all and this entry
undersells it. Undecidable without ground truth; the honest statement is "cleaning-dependent".

**Run.** `git show c382b4c:docs/c_real_matches_40mV.csv > /tmp/c_real_matches_40mV_c382b4c.csv`
then `./.venv/bin/python scripts/b_window_robustness.py --matches /tmp/c_real_matches_40mV_c382b4c.csv`
(deterministic; authors' axes for the best-match rows).

**Numbers.** Median pinned-window width, prepare_real | prepare_curvature:
IPT grid 0.42 (n=634) | 0.42 (n=637); wong2020 fig1c_low_res 0.69 (n=4) | 2.85 (n=1);
**oh2021 fig1c 1.02 (n=4) | 0.96 (n=5)**; choi2021 fig4a 0.64 (n=7) | 0.40 (n=6).
Best match, median width data − theory: wong low_res +0.48 | no match; wong high_res
+0.22 | −0.04; wong fig3a +0.14 | −0.01; **oh fig1c +0.94 | +0.17**; choi +0.46 | −0.30.
near-hit, cover2s: n/a.

**Breaks / Task 3.**
- On clean IPT renders both cleanings give the same median (0.42): the disagreement is
  specific to real maps (noise, background), i.e. real-map window widths are fragile.
- `docs/task1_compare.md` (merged in main, B-18) states the headline too strongly; needs an
  update to match this entry.
- wong2020 low_res under curvature yields one 2.85-wide window: the tracker sits near 0 across
  most of the map; that panel is unusable with this cleaning.

---

### B-20 · 2026-12-16 · `task1_compare.md` updated to the B-19 robustness result

**Decision.** The Task 1 write-up now says the wider-windows result is firm for Oh 2021 and
cleaning-dependent for Wong 2020 and Choi 2021, with the robustness table from B-19.
Supersedes B-18's headline wording, not its structure.

**Why / alternatives.** The merged draft (B-18) stated the headline more strongly than B-19
supports. Alternative: leave it and add a footnote — rejected, the first sentence is what gets
read.

**If wrong.** If curvature is the worse cleaning on real data, the write-up now undersells the
Wong/Choi result (see B-19 "If wrong").

**Run.** No new computation; numbers from B-19's run.

**Numbers.** *not measured* (no new run).

**Breaks / Task 3.** None new.

---

### B-21 · 2026-12-16 · Ablation boxes for C in raw units; "far branch" defined as |E| > 15 mV

**Decision.** For C's Task 3 ablation ("which features drive the fit"), B exports one box per
detected feature in raw units (gate V × bias mV), not masks: C converts boxes to pixel masks with
the axes it fits with. Features: pinned windows (B-6), resets (onset→fade × bottom→top energy,
B-5/B-7), and **far branches, defined here as runs of ≥ 2 columns where the tracked band is more
than 15 mV from 0** (no organiser definition exists). Boxes padded by 2 mV and half a column.
Five STM panels at ±40 mV (C's pinned fits); oh2021 under both cleanings (B-19).

**Why / alternatives.** C's call: masks built by B on B's ν could land in the wrong place under
C's axes. Detection runs on the authors' ν (all windows matched there, B-17); ν is mapped back to
gate through the panel's own (ν, gate) pairs, so the boxes do not depend on that choice.
Alternative for far branches: everything outside the pinned windows — rejected, it would overlap
the reset boxes.

**If wrong.** If the 15 mV threshold does not match what C or the judges mean by "far branches",
that ablation answers a different question. Reset boxes inherit weak real-data reset detection
(B-15): agreed with C to treat resets and far branches as exploratory, windows as the main result.

**Run.** `git show c382b4c:docs/c_real_matches_40mV.csv > /tmp/c_real_matches_40mV_c382b4c.csv`
then `./.venv/bin/python scripts/b_ablation_boxes.py --matches /tmp/c_real_matches_40mV_c382b4c.csv
--out docs/b_ablation_boxes.csv` (deterministic). Check inline: all 72 boxes inside their panel's
raw ranges and not inverted; one conversion verified by hand (wong window ν −3.34…−2.40 → gate
−31.5…−21.5 V with the authors' 0.7 V + 9.48 V/ν).

**Numbers.** 72 boxes. Windows / resets / far branches: wong fig1c_low_res 4/2/2, fig1c_high_res
3/3/5, fig3a 4/5/4, oh fig1c 4/3/5 (curvature 5/3/4), choi fig4a 7/3/6. Ablation results (Δr*,
flips): *not measured* by B — C runs them.

**Breaks / Task 3.** Bias boxes are in raw bias; C's fitted `de0`/`gamma_tip` shift energies by
up to ~2.5 mV per unit ν, comparable to the 2 mV padding, so C should apply its own shift when
masking.

---

### B-22 · 2026-12-16 · Ablation boxes fixed: far branches split by sign, resets ±0.25 ν

**Decision.** Two fixes from C's review of B-21. Far branches: runs where the band is > +15 mV
and runs where it is < −15 mV are separate boxes. Resets: gate range switch_nu ± 0.25 ν (bias
still bottom → top energy). Window boxes unchanged. Supersedes B-21's reset and far-branch boxes.

**Why / alternatives.** `runs(|e| > 15)` merged a jump from −20 to +20 mV into one box spanning
0 mV (5 boxes). Onset → fade spans up to 3.1 ν on real data (about half the map), so masking it
removes far more than the reset. Fixed width keeps the control masks comparable.

**If wrong.** ± 0.25 ν may cut off part of a genuinely wide overlap; acceptable for exploratory
ablations (B-21).

**Run.** `./.venv/bin/python scripts/b_ablation_boxes.py --matches /tmp/c_real_matches_40mV_c382b4c.csv
--out docs/b_ablation_boxes.csv`. Checks inline: far-branch boxes spanning 0 mV: 0; reset box
width 0.50 ν for all; window rows byte-identical to the B-21 file (`d82985c`).

**Numbers.** 77 boxes (was 72): far branches wong low_res 3, high_res 5, fig3a 5, oh 6 (curv 5),
choi 7; windows and resets counts unchanged. Ablation results: *not measured* by B.

**Breaks / Task 3.** None new.

---

### B-23 · 2026-12-16 · C's ablation with B's boxes: windows do not drive the fit

**Decision.** In the final summary, report pinned windows as a Task 1 *data vs theory* finding
(Oh 2021 wider than IPT, B-19/B-20), **not** as evidence for which cascade fits best. No change
to `features.py`.

**Why / alternatives.** C masked B's boxes (`e9e46ba`) and compared with same-size block controls
from the same energy rows. Windows: top-1 cascade never changes (0/6), effect not consistent
against controls (above them on two Wong panels, inside/below on Oh and Choi). Resets/far branches
(exploratory): top-1 changes in 2/12 runs, both on Wong high_res, where a random same-size block
also changes it, so that map is fragile, not feature-driven. What does drive the fit: fitting only
|E| ≤ 10 mV changes the winner on all 5 panels, i.e. the outer energy band dominates.
Alternative ruled out: claiming "windows/resets explain the match" — not supported by the controls.

**If wrong.** Only 6 window runs and 12 reset runs; a small window effect could be hidden. The
Task 1 width difference itself does not depend on this ablation.

**Run.** C's run, not B's: `scripts/c_b_box_ablation.py`, output `docs/c_b_box_ablation.csv`, log
`docs/log_c_physics.md` (main `cac6ef3`, branch `c/j1-ablation`). Input boxes:
`docs/b_ablation_boxes.csv` at `e9e46ba`.

**Numbers.** Top-1 changes: windows 0/6; resets/far branches 2/12 (both Wong high_res, matched by
a random control); |E| ≤ 10 mV only: 5/5 panels change. Δr* per box: see C's CSV, *not copied here*.

**Breaks / Task 3.** Task 3 conclusions must not lean on window or reset features; the outer
band (|E| > 10 mV) is what the fit uses. Wong high_res is fragile under any masking.

---

### B-24 · 2026-12-16 · Polish from review: abs() bias step, reproduce path, pytest coverage

**Decision.** (1) `prepare_real` and `prepare_curvature` use `abs(median(diff(bias)))` as the bias
step. (2) `docs/task1_compare.md` Reproduce section reads `docs/c_real_matches_40mV.csv` from main
instead of `git show c382b4c:… > /tmp/…`. (3) New `tests/test_features.py` (5 tests).

**Why / alternatives.** Review of PR #3. (1) A descending bias array gave a negative sigma, so
`gaussian_filter1d` raised; reviewer flagged only `prepare_curvature`, `prepare_real` had the same
bug. Alternative (sort bias inside) ruled out: changes output row order for callers. (2) The main
file is byte-identical to `c382b4c` (`git diff --quiet c382b4c HEAD -- docs/c_real_matches_40mV.csv`).
Older log entries keep their `/tmp` commands (append-only). (3) B's module had no pytest coverage.

**If wrong.** Nothing changes for ascending bias (all current data), so no earlier number moves.

**Run.** `./.venv/bin/python -m pytest -q` → 29 passed in 9.5 s. Tests: 46-entry vector + names;
known clean sawtooth (resets −2.5/0/2.4) → 3 resets within 0.15 ν; `from_pseudo` on
`draw(1, "easy", "noisy-tip", seed=7300)`; both prepare functions with descending bias give the
reversed ascending result. With the old `features.py` the two descending tests fail (2 failed,
3 passed). Decisions gate ok (20 entries).

**Numbers.** No benchmark rerun: ascending-bias output unchanged by construction.

**Breaks / Task 3.** None.

---

### B-25 · 2026-12-16 · task1_compare §4: cite C's logged strain test, drop A's spot check

**Decision.** §4 of `docs/task1_compare.md` now cites C's strained-vs-unstrained QMC test
(`docs/log_c_physics.md` Entry 7, `docs/c_qmc_strain_j1.csv`) instead of "A also reports … 0.26 vs
0.11, 0.48 vs 0.23, 0.32 vs 0.21". The 12-of-15 corner sentence stays.

**Why / alternatives.** A's request: those numbers came from an audit spot check that was never a
logged test (A's entry 40). C's version is logged and reproducible.

**If wrong.** Only the cited source changes; no B number depends on it.

**Run.** None by B. Numbers quoted from `docs/c_qmc_strain_j1.csv` (main `1124035`): strained beats
unstrained inside |E| ≤ 10 meV on wong1c / oh1c / choi4a; with only |E| > 22 meV kept the advantage
shrinks or reverses (refit Δr* −0.034 / −0.030 / −0.160); wong fig3a strained r* 0.636 vs best IPT
0.510 (full, refit axes).

**Numbers.** As above.

**Breaks / Task 3.** None.

---

### B-26 · 2026-12-16 · Window-centre extractor for A's same-device test (not run on real data)

**Decision.** New `scripts/b_window_centres.py`: pinned-window centres in gate volts (midpoint of
first and last pinned column) plus consecutive spacings, for Wong fig1c (cascade_hunters) and Oh
fig1f (A's md5-checked loader in `scripts/real_oh_device_b.py`). Only extracts; no verdict.

**Why / alternatives.** A's Ask 1, option 1: same device and gate, so the gate spacing between the
same two windows should match across both maps; no filling assignment needed. Centres, not edges,
because real windows are wider than theory (B-19) and width may change between 6 K and 0.2 K.
Option 2 (tune on Wong, apply to fig1f) ruled out by A: thresholds would cross the 6 K → 0.2 K change.
Frozen settings, nothing new tuned: `prepare_real` + `find_pinned_windows` (B-6, B-11).

**If wrong.** Detection is in columns and mV, so the gate centres do not depend on the gate→ν map
except through the |ν| ≤ 3.8 crop; for fig1f the ν map must be given (`--v-cnp`, `--dv-per-nu`).

**Run.** `./.venv/bin/python scripts/b_window_centres.py --selftest` → SELFTEST PASSED. Synthetic
sawtooth on a fig1f-like gate grid (−37.6…−12.2 V, 0.2 V step), two windows with centres −32.0 and
−22.4 V: recovered exactly (spacing 9.60 V) for clean, windows widened 0.6 V each side, noise 0.1,
lever arm 10.5 instead of 9.4 V/ν, and descending gate order. `pytest` 44 passed.
**Not run on real maps:** A writes the PASS / FAIL / INCONCLUSIVE rule into A's log first. fig1f is
not on this machine yet.

**Numbers.** Real: *not measured* (waiting for A's rule).

**Breaks / Task 3.** If fewer than two windows match in both maps → INCONCLUSIVE ("no reliable
second marker"), per A.

---

### B-27 · 2026-12-16 · Same-device extraction run (A's entry 44): Oh fig1f has 1 window

**Decision.** Ran `scripts/b_window_centres.py` on the three maps exactly as pre-registered in A's
log entry 44 (`docs/log_c_ml.md` on `a/axis-fit`). Only change to the script: `--v-cnp` /
`--dv-per-nu` now also apply to `--wong`, so all maps use V_cnp 1.36 V, 9.400 V/ν and the
|ν| ≤ 3.8 crop cuts every map at −34.36 V (A's request; the authors' nominal 0.70 V / 9.48 V/ν
would crop Wong at −35.3 V). B extracts only; A scores and logs the verdict (A's entry 46).

**Why / alternatives.** Pre-registration: rule fixed before extraction. No setting changed per map,
no window removed by hand.

**If wrong.** See A's entry 44 failure modes (n ≤ 2–3, superconducting gap near E = 0 at 0.2 K).

**Run.** `features.py` md5 264faa8be596899cee5bea1d68c763f8 (identical to main 1124035, as entry 44
requires). fig1f downloaded from Zenodo 5722484 to `~/ch-data-scout/oh2021_zenodo/fig1f`, md5
8c3ea5b80f0904d5290dfdad37fe1a39 (not committed).
`./.venv/bin/python scripts/b_window_centres.py --wong fig1c_high_res --v-cnp 1.36 --dv-per-nu 9.400`
(same with `fig1c_low_res`, and `--fig1f ~/ch-data-scout/oh2021_zenodo/fig1f`). Deterministic.
Selftest still PASSED.

**Numbers.** Window centres (gate V):
- Wong fig1c_high_res (primary): −14.350 (edges −17.050..−11.650, 37 cols, width 0.57 ν),
  −6.550 (−9.100..−4.000, 35 cols, 0.54 ν); spacing 7.800 V.
- Wong fig1c_low_res (not a verdict): −26.5, −10.5, +12.0, +24.0; spacings 16.0, 22.5, 12.0 V.
- Oh fig1f: 1 window, −15.800 (edges −21.600..−10.000, 59 cols, width 1.23 ν); −36.6 V column
  dropped by A's loader.

**Breaks / Task 3.** With 1 Oh window, n = 1 < 2, which entry 44 defines as INCONCLUSIVE (A to
confirm). Note: the Oh window's upper edge −10.0 V is the last column of fig1f, so it is truncated
by the map edge and its centre is not a true centre.

---

### B-28 · 2026-12-16 · task1_compare §4: fig3a comparison caveat, strain dropped as widening candidate

**Decision.** Two corrections from C to §4 of `docs/task1_compare.md`. (1) After "r* 0.636 vs 0.510":
not like-for-like (QMC and IPT templates use different processing and fit settings; under other
settings the same comparison gave 0.48, `docs/task3_explore.md` §5). (2) Strain removed as a
candidate for the wider real windows: D's `strain_control()` finds 0.15 % strain *narrows* windows
(−0.35 / −0.28 / −0.15 ν, `docs/task3_explore.md` line 322 on main `7ae438f`). Only IPT's own bias
vs QMC goes in the widening direction.

**Why / alternatives.** Both checked on main before editing (task3_explore §5: "not like-for-like
… Sam 0.48 vs Michael 0.64"; D's table: "narrower, earlier resets"). Keeping "strain widens" would
contradict a teammate's measurement.

**If wrong.** Only the interpretation sentence changes; no B number depends on it. B-20's headline
(Oh windows wider than IPT) is unaffected.

**Run.** None by B (text edit, sources quoted).

**Numbers.** As quoted above.

**Breaks / Task 3.** "Why theory fails" now has one candidate left (IPT vs QMC bias, D's comparison).
Also: C agrees with B-27's INCONCLUSIVE read (n = 1, edge-truncated); verdict is A's entry 46.

---

### B-29 · 2026-12-16 · Same-device test scored INCONCLUSIVE; window position depends on gate resolution

**Decision.** (1) A scored B-27's extraction INCONCLUSIVE (A's log entry 46): one Oh fig1f window and
one Wong high_res window inside the candidate range, so n = 1. No re-run with other settings (that
would be a post-hoc second test). Table wording: "inconclusive: no reliable second marker".
(2) New Limitations bullet in `docs/task1_compare.md`: window positions and widths depend on gate
resolution. (3) §4 wording: "0.15 % strain" → "0.15 % strain + relaxation (QMC #3 vs #2)".

**Why / alternatives.** (1) Pre-registered rule (A's entry 44). (2) A's post-hoc observation from
B-27's numbers: Wong fig1c_low_res (1.0 V steps) merges high_res's (0.15 V) two windows
(−14.35, −6.55 V) into one (−10.5 V) and finds one at −26.5 V that high_res does not, at the same
temperature and cooldown. Task 1's Wong width (0.69 ν, B-13) is from low_res. A also notes the Oh
window's extra width (−21.6 to −17.4 V, ν −2.0 to −2.4) sits in Oh's superconducting-gap range,
a failure mode listed in entry 44 in advance. (3) `docs/task3_explore.md` §2.2: QMC #3 differs from
#2 in strain *and* lattice relaxation, so `strain_control()` measures both together (teammate review
after PR #11).

**If wrong.** Nothing numeric changes. B-20's Oh headline is from one panel and untested against
resolution, now stated.

**Run.** None new; numbers from B-27 and A's entry 46.

**Numbers.** As in B-27.

**Breaks / Task 3.** Window widths are only comparable between maps of similar gate step; Wong
window claims stay withdrawn. At 0.2 K the superconducting gap can mimic a pinned band near ν −2..−3.

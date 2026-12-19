# What is "in focus"? A physics-guided controller for SEM autofocus and autostigmation

**Microscopy Hackathon 3 · Challenge 3.25 (SEM-FASTGym) · Lakshmi Nivas Reddy R · IISc Bengaluru site**

**What the expert's setting maximises.** In 38 of the 40 SEM-FASTGym volumes, the focus and
stigmation setting chosen by the expert is exactly the setting with the most mid-frequency power
in the image spectrum.

**A controller built on that.** It takes two extra images at focus ±2 steps, lets three small
classifiers (trained on other volumes) estimate the error on each axis from the spectra, jumps
there, and then climbs mid-frequency power one step at a time. No reinforcement learning.

**Result on volumes no model was trained on.** Started from every recorded setting of every
held-out volume (25,346 runs), it stops on the expert's exact setting in **76.9%** of runs,
against **76.1%** for PPO agents retrained without those volumes (mean of three seeds: 77.1%,
74.3%, 77.0%). Forty volumes do not resolve that difference (+0.7 points, 95% CI −9.4 to +10.2):
a gap of up to ten points either way is not excluded. It uses **31% fewer images** (15.8 vs 23.0
per run; 20% fewer on runs where both succeed). Counting only runs that finish within 20 images,
it is at **68.7% vs 45.8%** (+22.8 points, 95% CI +14.3 to +31.3).

![budget](figures/budget.png)

Terms used below. A *volume* is one specimen area imaged on a lattice of (focus, stigX, stigY)
settings; a *step* is one lattice spacing. The *label* is the setting the expert marked as best.
A *run* starts from one recorded setting (the *start point*) and is an *exact success* if the
controller stops on the label within 50 images. *Held-out* means the volume was in no model's
training data: the 40 volumes are split into 5 *folds*, and each fold is tested with models
fitted on the other four. A *probe* is an extra image taken at a different focus. The *margin*
is the two steps beyond the recorded lattice where the simulator synthesizes images.

## Results

### Every recorded start point (25,346 runs per method)

Each held-out volume is started from every one of its recorded settings. PPO's numbers are the
SEM-FASTGym repository's own exhaustive held-out evaluation of the agents we retrained with its
5-fold pipeline (`scripts/run_cv5.py`, seeds 0, 1 and 2, the repository's default; its output
files are in `ppo_retrained/`), averaged over the three seeds for each start point; ours come from
the official `evaluate_controller` harness with the same split, margin (2) and budget (50
images). Images are counted as the simulator counts them, with the start image as image 1; PPO runs
that reach the repository's cap of 50 moves (8.9%) are counted as 50, the simulator's budget.
"Exact success" pools all runs; "mean of per-volume success" averages the 40 volumes' rates.

| Method | Exact success (95% CI) | Mean of per-volume success | Images per run |
|---|---|---|---|
| **Jump + mid-band refine (ours)** | **76.9%** (64.0–88.5) | 78.1% | **15.8** |
| PPO, retrained per fold (mean of 3 seeds) | 76.1% (67.3–84.1) | 77.7% | 23.0 |
| Mid-band hill climb, no classifier (ours) | 64.7% (52.9–76.2) | 65.7% | 19.8 |

The third row is the refine step on its own, started from the initial setting with no jump and
no classifier (its band is still chosen on the training volumes). The single PPO seeds score 77.1%, 74.3% and 77.0% in 23.5, 22.9 and 22.7 images. Paired over the
same starts, jump + refine minus PPO: success +0.7 points (95% CI −9.4 to +10.2), images −7.2
per run (95% CI −9.0 to −5.5), i.e. −31%. The interval on success is wide because volumes
differ a lot from one another (see Finding 3): the data cannot rule out our controller being 9
points worse or 10 points better. The saving in images is clear; part of it is that our
failures end sooner (16.6 images against 32.6), and on runs where both methods succeed it is 20%
(15.6 against 19.5). Our runs end within one step of the label in 84.0% of cases; PPO's in
88.1%.

**Under a tighter image budget.** The same runs, counted as a success only if the controller had
stopped on the optimum within the budget. Neither controller is told the budget.

| Image budget | 12 | 15 | 18 | 20 | 25 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|---|---|
| Ours | 17.2% | 44.9% | 60.4% | 68.7% | 75.1% | 76.6% | 76.9% | 76.9% |
| PPO, retrained | 6.1% | 19.1% | 35.7% | 45.8% | 63.4% | 70.8% | 75.1% | 76.1% |
| Difference (points) | +11.1 | +25.8 | +24.7 | +22.8 | +11.7 | +5.8 | +1.8 | +0.7 |
| 95% CI | +7.6 to +14.9 | +19.0 to +33.1 | +16.6 to +33.1 | +14.3 to +31.3 | +2.4 to +20.6 | −3.9 to +15.0 | −8.3 to +11.2 | −9.4 to +10.2 |

Two caveats. Our controller never succeeds in fewer than 11 images, so below that it scores
zero. And PPO was trained for a 50-image budget; an agent trained for a smaller one
might do better. The repository re-evaluates its saved agents at a smaller cap in the same way
(`baselines/rl_reeval.py`).

**By magnification** (nominal magnification of the held-out volume, every start point). Each row
has 4 to 11 volumes, so no interval is given, and magnification is tied up with acquisition date
and lattice step; the table shows where each method does well, not why.

| Magnification | Volumes | Ours | PPO, retrained | Ours: images | PPO: images |
|---|---|---|---|---|---|
| not recorded (vol_01–07) | 7 | 100.0% | 87.3% | 13.7 | 19.1 |
| 3,500–5,000× | 4 | 84.0% | 82.6% | 16.2 | 21.1 |
| 10,000× | 8 | 71.2% | 78.7% | 17.0 | 23.4 |
| 15,000–20,000× | 11 | 76.5% | 80.1% | 15.7 | 23.1 |
| 25,000–40,000× | 10 | 72.4% | 65.3% | 15.7 | 24.4 |

### All methods, 64 start points per volume (2,560 runs per method)

![results](figures/results.png)

| Method | Saw test volumes | Exact success (95% CI) | Images per run |
|---|---|---|---|
| **Jump + mid-band refine (ours)** | No | **78.8%** (67.4–89.1) | **15.6** |
| PPO, retrained per fold (seed 0 only) | No | 80.2% (72.2–87.1) | 22.7 |
| PPO, authors' deployment bundle | **Yes** | 88.0% (81.5–93.2) | 21.6 |
| Mid-band hill climb, no classifier (ours) | No | 65.7% (55.0–75.8) | 19.5 |
| Defocus-pair jump, up to 4 rounds, no refine (ours, fold 0 only) | No | 43.2% (18.8–69.3) | 11.5 |
| Naive hill climb, high/low ratio (fold 0 only) | No | 11.3% (3.5–21.5) | 24.5 |

All methods here run through `sem_fastgym.evaluate_controller` from identical start points (64
per held-out volume, the same start points for every method); the retrained PPO here is the
seed-0 agent only, exported to ONNX. For our two controllers these 2,560 runs are a subset of the
every-start runs above and reproduce inside them exactly; for PPO the two evaluations differ
slightly (see "Two stop rules" under Limitations). Paired over the same starts:

| | Success difference | Images per run |
|---|---|---|
| Ours − retrained PPO | −1.5 points (−11.1 to +7.0) | −7.2 (−9.1 to −5.4), i.e. −31% |
| Ours − retrained PPO, folds 1–4 only | −2.8 points (−14.1 to +6.7) | −7.5 (−9.8 to −5.4), i.e. −32% |
| Retrained PPO − authors' bundle | −7.7 points (−11.6 to −4.4) | +1.2 (−0.1 to +2.4) |

Where both methods succeed (1,754 of these runs) the saving is 22% (15.3 vs 19.8 images); the rest
of the saving comes from failures, which PPO takes longer to reach (32.8 images) than we do (16.1).
Intervals throughout are bootstrap over volumes (20,000 resamples).

### A harder split: one acquisition date held out

The 40 volumes were acquired on 7 dates, and in the 5-fold split every date has volumes on both
sides. Here each date is held out in turn (7 folds; classifiers and band fitted on the other
dates) and our controllers are run from 64 start points per volume. The comparison is run for
run with the 5-fold results from the same start points.

| | 5-fold split | Date held out (95% CI) | Difference (95% CI) |
|---|---|---|---|
| Jump + mid-band refine, all 40 volumes | 78.1% in 15.6 images | 78.7% (67.8–88.5) in 17.2 | +0.6 points (−5.8 to +8.9) |
| the same, 30 volumes whose band is the same in both splits | 83.0% in 15.5 images | 80.4% in 17.4 | −2.6 points (−4.5 to −1.0) |
| Mid-band hill climb, those 30 volumes | 70.6% | 70.6% | 0.0 (identical run for run) |

The overall rate is unchanged, but two effects are mixed in it. First, for 10 volumes the fold
they fall in under this split selects the other of the two bands (4–5 instead of 3–5, or the
reverse), and that moves results both ways, with or without a classifier: vol_10 and vol_25 go
from 0% to 100% and 94% because their label is the maximum of the other band, while vol_09 and
vol_08 lose 39 and 34 points (the climb alone loses 42 and 25 points there). Second, on the 30
volumes whose band is the same in both splits the climb alone is identical run for run, and jump
+ refine is 2.6 points lower (14 volumes lower, 1 higher) and takes 17.4 images instead of 15.5.
Only the classifiers differ in that comparison, so they do lose some accuracy when the whole
date is new. PPO was not retrained under this split, so
there is no PPO number to set beside these, and the dataset does not say which of its 10
materials each volume shows, so holding out a date is the nearest test the files allow. Table: `final/session_split.md`.

## Three findings

### 1. In 38 of 40 volumes the expert's optimum is the maximum of mid-frequency power

For every recorded setting we computed the log power spectrum in 8 angular × 8 radial bins
(radial bands numbered 0 to 7, log-spaced from 0.02 to 0.75 of Nyquist; logs are natural logs).
In **38 of 40 volumes** the expert-labelled optimum is exactly the setting with the highest mean
log power in radial bands 3–5; in the other two it is one step away. Bands 3–5 span 0.08–0.30 of
Nyquist, periods of 7 to 26 pixels. That is a frequency in pixels, not in nanometres: the
volumes range from 3,500× to 40,000×.

| Sharpness measure | Expert optimum is its maximum | Mean distance of the maximum |
|---|---|---|
| Mean log power, bands 3–5 | 38/40 | 0.05 steps |
| Mean log power, bands 2–4 (the first band we tried) | 36/40 | 0.20 steps |
| Mean log power, bands 2–5 | 38/40 | 0.05 steps |
| Other mid bands (2–3, 3–4, 4–5, 1–3) | 32–37/40 | 0.20–0.50 steps |
| Mean log power, bands 1–2 | 24/40 | 1.23 steps |
| High/low ratio, bands 4–7 minus 0–1 (the naive baseline's measure) | 18/40 | 4.75 steps |

Why mid frequencies: across the settings of one volume, bands 2–4 change by 3.0–3.4 log units
(median over volumes), band 5 by 2.2, the lowest band by 1.3 and the top band (0.48–0.75 of
Nyquist) by only 0.6. A plausible reading, which we did not test: at the lowest frequencies the
transfer function is close to 1 whatever the blur, and the top band is at the noise floor, so
neither says much about blur. We did not work out why the high/low ratio peaks so far from the
label (4.8 steps away on average).

Some of these maxima are narrow. For bands 3–5 the label leads the next-best setting by a median of 0.19 log units, but in
4 of the 38 volumes by less than 0.03 (the smallest lead is 0.0002), about the size of its
deficit in the two exceptions (0.004 and 0.018). There is one image per setting and no estimate of
frame noise, so for those volumes "the label is the maximum" may be within noise.

The controller's band is chosen per fold from these eight candidates on the 32 training volumes
only (bands 3–5 in four folds, 4–5 in one; it matches 30–31 of the 32 training optima). In the
four folds that chose bands 3–5, bands 2–5 scored exactly the same on the training volumes and
the code took the later entry in its list. With the band each fold selected, the label is the
maximum in 36 of the 40 held-out volumes.

Astigmatism has a signature in the spectral log-ratio between a defocused probe and the current
image: a cos 2θ pattern across direction whose sign flips with the sign of the stigmator error.
The stigY pattern is the stigX pattern rotated by about 45° (fitted: 44°; the angular bins are
22.5° wide), as expected for two quadrupole stigmators.

![physics](figures/physics.png)

*Log-ratio of the spectrum at focus +2 steps to the current spectrum, bands 2–5, against
direction, mean over direction removed and averaged over the 40 volumes; focus and the other
stigmator are at the label.*

At ±2 steps of stigmator error the pattern has an amplitude of 0.77–0.87 log units and a cos 2θ
fit explains 98–99% of the mean curve; the single-volume curves have the same sign as the mean in
38 to 40 of the 40 volumes. With no stigmator error the amplitude is 0.06.

### 2. A fair RL baseline, and a controller without RL

The PPO bundle shipped with SEM-FASTGym is the deployment model: its metadata id is
`plain47_64_64_32_all40`, and the repository's README labels the deployment export "All 40
Volumes". On any cross-validation fold it has therefore seen the test volumes. The repository also provides
the held-out protocol (`scripts/run_cv5.py`), so we retrained PPO per fold with it (three seeds,
3.5 M steps each) and used that as the baseline. On the same 64-start sample the retrained
seed-0 agent scores 7.7 points below the shipped bundle (95% CI 4.4 to 11.6).

Our controller needs no reinforcement learning:

1. **Defocus-pair jump (3 images to measure, 1 to move).** Take probe images at focus +2 and
   −2 steps. Under the image model the benchmark itself uses (spectrum ≈ specimen × MTF² +
   noise), the log-ratio of a probe spectrum to the current spectrum cancels the specimen
   wherever the signal is well above the noise floor. Three gradient-boosted classifiers, one
   per axis, estimate the (focus, stigX, stigY) error from 192 features: the two log-ratios
   (128) and the shape of the current spectrum (64, which is not specimen-free). The controller
   jumps to the estimated optimum.
2. **Mid-band refine.** Greedy ±1 coordinate ascent on mid-band power from there; stop when no
   neighbour is higher.

Step 1 is the defocus-pair idea of MAPFoSt (Binding, Mikula & Denk, *Microsc. Microanal.* 19:38,
2013), whose Gaussian MTF model the benchmark's simulator also uses. The differences: a
classifier stands in for MAPFoSt's fitted aberration model, no aberration coefficients are
estimated, and the probe offset is two lattice steps, which is a different defocus in each
volume (16 to 160 DAC units). An earlier name for this step, "phase diversity", survives in the
code (`pd`, `pdafas`); "defocus pair" is the accurate term.

Do the classifiers use the astigmatism pattern of Finding 1? On held-out settings they get each
stigmator axis exactly right 41–42% of the time. With all dependence on direction averaged out
of the features at test time this falls to 14–15%, where always guessing the most frequent value
gives 11.5%. Averaging it out of the two probe ratios only gives 28–30%, and out of the current
spectrum's shape only 34–35%. So the stigmator estimate does rest on the directional pattern,
and about half of that comes through the probe ratios. This is an ablation of fitted models at
test time; it does not show what a model trained without those features would do.

The three classifiers take about four minutes per fold to fit on a laptop CPU. The image count
grows slowly with the starting error: over every start point, 13.45 images from one step away
(240 runs) and 16.64 from ten or more steps (2,872 runs), against 19.71 and 28.92 for the retrained
PPO, because a jump costs one image whatever its length (see Limitations).

### 3. Where it fails: local maxima of the same measure

![per volume](figures/per_volume.png)

The two methods reach about the same average in different ways (every start point; PPO averaged
over its three seeds). Ours is nearly all-or-nothing per volume: 100% on 20 volumes, 25% or less
on 7. The retrained PPO is at 100% on none and at 25% or less on 2. Ours is higher on 30
volumes, PPO on 9, and 1 is tied; each method is below 60% on 9 volumes, and only 5 of those are
shared.

Of the 25,346 every-start runs, 5,857 fail (23.1%). Sorted by the mid-band power of the setting
the run ended on:

| Where the failed run ended | Share of failures |
|---|---|
| One step from the label, on a setting with higher mid-band power than the label | 30.7% |
| Further from the label, on a setting with higher mid-band power than the label | 1.5% |
| On a local maximum with lower power than the label | 60.4% |
| Stepped beyond the simulator's margin (episode ends) | 7.3% |
| Stopped inside the margin, outside the recorded lattice | 0.1% |

- **The label is not the maximum (vol_10, vol_25, vol_35, and partly vol_12).** On the first
  three volumes 1,799 of 1,801 runs end on one neighbour of the expert's setting (a different
  one in each volume), whose mid-band power is higher than the label's by 0.004 to 0.03 log
  units. Our controller scores 0% there by construction. With one image per setting, differences
  this small may be within frame noise, so these may be near-ties that the exact-match metric
  scores as failures. On vol_10 the retrained PPO also scores 0%; on the other two, using a
  different image statistic, it scores 99% (vol_25) and 42% (vol_35). For vol_25 and vol_12 the
  label is the maximum for bands 3–5 but not for bands 4–5, the pair selected in their fold; on
  vol_12, 89 runs end on settings with higher power than the label, most often (1, 1, 1).
- **Local maxima next to the optimum (vol_16, vol_22, vol_13, vol_14).** The most frequent end
  points are one focus step plus one or two stigmator steps from the optimum, such as
  (1, −1, −1), (1, 0, −1) and (1, 1, 1), or two focus steps away on the focus axis (vol_14). A
  ±1 move along a single axis lowers the power from there, so a coordinate climb stops. The
  diagonal ones are what one would expect if the specimen has a preferred direction, so that
  defocus trades against astigmatism; we did not test that explanation, and we did not evaluate
  a climb with diagonal moves.
- **A spike on a plateau (vol_12, vol_13).** In vol_13 one stigmator step lowers mid-band power
  as far as three steps do (figure below). In vol_12 most of the drop also comes with the first
  step (about 0.5 of 0.7–0.8 log units for bands 3–5). Away from the optimum there is little or
  no slope to follow. Their lattice steps (80 DAC focus, 180 DAC stigmator at 25,000×) are 3.6
  and 7.0 times the step that the authors' own controller uses at that magnification
  (`resolve_step_dac` in `scripts/afas_rl_v2.py`, a fit for their Hitachi SU7000 at 13 kV and
  7 mm working distance). For every other volume with a recorded magnification the ratio is
  between 0.35 and 2.3. The retrained PPO, whose observation carries a five-step history, still
  reaches 92% on vol_12 and 47% on vol_13.

So the measure that makes the controller fast is also where it breaks: it trusts mid-band power
completely, and that trust is misplaced on about a quarter of the volumes.

![step regimes](figures/step_regimes.png)

*Mid-band power (bands 3–5) along the stigX axis through the label, relative to the label, for
three volumes: one lattice step is a small change in vol_10, a gradual one in vol_01 and the
whole drop in vol_13.*

## What did not work

- **Jump alone.** On held-out volumes the classifiers put focus within ±1 step for 89–97% of
  start points (per fold), but get each stigmator axis exactly right for only 36–47%, and all
  three axes for 12–19%. Jumping and re-probing, up to four rounds, without the refine step gives
  43.2% (fold 0).
- **Jump, then PPO** instead of the mid-band refine: no saving on fold 0 with the shipped bundle
  (93.8% in 20.5 images, against 94.1% in 20.7 for PPO alone; 32 starts per volume, runs in
  `results_fold0_hybrid/`). PPO re-explores its neighbourhood wherever it starts: from one step
  away the shipped bundle averages 15.0 images (21 runs in the 64-start sample, minimum 5) and
  the retrained agents 19.7 (all 240 such starts, mean of three seeds).

## The model fitted on all 40 volumes

Every number above comes from models that never saw their test volumes. For use on a microscope
the controller should be fitted on all the data, as the authors did for their deployment bundle:
`pdafas.train_deploy` fits the three classifiers on all 25,346 recorded settings, chooses the
refine band on all 40 volumes (bands 3–5) and writes `deploy/pdafas_all40.pkl.gz` (8 minutes on
a laptop CPU; scikit-learn 1.6.1 is needed to load it):

```bash
python -m pdafas.train_deploy --data ../data/sem_fastgym_v1 --repo .. --tables results_cv5/tables_v2 --out deploy --evaluate
```

Run from the same 64 start points per volume, this model scores 93.8% in 11.5 images per run, and
the authors' bundle 88.0% in 21.6. **Neither figure is a held-out result**: both models have seen
every volume, and ours has seen every setting it is asked to recognise. They say nothing about
new specimens; the held-out tables above are the estimate for those.

## Limitations

- **Three PPO seeds on every start, one in the 64-start table.** The every-start tables average
  three retrained seeds, which differ by up to 2.8 points (77.1%, 74.3%, 77.0%). The 64-start
  table and the adapter comparison below use the seed-0 agent only, the highest of the three.
  Our classifiers were fitted with one seed.
- **Two stop rules for PPO.** In the 64-start table PPO runs through our simulator adapter. When
  it has used all 50 images without a STOP action the adapter stops for it, so a run that happens
  to sit on the optimum at that moment counts as a success (43 of 2,560 runs). The repository's
  own evaluation, used in the every-start table, counts a run without a STOP action as truncated,
  a failure; under that rule the retrained PPO scores 78.6% on the 64-start sample instead of
  80.2%. If the repository's truncated runs that end on the optimum were counted as successes, its
  every-start score would be 77.5% instead of 76.1% (three-seed means). The two evaluations agree exactly on the
  2,291 of 2,560 runs that end with a STOP action. They differ on the 248 runs that reach the cap
  (the repository's environment allows 50 moves, the simulator 49 after the start image, so these
  runs can end on different settings) and by one image on the 21 runs that leave the lattice.
- **Choices made with data in view.** The mid-band idea and the list of eight candidate bands came
  from looking at all 40 volumes; only the choice among the eight is made per fold. The jump
  model's design (probes at ±2, features, classifier settings) was settled using fold 0 results.
  Folds 1–4 were not used for any choice, and there our controller scores 76.4% against 79.2% for
  the retrained PPO (row 2 of the paired table).
- **Held-out volumes are not held-out specimens.** The 5-fold split is random over volumes, and
  the 40 volumes were acquired on only 7 dates, so volumes from one date sit on both sides of
  every fold. With whole dates held out, our classifiers lose some accuracy (2.6 points on the
  30 volumes where the comparison is like for like; see "A harder split"); PPO was not tested
  that way. The dataset card says the 40 volumes cover 10 materials, but neither it nor
  `volumes.csv` says which volume shows which, so a split by specimen is not possible and
  performance on a material that is new to the models is not measured here, for us or for PPO.
- **A jump costs one image.** That is the simulator's rule (`move_to` costs one image for any
  distance); PPO moves at most 2 steps per image. A real column needs settling time after a lens
  change (the authors' own controller waits up to 2 s per move), and an iron-core objective lens
  has hysteresis, so a long jump or a reversal (the ±2 probes are reversals) may not land on the
  setting the lattice replays. The benchmark counts neither.
- **Probes beyond the recorded lattice.** For 46% of start points (11,616 of 25,346) one of the
  two probes lies outside the recorded lattice and is synthesized by the simulator's beam model.
  Such a start is also known to lie within one step of a focus face of the lattice, which a
  classifier could learn to exploit and a real microscope would not offer. We cannot exclude
  that: on held-out settings the focus estimate is a little more often exact with a synthesized
  probe (72% against 68%). The comparison does not rest on it. On the 13,730 starts where both
  probes are recorded images, ours scores 77.4% in 15.8 images and the retrained PPO 77.5% in
  22.1; on the others, 76.3% in 15.9 and 74.5% in 24.1.
- **Exact-match metric.** Success means stopping on the labelled setting exactly. Over every
  start point, 84.0% of our runs and 88.1% of the retrained PPO's end within one lattice step of
  it, so on near misses PPO is ahead by more than on exact hits.
- **The learned part matters.** Without the classifiers the mid-band climb scores 64.7%; the
  classifiers alone, without the climb, 43.2% on fold 0. The result needs both.

## Reproduce

```bash
git clone https://github.com/zzy-kevin/SEM-FASTGym && cd SEM-FASTGym
pip install -e ".[dev]" && python scripts/download_dataset.py
git clone https://github.com/nivas0006/sem-midband-autofocus && cd sem-midband-autofocus
EXHAUSTIVE=1 bash run_all.sh          # 64-start runs (20 to 30 min), every-start runs (1 to 1.5 hours), tables, figures
```

This refits our classifiers from the raw images, re-runs every controller and overwrites the
episode files, tables and figures in place, so `git status` afterwards shows whether anything
changed. Without `EXHAUSTIVE=1` only the 64-start runs are repeated. `ANALYSIS_ONLY=1 bash
run_all.sh` runs no controller: it builds the spectrum tables from the dataset (about 6 minutes
the first time) and then rebuilds the tables and figures from the shipped episode files.

The retrained PPO agents behind the tables are shipped in `ppo_retrained/` (ONNX bundles and the
repository's exhaustive evaluation files), and `run_all.sh` uses them. To retrain them instead
(about 1 hour per seed on a laptop CPU; PPO training is not bit-identical across machines, so its
numbers will move a little):

```bash
SEEDS="0 1 2" bash train_fair_rl.sh   # the repository's scripts/run_cv5.py, then ONNX export of seed 0
PPO_BUNDLES="$PWD/../outputs/deploy" PPO_RUNS="$PWD/../outputs/runs/cv5_plain47_64_64_32" EXHAUSTIVE=1 bash run_all.sh
```

The date-held-out table (about 40 minutes):

```bash
python -m pdafas.run_eval --data ../data/sem_fastgym_v1 --repo .. --folds-file configs/folds_sessions.json \
    --folds 0 1 2 3 4 5 6 --starts 64 --probe-set z --no-calibrate --methods phys_hill pd_phys --out results_lso
python -m pdafas.compare_runs results_exh results_lso --methods pd_phys phys_hill --exclude vol_10 vol_25 \
    --folds ../configs/folds_cv5.json configs/folds_sessions.json --out final/session_split.md
```

Everything was run on a MacBook CPU with Python 3.13.5, numpy 2.1.3, scikit-learn 1.6.1,
onnxruntime 1.32.0, torch 2.10.0 and stable-baselines3 2.9.2. Our controllers are deterministic:
a complete repeat of `bash run_all.sh` in a fresh folder on the same machine (spectrum tables
rebuilt from the raw images, classifiers refitted, every 64-start run of every method repeated)
gave 27 of 27 episode files byte-identical to the shipped ones. We have not tested another
machine or other library versions.

Every run behind the tables is in this repository: `results_cv5/episodes/` (64 starts per volume,
all methods), `results_exh/episodes/` (every start point, ours), `results_lso/episodes/` (dates
held out, ours) and
`ppo_retrained/runs/*/*/eval_val_final.csv` (every start point, PPO). The tables themselves are in
`final/`: `results.md`, `exhaustive.md`, `failures.md`, `failures_exhaustive.md`, `band_table.md`,
`physics_per_volume.csv`, `physics_astigmatism.json`, `side_numbers.md`.

To check that the code runs without downloading the dataset (about 3 minutes; the numbers it
prints are on synthetic images and mean nothing):

```bash
python tests/make_synthetic.py /tmp/synth
python -m pdafas.run_eval --data /tmp/synth --repo ../ --folds-file /tmp/synth/folds_synth.json --folds 0 \
    --probe-set z --no-calibrate --methods stop phys_hill pd_phys --out /tmp/synth_out
```

| file | what it does |
|---|---|
| `pdafas/features.py` | log power spectrum in 8 angles × 8 radial bands; probe log-ratios |
| `pdafas/physctrl.py` | band choice on training volumes; mid-band hill climb; jump + refine |
| `pdafas/model.py` | spectrum tables; defocus-pair classifiers and jump |
| `pdafas/baselines.py` | stop-at-start, naive hill climb, PPO adapter (shipped or per-fold) |
| `pdafas/run_eval.py` | cross-validated benchmark on the official harness |
| `pdafas/summarize.py` | pools the 64-start episodes; bootstrap CIs; paired comparisons; figures |
| `pdafas/exhaustive.py` | every-start comparison against PPO's own exhaustive evaluation; budget and magnification tables |
| `pdafas/failures.py` | sorts every failed run by where it ended |
| `pdafas/side_numbers.py` | the smaller figures quoted in the text (`final/side_numbers.md`) |
| `pdafas/compare_runs.py` | compares two result folders run for run (repeat runs, other splits) |
| `pdafas/physics.py` | band table, per-volume analysis and the step figure |
| `pdafas/figures.py` | the astigmatism figure |
| `pdafas/train_deploy.py` | fits the controller on all 40 volumes (`deploy/`) |
| `pdafas/session_folds.py` | writes the leave-one-acquisition-date-out split (`configs/folds_sessions.json`) |
| `tests/make_synthetic.py` | small synthetic dataset for the smoke test |
| `train_fair_rl.sh`, `run_all.sh` | the two reproduction scripts |
| `ppo_retrained/` | the retrained PPO agents (ONNX) and their exhaustive evaluation files |
| `submission/` | two-page summary and the script that builds its PDF |

## Credits

Dataset, simulator and PPO agent: SEM-FASTGym V1.0 (Zhang et al., 2026), CC BY 4.0,
DOI [10.5281/zenodo.25042491](https://doi.org/10.5281/zenodo.25042491),
code at [zzy-kevin/SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym) (MIT). Code here: MIT.

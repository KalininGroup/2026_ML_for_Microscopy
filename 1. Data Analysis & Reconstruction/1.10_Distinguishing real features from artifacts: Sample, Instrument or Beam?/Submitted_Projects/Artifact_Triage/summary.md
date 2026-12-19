# Is this change real?
### Explainable artefact triage for in-situ TEM series

Microscopy Hackathon 3 · problem **1.10 — Distinguishing real features from artefacts:
Sample, Instrument or Beam?** (Roberto dos Reis, Northwestern) · solo entry
Code: `github.com/KB162/mic_hackathon` · Demo: `python app_tem.py`

**Disclosure.** Work on this problem began on 15 December 2026 (IST), before the official
opening session, using the challenge data released on 14 December. An earlier exploration of
problem 1.11 on 14 December was abandoned; it is archived, unsubmitted, under `attic/` and is
not part of this entry.

---

## The decision

A microscopist finishes a five-frame dose series and has to answer one question before
anything else: **did the specimen change, or did the microscope, or did my own beam?**
Calling a beam artefact a discovery publishes noise; calling a discovery an artefact buries
it. Today the call is made by eye, series by series, and it is not recorded or checked.

We implement the two moves a microscopist actually makes — *shift the stage and see what
follows, then watch whether the change stops or keeps going* — as eight measurable numbers
and one physical rule. The tool returns a call, the exact evidence for it, and a confidence;
below 45% it declines to call at all and says so.

Cost of using it, measured: **~30 ms per series** on one laptop CPU (all 90 in under three
seconds, no GPU, no cloud); **nine hand-labelled series — three per class — are enough** for
it to beat the organisers' rule engine (below); on the 60 unlabelled series it flags **15 for
a human** and calls the other 45 outright.

## What we measure

Eight numbers, each one a sentence a microscopist would say out loud. The first four are
translation-invariant, so the stage log and its 0.02 nm readout error drop out of them.

| feature | question it answers | how |
|---|---|---|
| `drift_nm` | did the image move more than the log admits? | phase correlation on σ=1-blurred frames, minus the logged stage, in nm |
| `d_last` | after removing the logged motion, is anything left? | residual 1−corr at the last frame, ±1.5 px local search |
| `q1` | was the change already there at frame 1? | first residual over last, shrunk when the total is noise |
| `jump` | did it arrive in one step? | largest single-frame increment over the total |
| `spec_tot` | did the *spectrum* change at all? | radial log-power distance from frame 0 |
| `spec_ramp` | does spectral change grow with frame index? | Spearman(index, spectral distance) |
| `aniso_step` | did the optics go astigmatic? | largest jump in the vertical/horizontal power ratio |
| `hf_trend` | does fine structure drift with dose? | Spearman(index, high-frequency power) |

One rule sits in front of the model: **if the image moved more than 1.0 nm beyond the stage
log — 50× the stated 0.02 nm readout error — the change is not the specimen.**

The classifier is a class-balanced multinomial logistic regression on those eight features.
The specimen prior comes from the challenge itself (UiO-66 occurs only as `beam`; Au, Si and
SrTiO₃ never do). Every call ships with an **exact** explanation: for a linear model the logit
decomposes into per-feature terms, so we print those terms and assert they reproduce the
model's logit to 1e-6 before anything is displayed. That assertion caught a real bug in our
own explanation code on its first run.

## How this is validated

Leave-one-out over the 30 labelled series, scored with the organisers' own metric: macro-F1
over all cases averaged with macro-F1 over the contested graphene + apoferritin subset. The 60
test series are unlabelled, so we cannot score them, and we do not quote them as evidence.

| | all | contested | **final** |
|---|---|---|---|
| published baseline (their rules), same 30 cases, same metric | 50.0 | 52.4 | **51.2** |
| our same physics, rules only, no model | 83.3 | 58.3 | 70.8 |
| **ours: 8 features + rule** | 80.0 | 69.0 | **74.5** |

Paired bootstrap over the 30 cases (2000 resamples): **+21.5 points, 95% CI [+2.6, +43.1],
P(ours better) = 99%.** The interval is wide because 30 cases is small; that is the honest
precision of this result, and we quote the paired interval rather than the marginal one.

## What the numbers actually say

**1. The model earns its place only on the contested specimens.** Rules alone score 83.3 on
the full set — equal to the model — but 58.3 on graphene and apoferritin. The model lifts
that to 69.0. That is the real contribution: not general accuracy, but the cases where knowing
the material cannot help.

**2. Little data is needed.** On identical held-out subsets, against the same training-free
rule engine: **+15.9** points with two labelled series per class, +19.9 with three, +31.0 with
eight. Absolute scores rise from 65.9 to 80.3 across that curve (spread ±8–16, so read the
trend, not the individual points).

**3. It knows when it does not know.** Refusing below 45% confidence keeps 24 of 30 cases at
88% accuracy (80% coverage); at 65% confidence, 14 of 30 at 93%. Three of our six errors fall
below the floor and are therefore refused, not asserted.

**4. The failures are physical, not bugs.** The other three are confident and we report them:
a `sample` whose spectral content drifts monotonically (called `beam`, 0.83), an `instrument`
whose change is visible only spectrally (called `sample`, 0.61), and a `beam` whose damage
moved the spectrum's anisotropy (called `instrument`, 0.59). The apoferritin-in-ice cases are
near-degenerate in this feature space; that is the honest limit of eight global measurements.
No failure was tuned away.

## Kind of artefact, and what we will not claim about onset

The brief asks for the kind of artefact, or its onset frame. We report the **kind**: the
explanation states whether the change arrived in one step, whether it grows with frame index,
or whether nothing beyond noise changed. For **step-like** changes we also report the frame,
and on the 30 labelled series it is well defined in four cases (step at frame 2 or 3).

For **progressive** changes we deliberately withhold an onset frame. With five frames, any
monotone ramp exceeds half its final value at frame 1 by construction — an onset of "frame 1"
would be an artefact of the sampling interval, not a measurement. Nine of the 30 series have
no resolvable change in the registration residual at all, even where the spectrum moves
clearly, so an onset derived from motion would be silently wrong for exactly the beam cases it
is most needed for. A stated limit is worth more than a number we cannot defend.

## An improvement we tested and rejected

Normalising the measured change by the error the stage log itself admits adds one feature
(`sig`) and reaches **76.5** (5 misses), and it never loses across training sizes (+1.1 to
+3.9 over 200 stratified splits each). We did not adopt it: only +0.7 of that gain is on the
contested specimens, and the normaliser varies from 0.005 to 0.47 across cases, so it partly
re-encodes pixel size — the one input we removed on purpose. Adding pixel size itself as a
ninth feature changes nothing (74.5, same six misses). The variant is reproducible
(`python -m src.tem_experiment`) and writes its own predictions file.

## Limits and disclosures

- **30 labelled series.** Leave-one-out on 30 cases is noisy (marginal 95% CI [41.3, 79.1]).
  Feature-set and threshold choices were made against the same 30 cases, so 74.5 is mildly
  optimistic; the paired comparison is the number to trust.
- **The challenge states its classes are balanced**, so the 60 test series should be roughly
  20/20/20. Our calls are 15 `instrument` / 26 `beam` / 19 `sample`: a surplus of `beam` and a
  deficit of `instrument`, matching the `sample`→`beam` failure above. We report this instead
  of re-tuning against a set we cannot score, and we expect the official test score to fall
  below 74.5.
- **The demo runs the model fitted on all 30 labelled series**, so its displayed confidences
  are in-sample and optimistic (e.g. `case-004` at 0.56, versus 0.44 and an error under
  leave-one-out). Every score in this document is leave-one-out; the demo is for inspection.
- **One simulator.** The organisers warn that a model can learn a simulator's signature. We
  mitigate by construction (four of nine features are translation-invariant; the specimen
  prior is the challenge's own; pixel size does not help) but we cannot rule it out.
- **Five frames.** Shape features need at least four; the 0.02 nm readout error sets the floor
  on `drift_nm` for atomic-resolution series.
- **Artefact prevalence is not estimable from this set.** The challenge states its classes are
  balanced, so the 15 refusals among the 60 test series say nothing about how often real
  microscopy data contains artefacts. The 45% floor is a statement about the model's
  confidence, not about the world.

## Reproducing every number

```bash
python -m src.tem_series      # features, ablation, paired bootstrap
python -m src.tem_model       # leave-one-out 74.5, refusal curve, predictions.csv
python -m src.tem_experiment  # the +sig variant, tested and rejected
python app_tem.py             # demo
```

`src/tem_series` reports the model **before** the drift rule (72.9); `src/tem_model` adds the
1.0 nm rule (74.5) and writes `predictions.csv`. Same features, same folds — the difference is
one physical rule, listed in the ablation table.

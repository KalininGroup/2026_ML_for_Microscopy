# Challenge 5 rules: sample, instrument or beam?

Written for the jury, in the order a microscopist would apply them. The code is
`submissions/sib_rules.py`; predictions are `submissions/sib_predictions.csv`.
Cross-validated on the 30 labelled development series only; nothing else was used
for tuning (command and numbers in `docs/RESULTS.md`).

## The rules

1. **Register every frame to the stage log.** Phase correlation on the registered
   frames finds any shift the stage log does not show. A residual above 1.5 px is
   unlogged drift: the instrument is moving under you — `instrument`.
2. **Detector hot pixels.** Pixels more than 3x their 5x5 local median in the
   *temporal mean* image (so: present in every frame, fixed in the detector frame,
   not a lattice peak that moves) — `instrument`.
3. **Materials first, where the data says it is fair.** The README states UiO-66
   (mof) only occurs as `beam` here, and Au, Si and SrTiO3 never show beam damage.
   Knowing your materials is explicitly allowed for those.
4. **A step in the power spectrum.** |FFT| is invariant to image translation, so it
   is immune to the sub-pixel stage-registration error that scrambles lattice
   correlations. If the spectrum match to frame 0 drops by more than 0.07 in one
   step (from frame 2 onward) and stays down, a CTF knob moved: `instrument`.
   (For every graphene series the frame 0→1 drop is large, damaged or not, so that
   first step is excluded.)
5. **Beam damage grows with dose.** Graphene at ≥ 1000 e/Å²/s is in the knock-on
   regime at 200 kV; protein in ice at ≥ 1.2 e/Å²/s is radiolysis territory at
   300 kV — `beam`. Below those rates the damage is not visible in 5 frames.
6. **For ice-embedded protein below the radiolysis rate**, a *late* step (frame 3
   onward) in the direction-dependent sharpness ratio gx²/gy² (astigmatism) or in
   overall sharpness (focus) is `instrument`. The frame 1→2 sharpness jump that
   every ice series shows is the stage simply moving into a particle-rich region,
   so it is not evidence of anything.
7. **Otherwise everything followed the stage** — `sample`.

## Cross-validation (30 dev series)

- Fixed physics thresholds, all 30 correct: macro-F1 **100.0** (contested
  graphene+apoferritin 100.0). The thresholds were designed by reading these 30
  cases, so this is an in-sample number.
- Leave-one-out with thresholds re-fitted on the other 29 each fold: macro-F1
  **93.5** (contested 85.7). This is the honest generalization estimate.

Both are above the README references for this data (always-sample 15.5,
per-specimen majority ~34, public baseline 50.2 on the hidden test split).
The hidden test score is not known to us and is not claimed.

## Where we are honestly not sure

The prediction format allows only the three classes, so no "not sure" row can be
submitted. These 8 of 90 cases were decided by a feature within 20% of its
threshold and would be flagged "not sure" on a real microscope:

| Case | Split | Specimen | Called | Deciding feature | feature/threshold |
| --- | --- | --- | --- | --- | --- |
| case-000 | test | si | instrument | spec drop | 1.08 |
| case-009 | dev | au | sample | spec drop just below | 0.90 |
| case-032 | test | au | sample | spec drop just below | 0.97 |
| case-054 | test | au | instrument | spec drop | 1.17 |
| case-059 | test | au | instrument | spec drop | 1.01 |
| case-063 | test | gr | instrument | spec drop | 1.18 |
| case-066 | test | gr | instrument | spec drop | 1.03 |
| case-084 | test | gr | instrument | spec drop | 1.04 |

## Limits

Data from one simulator teaches that simulator's signature; per the README, a score
here is not proof a method works on real data. Detector defects are added after
simulation and charging/contamination are absent, so rule 2 sees only what this
data contains.

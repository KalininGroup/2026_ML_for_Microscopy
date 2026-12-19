# Trust the field: photon-noise uncertainty and early decisions for electron holography

Microscopy Hackathon 3, Challenge 3.20 (Jülich, starter
[DL4EM/michack3-trustworthy-holography](https://github.com/DL4EM/michack3-trustworthy-holography)).
Solo entry by Sakibul Islam Sazzad, University of Central Florida.

**Question.** When is a reconstructed phase difference trustworthy, and when will more
object/reference pairs help rather than just cost frames?

## Method

Everything uses the starter's measurement: the right-minus-left mean phase in two fixed
rectangles. The Fourier aperture, tolerance (0.03 rad) and the accept / acquire more /
invalid decisions are also the starter's. The clean scenes come from the starter's
simulator, and frame cost counts objects and references.

1. **Pooled waves.** The object and reference sideband waves are summed over pairs before
   the phase is taken. This means one wrapping step instead of one per pair, so the scalar
   error falls 2–6× at low fringe signal (e.g. 0.06 vs 0.26 rad at 5 counts, V = 0.1,
   16 pairs).
2. **Photon-noise standard error.**
   - The pooled measurement's uncertainty comes from a parametric bootstrap. White noise at
     the measured noise level is added through the same aperture, 40 times.
   - The noise level is the Poisson level rescaled by the noise power in an empty Fourier
     aperture, so non-counting detectors are handled too.
   - With an accurate standard error the interval uses a normal quantile. The starter's
     Student-t with 3 degrees of freedom at 4 pairs is about twice as wide.
   - Bonferroni over the scheduled looks (4, 8, 16 pairs) is kept.
3. **Truth-free checks at every look.**
   - Fringe SNR (sideband power over the empty-aperture noise floor).
   - A half-vs-half stability test (|first − second| / 2 SE > 3 → invalid).
   - Futility stopping: stop as invalid when even 16 pairs could not reach the fringe SNR or
     1.5× the tolerance.

All settings were chosen on validation scenes (`results/validation_grid.json`): 168 clean
scenes (6 count levels × 7 visibilities × 4 seeds) and 24 stress scenes. Held-out test: 252
clean + 36 stress scenes, seeds 10000+. We also report the starter's own six validation and
six test scenes. Stress scenes use the same image model with one defect each:
- **Specimen drift:** 2.6 px per pair; truth is the first frame.
- **Biased reference:** an extra phase ramp in the reference only, giving 0.05 rad of
  measurement bias.

## Results (held-out test)

| Policy | Clean: correct / wrong accepts | mean frames | interval coverage | Drift: correct / wrong | Biased ref.: correct / wrong |
|---|---|---|---|---|---|
| Fixed 4 pairs | 81 / 171 | 8 | 0.98 | 10 / 8 | 4 / 14 |
| Fixed 16 pairs | 102 / 150 | 32 | 0.96 | 0 / 18 | 2 / 16 |
| Starter quality gate | 41 / 0 | 23.1 | 0.97 | 0 / 0 | 1 / 11 |
| **Ours** | **45 / 0** | **12.3** | **0.99** | 4 / 2 | 1 / 13 |

- **Same reliability at about half the cost.** On 252 clean held-out scenes we accept 45
  correctly with no wrong accepts, using 12.3 frames on average against 23.1. Most of the
  saving comes from declaring hopeless scenes invalid at the first look. That covers no
  fringes, too little signal for the budget, and precision that 16 pairs cannot reach.
  Accepted-case error is 0.008 rad. On the starter's own six test scenes: 1 correct accept,
  0 wrong, 13.3 frames against 24.0.
- **The uncertainty is calibrated.** On 160 clean scenes with usable fringes, (estimate −
  truth) / SE has a standard deviation of 1.00. Interval coverage over all clean scenes is
  0.99.
- **Experimental check (38 public vacuum pairs, `figures/f3_calibration.png`).** Vacuum has
  no specimen phase, so the high-pass phase noise can be compared with prediction.
  - Counting detector: the plain Poisson model already predicts it within ~11 %.
  - Linear detector: the Poisson model is optimistic by a constant ×1.40.
  - Measured-noise-floor model: within ±9 % for 34 of 38 pairs, on both detectors. The four
    exceptions are the lowest doses, where it is conservative, never optimistic.
  - This experiment is why we switched the synthetic method from the plain Poisson level to
    the measured floor. The first test run used Poisson and gave 42 correct / 1 wrong at
    12.2 frames. We report both.
- **What no data-only check catches.**
  - A biased reference is invisible to every policy (11–16 wrong accepts each). Averaging
    makes a wrong answer look more precise. Ours accepts slightly more of these scenes
    because it decides earlier. Catching this needs a second, independent reference or a
    reference-swap acquisition.
  - Drift: the half-split test stops most drifting scenes. But at 4 pairs the drift is still
    small, and 2 of 18 are accepted with errors above 0.03 rad against the first frame. The
    starter gate never accepts these scenes at all, after spending 32 frames.

Figures: `f1_policies.png` (accepts and wrong accepts on clean, drift and biased-reference
scenes), `f2_decision_map.png` (accept rate and mean frames on the count × visibility grid),
`f3_calibration.png` (synthetic z-scores and experimental noise check).

## Reproduce

```bash
git clone https://github.com/SakibulIslamSazzad/mic3-trust-the-field
cd mic3-trust-the-field
pip install -r requirements.txt
python run_all.py          # downloads 82 MB of public data, about 4 min; --grid reruns validation (+12 min)
```

| Script | Does |
|---|---|
| `s00_validate.py` | candidate settings compared on validation only |
| `s01_evaluate.py SPLIT` | controls, starter gate and our policy on `validation`, `test`, `starter_validation`, `starter_test` |
| `s02_public.py` | noise-model check on the 38 public vacuum pairs |
| `s03_figures.py` | figures |

`trust_the_field.ipynb` shows results and figures. Data: HoloDenoiser vacuum holograms,
Zenodo 22226804, CC BY 4.0 (not redistributed; downloaded and checksum-verified by the
starter). The starter code is MIT. Our code is under the MIT License.

## Video

`video/mic3_trust_the_field_video.mp4`, a narrated summary.

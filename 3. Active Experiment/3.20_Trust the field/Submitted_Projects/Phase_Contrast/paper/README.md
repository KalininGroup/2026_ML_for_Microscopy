# When to report phase contrast in off-axis electron holography

[Two-page summary](../docs/Holography-paper.pdf) · [YouTube film](https://youtu.be/7GrlNvtOT88) · [Optional supplement](../docs/Holography-supplement.pdf) · [Source and code](https://github.com/willsuan/adaptive-electron-holography)

William Suan · Microscopy Hackathon 3 · Challenge 3.20

The [two-page article](../docs/Holography-paper.pdf) follows one acquisition decision. A pair consists of a specimen hologram and a vacuum reference hologram. After four, eight or sixteen pairs the software can report the mean phase in region R minus that in L. If the measured information is too low, the forecast can decline or continue, subject to the sixteen-pair cap.

The [technical supplement](../docs/Holography-supplement.pdf) gives the information score, training counts, cutoff selection, decisions at each look and a late-recovery counterexample on S1. The separate whole-map experiment, selective-display test and transfer study continue on S2. The supplemental pages are outside the two-page article.

## Rebuild the documents

Run these commands inside the directory containing this file.

```sh
sh build.sh
(cd .. && shasum -a 256 -c SHA256SUMS)
```

The build uses pdfLaTeX with shell escape disabled, NewTX, TikZ and the bundled graphics. It runs twice per document using one CPU thread. It needs no data downloads or model fitting. The checksums refer to this build with TeX Live 2025. Another TeX distribution can produce different PDF bytes. The build directory is disposable.

## Follow the acquisition evidence

Paths in the paper are relative to the project root. When using a source-only copy, the paper compiles without the project repository. The paths below locate the full research records in that repository.

1. **Decision replay.** Begin with `study/Replay.ipynb`, sections 2–4. Two deterministic examples share the same first eight pairs. A controller that declines at pair four cannot know which will brighten. These examples explain the logic. The benchmark uses different data.
2. **Measured reference check.** Figure 1 adapts Alexander Clausen and Malika Khelfallah’s [Off-axis electron holography stacks and reconstruction results](https://doi.org/10.5281/zenodo.21108532), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include registration, Fourier filtering, changes of demodulation origin, phase integration, false color and region outlines. Colors saturate at ±4 rad. All three reconstructions use the same 30 specimen and 30 vacuum frames. In `study/science/reference/origins.csv`, use amplitude registration, the all-frame group and 64-bin aperture. The signed difference after ramp removal is −0.887 mrad. Figure 1 gives the absolute magnitude. The physical sign is undetermined.
3. **Estimator and decisions.** See `study/holography/stopping/measure.py`, `rules.py` and `controller.py`. Aligning and weighting complex waves before extracting phase differs from averaging individual phase maps. The 523-versus-two comparison at identical stops does not isolate the contribution of the weights. Only measured information of at least 64 authorizes a report. Below it, a forecast score can end a weak attempt. The evaluator checks issued reports against a 30 mrad tolerance using known simulation truth.
4. **Training and cutoff selection.** See `study/science/FORECASTS.md` and `study/science/forecast/`. Both scheduled classifiers use the same training histories. Separate histories provided the deployed cutoffs. A qualifying history with no forecast before its first report contributes a minimum of positive infinity. A separate signal threshold audit compared 64, 80 and 96. The 9,600-history starter adjustment and the later intermediate forecasting models did not fit these policies.
5. **Matched tests.** In `study/science/data/matched/`, read `summary.csv`, `stops.csv`, `comparisons.csv` and `bootstrap.csv` at scope `eight`. Figure 2 splits the nominal 614,400-frame budget into reports, refusals and unused frames. Each terminal attempt costs twice its pair count. Table S1 charges that full cost once at the terminal look, even for a refusal. The additional costs of acquiring each batch are 153,600, 116,016 and 129,328 frames, adding to the same 398,944. Of that total, Compact spent 207,960 on reports and 190,984 on refusals.
6. **Error and coverage.** Table 1 reports the mean phase and gradient-vector RMSE for each method’s own reported fields and over all attempts. Coverage counts issued intervals containing the true contrast. The fixed 16-pair and starter comparisons use statistical intervals, and weighted policies use a ±30 mrad tolerance band. Among Compact’s 8,002 reports, 95 exceeded 20 mrad error. Each could exceed 30 mrad under its own adverse bias of up to 10 mrad. A single bias spoiling all 95 has not been shown. A refusal is not evidence that the corresponding map is correct.
7. **Counterexamples.** The variable-count starter subset has scope `official`. The independent late-brightening stress has scope `step`. The separate 600-attempt generator default appears in `study/evidence/recovery/aggregates/`. The mixed-panel fixed arithmetic control and the exact-default pooled control are distinct. At the default the fixed arithmetic and weighted controls also issued all 600 within tolerance. The recovery record documents an interruption after forecast choices were locked. The retained grading batches were inventoried and hashed after interruption.

## Follow the secondary tests

- **Figure S1.** The four panels use a deterministic simulated example without added shot noise. The lower and upper markers indicate zero-based row and column (88, 25) and (48, 87). The lower phase error falls from 104.808 to 18.319 mrad before the tilt allowance. The upper error remains above the 80 mrad tolerance. The correction uses ±0.15 rad. The weighted, estimated and true phase maps use ±0.38 rad.
- **Table S2.** See attempted rows of `study/science/data/repeat/summary.csv`. Broad and narrow fronts use `fast` and `sharp`. Each map uses all 32 frames. The shared coefficients were frozen before the repeat. The 61 coefficients multiply fixed features. The training, failed stationary criterion and interval limitations are in `study/science/RECONSTRUCTION.md` and `study/science/UNCERTAINTY.md`. In a separate display study, all 24 procedures withheld every display. See `study/science/REPORTING.md`.
- **Figure S2.** The transfer study uses other simulated populations. In `motion-check/evidence/summary.csv`, the columns are `native_changing`, `pulse`, `shift_changing` and `wave_pulse`. The frozen regressions are `prior_linear` and `prior_adaptive`. Other rows use `pool`, `local`, `elliptic5`, `template5` and `multiscale4` with `raw_` for native and `aligned_` for shifted inputs. Review `motion-check/EVIDENCE.md` and `follow-up/thresholds.md` for the roles of timing assumptions, calibration and transfer failures.

**Transfer uncertainty.** For the named comparison on shifted fields, the S2 interval reverses the signs and endpoint order of the row `shift,aligned_local,aligned_multiscale4` in `motion-check/evidence/paired.csv`. The fixed-pair advantage is 6.56 percentage points [3.44, 9.69]. Reselecting the strongest of 51 non-neural controls on each draw instead gives [3.75, 9.84]. The separate confidence experiment used the unaligned local network (`raw_local` with learned scaling) on both cameras. It issued no changing native map. Three of its four shifted-camera reports failed.

## Attribution

William Suan led planning and developed the theory starting Tuesday, December 15. Claude Opus 5.5 and Fable 5.2 wrote all project code, performed calculations and ran experiments as directed. Claude also contributed substantially to video production, repository preparation, and writing.

No experimental equipment was available. The magnetite example reuses published measurements. The decision benchmark is an offline simulation. Read `CONTRIBUTIONS.md`, `study/ATTRIBUTION.md` and `study/PRIOR-WORK.md` for the complete record and the MIT-licensed challenge starter by Bashir Kazimi and contributors.

## Compare the rebuilt PDFs

After running the build, compare the local outputs with the reading copies. A different TeX distribution or font version may change the bytes.

```sh
cmp Holography-paper.pdf ../docs/Holography-paper.pdf
cmp supplement.pdf ../docs/Holography-supplement.pdf
```

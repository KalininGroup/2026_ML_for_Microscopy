# Know when to stop: dwell is the wrong knob

*Voltage-dependent phase separability and selective area-fraction reporting in HCCI SEM*

**Microscopy Hackathon 3, challenge 3.19 (Know when to stop).** Alif Jawad, University of Arizona.

## Question

When does an SEM image already give a reliable eutectic-carbide area fraction in high-chromium cast iron (HCCI)? When would another observation help? When should the workflow decline to report a number?

## Summary

1. **The official 10 kV replay.** A physically scaled, bracket-corrected estimator gives 4.76 pp mean error on the cheap low-dwell image (8 of 12 regions within 5 pp). The starter's best baseline gives 14.26 pp. Adding a selective-reporting gate (the decision to report a number or decline) cuts wrong stops from 4 of 12 accepted to 1 of 7, at 1x cost. The gate does not lower full-coverage error. The lowest full-coverage error on this replay, 3.12 pp, comes from an always-high-dwell estimator at 27.7x cost.
2. **For this estimator and alloy, voltage mattered far more than dwell.** In paired comparisons on the same region and instrument across three development microscopes:
   - going from 5 to 20 kV improved the error by a median of 15.7 pp (26 of 32 pairs improved by more than 2 pp, 1 worsened);
   - going from low to high dwell changed it by a median of −0.3 to +0.6 pp at every voltage.
3. **Phase separability explains the voltage effect, and the audit names the phases involved.** Carbide and retained austenite separate by 0.5, 2.3 and 3.0 SD at 5, 10 and 20 kV, and the trend survives boundary erosion and raw grey levels. An expert seven-class audit shows which phases inflate the two-class carbide mask: fresh martensite in the as-cast state, retained austenite in the quenched state, and missed carbide at 5 kV.
4. **The simplest protocol we tested trades correct coverage for fewer wrong stops at minimal cost.** Start at 20 kV, take one cheap image, and report it only if the gate passes. Under specimen-and-instrument-held-out evaluation, 19 of 34 measurements were correctly accepted, 1 was wrongly accepted and 14 were withheld, at 1x cost. Accepting everything gives 26 correct and 8 wrong.
5. **The gate's 20 kV benefit is one microstructural decision, not 34 independent ones.** It withheld all 12 as-cast acquisitions, of which 7 were inaccurate and 5 accurate. It accepted 20 of 22 from the two heat-treated specimens (19 correct, 1 wrong), where cheap 20 kV images were already accurate in 21 of 22 cases.
   - A retrospective rule that withholds the as-cast specimen by label (21 correct, 1 wrong, 12 withheld) does slightly better. So at 20 kV the gate shows no discrimination within the as-cast specimen.
   - On the official 10 kV replay, the gate (1 wrong of 7 accepted) beats that specimen rule (3 wrong of 8 accepted), so there it does discriminate within specimens, on only 12 regions.

## Timeline and disclosure

The challenges were released on the Miro board on December 14, and work on this one began that evening, a few hours before the opening session on December 15. The round-1 method was frozen then (see `FROZEN.md`). The audits, final tables, figures, report and summary were completed during the hackathon. Claude (Anthropic) and ChatGPT (OpenAI) were used as AI assistants for coding and writing. External code and data are credited in the README and the references.

## Data and protocol

- **Dataset.** Bachmann, Stiefel and Müller (supervised by Mücklich), HCCI SEM dataset (Zenodo 10.5281/zenodo.21931379, CC BY 4.0).
  - 26 wt% Cr, in three states: as-cast; 980 °C 0 h water-quenched; 980 °C 9 h air-cooled.
  - Two etchants (Nital, Vilella) and two scales (overview, detail) give 12 regions.
  - Each region is registered across four SEMs at 5, 10 and 20 kV and two dwell levels, with one expert seven-class mask per region.
- **Acquisition units.** One unit is one region on one instrument at one voltage, with its low- and high-dwell BSE images. A complete design would have 108 development units and 36 lockbox units. We have 103 and 33. The 8 missing units are listed below; none were dropped for difficulty.

| Instrument | Region | kV | Reason |
|---|---|---:|---|
| Zeiss Gemini | Q980_9h_AC Overview Nital | 5 | only high dwell in archive |
| VEGA3 | Q980_0h_WC Detail Vilella | 20 | no BSE image in archive |
| VEGA3 | Q980_9h_AC Detail Nital | 10 | only high dwell in archive |
| VEGA3 | Q980_9h_AC Detail Nital | 20 | only high dwell in archive |
| VEGA3 | Q980_9h_AC Detail Vilella | 5 | no BSE image in archive |
| Helios G4 PFIB | AsCast Detail Nital | 5 | no BSE image in archive |
| Helios G4 PFIB | AsCast Detail Vilella | 5 | low-dwell image listed in metadata but absent from the archive |
| Helios G4 PFIB | Q980_0h_WC Detail Vilella | 20 | only high dwell in archive |

- **Evaluation.**
  - Official replay (Helios NanoLab, 10 kV, 12 units): specimen held out, as in the starter.
  - Development (Helios NanoLab, Zeiss Gemini, VEGA3; 103 units): specimen and instrument held out together, 9 folds.
  - In both, the blur scale and β_V coefficients are fitted only on units from other specimens (and, in development, other instruments).
  - Lockbox (Helios G4 PFIB, 33 units): opened once after freezing the round-1 method (`FROZEN.md`). That frozen result is kept unchanged. Every later number on this instrument is labelled post-lockbox.
  - Hypotheses were developed after seeing the 12 starter regions. Held-out fitting does not remove that.
- **Outcomes.** Every unit ends as a correct acceptance, a wrong stop (accepted but more than 5 pp off), a justified abstention or an unnecessary abstention. For withheld units, full-coverage MAE scores the last estimate the policy computed.
- **Cost.** In multiples of the unit's own low-dwell BSE image (dwell × pixels):
  - a high-dwell image costs the high/low dwell ratio of that unit (about 20 to 35);
  - a voltage change costs one high-image equivalent (a declared assumption) plus the new image;
  - in the official replay the starter's mandatory first low image is always charged;
  - in the expanded benchmark a fixed high-dwell protocol pays only for the high image.
  - "M" in `official/*.json` is the starter's raw proxy (dwell in µs × 1024²).

## Method

**Estimator.**
1. Normalize the image (1st to 99th percentile), apply a Gaussian blur at a physical scale σ, and take the dark Otsu class. This gives f2.
   - σ is between 0.3 and 1.0 µm and is chosen on training units.
   - Frames are registered across instruments, so one pixel scale per frame type is used: Detail 0.0192 µm/px and Overview 0.1042 µm/px. These are the Helios NanoLab metadata pixel sizes at 3250x and 600x (`Metadata_All_Samples.xlsx`, column "Pixel Size"; one Detail file differs by 0.2%).
   - Blur in pixels = σ (µm) / pixel size (µm/px).
   - The evidence for one shared scale is that each region's expert mask is pixel-identical across all four instruments, so the frames share one geometry. The data guide states that physical calibration of registered frames is unspecified. The absolute scale is therefore an assumption; the relative Detail/Overview scale is what the method relies on.
2. The darkest class of a three-class multi-Otsu split gives f3. In every unit, f3 ≤ f2.
3. The bracket width is w = f2 − f3.
4. The estimate is f2 − β_V·w. β_V is fitted per voltage by least squares on training units and clipped to [0, 1]; fitted values range from 0 to 0.61.

The same form is used on high-dwell images. Round 1 used a dark-and-smooth high-dwell estimator, which is kept as a comparator.

**Selective-reporting gate.** Report the estimate if w ≤ 10 pp and the estimate lies within 10–70%. Otherwise withhold it.
- **What the gate is.** The bracket is an empirical indicator of how sensitive the estimate is to the choice of intensity partition. It is *not* a calibrated uncertainty interval and gives no guarantee of error within ±5 pp.
- **How often the bracket contains the truth.** Only 9 of 12 official units, 18 of 34 development 20 kV units and 56 of 103 development units. Every wrong stop we observed had the reference outside the bracket. Both partitions can share the same systematic error.
- **When the constants were chosen.** The 10 pp width limit was set at twice the tolerance before the development evaluation. The 10–70% plausibility range was added *after* observing one failure mode in development results: at 5 kV both partitions latch onto pores and report about 3%. The range is deliberately broad compared with reported eutectic-carbide fractions in such alloys (about 20–35%).
- **Sensitivity.** Changing the range to 5–80% or 15–60% does not alter any 20 kV outcome. The range only matters at 5 kV.

**Gate variants.** The independent audit proposed two alternatives, compared here without retuning the tolerance or the range:

| Gate rule | Official: correct / wrong / withheld | Dev 20 kV: correct / wrong / withheld | Dev all voltages: correct / wrong / withheld |
|---|---|---|---|
| Width ≤ 2ε (used) | 6 / 1 / 5 | 19 / 1 / 14 | 36 / 7 / 60 |
| Endpoint radius ≤ ε | 4 / 1 / 7 | 17 / 1 / 16 | 30 / 5 / 68 |
| Midpoint estimate, width ≤ 2ε | 6 / 1 / 5 | 16 / 4 / 14 | 32 / 11 / 60 |

The radius rule withholds more without fewer wrong stops at 20 kV or on the official replay. The midpoint rule produces more wrong stops. We keep the width rule as an empirical heuristic.

**Sequential policies.**
- *Official replay (dwell only).* Gate on the cheap image. If it fails, take high dwell and gate again. Otherwise withhold.
- *Expanded benchmark (multi-voltage extension).* Gate on the cheap image. If it fails below 20 kV, take a cheap image at 20 kV and gate again. Then try high dwell. Otherwise withhold.
- The voltage-first order uses the observed voltage–separability relationship. A failed gate does not by itself diagnose whether the cause is noise or contrast.

![Decision traces of the round-2 policies on held-out images](figures/fig6_decision_traces.png)

*Figure 6. The round-2 policies on real held-out images: what each one saw and what it decided.*

## Results

All counts are exact. Per-specimen breakdowns are in `results/final_tables.csv`.

**Official 10 kV replay** (12 units; starter: training mean 14.26 pp, quality gate 15.09 pp, everything accepted):

| Policy | Correct | Wrong / accepted | Withheld (justified / unnecessary) | Full MAE | Accepted MAE | Worst specimen | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round-2 cheap, accept all | 8 | 4/12 | 0 | 4.76 | 4.76 | 5.14 | 1.0x |
| **Round-2 cheap + gate** | 6 | **1/7** | 3 / 2 | 4.76 | **2.49** | 5.14 | **1.0x** |
| Round-2 cheap + gate, then dwell | 7 | 1/8 | 2 / 2 | 3.81 | 2.24 | 4.55 | 12.7x |
| Round-1 dark-and-smooth high dwell, accept all | 8 | 4/12 | 0 | **3.12** | 3.12 | 4.03 | 27.7x |
| Round-2 high dwell, accept all | 9 | 3/12 | 0 | 3.74 | 3.74 | 4.84 | 27.7x |

**Expanded benchmark: start at 20 kV** (development, specimen and instrument held out, 34 units):

| Policy | Correct | Wrong / accepted | Withheld (justified / unnecessary) | Full MAE | Accepted MAE | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 20 kV cheap, accept all | 26 | 8/34 | 0 | 3.43 | 3.43 | 1.0x |
| Fixed 20 kV high dwell (round 2), accept all | 24 | 10/34 | 0 | 3.81 | 3.81 | 21.3x |
| Fixed 20 kV high dwell (round 1), accept all | 25 | 9/34 | 0 | 3.60 | 3.60 | 21.3x |
| **Fixed 20 kV cheap + gate** | 19 | **1/20** | 7 / 7 | 3.43 | **2.25** | **1.0x** |
| Fixed 20 kV cheap + gate, then dwell | 20 | 1/21 | 7 / 6 | 3.59 | 2.28 | 9.9x |

Of the 14 cheap 20 kV images the gate rejected, high dwell rescued one, correctly. An earlier version of this report said "3 of 42". That counted each 20 kV unit once per starting voltage and was wrong.

**By specimen, fixed 20 kV cheap + gate:**

| Specimen | Accept all: within 5 pp | Correct | Wrong | Withheld, inaccurate | Withheld, accurate |
|---|---:|---:|---:|---:|---:|
| As-cast | 5/12 | 0 | 0 | 7 | 5 |
| 980 °C 0 h WQ | 11/11 | 9 | 0 | 0 | 2 |
| 980 °C 9 h AC | 10/11 | 10 | 1 | 0 | 0 |

By instrument (correct / wrong / withheld): Helios 8/0/4, Zeiss 7/0/5, VEGA3 4/1/5. The single wrong stop is `Q980_9h_AC_Overview_Vilella` on the VEGA3, 6.0 pp off.

**Retrospective diagnostic comparator.** This comparator uses specimen labels that the gate does not have. It is computed from the same predictions to show how much of the gate's effect is specimen-level, not as a usable policy.

| Population | Policy | Correct | Wrong / accepted | Withheld |
|---|---|---:|---:|---:|
| Development 20 kV | Gate | 19 | 1/20 | 14 |
| Development 20 kV | Withhold as-cast only | 21 | 1/22 | 12 |
| Official 10 kV | Gate | 6 | 1/7 | 5 |
| Official 10 kV | Withhold as-cast only | 5 | 3/8 | 4 |

At 20 kV the gate's benefit is fully explained by withholding the as-cast specimen. It shows no ability to separate accurate from inaccurate as-cast acquisitions. At 10 kV the gate does better than the specimen rule. We did not tune a new gate on these outcomes.

**Expanded benchmark: start voltage as acquired** (103 units):

| Policy | Correct | Wrong / accepted | Withheld | Full MAE | Accepted MAE | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Cheap, accept all | 49 | 54/103 | 0 | 7.44 | 7.44 | 1.0x |
| Cheap + gate | 36 | 7/43 | 60 | 7.44 | 3.84 | 1.0x |
| Sequential controller | 58 | 8/66 | 37 | 3.85 | 3.79 | 18.9x |

**Post-lockbox, Helios G4 PFIB** (33 units; this instrument was inspected after round 1):

| Policy | Correct | Wrong / accepted | Full MAE | Accepted MAE | Cost |
|---|---:|---:|---:|---:|---:|
| Cheap, accept all | 17 | 16/33 | 7.17 | 7.17 | 1.0x |
| Cheap + gate | 13 | 3/16 | 7.17 | 3.07 | 1.0x |
| Sequential controller | 20 | 4/24 | 3.67 | 2.67 | 15.9x |
| Round-1 dark-and-smooth high dwell, accept all | 21 | 12/33 | 4.37 | 4.37 | 20.0x |

The frozen round-1 lockbox result is unchanged. The voltage rule transferred (8.8 → 5.6 pp). The round-1 dwell-upgrade threshold did not: always using high dwell was better, at 4.4 pp.

**How strong is the gate evidence?** Conditional on the observed units, a uniformly random subset of the same size would contain at most one wrong stop with exact probability:
- 0.152 on the official replay (12 units, 4 inaccurate, 7 accepted);
- 0.0039 for the 20 kV development set (34 units, 8 inaccurate, 20 accepted).

This compares against random abstention on these units. It is not a population-level significance test. The 34 units are repeated acquisitions of 12 regions, and the 20 kV benefit comes from withholding one of three specimens, so the evidence for generalization rests on a single microstructural case. We report the 20 kV result as an observed 1 wrong stop among 20 accepted, not as an estimated wrong-stop rate.

![Four outcomes for five policies](figures/fig5_four_outcomes.png)

*Figure 5. Correct accepts, wrong stops, justified and unnecessary abstentions, on the official replay and on development data starting at 20 kV.*

## Physics

**Paired effects** (two-class Otsu mask at 0.45 µm; positive values mean the error decreased):

| Change, same region and instrument | Development: median paired change | Improved / worsened by more than 2 pp | Lockbox instrument (descriptive) |
|---|---:|---:|---:|
| Dwell low → high at 5 kV | +0.6 pp | 9 / 5 of 34 | −0.3 pp (0 / 0 of 10) |
| Dwell low → high at 10 kV | −0.3 pp | 3 / 2 of 35 | 0.0 pp (0 / 0 of 12) |
| Dwell low → high at 20 kV | −0.1 pp | 1 / 0 of 34 | 0.0 pp (1 / 0 of 11) |
| Voltage 5 → 20 kV, low dwell | +15.7 pp | 26 / 1 of 32 | +4.1 pp (6 / 0 of 9) |
| Voltage 10 → 20 kV, low dwell | +1.3 pp | 14 / 2 of 34 | +0.3 pp (3 / 1 of 11) |

Every specimen shows the 5 → 20 kV improvement (development medians: as-cast +13.8, 0 h WQ +24.3, 9 h AC +13.0 pp). For the two-class estimator, dwell had little paired effect on any instrument tested. Dwell can matter for other estimators: on the frozen lockbox, the dark-and-smooth texture estimator, which needs a low-noise image, benefited from high dwell. These statements are limited to the estimators and acquisition conditions tested.

**Separability** (per image, then median; carbide against retained austenite in the quenched specimen; standardized mean difference D and histogram overlap O):

| Statistic | 5 kV | 10 kV | 20 kV |
|---|---:|---:|---:|
| D, normalized grey levels | 0.52 | 2.33 | 3.03 |
| D, raw grey levels | 0.51 | 2.25 | 3.03 |
| D, phase interiors only (0.2 µm erosion, 91% of carbide kept) | 0.73 | 2.73 | 3.45 |
| O, normalized | 0.58 | 0.16 | 0.13 |

The trend is robust to the boundary erosion and grey-level normalization we tested. That reduces the concern that it comes from boundary contamination, but it does not rule out every registration artifact. Carbide against all other phases shows the same pattern (D = 0.85, 2.80 and 3.09).

![Phase brightness against beam voltage](figures/fig1_physics_brightness_vs_kV.png)

*Figure 1. Median BSE brightness of each labelled phase against voltage, quenched specimen, 4 regions on 3 microscopes. Carbide and retained austenite meet at 5 kV.*

**Phase-resolved error budget** (Figure 4). The budget decomposes the actual two-class Otsu mask on the cheap image, on the three development microscopes. It does not decompose the bracket-corrected scalar estimate. For each phase it reports the false-positive area, plus the false-negative carbide area. Net fraction error is 100(FP − FN)/N, and total disagreement is 100(FP + FN)/N.
- *As-cast:* fresh martensite counted as carbide dominates at every voltage, consistent with a thin martensite layer at the carbide periphery reported for as-cast HCCI.
- *Quenched specimen:* retained austenite dominates at 5 and 10 kV; a 0 h destabilization leaves the most retained austenite.
- *Error cancellation:* at 5 kV, missed carbide (17% of pixels in the quenched specimen) cancels much of the extra area, so a 4.6 pp net error hides 39% pixel disagreement.

![Phase-resolved error budget](figures/fig4_error_budget.png)

*Figure 4. Which phases the two-class carbide mask takes in or misses, by heat treatment and voltage.*

**What the literature supports.** In steels, BSE contrast comes from atomic number and crystal orientation. Lower voltage increases surface sensitivity and channeling contrast, and higher voltage favours bulk Z contrast (ISIJ International 51, 1487, 2011). We describe the result as a voltage-dependent loss of effective phase separability. These data cannot separate intrinsic backscatter yield, detector response, channeling, surface layers or contamination.

## What did not work

- **Round 1.**
  - A texture measurement on high dwell did not transfer across specimens.
  - A compactness test for two against three phases always chose three.
  - Bracket abstention on the 12 starter regions flipped with a single setting.
  - The dwell-upgrade threshold under-upgraded on the locked microscope.
- **Round 2.**
  - *Learned risk models.* Logistic models predicting an error beyond 5 pp reached AUC 0.39–0.71 under doubly held-out folds, against 0.71–0.76 for single features. The as-cast specimen fails far more often than the others, so models trained without it learn the wrong direction.
  - *The bracket correction* lowers mean signed bias (+6.3 → +0.4 pp) but does not increase the number of measurements within tolerance when everything is accepted.
  - *Dwell at 20 kV* rescued 1 of 14 rejected measurements.
- **Round 3: second-detector rescue.** When the gate fails, take one cheap SE (or InLens) image and accept if the detectors agree within 5 pp. Baseline: the gate on the cheap image at each unit's own voltage, all 103 development units.
  - Wrong stops went from 7 of 43 accepted to 15 of 56; on the official replay, from 1 of 7 to 3 of 9.
  - The detectors confused the same phases, so agreement did not show correctness.
  - At 20 kV the rescue accepted 3 of 3 correctly. That subset was identified after the fact, so the rescue is not adopted.

## How this relates to existing work

Selective prediction, cost-aware feature acquisition, voltage-dependent BSE contrast and tolerance-based gating are all established. We claim none of them as new. Related work:
- active feature acquisition (Aronsson et al., 2026);
- selective prediction (Geifman and El-Yaniv, 2017, 2019);
- quality-controlled active learning in autonomous microscopy (Chowdhury et al., 2026);
- the BSE literature above.

Our contribution is empirical and specific to HCCI:
- a paired, multi-instrument, phase-resolved audit of why carbide area fractions fail;
- the practical acquisition recommendation that follows from it;
- evidence that more elaborate rescue strategies (learned risk models, dwell upgrades, detector agreement) did not help here.

## Limits

- **Sample.** Three specimens and 12 regions. The extra instruments re-image the same regions, so they test acquisition robustness, not new microstructure. A fresh specimen is needed to validate the gate for new microstructures.
- **Gate validation.** The 20 kV gate benefit rests on one specimen-level decision. The gate is empirical, not an error guarantee, and has not been validated on an untouched instrument.
- **Labels.** The expert masks were drawn using SE and BSE contrast and transferred by registration, so they are not independent of the imaging.
- **Physical cause.** The cause of the separability loss is not isolated. Acquisition order and contamination are undocumented.
- **Cost.** The cost proxy is not real time or dose. The voltage-change overhead is assumed.
- **Fitted parts.** The estimator's blur scale and β_V are fitted on training data. Only the gate constants are fixed.

## Practical recommendation

For eutectic-carbide area fraction in these HCCI specimens with this estimator:
- image at 20 kV and take one short-dwell image;
- report the value only if the bracket gate passes, and otherwise report "not determinable".

This trades correct coverage for fewer wrong stops at minimal cost:
- with the gate, 19 of 34 correct, 1 wrong of 20 accepted, 14 withheld;
- accepting everything, 26 of 34 correct, 8 wrong of 34.

Which is preferable depends on whether a wrong number costs more than a missing one.

Expect the gate to withhold microstructures that contain an intermediate-grey constituent (here, the as-cast state). For this dataset and estimator, 5 kV area fractions need further validation. That is not a general prohibition on low-voltage quantitative SEM.

## Conclusion

For eutectic-carbide area fraction in the tested HCCI specimens, voltage-dependent phase separability mattered more than extra dwell, and a phase-resolved audit explains which constituents bias the measurement. A physically scaled, bracket-corrected estimator substantially improves on the official baseline. A tolerance-scaled selective-reporting gate reduced observed wrong stops, at the cost of abstention. The simplest tested protocol starts at 20 kV and selectively reports one low-dwell measurement, at the cost of withholding some accurate measurements. At 20 kV its benefit came from withholding one unfavourable specimen state, as a specimen-label comparator confirms. These findings come from repeated acquisitions of three specimens, and the gate needs fresh validation before wider use.

## Reproducing

`README.md` gives the setup. In short: clone the starter repository next to this one, download its 10 kV subset, fetch the other instruments from Zenodo with `src/fetch_extra.py`, prepare them with `src/prepare_extra.py`, then run the scripts in the order the README lists. `frozen/verify_hashes.py` checks that the round-1 files are byte-identical to the ones fingerprinted in `FROZEN.md` before the lockbox was opened.

## Figures

- `figures/fig1_physics_brightness_vs_kV.png`: phase brightness against voltage
- `figures/fig2_error_by_voltage_round1.png` and `figures/fig3_error_vs_cost_round1.png`: round-1 results, kept for the frozen lockbox record and superseded by the tables above
- `figures/fig4_error_budget.png`: phase-resolved error budget (two-class Otsu mask, development instruments)
- `figures/fig5_four_outcomes.png`: four-outcome reliability, official replay and development at 20 kV
- `figures/fig6_decision_traces.png`: the round-2 policies on real held-out images
- `figures/example_*.png`: qualitative examples

## References

- B.-I. Bachmann, M. Stiefel, M. Müller (supervisor F. T. Mücklich). Open SEM dataset and robustness benchmark for ML-based microstructure segmentation, high-chromium cast iron case study (exact title at the DOI), v1. Zenodo, 10.5281/zenodo.21931379 (2026).
- T. Aoyama, M. Nagoshi, H. Nagano, K. Sato, S. Tachibana. Selective backscattered electron imaging of material and channeling contrast in microstructures of scale on low carbon steel controlled by accelerating voltage and take-off angle. ISIJ International 51(9) (2011) 1487–1491.
- H. Imoto, K. Sato, K. Ogata. Selective visualization of martensite in bainitic steel using backscattered electron images and phase fraction evaluation using machine learning. Tetsu-to-Hagane 111(1) (2025) 1–8.
- J. H. Steele Jr. Preparation of steels for SEM backscatter electron imaging: some observations of pearlite, bainite, and martensite in plain carbon steels. Microscopy and Microanalysis (2003), meeting abstract.
- Guitar, Nayak, Britz, Mücklich. Secondary carbide precipitation and hardness in HCCI. International Journal of Metalcasting (2020).
- Time-dependent microstructural evolution of a 26 wt% Cr white cast iron under destabilization. Metals and Materials International (2022).
- Hovington, Lagacé, Drouin, Gauvin. Electron range at low energy. Microscopy and Microanalysis (2002).
- L. Aronsson, A. Rahbar, M. Haghir Chehreghani. A survey on active feature acquisition strategies. IJCAI 2026, 10.24963/ijcai.2026/860 (arXiv:2502.11067).
- Geifman, El-Yaniv. Selective classification for deep neural networks (2017); SelectiveNet, ICML (2019).
- J. Chowdhury, G. Narasimha, J.-C. Yang, Y. Liu, R. Vasudevan. Quality-controlled active learning via Gaussian processes for robust structure–property learning in autonomous microscopy. arXiv:2603.29135 (2026).

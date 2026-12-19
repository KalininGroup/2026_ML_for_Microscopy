# Sample, instrument or beam? What the images decide, and what the metadata already say

**Team MicroSapiens:** Jesús Ortiz Perona, Jorge Reig Calatayud, Carmen Vidal Amorós, Luis Álvarez Mira, Miguel Baeza Sánchez, José Francisco Cánovas Cerezo

MicHackathon 3 · Challenge 1.10 · https://github.com/Jesus-OP/tem-sample-instrument-beam

**The question.** Something changed between five electron microscope images taken 2 s apart. Was it the **sample** (the stage moved it), the **instrument** (focus, astigmatism, unlogged drift, a detector defect) or the **beam** (the electrons damaged the specimen)? An automatic microscope must know before it trusts an image. Each case comes with the stage log, the voltage and the electron dose. The official score (0-100) averages macro-F1 on all cases and on the two specimens that occur in all three classes, graphene and the protein apoferritin. We have 30 labelled cases ("dev"); 60 more are hidden.

## Main finding
**In this benchmark, specimen, voltage and dose alone identify every labelled beam case. The images are needed to tell sample from instrument, and there our rules get 16 of 20.**

- **Beam.** A rule that reads no pixel finds all 10 labelled beam cases with no false alarm. It says `beam` for UiO-66 (a fact given in the challenge README), for graphene above the knock-on voltage (~86 kV; Meyer et al. 2012), and for a dose of at least half the critical dose (Dc/2; Dc ≈ 20 e⁻/Å² for cold proteins; Grant & Grigorieff 2015). All 20 beam answers in our submission coincide with this rule.
- **Why it works here.** Graphene appears only at 80 or 200 kV. No apoferritin case, labelled or not, has a dose rate between 0.91 and 1.505 e⁻/Å²/s. Any threshold in that gap gives the same answers, so these data cannot tell which dose convention set the labels.
- **This does not mean that damage is invisible.** In our simulations, apoferritin damage is detectable at 5σ in every series above ~0.9 e⁻/Å²/s, when a damaged image is compared with a fresh one at the same position. Our own image measurements do not recover it reliably in the five-frame series. That is a limit of our measurements.

![Beam class against metadata](../figures/metadata_beam.png)

*Every public graphene and apoferritin case. Filled: labelled. Open: unlabelled test cases.*

## Method: the moves of a microscopist
Each answer carries its reason.

1. **Material facts** from the challenge README.
2. **Does the defect stay fixed on the detector** while the specimen moves? Then it is a detector defect.
3. **Undo the logged stage move.** If another shift fits much better, there is drift that the log does not show.
4. **Was the dose damaging?** The rule above, unless there is a clear instrument signature.
5. **Are the aligned frames equal up to counting noise?** Then it is the sample. The limits are 99% quantiles of 7000 simulated series.
6. **Otherwise** it is the instrument. The time course gives the onset frame and the kind.

We simulated about 14,000 labelled series with TEM-view, the public simulator behind the data: 7000 set the limits above, and 7000 more, with dose-dependent damage, served the analyses and the neural network.

## Results on the 30 labelled cases
| Method | Score [95% CI] | Sample vs instrument |
|---|---|---|
| Public baseline (no dose) | 51.2 [30, 70] | |
| Metadata only, no image (everything else called sample)* | 55.6 [50, 59] | 10/20 |
| Our rules before the dose principle | 69.6 [49, 86] | |
| Logistic regression, trained on simulation | 78.7 [58, 94] | |
| Small neural network, trained on simulation | 82.1 [62, 98] | 16/20 |
| **Our rules (submitted)*** | **89.0 [72, 98]** | **16/20** |
| Claude agent with the same measurements (Sonnet 5.5 / Opus 5.5)* | 86.9 / 84.8 | 15/20, 14/20 |

\* uses the dose principle, which we adopted **after** seeing errors on these 30 cases. All methods except the public baseline receive the dose; the logistic regression scores the same without it.

**Claude agent.** Claude calls our measurements as tools and explains every case. It also receives the dose principle in its prompt, so it is not an independent method. It differs from the rules on 5 cases (2 better, 3 worse): **with 30 cases the two are indistinguishable.** It rarely asks to see the images, and scores the same without them. Letting it run its own simulations did not help (84.8, 86.9 and 88.8 in three runs). Its stated confidence is moderately informative (AUROC 0.66-0.84).

**Neural network.** A small network learned from the answers of a physics-based model (71.7) and scored 82.1. The difference is three cases gained and one lost, so it is promising, not proven. It gets the six crystal `sample` cases right, where our rules miss three.

**"Not sure" and early stopping.** A calibrated method that may give two answers covers 90% of the cases and is undecided in 27%. With fewer than five frames the score falls to 58-67, because the change may not have happened yet.

## Limits
- **Few cases.** One case moves the score by 3-7 points.
- **The 30 cases are not an untouched test.** The simulator's ranges and detector-defect model were set from them, the dose principle came after seeing errors on them, and we scored about 70 configurations.
- **Unlabelled test data.** No test label was available or used. The simulator resamples the stage moves of all 90 public logs, and we also looked at the unlabelled apoferritin series before excluding the step from frame 1 to 2, which changes in every class.
- **A known weak spot.** The rules call some crystal `sample` cases instrument. On the hidden test they call 7 of 8 SrTiO₃ series instrument, so we expect a lower score than 89.
- **One simulator.** Nothing here was tested on real microscope data.
- We reported two artefacts in the data to the organizers and did not use the one that could leak labels.

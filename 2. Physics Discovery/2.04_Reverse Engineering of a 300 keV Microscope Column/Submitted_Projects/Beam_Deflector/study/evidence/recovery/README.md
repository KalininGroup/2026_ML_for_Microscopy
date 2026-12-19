# Which correction earns its place in a simulated microscope calibration?

**Retain the tested full L3 candidate.** It had the highest observed mean across eight methods. Including spot size alongside displacement lowered the mean absolute error in the gun deflector's axial position from **0.582 to 0.448 mm** on 63 public practice instruments. All methods received the same 102 images per instrument. The best competing method was almost tied, and the full correction introduced one new false precision claim relative to displacement alone. The study's full superiority criterion failed.

[Method and audit trail](METHODS.md) · [All eight results](assessment/summary.csv) · [Paired differences](assessment/contrasts.csv) · [Decision record](assessment/decision.json)

## How to use the result

A researcher using this virtual microscope can include the spot radius already present in the deflection images when estimating the gun assembly. The extra readout required no additional virtual exposure. All but three of the 52 reported properties were identical across the eight analyses of each instrument. A large local improvement therefore has a small effect on the overall score. These are estimates of an element's **position**, with no demonstration of improved beam steering or hardware accuracy.

| Calibration | 52-property score | Gun height MAE, mm | Errors over 2 mm | All 52 inside their intervals |
|---|---:|---:|---:|---:|
| Original joint fit with source correction | 0.955803 | 1.503 | 16 | 27 / 63 |
| Displacement correction | 0.963000 | 0.582 | 4 | 25 / 63 |
| Displacement and radius, extra current term disabled | 0.963982 | 0.452 | 3 | 26 / 63 |
| Full candidate | **0.964122** | **0.448** | 3 | 26 / 63 |

**What the learned correction adds.** Relative to the displacement regression the full method improved the score on 51 of 63 instruments, gaining 0.001121 [0.000658, 0.001669] on average. Height error fell by 0.134 mm [0.079, 0.196], or 23.0%. The stronger of the two constant-offset controls reached 0.961931 and 0.700 mm. These comparisons include the fitted width calibration for each method. They cannot separate a change of features from all calibration effects.

**What remains uncertain.** Turning off the last gun-current term but retaining upstream current measurements yielded the nearest alternative. The full score advantage was 0.000140 [−0.000027, 0.000297], and the error reduction was 0.00373 mm [−0.01522, 0.02083]. The study could not establish a useful gain from that final current term. The full candidate remains the only version here executed directly as a complete metered program. The comparison supplies no evidence to replace it with a different program.

## Where to decline a precision claim

The full method's median height error was 0.181 mm. Its 95th percentile was 1.631 mm and its worst was 4.499 mm. All 63 optional fits returned predictions, two at a parameter bound. The original gun fit had one fallback, preserved in the comparison. The full method covered 3,122 of 3,276 properties in the reported ±2 standard deviations, yet only 26 of 63 instruments had every property covered. No simultaneous reliability guarantee follows.

A separate audit calls a statement tight when its two-standard-deviation half-width is at most 0.10 times the prior scale. It is false if its absolute error exceeds that same tolerance. The full candidate issued 2,297 tight statements with 15 false, compared with 18 false from displacement alone. Four were removed and **one was newly false**. The original had 10 false. Each of the five additional errors over the original involved gain or rotation. No full-model height statement met this tightness rule.

Keep fallback and boundary flags visible. Do not endorse a tolerance from a small reported uncertainty alone. A nonzero client exit, absent independent charge receipt or inconsistent image count invalidates a score claim. Obtain independent support before treating a narrow simulated estimate as a laboratory calibration.

[Per-property accuracy and uncertainty](assessment/properties.csv) · [Harms and recoveries](assessment/adverse.csv) · [Identification-label transitions](assessment/classes.csv)

## What if only three instruments are scored?

The organizers evaluate three secret seeds per entered level. To examine sensitivity, average the **unrounded** score of each method on every one of the 39,711 distinct triples from this panel. Among all eight alternatives the full candidate came first on 22,886 triples (57.63%). Restricting the comparison to the four methods above gives 25,314 firsts (63.75%). There were no first-place ties under the specified tolerance. Comparing just two methods at a time, full beat displacement on 35,567 triples and the version without the extra gun-current term on 27,246.

Each instrument appears in 1,891 triples. These counts are dependent and the comparison includes only our methods. They cannot predict the chance of winning the competition, its hidden scores or how the jury will assess identifiability.

[Triple standings](assessment/triples.csv) · [Pairwise triple differences](assessment/paired_triples.csv) · [Metered and computational costs](assessment/costs.json)

## Check the numbers offline

From this folder, run `python3 -IBS verify.py` with assertions enabled. The verifier checks the nine checksummed aggregate outputs, consistency across all 416 method–property rows, transition counts, triple accounting, adverse events and prespecified decisions. It uses the Python standard library. It does not decode private subjects, rerun the camera or recalculate bootstrap samples from private observations.

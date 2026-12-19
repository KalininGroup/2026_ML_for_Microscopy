# What does this comparison establish?

Every method had the same 32-frame synthetic input and targeted the initial detector-plane phase. Each group contains 320 independently simulated parents. The two changing groups per camera are combined in the table. The separate pulses were excluded from fitting. No interpolation between populations or automatic model selection is claimed.

**A complete map is a demanding retrospective event.** Every one of the 112² interior phase errors had to remain within 80 mrad, and both centered derivative errors within 16 mrad/pixel, including a hypothetical horizontal ramp coefficient of up to ±10 mrad over 64 columns. One failed pixel invalidates the map. A known target is required to tell whether the event occurred. The pilot estimates point maps and offers no guarantee for any particular field.

## Complete maps at equal measurement cost

| Path and method | Native changes /640 | Native pulse /320 | Shifted changes /640 | Shifted pulse /320 |
|---|---:|---:|---:|---:|
| Raw pooled | 0 | 316 | 131 | 304 |
| Raw global learned | 106 | 315 | 322 | 304 |
| Raw local learned | 277 | 298 | 357 | 302 |
| Raw elliptic5 | 438 | 122 | 331 | 255 |
| Raw template5 | 415 | 296 | 330 | 294 |
| Raw multiscale4 | 126 | 283 | 394 | 289 |
| Aligned pooled | 0 | 316 | 154 | 320 |
| Aligned global learned | 107 | 315 | 392 | 319 |
| Aligned local learned | 276 | 298 | 419 | 317 |
| Aligned elliptic5 | 438 | 120 | 393 | 270 |
| Aligned template5 | 415 | 296 | 387 | 304 |
| Aligned multiscale4 | 125 | 283 | 461 | 303 |

Source tables are the approved [summary](evidence/summary.csv), [paired comparisons](evidence/paired.csv) and [decisions](evidence/decision.json). Run `python -IB run.py evidence` to reproduce the counts above. The complete study included 55 estimators. Twelve are implemented here. The counts represent successful maps and can only be interpreted with their denominators. In particular, the raw paths on the shifted camera are recorded stress tests. The user CLI limits raw inference to a declared fixed piston.

**Native model.** Raw local learned weights improved the count by 171 over shared global weights. However, the learned estimate lost 161 complete fields to the best analytical fit, a −25.16 percentage-point difference [−29.53, −21.09]. The local estimate also had 15.15% higher normalized error. The free-profile template recovered 138 more fields than local learning. These outcomes invalidate the proposed neural superiority claim, while preserving the evidence that local processing helped over shared weights.

**Timing assumption.** Elliptic5 knows the three possible changes by bin up to amplitude and position. Their relative levels are [0,1,1,1,1], [0,.18,.47,.79,1] and [0,0,.34,.83,1]. The software searches all profiles for every field. It receives no identity or true type from the user. On a narrow reversible native pulse the raw elliptic fit lost 194 complete maps relative to pooling. The apparent advantage on monotone changes cannot be carried over to reversing events.

**Changed optics.** The shifted simulation includes propagation, nonuniform gain, absorption, variable coherence, independent arm phase offsets and different specimen dynamics. On 640 changing fields, aligned multiscale4 recovered 461 complete maps and the aligned local network recovered 419. The difference was 42 maps, or **6.56 percentage points**.

| Comparison in each bootstrap draw | Descriptive 95% interval for the advantage over the aligned local network |
|---|---:|
| Keep aligned multiscale4 fixed | 3.44–9.69 percentage points |
| Reselect the best of 51 non-neural methods | 3.75–9.84 percentage points |

The [paired table](evidence/paired.csv) records the local network minus its comparator. Filter to `scope=shift` and `candidate=aligned_local`, then read `comparison=aligned_multiscale4` for the fixed pair or `comparison=all_non_neural` for reselection. To express the comparator’s advantage in percentage points, use −100 × `valid_upper` for the lower endpoint and −100 × `valid_lower` for the upper. The 5,000 paired draws resampled whole parents within population. Intervals condition on the fitted models and contribution records.

**Mean error and complete maps answer different questions.** Mean normalized error averages each field’s root mean square of phase and both slope errors in units of their tolerances. It was 0.17432 for multiscale4 and 0.17368 for the local network. The local network’s relative reduction was 0.37%, with an interval of −0.18% to 0.90% for the fixed pair and −0.18% to 0.89% with reselection. On shifted pulses, aligned multiscale4 lost 17 maps relative to aligned pooling. On shifted stationary fields it lost two (318 vs 320). The original primary and transfer criteria both failed.

## Calibration price

* The new point-fitting panel used 640 histories, or 20,480 frames. A separate confidence-calibration panel used 640 histories, or a further 20,480 frames. The 40,960 setup frames were shared across procedures. The confidence machinery is not included in this point-only demo.
* The independent evaluation had 2,880 histories and 92,160 frames. Total new simulation cost was 4,160 histories and 133,120 frames. Postprocessing the same stack in two ways does not incur two physical acquisitions. The computational workloads can differ.
* The two networks inherited another 2,048 fitting and 1,024 calibration histories, equivalent to 98,304 earlier frames. The earlier regression comparators in the broader study used 1,920 fitting and 640 calibration histories, 81,920 frames. These are historical costs, not additions to the 32 frames charged per attempted field.

No measured specimen was used to establish these comparisons. Absolute phase, a reference error or a quantitative magnetic interpretation is outside the scope of this software.

# Independent review · Which temperatures are worth reporting?

**Use the two eastern probes at the registered heater and cooling checkpoints within this simulation.** This passed both the primary comparison and all three stress checks. Limiting the same channels to the eight selected reporting epochs missed the delay criteria on every panel. The two procedures used the same physical model.

## Primary finding

In 384 fresh simulated heating episodes with a 1 mK simultaneous error allowance, SE+NE sent **61.67 scalar values on average**, including both cold readings, compared with **2,747.98** for the complete four-channel benchmark. The reduction was **97.76%**. The restart came 0.4375 s later on average. It matched the benchmark exactly 241 times and never lagged by more than 2 s. The two policies delivered 3.820 and 3.822 valid first repeats per modeled hour after charging the prior programme, cooling and the 256 s repeat.

| Information available | Mean scalar values | Extra wait vs full benchmark | 97.5% upper mean | Empirical p95 | Worst |
|---|---:|---:|---:|---:|---:|
| Full record with all policies | 2,747.98 | 0 s | — | 0 s | 0 s |
| Four channels, all anchor epochs | 123.33 | 0.010 s | 0.021 s | 0 s | 1 s |
| SE+NE, all anchor epochs | 61.67 | 0.438 s | 0.500 s | 2 s | 2 s |
| NE alone, all anchor epochs | 30.84 | 0.924 s | 1.010 s | 2 s | 4 s |
| SE+NE, eight peak-based epochs | 18 | 3.211 s | 3.372 s | 6 s | 8 s |
| SE+NE, earlier cooling-only schedule | 17.24 | 4.456 s | 4.643 s | 7 s | 10 s |
| Heater command alone | 0 | 22.221 s | 23.484 s | 43 s | 54 s |

The simpler dense control from 19C matched the pooled release on every primary episode. The descriptive one-probe NE anchor variant was the smallest input set meeting the primary criteria. It missed the final shifted 3 mK check. The predeclared two-probe anchor proposal worked across all four simulated panels. This does not establish that another placement or schedule could never do better.

Two eastern probes at all anchor epochs saved 4.018 s [3.815, 4.221] over the same pair on the earlier cooling-only schedule. This cost an extra 44.42 values. Those releases were earlier on 367 episodes and tied on 17. Relative to the new eight-epoch schedule, all anchors saved 2.773 s [2.604, 2.945] and used 43.67 additional values. Thus the relevant tradeoff is which information to retain, including heating history.

## Where the two-probe result holds

The gate requires zero failed launches, an upper paired mean delay below 2 s and observed nearest-rank 95th percentile delay no greater than 5 s. Both registered proposals were tested separately from the simpler descriptive controls.

| Peak-and-anchor SE+NE panel | n | Mean delay | Upper mean | p95 | Worst | Over 5 s |
|---|---:|---:|---:|---:|---:|---:|
| Regular, 1 mK | 384 | 0.438 s | 0.500 s | 2 s | 2 s | 0 |
| Regular, 3 mK | 384 | 0.516 s | 0.602 s | 2 s | 5 s | 0 |
| Irregular, 1 mK | 192 | 1.307 s | 1.443 s | 3 s | 3 s | 0 |
| Irregular, 3 mK | 192 | 1.568 s | 1.724 s | 3 s | 7 s | 1 |

The regular and irregular populations are separate. The two error settings reuse each population. They do not provide four independent replications. The primary 95% upper limit on the probability of a delay over 5 s is 0.777%, based on zero such events in 384 independent simulated histories. For irregular 3 mK, the 1/192 exceedance gives an upper diagnostic of 2.447% under a common-risk binomial model. Deterministic error waveforms tied to the history index limit that interpretation. The observed maximum of 7 s remains relevant even though the p95 test passed.

## Counts, assumptions and verification

The accounting compares measurements sent or retained. Each underlying thermometer filter remained active at 1 Hz. The modeled plant assumes a known heater waveform, unchanged heat transfer, initial equilibrium, a fixed cold baseline, specified coefficient bounds and the registered simultaneous error allowance. No experiments demonstrated reduced sensor power, cost, dose or instrument time.

Two comparator bills are conservative. The 19S union of all cooling subsets could use only 34.49 values per primary episode on average, with at most 36, instead of the dense charge of 2,763.85. Its deficit was 3.97 s with p95 of 7 s. The older 18N control could use 1,215.72 cooling-period and cold values instead of 2,764.57. Neither correction changes the full benchmark charge or any decision. The saved old_pair curve is the 19S eastern cooling rule. The older heater-quartile policy was included in the prior aggregate. Its separate cost and performance cannot be isolated from this archive.

The signed review reconciled all 29 policies on 1,152 panel presentations from 576 independent simulated holders, the 64 published paired contrasts, all scheduled and dense charges and 10,000 paired resamples per panel. There were no recorded earlier-than-floor launches, model conflicts, deferred starts or bound violations. The two archived holders supplied 12 reconstructed combinations of reporting clock and channel set. The 132 causal prefix comparisons agreed exactly. Independently computed screening differed from the signed forecasts by at most 8.89 × 10⁻¹⁶ nm. The nominal forward response tables and command-only bounds were shared. The review did not rerun the study or provide an independent hardware guarantee.

See METHOD.md for the review design, statistics.json for all method-level outcomes and receipt.json for checksums and prefix details.

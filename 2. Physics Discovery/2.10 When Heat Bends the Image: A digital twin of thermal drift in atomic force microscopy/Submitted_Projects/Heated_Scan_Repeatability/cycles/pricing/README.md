# Is the earlier repeat worth a failed scan?

**Use the calibrated four-corner trigger as the speed comparator.** On the 768 saved heater histories it started 7–12 s earlier than the history-plus-sensor rule HF on every pair. It missed the illustrative 1 nm position limit once. If that miss costs another 256 s scan and a 414 s cooldown, the estimated advantage falls from 10.576 to **9.703 seconds per completed pair**. That clears zero and falls short of a 10 s practical margin. The actual cost of a recovery is unknown. Only the first-attempt schedules come from the archived experiment.

**If a conservative model bound is required**, the simple current four-corner check deserves equal billing. It chose exactly the same tick as HF on all 768 pairs. Additional heater history did not improve those observed decisions. Neither the model nor the 1 nm example establishes a physical safety limit.

## Same histories, same measurement opportunities

The 512 setup and 768 held heater histories came from a single simulated family. For the main comparison both policies have the same four 1 Hz channels, a known cold baseline, a prescribed input and the same 16,384-exposure repeat raster. The empirical rule thresholds the maximum corrected corner rise. HF combines a bound derived from the heater command and a four-sensor bound. The empirical NE-only alternative happened to match the empirical maximum on all records. Sensor counts and inference costs could differ on a real instrument.

| Rule | Extra wait, mean | Premature launches | 95% upper rate¹ | Valid pairs/h, discard failures | Jobs/h with one replacement² |
|---|---:|---:|---:|---:|---:|
| Fixed 414 s | 414.000 s | 4 | 1.188% | 3.372 | 3.378 |
| Empirical nominal-model adjustment | 307.349 s | 0 | 0.389% | 3.767 | 3.767 |
| Four corners, carried or current | 303.116 s | 0 | 0.389% | 3.784 | 3.784 |
| HF | 303.116 s | 0 | 0.389% | 3.784 | 3.784 |
| Empirical maximum or empirical NE | 292.540 s | 1 | 0.616% | 3.822 | 3.823 |
| Empirical maximum plus one tick³ | 293.540 s | 0 | — | 3.823 | 3.823 |

¹ Archived one-sided per-rule limits for independent simulated holders, conditional on the setup. They do not adjust for choosing a winner. The stated 1% screen admits both empirical and HF. One discordant early launch supplies little evidence for a population reliability difference.

² Illustrative recovery assumes every premature launch is rejected and then succeeds after 414 additional seconds plus a 256 s replacement. Using 414 s prices a scenario. The fixed policy itself had four violations, so its delay cannot guarantee recovery. A further scan costs 16,384 more exposures. For the empirical rule, one such scan adds 21.33 exposures per requested job averaged over this panel. Equal first-attempt measurement opportunities do not make retries free.

³ Exploratory arithmetic after looking at the error. All saved oracle records establish a monotone first-safe boundary. The single empirical miss launched at 368 s with 1.003562 nm peak disagreement. Its first safe tick was 369 s. HF waited 380 s. One extra tick after each empirical trigger clears all archived boundaries and still saves 9.576 s on average versus HF. The archive does not establish the new peak heights or validate this new rule independently. Freeze it before fresh tests.

The prior programme averages 392.210 s and includes any cooling already spent. Count it once, add the actual wait, then charge the full 256 s repeat. Without retries, valid pairs per hour equal 3,600 times successful first attempts divided by all occupied seconds. Under this meter, HF beats the fixed setting by **12.24%**, and empirical maximum beats HF by **0.99%**. Neither result describes a real microscope.

## Break-even in one line

Let C be the extra cooldown after a rejected attempt. Across the saved pairs the empirical rule saved 8,122 s of waiting and produced one additional violation. With one successful replacement the net saving per requested job is

    [8,122 − (256 + C)] / 768 seconds.

The ordinary job already includes the first 256 s acquisition. The extra cost pays for the replacement once. Add any extra validation, setup, sample loss or repeated history separately.

| Extra cooldown | Excess premature-release rate that erases 10.576 s | Observed-case saving after charging a replacement |
|---:|---:|---:|
| 0 s | 4.131% | 10.242 s |
| 186 s | 2.393% | 10.000 s |
| 414 s | 1.578% | 9.703 s |
| 512 s | 1.377% | 9.576 s |
| 1,800 s | 0.514% | 7.898 s |
| 3,600 s | 0.274% | 5.555 s |
| 7,866 s | 0.130% | 0 s |

At the observed frequency, the break-even extra cooling time is **2 h 11 min 6 s**, a conditional calculation from one event. The practical 10 s advantage disappears at just **3 min 6 s**. The one-tick insurance option costs 768 seconds across this panel. It overtakes the unmodified empirical policy at more than 512 s additional cooling if it prevents the one observed failure. For the no-retry meter, assuming zero HF violations and the same mean wall times, empirical maximum loses its throughput advantage above a 1.112% failure rate. Costs and formal criteria are in [DECISION.md](DECISION.md).

## Reproduce from the archive

This directory uses only the standard Python library and the saved numeric summaries. It does not run the twin or read raw histories. The archive is pinned to the existing heater completion receipt. From this directory run

    python3 -IBS check.py
    python3 -IBS policy_cost.py --cooldown 414
    python3 -IBS policy_cost.py --mode sensitivity
    python3 -IBS policy_cost.py --mode audit
    python3 -IBS gate.py

Replace 414 with a measured or explicitly assumed *additional* cooling duration. Optional arguments are `--reject` for the fraction of violations requiring rework, `--retry-failure` for the probability that each replacement itself fails and `--other` for additional seconds charged per retry. Use `--archive /path/to/heaters15/study` for a relocated archive. With reject below 1 the recovered-job column reflects that acceptance policy, which may allow outputs exceeding 1 nm. The original discard metric always uses the archived 1 nm cutoff.

[Policy table](policies.csv) · [Cooldown sensitivity](sensitivity.csv) · [Paired audit](audit.json) · [Inference sensitivity](sensitivity-gate.csv) · [Source protocol](../histories/heaters15.md)

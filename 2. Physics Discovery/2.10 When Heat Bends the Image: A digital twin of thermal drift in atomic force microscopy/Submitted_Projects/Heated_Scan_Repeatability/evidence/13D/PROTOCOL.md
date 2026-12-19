# Does excluding a suspect reference improve the next 20 seconds of drift prediction?

Prospective, separate diagnostic following Study 13B. Freeze this record, the source manifest and `ops.json` before the first draw. A warning can correctly identify measurement trouble yet make the subsequent forecast worse by discarding valuable information. The operator decision is whether to quarantine suspect reference readings before issuing a fixed XYZ forecast. There is no new detector training, threshold adjustment, hardware intervention or claim about measured imaging performance.

## The intervention

Nominate **conditional/quarantine**. Use the public heating programme and announcement, the four lagged temperature channels, a paid survey and released marker readings. On the first strict crossing of the original onset-aware Bayesian cutoff, omit the complete suspect visit and all later returns from the forecast. Retain the warm measurement and earlier trusted visits, preserving their actual visit ordinals. Continue monitoring using all purchased observations. Quarantine is the primary choice because a continuous reference displacement can bias both the marker's level and rate. Merely suppressing rate is a separate control.

The 13B complete seal is `f4b41dfb4e7c6e4dd7c947162dbf62ec54137e3998b1cef9f442cb4ae5410957`. The already fitted thresholds are 1.5914525133804835 for conditional and 1.8190108709631787 for fixed. Apply each to the maximum of scores already available on its own clock. A tie does not trigger. The new run reads neither old assessment arrays nor individual outcomes. The source and calibration hashes and both new seeds are in `ops.json`.

## Cases and clocks

Generate 320 new independent simulated holders with a new process-local master seed. Even holder indices use severe late heating on the original mount, odd indices use the unfamiliar early-heating holder, giving 160 of each. Draw the programme, announcement, bend parameters, onset and noise from the unchanged 13B generator. The fault starts at a random integer from 96 through 232 s. Keep both clocks, all motion laws and all methods paired within each holder. The additional cases do not increase the independent sample size.

- Conditional uses the triangular 16/15-line order, pausing after rows 62 and 108 except at an announcement of 144 s, when the first pause is after 49 rows. Fixed always uses 62 and 108 with the same order. Counts are completed rows. The 13B reference slope statistic and both cutoffs stay frozen.
- The quiet panel comprises clean readings, static transverse tilt and correlated directional detector lag. The four full-speed laws are a 0.12 nm/s continuous ramp and a reversing triangular trajectory, each with and without lag. Two half-speed laws use a continuous 0.06 nm/s ramp with and without lag. Keep the visit-centered persistent law separate. Do not treat it as an independent calendar-time disturbance.
- Each attempted scan costs 272 s and 19,267 AFM readings. That includes 961 reference survey points, 961 warm points, 496 and 465 in-scan marker points, and 16,384 planned specimen positions. Two round trips take 8 s, in-scan marker sampling takes 4 s, specimen trace time is 138.4 s, and flyback totals 17.6 s. The other charges are the 8 s survey and 96 s warm-up including the warm visit. No additional cold surface is required to forecast XYZ. Every attempted policy pays full price, including holds, failures and unused visits.

| Query | Last thermometer index | Forecast due | First specimen row, zero based | Fixed 20 s interval |
|---|---:|---:|---:|---|
| First | 178 | 179.1 s | 65 | [181.283266, 201.283266) |
| Second | 240 | 241.1 s | 111 | [243.281250, 263.281250) |

Each forecast covers 2,107 actual exposure centers in that wall-time window. The last exposed position is at 263.858276 s. The trigger has its own earlier sensor cutoff strictly before each release, at 163 or 179 s and then 241 s. Forecasting on both clocks refreshes temperature conditioning using the common cutoff in the table. Future temperature entries are filled with the last available observation. The trajectory, reference fault, branch labels, onset, later alarm, later fit status and future thermometer readings are unavailable at decision time.

Allow 100 ms of calculation and two seconds for a response. Charge the common survey, marker fits, prefix checks, prior conditioning and the branch calculation. The gated branch pays detector time too when contemporaneous and retains any earlier peak cost. A cached branch pays the measured standalone cost of its original evaluation. Each invalid forecast scores zero successes. Preserve reasons and delays. A clock or chronology mismatch stops the study. These are software timing checks. Instrument communication, preparation, settling beyond the model and site-specific commissioning remain unverified.

## Controls

At both clocks run the following twelve predefined methods, with no parameter selection from assessment results.

| Method | Command information |
|---|---|
| always_rate | Matched filter with all available marker positions and rates |
| positions | Same prior with all rates disabled |
| alarm | Switch from always_rate to positions at the first warning |
| terminal | Delay the above switch until the last marker |
| robust | Fixed extra rate uncertainty of 0.065 nm/s |
| model_average | Original hybrid mixture over marker velocities |
| slip_model | Existing spatial-gradient and persistent-slip model |
| warm_only | Use only the warm marker with refreshed thermometers |
| first_only | Retain warm and first return |
| second_only | Retain warm and the second return when available |
| quarantine | Omit complete returns starting with the first warning |
| terminal_quarantine | Apply the same exclusion only at the final decision |

The main competing set contains all ten methods per clock that do not act on an early warning. It includes both terminal policies and excludes only alarm and quarantine. Report comparisons against the best of these 20, the corresponding ten on the same clock, conditional/terminal_quarantine, fixed/quarantine, conditional/alarm and the best of all 23 alternatives. At query two the online and corresponding terminal branches must be identical. Any gain over delaying the same intervention must arise at query one.

## Grading and statistical decision

Before grading, write and hash all observations, trajectories, decisions and processing times. Reload and verify the committed arrays. Hold each issued XYZ value over its integer clock second and interpolate true stage displacement onto the actual exposure centers. A forecast succeeds when valid, Z RMS ≤1 nm and Euclidean XYZ RMS ≤12 nm. These are proposed forecast tolerances. No specimen height image is generated. Record 0.20 and 0.50 nm axial sensitivities, separate Z and XYZ errors, tail errors, capped losses, failures and per-query wins and reversals. Invalid predictions receive capped losses of 1 and 12 nm. Mask their −1 sentinels when reporting raw errors.

The primary effect is the paired difference in successful forecasts per paid hour, averaged equally over the four full-speed laws and the two holder families. Sum both query successes before multiplying by 3,600/272. The ceiling is 26.471 forecasts per hour. A gain of 0.5/h requires 1.889 percentage points over all scheduled windows, or 3.778 points at query one versus an otherwise identical terminal policy. These rates do not count complete images.

Use 10,000 paired whole-holder bootstrap resamples, drawing 160 holders with replacement within each family. Preserve all clocks, laws, queries and methods together. Reselect the strongest competitor on every draw. Report 2.5th and 97.5th percentiles. Nominal false-warning risk is per scan, counting any crossing, invalid detector reading or missed detector deadline. Report one-sided exact 95% upper limits separately by family and negative law. The calibration and simulator are fixed. These are conditional diagnostic intervals, without simultaneous protection for exploratory rankings.

**Primary operational advantage** requires all the following.

1. No invalid forecast, failed detector fit or deadline violation anywhere. The conditional alarm's six quiet family-by-law upper limits must each be below 5%.
2. Full-speed gain ≥0.50/h and paired lower endpoint above zero against both the matched deferred quarantine and the strongest non-early alternative across both clocks.
3. Against the strongest non-early alternative, the full-speed point difference is at least −0.25/h for each family and each of the four laws separately. The equally weighted three-law quiet panel has a lower endpoint ≥−0.50/h, with point losses no worse than 0.25/h in each family and each quiet law.

Only extend a positive result to half speed if the same 0.50/h gain and positive lower endpoint hold on its balanced panel with no individual half-speed loss greater than 0.25/h. A comparative clock claim also requires beating fixed/quarantine by that amount and uncertainty rule. Both schedule and cutoff differ in that comparison. Show the announcement-144 subset and all other announcements separately, without selecting between them. A unique-policy claim additionally requires beating the strongest of all 23 alternatives by that amount and uncertainty rule.

**Fault preservation proxy.** Pair each disturbed prediction with the same holder's quiet one, using quiet_lag as the counterpart for lagged disturbances and clean otherwise. The true stage is identical. Calculate the RMS of the Z-command difference at the same exposed positions. An interval is preserved when both predictions are valid and this RMS is ≤0.20 nm. With a flat sample and a purely additive Z command, the negative command difference is the induced vertical artifact. A controller that ignores every marker can look perfect on this difference while predicting a poor trajectory. Report both the preservation rate and the rate also passing both absolute forecasts. Count all windows and separately windows whose marker prefix actually contains affected data. The latter subset is for grading only. This proxy cannot establish preservation on textured or moving specimens.

A restricted simulated-use recommendation additionally requires ≥80% joint forecast success on every full-speed law, ≥90% proxy preservation on affected windows of each such law and ≥80% affected windows both preserved and absolutely successful in both paired states. Report failures and prior negative results. For context only, mix the full-speed panel at assumed 1%, 5%, 10%, 25% and 50% prevalence with an equally weighted clean and quiet-lag baseline. No assumed mixture establishes actual laboratory prevalence.

One parent-supervised local run, CPU only, one thread, nice 19, 790 CPU-second cap and 1,500 s wall cap. No retries. No external action, spending, equipment use or publication. A failed preflight is documented before any fresh attempt. A spent assessment cannot be rerun.

# Written protocol (preregistration) U1: joining the features without rank of Fable and of NVIDIA (16 Dec ~16:00, BEFORE running)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers, rules and verdicts are unchanged.

**One single configuration:** 14 rank features (baseline) + 5 local ones without rank (NVIDIA) + 8 global ones from the histogram (Fable).
Same random forest, sampling, threshold 0.5 and view `bse_low`. Seeds 12345, 1, 2 and 3: they are repetitions, not selection.

**References (mean of 4 seeds):** baseline 14.00 · NVIDIA 12.93 · Fable 13.64 · AsCast of the baseline 15.95.

**Criteria (on the mean of the 4 seeds)**
- **It contributes** if MAE <= 12.43 (0.5 pp better than the best one separately) and correlation per region >= 0.55.
- **Useful improvement** only if, in addition, AsCast <= 17.95 (no more than 2 pp worse than the baseline).
- In any other case it is not adopted. No variants of the union are tried.

The delivered method remains B whatever happens: this is an internal finding, on 12 regions already heavily used.

## Result (16 Dec ~16:07)
Mean MAE **12.74** (12.64-12.93) · AsCast **19.75** · correlation +0.62 · dispersion ~0.43.
It does not reach <= 12.43 nor meet AsCast <= 17.95: **it is not adopted**.

**Observation NOT preregistered** (exploratory): the ambiguity of U1's random forest passes P5 in the 4 seeds
(p = 0.008 / 0.014 / 0.017 / 0.015) and on accepting the 50 % the error stays at 7.6-9.2 pp. It is the first time that a signal
ranks regions within the specimen in a stable way across seeds. Caveats: it appeared while looking, after many tests,
on the same 12 regions; the seeds do not substitute for new data.

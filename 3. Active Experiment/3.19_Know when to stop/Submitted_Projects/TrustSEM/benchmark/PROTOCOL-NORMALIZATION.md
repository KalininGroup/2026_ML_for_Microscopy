# Written protocol (preregistration): does the rank normalization make B hardly look at the image? (16 Dec ~14:45, BEFORE running)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers, rules and verdicts are unchanged.

**One single change (N1):** remove `_rango01` from the 14 features. `normalize` (percentiles 1-99 per image) is kept, as are the
random forest, sampling, seed 12345, threshold 0.5, view `bse_low`, no extra data. Internal bench only, one run.

**Baseline B (already measured):** MAE 13.96 · dispersion = mean over the 6 groups of std(prediction)/std(truth) ≈ 0.2 ·
mean within-group correlation ≈ 0.26.

**Criteria**
- The suspicion is **supported** if the dispersion reaches >= 0.5 without the mean correlation dropping.
- It is **refuted** if the dispersion stays < 0.3 (it keeps answering almost the same).
- Between 0.3 and 0.5: inconclusive.
- **Useful improvement** (separately): MAE <= 12.96 without worsening any specimen by more than 2 pp.

Limits: MiMo's first attempt without rank (17.8) also changed the estimator, so it does not serve as a precedent.
The held-out evaluation has already been seen: this is exploratory and the delivered method remains B unless explicitly decided otherwise.

## Result (16 Dec ~14:50)
N1: MAE **19.06** (B: 13.96) · dispersion **1.14** (B: 0.20) · mean correlation **-0.08** (B: +0.25).
Per specimen: AsCast 23.06 · Q980_0h 26.48 · Q980_9h 7.64.
According to the criteria: **inconclusive** (the dispersion rises but the correlation drops). **There is no useful improvement.**
Measured: the rank is what flattens the predictions. Without it they move, but often in the opposite direction to the truth
(AsCast: correlation -0.73 and -0.52). Inferred: the brightness it lets through is not equivalent to amount of carbide.
Reproduce: `python benchmark/diagnostic_norm.py claude_code_r2_R2-1 claude_code_n1`

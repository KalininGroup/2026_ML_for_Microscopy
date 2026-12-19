# Written protocol (preregistration): is B's risk useful for knowing when to stop? (16 Dec ~14:00, BEFORE computing)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers, rules and verdicts are unchanged.

Data: only the rows of the **internal** bench already generated (B `bse_low`, the run that gives 13.96; and B `bse_high`, 13.20).
Nothing is trained and the held-out evaluation is not used to decide. Risk = ambiguity of the random forest, as it is.

Already seen before (it is not blind): on the internal bench, as a gate for buying the expensive view, Spearman +0.30 and 13.24 vs 13.52
at random (it was not adopted). On the held-out evaluation, a posteriori, Spearman risk-error 0.64 over 12 regions.

## Tests
A "group" is (training specimen, test specimen): 6 groups of 4 regions.
- **P1, per region:** Spearman(risk, error) within each group. Passes if the mean is >= 0.4 and it is positive in >= 4 of 6.
- **P2, abstaining:** in each training specimen (8 test regions), accept those of lowest risk with coverage 50 %
  (and 75 % as information). Compare with accepting the same amount at random (20000 draws). Passes if the error of the
  accepted ones is >= 2 pp lower than the mean chance and p <= 0.10.
- **P3, per specimen:** in each training run, is the test specimen with the highest mean risk the one with the highest mean error?
- **P4, requesting another view:** Spearman(risk, error_baja - error_alta) within each group. Passes like P1.

## Decision rule
- "Abstaining by risk" is adopted only if **P2 passes**.
- If P2 passes but P1 does not: the risk distinguishes **specimens**, not regions, and it will be stated so.
- If P2 fails: the policy is not changed; it is noted and the next step is another risk signal.
- effective n = 3 specimens. None of this can be confirmed on new data: it is exploratory.

## Added after P1-P4 (written before looking at these two things)
P2 passed only with `bse_high`. It is checked (a) which specimens end up accepted, and (b) ONCE, descriptive, on the held-out
rows already saved: the same rule unchanged (B `bse_high`, accept the 50 % and the 75 % of lowest risk among the 12).
(b) confirms nothing: the held-out evaluation had already been seen and nothing is adjusted with it.

## Results (16 Dec ~14:15). Reproduce: `python benchmark/diagnostic_risk.py`
- `bse_low`: P1 mean +0.03 (3/6); P2 50 % 12.37 vs chance 13.96 (p=0.23). **Does not pass.**
- `bse_high`: P1 mean +0.37 (3/6), does not pass; **P2 passes**: 50 % 8.16 vs 13.20 (p=0.002), 75 % 10.18 (p=0.006); P3 3/3.
- P4 mean +0.10: the cheap risk does not say when it is worth requesting the expensive one.
- (a) In 2 of 3 training runs it accepts only Q980_0h: it distinguishes above all **specimens** (the easy one), not regions.
- (b) Held-out evaluation, descriptive: accepting 6/12 -> 5.67 pp (constant on those same regions: 9.45); 9/12 -> 10.33; all 11.13.
  It accepts 4 from Q980_0h and 2 from AsCast. Only 3/6 within 5 pp.
- Caveats: the p assumes independent regions and they are not (optimistic); two views were tested; a single seed;
  it costs the expensive view (25x); effective n = 3.

## Seeds (criterion written before seeing the results)
B `bse_high` internal with SEED=1, 2 and 3. The signal **holds** only if P2 at 50 % passes (>= 2 pp and p <= 0.10) in all three.
They are robustness repetitions, not candidate selection (they are added to the already declared runs of claude_code_r2).

## P5, proposed by MiMo (written before running it): does it detect bad measurements or only the specimen?
Same as P2 at 50 %, but the random reference permutes the risk ONLY among the 4 regions of the same test specimen.
Passes (there is signal within the specimen) if p <= 0.10. If it does not pass: the effect of P2 is identifying the easy specimen.

**P5 result:** `bse_high` accepted ones 8.16 vs permuted within the specimen 9.20 (p=0.25) -> **does not pass**. Of the improvement from
13.2 to 8.2, about 4 pp come from choosing the easy specimen and 1 pp (not distinguishable from chance) from choosing regions.

**Seeds 1-3 (`bse_high`):** P2 at 50 % passes in all three (8.29 / 8.12 / 8.13 vs chance 13.45 / 13.12 / 13.18; p <= 0.002):
the signal **holds**. P5 does not pass in any (p = 0.16 / 0.25 / 0.27): it is still identification of the easy specimen.

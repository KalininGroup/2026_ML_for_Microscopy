# Criterion for a prospective comparison

The original heater study compared extra wait against a setup-calibrated fixed gap and the fastest qualifying adaptive rule. Its conclusion stands. A repeat-cost analysis is an additional decision aid, chosen after seeing the summaries. No new observations are involved.

## Commit before the next comparison

1. **Define a usable repeat.** Agree with the operator on the position or image criterion, validation method, uncertainty rule, meaningful time margin and acceptable frequency of early or missing launches. The model used 1 nm peak Euclidean disagreement across matched raster exposures. It measured no physical image failure. Its only empirical overrun was about 3.6 pm above that nominal boundary. A lab needs a resolution and uncertainty check before treating this as a rejection.
2. **Fix the comparison.** Use the empirical maximum of the same four corrected temperatures and the current four-corner bound on a shared schedule. Include HF for decomposition. A separate candidate inserts one whole second after the empirical trigger. Do not choose among the candidates on the new test. Use a separate setup set, then independent paired heating histories. Establish thermal equivalence before comparing physical crossover sessions. Randomize the order where one instrument must run both policies. Cluster repeats on the same assembly.
3. **Price all the work.** Charge every original history, already elapsed tail, baseline reading, wait, 256 s scan, failure, verification, replacement, repeated history and extra calibration. Match sensors, measurement budgets and the validation cost. A common cost cancels from the paired time difference but stays in the throughput denominator. If the empirical rule has greater setup cost A seconds, amortize A over the predeclared number of usable jobs. A 3,600 s extra setup, for example, needs at least 372 jobs to repay itself at a 9.703 s saving. The 512 simulated setup cases give no estimate of a physical calibration bill.
4. **Require reliability and a consequential time gain.** For a declared pair and price, require the empirical rule to meet the precommitted early-or-missing risk ceiling and a one-sided lower bound on its time saving to exceed the declared practical margin. A 1% ceiling and a 10 s margin parallel the heater comparison but remain illustrative. At a strict 1% ceiling, zero violations in 299 independent examples would clear a one-sided 95% binomial limit for a fixed rule. This is a minimum count to clear that one gate under zero failures, not the size needed for power. A single admissible winner must pass both criteria. If selecting from multiple clocks, reserve fresh evaluation or adjust the family of claims.

## Estimands

For policy j and episode i, let H be the duration of the preceding history, W the extra wait and F an early or missing first attempt. Every saved launch completed and all threshold-crossing classifications agree with `oracle.csv`. A future missing launch needs a prespecified failure charge. Two natural laboratory objectives are different.

**Discard, no replacement.** Divide 3,600 times the number of first attempts meeting tolerance by the total occupied seconds, including failed scans. With mean durations T and first-attempt loss probabilities p, empirical maximum beats HF if

    p_emp − p_HF < (1 − p_HF)(T_HF − T_emp) / T_HF.

**Complete the requested job.** If every failure is observed and the next repeat is certain to succeed, extra cost is K = 256 + C, where C is the entire further cooldown. For a rejection fraction r, conditional retry failure probability u and per-retry overhead L, an illustrative expected added cost per premature first launch is

    K = r (256 + C + L) / (1 − u).

This geometric model assumes the same conditional probability and cost for successive reattempts. No data establish those probabilities, and a hot rejected cycle can change every later state. In a real test, meter the full realized sequence of retries. If the lab caps attempts, count the terminal refusal and use the actual accepted-job count in throughput. With a common constant penalty, empirical maximum's paired net time advantage in seconds is

    Xᵢ = W_HF,ᵢ − W_emp,ᵢ − K(F_emp,ᵢ − F_HF,ᵢ).

Its population break-even excess rejection probability is E[W_HF − W_emp] / K. At fixed observed waiting times, raising C can make the reliability tradeoff dominate. Treat the table in README.md as sensitivity to the price and observed incidence. One discordant violation out of 768 leaves substantial uncertainty.

## An assumption-sensitive lower check

For a fixed common charge and independent identically distributed paired episodes, suppose X ≥ −B with known B. A simple finite-sample one-sided lower bound at tail probability α is

    L = α^(1/n) × geometric_mean(B + Xᵢ) − B.

Indeed E[∏(B + Xᵢ)] = (B + E[X])ⁿ, and Markov's inequality applies to the nonnegative product. If any factor is zero take L = −B. The code uses logs for numerical stability. This elementary check trades power for bounded-support validity. It is not an optimal inference procedure. It is unsuitable for dependent scans or unbounded rework time.

For waits restricted to 0…1,800 s with the fixed-price loss above, B = 1,800 + K works without monotone safety. If every launch is complete and a common time threshold separates unsafe from safe restarts, then an empirical-only failure forces the empirical rule to have started earlier. In that case B = max(1,800, K) also suffices. This second assumption must apply to the target population. Observing monotonicity in 768 saved simulations cannot establish it in a laboratory. Neither bound dominates numerically for every K. Choose the intended calculation in advance.

At C = 414 s the paired mean is 9.703 s. Applying the two formulas at α = .05 gives −0.094 s and +2.443 s, respectively. This illustrates the dependence of even a positive time claim on structural assumptions. The stricter 10 s margin clears neither check. The retrospective comparison and multiple prices mean these figures do not supply a confirmatory 95% statement for a selected policy. The previously reported bootstrap interval of 10.516–10.635 s concerns **wait alone** and omits all rework.

## Why the empirical trigger deserves a fair test

The setup summaries permit an exact order-statistic check under an explicit distribution assumption. For one fixed empirical rule, let Z be the minimum trigger signal over all strictly unsafe ticks in one independent setup history, taking +∞ if none exist. The trained cutoff equals the representable number immediately below the smallest of the 512 saved Z values. If the next history triggers unsafely, its own Z is strictly smaller. Under exchangeability, this has marginal probability at most 1/513, or **0.195%**, averaged over calibration and the new case. Ties are conservative.

If the 512 scores and each future score are iid, the probability over calibration of a conditional unsafe-trigger rate above ε is at most (1−ε)⁵¹². A single prespecified trigger thus has a 95% calibration-content upper bound of **0.5834%**. A Bonferroni check over both temperature rules gives **0.7179%** per rule at 95% simultaneous coverage. These calculations concern early triggers only. They exclude never launching, model and sensor changes, and arbitrary selection of a new threshold. The corresponding dual statement applies to a setup maximum for a fixed wait. Calibration-content control, a marginal guarantee, and a held-panel binomial upper bound answer different questions. None represents validation on an actual AFM.

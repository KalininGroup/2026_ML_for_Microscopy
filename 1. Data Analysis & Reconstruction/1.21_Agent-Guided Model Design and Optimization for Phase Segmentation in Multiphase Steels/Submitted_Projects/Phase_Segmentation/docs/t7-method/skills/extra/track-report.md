---
ai: claude-code
date: 2026-12-17
status: draft
---
# Write the finish summary
Role: main. Use when: you are about to call `finish`; this is what goes into `summary`.

The summary states the track's claims. Every claim gets a label, and every number comes from the record: `show_state` and the results `run_experiment` returned.

1. **Numbers from the record only.** Each number names its run and its key, for example "run 3, delta +0.004, noise band 0.002". If the record does not hold a number, do not write it.
2. **One claim per run, plus one for the final configuration.** Label each:
   - **supported:** the verdict was `confirmed` and no other logged score speaks against the mechanism;
   - **partial:** `confirmed`, but at a size far from `expected_size`, or another logged score moved against the mechanism;
   - **not supported:** `refuted` (evidence against) or `inconclusive` (no evidence either way);
   - **untested:** the run failed.
   Do not round `partial` up. `inconclusive` is not a trend.
3. **Supported is not kept.** Give the keep decision separately from the label.
4. **Label the seed.** Every run used one seed; the noise band comes from the baseline's seeds. A gain beyond the band on one seed is still one seed.
5. **Keep the failed runs,** each with its cause: ours, outside, or unknown.
6. **The final configuration.** The best kept run, what it changed against the baseline, and its difference to the baseline mean. Validation scores only.
7. **Found and believed, apart.** What the numbers show goes into the claims. Why you think it happened goes into a separate list, each item marked as a guess.
8. **Unused runs.** If you finish with runs left, say why.

Format: one line per run (run, change, `metric`, delta, verdict, decision, sources), then the labelled claims, then the open questions.

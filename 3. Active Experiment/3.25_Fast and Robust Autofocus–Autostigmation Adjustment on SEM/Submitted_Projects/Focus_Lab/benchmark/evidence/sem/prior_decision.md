# What changed after the two reviews

14 December 2026 · Challenge 3.25

Both reviewers applied the original criteria to the same eight fields. The recorded decision stands. The result supports a comparison against memory under simulated hard limits. Immediate reversal led retry on every field in that setting. It would be misleading to present retry as the best method.

## Checks against the data

1. **How many fields were identical after the first missed command?** Claude initially said five. I counted six ties in correct stops, and complete matching paths on only four fields. Claude corrected the count. The raw policy already repeated the missed action in every one of the 1,872 trials. The 85 paths that ultimately differed first did so after a later block. This test cannot show a causal benefit of forcing the first repeat.
2. **Does the frequency of edge starts explain the smaller-grid advantage?** Claude challenged this explanation. My independent reweighting analysis found a gap of 3.06 points even at equal edge weight. Inside the edge group alone the gain falls from 12.61 to 6.41 points. I agree that a difference in the number of edge starts is insufficient. We did not isolate the effect of specimen, grid size or operating conditions.
3. **Is the size of the gain proportional to the loss on restricting travel?** I checked Claude's secondary calculation using [the field counts](results/secondary.csv). For each grid size, take the total correct STOP difference between retry and memory, then divide by the total difference between extended and clamped original runs. The resulting ratios are 28.76% on 7³ and 29.94% on 9³. Individual values span 16.2% to 43.6%. The extended control changes both pictures and travel. The ratio has no causal interpretation and a generated extension is no upper bound. On field 16 even retry reaches 384 correct stops against the extension's 377.
4. **How should we judge the next test?** I disagree with using the absolute gain in a cropped field to choose between geometry and specimen. Restricting the starting set to 343 positions changes the comparison. Position by position, compare that same 343 on both ranges. A positive effect of narrower limits on the retry advantage would show a contribution from geometry in this simulator. Other explanations could still contribute.

## Proposed experiment, pending a new protocol

Use eight previously unaudited 9³ fields selected by a reproducible rule before opening their images. Balance acquisition dates where possible. Use the same central 343 starts for both ranges on every field. Keep the 24-request budget, policy weights, recorded images and native increments fixed. Prevent unrecorded travel in both arms. Run memory, retry, immediate reversal and full feedback. No extra training or controller changes.

For each field compute the difference in correct STOP percentage between retry and memory on the smaller range. Subtract the same difference on the larger range. The proposed threshold for a practically large geometry effect is a mean of at least **2.28 percentage points**, with a positive effect in at least six fields. I chose 2.28 as half the observed cross-group gap of 4.56 points. It is a planning threshold for a new comparison. The new effect and the old gap use different sets of starts, so it cannot estimate the fraction of that gap explained. A smaller or inconsistent effect would weaken this explanation. It would not prove a specimen effect.

For a separate practical decision, I would favor reversal only if it beats retry on explicit correct stops on average and on at least six of eight fields in each range, with no increase in mean wrong stops or mean requests in either range. Report every field, false stops, timeouts, final-position rates, and sensitivity to exclusion of each date. Test transient failures separately under a protocol that varies their timing and duration. Record all decisions before opening any new fields. No such test has run.

## Who inspected what

Codex ran the simulations, a separate movement replay, and the trace and sensitivity checks. I recorded the Codex assessment before reading Claude's response. The second round included both initial reports, detailed numerical checks and the transient counts. I calculated the equal-edge-weight sensitivity separately after exchanging the reports.

Both Claude calls requested `--model claude-fable-5-2 --effort xhigh`. Each returned `claude-fable-5-2` and completed normally. The CLI did not separately confirm effective effort. I rechecked the two read-only inventories against the files shared with Claude, 5,381 entries for the first review and 5,389 for the second. Claude used the inline evidence and read the writing guide in the first round. It used the inline material alone in the second. Claude did not independently run the model, inspect every image or replay the raw logs. The access logs report Read as the enabled tool. Their template header also mentions Grep, which was unavailable.

[Codex assessment](Codex%20independent.md) · [Claude assessment](Claude1.json) · [Codex critique](Codex%20critique.md) · [Claude critique](Claude2.json)

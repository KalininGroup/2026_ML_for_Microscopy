---
ai: claude-code
date: 2026-12-17
status: draft
---
# Where in the fields did the change act?
Role: main. Use when: you call `inspect_errors` on a finished run and need to know whether the change moved the worst fields or the average.

The table lists every validation field, worst first: its score, `true_frac` and `pred_frac`. Write what you see before you explain it.

1. **Concentrated or spread.** Add up each field's shortfall, 1 minus its score. What share comes from the worst three fields? Over half: concentrated, and the average moves with those few. Well under half: spread, and a change must lift many fields to show.
2. **Sort each field into one kind** from the two fraction columns:
   - low score, fraction about right: the amount is right, the placement is wrong;
   - low score, fraction too high;
   - low score, fraction too low;
   - score fine.
   Set what "low" and "about right" mean once, from the reference run, and keep that for every run. Count the fields per kind.
3. **Fix the worst set before you compare.** Take the ids of the worst fields in the reference run. In the new run, compare the mean score of those same ids with the mean of all other fields. Worst set up, rest flat: the change reached the hard fields. Rest up, worst set flat: a lift of the average that left the hard fields alone. Mixed: say so.
4. **Fields that changed kind.** Compare the counts per kind between the two runs. A field that moved to another kind tells you more than one that only shifted its score.
5. **First thing wrong.** For each worst field, write the first thing its numbers show, for example "predicts half the true amount". Observations, not causes. Group fields only when their observations match.
6. **First run.** If the reference is the baseline mean, it has no per-field table. Do steps 1, 2 and 5 on this run alone and say the comparison is missing.
7. **One lever.** If this leads to a plan, aim one change at one kind or one set of fields, and name that target in `hypothesis`.

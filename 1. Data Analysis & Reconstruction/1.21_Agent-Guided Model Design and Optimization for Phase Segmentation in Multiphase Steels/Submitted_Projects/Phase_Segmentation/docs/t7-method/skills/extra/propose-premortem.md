---
ai: claude-code
date: 2026-12-17
status: draft
---
# Plan the next run: assume it failed
Role: main. Use when: before each run_experiment call, once you have a draft card; to find its weak point before the run is spent.

Draft the card, then run this pre-mortem in your thinking and change the card where it finds a weak point. If no weak point survives a fair look, submit. Do not invent one.

1. **Draft.** The card you would submit now: `changes`, `hypothesis`, `metric`, `direction`, `expected_size`, `falsified_if`.
2. **It failed.** Imagine the run is over and the verdict is inconclusive. Write the likeliest reason in the past tense. Do the same for refuted, and for a run that ended without a result.
3. **What was missed.** For each reason, ask what you could have seen before the run:
   - a number in show_state or inspect_errors that already pointed this way;
   - another explanation that predicts the same result as yours, so the run cannot tell them apart;
   - an earlier refuted or failed run whose cause your change shares;
   - a predicted size that was never above the noise band of `metric`;
   - a second change that hides which one acted.
4. **Fix or accept.** If a reason lies in the plan, change the plan and redraft, once. If it lies outside your control, accept it and make sure `falsified_if` names the result that would show it happened.
5. **Confirmed is not kept.** Also imagine the verdict is confirmed but the run is not kept. If that is the likeliest good outcome, say in `hypothesis` that the run is meant to teach, and check that it teaches more than a run aimed at a kept gain. On the last run, aim for the kept gain.
6. **After the result.** Compare it with the reasons you wrote in step 2. If one of them came true, the next draft starts by removing that cause.

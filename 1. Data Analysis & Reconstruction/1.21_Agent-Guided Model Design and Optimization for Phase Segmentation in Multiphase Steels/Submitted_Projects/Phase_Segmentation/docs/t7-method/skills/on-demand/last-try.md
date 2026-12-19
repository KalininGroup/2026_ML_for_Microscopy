---
ai: claude-code
date: 2026-12-17
status: draft
---
# The last run
Role: main. Use when: the state says `Training runs left: 1`, or a run result says `runs_left: 1`.

Nothing can act on what this run teaches. Learning has no value now. A keep still has value, so use the run unless no change has a fair chance of being kept. Choose the change with the best chance of being kept under the keep rule in the briefing.

1. **Start from what ran.** Look for logged results that point at a gain: a run that was `confirmed` but reverted because the gain was too small, a score that moved the right way beyond the noise band, a kept change whose mechanism suggests a next step. Each candidate needs a logged number behind it.
2. **Weigh the chance of a keep, not the size of the hope.** The change must clear every part of the keep rule. A change that may raise the score the rule asks for but risks the score it guards is a poor last run.
3. **Avoid a failed run.** Prefer a configuration close to ones that ran without errors. Do not share the cause of an earlier failure.
4. **Combine only what ran.** Two changes that each helped may go together if `hypothesis` says why they belong together and why they should not cancel.
5. **No room to separate explanations.** If two are still open, pick the change expected to be kept under both.
6. **Stay honest on the card.** Give `expected_size` as you believe it, not as large as the keep rule needs. Fill `falsified_if` as usual.
7. **Spend literature calls** only if an answer could change which change you pick.
8. **If nothing in the record points anywhere,** pick the change with the clearest mechanism and the lowest risk of failing to run, and say in `own_reasoning` that the expectation rests on reasoning, not on the record.

---
ai: claude-code
date: 2026-12-17
status: draft
---
# Is the result a real gain?
Role: main. Use when: `run_experiment` returns status `ok` and the headline score went up, before you call the run a gain or build on it.

The headline compares one score with the reference, and code makes the keep decision. This text is about a different question: what you may claim and build on.

1. **Fix the guard checks once.** At the start of the track, write which checks can block calling a run a gain, and keep that list. Checks chosen after a result tend to be the ones that agree with it. Useful guards: the fraction error, each group in `signed_fraction_error_pp_by_true_fraction`, the worst fields, and the other scores in `vs_reference`.
2. **Headline up, guard down: a conflict, not a gain.** If the headline score rose and a guard got worse, write "conflict", name the guard and give both numbers. This holds even when the run was kept.
3. **How much worse counts.** A score with a noise band in the state must move beyond it. A group or a field has no band: count it only when it moved clearly and in the same direction across several fields.
4. **Read the slices.** Call `inspect_errors` on the run. A higher average with lower scores on fields that were already weak is a conflict too. Write how many fields went up and how many went down.
5. **Small slices are hints.** A group of a few fields can swing with one field. Use it to choose the next question, not as a result.
6. **Quote what the noise allows.** A difference inside the band is zero for every claim. Give no more digits than the band supports.
7. **The best of close runs is a little high.** When several runs sit near each other, the top one likely had some luck. Expect it to drop if run again, and do not rest the next plan on its margin alone.

Before you plan the next run, state the outcome in one line: "gain", "conflict: <guard>" or "no change", each with its numbers.

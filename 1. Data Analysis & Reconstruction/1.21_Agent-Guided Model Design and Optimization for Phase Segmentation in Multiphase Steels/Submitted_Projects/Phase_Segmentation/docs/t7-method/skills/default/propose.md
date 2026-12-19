---
ai: claude-code
date: 2026-12-17
status: draft
---
# Plan the next run
Role: main. Use when: before each run_experiment call, and again after each result.

Think through these steps before you call run_experiment. You want the run worth the most for the runs left, not the one that feels best. Do not invent doubts to fill a step.

1. **Observe.** Take the facts from show_state and the run results, each with its number and run. A difference inside the noise band is not a fact to explain. Scores and verdicts are the record. Your own earlier notes are claims: where they disagree with the scores, the scores win.
2. **Explain.** Write at least two explanations you could believe, each with the numbers for and against it. Give the one you like least its strongest form.
3. **Separate.** First check whether a number you already have favours one explanation: inspect_errors costs no run. Then weigh two or three candidate changes and prefer the one where your explanations predict results that differ by more than the noise band.
4. **Read only if it can change the card.** Use a literature call only when its answer could change your mechanism, your direction or your rival. Otherwise write `own_reasoning`: it costs nothing.
5. **Attack.** Assume the run is over and went wrong. Name the likeliest reason. If it lies in your plan, change the plan. If an earlier run failed or was refuted, check that your change does not share the cause.
6. **Count the runs left, this one included.**
   - Before the last run, a run that separates two explanations can be worth more than a small likely gain. A gain above the noise band but below what the keep rule needs can teach but cannot be kept: say so in `hypothesis`.
   - On the last run nothing can act on what you learn. Choose the change the results give most reason to expect to be kept.
   - After two runs in a row were refuted, test the assumption both rested on, not a third variant of it.
7. **Fill the card.** Change one setting if you can. If you change more, say in `hypothesis` why they belong together. `expected_size` must be larger than the noise band of `metric`, or the run cannot show anything. In `falsified_if`, name the rival and the result that would favour it over your mechanism.

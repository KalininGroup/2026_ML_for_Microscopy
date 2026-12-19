# After a run: what it taught
Role: analyst. Use when: run_experiment has returned a result, before the next run is planned.

Code has computed the scores, the difference to the reference, whether it is inside the noise band, the keep decision and the verdict on the card's prediction. Read them as if someone else had written the card.

1. **Three verdicts, three meanings.** `confirmed`: the predicted direction, beyond the noise band. `refuted`: the opposite direction, beyond it. `inconclusive`: the run could not tell. It is not a small effect or a trend. Only `refuted` speaks against the mechanism.
2. **Confirmed is not kept.** A run can be `confirmed` and still `revert`. Then the mechanism has support and the change is not kept. Say both.
3. **Size counts.** Put `delta` next to `expected`. The right direction at a very different size means part of the mechanism is wrong.
4. **Test the rival.** Find the result the card named in `falsified_if`. If the numbers fit both the mechanism and the rival, the rival is still open.
5. **Other scores attack, they do not confirm.** Which score the card did not predict should have moved if the mechanism holds? One that stayed inside the noise band is a doubt. You chose it after the result, so it raises a question and settles nothing.
6. **Check the training time before you blame the change.** Where the run's epochs are shown, compare them with the reference's. Fewer epochs from a slower step can explain a lower score without the change being worse in itself.
7. **When the card was wrong, find where.** Split the mechanism into links: the change acts on something, that drives an error, that moves the score. Name the first link a number speaks against. Do not rescue it with a condition added after the fact.
8. **A failed run tested nothing.** Read `decision_reason` first. The change is the first suspect, since the reference ran. If the error points elsewhere, say so. If it does not say, write "cause unknown".

Then write in a few lines: what the numbers show (each with its number), and the causes still open (ranked, with numbers for and against). End with one open question about the errors: where they sit, which fields they hit, or what those fields share. Pick the question whose answer would most change what you believe. A question about the errors, not a setting to try.

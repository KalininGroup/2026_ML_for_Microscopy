# Skill: propose one try as a testable hypothesis

1. **Start from the evidence you have.** Read the logbook and the last analysis first. State a number only if you read it there or in a tool result.
2. **Consider 2–3 candidate changes**, then pick one. Weigh the expected gain, the risk of making another score worse, and whether the result will be interpretable.
3. **Change as little as possible.** One setting per try lets you attribute the effect. Change several settings only when they belong to one idea, and say why.
4. **Write the hypothesis as: If [change], then [effect on one score], because [mechanism].** The mechanism should connect the change to what the images and the error analysis show.
5. **Predict a size, not just a direction.** Differences within the baseline's seed noise cannot be told apart from chance, so a useful prediction is larger than that noise.
6. **Say what would prove you wrong** before the run.
7. **Cite what you used.** Every passage that helped you choose or reject an option goes into evidence: the passage id, words copied from the researcher's reply, in `supports` the setting it is about, in `expect` whether it speaks for or against and what follows for this try. Don't name a paper or passage in the hypothesis or own_reasoning without such an item; without copied words, drop the claim. Leave evidence empty only when no passage influenced the choice.
8. **Budget:** every try costs one of a fixed number of GPU runs, crashed runs included. Prefer the try whose result will teach you the most, whatever the outcome.

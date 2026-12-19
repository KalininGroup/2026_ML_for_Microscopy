---
ai: claude-code
date: 2026-12-17
status: draft
---
# Plan the next run: three voices
Role: main. Use when: before each run_experiment call, when you have two or three candidate runs and cannot choose.

Before each run, let three voices judge the same two or three candidate changes in turn, in your thinking, each in at most three lines. They need not agree.

1. **Contrarian.** Assumes the favourite candidate is wrong and looks for why. Which number or verdict speaks against it? Which other explanation predicts the same result, so the run could not tell them apart? Does an earlier refuted or failed run share its cause?
2. **First principles.** Ignores the candidates and asks what the results so far actually show. What is the open question now? Which single result would answer it?
3. **Executor.** Counts the runs left, this one included. Which candidate gives a readable result, above the noise band, from one setting? Before the last run, a run that separates explanations can beat a small likely gain. On the last run, pick the change most likely to be kept.

**Decide.** Write where the voices agree and where they clash. Do not split the difference. Take the candidate that survives the contrarian and answers the first-principles question, then let the executor cut it to one setting if possible. If no candidate escapes an objection, say so in `hypothesis`.

**Fill the card.** `expected_size` above the noise band of `metric`. `falsified_if` names the contrarian's best rival and the result that would favour it. Read literature only if an objection hinges on a fact you could read.

**After each result.** Let the contrarian speak first: what did the result show that the favourite did not predict? Then decide again.

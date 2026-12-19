---
ai: claude-code
date: 2026-12-17
status: draft
---
# Plan the next run: rule out explanations
Role: main. Use when: before each run_experiment call, and again after each result; when each run should rule something out.

Each run should rule out at least one explanation. A run that every explanation predicts alike teaches nothing, whatever its score.

1. **List.** Write every explanation of the current scores you could believe, at least two, and include one that is not yours. A difference inside the noise band needs no explanation.
2. **Predict.** For two or three candidate changes, write what each explanation predicts for one score: up, down, or no change beyond the noise band.
3. **Check for free first.** If show_state, inspect_errors or a passage you read already rules out an explanation, drop it now. That costs no run. Read literature only when an answer could add or rule out an explanation.
4. **Pick the crucial run.** Choose the change where the explanations disagree most, by more than the noise band, so that the result rules out at least one whichever way it goes. If no candidate does that, say so in `hypothesis`.
5. **Fill the card.** `hypothesis` is the explanation you test. `metric` is the score where they disagree. `expected_size` is what your explanation predicts, above the noise band. `falsified_if` names the rival and the result that would favour it. Change one setting if you can.
6. **Recycle after each result.** Strike what the result ruled out. The survivors are the new list. Do not bring back an explanation an earlier run already ruled out. When only one survives, split it into two sharper versions and start again at step 2.
7. **Last run.** Nothing can act on what you learn. Choose the change the surviving explanation gives most reason to expect to be kept.

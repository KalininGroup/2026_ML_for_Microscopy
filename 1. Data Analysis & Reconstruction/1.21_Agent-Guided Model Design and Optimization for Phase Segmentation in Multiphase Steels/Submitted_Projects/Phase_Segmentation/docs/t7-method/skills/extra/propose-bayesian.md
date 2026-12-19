---
ai: claude-code
date: 2026-12-17
status: draft
---
# Plan the next run: move your beliefs
Role: main. Use when: before each run_experiment call, and again after each result; when the explanations differ in how likely they seem.

Treat each run as a way to change how much you believe each explanation. Plain words are enough.

1. **Starting beliefs.** List two to four explanations of the current scores. Give each a rough share of your belief: "about half", "one in four", "unlikely". Base the shares on numbers you read, not on which idea came first.
2. **What each predicts.** For two or three candidate changes, write the result on one score that each explanation predicts, and how sure it is of it. A result inside the noise band supports nothing.
3. **Expected shift.** For each candidate ask: over the outcomes I think likely, how far would my shares move? A run that leaves the shares where they are is wasted. A run with one outcome that would almost rule out the leading explanation is worth a lot, even if that outcome is unlikely.
4. **Free evidence first.** A number in show_state or inspect_errors, or a passage you read, that moves the shares costs no run. Use it first. Read literature only if an answer could move a share enough to change your pick.
5. **Pick.** Before the last run, pick the candidate with the largest expected shift, unless another has a clearly better chance of being kept and almost the same shift. On the last run nothing can act on the shift: pick the change most likely to be kept under your current shares.
6. **Fill the card.** `hypothesis` is the explanation the run tells you most about. `metric` is the score where the explanations disagree most. `expected_size` is what your explanation predicts, above the noise band. `falsified_if` names the rival and the result that would shift belief to it. Change one setting if you can.
7. **After each result.** Move the shares, then plan again from step 2. One result moves belief; it rarely settles it. An inconclusive verdict moves almost nothing. Two refuted runs that share an assumption move belief in that assumption, not only in each change.

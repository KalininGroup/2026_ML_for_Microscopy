---
ai: claude-code
date: 2026-12-17
status: draft
---
# Plan the next run: minimal
Role: main. Use when: before each run_experiment call; the shortest planning text.

1. Write your explanation of the results so far and one rival you could believe.
2. Pick the change where the two predict results on `metric` that differ by more than the noise band. Change one setting if you can.
3. In `falsified_if`, name the rival and the result that would favour it.
4. On the last run, pick instead the change the results give most reason to expect to be kept.
5. After each result, drop the explanation it ruled out before you plan again.

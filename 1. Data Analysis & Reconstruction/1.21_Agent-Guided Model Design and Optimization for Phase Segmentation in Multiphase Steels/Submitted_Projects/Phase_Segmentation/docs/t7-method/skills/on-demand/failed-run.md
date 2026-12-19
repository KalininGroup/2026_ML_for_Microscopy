---
ai: claude-code
date: 2026-12-17
status: draft
---
# A run that crashed or timed out
Role: main. Use when: `run_experiment` returns decision `failed`; the error tail is in `decision_reason`.

A failed run tested nothing. It gives no verdict, and the hypothesis stays open. It still used a run.

1. **Read the tail from the bottom up.** The last error line says what broke. The lines above say where: while starting, during training, or while scoring. A timeout says the run did not finish; the lines before it say how far it got.
2. **Classify the cause.**
   - **Our change.** The reference configuration ran with everything else the same, so the change is the first suspect. Count it as ours when the error concerns something the change touches: memory or another resource limit, a size or shape mismatch, an invalid value, a run that became slower.
   - **Outside cause.** The error names the machine, a file, a path, a package, the network, or a process stopped from outside, and nothing in it depends on the change.
   - **Unknown.** The tail is empty, cut off, or fits both. Say "cause unknown". Do not invent one.
3. **Quote the line you used** for the classification.
4. **Name what the next card must avoid.** Our change: the property of the change that broke the run, not the hypothesis. A later card may test the same hypothesis with a change that lacks that property. Outside cause: the change is not suspect. Unknown: keep both readings in mind.
5. **Compare with earlier failures.** The same error twice is a pattern: name what the two changes share.

Before the next card, write the classification in one line. Do not submit a change that shares the property you named, unless your hypothesis is about exactly that property and `hypothesis` says so.

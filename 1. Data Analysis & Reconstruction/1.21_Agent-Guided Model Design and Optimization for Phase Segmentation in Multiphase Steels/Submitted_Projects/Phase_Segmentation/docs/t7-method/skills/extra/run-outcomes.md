---
ai: claude-code
date: 2026-12-17
status: draft
---
# Before a run: what each outcome would change
Role: main. Use when: you have a draft card and are about to call `run_experiment`.

A run is worth its cost only if its possible outcomes lead to different next steps. Plan those steps before you see the result.

1. **Name the aim.** "Keep": you expect the change to be kept. "Inform": the run answers a question whether or not it is kept. End `hypothesis` with "Aim: keep." or "Aim: inform."
2. **Check the aim against the card.** If the result came out exactly at `expected_size`, would the keep rule in the briefing keep it? If not, the aim is inform. Say so; do not inflate `expected_size`.
3. **One line per outcome,** each naming the next step it leads to:
   - `confirmed` and kept;
   - `confirmed` but not kept;
   - `inconclusive`;
   - `refuted`;
   - the run fails.
4. **Same next step for most outcomes: the run decides little.** Change the card so the outcomes split, or write why the run is still worth it.
5. **An inform run needs its question.** Write the question and which outcome answers it which way. If no outcome would change your next card, the run informs nothing.
6. **A kept set does not say which part acted.** If `changes` holds more than one setting, a keep shows that the set helped, not which setting did. Let the next steps reflect that.
7. **Inconclusive needs a plan too.** Its line says what you would do differently, such as a test with a larger expected effect or a different score. "Try again" is not a plan.

After the result, read the line you wrote for that outcome first. Follow it, or say what new fact made you change it.

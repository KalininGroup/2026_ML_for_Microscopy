---
ai: claude-code
date: 2026-12-17
status: draft
---
# Two runs in a row did not work
Role: main. Use when: the last two runs with a verdict both say `refuted` or `inconclusive`, and more than one training run is left.

Two runs that went wrong the same way usually share an assumption. A third variant shares it too. Find it, then test it or drop it.

1. **List what both cards shared.** The `metric`, the `direction`, the first link of the mechanism in `hypothesis`, the kind of change, and where the idea came from. One of these is the suspect.
2. **Read the two verdicts.** Two `refuted`: the shared mechanism pushes the other way, or acts on something else. Two `inconclusive`: the changes did not move the metric beyond the noise band; the lever is weak, the metric cannot show it, or the predicted size was too large. One of each: treat it as `inconclusive`. Failed runs tested nothing and do not count.
3. **Look before you spend.** Check whether a logged number already speaks against the suspect. That costs no run.
4. **Choose one way out.**
   - Test the assumption itself, with a change whose result differs depending on whether it holds.
   - Ask a different question: another score or another error in the record that both cards ignored.
   - Turn it round: what does the opposite assumption predict, and does a logged number fit it?
5. **Not a third variant.** No other value of the same setting, and not the same mechanism through another setting. Name the assumption you drop or test in `hypothesis`.
6. **Write the way back.** In `falsified_if`, name the result that would show the old line was right after all.

If only one run is left, follow the last-run rule instead.

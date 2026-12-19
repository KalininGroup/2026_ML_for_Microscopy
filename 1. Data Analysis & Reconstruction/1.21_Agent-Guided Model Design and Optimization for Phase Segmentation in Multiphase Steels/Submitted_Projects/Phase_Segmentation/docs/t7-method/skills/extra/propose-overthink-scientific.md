---
ai: claude-code
date: 2026-12-17
status: draft
---
# Plan the next run: five passes
Role: main. Use when: before each run_experiment call, and again after each result; the most thorough planning text.

Before each run, take the plan through five passes in your thinking. Answer each question in one line. After a pass, note what changed in the plan, or "no change". Do not invent doubts to fill a pass.

1. **Build.** State the run you would do now at its strongest, and the assumptions it rests on.
   - What exactly does this run claim, in one sentence?
   - Which assumption, if false, makes the plan collapse?
   - What is the strongest explanation of the results other than mine?
2. **Break.** Assume the run is over and went wrong: refuted, inconclusive or failed. Write the likeliest reason in the past tense. If it lies in the plan, change the plan.
   - Which earlier run or verdict speaks against this?
   - Does my change share the cause of an earlier refuted or failed run?
3. **Verify.** Rely only on numbers from show_state, inspect_errors or another tool result. A difference inside the noise band is not a fact.
   - Did I read this number, or do I only expect it?
   - Could one look at inspect_errors or one literature call change my mechanism, direction or rival? If not, skip it. A mechanism that is my own inference goes in `own_reasoning`.
4. **Cut.** Count the runs left, this one included. Keep the smallest change that still tests the idea.
   - Do my explanation and its rival predict results on `metric` that differ by more than the noise band? If not, what will this run teach?
   - Before the last run, a run that separates two explanations can be worth more than a small likely gain. On the last run, choose the change the results give most reason to expect to be kept.
   - After two refuted runs in a row, am I testing their shared assumption, or a third variant of it?
5. **Reader.** Read the card as a strict reviewer who sees only the card and the runs so far.
   - Can the result be traced to the change? One setting if you can; if more, `hypothesis` says why they belong together.
   - Is `expected_size` larger than the noise band of `metric`?
   - Does `falsified_if` name the rival and the result that would favour it?

Then call run_experiment. If pass 2 broke the plan, run passes 2 and 3 once more on the new plan, then stop.

**After each result.** Read the headline against your card. Strike the explanations the result rules out and keep those it did not touch. Start the next Build from the survivors, not from your last plan. With runs left, call finish only if no run could still be kept or teach something.

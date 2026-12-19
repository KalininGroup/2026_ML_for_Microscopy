---
ai: claude-code
date: 2026-12-17
status: draft
---
# Literature: counter-evidence first
Role: main (loop v2), researcher (loop v1). Use when: you are about to spend literature calls on a question.

A variant of `research.md`: load one research text, not both.

Write the one question your calls serve. Then find out whether the idea behind it fails, before you look for reasons it works.

1. **Turn the question round.** Write the result that would count against the idea: no effect, the opposite effect, a gain on one score paid for on another, or a gain that held only under conditions unlike ours.
2. **Search for that first.** Use the question's concepts plus the words papers use to report a limit: compared, ablation, no improvement, worse, limitation, trade-off.
3. **Read where limits are written.** Results, discussion and limitation sections, and tables that compare variants. Ask `read_paper` under which conditions the effect did not appear, not whether the change helps.
4. **Only then look for support,** if calls are left.
5. **Weigh by fit, not by count.** A contradicting result on comparable data and score outweighs a supporting one on other data. Note each paper's data, imaging and score.
6. **Silence is not support.** No counter-evidence in a few calls says little. Note how hard you looked.
7. **End on a read.** A search result cites nothing. Only passages served by `read_paper` can be quoted.

Sum up in one word first: "contradicted", "mixed", "supported" or "not enough evidence". Then one sentence. Then each passage id with its exact quote and whether it supports or contradicts, contradicting ones first.

---
ai: claude-code
date: 2026-12-17
status: draft
---
# Use the literature calls
Role: main. Use when: you consider a literature call; show_state says how many are left before the next run.

"Not enough evidence" is a full answer: the card can rest on `own_reasoning`.

- **Plan the calls.** One search and the reads it earns beat several searches. The same idea in other words is not a new search.
- **Search with the question's concepts:** the change, what it is compared with and the outcome measured, in the few technical words a paper would use.
- **Do not end on a search.** A search result cites nothing. Only passages served by `read_paper` can be quoted. Prefer papers whose full text can be read: an abstract rarely states a mechanism.
- **Ask so the paper can disagree.** Ask `read_paper` what happened and under which conditions, not whether the change helps. Look for results against the idea as hard as for results for it.
- **A result holds where it was measured.** Note the paper's data, imaging and metric. Take a mechanism and a direction from it, not its numbers. A result on other images is a reason to test an idea, not proof that it works here.
- **Nothing found is not a finding.** An empty search says nothing against the idea.

Put each passage you rely on in `evidence`: the passage id, the exact quote, and in `expect` what it makes you expect for this run. A passage that contradicts the idea belongs in your reasoning too.

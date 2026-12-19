---
ai: claude-code
date: 2026-12-17
status: draft
---
# Notes: scout-built skills

Checked against `origin/feat/t5-agent-loop` (`loop_v2.py`, `card.py`, `skills/critic.md`). All six are always-on candidates only if short enough; together they are about 2,000 words, so in v2 (every main skill on every one of up to 80 calls) load at most two or three, or push them from code like the `capability/` set. Word search for the banned list: no hits. No em or en dashes.

**validate-result.md** (main)
- Overlap: `v2/analyse.md` rule 5 (other scores attack the mechanism) and `capability/read-error-map.md` (groups, worst fields). Here the question is different: may the run be called a gain, not what it says about the mechanism or where errors sit.
- Value: fixed guard list set before results, and the "conflict, not a gain" label, even for kept runs. Regression-to-the-mean line is new in all sets.
- Risk: the agent may treat "conflict" as overriding code's keep decision; the text says it does not. Groups and fields have no noise band, so "clearly" is a judgement call.

**run-outcomes.md** (main)
- Overlap: `reasoning/propose-premortem.md` step 5 (say a run is meant to teach) and `v2/propose.md` step 6. Neither maps each verdict to a next step before the run.
- Value: forces outcomes that lead to different next steps; the "Aim: keep/inform" tag makes teach-only runs explicit and checkable in the logbook (it lives in `hypothesis`).
- Risk: "Aim:" appended to `hypothesis` breaks its "If..., then..., because..." form slightly; the critic may object. A code field `aim` would be cleaner.

**deepen-broaden-pivot.md** (main)
- Overlap: `capability/stuck.md` (pivot after two failures) and `capability/last-try.md` (last run aims for a keep). This file is the general per-result choice; those two are its special cases and agree with it.
- Value: one-word direction with a reason after every result; a do-not-repeat list stated as mechanisms, which code's "configuration already run" check does not cover.
- Risk: with 4 runs, "deepen at another strength of the same change" may spend a run on a near-repeat. The finish rule must not conflict with the loop prompt's "would not teach anything" wording (see `capability/notes.md` on last-try).

**claim-audit.md** (main, reading papers)
- Overlap: `capability/read-figure.md` (spread, comparison, caption against cells) and `v2/research.md` ("a result holds where it was measured"). This file is about how authors choose what to report: best seed, tuning gap, picked baselines, abstract wording, relative deltas.
- Value: gives the `expect` field a three-way label, so the critic's reason 4 has something concrete to check.
- Risk: each check can cost a `read_paper` call out of 4 between runs; the agent may find most numbers "direction only" and rely more on `own_reasoning`. That is honest, not a failure.

**critic-reversal.md** (critic)
- Overlap: `capability/critic-council.md` and `critic-premortem.md` also replace `critic.md`. Unlike council, this adds no sixth reason: every lens finding is filed under one of Andrei's five.
- Value: the "about as likely if false" question catches cards whose prediction any explanation would produce; the reversed-quote test catches one-sided evidence.
- Risk: the brief said "verdict pass/revise", but `card.py` `Critique.verdict` is `Literal["go", "revise"]`; the file uses "go" as code requires. More "revise" answers cost turns, not runs (one revision per run in code).

**field-errors.md** (main)
- Overlap: `capability/read-error-map.md` covers worst fields, sign by groups, denominators and same versus new worst fields. Different here: shortfall share (concentrated vs spread), a four-kind sort from the two fraction columns, and a fixed id set from the reference run to tell "moved the worst" from "moved the average". Load one of the two, not both.
- Value: answers the question the brief asked directly, with arithmetic the agent can do from the table alone.
- Risk: the four kinds are generic but could still nudge the agent toward fraction-driven ideas; "low" and "about right" thresholds are the agent's own choice. The first run has no reference table (baseline mean only).

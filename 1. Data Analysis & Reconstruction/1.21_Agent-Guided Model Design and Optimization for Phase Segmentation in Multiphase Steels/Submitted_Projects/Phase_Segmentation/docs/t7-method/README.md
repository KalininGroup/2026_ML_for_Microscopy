---
ai: claude-code
date: 2026-12-17
status: draft
---

# T7 skill library for the agent loop: pick what you want

Part of #21. Written for loop v2 (`src/mh3/agent/loop_v2.py`, commit 8d31986). All texts are method only: no setting, model, loss or paper is named, so B2 and B3 get the same texts and nothing leaks the answer. Word search for domain words and dashes: 0 hits in all files. Field and tool names checked against `card.py` and `loop_v2.py`. None of it has been run with a model yet.

Every file starts with the same two lines: `# <title>` and `Role: <role>. Use when: <trigger>.` The 5-line header above that is our vault's bookkeeping: cut it when you copy a file into `src/mh3/agent/skills/` (command at the end).

## How to apply (for you or your Claude)

1. Copy the three files of `skills/default/` into `src/mh3/agent/skills/` without the header (command at the end). Nothing else changes: `SKILLS_BY_ROLE` in `loop_v2.py` already loads `research`, `propose`, `analyse` for main and `critic` for the critic.
2. A file marked **replaces X** below is an alternative to X, not an addition: to try it, copy it in under the name X (for example `propose-minimal.md` as `propose.md`). Never load two files that replace the same X.
3. A file marked **adds** is new text. Either list its name in `SKILLS_BY_ROLE` (then it goes into every call) or push it from code at its trigger (section 2).
4. Give B2 and B3 the same files. Rerun `tests/test_agent.py` after any change.
5. Files that clash if loaded together: `read-error-map` and `field-errors` (two procedures for one table); `stuck` and `deepen-broaden-pivot` (opposite orders after two inconclusive runs); `run-outcomes` bends the `hypothesis` format of `card.py`.

## Index of all 26 skills

Words are the text an agent reads (header cut). Verdict from the independent review in [notes/review.md](notes/review.md).

| File | Role | Replaces / adds | Use when (line 2 of the file) | Words | Verdict |
|---|---|---|---|---|---|
| default/propose | main | replaces your propose | before each run, again after each result | 390 | use |
| default/research | main | replaces your research | before a literature call | 250 | use |
| default/analyse | main | replaces your analyse | a run returned a result | 352 | use |
| on-demand/read-error-map | main | adds | a run finished ok | 309 | push from code |
| on-demand/failed-run | main | adds | a run returned decision `failed` | 296 | push from code |
| on-demand/stuck | main | adds | last two verdicts refuted or inconclusive, more than one run left | 290 | push from code |
| on-demand/last-try | main | adds | one run left | 316 | push from code |
| test/propose-minimal | main | replaces propose | before each run | 104 | test |
| test/research-minimal | main | replaces research | before a literature call | 114 | test |
| test/critic-reversal | critic | replaces critic | a card arrives for review | 326 | test |
| extra/propose-overthink-scientific | main | replaces propose | before each run; five passes | 469 | drop |
| extra/propose-strong-inference | main | replaces propose | before each run; each run rules something out | 297 | drop |
| extra/propose-bayesian | main | replaces propose | before each run; weigh how likely each explanation is | 362 | drop |
| extra/propose-premortem | main | replaces propose | a draft card exists | 315 | drop |
| extra/propose-council | main | replaces propose | two or three candidate runs, cannot choose | 281 | drop |
| extra/critic-premortem | critic | replaces critic | a card arrives for review | 237 | drop |
| extra/critic-council | critic | replaces critic | a card arrives for review | 260 | drop |
| extra/research-skeptic | main | replaces research | before a literature call | 258 | drop |
| extra/read-figure | main | adds | `read_paper` serves a table or caption | 389 | drop |
| extra/claim-audit | main | adds | a paper passage reports a number you may use | 314 | drop |
| extra/field-errors | main | adds (clashes with read-error-map) | calling `inspect_errors` | 351 | drop |
| extra/validate-result | main | adds | the headline score went up | 347 | drop |
| extra/deepen-broaden-pivot | main | adds (clashes with stuck) | a result arrived, before planning | 343 | drop |
| extra/run-outcomes | main | adds | a draft card, before `run_experiment` | 292 | drop |
| extra/track-report | main | adds | before `finish` (summary is not saved today) | 292 | drop |
| extra/model-choice | none | proposal only | B3, if an LLM replaced `Router.pick()` | 333 | drop |

## 1. Default set: use as is

| File | Goes to | Words |
|---|---|---|
| [skills/default/propose.md](skills/default/propose.md) | `skills/propose.md` | 390 |
| [skills/default/research.md](skills/default/research.md) | `skills/research.md` | 250 |
| [skills/default/analyse.md](skills/default/analyse.md) | `skills/analyse.md` | 352 |

Keep your own `critic.md`. These three replace your drafts with no code change: `SKILLS_BY_ROLE["main"]` already loads exactly these names. About 1,000 words per main call.

## 2. On demand: good, but only at their moment

| File | Push when (code fact) |
|---|---|
| [read-error-map.md](skills/on-demand/read-error-map.md) | a run returned `status` ok |
| [failed-run.md](skills/on-demand/failed-run.md) | a run failed |
| [stuck.md](skills/on-demand/stuck.md) | the last two verdicts were refuted or inconclusive, more than one run left |
| [last-try.md](skills/on-demand/last-try.md) | `runs_left == 1` |

Too long to send on all 80 calls for a rare moment. Simplest wiring: append the text to the `run_experiment` result when the fact holds. That is deterministic and the same for B2 and B3. Sketch, and a `read_skill` tool as the other option: [proposals/read-skill-tool.md](proposals/read-skill-tool.md).

## 3. Worth one cheap test (stub runner, no GPU)

- [propose-minimal.md](skills/test/propose-minimal.md) + [research-minimal.md](skills/test/research-minimal.md) against the default set: do 1,000 words beat about 220?
- [critic-reversal.md](skills/test/critic-reversal.md) against your `critic.md`: it keeps your five revise reasons and adds one check (would this evidence look the same if the hypothesis were false?).

`run_agent.py --fake-run --skills-dir <folder>` runs an arm with fake training (no GPU; the model calls still cost a little). Your `bridge_sim.py` could make it free, with a Claude Code agent as the model, but it has no skills-folder option yet: it reads `src/mh3/agent/skills/`.

## 4. Extra: the reviewer would delete these, look only if you are curious

[skills/extra/](skills/extra/) holds 16 more texts: five other ways to plan (overthink in five passes, strong inference, Bayesian, pre-mortem, council of three), two critic and one research variant, figure reading, B3 model choice as text, a final report, and five built from public skills (error slices, result validation, deepen or pivot, run outcomes, paper claim audit). The reasons for each are in [notes/review.md](notes/review.md). In short: the default set already holds their useful core, and the rest costs words on every call.

## 5. What we found in the loop (facts, your call)

1. `loop_v2.py` L296-298: "call finish when a further run would not teach anything" invites ending with the last run unused. Suggest: "would neither teach anything nor have a fair chance of being kept".
2. The briefing is in every system prompt and says agents run "through their `train` tool". In v2 the tool is `run_experiment`. PR #41 fills the seven ⟦TEAM DECISION⟧ placeholders but still says `train`.
3. `finish(summary)` is kept only in the trace, not in the logbook row or `results/`.
4. `loop_v2.py` L185-186: a configuration whose run failed for an outside reason can never be run again.
5. Dead in v2: `SKILLS_BY_ROLE["researcher"]`, `SUB_CALLS["researcher"]`, the `Analysis` model.
6. Since commit 4283c3a, `run_agent.py --lit-calls` defaults to 12 literature calls between runs; the team decision is 4. The skills read the number from `show_state`, so they work with either; the real runs should pass the agreed value.

More (prompt caching, two names for the same fraction column, a second paid critic call after a revise): [notes/review.md](notes/review.md), section 4.

## Test before you merge: prompt for your Claude

Paste this in your repo once your workflow is stable. Nothing is merged or changed without your yes.

```text
Read docs/t7-method/README.md from branch origin/docs/t7-method-skills (use git show or a
git worktree; do not merge it). Our agent loop is src/mh3/agent/loop_v2.py on my current branch.

1. Check each skill in the README index against the loop as it is now: do the tools and fields
   it names exist, does it clash with our critic.md or the code rules? List the ones that no
   longer fit, with the reason.
2. Build test folders outside the repo, each a full skill set plus our own critic.md, headers
   cut as in the README: (a) our current skills, (b) the README default set, (c) the default set
   with propose-minimal as propose.md and research-minimal as research.md.
3. Run each arm the same way: python scripts/run_agent.py --track B2 --fake-run
   --results-dir /tmp/t7-<arm> --skills-dir <folder> --lit-calls 4 (fake training, no GPU).
4. Compare the arms from the logbook rows and the trace: does each card name a rival, and a
   falsified_if that would favour it? Is expected_size above the noise band? Is the last run
   used? How often does the critic say revise? How many tokens per track?
5. Give me a table and a recommendation: which files to copy into src/mh3/agent/skills/, which
   to drop, and whether to push the on-demand texts from code. Do not commit, push or change the
   loop without asking me.
```

## Notes and sources

- [notes/review.md](notes/review.md): the independent review, a verdict per file.
- [notes/on-demand-notes.md](notes/on-demand-notes.md): what each text needs from the loop, with file and line.
- [notes/skill-search.md](notes/skill-search.md): what the public skill registry (skills.sh) has. Nothing loads as is; figure reading would need an image tool, not a text.
- [notes/SOURCES.md](notes/SOURCES.md): licences of the public skills ideas were taken from (all MIT).
- [analysis.md](analysis.md): the first analysis, your 16 sources with verdicts.
- [archive/](archive/): my first card, critic and gates texts, written before `card.py`. Superseded; `gates.md` may still help when checking the logbook.

## Copy without the header

```bash
for f in docs/t7-method/skills/default/*.md; do
  awk 'NR==1 && /^---$/ {h=1; next} h && /^---$/ {h=0; next} !h' "$f" > "src/mh3/agent/skills/$(basename "$f")"
done
```

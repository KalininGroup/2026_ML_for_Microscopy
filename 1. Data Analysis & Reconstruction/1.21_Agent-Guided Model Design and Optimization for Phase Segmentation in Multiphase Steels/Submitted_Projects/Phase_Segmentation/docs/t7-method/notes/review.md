---
ai: claude-code
date: 2026-12-17
status: draft
---
# Review of the v3 skill library (loop v2)

Reviewer: independent pass, 17 Dec. Ground truth: `origin/feat/t5-agent-loop` at 8d31986 (`loop_v2.py`, `card.py`, `loop.py`, `skills/critic.md`, `docs/briefing/briefing.md`, team `CLAUDE.md`). Folder names in this review are the draft names: base = skills/default, reasoning and capability and scout-built = where each file came from (see README for where it is now).

**Bottom line.** Ship the three `base/` files with Andrei's `critic.md`. Four texts are worth having only when code pushes them at their moment. Two variants are worth one cheap test. Everything else adds words on every call and repeats what `base/` already says: delete it.

## 1. Every file

Words counted with `wc -w` after the fixes. "Every call" means the text is resent on each of up to 80 main calls per track.

| File | Role | Lines | Words | Verdict | Reason |
|---|---|---|---|---|---|
| base/propose.md | main | 15 | 390 | **recommend** | Already holds the useful core of every propose variant: rivals, a run that separates them, a pre-mortem, the last-run rule and the two-refuted rule. |
| base/research.md | main | 13 | 250 | **recommend** | Short and correct: plan calls, end on a read, ask so the paper can disagree, take direction not numbers. Fixed one false role line. |
| base/analyse.md | main | 14 | 352 | **recommend** | Gets the three verdicts, "confirmed is not kept" and "a failed run tested nothing" right. This is what the agent would get wrong unaided. |
| reasoning/propose-minimal.md | main | 8 | 104 | **variant** | The only propose variant that asks a different question: do 390 words beat 104? Pair it with research-minimal as one "short texts" arm. |
| reasoning/propose-strong-inference.md | main | 12 | 297 | delete | base/propose steps 2 and 3 already are strong inference. The difference is too small to show in 4 runs or a 3-track stub test. |
| reasoning/propose-overthink-scientific.md | main | 27 | 469 | delete | Most expensive. The five passes are a ritual, and its "Reader" pass repeats the critic's job one step earlier. |
| reasoning/propose-bayesian.md | main | 12 | 362 | delete | Asks for made-up belief shares and an "expected shift" over 4 runs. That is bookkeeping, and it does not change which run gets picked. |
| reasoning/propose-premortem.md | main | 16 | 315 | delete | base/propose step 5 is the same pre-mortem in two lines. |
| reasoning/propose-council.md | main | 14 | 281 | delete | One model playing three voices. Its own notes call it likely theatre. |
| reasoning/notes.md | notes | 39 | 764 | delete | Describes five files that go. Keep only the "cheap test" paragraph (stub runner), if anyone runs the A/B. |
| capability/read-error-map.md | main | 12 | 309 | **on-demand** | Push with every `ok` result. It matches both outputs (`errors`, `inspect_errors`) exactly and guards against reading one field's noise. If SKILLS_BY_ROLE gets a fourth slot, this file goes first. |
| capability/failed-run.md | main | 15 | 296 | **on-demand** | Push when `status != "ok"`. Useful classification (our change, outside cause, unknown), but failures are rare, so it costs too much as an always-on text. |
| capability/last-try.md | main | 13 | 316 | **on-demand** | Push when `runs_left == 1`. It adds "every part of the keep rule", "avoid a failed run" and "honest expected_size" to base/propose's one line. |
| capability/stuck.md | main | 16 | 290 | **on-demand** | Push when the last two verdicts are refuted or inconclusive and more than one run is left. With 4 runs it can fire only before run 3. |
| capability/track-report.md | main | 20 | 292 | delete | The `finish` summary is saved nowhere a report reads (see loop problems), and code already builds the table from the rows. Revisit only if the summary gets persisted. |
| capability/critic-premortem.md | critic | 18 | 237 | delete | "Revise if one kept story is likely" sets a lower bar than Andrei's list, so you get more revisions without a new kind of check. |
| capability/critic-council.md | critic | 16 | 260 | delete | Three personas, plus two revise grounds outside Andrei's five (a rival, an unsupported link). The weaker of the two critic variants. |
| capability/research-minimal.md | main | 7 | 114 | **variant** | The research half of the "short texts" arm. Its "sum up" line was written for a v1 researcher, but it does no harm in v2. |
| capability/research-skeptic.md | main | 16 | 258 | delete | Its idea, counter-evidence first, is already one line in base/research ("look for results against the idea as hard as for it"). |
| capability/read-figure.md | main | 16 | 389 | delete | Facts are correct (separators " \| " and " ; ", `section="Table 2"`). But the tool reply already says how to read tables, and base/research says not to take numbers from papers. Rare trigger, 389 words. |
| capability/model-choice.md | none | 20 | 333 | delete | Never loaded into an agent. `Router.pick()` stays in code, which the file's own notes recommend. |
| capability/notes.md | notes | 45 | 1532 | keep (notes) | The push/pull analysis and loop line facts are correct and useful to Andrei. Not agent text. |
| scout-built/critic-reversal.md | critic | 20 | 326 | **variant** | The best critic variant. It keeps Andrei's five reasons word for word and files every finding under one of them. The "about as likely if false" and "reversed quote" checks are new. |
| scout-built/field-errors.md | main | 17 | 351 | delete | Repeats read-error-map. Step 3 has a regression-to-the-mean trap: the reference's worst fields were picked partly on noise, so they tend to rise in any new run, and that reads as "the change reached the hard fields". Step 1 asks the model to do sums over 20 fields by hand. |
| scout-built/validate-result.md | main | 14 | 347 | delete | Overlaps analyse rule 5 and read-error-map. Step 1 ("at the start of the track") contradicts its own trigger (after an `ok` result). Its one new line, that the best of close runs is a little high, could go into analyse.md later. |
| scout-built/deepen-broaden-pivot.md | main | 15 | 343 | delete | A one-word direction ritual over 4 runs. The do-not-repeat line is base/propose step 5. It clashes with stuck.md (see section 2). |
| scout-built/run-outcomes.md | main | 19 | 292 | delete | Five outcome lines per run is a ritual, and base/propose step 6 already says "can teach but cannot be kept: say so". Its "Aim:" suffix bends the `hypothesis` format in card.py L32. |
| scout-built/claim-audit.md | main | 14 | 314 | delete | Audits paper numbers that base/research tells the agent not to use. Each check costs one of 4 literature calls. |
| scout-built/notes.md | notes | 33 | 631 | delete | Covers files that go. |
| scout-built/SOURCES.md | notes | 19 | 523 | keep (notes) | Licence record. Needed while critic-reversal is kept. |
| proposals/read-skill-tool.md | code proposal | 46 | 325 | adopt the push part | Push (its last paragraph) is deterministic and the same for B2 and B3. A pull tool depends on whether the model calls it, which confounds B2 against B3. `_strip_front_matter` handles a case no file has. |

## 2. Groups that overlap

1. **Error reading** (read-error-map, field-errors, validate-result): **read-error-map is strongest.** It is the shortest and names exactly what the tools return. It is also the only one that says the noise band is for the aggregate, not one field, and that the first run has no per-field reference. field-errors has the regression trap. validate-result contradicts its own trigger.
2. **Critic** (critic.md, critic-reversal, critic-council, critic-premortem): **critic.md stays the default; critic-reversal is the only variant worth testing.** It is the only one that adds no revise grounds. Council adds two new grounds, and premortem lowers the bar. Since code allows one revision per run (loop_v2.py L204-206), a stricter critic costs turns, not runs.
3. **Research** (research, research-minimal, research-skeptic, claim-audit, read-figure): **base/research is strongest.** Skeptic is one line of it stretched to 258 words. claim-audit and read-figure check numbers the agent should not lean on. research-minimal is only useful as the short arm.
4. **Propose** (base plus six variants): **base/propose is strongest.** It already merges strong inference, a pre-mortem and the run-count rules. The variants only shift weight. Of the six, only minimal tests a different hypothesis.
5. **After a result** (analyse, deepen-broaden-pivot, run-outcomes, stuck, last-try, failed-run): analyse covers the general case. stuck, last-try and failed-run are special cases that agree with it, so push them. The other two are rituals.
6. **The last-run rule** appears in 9 files, and all of them say "aim for a keep". No clash between skills, but there is one with the loop prompt (section 4, item 1).

**Clashes if loaded together:**
- stuck.md step 5 ("no other value of the same setting") against deepen-broaden-pivot's Deepen ("another strength of the same change", allowed after an inconclusive run). After two inconclusive runs the two texts give opposite orders. This is gone once deepen-broaden-pivot is deleted.
- read-error-map and field-errors: two procedures for the same table.
- run-outcomes "End `hypothesis` with Aim: ..." against card.py L32 ("If [change], then [effect on the metric], because [mechanism].").

## 3. Suggested sets

**Loop v2 as it is today (only the names in SKILLS_BY_ROLE, no code change):**
- main: `research.md` (250 words), `propose.md` (390), `analyse.md` (352) from `base/`. Total **992 words** per main call, plus the briefing (1,209 words), so about 2,200 words (about 2,900 tokens) of system prompt on each of up to 80 calls.
- critic: Andrei's `critic.md` (149 words), unchanged.

**If on-demand loading is adopted (recommended: push from code, as in the proposal's last paragraph):**
- Always: the same three base files plus critic.md (992 words per main call). Keep research always-on: the agent weighs a literature call before almost every run, so loading it on demand saves little and adds a risk that it never gets loaded.
- Pushed with the `run_experiment` result when the code fact holds: `read-error-map` (status ok), `failed-run` (status failed), `stuck` (last two verdicts refuted or inconclusive, more than one run left), `last-try` (runs_left == 1). Together these are 1,211 words, paid only from their moment on.
- With a pull tool instead: the same four in the menu (about 120 words of menu per call). Expect B2 and B3 to differ in how often they load them.

**One A/B, only if there is time, on the stub runner (no GPU, reasoning/notes.md):** base set against `propose-minimal` + `research-minimal`, same files in B2 and B3. A second, smaller arm is `critic-reversal` against `critic.md`. A real A/B at 4 GPU runs per track cannot show a difference.

## 4. Problems in the loop itself

1. `loop_v2.py` L296-298: the start prompt says "Call finish when ... a further run would not teach anything". The last run teaches nothing that can still be used, so this invites finishing with one run unused, which goes against every skill's last-run rule. Suggested wording: "would neither teach anything nor have a fair chance of being kept".
2. `loop_v2.py` L185-186: "this exact configuration was already run" also blocks rerunning a configuration whose run failed for an outside reason, since failed rows keep their `config` (L259).
3. `loop_v2.py` L136-139 and L302: the `finish` summary lives only in `loop.finished` and the `track_end` event. It is not written to the logbook row or to `results/`.
4. `docs/briefing/briefing.md` (system prompt of every call): L53 says agents run "through their `train` tool", but v2's tool is `run_experiment`. L55, L68, L70, L80, L82, L101 and L121 still show unresolved ⟦TEAM DECISION⟧ placeholders, although team `CLAUDE.md` lists them as decided. The keep rule the skills refer to sits inside one of these placeholders (L101).
5. `models.py` L107-109: `make_model` sets no prompt caching. The roughly 2,900-token system prompt is sent in full on each of up to 80 calls (`loop_v2.py` L26). Whether anything caches it anyway was not checked.
6. Dead entries in v2: `SKILLS_BY_ROLE["researcher"]` and `SUB_CALLS["researcher"]` (`loop_v2.py` L27-28; main has the literature tools itself, L148-150), and the `Analysis` model (`card.py` L46-49).
7. The same quantity appears under two names: `inspect_errors` prints `true_frac pred_frac` (`loop_v2.py` L132), while `errors.worst_fields` uses `true_fraction`, `pred_fraction` (`loop.py` L76-77).
8. `loop_v2.py` L201-206: after the one allowed "revise", the next card still goes to the critic (a paid call), and a second "revise" is ignored. That is harmless but costs money.

## 5. Leakage and v2-fit checks

- Word search over all 31 files, case-insensitive substring match: steel, ferrite, martensite, dp800, sem, unet, fpn, resnet, efficientnet, dice, focal, augment, flip, bright, closing, crop, encoder, weight, boundary, region, medghalchi, nnu, pixel, phase, platt, karpathy, em dash, en dash. **0 hits.**
- On reading: no setting, architecture, loss or paper is named as promising, and no failure kind of this task is hinted at. The "true fraction" groups in the error files mirror tool output names and hold for any binary segmentation.
- Every tool and field named exists in `loop_v2.py` or `card.py` (`show_state`, `run_experiment`, `inspect_errors`, `finish`, `read_paper`, card fields, result keys `status/decision/decision_reason/verdict/errors/scores/runs_left/headline`, verdict keys `delta/expected/noise_band`, `errors` keys). None of these appear: `ask_researcher`, `error_tail`, analyst role, `Analysis` fields, "pass" as a critic verdict. They show up only in notes files, which describe them as v1 or brief errors.
- B0 noise bands exist for every `Metric` in card.py (b0_summary.json), so no card's verdict falls back to a zero band.

## 6. Fixes made

| File | Line | Before | After | Why |
|---|---|---|---|---|
| base/research.md | 2 | `Role: main (critic may read it too).` | `Role: main.` | The critic loads only `critic.md` (`loop_v2.py` L28). |
| proposals/read-skill-tool.md | 46 | push trigger for `stuck`: "two refuted verdicts in a row" | "the last two verdicts refuted or inconclusive with more than one run left" | Matches stuck.md's own trigger. As first written, two inconclusive runs would never push it. |

No other edits. Deletes are recommendations only: no file was removed.

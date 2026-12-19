---
ai: claude-code
date: 2026-12-17
status: draft
---

# T7: method-only agent texts from skills (analysis)

For the team only, never in an agent's context. Part of #21.

**Goal.** Give the B2 and B3 agents a way of working, taken from existing skills, with no domain hints. **Leakage test** (from [framing-1.21.md](../framing-1.21.md), Q4): every agent-facing text must work unchanged for another segmentation task.

## What goes where

| File | Who reads it | Content |
|---|---|---|
| [card.md](card.md) | proposer LLM (B2, B3), with the briefing and the track's logbook | the try card: plan and test of one try |
| [critic.md](critic.md) | critic LLM (B2, B3), with one card, the logbook and the tries left | method questions on the card |
| [gates.md](gates.md) | team and a checker script | what the logbook must show before a track's numbers are reported |
| this file | team | sources, changes, leakage and fairness |

Strip the front matter (the first `---` block) of card.md and critic.md when loading them into a prompt. It is there for the vault guard, not for the agent.

## Per skill

### overthink (Nick, `Vaults/.claude/skills/overthink`)
- **What it is.** One idea through five adversarial passes (build, break, verify, cut, reader), with an intrusive-thought question per pass, then a hardened version with surviving risks.
- **What it becomes.** The card's fields. Build → `observation` and `mechanism` (state the claim, define it). Break → `rival` and `refuted_if` (pre-mortem: what result shows it failed). Verify → `evidence` ("Says who?", never cite from memory; `[INFERENCE]` becomes `"own reasoning"`). Cut → one setting per try. Reader → the critic. Its severity scale (blocker, weak) is the critic's.
- **Dropped.** The 3-cycle loop (LLM cost, R14), `brain/state.md` and the style guide (Nick's vault, not the task), the parking lot, the long output format.
- **Leakage.** None: the passes are generic. The intrusive-thought library has a research add-on; only its "quote on the page, word for word" check is used, and the literature tool enforces it in code.

### unlazy (Leonxlnx, MIT, `~/.claude/plugins/synced/.../unlazy`)
- **What it is.** Completion discipline: acceptance gates written to a file before work, runnable checks, done only with evidence, `ABANDON` as an honest exit, and a report audit that re-measures every number.
- **What it becomes.** Gates before work → the card is logged before the run, with its prediction and `refuted_if` (the try's own acceptance test). Runnable checks → [gates.md](gates.md), checked by a script on the logbook. `ABANDON` → a failed try stays in the logbook with a verdict and a lesson. Report audit → the reporting rule: numbers only from the logbook.
- **Dropped.** The Depth Tree, subagents per leaf, the Stop hook, "full effort per leaf" (the budget is fixed: 4 tries, 8 minutes).
- **Leakage.** None. **Fairness.** The gates check the team decisions themselves (4 tries, menu only, keep rule, 4 literature calls), so a track that breaks one is caught.

### llm-council (Karpathy's method, `~/.claude/plugins/synced/.../llm-council`)
- **What it is.** Five advisors with different lenses answer independently, review each other anonymously (strongest, biggest blind spot, what all missed), and a chairman decides.
- **What it becomes.** One anonymous critic per try, before the run. The lenses become its questions: Contrarian → rival and refutation; First Principles → observation and mechanism; Executor → budget; Outsider → "no knowledge of the material". The proposer and the critic do not know who the other is (the council's anonymity, against deference to a model name).
- **Dropped.** Five advisors plus five reviewers plus a chairman: 11 calls per try. Too costly for R14 and it would dominate B3's model choice. The **workspace scan** is dropped on purpose: it reads `CLAUDE.md` and memory files, which name the dataset paper and our results. That would be a direct leak.
- **Leakage.** The critic may not propose settings, so it cannot add domain knowledge to the card. It is told not to use knowledge about the material; that cannot be enforced, but it is the same for both tracks.

### Andrei's list (17 Dec): public skills per workflow step

Andrei proposed one short skill per step of the agent's loop, taken from public skills, plus four rules: no leakage, same skills for B2 and B3, don't repeat what code enforces, keep it short. All 16 linked files were read in full on 17 Dec (deep-research has no public source). Nothing was installed. Licences: obra/superpowers, AutoResearchClaw, stop-slop and ffmpeg-skill are MIT; claude-plugins-official is Apache-2.0 (copied text needs attribution and a note that we changed it).

| Step | Skill (source) | What it is | Verdict and what it becomes |
|---|---|---|---|
| Orient | [verification-before-completion](https://github.com/obra/superpowers/blob/main/skills/verification-before-completion/SKILL.md) | No claim without fresh evidence from a command's output | **Already covered**: the lesson line may hold only logbook numbers, and gates.md's reporting rule. One line, no new file |
| Literature | [literature-search](https://github.com/aiming-lab/AutoResearchClaw/blob/main/researchclaw/skills/builtin/experiment/literature-search/SKILL.md) (AutoResearchClaw) | Systematic review: PICO, 2 to 4 concepts plus synonyms, PRISMA, screening | **Take the idea**: before searching, split the question into 2 to 4 concepts with synonyms. Drop PRISMA, screening and multi-database |
| Literature | deep-research (no public source) | Split a question into sub-questions, parallel sub-agents | **Idea only**: one sub-question per search. Sub-agents would break the 4-call cap |
| Literature | [defect-reports](https://github.com/kajisho5/ffmpeg-skill/blob/main/.claude/skills/defect-reports/SKILL.md) (ffmpeg-skill, from wdm0006, MIT) | Publish only what you measured, at the layer you measured it; withdraw wrong claims | **Take the idea**: a source's result holds for its own data and setup, not ours; "not enough evidence" is an honest answer. Fits the card's `evidence` field and critic question 8 |
| Propose | [hypothesis-formulation](https://github.com/aiming-lab/AutoResearchClaw/blob/main/researchclaw/skills/builtin/experiment/hypothesis-formulation/SKILL.md) | If/then/because, direction and size, competing hypotheses, what refutes it | **Already covered by card.md** (mechanism, prediction, rival, refuted_if). Same idea from a second source, which is good for the write-up |
| Propose | [experimental-design](https://github.com/aiming-lab/AutoResearchClaw/blob/main/researchclaw/skills/builtin/experiment/experimental-design/SKILL.md) | Baselines, 3 to 5 seeds, one change per comparison, report time | **Rules 5 and 7 already covered** (one setting per try in card.md; time is logged by code, G14). Rule 4 (ablations) and the seeds do not fit 4 tries × 8 min |
| Propose | [brainstorming](https://github.com/obra/superpowers/blob/main/skills/brainstorming/SKILL.md) | A conversation with a human before building: approaches, design doc, approval gate | **Small part only**: list 2 to 3 candidate changes with trade-offs before picking. The rest is about talking to a person |
| Propose | [trade-study-report](https://github.com/anthropics/claude-plugins-official/blob/main/plugins/claude-for-manufacturing/skills/trade-study-report/SKILL.md) (Apache-2.0) | Weighted scoring of options, sensitivity analysis, a constraint violation disqualifies | **Take the idea**, with brainstorming's part: an optional `candidates` field on the card (2 to 3 changes, each with expected gain, risk and why not chosen). Weights and sensitivity analysis are too heavy for 4 tries. "Outside the menu disqualifies" is already enforced by `validate_config()` |
| Run | [systematic-debugging](https://github.com/obra/superpowers/blob/main/skills/systematic-debugging/SKILL.md) | Root cause before any fix, one variable at a time, stop after 3 failed fixes | **Take two lines**: after a failed try, read the error the runner logged before the next card; never rerun the same configuration hoping it works (it costs a try) |
| Analyse | [root-cause-capa](https://github.com/anthropics/claude-plugins-official/blob/main/plugins/claude-for-manufacturing/skills/root-cause-capa/SKILL.md) (Apache-2.0) | Compute, do not eyeball; rank candidate causes with evidence for and against each link; confirm and kill test; "cheapest discriminating test" | **Best new fit** (agree with Andrei). Becomes a short analyse text: read the reference run's computed scores (per field, boundary vs interior, small and false regions), never judge by eye; name 2 to 3 candidate explanations, each with evidence for and against from the logbook; pick the try that best separates them. This feeds the card's `observation` and `rival` |
| Analyse | [breakdown-diagnosis](https://github.com/anthropics/claude-plugins-official/blob/main/plugins/claude-for-manufacturing/skills/breakdown-diagnosis/SKILL.md) (Apache-2.0) | Machine breakdown: safety first, sensor window, maintenance notes, ranked causes | **Skip**: its one transferable idea (ranked causes, each with evidence and a first check) is already in root-cause-capa |
| Analyse | [statistical-reporting](https://github.com/aiming-lab/AutoResearchClaw/blob/main/researchclaw/skills/builtin/experiment/statistical-reporting/SKILL.md) | Test selection, assumptions, APA format, effect sizes | **Already covered**: the only usable part, "is the difference bigger than noise", is done by code in the verdict |
| Decide, log | [siege](https://github.com/anthropics/claude-plugins-official/blob/main/plugins/math-proof/skills/siege/SKILL.md) (math-proof, Apache-2.0) | Multi-round maths proof protocol; its claims ledger is append-only, PROVED / REFUTED / OPEN, a retraction is a new line | **Take the ledger only**, as the format of the lesson: `SUPPORTED`, `REFUTED` or `OPEN`, one claim, the try and its delta, never edited. "PROVED" is too strong for one seed; the status comes from the code verdict, not from the LLM |
| B3 choice | trade-study-report | (above) | **Idea for T8**: a logged reason per model choice (R8). Not a T7 text |
| Write-up | [stop-slop](https://github.com/hardikpandya/stop-slop/blob/main/SKILL.md) | Rules against AI prose patterns | **Not for the agent** (its output is logbook fields). For the summary we already use the humanizer skill |
| Write-up | [scientific-visualization](https://github.com/aiming-lab/AutoResearchClaw/blob/main/researchclaw/skills/builtin/experiment/scientific-visualization/SKILL.md) | Figure rules: colourblind palettes, error bars, panels | **Not for the agent**. Useful for T12 figures |
| Authoring | [writing-skills](https://github.com/obra/superpowers/blob/main/skills/writing-skills/SKILL.md) | Test a skill like code: run without it, see the failure, write only what fixes it | **Method for us**: one cheap check before the runs is a proposer call on the B0 logbook with and without card.md |
| Authoring | [skill-creator](https://github.com/anthropics/claude-plugins-official/blob/main/plugins/skill-creator/skills/skill-creator/SKILL.md) | Evals, benchmark viewer, description tuning | **Skip**: too heavy for tonight (Andrei says the same) |

**Leakage notes on the list itself.** Two example lines in Andrei's page must not reach an agent text as written: "a result on another steel or another microscope is not a result on DP800" (write: "on another dataset or imaging setup") and the ledger example "flips+brightness raises martensite IoU: REFUTED" (it names a menu option; in the agent's own logbook that is fine, as an example in a skill it is a hint).

**Overlap with Nick's three.** hypothesis-formulation, experimental-design and verification-before-completion say what overthink and unlazy already gave card.md and gates.md. What Andrei's list adds that we did not have: the analyse step (root-cause-capa), the ledger format (siege), how to spend 4 literature calls (literature-search, deep-research, defect-reports) and candidates before a pick (trade-study-report, brainstorming).

## Fairness (R9, R14)

- B2 and B3 get the same card.md and critic.md, word for word.
- **B2:** the critic is the same single LLM as the proposer (B2 uses one LLM). **B3:** the selector picks the critic's model like any other task, and logs model and rationale.
- One critic call per try and at most one card revision, in both tracks. Critic and lesson calls count in each track's LLM use.
- The critic has no tools, so the literature budget stays 4 calls per try for the proposer only.

## Leakage check of the agent-facing texts

| Check | card.md | critic.md |
|---|---|---|
| Names no setting, option or method as promising | pass | pass |
| Names no paper or author | pass | pass |
| No result beyond B0's noise bands (already in the briefing) | pass | pass |
| Works for another segmentation task after renaming the 3 metric names | pass | pass |

## Open points

- **Noise bands for the two fraction scores** (±0.40 pp and ±0.18 pp) are a proposal: 2 × the B0 std over 3 seeds (`results/split_v2/b0_summary.json`). Only the IoU band (±0.002) is a team decision.
- **Evidence id.** The card asks for the passage id, not just a paper id: `check_evidence` needs the passage to match the quote, and the passage id names its paper.

## Flag: `scripts/agent_loop.py` (feat/agent-loop) differs from the decisions

| In agent_loop.py | Team decision |
|---|---|
| `KNOBS` has 4 settings: `loss`, `augment`, `postprocess`, `learning_rate` | `SEARCH_SPACE` has 8: also `arch`, `encoder`, `martensite_weight`, `crop` |
| `learning_rate` | the key is `lr` |
| `augment` options `brightness`, `brightness+flips` | not in the menu (`flips+brightness`, `flips+brightness+scale`); `validate_config()` would reject them |
| `loss` options lack `focal+dice` | in the menu |
| keeps a try if `iou_martensite` simply goes up | `keep_change()`: +0.005 IoU and fraction error at most 0.5 pp worse |
| own logbook format (`scores`, no `decision`, no `frac_mae_pp`) | `run_experiment.py` row format, which G7 and the summary script read |
| `SYSTEM` prompt says "why it should help for this steel" | method-only texts (card.md) |
| `PAPER_IDEAS` names the dataset paper (fake proposer only) | the paper is hidden from every track; fine only if this list never reaches a prompt |

Proposal for the owners: build the choices from `SEARCH_SPACE`, train through `run_experiment()`, decide with `keep_change()`, and replace `SYSTEM` with the briefing plus card.md.

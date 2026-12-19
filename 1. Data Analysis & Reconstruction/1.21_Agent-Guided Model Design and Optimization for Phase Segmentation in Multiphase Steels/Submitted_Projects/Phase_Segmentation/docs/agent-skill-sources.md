# Sources for the agent's skills (T7)

**Status:** proposal by Andrei, 17 Dec 2026. Nothing here is decided. The T7 owners (David, Nick, Daniel) choose what goes into the agent's context.

**Idea:** the agent gets one short skill per workflow step: general ML and physics know-how on *how to reason*, never *what to try*. This page lists existing, public skills we can copy from, take ideas from, or reuse in a different way. Every link was checked on 17 Dec.

## Rules every agent skill must follow

1. **No leakage** (T7 in [plan-1.21.md](plan-1.21.md)). A skill must not say what works for this steel, name papers, or contain our results beyond B0. "Dice loss helps with class imbalance" is fine. "Try Dice for martensite" is not.
2. **Same skills for B2 and B3** (R9). Otherwise we compare prompts, not model routing.
3. **Don't repeat rules that code already enforces.** The literature cap, the quote gate, the hidden dataset paper, `SEARCH_SPACE` and `keep_change()` are all enforced in code. A skill only teaches how to work well inside them. (Nick's design doc: rules written only in prompts are not enforced; PaperQA2.)
4. **Short.** The agent runs on LangChain, so a skill is a markdown block loaded into the prompt for its step. Every token is re-sent on every turn.

**How to read the "use" column:** *copy* = lift the text almost as is. *Ideas* = take the principle, rewrite it. *Different use* = the skill does something else, but a pattern in it fits.

## Step 1 · Orient: task card, data, B0 result

| Skill | Use | What to take |
|---|---|---|
| [verification-before-completion](https://github.com/obra/superpowers/blob/main/skills/verification-before-completion/SKILL.md) (superpowers) | Copy, shortened | "Evidence before claims": state a number only after reading it from a log or a command's output. Stops the agent reporting scores it never measured. |

## Step 2 · Literature: Nick's tool (`src/mh3/literature`)

The tool already caps calls at 4 per try, checks every quote word for word, logs what was read and hides the dataset paper. The skill for this step should only teach **how to spend 4 calls well**.

| Skill | Use | What to take |
|---|---|---|
| [literature-search](https://github.com/aiming-lab/AutoResearchClaw/blob/main/researchclaw/skills/builtin/experiment/literature-search/SKILL.md) (AutoResearchClaw, not installed) | Ideas | Split the question into 2–4 core concepts plus synonyms before searching. Skip the PRISMA and multi-database parts: too heavy for 4 calls. |
| deep-research (built into Claude, no public source) | Ideas only | Break a question into sub-questions first. **Don't** copy its parallel sub-agents, which would break the 4-call cap. |
| [defect-reports](https://github.com/kajisho5/ffmpeg-skill/blob/main/.claude/skills/defect-reports/SKILL.md) (ffmpeg-skill) | Ideas | Don't overstate what a source shows: a result on another steel or another microscope is not a result on DP800. Also say "not enough evidence" when that is the honest answer. |

## Step 3 · Propose one change from `SEARCH_SPACE`

| Skill | Use | What to take |
|---|---|---|
| [hypothesis-formulation](https://github.com/aiming-lab/AutoResearchClaw/blob/main/researchclaw/skills/builtin/experiment/hypothesis-formulation/SKILL.md) (AutoResearchClaw, not installed) | Copy, shortened | "If [change], then [predicted effect on martensite IoU and fraction error], because [mechanism]", with the expected direction and size. Gives R10 its testable expectation, and the logbook can check it after the run. |
| [experimental-design](https://github.com/aiming-lab/AutoResearchClaw/blob/main/researchclaw/skills/builtin/experiment/experimental-design/SKILL.md) (AutoResearchClaw) | Copy rules 4, 5, 7 | Change one thing per try, isolate each effect, report time. **Drop** "3–5 seeds" and "SOTA baselines": they don't fit 4 tries × 8 min, and the keep rule plus B0 noise (±0.002) already handle variance. |
| [brainstorming](https://github.com/obra/superpowers/blob/main/skills/brainstorming/SKILL.md) (superpowers) | Ideas | List 2–3 candidate changes with trade-offs before picking one. Drop the parts written for talking to a human. |
| [trade-study-report](https://github.com/anthropics/claude-plugins-official/blob/main/plugins/claude-for-manufacturing/skills/trade-study-report/SKILL.md) (claude-for-manufacturing) | Different use | Score the candidates on a few criteria (expected gain, risk, GPU time) and check whether the pick flips under other weights. "A constraint violation disqualifies, never just lowers a score" = outside `SEARCH_SPACE` is invalid. |

## Step 4 · Run: training is done by the runner, not the LLM

| Skill | Use | What to take |
|---|---|---|
| [systematic-debugging](https://github.com/obra/superpowers/blob/main/skills/systematic-debugging/SKILL.md) (superpowers) | Ideas, short version | When a run crashes or goes over 15 min (it still counts as a try): find the root cause before retrying, and never change several settings at once. |

## Step 5 · Analyse: scores, error maps, per-image results

| Skill | Use | What to take |
|---|---|---|
| [root-cause-capa](https://github.com/anthropics/claude-plugins-official/blob/main/plugins/claude-for-manufacturing/skills/root-cause-capa/SKILL.md) (claude-for-manufacturing) | Different use, **best fit** | Run pattern checks **in code, not by eye**: errors grouped by image, field, martensite fraction, boundary vs. interior. Then ranked candidate explanations, each with evidence **for and against**. "A confident wrong root cause is worse than a ranked list." |
| [breakdown-diagnosis](https://github.com/anthropics/claude-plugins-official/blob/main/plugins/claude-for-manufacturing/skills/breakdown-diagnosis/SKILL.md) (claude-for-manufacturing) | Ideas | Rank likely causes, each tied to the specific evidence that supports it. |
| [statistical-reporting](https://github.com/aiming-lab/AutoResearchClaw/blob/main/researchclaw/skills/builtin/experiment/statistical-reporting/SKILL.md) (AutoResearchClaw, not installed) | Ideas, small part | Only "is the difference bigger than the noise?". With 20 validation images, compare against B0's seed spread, not with a battery of tests. |

## Step 6 · Decide and log: keep rule, logbook

| Skill | Use | What to take |
|---|---|---|
| [siege](https://github.com/anthropics/claude-plugins-official/blob/main/plugins/math-proof/skills/siege/SKILL.md) (math-proof) | Different use | Its **claims ledger**: append-only claims marked PROVED / REFUTED / OPEN; a retraction is a new line, never an edit. As a logbook: "flips+brightness raises martensite IoU: REFUTED (try 2, −0.004)". The next proposal reads the ledger first. |

## Step 7 · B3 model choice

No existing skill fits. Closest pattern: the scoring plus sensitivity check from [trade-study-report](https://github.com/anthropics/claude-plugins-official/blob/main/plugins/claude-for-manufacturing/skills/trade-study-report/SKILL.md), so each model choice comes with a logged reason (R8).

## Step 8 · Final write-up and figures

| Skill | Use | What to take |
|---|---|---|
| [stop-slop](https://github.com/hardikpandya/stop-slop/blob/main/SKILL.md) | Copy | Plain prose for logbook entries and the summary. |
| [scientific-visualization](https://github.com/aiming-lab/AutoResearchClaw/blob/main/researchclaw/skills/builtin/experiment/scientific-visualization/SKILL.md) (AutoResearchClaw, not installed) | Ideas | Figure rules for the B0/B2/B3 comparison and phase-fraction error. |

## For writing the agent's skills

| Skill | Use |
|---|---|
| [writing-skills](https://github.com/obra/superpowers/blob/main/skills/writing-skills/SKILL.md) (superpowers) | TDD for skills: run the agent *without* the skill, note what goes wrong, write only what fixes that, run again. |
| [skill-creator](https://github.com/anthropics/claude-plugins-official/blob/main/plugins/skill-creator/skills/skill-creator/SKILL.md) (Anthropic) | Evals that check a skill actually changes behaviour. Probably too heavy for the hackathon. |

## Proposal for tonight

With the deadline at 11:59 PM EST, three skills cover most of the value: **propose** (hypothesis-formulation + experimental-design), **analyse** (root-cause-capa), **logbook** (siege's ledger). Each one goes through the leakage review before it is used.

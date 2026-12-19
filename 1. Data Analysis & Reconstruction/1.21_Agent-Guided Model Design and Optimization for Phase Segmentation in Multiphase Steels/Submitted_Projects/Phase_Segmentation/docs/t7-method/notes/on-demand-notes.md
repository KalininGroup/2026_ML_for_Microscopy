---
ai: claude-code
date: 2026-12-17
status: draft
---
# Notes: capability skills v3 (wiring, not agent text)

Checked against `origin/feat/t5-agent-loop` at 8d31986 (17 Dec). Loop v2 (`src/mh3/agent/loop_v2.py`) is the default in `scripts/run_agent.py` (`--loop v2`, L38). Line numbers below are loop_v2.py unless named. `card.py` field names are unchanged in 8d31986 (only `SettingChange.value` now takes numbers too).

## How v2 loads skills, and what follows

- `SKILLS_BY_ROLE` (L28): main gets research, propose and analyse; critic gets critic. Every file goes into the system prompt (L72) of the one main agent call per track (L296-298), so it is resent on every model turn, up to `MAIN_CALLS = 80` (L26). `make_model` sets no prompt caching (models.py L103-109).
- Cost of always-on: about 1.35 tokens per word. The six situational main files below total about 1,900 words, about 2,600 tokens per turn, so up to about 200,000 input tokens per track (about 0.80 USD at the Opus input price in models.py L15). The money is small. The real cost is attention: six texts that do not apply on most turns sit next to the three that do.
- `"researcher"` in `SKILLS_BY_ROLE` is a dead entry in v2: main gets the literature tools directly (L148-150) and there is no `ask_researcher`. So research variants and `read-figure.md` load into main in v2.
- Two names in the v2 skill drafts (`t7-run/v2/skills/`) do not exist in loop v2: `error_tail` (analyse.md rule 7; v2 puts the tail in `decision_reason`, L262-263) and `ask_researcher` (propose.md step 4). Fix those two lines before v2 uses the drafts.

## Loader: push from code, or pull by the agent

Only `read-error-map.md` is general enough to stay always-on (it applies after every ok run). Five files make sense only with on-demand loading: `read-figure`, `failed-run`, `stuck`, `last-try`, `track-report`. Two ways:

1. **Push (recommended for four of them).** Code appends the skill text to the `run_experiment` result (L218-221) when its condition holds. Same for B2 and B3, no model judgement involved. Once pushed, the text stays in the message history, so later turns still pay for it, but only from the moment it applies.
2. **Pull.** A `read_skill(name)` tool whose description lists each situational file's name and its line 2; it returns the file and records it in `skills_used`. Risk: whether the model calls it depends on the model, which confounds B2 against B3. Use pull only for `read-figure`, whose trigger sits inside a literature reply that code does not inspect (or push it by wrapping `read_paper` and checking its reply for a "Tables (" line or a passage section ending in "caption").

Variants (`critic-*`, `research-*`) need no loader: they replace a default file for a whole run, as an experiment arm. `model-choice.md` is never loaded into an agent.

## Per skill

| Skill | Inputs it needs: given today? | Trigger in code terms | Cost (words) | Risk |
|---|---|---|---|---|
| `read-figure` | Table cells and figure captions as text: yes. `session.py` L196-201 lists tables; `passages.py` L66-80 (OpenAlex full text: table cells and figure captions), L108-113 (Springer: captions only, no table cells), L144 (arXiv PDF: everything is plain page text, no table or caption kind). Figure labels are never listed (`section_list`, passages.py L289-297), so the agent learns a label only from the body text. Pictures: no. | Pull, or push when a `read_paper` reply lists tables or serves a passage whose section ends in "caption". | 389 | A misparsed table read as fact; a caption quoted as a measured result. Each extra read is one of the 4 calls between runs. |
| `read-error-map` | `errors` (error_pattern, loop.py L66-82) in every ok run result: yes (L219, L269). Every field via `inspect_errors(run)`: yes (L123-133), for any earlier run. The reference per field: only when it is a kept run. The first run's reference is the baseline mean, which has no per-field table. Pictures: no. | Every run with `status == "ok"`; always-on is fine, or push with the run result. | 309 | Reading a per-field difference as an effect; a pattern found after the fact taken as a finding. |
| `failed-run` | The error tail: yes, the last 600 characters in `decision_reason` (L262-263), first 200 in the headline (L226). `show_state` lists earlier runs as failed but without the reason (L95-98), so after the turn has passed the tail exists only in the message history. | Push when `row["status"] != "ok"`. | 296 | A wrong "our change" verdict steers the next card away from a sound idea. Code blocks rerunning a failed configuration (L185-186) even when the cause was outside: tell the agent, or exempt those rows. |
| `stuck` | Verdicts per run in `show_state` (L95-98): yes. | `v = [r["verdict"]["verdict"] for r in rows if r.get("verdict")]`; push when `len(v) >= 2 and set(v[-2:]) <= {"refuted", "inconclusive"} and runs_left > 1`. | 290 | With 4 runs it fires at most once (before run 4 it yields to `last-try`). It may push toward a riskier change. It extends propose.md step 6 (refuted only) to inconclusive; no contradiction. |
| `last-try` | Runs left: yes, `show_state` (L101) and `runs_left` in every run result (L220). | Push when `runs_left == 1`. | 316 | Clash in the loop prompt (L296-298): "call finish when ... a further run would not teach anything" invites finishing with one run unused, since the last run teaches nothing. The skill says to use the run; better also reword the prompt to "would neither teach anything nor have a fair chance of being kept". Combining two changes may draw a critic "revise" on attribution (one revision per run, L204-206). |
| `track-report` | The record: `show_state` plus the run results in the history. Not shown to the agent: passage outcomes (`row["outcomes"]`, L271), LLM cost and GPU seconds (`row["llm"]`, `gpu_seconds`). So the file asks for neither; code has them. | Push when `runs_left == 0` (or let `finish`'s tool description point at it). | 292 | The summary is not saved in the logbook: `finish` keeps it in `loop.finished` (L138) and it reaches only the `track_end` event and the trace file (L302). Write it to `results/` if the report should use it. Its numbers should be checked by code against the rows before anyone quotes them. |
| `model-choice` | Prices: models.py L15. Calls, errors and cost per role and model: `UsageMeter.calls` (models.py L79-90). Failures per role: `Router.failures`. Rejected cards: `row["rejected_cards"]` (L261). | Would replace `Router.pick()` (models.py L37-49). In v2 that is called once for main per track and once per critic call, so the choice matters far less than in v1. | 333 | B3 only. It adds model calls B2 does not have, which counts as effort. Few calls per track means almost every comparison is a tie. My view: keep `Router` in code. |
| `critic-premortem` | The state and the card: yes (L162-163). | Replace `critic` in `SKILLS_BY_ROLE["critic"]` for a whole run. | 237 | More "revise" answers; each costs critic and main turns, not runs. |
| `critic-council` | Same. | Same. | 260 | Longer critic output in a 3-call budget (`SUB_CALLS`, L27). Its "rival" and "unsupported link" checks go beyond critic.md's five; this is the optional line the v2 audit already proposed. |
| `research-skeptic` | Literature tools and the calls left (`show_state`, L99, L106): yes. | Replace `research` in `SKILLS_BY_ROLE["main"]`. | 258 | With 4 calls, counter-evidence first can leave no supporting passage, so more cards rest on `own_reasoning`. That is honest, not a failure. |
| `research-minimal` | Same. | Same. | 114 | Less guidance; useful as the short arm of a with/without check. It has no room for the "one research text" line: load it in place of `research.md`, never next to it. |

## Pictures: what would enable them

- **Error maps.** The runner writes one PNG per validation field (`runner.py` L163-167, in `run_dir/error_maps_val/`), and the briefing (section 3) says so, but no role can see them. The smallest change: `inspect_errors(run, field=None)` returns, when `field` is given, that PNG as an image content block next to the text table. A 512 x 512 picture costs about 350 input tokens (width x height / 750). Not verified here: that LangChain tool results with image blocks reach `ChatAnthropic` intact. For the first run's comparison, add the per-field scores of a baseline seed run (`scores_val.json`, runner.py L161). Then add one rule to `read-error-map.md`: "If a picture is attached, read its legend first, describe where the error colours cluster, and compare with the reference run's picture of the same field. Describe; do not count by eye."
- **Paper figures.** Only the arXiv route has the PDF (`S.arxiv_pdf`, session.py L442). A new tool `view_figure(paper_id, label)` could render the page that holds the caption (needs a PDF renderer such as pypdfium2, a new dependency) and return it as an image block, counting as a literature call. A page costs about 1,500 to 2,000 tokens. The OpenAlex structured copy may carry figure coordinates; not checked. Whatever is built must serve every track the same way (R9).

## Not checked

- Whether `ChatAnthropic` in this stack caches the system prompt without an explicit setting.
- Whether the agents behave better with these texts: no run was made. The with/without check in `v2/notes-andrei.md` applies to each file here too.

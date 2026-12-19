---
ai: claude-code
date: 2026-12-17
status: draft
---

# Track gates (B2, B3)

From unlazy: done is proven against a ledger, not promised. Here the ledger is the logbook. A script reads the logbook after each try and at the end of a track, and checks every gate below. A track is reportable only when all gates pass, or a failed gate is written down with its reason (unlazy's `ABANDON` line). The agents never see this file.

**Status: spec, not code yet.** The checker script is not written. It needs the agent loop to write rows in the format below first (see "Row contract").

## Row contract

One row per try in `results/logbook/<track>.jsonl`, the format `scripts/run_experiment.py` already writes (`run_id`, `try`, `change`, `config`, `status`, `val`, `gpu_seconds`, `decision`, `decision_reason`, `llm`, ...), plus these fields from the agent loop:

| Field | Written by | Content |
|---|---|---|
| `card` | LLM, before the run | the card from [card.md](card.md), as JSON |
| `critic` | critic LLM, before the run | its JSON answer from [critic.md](critic.md), plus `model`, tokens, seconds |
| `card_revised` | LLM | `true` if the card changed after the critic (at most one revision) |
| `evidence_check` | code | `EvidenceResult` of `LiteratureSession.check_evidence(card["evidence"])`: `ok`, `problems`, `warnings` |
| `verdict` | code, after the run | per metric: `delta`, `band`, `result` (`as predicted`, `against`, `inside noise`); `refuted` (bool); `reference` (`B0 mean` or a run_id) |
| `lesson` | LLM, after the verdict | one line |
| `literature` | code | `LiteratureSession.try_summary()` |
| `llm` | code | per call: role (`proposer`, `critic`, `lesson`), model, tokens in and out, seconds, cost |

## Gates

| Id | Gate | Check |
|---|---|---|
| G1 | At most 4 tries | rows of the track (seed reruns excluded) ≤ 4; `try` runs 1, 2, ... without gaps |
| G2 | Failed runs counted | every row with `status` `failed` is still a try, with `decision` `failed` and the error in `decision_reason` |
| G3 | Menu only | every `change` key is in `SEARCH_SPACE`; `validate_config(config)` passes; `config` = reference config + `change` |
| G4 | No repeat | no `config` appears twice in the track, or equals the B0 config |
| G5 | Card complete | `card` has all 7 fields, non-empty; `prediction` has all 3 metrics; `refuted_if` parses |
| G6 | Card before run | `card` and `critic` were logged before the run started (time stamps) |
| G7 | Keep rule by code | `decision` equals `keep_change(val, reference)` recomputed from the logbook; the reference is the B0 mean until a try is kept, then the best kept row |
| G8 | Verdict by code | `verdict` recomputed from `val`, the reference and the bands (±0.002, ±0.40, ±0.18) gives the same results |
| G9 | Evidence real | every quote item has `evidence_check.ok`; no rejected item stays in the final card |
| G10 | Literature budget | `results/literature/<track>.jsonl`: calls with status `ok` or `error` ≤ 4 per try (`refused` rows are the limit working, not a breach) |
| G11 | Critic ran | every try has a `critic` answer; a `revise` verdict was followed by `card_revised: true` or a logged reason |
| G12 | Lesson | every try has `lesson`: one line, and every number in it occurs in that row |
| G13 | Same conditions | `split_path` ends in `split_v2.json`; `budget_s` = 480; no row scores the test split |
| G14 | Effort logged | every LLM call has model, tokens and seconds; totals per track add up |

## Reporting rule

Every number in the results table, the summary and the talk comes from the logbook through a script (`scripts/summarize_track.py` or the checker), never from an LLM's text, a lesson line or memory. unlazy's report audit: re-measure every number before stating it, or label it unverified.

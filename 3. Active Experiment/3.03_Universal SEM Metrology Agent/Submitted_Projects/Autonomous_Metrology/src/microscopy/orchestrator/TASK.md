# orchestrator + Claude agent

Owner: Brendan

## Goal
Run align -> locate -> measure within the time budget and submit exactly once, with a human confirming.
Agent mode: Claude (claude-opus-5-5) chooses the next action using the modules as tools and explains why.

## Interface
```python
orchestrator.run(inst, briefing, dry_run=True, confirm=None) -> Result        # scripted
orchestrator.agent.run_agent(inst, briefing, dry_run=True, confirm=None, llm=None, ask=None, approve=None)
orchestrator.finalize(...)   # the ONLY submit path (both modes)
```
CLI: `uv run python -m microscopy.orchestrator --challenge <cid> [--source fake] [--mode agent]`.
Scored: `--live --i-mean-it` plus two y/N prompts. Policy numbers: `config.py` (SUBMIT_DEADLINE_S=540,
LLM_EFFORT, LLM_FAST, LLM_MAX_TURNS).

## May call
Every module's public API, `microscopy.trace`, `microscopy.scoring`, Anthropic SDK (llm.py only).

## Metric
`uv run python -m microscopy.harness --module all [--mode agent]`: expected total score, calibration,
est_live_s. Agent: also tokens and LLM latency (in the trace).

## Baseline (fake, seeds 1-3) - scripted: expected score 0 (locate misses, so measure measures the wrong thing)
Agent mode is wired and tested offline (ScriptedLLM / cassettes).

First real Claude numbers (2026-12-16, fake, seed 1, all 16, opus-5-5 effort low):
| mode | correct | expected score | est_live_s |
|---|---|---|---|
| scripted | 2/16 (asic-pad, lens-diameter) | 1228 | 126 |
| agent | 4/16 (+ pic-grating-pitch, pic-spiral-pitch) | 2011 | 128-340 |
Agent is overconfident: wrong answers at conf 0.55-0.75. LLM latency (9-96 s/run on fake) is on top of est_live_s.
One seed only: rerun on seeds 1-4 before trusting the gap.

## Answer guarantee
- Align/locate stop `FINAL_STAGE_RESERVE_S` before `SUBMIT_DEADLINE_S`; measure starts any time before it.
- Measure raises / NaN / skipped -> `fallback_result` submits `measure.FALLBACK_VALUE` (conf 0). `finalize` still refuses invalid answers.
- Agent without a proposal -> its last tool measurement; none -> scripted measure -> placeholder.

## Open items
- Record real Claude cassettes on the fake, compare `--mode agent` vs scripted in the harness, effort low vs medium.
- Use `scoring.marginal_value_of_waiting` to decide when to stop refining.

## Rules that apply to everyone
- Microscope access only through `microscopy.instrument.Instrument`. Units SI.
- Never `submit`, `start` a scored challenge or `give_up`. Sandbox only. 1 sandbox per person: `connect()` closes your old one, so never run two things against the live API at once.
- Never print or commit `.env` / keys.
- Don't tune on holdout seeds (seed % 5 == 0). The harness skips them unless `--include-holdout`.
- PR = harness numbers before/after (template asks for them). `uv run pytest` and `uv run ruff check` green.

## Papers/notes

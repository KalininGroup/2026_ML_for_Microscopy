# Fireworks Ultra-fast Buildathon submission draft

Due Sunday Dec 20, 2026, 11:59 PM PT. Submitted through HackerSquad. Proof of Nexus
use: Nexus Analytics and Savings screenshots (Franco takes them).

## The problem

Microscopy core facilities want automation but cannot justify sending every step to
the most expensive model, and cannot let a language model drive hardware
unsupervised. Alignment — focus and stigmation — eats a large part of every session
and burns beam dose. Existing "AI for microscopy" demos either call a model inside
the control loop (slow, irreproducible, banned by challenge rules) or hide which
model did what and what it cost.

## The build

**Microscope Autopilot** has two modes:

- **Workshop (offline, no clock).** A skill foundry plans strategies with a
  judgement model, writes candidate alignment skills in parallel with cheap labour
  models, scores each candidate on a digital twin in a sandboxed subprocess
  (static check first: allowed imports only, no file/network/process access, blocked
  scorer methods rejected before running), repairs failures, and keeps a
  leaderboard. The winner is plain numpy/scipy code that makes no model calls.
- **Flight (live, on the clock).** The winning skill runs alone against the
  instrument through a flight controller: every command passes a data-driven safety
  gate (limits, max step, budget) and lands in an append-only JSONL ledger, along
  with every model call — requested model, **served model**, tokens, latency, cost.
  A single-file replay viewer reads the ledger.

**Routing is the point.** Every role starts on Fireworks Nexus `auto`. The ledger
records which model actually served each step; the routed-vs-pinned evaluation runs
the same task, seeds and candidate budget under `auto` and under a pinned small and
pinned large model, and reports score, calls, tokens, wall time and cost side by
side. Cost is computed only from the Fireworks serverless price table
(`config/prices.toml`, source URL in the file).

## Live example

- One routed call through `autopilot.router.Router` on `auto` was served by
  `deepseek-v4p1-flash-1214-ultrafast` (ledger `runs/smoke-nexus.jsonl`).
- `python -m autopilot demo --seed 1` flies the baseline skill on the offline mock
  scope: score improves 32.36 -> 5.69 in 45 acquisitions (mock numbers only, not
  physics).
- The TEM-view twin (challenge 2) baseline and our foundry results are in
  `docs/RESULTS.md` with commands and seeds.
- `viewer/index.html` replays `viewer/sample.jsonl` — a real tournament ledger
  plus a mock flight with blocked commands.

## My favorite feature about Fireworks Nexus is…

_Draft for Franco to rewrite in his own words (do not submit as-is):_

> My favorite feature about Fireworks Nexus is that `auto` is a single model id
> that still lets me see the truth afterwards. I ask for `auto`, Nexus picks the
> model for each turn, and the response tells me which model actually served it —
> so my ledger can show, call by call, which model did the labour, which did the
> judgement, and what it cost. I never had to pin a model by guesswork; I could
> measure it and let the numbers decide.

## Checklist (from docs/SUBMISSION.md)

- [x] The problem — above
- [x] The build — above
- [x] A live example — above
- [x] Draft "My favorite feature…" — above, for Franco to rewrite
- [ ] Nexus Analytics and Savings screenshots — **Franco**
- [ ] Demo video recorded by Franco in his own voice — **Franco** (script: `docs/DEMO_SCRIPT.md`)
- [ ] Repository public after secret check — **Franco**
- [ ] Confirm whether Fireworks rules allow entering elsewhere — **Franco**

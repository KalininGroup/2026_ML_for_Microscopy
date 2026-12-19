# Progress

## Summary for Franco

**Dec 17 update (supersedes the challenge 2 focus numbers below).** An independent re-run
found that the first focus skill failed on 2 of 100 fresh seeds (92.48 on seeds 21-120, below the
kit baseline's 93.66). The fix reads the knobs back after every move and falls back to the kit's
routine when the joint fit gives up. A second finding: the kit's CTF fit reads the defocus 1.3 nm
low at Scherzer, identically on every seed, so anything that trusts it lands about 1.3 nm off.
A calibration measured on training seeds 1001-1005 removes that. Final `submissions/tem_align.py`:
tem-focus-stig **99.7 / 99.9** on seeds 1-10 / 11-20 and **99.75** on 100 untouched seeds 121-220
(100 of 100, 7.6 acquisitions); corrector unchanged at 100; leaderboard **99.8 / 100.0** as
printed by `evaluate.py`. Commands and raw output: `docs/RESULTS.md`, `results/`.

**What works (all measured; commands and seeds in `docs/RESULTS.md`)**

- **End-to-end Workshop → Flight on TEM-view challenge 2, `tem-focus-stig`.**
  The foundry ran 14 candidates in 15 routed model calls (USD 0.3861), picked
  `vectorial-joint-fit`, and it is promoted to `submissions/tem_align.py` with a
  plain-language review in `submissions/tem_align.md`. On the kit's own
  `evaluate.py`: **mean 94.6 over seeds 1-10 with 6.9 acquisitions** (baseline
  93.6 / 9.0), and **94.5 / 6.6 on fresh seeds 11-20** (baseline 93.8 / 8.4).
- **Challenge 2 `corrector-ronch` solved (WP05, second session).** Ronchigram
  structure tensor with a ±20 nm defocus probe gives the aberration Hessian
  linearly; a 10-term least-squares fit + an affine calibration learned on training
  seeds 1001-1300 (labels from `tem.reveal`, local only) + damped closed loop.
  `evaluate.py`: **100 on all of seeds 1-10 and 11-20** (41.4 / 51.0 acquisitions);
  held-out training-range seeds 1301-1350: **99.98** (49×100, 1×99). Same file keeps
  tem-focus-stig at 94.6 / 94.5 → **leaderboard 97.3 / 97.2**.
- **Challenge 5 (sample / instrument / beam).** Explainable rules, tuned only on
  the 30 labelled dev series: leave-one-out macro-F1 **93.5** with thresholds
  re-fitted per fold (100.0 in-sample). Predictions for all 90 cases in
  `submissions/sib_predictions.csv`; rules + 8 "not sure" borderline cases in
  `submissions/sib_rules.md`.
- **Infrastructure.** Ledger + Router (every call logged with served model and
  cost from a sourced price table), safety gate, flight controller, foundry
  (static check → sandboxed subprocess → repair → leaderboard), routed-vs-pinned
  eval harness, replay viewer `viewer/index.html` + `viewer/sample.jsonl`,
  survey mosaic + tile triage on the TEM twin (`docs/figures/survey_overlay.png`),
  36 tests passing (31 offline + 5 twin; twin tests skip without `vendor/`).
- **Live API facts learned.** `auto` → `deepseek-v4p1-flash-1214-ultrafast` for the
  smoke test; `reasoning_effort` is the effort field; image input works on `auto`;
  62 model ids in `docs/MODEL_ROSTER.md`; prices in `config/prices.toml`.
  Reasoning models burn token caps on thinking: roles now use 16384 tokens +
  `reasoning_effort=low`.

**What is blocked**

1. **Pinned-model comparison (WP07) and across-family bake-off (WP08).** The
   Nexus plan 403s every pinned Fireworks open model ("plan includes the Nexus
   router and Claude/GPT models"). `auto` row measured (94.5, 8 calls, USD 0.1848);
   pinned rows recorded as **not measured**. Needs a plan upgrade or reachable
   Claude/GPT model ids.
2. **Virtual SEM (WP10).** `SEMTWIN_URL`/`SEMTWIN_KEY` not in `.env`.

**Do first**

1. Open `viewer/index.html`, drop `viewer/sample.jsonl`, confirm zero console
   errors at 1280 px and 390 px (browser check needed your pick between two
   connected Chromes; verified statically + by `node --check` only).
2. Decide on the plan (pinned models) — then `scripts/run_compare.py` fills the
   WP07 table.
3. Take the Nexus Analytics/Savings screenshots, record the two videos from
   `docs/DEMO_SCRIPT.md`, make the repo public after a secret check, and send the
   organiser email — the rest of `docs/SUBMISSION.md`.
4. Corrector is done (100 on seeds 1-20). If anything, try fewer acquisitions
   per corrector episode (now 22-120; the stop rule is conservative).

## Work packages

| WP | Status | Commit | Notes |
| --- | --- | --- | --- |
| Scaffold | done | handoff | 15 offline tests pass; mock demo flies; router not yet run against the live API; TEM adapter untested |
| WP00 | done | WP00: venv + full extras installed | python 3.14.4, node v26.8.1, git 2.55.0; 15 tests pass in 7.4s; demo seed 1: score 32.36 -> 5.69 in 45 acquisitions |
| WP01 | done | WP01: Nexus smoke test + live roster | smoke: auto -> deepseek-v4p1-flash-1214-ultrafast, 37/13 tok, 3313 ms, ledger runs/smoke-nexus.jsonl; 62 model ids recorded; reasoning_effort works; image input on auto works; config/prices.toml from docs.fireworks.ai/serverless/pricing; config.py loads .env |
| WP02 | done | WP02: TEM twin running, adapter verified | vendor/TEM-view @ 54f8bba (kit patch applied); baseline seeds 1-3: tem-focus-stig 93.7, corrector-ronch 0, leaderboard 46.9 (docs/RESULTS.md); tem.py adapter fixed + corrector knobs; 4 twin tests pass (20 total) |
| WP03 | done | WP03: skill foundry (prompts, static check, subprocess runner, tournament) | offline test drives full mock tournament with fake client: good wins (score >80), crash repaired, rule-breaker rejected pre-run; all calls via Router with board+label |
| WP04 | done | WP04: TEM focus+stig foundry winner promoted | foundry seeds 1-10: winner vectorial-joint-fit mean 94.6, 6.9 acq (14 candidates, 15 model calls, $0.386); evaluate.py --seeds 1-10: 94.6 vs baseline 93.6, 6.9 vs 9.0 acq; fresh seeds 11-20: 94.5 vs 93.8, 6.6 vs 8.4 acq; submissions/tem_align.py + tem_align.md (reviewer) |
| WP05 | done | WP05: corrector-ronch solved - Ronchigram Hessian measurement + learned calibration + damped loop | evaluate.py corrector-ronch 100 on seeds 1-10 (41.4 acq) and 11-20 (51.0 acq); tem-focus-stig unchanged 94.6 / 94.5; leaderboard 97.3 / 97.2; held-out training-range seeds 1301-1350: 99.98; calibration from 600 states on training seeds 1001-1300 + bias refined on 1351-1366 (never 1-20); 36 tests pass |
| WP06 | done | WP06: challenge 5 explainable rules + predictions | 30 dev cases LOO: fixed thresholds 100.0 macro-F1 (in-sample), refit-per-fold 93.5 (contested 85.7); 8/90 near-threshold cases listed as "not sure" in submissions/sib_rules.md; predictions in submissions/sib_predictions.csv |
| WP07 | partial | WP07: routed-vs-pinned harness built + tested; auto measured | auto condition: best mean 94.5, 5.7 acq, 8 calls, 13,555/72,905 tok, 290.4 s, $0.1848, served deepseek x6/glm x1/kimi x1; pinned-small/large NOT measured: plan 403s pinned Fireworks open models (see Blockers) |
| WP08 | done | WP08: replay viewer + ui_builder bake-off | 15 auto trials (pinned ids 403 on this plan): 6 valid HTML, all pass 10/10 static + node --check; winner auto-t7 kept as viewer/index.html; viewer/sample.jsonl from real run; browser check pending Franco (two Chromes connected, needs his choice) |
| WP12 | done | WP12: submission drafts | README.md, docs/SUMMARY_microscopy.md, docs/DEMO_SCRIPT.md, docs/FIREWORKS_SUBMISSION.md; every number appears in docs/RESULTS.md |
| WP09 | done | WP09: survey mosaic + routed tile triage on TEM twin | 3x3 grid, 9 tiles stitched; overlay coloured+labelled by served model; all 9 tiles served by deepseek-v4p1-flash-1214-ultrafast (9 calls, $0.005022); triage labelled all sharp in the recorded run (earlier run: 2 blurry, 1 escalation) - limitation recorded |
| WP10 | blocked | WP10: Virtual SEM adapter | SEMTWIN_URL / SEMTWIN_KEY not set in .env; needs Franco (server address + one-time registration key). No scored sessions attempted |

## Blockers

- **WP05 corrector-ronch: resolved in the second session** (was blocked: foundry
  candidates all 0, first structure-tensor prototype 0). Fix and numbers in
  `docs/RESULTS.md` (WP05) and `submissions/tem_align.md`.
- **WP07 pinned conditions (and the WP08 across-families bake-off):** the account's
  Nexus plan rejects every pinned Fireworks open model with `403 PermissionDeniedError:
  Your Nexus plan includes the Nexus router (firerouter, nexus or auto) and Claude
  and GPT models. Model "accounts/fireworks/models/<id>" is not included.` Tried:
  deepseek-v4p1-flash-1214, glm-5p3, kimi-k3 (all 403); gpt-oss-120b bare and
  prefixed (404); firerouter/auto (403); auto and nexus work. No Claude/GPT ids
  exist in the live model list (WP01), and inventing ids is forbidden. What runs:
  WP07 harness (offline test passes all 3 conditions) and the live `auto` row
  (94.5 mean, 5.7 acq, $0.1848, ledger `runs/evals/ledger-tem-focus-stig-auto.jsonl`);
  WP08 bake-off on `auto` with 6 valid viewers. Needs Franco: plan upgrade or
  reachable Claude/GPT ids.

## Needs Franco

- Open `viewer/index.html` in a browser, drop in `viewer/sample.jsonl`, confirm zero
  console errors at 1280 px and 390 px (two Chrome browsers are connected; the
  extension needs you to pick one, which I cannot do unattended).
- The account's Nexus plan rejects pinned Fireworks open models (403: only
  `auto`/`nexus` and Claude/GPT models). WP07's pinned-small/pinned-large conditions
  were therefore not measured. Options: upgrade the plan, or provide reachable
  Claude/GPT model ids, and the WP07 table can be completed.
- Everything in `docs/SUBMISSION.md` "Only Franco can do these" (keys, screenshots,
  videos, registrations).

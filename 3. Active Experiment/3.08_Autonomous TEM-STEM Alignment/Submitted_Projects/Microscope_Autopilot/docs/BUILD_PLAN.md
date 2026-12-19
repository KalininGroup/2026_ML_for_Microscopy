# Build plan

Work the packages in order. Each has a time box, an acceptance check and a commit. Follow the unattended rules in `AGENTS.md`. P0 serves the Thursday Dec 17, 11:59 PM EST microscopy deadline.

Commit message format: `WPnn: <what now works>`. Push `scaffold` after every package.

---

## P0: must exist by Thursday

### WP00 Environment (30 min)
- Create `.venv`; install `-e ".[dev,llm,science]"`.
- Record `python --version`, `node --version`, `git --version` in `PROGRESS.md`.
- **Accept:** `python -m pytest -q` passes (15 tests at handoff); `python -m autopilot demo --seed 1` prints a lower `score_after` than `score_before`.
- If Node.js 20+ is missing: add to **Needs Franco**, skip WP02, WP04 and WP05, and do WP01, WP03 (against the mock), WP06 if its data needs no simulator, WP08 and WP12.

### WP01 Nexus smoke test and live roster (45 min)
- Needs `FIREWORKS_API_KEY` in `.env`. If absent: add to **Needs Franco** and continue; the foundry can still be built and tested with the fake client.
- Make one `Router.call("skill_writer", ...)`. Confirm the ledger row has a `served_model`.
- Read the model list from the API. Write the ids, time read, and source into `docs/MODEL_ROSTER.md` under **Live roster**.
- Find the documented name of the effort setting and whether image input is accepted on `auto` (send one small PNG from the mock). Record both. If the docs give per-token prices, write `config/prices.toml` with the source URL in a comment; otherwise leave cost unreported.
- **Accept:** `scripts/smoke_nexus.py` runs and prints requested model, served model, tokens, latency.

### WP02 TEM twin running (60 min)
- Clone the kit and TEM-view (pinned commit) into `vendor/`. Follow the kit README.
- Run the kit's baseline: `evaluate.py baseline_submission.py --seeds 1-3`. Record scores in `docs/RESULTS.md` with the command.
- Fix `instruments/tem.py` against a real acquisition; remove its UNTESTED notice; add a `@pytest.mark.twin` test.
- **Accept:** baseline scores recorded; adapter test passes with the twin present and is skipped without it.

### WP03 Skill foundry (2.5 h)
Build `src/autopilot/foundry/`:
- `prompts.py`: board brief (from `docs/BOARDS.md`), strategy prompt, writer prompt, fixer prompt.
- `static_check.py`: parse candidate code with `ast`; reject imports outside the allowed list and any use of `open`, `os`, `sys`, `subprocess`, `socket`, `eval`, `exec`, `__import__`, or the blocked `tem` methods.
- `runner.py`: run a candidate in a subprocess with a timeout via the board's scorer; return score per seed, acquisitions, wall time, traceback.
- `tournament.py`: plan, write N candidates per strategy, score, repair for R rounds, keep a leaderboard (`runs/foundry/<run_id>/leaderboard.json`), save every candidate.
- All model calls through `Router`; every call tagged with board and label.
- **Accept:** offline test drives a full tournament on the mock with a fake client that returns canned code (one good, one crashing, one rule-breaking); the good one wins, the crash is repaired or dropped, the rule-breaker is rejected before running.

### WP04 TEM focus and stigmation (2.5 h)
- Run the foundry on `tem-focus-stig`, development seeds 1 to 10.
- Target: mean score at or above the public baseline with fewer acquisitions. Whatever the result, record it.
- Promote the winner to `submissions/tem_align.py` (self-contained). Reviewer writes `submissions/tem_align.md`: the reasoning in plain language.
- **Accept:** `evaluate.py submissions/tem_align.py --seeds 1-10` output saved to `docs/RESULTS.md`.

### WP05 Probe corrector on the Ronchigram (3 h)
- Same loop on `corrector-ronch`. The baseline scores 0, so any reliable positive score is progress. Generate training data locally with `challenge`/`reveal` if a learned or fitted approach needs it.
- Order of correction and why goes in the explanation.
- **Accept:** one file handles both tasks; `--seeds 1-10` output recorded for both; no score regressions on the TEM task.

### WP06 Sample, instrument or beam? (2 h)
- Read the challenge 5 README. Build explainable features (frame-to-frame drift vs `stage_nm`, intensity change, sharpness change, spatial uniformity of change) and a small rule set or shallow tree. Include a "not sure" path if the format allows.
- Cross-validate on the 30 labelled series; do not tune on anything else.
- **Accept:** predictions file in the required format; cross-validated macro-F1 with the command in `docs/RESULTS.md`; rules written out in `submissions/sib_rules.md`.

### WP07 Evaluation harness: routed vs pinned (2 h)
- `src/autopilot/evals/compare.py`: run the WP04 foundry task under three conditions (auto; smallest suitable id pinned; largest suitable id pinned), same seeds, same rounds, fixed candidate count.
- Output `docs/RESULTS.md` table: condition, best mean score, model calls, prompt and completion tokens, wall time, cost if priced, plus the served-model mix under `auto` from the ledger.
- **Accept:** table present with ledger file names. If the key is missing, build and test the harness with the fake client and mark the table "not measured".

### WP08 Replay viewer (2 h)
- `viewer/index.html`: one self-contained file, drag in a ledger `.jsonl`.
- Run the `ui_builder` bake-off from `docs/MODEL_ROSTER.md` across at least three model families from the live roster plus `auto`; score with the checklist; keep the winner; record the table.
- Include `viewer/sample.jsonl` from a real run (or the mock if no twin).
- **Accept:** viewer opens the sample with no console errors and no external requests (check with a headless script if a browser is available; otherwise by static inspection, and say which).

### WP12 Submission drafts (1.5 h, do before P1 if time is short)
- `README.md`: what it is, how to run, results table copied from `docs/RESULTS.md`, limits.
- `docs/SUMMARY_microscopy.md`: 1 to 2 pages for the microscopy hackathon.
- `docs/DEMO_SCRIPT.md`: a 2-minute shot list Franco reads and records himself.
- `docs/FIREWORKS_SUBMISSION.md`: the problem, the build, the live example, and a draft of "My favorite feature about Fireworks Nexus is…" for Franco to rewrite in his own words.
- **Accept:** every number in these files appears in `docs/RESULTS.md`.

---

## P1: adds a second instrument and the survey story

### WP09 Survey mosaic and tile triage (3 h)
- On the TEM twin (stage moves) or the mock: acquire a grid of tiles, stitch a mosaic, send each tile through `triage`, escalate unclear tiles to `vision_judge`.
- Output: mosaic image plus an overlay coloured and labelled by which served model looked at each tile.
- **Accept:** figure saved under `docs/figures/`; counts of tiles per model in `docs/RESULTS.md`.

### WP10 Virtual SEM adapter (2 h, only if `SEMTWIN_URL` is set)
- `instruments/sem.py` against the sandbox session; a find-and-submit skill built in the Workshop; flight with no model calls.
- **Accept:** sandbox runs logged. No scored sessions.

## P2: only when everything above is done

- WP11 HU Berlin `skill_factory` board through the same foundry.
- WP13 TEM-view challenges 1, 3 or 4.
- WP14 Harden: more seeds, ablations (rounds, candidates per round), failure gallery.

---

## Definition of done for the night

`PROGRESS.md` has a summary for Franco; `docs/RESULTS.md` holds only measured numbers with commands; `submissions/` has runnable files; tests pass; everything is pushed on `scaffold`.

# A3 research log (append-only)

Owner: slug `a3`, branch `agent/a3`, worktree `../cascade-agents/a3`. Research lead: as named in `GOAL.md`.
Executing agent: Claude Code (model Opus 5.5) acting in the A3 researcher role. The goal text says "A3 Codex
researcher"; the role, slug, branch and paths are identical, so this is recorded as an agent-runtime note, not a
conflict.

## 2026-12-17 · Preflight and approval

- Authorization: explicit user approval in this session on 2026-12-17 ("I approve the research assignment in the
  root-level GOAL.md ... Execute the complete research assignment autonomously").
- Goal: `./GOAL.md`, regular file (not a symlink), 29,456 bytes, SHA-256
  `5fe9b31cd56724271e66761f43b8169e6f8b73f435318720a11f21e40303b148`. Exact copy committed at
  `notes/a3/GOAL.md` (byte-identical, `cmp` verified). Sensitive-material review: no credentials, keys, tokens or
  private data; it names the lead and links the project repository, both already present in Git metadata.
- Checks: `pwd` = `.../cascade-agents/a3`, branch `agent/a3`, tree clean, `agent/a3...origin/agent/a3 [ahead 1]`
  (no remote operations will be made).
- Base revision (actual starting SHA): `fa18a9f236b0fe132e334d579085e25d02b9063a`.
  The goal records `01f29085bd6303f2576d3a0df5baf0d7483baf83` as reviewed. The single intervening lead commit
  `fa18a9f` ("Standardize local GOAL.md handoff and per-agent approved snapshots") changes only `.gitignore`
  (`/GOAL.md`), `AGENTS.md`, `GOAL_TEMPLATE.md`, `README.md` and `docs/protocol.md` handoff wording. No change to
  `src/`, `evaluation/`, `tests/`, data pins or `uv.lock`. Not a material conflict.
- Data revision `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`; `uv.lock` SHA-256
  `49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9` (as in the curated baseline record).
- `evaluation.check theory`: pass (digest `a611ccb7...865a`). Shared `tests/`: 5 tests pass.
- Prior exposures: the required reading (README, curated baseline records) shows the official baseline's *dev*
  aggregates (weighted near 0.833; easy 19/20, medium 15/20, hard 17/20 near). No per-case dev data, no blind
  data, no other approaches seen. These aggregates are not used to choose any A3 setting.
- Resource controls: every compute job is launched through an ignored wrapper (`scratch/a3/timed.sh`) that pins
  `taskset -c 4,14`, sources `env.sh` (single-thread BLAS) and appends wall seconds and peak RSS to an ignored
  ledger. Cumulative totals are copied into this log at each checkpoint.

## Compute ledger (cumulative wall seconds of all jobs, all phases)

| Checkpoint | Cumulative compute | Peak RSS |
|---|---:|---:|
| Preflight (theory check, shared tests) | 15.7 s | 188 MiB |
| Extractor v1-v3, references, T0/T1/T1v3 training fits, tests | 4.0 min | 237 MiB |
| Lock (configs + prereg) `34c28333fe0b6ae5af055f46a9315a6220116259` | - | - |
| D1 diagnostic partition, audit, pre-tuning tests | 5.6 min | 237 MiB |

## 2026-12-17 · Lock and pre-tuning status

- Locked spec: `notes/a3/prereg.md` at `34c28333fe0b6ae5af055f46a9315a6220116259` (configs/a3/*.json, extractor v3).
  Later commits before tuning add only the audit script, ledger entries and curated aggregates; the method
  sources and configs staged into the worker are unchanged since the lock.
- Deviations so far (all before the lock and before any tuning look): extractor v1 -> v2 (reference landmark
  support, reset jumps J_k, plateau-0 fixes) after theory-only template completeness checks; v2 -> v3 (reset
  bracket preference) after a failing unit test. Both documented in `notes/a3/ledger.md`.
- Pre-tuning checks at `2c9ff31`: shared tests 5/5 and A3 tests 15/15 pass; tree clean.
| Tuning looks 1-8 (cap reached) | 8.2 min | 237 MiB |
| Figures, CT-QMC qualitative check, final tests, theory check, final figure render (end of session) | 9.5 min | 237 MiB |

## 2026-12-17 · Tuning, analysis and handoff

- Eight tuning looks at `607b47c084a9b78bef5478908a04c9aeb357a139` (identical inputs_sha256), all complete:
  baseline 0.825, core 0.983, absolute 0.883, energy 0.942, geometry 0.367, no_pin 0.925, asym 0.967,
  alternative 0.950. Notes per run in `notes/a3/<run-id>.md`, curated records in `results/curated/a3/tune/`.
- Report: `notes/a3/report.md`. Figures: `figures/curated/a3/` (README with captions, run IDs, uncertainty and
  rights). Curated aggregates: `results/curated/a3/`.
- Recommendation (preregistered rule): `a3/core` (configs/a3/core.json, lock `34c2833`) for independent lead
  confirmation. Paired training evidence for core is inconclusive (+0.027 [-0.017, +0.072]); `a3/alternative` has
  the stronger paired training estimate (+0.061 [+0.019, +0.105]) but lost on tuning. Gain concentrates in gate
  miscalibration; losses under energy broadening and in easy-level exact recovery.
- Totals: 9.5 compute minutes of 45, peak RSS 237 MiB, < 3 MB local ignored storage (runs 148 KB, scratch
  2.3 MB), no network, no artifacts. No dev, holdout, blind or real-data access. No outstanding blockers.
- Stopping condition reached: planned endpoint (all eight looks, analysis and handoff complete).

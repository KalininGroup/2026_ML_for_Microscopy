# Architecture

## 1. Design principle

Constrain what the model writes, verify it deterministically, and let numbers — not the model — decide.

* **Model-written:** a pure numeric function `choose(xs, ys)` (kernel mode) or an autofocus planner `choose(xs, ys) -> (offset_nm, done)` (planner mode).
* **Human-written (trusted):** adapters (`factory/adapters/*.py`) with exactly one `# __KERNEL__` marker; they own AutoScript calls, acquisition order, safety guards, units and rollbacks.
* **Deterministic Python:** parsing, hashing, validation, sandboxing, oracle tests, composition, grading, diagnosis, promotion, regression gating, selection, budgets, export.

## 2. Module map (`factory/`)

| Module | Responsibility |
|---|---|
| `cli.py`, `__main__.py` | the single entry point `python -m factory` |
| `config.py` | seed partitions + `check_seeds`, pinned upstream commits, price assumption, `Budget`, atomic JSON writes |
| `specs.py` | structured `TaskSpec` per task (criterion, metric, threshold, interface doc, bounded knobs, time gate) |
| `prompts.py` + `prompts/` | template loading (`{{var}}`), generation/repair prompt assembly, numbers-only attempt digest |
| `providers.py` | `ModelProvider` ABC; `AnthropicProvider` (stdlib `urllib`, no redirects, retries, ledger), `ReplayProvider`, `ScriptedProvider` (synthetic) |
| `parsing.py` | code/JSON extraction, raw hash, alpha-normalised AST hash (de-duplication) |
| `kernel_checks.py` | AST allow-list with structured error codes; known-answer oracles for all five tasks |
| `sandbox.py`, `sandbox_worker.py` | isolated child (`python -I`, empty env, private cwd, wall timeout, rlimits, audit hook) |
| `adapters.py`, `adapters/` | `compose(task, kernel)` and `extract_kernel(skill)` |
| `simulator.py`, `bench_runner.py` | `EdmoreBackend` (live twin + unmodified official grader + acquisition counting), `ReplayBackend`, `SyntheticBackend` |
| `scoring.py` | official score arithmetic; official passes vs clean passes |
| `diagnosis.py`, `vendor/failure_classifier_v4.py` | structured diagnosis JSON; the V4 classifier is vendored **unchanged** |
| `knobs.py` | bounded parameter repair (ported from the Refined `twin_repair.modify`): fails closed |
| `memory.py` | candidate records (null = unknown), equivalence lookup, lineage |
| `budget.py` | SQLite reservation ledger; `StopMonitor` with the six stop conditions |
| `promotion.py` | eligibility, promotion and regression rules |
| `loop.py` | `Factory`: orchestration, checkpointing, regression selection |
| `exporter.py` | static standalone-contract check, manifest with provenance |
| `history.py`, `replay.py`, `evaluation.py`, `dashboard.py`, `doctor.py` | evidence consolidation, offline replay, A–E table, dashboard embedding, environment checks |

## 3. The loop (`loop.py`)

For each task: **(generate | repair)** → `provider.complete` → `parse` → **equivalence check** against memory (duplicate ⇒ no simulator call) → **static validation + sandbox oracle** (reject ⇒ structured diagnosis, never reaches the twin) → `compose` into the adapter → **simulator run on development seeds** → `summarize_runs` (official vs clean) → `diagnose_task_result` → **promote?** → checkpoint → stop conditions.
After the loop: **regression** of the promoted candidate versus the baseline on separate seeds (default 41–43) ⇒ `selected = candidate | baseline`; the export step reads `state.json`.

Repair is chosen only when the previous candidate's diagnoses include an `automatic_repair_appropriate` entry; otherwise the loop stops with `no_automatic_repair_appropriate` (e.g. only a narrow margin, or a sandbox violation needing a human). `--optimize` spends remaining budget on an optimisation prompt after convergence. `--feedback {diagnosis,raw,none}` switches the ablation arms.

### Stop conditions (`Budget`)
`max_iterations`, `max_cost_usd` (estimated; ledger-reserved *before* every call), `max_wall_s`, `converged` (promoted, clean-rate ≥ `min_clean_rate`, and `target_score` reached or unset), `no_improvement` (`patience` evaluated candidates without gain ≥ `min_improvement`), `repeated_candidates` (`max_repeats` consecutive equivalents). Additional run-level reasons: `simulator_unavailable`, `replay_exhausted`, `nothing_to_repair`, `no_automatic_repair_appropriate`.

## 4. Security model

Generated source is untrusted. Layers: (1) allow-list AST — no imports, attributes, strings, comprehensions, `while`, lambda, `**`, item assignment, calls other than `abs,len,range,int,float,round,sum,min,max,sorted,sqrt`, bounded `range`, ≤ 1300 nodes; (2) `exec` with a minimal builtins dict; (3) child process with `-I`, empty environment, temp cwd, CPU/NOFILE/NPROC (and AS on Linux) limits, wall timeout; (4) audit hook blocking file/socket/subprocess/exec events; (5) kernels receive only numeric lists — no microscope handle, no ground truth. The composed skill runs inside the official grader exactly as a team skill would; its only model-written text is the validated kernel. The factory process may hold the API key; skill files and the sandbox never see it (empty env). **Caveats:** audit hooks and rlimits are best effort and platform dependent (macOS does not enforce `RLIMIT_AS`); run live jobs in a container for real isolation. Free-form whole-skill generation is intentionally not implemented because it cannot be confined at this level.

## 5. Records and evidence kinds

Each candidate record carries: task, algorithm version, candidate/parent id, source hash (+ canonical hash), iteration, model id, prompt, input/output tokens, estimated cost, **measured cost (null unless a billed amount is supplied)**, simulator time, camera acquisitions, success rate, clean success rate, official score, failure reason, acceptance decision, human intervention, diagnoses, evidence kind (`live | replayed | historical | synthetic`), authorship. Run directories hold `memory.json`, `state.json`, `events.jsonl`, `manifest.json`, `ledger.sqlite3` and `artifacts/<candidate>/{prompt,response,kernel,skill,result,diagnosis,check}`.

## 6. Diagnosis catalogue (`diagnosis.CATALOG`)

Factory stage: `INVALID_SYNTAX`, `UNSUPPORTED_DEPENDENCY`, `INCORRECT_INTERFACE`, `DISALLOWED_CONSTRUCT`, `PARSE_ERROR`, `ORACLE_MISMATCH`, `SANDBOX_VIOLATION`, `DUPLICATE_MEASUREMENT`, `EXCESSIVE_TIME`, `SIM_INIT_FAILURE`. Simulation stage: `LOW_CONTRAST`, `LOW_CONFIDENCE_REGISTRATION`, `WRONG_DIRECTION`, `EXCESSIVE_CORRECTION`, `UNRELIABLE_HEIGHT_ESTIMATION`, `BEAM_CLIPPING`, `POOR_APERTURE_CONVERGENCE`, `AUTOFOCUS_RESIDUAL`, `LOW_RECALL`, `LOW_PRECISION`, `SEGMENTATION_OR_FRAME_ERROR`, `RASTER_OVERCOUNT`, `RASTER_UNDERCOUNT`, `RUNTIME_EXCEPTION`, `ACQUISITION_BUDGET`, `NARROW_MARGIN` (informational). Time gates (`TaskSpec.max_seconds_gate`) are engineering defaults, not official limits.


## Added in factory 1.1 (2026-12-17)
* `config.PROFILES` / `--profile`: benchmark profiles (pinned `d6834ac`, public `2286959`). Oracle constants (C2 walk target),
  upstream checkout and generation prompt follow the profile; every live result records `profile` and `upstream_commits`.
* `knowledge.py`: development knowledge base for prompts (V5 factory_support, V4 classifier, calibrations; no per-seed labels).
* `loop.py`: `propose` call before fresh generation; `diagnose` call that only re-ranks existing diagnosis codes;
  behavioural de-duplication (`behaviour_hash` over all oracle outputs); `sandbox_time_s`, `evaluation_wall_s`,
  `simulator_time_s = 0` for candidates rejected before the twin; `memory.ancestry()`.
* `diagnosis.py`: cross-seed rule `BIASED_FIXED_POINT`.
* `compat_repair.py` + `compat/c2_walk_calibration.py`: factory-side calibration with twin truth and deterministic retarget; `c2-compat` command.
* `ablation.py`: controlled A–E arms with per-arm and global persistent cost ledgers; `ablation` command (plan unless `--live`).
* `demo.py`, `provenance.py`, `history_v5.py`, `dashboard_v5.py`; `simulator.EdmoreBackend.run_script` for factory-side probes.

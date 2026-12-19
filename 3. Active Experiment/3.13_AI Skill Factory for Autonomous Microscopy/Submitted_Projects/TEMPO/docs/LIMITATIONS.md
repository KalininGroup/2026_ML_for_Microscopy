# Limitations (read before citing any number)

## Scientific scope
1. **Development data only.** V5 results (6 sessions, 90/90) and the 2026-12-17 public-main runs are development measurements; no held-out/final result exists. Final seeds 1001–1020 were never used. All 60 V4 seed identifiers are reused development scenes; the split limits tuning within a phase, not exposure across phases.
2. **Simulator only.** EDMORE twin; no real-instrument claim, no cross-simulator or cross-specimen transfer claim.
3. **Small samples.** Three seeds per check in the integrated sessions; on public main each of four tasks was run on all 60 development seeds (60/60), but those seeds are not unseen; the four V4 groups use seeds 1–12 on fresh twins; their SD (0.0021) is descriptive. Repeated runs of the same seeds do not give identical frames (state persists across preparations), so repeats are not independent specimens.
4. **Score ceiling.** With runtimes of 2–16 s the time term bounds task scores at 0.95–0.99; differences between V4 candidates are therefore mostly runtime, not accuracy. Official credit can be given to a run that also recorded an exception (V4 baseline height): *official passes* and *clean passes* are reported separately everywhere.
5. **Margins.** V4's thinnest particle margin was F1 0.6027 (group 10, seed 10). V5 raised the minimum integrated F1 to 0.795 and the minimum matched-survey F1 to 0.775, but small-round recall fell 96.6 % → 88.7 % and sparse noisy fields can return no detections (V5 synthetic stress).
6. **Validation is not blind.** The frozen Refined set scored 0.7686 on seeds 201–203, the failures guided a refinement, and 204–206 (15/15, 0.9620) was then used as a check. Treat it as post-hoc.
7. **Calibration constants** (focus gain, count factor 1.0746, size scales 0.86/0.98, C2 slopes) were fitted on development scenes and may not transfer.

## What the factory does and does not demonstrate
8. **Autonomy.** In the recorded history, repair prompts after the first draft contained *human-written hints*; adapters, registration and guardrails are human-written. **None of the five submitted (V5.1) files contains model-written code** (V5 removed the last model-written kernel). We do **not** claim fully autonomous discovery.
9. **No new live model call was made in the 2026-12-17 integration** (no key in that environment). The loop *was* executed against the live twin with recorded model replies (both profiles). The controlled A–E ablation is implemented with budget guards (`python -m factory ablation --pilot`) but has not been executed; its cells are reported as unmeasured.
10. **New prompts** (`propose`, `diagnose`, `repair`, `optimize`, `review`, `parameter_repair`) are wired into the loop and tested with scripted replies, but have never been sent to the live API. The generation prompts are the historical ones (C2 target substituted per benchmark profile).
11. **Model scope.** Only numeric kernels/planners are generated. Whole-skill generation is not implemented: it cannot be confined by the present sandbox. Oracles are hand-written known-answer tests; passing them is necessary, not sufficient (the benchmark decides).
12. **Costs are estimates** from tokens × an assumed price; nothing was billed or measured in dollars. Candidates rejected before the twin now record 0 s simulator time and their sandbox time; historical Refined records keep null where nothing was logged.

## Software
13. **Sandbox** is defence in depth (AST allow-list, rlimits, empty env, audit hook), **not** a security boundary: audit hooks can in principle be bypassed by exotic constructs, `RLIMIT_AS` is not enforced on macOS, Windows lacks `resource`. Use a container for live runs.
14. **Duplicate detection** catches formatting/renaming equivalents and kernels with identical outputs on every oracle probe; outputs outside the probe set can still differ.
15. **Diagnosis rules** are heuristics over observed fields; causes are hypotheses with stated confidence. The only controlled mechanistic evidence in the project is the height probe (V4 `FAILURE_ANALYSIS.md`): 4/4 zero-defocus pairs rejected, 8/8 at ±8 µm accepted at one location. The "excessive time" gates are engineering defaults, not official limits.
16. **Exported skills** are checked statically (imports, banned names, `twin.*` strings, interface). Static checks do not prove runtime behaviour; the official grader does. The skills assume AutoScript client 1.17.0 semantics.
17. Known V4 limitations carry over (`experiments/control_v4/docs/LIMITATIONS.md`): rejecting partial C2 discs, focus metric assumes a thin phase specimen with one local minimum, a low-confidence raster fallback may count a displaced area, camera counts exclude hidden vendor operations.

## Benchmark revision (added 2026-12-17)
18. **The scoring revision is not confirmed and we could not obtain clarification.** V5.1 targets public main (MLM3 `2286959`, EDMORE `aaf8d5f`); on the historical pinned profile its C2 skill fails (0/9) and V5's file must be used instead (`releases/V5`). See `docs/COMPATIBILITY.md`.
19. **C2 walk target is not observable from TEM images, and a STEM Ronchigram estimate was too coarse (residual 0.09 to 3.2 against 0.01; `experiments/tempo_20261217/c2_adaptive/`).** It is a measured, benchmark-specific constant. A twin with residual C2 lens offset would move the walk-null away from the graded centre for any image-based skill.
20. **find_particles was not run on public main.** Three attempts on a 4 GB machine (the later ones on 2026-12-17 with single-threaded numerics and with `TEM_TWIN_LEAN=1`) ended with the twin process killed at about 3.4 GB. Run `./FINAL_VERIFY.sh --compat` on a larger machine.
21. **Replayed loop runs on public main (2026-12-17)** use recorded model replies, three seeds, and the first-phase adapters. They show that the loop and two model-written kernels work on the current benchmark; they are not new model calls.

# Handoff — Cascade Hunters, module A

Written 2026-12-15, end of day 1. Everything below is verified by a run or a file path.
Read this, then `docs/decisions.md` (D-001…D-032) and `docs/log_c_ml.md` (entries 1-14).

---

## 1. The task

**Cascade Hunters**, a challenge of MIC Hackathon 3, 15-17 December 2026.
Starter kit: https://github.com/omniscale-ai/cascade-hunters ·
data: https://huggingface.co/datasets/omniscale-ai/cascade-hunters ·
solver: https://github.com/omniscale-ai/tbg-ipt · submit: https://forms.gle/fUJh65WQHAHHuTGy5

Given a simulated STM map of magic-angle twisted bilayer graphene (bias mV × gate V, dI/dV in nS),
recover the theory point that generated it: twist angle θ (1.00-1.10°, steps 0.02), dielectric
constant ε (4-10, integer), tunnelling ratio w0/w1 (0.7/0.8/0.9). 86 precomputed theory cascades,
60 labelled "dev" items, 240 unlabelled "test" items.

**Scoring.** Near-hit only: |Δθ| ≤ 0.021, |Δε| ≤ 1.0001, exact w0/w1 (the organisers' scorer pads
the tolerances, so float-boundary bugs are already defused). Weighted easy 1 : medium 2 : hard 3.
Exact hits are reported but **not scored**. Optional σ scored as 2σ coverage.
**Published baseline: 0.842 on test** (easy 99 / medium 96 / hard 71).

**Deliverables.** A CSV (`id, theta, eps, w0w1`, optional `*_sigma`) **and** a public repo link that
reproduces it — mandatory. Presentations 17 Dec; judging 18 Dec - Jan 2027; awards January.
Prize fund 1,500 USD for the challenge; the hackathon's own 1st/2nd/3rd are panel-judged.

---

## 2. Where everything is

| What | Path |
|---|---|
| **Team repo (this)** | `~/cascade-hunters-team` |
| Remote | `github.com/samw708/cascade-hunters-team` — **PRIVATE** |
| Branch | `a/axis-fit` — **1 unpushed commit `49d33df`** |
| Python | `~/cascade-hunters-comp/.venv/bin/python` (3.12.16, via `uv`) |
| Upstream starter kit | `~/cascade-hunters-comp/cascade-hunters` |
| Upstream solver | `~/cascade-hunters-comp/tbg-ipt` (also `scripts/get_solver.sh` pins it) |
| Dataset (~300 MB) | `~/.cache/huggingface/hub/datasets--omniscale-ai--cascade-hunters/snapshots/1f0c22f3…` |
| Fit cache | `~/.cache/ch_team/fits` |

System Python is 3.9.6 and too old (both packages need ≥3.10) — always use the venv path above.
`scripts/setup.sh` would create a *repo-local* `.venv`; it has not been run here.

### Rules currently in force
- **Nothing is pushed.** Everything stays local until Samuel says otherwise.
- **Never push to `main`.** Enforced by `.git/hooks/pre-push` (local to this clone; delete the file
  to lift). Work stays on `a/axis-fit`.
- **Already on the remote from earlier today** (before the local-only rule): `docs/decisions.md`,
  `docs/prior_art.md`, `docs/README.md` on `origin/main`; those plus `docs/log_c_ml.md` on
  `origin/a/axis-fit`. Collaborators with read access: `mikec-1`, `awabibra`, `Joell1301`, `samw708`.
  Samuel has not asked for a scrub; do not rewrite history without being told.
- **No `Co-Authored-By` trailers.** Samuel is sole author.
- **Append-only documentation.** Reversing a decision means a new superseding entry, never an edit.

---

## 3. Commands

```bash
P=~/cascade-hunters-comp/.venv/bin/python
cd ~/cascade-hunters-team

$P -m pytest -q                                     # 13 tests
$P scripts/decisions_gate.py                        # 32 entries, must pass
$P scripts/log_gate.py                              # 14 entries, must pass

PYTHONPATH=scripts $P scripts/screen.py --per-cell 33 --seed 9001    # the promotion gate, ~8 min warm
PYTHONPATH=scripts $P scripts/oracle_axes.py --n 80 --level hard --profile miscalibrated --seed 7101
PYTHONPATH=scripts $P scripts/axis_tolerance.py --n 60 --level hard --profile mixed --seed 7301
$P scripts/make_submission.py --split dev --baseline                 # reproduces 0.833
```

```python
from ch_team import simulate, cache
from ch_team.nuisance import fit_axes, match_best, match_profiled, apply_axes, axis_report
items = simulate.draw(25, "hard", "miscalibrated", seed=8201)   # labelled, full nuisance truth
fits  = cache.fit_many(items)                                   # 1.36 s/item cold, ~0 warm
name, scores, used = match_best(items[0].pe, fits[0])           # used == "nominal" | "fitted"
```

Seeds: ours are 7000+ (organisers used 2026; test is a secret seed). Never reuse an eval seed for
tuning.

---

## 4. What is built

`src/ch_team/`
- **`interfaces.py`** — the frozen contract: `AxisFit`, `Features`, `Prediction`. `AxisFit` mirrors
  the generator exactly: `V_g = V_cnp + ν·dV_per_nu + c_nl·ν²`, spectrum sampled at
  `V − dE0 − gamma_tip·ν`. `AxisFit()` defaults reproduce the baseline's assumption.
- **`simulate.py`** — `draw()` mints labelled pseudo-experiments with the nuisance truth the
  organisers hide, ~19 ms each, using *their* `params_for`/`PROFILES`/`LEVELS`.
- **`nuisance.py`** (module A, the work) — `fit_axes`, `symmetry_residual`, `refine_scale`,
  `match_profiled`, `match_best`, `apply_axes`, `axis_error`, `axis_report`.
- **`cache.py`** — fits keyed by (item content hash, hash of `nuisance.py` + `interfaces.py`).
  4.43 → 1.36 s/item cold on 8 workers; **8300×** on a warm hit.
- **`harness.py`** (C's, unclaimed) — per-profile breakdown, `headroom()`, `bootstrap()`.
- **`features.py`, `inference.py`, `realdata.py`** — stubs, unowned.

### How the method works
1. **Fit the axes by particle-hole symmetry.** The ν<0 side of every cascade *is* the mirror of the
   ν>0 side, so the map satisfies `A(w,−ν) = A(−w,ν)`. Minimising that residual jointly over
   (`v_cnp`, `c_nl`, `de0`, `gamma_tip`) localises the charge-neutrality point sharply.
2. **Resolve the lever arm per template.** Symmetry is blind to `dv_per_nu` (negation commutes with
   scaling), so each template implies its own from its `nu_max`.
3. **Profile over `gamma_tip`** — scan 11 values, keep each template's best score. Do not estimate it.
4. **Select nominal vs fitted** by best-template correlation (`match_best`).

---

## 5. Current numbers

`scripts/screen.py --per-cell 33 --seed 9001`, 396 items, all 12 (level, profile) cells, 487 s:

```
null (baseline axes)   easy 0.977  medium 0.894  hard 0.803   weighted 0.862
selector (champion)    easy 0.985  medium 1.000  hard 0.992   weighted 0.994
paired diff: +0.101 +- 0.032
```

| profile | easy null/sel | medium null/sel | hard null/sel |
|---|---|---|---|
| miscalibrated | 0.94 / 1.00 | 0.73 / 1.00 | 0.67 / 1.00 |
| mixed | 0.97 / 1.00 | 0.91 / 1.00 | 0.55 / 1.00 |
| noisy-tip | 1.00 / **0.94** | 0.94 / 1.00 | 1.00 / 0.97 |
| warm-broad | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |

**NOT PROMOTABLE.** Worst cell `(easy, noisy-tip)` is **−2 items**, exactly D-027's blocking
threshold. On 58 % of easy noisy-tip items the fitted arm wins the correlation contest *marginally*
and is wrong — those items have no axis distortion, so nominal is the truth.

---

## 6. Next steps, in order

1. **Unblock `(easy, noisy-tip)`.** Replace `match_best`'s bare tie-break with a **margin**: require
   `fitted > nominal + δ`, with δ calibrated on self-minted items (not guessed). Re-run
   `screen.py`. Nothing else should be promoted until this cell is ≥ −1.
2. **Decide-grade confirm** on a *fresh* seed once (1) passes — the screen seed 9001 has now been
   looked at, so a win there needs replication on an untouched bank (D-026).
3. **End-to-end plumbing.** Write a real submission CSV for the test split and run
   `harness.scoreboard` once on dev as a one-shot smoke test. Verify runtime: 240 × ~1.3 s ≈ 5 min.
4. **D-018 — the decision rule, unbuilt and worth points.** Predict the lattice cell with the most
   posterior mass *inside* the tolerance box, never the MAP. Candidates = the full 6×7×3 = **126**
   cells, including the ~40 with no computed cascade (the submission asks for three numbers, not a
   cascade name). On-lattice dominates off-lattice because tolerance = one grid step.
5. **σ and 2σ coverage** — scored, currently **not emitted at all** (gap G-2).
6. **Task 3 / prior-art item 5** — posterior-predictive check: push fitted parameters back through
   theory and overlay on a real cascade. `ch.load_experiment("wong2020", "fig1c_low_res")` is
   untouched so far. Datasets: `wong2020`, `oh2021`, `choi2021natphys`, `hu2025`, `zhang2026`, plus
   `xiao2026` (quantum twisting microscope) and `yu2022` (local compressibility) — the last two are a
   different observable, say so rather than forcing them through the pipeline.

---

## 7. Gotchas that already cost time — do not rediscover these

- **`nu_max` is not 4.0.** It is 3.70 (×1), 3.80 (×13), 3.90 (×32), 4.00 (×40): **62 of 86 cascades
  never reach ν = 4.** Assuming they do under-reads the lever arm by up to 7.5 %. → D-021
- **`tbg-ipt` needs `--maxit 200`.** The default 60 returns `NOT converged`, and
  `TheoryCascade.load` **silently discards** non-converged points. 30 min burned, no error. → D-014
  It is also not pip-installable (no `[build-system]`); use `scripts/get_solver.sh`.
- **`nu_rms` is blind to the energy axis.** It tracks filling only, so `de0` and `gamma_tip` are in
  its null space. We improved it 0.0305 → 0.0191 while the score *regressed*. It is telemetry, never
  an acceptance criterion. → D-024 supersedes D-016
- **n ≈ 25 single-seed numbers are noise.** A *fixed* arm scored 0.84/0.96/0.80/0.92/0.80 across five
  seeds at n=25. Always pair arms on identical items; never change the bank and the code in the same
  comparison. → D-026
- **Check the profiles that are already perfect.** `noisy-tip` 1.00 → 0.96 was the free early warning
  we ignored for a day. → D-027
- **Do not correct what you cannot estimate.** A perfect gate fit plus a bad bias estimate scored
  0.640 — *worse* than a perfect gate fit plus nothing (0.890). → D-025
- **Do not point-estimate a weakly-identified nuisance — profile over it.** That took 0.890 → 0.990,
  exactly the oracle ceiling. It was in `docs/prior_art.md` item 3 before we learned it the hard way.
  → D-031 supersedes D-025 and D-029
- **Sequential axis fitting fails.** Scanning `v_cnp` alone with the other terms zeroed is **32×
  worse** (5.02 V vs 0.155 V). Fit jointly. → D-022
- **Reset positions are too coarse** to use as fiducials: only 17 % of the largest column jumps fall
  within 0.1 of an integer filling. Symmetry replaced them. → D-023

---

## 8. Strategy and team state

**Specialise (D-030).** With true axes the *stock* correlation matcher scores 0.990, so no work
downstream can raise near-hit. Depth goes into the axis fit; everything else is held to a
do-no-harm bar and ships the identity rather than an unvalidated estimate.

**Ownership.** A = Samuel (this work). B (features), C (inference/σ/decision rule), D (real data,
solver, Task 3) are **unassigned and unstarted**. The team message explaining the reallocation was
drafted and copied to Samuel's clipboard but not confirmed sent.

**Task 1 and 3 matter.** Prior editions were won by focused entries that reported their own failure
modes — the 2024 winner's write-up spends much of its space on what the method *cannot* do. The
organiser's own `omniscale-ai/studio-kit-spectro` states the thesis: *"fitting a curve is cheap;
deciding whether the resulting parameter means anything is the entire problem"*, with verdicts
supported/provisional/refused and a hard **biased vs imprecise** distinction. Frame the Task 3
argument in that vocabulary. See `docs/prior_art.md` §8.

**Task 3 caveat on the method.** Everything here relies on *exact* particle-hole symmetry, which
holds by construction for pseudo-experiments. Real samples have strain and disorder, so the
symmetry objective may not transfer — the reset-anchor route may need reviving for Task 3 despite
being too coarse for the synthetic task.

---

## 9. Open gaps (carried in the lab log header)

- **G-1 — levels.** Closed by entry 14; easy/medium now measured.
- **G-2 — cover2s.** Still open. No σ is emitted anywhere, so 2σ coverage is unmeasured.
- **G-3 — reproducibility.** Lab log entries 4-12 were inline `python -c`; seeds are recorded but
  the commands are not re-runnable from a path. Entries 2, 3 and 14 use committed scripts. Promote
  the rest before relying on them in the writeup.

---

## 10. Documentation standard (follow it)

Append to `docs/log_c_ml.md` after every decision, run, ablation or discovered failure mode:
(1) what was decided and why, **including alternatives ruled out**; (2) exact command **and seed**;
(3) exact metrics — per level, per profile, `cover2s`, runtime; (4) failure modes and Task 3
caveats. Concise and factual, every claim backed by a run or a file path, and a number that was not
measured is written **not measured** — never blank, never inferred.

`docs/decisions.md` holds the decision and its consequence-if-wrong; `log_c_ml.md` holds the run
that produced it; they cross-reference by `D-nnn`. Both are gated — the gates have caught three of
my own malformed entries, so run them before committing.

---

## 11. What will break in your first five minutes

**The submission path does not exist.** `inference.predict` is still C's stub, so
`scripts/make_submission.py --split test` raises `NotImplementedError`. `match_best()` returns a
*cascade name*; nothing converts that to a `Prediction` row. The missing glue is roughly:

```python
r = {x["name"]: x for x in ch.theory_index()}[name]
Prediction(theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], cascade=name)
```

but do **not** just write that — §6 item 4 (D-018) says the point estimate should be the
tolerance-box-mass argmax over the 126-cell lattice, not the matcher's argmax cascade. Build the
glue and the decision rule together, or you will build it twice.

**`APPLY_BIAS_AXIS = False` does not mean what it looks like.** It is the default for
`apply_axes(..., bias_axis=None)`, but `match_profiled` passes `bias_axis=True` explicitly. The
champion path *does* move the bias axis — it profiles over `gamma_tip` rather than estimating it
(D-031). D-025, which gated it off, is superseded. Do not "fix" this by flipping the flag.

**Git identity is set per-repo, not globally** (`git config user.name` / `user.email` in this
clone). A clone anywhere else will commit as nobody until it is set again.

**`fit_many` builds a `Baseline()` per worker process** (~1.6 s each). Harmless, but it means small
batches look disproportionately slow; the per-item figures in the lab log are for batches of 25+.

### Working-tree collisions are real
`scripts/calibrate_margin.py` appeared untracked at 17:56:29 on 2026-12-15, after the handoff commit
at 17:54:46, citing "HANDOFF §6.1" — written in parallel on another branch/working copy picking up §6 item 1. It implements the selection-margin
calibration with a pre-registered choice rule on seed 7701.

**It has not been reviewed or committed.** Read it before trusting its output, and **never commit
with `git add -A`** in this tree — use explicit paths, or you will commit someone else's unreviewed
work under Samuel's name.

---

## 12. State at end of 2026-12-15 (supersedes §5, §6 and the team state in §8)

**Done on `a/axis-fit` (pushed to origin at `4383936`).** §6.1 margin (D-033), §6.2 fresh confirm,
§6.3 submission path, §6.4 D-018 rule built and shipped at T = 0 (D-034). Lab log entries 15-17.

**The team is not unassigned.** §8 was wrong by the time it was written. Origin has `b/features`
(B: features, Task 1 figures, a first look at real STM), `c/inference` (C: its own full pipeline
with a joint 5-axis search, D-018, sigmas), `d/realdata-setup` (D: `realdata.py`, QMC bias, D-021
and D-022 on their branch). All four branches fork from `main` at `9d51641` (D-020).

**Paired comparison with C (log entry 17, seed 9801).** Both pipelines 1.000 near-hit on 396 fresh
items. C leads on exact hits (+17 items) and on lever-arm recovery (~3-5x), and emits calibrated-
looking sigmas. Seeding C with A's axes changes nothing. Recommendation sent to C: C's pipeline
produces the submission; A's `inference.py` and `make_submission.py` changes yield to C's at merge;
A's fit stays as the independent cross-check.

**A's fit fails on real data.** `edge_scale` assumes the gate edges sit near ν = ±4 (true only for
the organisers' clipped generator), and a 188-row bias grid is hard-coded. wong2020 returns 13.29
V/ν against the paper's 9.48; oh2021 crashes. Fix both before claiming anything for Task 3.

**Merge blocker: decision ids.** D's branch has its own D-021 and D-022; ours has D-021..D-034. The
gate requires contiguous ids. Proposed rule: whoever merges to `main` first keeps their numbers;
every later branch renumbers its new entries to follow `main`'s last id before merging. If A goes
first, D's two become D-035 and D-036 (25 references in 4 files on their branch, against 86 in 9 on
ours). Not yet agreed.

**Next for A.** (1) Agree the merge order and the decision entry with C and D. (2) Make the axis
fit real-data-safe: no gate-edge assumption, no fixed grid size; then compare against the paper
calibrations (wong2020 9.48 V/ν, oh2021 12.12 V/ν). This is where a template-free axis fit has a
reason to exist: C's template-driven search absorbs theory mismatch into the lever arm. (3)
Compare A's and C's test CSVs item by item; disagreements mark the risky items.

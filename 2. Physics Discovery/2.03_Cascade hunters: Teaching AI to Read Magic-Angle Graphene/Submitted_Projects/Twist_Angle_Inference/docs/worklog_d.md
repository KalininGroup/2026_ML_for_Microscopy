# Owner D work log: real data, QMC bias, solver

Branch `d/realdata-setup` · Owner D · MIC Hackathon 3, Cascade Hunters

> **Standing rule:** we update this log after every milestone or push on this branch, with the
> command we ran and a short excerpt of what it printed. Decisions themselves live in
> `docs/decisions.md`; this file is the record of what we did and what we saw.

D owns `src/ch_team/realdata.py`, `tests/test_realdata.py`, the Task 3 writeup and any solver runs.
Only C reports dev-set scores (D-010), so there are none here.

---

## Summary of Role D (for the team writeup / unified log)

- **What D did.** Fitted the real samples for Task 3, measured the solver bias against QMC, ran
  the solver beyond the grid, and wrote `docs/task3_explore.md`. Code: `src/ch_team/realdata.py`,
  `scripts/task3_live.py`, `scripts/task3_figures.py`.
- **15 Dec, solver bias (D-036).** IPT pinned windows are 0.30–0.42 narrower in filling than the
  one comparable QMC reference, and no ε on the grid closes the gap. So ε is refused on every real
  panel. hu2025, xiao2026 and yu2022 are not dI/dV maps and are not fitted.
- **15–16 Dec, fitting rules (D-037, D-039).** Fits never see the authors' twist angle; it is
  compared only afterwards. Each panel is fitted with free and with pinned axes. Real-data sigmas
  are not quoted.
- **16 Dec, temperature (D-038).** 6 K solver runs change nothing we can resolve against 11.6 K.
  No temperature correction is applied.
- **16 Dec, beyond the grid (D-040, D-041).** Six new cascades at 1.12–1.16°. Oh's best match
  moves to the new edge (1.16°) for almost no gain in fit quality, so matching does not pin down
  Oh's angle.
- **16 Dec, same-device check.** Oh's Methods say the bundled Oh panel is a different device from
  Wong's. Two scans of the one Wong device already differ by 0.06°, about the size of the effect,
  so the check is refused as imprecise (task3 §4).
- **Bottom line.** θ provisional (2 of 5 agree with the authors); ε and w0/w1 refused. Real fits
  collect at grid edges, which points to something the model lacks, not to the samples.
- **Where to look.** Verdict table: top of `docs/task3_explore.md`. Numbers:
  `docs/d_task3_live.json`. Figures: `docs/figures/task3/`. Decisions: `docs/decisions.md`
  D-036..D-041.

---

## How to reproduce

```bash
./scripts/setup.sh                              # Python 3.12 venv + dataset (~300 MB)
./.venv/bin/python -m pytest -q                 # expect: 58 passed
python3 scripts/decisions_gate.py               # expect: decisions gate: ok (25 entries)
```

```python
# ./.venv/bin/python
from ch_team.realdata import qmc_bias, fit_experiment, consistency_check
b = qmc_bias()                         # IPT vs CT-QMC cascade_plot_2, takes ~2 s
b["delta_width"], b["delta_reset"]     # IPT minus QMC, per window
b["censored"], b["scope"]              # True; single-point calibration note
fit_experiment("wong2020", bias=b)     # free + pinned fits; "pending" until C's code is merged
fit_experiment("hu2025")               # status "refused": different observable
consistency_check(b)["metadata_note"]  # Wong Device A = Oh Device B (Oh 2021 Methods)
```

---

## 1. Setup and baseline (Day 1, 15 Dec 2026)

These three numbers come from D's own terminal. They weren't re-run in the logged session.

```bash
./scripts/setup.sh                       # Python 3.12 .venv, 116 packages, ~299 MB dataset cache
./.venv/bin/python -m pytest -q          # 10 passed
./.venv/bin/python scripts/make_submission.py --split dev --baseline   # 0.833, matches the organisers
```

---

## 2. Phase 1: read-only audit

We read before writing anything. No files were edited in this phase.

### What the decision log already settled
The log held D-001 to D-020 at the time, so our first entry was **D-021** (renumbered **D-036** when
PR #7's D-021..D-035 reached `main` first; see section 14). Three entries shape D's work:

- **D-014:** the solver is `tbg-ipt` pinned at commit `ea4a28b`, fetched by `scripts/get_solver.sh`.
- **D-017:** the IPT-vs-QMC bias is for Task 3 only. The pseudo-experiments were generated from
  IPT, so applying the bias to Tasks 1–2 would correct a bias that isn't there.
- **D-018:** C predicts on the full 126-cell grid. Only 86 cells have a shipped IPT cascade.

### The IPT grid
```python
ch.theory_index()    # 86 cascades, all at T = 11.6 K
```
The missing cells are odd ε (5, 7, 9) at w0/w1 = 0.7 and 0.9, plus θ = 1.10° at w0/w1 = 0.7,
which the kit marks as unstable.

### The QMC references
`theory/qmc/` has 10 data files in 9 folders. Only **`cascade_plot_2`** was computed under the same
conditions as the IPT grid: same model, 11.6 K, no strain, unordered phase.

| File | Why we can't compare it with IPT |
|---|---|
| cascade_plot_1 | different (8-band) model, 5.8 K |
| cascade_plot_3 | 0.15 % strain |
| cascade_plot_4 `_G`, `_K` | momentum-resolved, 0.15 % strain |
| cascade_plot_5 | ordered phase, 5.8 K |
| cascade_plot_6 | 46.4 K, no pinning at all |
| temperature_plot_1/2/3 | temperature scans at a fixed filling |

The QMC notes don't give θ or ε, so we matched interaction strengths instead:
```
QMC #2 (solver default) : U=57.95  W1=44.03  J=16.38
th1.04_xi10_eps6        : U=57.75  W1=43.09  J=16.16
th1.06_xi10_eps6        : U=58.16  W1=44.97  J=16.61
```
QMC #2 sits right between these two grid points: θ ≈ 1.05°, ε = 6, w0/w1 = 0.8.

### The real datasets
| Dataset | What it measures | Our call |
|---|---|---|
| wong2020, oh2021, choi2021natphys | STM dI/dV(V_b, V_g) | fit |
| zhang2026 | planar tunnelling, averaged over the whole sample | fit, flagged |
| hu2025 | optical reflectance of a WSe2 sensor (its meta says "This is NOT dI/dV") | refuse |
| xiao2026 | quantum twisting microscope | refuse |
| yu2022 | scanning SET, local compressibility | refuse |

Both Wong 2020 Fig. 1 and Oh 2021 call their sample "Device A". The metadata disagree on every count:

| | wong2020 fig1c | oh2021 fig1c |
|---|---|---|
| reported angle | 1.06° | 1.13° (outside the 1.00–1.10° grid) |
| gate volts per unit filling | 9.48 | 12.12 |
| temperature | ~6 K | 0.25 K |
| heterostrain | not stated | 0.4 % |

> **Resolved in section 11:** Oh 2021 Methods (arXiv:2109.13944) says "Device B is Device A from
> Ref. 20 [Wong 2020]". The bundled oh2021/fig1c is Oh Device A, a different stack from Wong Device A
> (1.06°, 0.1 % strain, which is Oh Device B, not in the bundle).

### The solver
We read `tbg-ipt` in a throwaway clone. Nothing was installed or run.
```bash
git clone https://github.com/omniscale-ai/tbg-ipt.git /tmp/tbg-ipt-audit/src_clone
git -C /tmp/tbg-ipt-audit/src_clone checkout ea4a28b4cfeaff84fa19352f3bb5585b1ad4229a
sysctl -n hw.ncpu hw.perflevel0.physicalcpu machdep.cpu.brand_string   # 8, 4, Apple M1 (8 GB)
```
| Finding | Evidence |
|---|---|
| `--maxit 200` is needed | `sweep.py` saves a point that didn't converge as `converged=False`, and the kit's loader quietly skips it, leaving a hole in the cascade |
| `IPT_TERMS=lmf` is needed | the shipped grid's solver string: `mean field lmf (Hartree, W=(W1+W3)/2, V); no U2, t0=0` |
| θ is capped at 1.00–1.10° | `params.py` → `1.13 BLOCKED: 1.13 outside the grid 1.0..1.1` |
| 0.25 K is out of reach | thermal energy 0.02 meV < the 0.25 meV frequency step |
| 6 K should work | 0.52 meV ≈ 2 frequency steps; **not tested yet** |
| no warm start from the grid | `--seed` needs a `dm` array the shipped files don't store |
| ~30–45 min per cascade | our estimate from the README, not measured |

The organisers' own IPT-vs-QMC script, `checks/lorenzo_compare.py`, gave us the pinning rule we reuse.

---

## 3. Phase 2: implementation (commit `26773f8`)

### Pre-flight checks
- No existing test touches `realdata.py`. `vendor/` and `runs/` are gitignored.
- `hu2025` holds only `photon_energy_eV`, `gate`, `nu`, `dR_over_R0`, so we refuse it.
- The total spectrum is `A_f + A_c`: the solver sums 12 orbitals, and the kit splits them into
  4 f and 8 c. That matches `lorenzo_compare.py`.
- The two grid neighbours of QMC #2 agree, so we skipped the solver for this comparison:
  ```
  th1.04_xi10_eps6  [(0.4, 0.7), (1.5, 1.8), (2.5, 2.8), (3.5, 3.9)]
  th1.06_xi10_eps6  [(0.4, 0.7), (1.5, 1.8), (2.5, 2.8), (3.4, 3.8)]
  QMC#2 nu>0        [(0.174, 0.85), (1.138, 1.947), (2.217, 2.942), (3.246, 3.822)]
  QMC#2 |nu| (nu<0) [(0.175, 0.85), (1.166, 1.947), (2.217, 2.942), (3.272, 3.823)]
  ```

### `qmc_bias()`: how wrong is IPT?
A **pinned window** is a range of filling where the strongest peak sits at zero energy (within 4 meV,
searched inside ±60 meV). The **reset** is where the window ends and the peak jumps away.

| Window | QMC width | IPT width | Δ width (IPT − QMC) | Δ reset (IPT − QMC) |
|---|---|---|---|---|
| 0 → 1 | 0.70 | 0.40 | −0.30 | −0.11 |
| 1 → 2 | 0.82 | 0.40 | −0.42 | −0.11 |
| 2 → 3 | 0.75 | 0.40 | −0.35 | −0.10 |

```
qmc_side_gap_width   {0: 0.0008, 1: 0.0273, 2: -0.0002}
ipt_width_vs_eps     {4: 0.375, 5: 0.4, 6: 0.4, 7: 0.4167, 8: 0.45, 9: 0.4833, 10: 0.4667}
qmc_mean_width       0.7565
reset_slope_per_eps  0.00089
eps_equiv None | eps_bias None | censored True
thr 3.0: delta_width {0: -0.25, 1: -0.42, 2: -0.30}  delta_reset {0: -0.06, 1: -0.11, 2: -0.05}
thr 5.0: delta_width {0: -0.32, 1: -0.39, 2: -0.37}  delta_reset {0: -0.14, 1: -0.08, 2: -0.13}
```

What this tells us:
- **IPT's windows are about half as wide as QMC's, and they end about 0.1 earlier.**
- **This is bias, not noise.** QMC's positive and negative sides agree within 0.03.
- **No ε can fix it.** Across ε = 4–10, IPT's widest windows reach 0.48 against QMC's 0.76, and
  the resets barely move. The result is censored.
- **Verdict: ε read off real data is `refused: biased`.** The same holds at 3, 4 and 5 meV.

The 3 → 4 window is left out because the IPT grid stops at ν = 3.8–4.0.

### `fit_experiment()`: blind-fit skeleton
- Packs each STM panel into a `pe` dict (`bias`, `gate`, `didv`, optional `current`, `meta`).
- Removes `twist_angle_deg` from `meta` and asserts it didn't leak. The authors' angle is read only
  after the fit, as a check.
- Calls C's `inference.predict(pe)`. Until that exists, it returns `status = "pending"`.
- Returns `status = "refused"` for the three non-STM datasets and names what they measure.

```
wong2020  fig1c_high_res  pending ... {'eps': 'refused/biased', 'theta': 'pending/None', 'w0w1': 'pending/None'}
hu2025    REFUSED -> optical reflectance contrast dR/R0 of a WSe2 exciton sensor ...
xiao2026  REFUSED -> quantum twisting microscope ...
yu2022    REFUSED -> scanning single-electron transistor ...
```
`consistency_check()` compares wong2020 with oh2021 and carries the Device A table (`DEVICE_A`).

### Tests, decision, commit
`tests/test_realdata.py` adds 8 tests, including the sign convention
`eps_corrected = eps_fit - eps_bias` (fit 8, bias +2 → 6). We logged **D-036**.
```bash
git branch --show-current                      # d/realdata-setup
git diff src/ch_team/interfaces.py | wc -l     # 0
./.venv/bin/python -m pytest -q                # 18 passed
python3 scripts/decisions_gate.py              # decisions gate: ok (21 entries)
git commit -m "Implement qmc_bias, realdata skeleton, unit tests, and D-036"   # 26773f8
git push -u origin d/realdata-setup
```
Commit `ca77cfa` added the first version of this log.

---

## 4. C handoff and D-037 (commit after `c71452f`)

C pushed `origin/c/inference` (`d6e6046`) with `infer(pe, axes, bias_mask, dv_rel_tol, vcnp_tol)`.
We read it without switching branches (`git fetch`, `git show`, `git archive` into `/tmp/c-src`).

### What we found
C's code reads the gate calibration only from `pe["panel_meta"]`. Our `pe` had it under `pe["meta"]`,
so C quietly fell back to the pseudo-experiment axis (9.5 V/ν). On choi2021, whose real lever arm is
1.29 V/ν:

| `pe` passed to C's `infer()` | θ | ε | w0/w1 | fitted V/ν |
|---|---|---|---|---|
| ours before the fix | 1.04 | 7 | 0.8 | 8.44 (wrong by 6×) |
| with twist-stripped `panel_meta` | 1.06 | 9 | 0.7 | 1.25 |

### What we changed (D-037)
| | Change | Why |
|---|---|---|
| a | `build_pe` adds `pe["panel_meta"]` (twist angle stripped, asserted) | C reads the calibration from there |
| b | default panels = C's 5 validated ones; wong fig3a/fig3b and oh fig1d via `key=`, labelled "unvalidated" | only those were run through C's code |
| c | `verdicts(..., sigmas_trusted=False)` for real data | C's real-data sigmas have no solver-bias term |
| d | each panel fitted with free and pinned axes (`dv_rel_tol=0.01, vcnp_tol=0.5`); pinned is primary; `axis_sensitive` flag | free axes let IPT's bias stretch the lever arm |

5 new tests use a fake backend that records every `pe`. One old test had to change: a large
`eps_sigma` now only means "imprecise" when sigmas are trusted. Result: `23 passed`.

### Live check: our `fit_experiment()` with C's real `infer()`
C's module was loaded from `/tmp/c-src` as a swap-in backend. That copy was deleted afterwards.
```
dataset/panel            free (θ, ε, w)   pinned (θ, ε, w)  pinned dv  axis_sens  θ-check  verdicts eps/theta/w0w1
wong2020/fig1c_low_res   (1.08, 4, 0.9)   (1.06, 4, 0.7)      9.48     True      +0.00    refused:biased/supported/provisional
wong2020/fig1c_high_res  (1.02, 5, 0.8)   (1.00, 4, 0.8)      9.48     False     -0.06    refused:biased/provisional/provisional
oh2021/fig1c             (1.08, 8, 0.7)   (1.08, 8, 0.7)     12.16     False     -0.05    refused:biased/provisional/provisional
choi2021natphys/fig4a    (1.06, 9, 0.7)   (1.06, 9, 0.7)      1.29     False     +0.00    refused:biased/supported/provisional
zhang2026/fig1b          (1.00, 4, 0.7)   (1.00, 4, 0.7)      2.22     False     -0.06    refused:biased/provisional/provisional
hu2025 / xiao2026 / yu2022   REFUSED (different observable)
pe seen: 10 | twist leaks: 0 | missing panel_meta: 0 | errors: []
```
θ-check is fitted minus the authors' angle, read only after the fit. Consistency check (pinned):
```
wong2020/fig1c_low_res  vs oh2021/fig1c -> inconsistent  (Δθ -0.02, Δε -4, Δw 0.0)
wong2020/fig1c_high_res vs oh2021/fig1c -> inconsistent  (Δθ -0.08, Δε -4, Δw 0.1)
```
What this tells us:
- ε disagrees by 4 between two samples the papers both call "Device A". D-036 says an ε read
  through IPT is unreliable, but it does **not** predict this pattern. *(Corrected in section 9:
  an earlier version said it did.)* The QMC bias makes QMC-like windows read as *larger* ε (toward
  10, see `qmc_baseline_check`), so it cannot explain Wong landing *low* at ε = 4.
- Two θ verdicts were "supported", and they came only from the post-fit angle check. That was
  circular, and section 9 removes it: blind verdicts never see the authors' angle now.
- Oh lands at 1.08°, the top of the **w0/w1 = 0.7 slice** (`th1.10_w0.7` is absent from the grid,
  marked unstable), not at the 1.10° grid ceiling. *(Corrected in section 9.)*

### Solver parameter files (no compute)
```
runs/p_th1.06_eps6.json       vs th1.06_xi10_eps6       keys_equal=True max|diff|=0.0e+00 -> MATCH
runs/p_th1.06_w0.7_eps4.json  vs th1.06_w0.7_xi10_eps4  keys_equal=True max|diff|=1.4e-14 -> MATCH
```
`runs/` is gitignored. The optional overnight target moved to (1.06°, ε = 4, w0/w1 = 0.7, 6 K),
where C's pinned Wong fit lands.

---

## 5. Decision trail

| Call | Decision | If it's wrong |
|---|---|---|
| Solver pinned at `ea4a28b` | D-014 | Upstream deletes the commit; our local clone still works |
| QMC bias only on real data | D-017 | If some test items came from QMC rather than IPT, tasks 1–2 would need the correction too |
| Predict on all 126 cells | D-018 | Owned by C; it means we don't fill grid gaps with the solver |
| Compare only with QMC #2 (θ 1.04/1.06 bracket) | D-036 | If the bias differs at other θ/ε, refusing ε everywhere throws away a usable estimate. The bracket can shift windows by at most 0.1, well below the 0.30–0.42 gap |
| Refuse hu2025 (with xiao2026, yu2022) | D-036 | If its compressibility sawtooth turns out usable, Task 3 loses one sample |
| Solver only for Task-3 checks (`--maxit 200`, `IPT_TERMS=lmf`, validation then 6 K, no θ > 1.10°) | D-036 | If validation doesn't reproduce the shipped cascade, no solver result is usable. If temperature matters, every real-data fit against the 11.6 K grid carries a second bias |
| `panel_meta` contract, validated panels, free + pinned axes, no real-data sigmas, 6 K target at (1.06, 4, 0.7) | D-037 | If C moves where it reads the calibration, the fix silently breaks. If the authors' calibrations are off by more than the pin, pinned fits are confidently wrong. A noisy θ shows as "provisional", not "refused" |
| No temperature correction from 6 K runs; scoped to 6 vs 11.6 K smearing in the symmetric phase; no more 6 K runs | D-038 | If non-converged fillings hide a ~0.15 reset shift, the 11.6 K grid carries up to a third of the IPT–QMC gap as temperature bias. Says nothing about 0.25 K ordered-phase physics |
| Blind vs post-fit verdicts, per-panel pins (0.05 ν), allowlisted `panel_meta`, per-parameter consistency, strain control, Baseline check of QMC #2 | D-039 | If C's `infer` reads `panel_meta` keys outside the allowlist, they are silently dropped. If 0.05 ν is tighter than the real calibration error, pinned fits are confidently wrong. If QMC #3 differs from #2 in θ/ε too, `strain_control` mixes effects |

---

## 6. Known limitations

- **Single-point calibration.** The ε bias is measured only at θ ≈ 1.05°, ε = 6, w0/w1 = 0.8,
  11.6 K, no strain. Applying it elsewhere is an assumption.
- **Temperature gap.** Real STM data are at 0.2–6 K, while every IPT cascade is at 11.6 K.
- **θ > 1.10° is blocked.** `params.py` refuses it, so oh2021's reported 1.13° can only come out
  at the grid edge (1.08° on the w0/w1 = 0.7 slice, 1.10° on 0.8 and 0.9).
- **"Device A" isn't confirmed as one device.** wong2020 and oh2021 differ in angle, lever arm,
  temperature and strain. If their fits disagree, we report that as a finding. *(Section 11: they
  are different stacks, per Oh 2021 Methods.)*
- **No strain or ordered phases in IPT.** This affects wong2020 Fig. 3 (0.2 %) and oh2021 (0.4 %).
- **No usable real-data error bars yet.** C's sigmas are ignored (D-037) until a calibrated
  solver-bias term exists.
- **Pinned axes trust the papers' calibrations**, which for Wong were read off figure ticks (~±0.5 V).

---

## 7. Overnight runbook (Steps A–D)

For a fresh session. **Run this only when the laptop is plugged in.** Everything runs from the
repo root on branch `d/realdata-setup`. Solver output goes to `runs/`, which is gitignored: never
commit it. Rules: always `--maxit 200` and `IPT_TERMS=lmf`. Never θ > 1.10° or T below 6 K.

**Step A: get the solver, re-check parameters, time one point (~5 min).**
```bash
cd ~/cascade-hunters-team && git checkout d/realdata-setup && git pull
./scripts/get_solver.sh                      # clones tbg-ipt @ ea4a28b into vendor/, installs numba
mkdir -p runs
./.venv/bin/python - <<'EOF'
from cascade_hunters.params import write_params
import cascade_hunters as ch, numpy as np, json
for out, kw, shipped in [("runs/p_th1.06_eps6.json", dict(theta=1.06, eps=6, w0w1=0.8), "th1.06_xi10_eps6"),
                         ("runs/p_th1.06_w0.7_eps4.json", dict(theta=1.06, eps=4, w0w1=0.7), "th1.06_w0.7_xi10_eps4")]:
    P = write_params(out, **kw)["thf"]
    S = json.loads(str(np.load(ch.data_dir()/f"theory/ipt/{shipped}.npz")["params_json"]))["thf"]
    print(out, "MATCH" if set(P) == set(S) and max(abs(P[k]-S[k]) for k in S) < 1e-9 else "MISMATCH")
EOF
time IPT_NPROC=8 IPT_TERMS=lmf IPT_PARAMS=runs/p_th1.06_eps6.json \
  ./.venv/bin/python vendor/tbg-ipt/src/dmft_ipt.py 0.5 --maxit 200 --out runs/smoke_nu05.npz
```
Stop if either file says MISMATCH. Abort the solver plan if numba or Apple Silicon problems take
more than ~15 min to fix. Note the timing; the first run includes ~30 s of numba compilation.

**Step B: validation sweep on a shipped point (~30–45 min, estimated).**
```bash
caffeinate -i env IPT_NPROC=8 IPT_TERMS=lmf IPT_PARAMS=runs/p_th1.06_eps6.json \
  ./.venv/bin/python vendor/tbg-ipt/src/sweep.py --start 0 --stop 3.8 --step 0.1 --T 11.6 \
  --maxit 200 --dir runs/val_th1.06_eps6_T11.6 2>&1 | tee runs/val.log
./.venv/bin/python - <<'EOF'
import cascade_hunters as ch
from cascade_hunters._pseudoexp import TheoryCascade
from ch_team.realdata import pinned_windows, by_interval
ours = TheoryCascade.load("runs/val_th1.06_eps6_T11.6")
ship = ch.load_theory("th1.06_xi10_eps6", mirror=False)
R = lambda c: {k: v["reset"] for k, v in by_interval(pinned_windows(c.nu, c.w, c.Af + c.Ac)).items()}
ro, rs = R(ours), R(ship)
ok = (len(ours.nu) == 39 and ours.meta["max_dnu"] <= 0.151 and set(ro) == set(rs)
      and all(abs(ro[k] - rs[k]) <= 0.051 for k in rs))
print("points", len(ours.nu), "| max gap", ours.meta["max_dnu"], "| resets ours", ro, "| ship", rs)
print("VALIDATION", "PASS" if ok else "FAIL")
EOF
```
Pass means 39 converged points, a filling gap of at most 0.151, and every reset within 0.05 of
the shipped file. **If it prints FAIL, do not run Step C.** Log the failure instead.

**Step C: overnight 6 K runs (only after PASS; ~45 min each).**
```bash
nohup caffeinate -i bash -c '
  env IPT_NPROC=8 IPT_TERMS=lmf IPT_PARAMS=runs/p_th1.06_eps6.json ./.venv/bin/python vendor/tbg-ipt/src/sweep.py \
    --start 0 --stop 3.8 --step 0.1 --T 6.0 --maxit 200 --dir runs/th1.06_eps6_T6
  env IPT_NPROC=8 IPT_TERMS=lmf IPT_PARAMS=runs/p_th1.06_w0.7_eps4.json ./.venv/bin/python vendor/tbg-ipt/src/sweep.py \
    --start 0 --stop 3.8 --step 0.1 --T 6.0 --maxit 200 --dir runs/th1.06_w0.7_eps4_T6
' > runs/overnight.log 2>&1 &
```
- Run 1 (θ 1.06°, ε 6, w0/w1 0.8) sits next to the QMC point.
- Run 2 (θ 1.06°, ε 4, w0/w1 0.7) is where C's pinned Wong fit lands (D-037).
- Check progress with `tail -f runs/overnight.log`. Look for `NOT conv` lines.

**Step D: morning comparison, 6 K vs the shipped 11.6 K (seconds).**
```bash
./.venv/bin/python - <<'EOF'
import cascade_hunters as ch
from cascade_hunters._pseudoexp import TheoryCascade
from ch_team.realdata import pinned_windows, by_interval
W = lambda c: by_interval(pinned_windows(c.nu, c.w, c.Af + c.Ac))
for run, shipped in [("runs/th1.06_eps6_T6", "th1.06_xi10_eps6"), ("runs/th1.06_w0.7_eps4_T6", "th1.06_w0.7_xi10_eps4")]:
    t6, t11 = TheoryCascade.load(run), ch.load_theory(shipped, mirror=False)
    a, b = W(t6), W(t11)
    print(f"{run}: {len(t6.nu)} converged points, max gap {t6.meta['max_dnu']}")
    for k in (0, 1, 2):
        if k in a and k in b:
            print(f"  window {k}->{k+1}: width 6K {a[k]['width']:.2f} vs 11.6K {b[k]['width']:.2f}"
                  f" | reset 6K {a[k]['reset']:.2f} vs 11.6K {b[k]['reset']:.2f}")
EOF
```
Rule, written before seeing any result: if every width and reset moves by **≤ 0.1** (one IPT grid
step), temperature does not explain the real-data misfit at our resolution. If any moves by
**> 0.1**, it matters: log a new D-nnn entry, and compare the size with the IPT–QMC gap (0.30–0.42).
Then add the commands and output to this log, run `pytest` and `decisions_gate.py`, and commit only
`docs/` and code. Never commit `runs/` or `vendor/`.

Still waiting on C's code reaching `main` (or a merge) so `fit_experiment()` uses C's `infer` by
default. Until then, pass `backend=` as in section 4.

---

## 8. Runbook results (Steps A–D) and the upgraded Step D

### Steps A–C, as written in section 7
```
Step A  runs/p_th1.06_eps6.json MATCH | runs/p_th1.06_w0.7_eps4.json MATCH
        smoke nu=0.5: converged in 69 iterations, 24.7 s wall incl. numba compile (M1, IPT_NPROC=8)
Step B  points 39 | max gap 0.10 | resets ours {0: 0.75, 1: 1.85, 2: 2.85, 3: 3.8} = ship | VALIDATION PASS
Step C  both 6 K sweeps finished (nohup caffeinate, runs/overnight.log)
```
The 11.6 K validation converged at every point. At 6 K the solver failed at points next to the
resets (`NOT conv`, and `mu~ not bracketed` at ν = 3.8). The kit's loader drops those points.

### Upgraded Step D (independent audit)
Section 7's Step D skipped any window missing on one side (`if k in a and k in b`) and printed only
the merged `by_interval()` view. The upgraded script prints the missing points, the raw windows at
3, 4 and 5 meV with reset brackets (last pinned ν, first unpinned ν), and a 2D correlation against
Wong. It is `scripts/check_6k_runs.py` (`./.venv/bin/python scripts/check_6k_runs.py`); it reads the
gitignored `runs/` and exits with a message if the 6 K runs aren't there.
Key output:

**1. Missing points: every one lies within 0.15 of a window edge.**
```
th1.06_eps6_T6         33/39  max gap 0.40  missing [0.5, 1.6, 1.7, 1.8, 2.8, 3.8]
th1.06_w0.7_eps4_T6    29/39  max gap 0.40  missing [0.5, 0.6, 1.5, 1.6, 1.7, 2.5, 2.6, 2.7, 3.7, 3.8]
every missing nu: FLAG (within 0.15 of a 6 K or 11.6 K start/reset, at all three thresholds)
```

**2. Raw windows, 4 meV (3 and 5 meV agree except where noted).** `brk` = reset bracket.
| run | k | 6 K | 11.6 K | Δwidth | Δreset | 6 K brk |
|---|---|---|---|---|---|---|
| ε6 w0.8 | 0 | [0.35, 0.75] | [0.35, 0.75] | 0.00 | 0.00 | (0.7, 0.8) |
| | 1 | [1.35, 1.70] | [1.45, 1.85] | −0.05 | −0.15 (3 meV: −0.05) | **(1.5, 1.9)** |
| | 2 | [2.35, 2.80] | [2.45, 2.85] | +0.05 | −0.05 | (2.7, 2.9) |
| | 3 | [3.35, 3.70] censored | [3.35, 3.80] censored | −0.10 | censored | – |
| ε4 w0.7 | 0 | [0.35, 0.55] | [0.35, 0.65] | −0.10 | −0.10 | **(0.4, 0.7)** |
| | 1 | [1.15, 1.60] | [1.35, 1.75] | +0.05 | −0.15 | **(1.4, 1.8)** |
| | 2 | [1.95, 2.05] + [2.15, 2.60] | [2.25, 2.75] | +0.15 (old merge) | −0.15 | **(2.4, 2.8)** |
| | 3 | [3.25, 3.60] censored | [3.25, 3.70] censored | −0.10 | censored | – |

Every 6 K reset that moves by more than 0.1 has a bracket 0.3–0.4 wide, made by the missing
points. The 11.6 K brackets are 0.1. The ε4 k = 2 "+0.15" is the `by_interval()` gap-inflation bug
(section 9): the 6 K window is two fragments, 0.10 + 0.45 = 0.55 pinned, not the 0.65 span.

**3. Stretch goal: does 6 K move theory closer to Wong?** We mirrored both 6 K cascades
(`ch.io.mirrored`, symmetric `w` checked). They were rendered like the kit's `Baseline`
candidates, with `max_nu_gap` raised to 0.31 because of the holes, and correlated with
wong2020 fig1c (Pearson on the prepped map, as in `Baseline.scores`). Control: the shipped
11.6 K cascade with **the same ν points removed**, so the holes don't masquerade as a
temperature effect.
```
panel / axis               run          r 6K    r 11.6K   r 11.6K same holes   6K - holes   best shipped
low_res  pinned            eps6 w0.8   -0.038   -0.045        -0.031            -0.006       0.211 (th1.00_w0.9_eps6)
low_res  pinned            eps4 w0.7   -0.023   -0.047        -0.034            +0.011
low_res  nominal 9.5 V/nu  eps6 w0.8   -0.051   -0.058        -0.046            -0.005       0.196
low_res  nominal 9.5 V/nu  eps4 w0.7   -0.027   -0.054        -0.038            +0.011
high_res pinned            eps6 w0.8   +0.022   +0.031        +0.029            -0.007       0.193
high_res pinned            eps4 w0.7   +0.056   -0.003        +0.031            +0.025
high_res nominal           eps6 w0.8   +0.008   +0.013        +0.012            -0.004       0.195
high_res nominal           eps4 w0.7   +0.054   -0.003        +0.027            +0.028
```

**What this tells us.**
- The change from 6 K is −0.007 to +0.028 in r, with mixed sign. Removing the same points from
  the 11.6 K cascade moves r by up to 0.034 on its own, so the "temperature effect" is no bigger
  than the hole artefact. Neither cascade gets near the best shipped match (0.19–0.21).
- Step D's rule (section 7) can't be applied: the shifts above 0.1 sit inside brackets of 0.3–0.4,
  and the gap limit Step B used (0.151) is broken (0.40).
- **Conclusion, scoped:** at the resolution these runs allow, we see **no evidence that thermal
  smearing between 6 K and 11.6 K in the symmetric phase** changes the pinned windows, or brings
  the theory closer to Wong's map. That is weak evidence: only **one** 6 K window is bracketed as
  tightly as at 11.6 K (ε6, k = 0: Δwidth 0.00, Δreset 0.00). Every other 6 K reset straddles a
  missing point (brackets 0.2–0.4), so shifts up to about ±0.15 can be neither confirmed nor
  excluded. Settling it needs the failed fillings re-converged, which section 7's fixed
  `--maxit 200` rule doesn't allow. This says **nothing** about 0.25–0.4 K physics in the ordered
  phase (Oh, Choi, Zhang): IPT has no ordered phase, and 0.25 K is below its frequency step
  (section 2). Logged as **D-038**.

---

## 9. Audit fixes in `realdata.py` (D-039)

| # | Bug | Fix | Effect on numbers |
|---|---|---|---|
| 1 | `_qmc()`: `aw_tot.dat` of QMC #2 has rows 135/136 and 188/189 out of order; `np.unique` sorted ν but not A | `_load_qmc_file()` checks constant ν per row, sorts ν and A together by `argsort(row_nus)` | 7 spectra at \|ν\| ≈ 0.66 were mis-assigned; all lie inside window 0 (0.16–0.86) either way, so **every `qmc_bias()` number is unchanged** |
| 2 | `by_interval()` merged fragments as `max(reset) − min(start)`, counting unpinned gaps | sums fragment widths, records `n_fragments` | `th1.08_w0.7_xi10_eps4` k = 1: 0.50 → 0.40. QMC / IPT twins: unchanged |
| 3a | `eps_bias_lower_bound = +3` (from the argmax eps = 9) while eps = 10 also failed; IPT width(ε) peaks at 9 (0.483), drops at 10 (0.467) | `unachievable_on_grid=True`, `max_ipt_width=0.483`, `eps_at_extreme_width=9`, `censored_at_eps=10`, `monotone_to_edge=False`, bound **None** | eps verdict unchanged (refused: biased) |
| 3b | no direct check of what a grid matcher does to a QMC-like spectrum | `qmc_baseline_check()`: QMC #2 through the kit's `Baseline` | best `th1.04_xi10_eps10` (r 0.689). True-ε twins rank **48th** (1.04) and **55th** (1.06) of 86. Best w0/w1 = 0.8: 0.689 vs 0.9: 0.661 |
| 3c | strain never quantified | `strain_control()` (in `qmc_bias()["strain_control"]`): QMC #3 (0.15 %) − QMC #2, same model, 11.6 K, symmetric | Δwidth −0.35/−0.28/−0.15, Δreset −0.14/−0.08/−0.08: **the same sign and size as IPT's bias** (−0.30/−0.42/−0.35, −0.11/−0.11/−0.10) |
| 4 | `PIN vcnp_tol = 0.5 V` fixed: 0.39 ν on Choi (1.287 V/ν), 0.22 ν on Zhang (2.225), wider than C's free bound (±0.211 ν) | `PIN = dict(dv_rel_tol=0.01, vcnp_tol_nu=0.05)`, `pin_kwargs(panel_meta)` → 0.05 × V/ν per panel | Choi 0.064 V, Zhang 0.111 V, Wong 0.474 V, Oh 0.606 V |
| 5 | `zhang2026/fig1b` leaked `twist_angle_note` ("1.06 ± 0.02 … caption says 1.08") into `pe["panel_meta"]`; non-map panels crashed | `panel_meta` allowlist (`PANEL_META_ALLOW`), `"twist" not in str(...).lower()` asserted; missing `bias/gate/didv` raises `ValueError` and the panel is returned as `refused`; `panel_flags()` flags `field_T ≠ 0` (wong fig3b), < 2 ν span (oh fig1d: 1.65 ν), bias-dependent filling (zhang) | fits that saw zhang's note were not blind |
| 6 | `verdicts()` called θ "supported" when it matched the authors' angle (circular), and wrote "no independent confirmation" on panels that did have an angle and disagreed | `blind_verdicts()` (no access to the angle): ε refused/biased; θ provisional with `kind` = boundary-capped / axis-sensitive / uncalibrated-sigma; w0/w1 refused/uncalibrated. Separate `post_fit_check()`: agrees_within_tol / disagrees / reported_outside_grid / unavailable | section 4's two "supported" are now provisional + `agrees_within_tol`; Oh is `reported_outside_grid` |
| 7 | consistency check: one boolean dominated by refused ε; no intra-device control; `EPS_TOL` unpadded; empty Choi caveats | per-parameter (θ, ε, w0/w1); adds wong low_res vs high_res (same device and figure: Δθ = 0.06 in section 4, from hole-only gate range + e–h asymmetry vs symmetric IPT); `DEVICE_A` uses low_res; `EPS_TOL_PAD = 1.0001` next to `THETA_TOL_PAD = 0.021`; caveats filled for Choi (AB site, WSe2, 0.4 K, graphite gate, lock-in Y), Zhang (±22 mV phonon gap, ν_2d shear) and all (ξ = 10 nm vs ε, exact PH symmetry, strain ≈ IPT bias) | – |

The audit quoted twin ranks 53rd/61st. We get 48th/55th with the kit's f-only candidates, and
49th/53rd with like-for-like A_f + A_c candidates (prototype only, not shipped). Either way, true
ε = 6 sits around the 50th–60th place and ε = 10 wins.

```bash
./.venv/bin/python -m pytest -q tests/test_realdata.py   # 45 passed
./.venv/bin/python -m pytest -q                          # 55 passed
python3 scripts/decisions_gate.py                        # decisions gate: ok (24 entries)
git diff --stat main -- src/ch_team/interfaces.py        # empty
```
The live C-backend table in section 4 predates these fixes (old pins, zhang leak). It needs a
re-run once C's `infer` is on this branch or `main`.

---

## 10. Polish, Task 3 figure and writeup draft

| Change | Where |
|---|---|
| Upgraded Step D moved into the repo; exits with a message when `runs/` is missing | `scripts/check_6k_runs.py` |
| θ is marked `axis-sensitive` only when free and pinned θ differ; full-box `axis_sensitive` is kept on the panel, next to the new `theta_axis_sensitive` | `realdata._fit_panel` |
| `_pack()` keeps `max_p` and `top3` [(cascade, prob)] when the prediction has a posterior | `realdata._pack` |
| `qmc_baseline_check()` also returns `scores` (rank, r, θ, ε, w0/w1 for all 86 candidates) | `realdata.qmc_baseline_check` |
| Plot 1: pinned windows (QMC #2, IPT ε 4–10, QMC #3 strain, 6 K runs with brackets) + Baseline scatter | `scripts/task3_figures.py` → `figures/task3/qmc_solver_strain_temp.png` (gitignored) |
| Task 3 writeup draft: §1–2 complete, §3–5 marked `[pending post-merge C/B run]` | `docs/task3_explore.md` |

```bash
./.venv/bin/python scripts/check_6k_runs.py      # same numbers as section 8
./.venv/bin/python scripts/task3_figures.py      # wrote figures/task3/qmc_solver_strain_temp.png
./.venv/bin/python -m pytest -q                  # 57 passed
python3 scripts/decisions_gate.py                # decisions gate: ok (24 entries)
```

---

## 11. Device A citation, strain guard, temperature scope (16 Dec 2026)

Samuel confirmed the citation that settles the "Device A" question. Oh 2021 Methods
(arXiv:2109.13944): *"Device B is Device A from Ref. 20 [Wong 2020]"*.

| Change | Where |
|---|---|
| `DEVICE_A`: Wong 0.1 % strain (source: Oh 2021, its Device B), `same_stack_as`, new `DEVICE_A_CITATION` | `realdata.py` |
| `CAVEATS["oh2021"]`: the bundled fig1c is Oh Device A (1.13°, 0.4 %), not Wong Device A | `realdata.py` |
| `consistency_check()`: `metadata_note` quotes Oh's Methods; wong-vs-oh pairs relabelled *cross-device*; wong low_res vs high_res is the true intra-device control; returns `device_a_citation` | `realdata.py` |
| New `test_device_a_citation_wong_a_is_oh_b`; cross pair `kind` asserted *cross-device* | `tests/test_realdata.py` |
| §4.1 rewritten (different stacks), §4.2/§4.3 relabelled | `docs/task3_explore.md` |
| §2.1: Călugăru et al. (arXiv:2509.18256) IPT vs QMC μ(ν), up to 10 meV at ν ≈ 0.6–0.9; window/reset bias not quantified there | `docs/task3_explore.md` |
| §2.2: strain guard. 0.15 % strain *narrows* windows (same direction as IPT); strained QMC fits full maps better via ~±10 meV strain-split features; no claim that strain explains wider real windows | `docs/task3_explore.md` |
| §2.4: temperature synthesis. IPT barely moves between 11.6 and 6 K; real maps fit worse as T drops (2–20 K); the missing piece is the 5.8 K QMC ordered phase; no claim that 11.6 K is optimal on Choi | `docs/task3_explore.md` |

The §2.2 full-map correlation and the §2.4 cross-dataset temperature trend are Samuel's checks.
They are marked in the writeup as not re-computed on this branch.

---

## 12. Off-grid parameters and 11.6 K sweeps at 1.12–1.16° (16 Dec 2026, D-040)

**Parameters.** `vendor/tbg-ipt` has no Călugăru table, only references to it. The arXiv e-print
of 2303.03429 ships the tables as `tables_for_arxiv_2.pdf` (92 pages, two per angle, θ =
0.70–1.60° in 0.02° steps), so 1.12/1.14/1.16° are table nodes and need no interpolation. All
downloads stay in `/tmp/calugaru2023/`. `pypdf` lives in a throwaway `/tmp` venv, not in `.venv`.

```bash
curl -sSL -o /tmp/calugaru2023/eprint.bin https://arxiv.org/e-print/2303.03429
tar -xzf /tmp/calugaru2023/eprint.bin -C /tmp/calugaru2023/src
/tmp/calugaru_venv/bin/python -I scripts/build_offgrid_params.py extract \
    /tmp/calugaru2023/src/tables_for_arxiv_2.pdf --out /tmp/calugaru2023/rows_w0.8_xi10.json
# extracted 46 angles (0.70..1.60)   <- caption θ == page-index θ on every pair
./.venv/bin/python scripts/build_offgrid_params.py build /tmp/calugaru2023/rows_w0.8_xi10.json \
    --theta 1.12 1.14 1.16 --eps 6 8 --outdir runs
#   th1.06_xi10_eps6: 16 thf values, max |diff| = 0.000e+00; 25 other values, max |diff| = 0.000e+00 -> PASS
#   th1.10_xi10_eps6: 16 thf values, max |diff| = 0.000e+00; 25 other values, max |diff| = 0.000e+00 -> PASS
```
The shipped ε = 8 files (`th1.06/th1.10_xi10_eps8`) also reproduce with max |diff| = 0.

| θ | ε | GAMMA | M | VSTAR | VSTARP | VSTARPP | LAM_AM | U | U2 | W1 | W3 | J | KDH | V | WAV |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.12 | 6 | −35.019 | −4.843 | −4505 | 1686 | −24.5 | 0.351 | 59.04 | 2.68 | 50.87 | 55.70 | 18.15 | 4.54 | 54.987 | 53.285 |
| 1.12 | 8 | | | | | | | 44.28 | 2.01 | 38.153 | 41.775 | 13.613 | 3.405 | 41.240 | 39.964 |
| 1.14 | 6 | −38.037 | −7.422 | −4554 | 1702 | −21.7 | 0.353 | 59.47 | 2.83 | 52.90 | 57.40 | 18.67 | 4.45 | 56.968 | 55.150 |
| 1.14 | 8 | | | | | | | 44.603 | 2.123 | 39.675 | 43.05 | 14.003 | 3.338 | 42.726 | 41.363 |
| 1.16 | 6 | −41.087 | −10.054 | −4599 | 1717 | −18.8 | 0.355 | 59.90 | 2.99 | 54.96 | 59.15 | 19.18 | 4.37 | 58.985 | 57.055 |
| 1.16 | 8 | | | | | | | 44.925 | 2.243 | 41.22 | 44.363 | 14.385 | 3.278 | 44.238 | 42.791 |

(ε = 8 rows share the single-particle values of ε = 6. XI = 100 Å throughout.)

**Smoke test** (θ 1.12°, ε 6, ν = 0.5, 11.6 K, `--maxit 200`): converged in 78 iterations, 10.3 s
wall (M1, `IPT_NPROC=8`); file records `T = 11.6`, `terms = [lmf]`, `THETA = 1.12`.

**Sweeps.** Settings copied from `tbg-ipt/scripts/grid_2026-12-11.sh` (`IPT_TERMS=lmf`, T = 11.6,
ν 0..4.0 step 0.1, ±300 meV default window, `--maxit 200`, then `src/fill.py` per folder). Queue
script `runs/offgrid_11p6K.sh` (gitignored), priority th1.12_eps6 → th1.14_eps6 → th1.12_eps8 →
th1.14_eps8 → th1.16_eps6 → th1.16_eps8:
```bash
nohup caffeinate -i runs/offgrid_11p6K.sh > runs/offgrid_11p6K.log 2>&1 &
# caffeinate PID 77748, bash PID 77746; first 8 fillings of th1.12_eps6 converged, 0 NOT conv
grep -E "^===|NOT conv|filled|still" runs/offgrid_11p6K.log    # progress
```
The first queue died on a full disk at th1.14_eps6 ν 0.6 (`ENOSPC`, 13:21). `runs/offgrid_11p6K_resume.sh`
re-ran the remaining five with a 2 GB free-space guard; the queue finished at 15:29. Results in section 13.
No 2 K runs (D-040 (4)).


---

## 13. Off-grid results, merge of C + B, live Task 3 (16 Dec 2026, D-041)

**Sweeps.** 245 files, none corrupt. `fill.py` did not resolve ν = 1.70 at θ 1.14 and 1.16, ε 6
("still not converged"). Every cascade has max Δν ≤ 0.20 and reaches ν ≥ 3.6. Per-cascade table:
task3_explore §6.

```bash
mkdir -p runs/offgrid_stage runs/offgrid_hf
for t in 1.12 1.14 1.16; do for e in 6 8; do
  ln -s "$PWD/runs/th${t}_eps${e}_T11.6" "runs/offgrid_stage/th${t}_xi10_eps${e}"; done; done
# export_hf.export_grid(Path("runs/offgrid_stage"), Path("runs/offgrid_hf"))  -> "theory/ipt: 6 cascades"
```
Cross-machine diff vs Sam's th1.12_xi10_eps8.npz (copied to its own `/tmp` dir, loaded with
`allow_pickle=False`):
- `params_json` is the same JSON (trailing newline only), with the same 40 ν points.
- ΔA_f is 70.7 % of peak at ν = 1.70; ν = 3.90 differs too.
- The other 38 points agree to ≤ 0.10 %.
- `pinned_windows` (4 meV) are identical.

**Merge.** `git merge origin/main` (C + B, 30 commits) was clean, with no conflicts. `origin/main`
stopped at D-020 then, so D's entries kept their numbers at that merge (gate G1 green). They
became D-036..D-041 later, when PR #7 merged first (section 14).

**realdata contract (D-041).**
- `_run_backend` prefers `infer_diagnostics`, then `infer`, then `predict`.
- `_pack` keeps `r_star`, `at_bound` and `kept_frac`.
- `NoFitError` per mode → panel `status = "unfit"` with the reason.
- New tests: `test_infer_diagnostics_preferred_and_r_star_at_bound_packed`,
  `test_infer_only_backend_has_no_diagnostics_keys`, `test_nofit_error_gives_clean_unfit_status`,
  `test_nofit_in_one_mode_keeps_the_other`, `test_other_errors_still_raise`,
  `test_consistency_pair_with_unfit_panel_is_pending`.

**Live Task 3.**
```bash
./.venv/bin/python scripts/task3_live.py      # 93 s on M1 -> docs/d_task3_live.json (deterministic: 2 runs identical)
./.venv/bin/python scripts/task3_figures.py   # Plots 1-3; Plots 2-3 read the JSON, off-grid overlay needs runs/
```
Headline numbers (all in task3_explore §§3–6):
- Pinned fits:
  - Wong low (1.06, 4, 0.7) r* 0.198
  - Wong high (1.00, 4, 0.8) r* 0.287
  - Oh (1.08, 8, 0.7) r* 0.319
  - Choi (1.06, 9, 0.7) r* 0.425
  - Zhang (1.00, 4, 0.7) r* 0.142
  - oh2021/fig1d is `unfit` (NoFitError)
- Intra-device Wong Δθ = 0.06°. QMC #2 through C's matcher → (1.02, 9–10, 0.9).
- Oh on 92 cascades → th1.16_xi10_eps8 (edge, Δr* +0.003); 1.12 gets no weight; without 1.16 →
  back to th1.08_w0.7_eps8.
- Wording fix requested: section 7's opener now reads "For a fresh session".

**Fix pass (same day).**
- Merged `origin/main` again (PR #5: `docs/c_b_box_ablation.csv`, B-21..B-23). It was clean, and
  every count in Michael's J1 paragraph re-checks against the three C CSVs:
  - 5/5 and 3/5 (energy bands); 4/5 (±22 mV); 8/10 (strained QMC)
  - 0/6 (hide windows); window control pools 1.04–1.82×
  - 2/12 reset/far flips, both Wong high-res, where a same-E control also flips (1/5)
- task3_explore §5.1 now opens with that paragraph, and the γ_tip / c_nl wording is corrected. §6
  gets the 92-library at_bound values and Oh's free r* drop (0.366 → 0.360). Plots 2 and 3 are
  embedded.
- Plot 3 draws the Oh 86 → 92 overlay from the JSON (no `runs/` needed) and adds a 4th bar
  (Wong low vs Oh on 92 cascades, 0.10° > 0.08° rule).
- Plot 2 shows the window Δ on both axis choices.
- `fit_experiment` returns `partial` for mixed fitted + refused/unfit panels
  (`test_mixed_fitted_and_unfit_panels_give_partial`).
- Corrected: Wong low_res on fitted axes has two windows, 3.1 and 2.5 ν wide (median 2.8), not
  "one spans 2.8 ν".

## 14. Final merge of `origin/main` (PR #7) and renumbering (16 Dec 2026)

**Merge.** PR #7 (`a/axis-fit`, D-021..D-035) reached `main` first, so `git merge origin/main`
conflicted in `docs/decisions.md`. Resolution: Sam's D-021..D-035 kept byte-identical (the first
766 lines match `origin/main`), followed by D's six entries renumbered in order:
D-021 → D-036, D-022 → D-037, D-023 → D-038, D-024 → D-039, D-025 → D-040, D-026 → D-041.
Cross-references to D's entries were updated only in D's files (`realdata.py`, `test_realdata.py`,
`task3_explore.md`, this worklog, `check_6k_runs.py`, `task3_live.py`) and inside D-036..D-041.
Historical mentions of the original numbers (sections 1 and 13) say so explicitly.

**Entry 43 folded in.** task3_explore §6 and D-041 now state the pre-registered cross-machine
verdict as **PARTIAL** (38/40 fillings within ≤ 0.1 %; 2 reset-edge points differ) and cite Sam's
same-machine re-runs of ν = 1.70 (84 % and 11 % of peak from his original), which make the outlier
solver multistability, not machine dependence. §6 adopts Sam's Oh summary: matching does not
localise Oh A; independent θ must come from gate calibration.

## 15. Task 3 polish (17 Dec 2026, branch `d/task3-polish`)

Added an executive summary and verdict table at the top of `task3_explore.md`; committed the three
Task 3 figures under `docs/figures/task3/` so the image links work on GitHub; folded in A's log
entries 46–55 (originally 46–50, updated after merging `origin/main` / PR #18), B-29 and a pointer
to D-042; added the summary above.

Merged `origin/main` (`9b90412`, including PR #18): kept `main`'s `(A, 17 Dec)` entries 47–55 text
in §3.3 and §7 (retaining the note in §7 that low `r*` alone proves nothing), updated the executive
summary bullet and the `ε` and `w0/w1` rows of the top verdict table to match §2.6 and §5.3, and
generated + copied `a_strain_signature.png` into `docs/figures/` so all four Task 3 plots render on
GitHub.

```bash
.venv/bin/python scripts/a_figure_strain.py   # wrote figures/a_strain_signature.png (121K)
.venv/bin/python scripts/decisions_gate.py    # decisions gate: ok (42 entries)
.venv/bin/python scripts/log_gate.py          # log gate: ok (55 entries)
```

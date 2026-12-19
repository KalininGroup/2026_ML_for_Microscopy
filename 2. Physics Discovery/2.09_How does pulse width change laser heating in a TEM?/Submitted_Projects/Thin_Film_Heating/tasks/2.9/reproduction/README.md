# 2.9 · Laser pulse heating in TEM

In the v4 radial finite-volume simulation of MoSe₂ at 9.2 mW (500 prior draws, 200 hidden same-model cases, seed `290417`), paired end-of-pulse hole-mean temperature differences (`300 us` minus `10 ms`) have an unweighted median of **-251.84 K** (90% interval `[-699.77, -71.03]` K, width **628.74 K**) and a CW-weighted median of **-123.78 K** (90% interval `[-351.06, -52.67]` K, ESS `96.81`). Of three assumed synthetic observations tested against local targets (85–95% nominal 90% coverage and `>= 10%` median interval narrowing), only **power at an assumed 500 K transition (8% error)** met both criteria (**88.0%** coverage, **31.3%** narrowing to 431.74 K); a five-point temperature trace (20 K noise) failed coverage (**49.0%**, 84.5% narrowing), and absorbed power (10% error) failed narrowing (**8.2%**, 88.0% coverage). The default coated-pulse slope (**105.91 K/mW**) exceeds the bare 77 K CW comparison (**16.86 K/mW**) by 6.28×; **0/12** in-stated-range single-factor or multi-factor scenarios reach within 20% of the CW target, and the independent BDF time-step check matches the exponential propagator to **6.78e-6 K** across 301 saved time steps.

## Offline verification (stdlib only, no organizer starter required)

Requires Python 3.10 or later and no third-party packages. Works from any working directory and rejects file tampering even with `python3 -O`:

```sh
python3 -B replay.py
python3 -OB replay.py
```

This verifies the SHA-256 digests of the five compact evidence tables (`evidence_paired_summary.csv`, `evidence_measurement_design.csv`, `evidence_sensitivity.csv`, `evidence_bdf_trajectory.csv`, `evidence_earlier_fit.csv`) and all nine standalone v4 solver files under `solver/`, then recomputes interval widths, pulse energies, measurement-design pass/fail verdicts, in-range vs out-of-range CW sensitivity gaps, the 301-step (903-pair) BDF maximum discrepancy, and separate unpooled earlier-fit summary bounds directly from the saved rows.

## Deeper rerun from scratch

### v4 simulation workflow (fully self-contained, no private inputs)

The v4 solver missing from repository `main` (`4c8fc35`) is included cleanly under `solver/` (`inputs.csv`, `requirements.txt`, `v4/heat2.py`, `v4/draws.py`, `v4/sensitivity.py`, `v4/bdf_check.py`, `v4/test_heat2.py`, `v4/dashboard.py`, `v4/run_all.sh`). `regions-unverified.py` (unverified movie frame 78 power mapping) and the generated `dashboard.html` are intentionally excluded.

- Dependencies: Python 3.10+ (tested with 3.12), `numpy`, `scipy`, `matplotlib`, `pytest` (see `solver/requirements.txt`).
- Inputs: the seven scalar physical/assumption ranges in `solver/inputs.csv` (no organizer images, movies, or starter tables needed for v4).

Run in a fresh copy outside Git (the scripts write `draws.json`, `sensitivity.json`, `bdf_check.json`, `pulse_curves.png`, and `dashboard.html` in `v4/`):

```sh
work=$(mktemp -d)
cp -R solver "$work/solver"
cd "$work/solver/v4"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B bdf_check.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B sensitivity.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B draws.py
```

Or run the complete v4 pipeline (including optional offline slider dashboard generation) with `uv`:

```sh
work=$(mktemp -d)
cp -R solver "$work/solver"
bash "$work/solver/v4/run_all.sh"
```

### Separate earlier CW-fitted model (pinned on `main` `4c8fc35`)

The earlier 4,000-draw CW-fitted model (`evidence_earlier_fit.csv`) is NOT pooled with v4. Its exact solver (`SHA-256 9173009e1db80bceb68660c6aa022deeda42405f77d1f830bc518cb493fe6dc5`) already lives on repository `main` at `4c8fc35:tasks/2.9/solutions/frane/heat.py`. To rerun that earlier fit in isolation, obtain the [MIC 3](https://kaliningroup.github.io/mic_hackathon_3/) task 2.9 organizer starter containing `published-exposure-metadata.csv` and `figure-s10-cw-mose2-eels.csv`, extract the pinned solver, and run:

```sh
scratch=$(mktemp -d)
git -C /path/to/microscopy-repo archive 4c8fc35 tasks/2.9/solutions/frane/heat.py | tar -xf - -C "$scratch"
python3 -B "$scratch/tasks/2.9/solutions/frane/heat.py" \
  --starter /path/to/authorized/starter \
  --out "$scratch/out" --power 9.2 --widths 10 0.3
```

## Immutable original sources and SHA-256

All packaged evidence rows and v4 solver files are projected or copied verbatim from immutable sources (`main` `4c8fc35` and the local archive `finish-frane/physics/2.9`):

| Source (relative / logical origin) | SHA-256 | Role |
|---|---|---|
| `2.9/code/inputs.csv` | `59e22358c9d65040f3b2f610d8cca9cde36bd8e0edb2fabb3d9c8981943f3b43` | Seven scalar model ranges (verbatim in `solver/`) |
| `2.9/code/requirements.txt` | `b5d7d32dbb9df1b801abc1070caf6870a54af542248e03991107040e13a81dd6` | Dependency list (verbatim in `solver/`) |
| `2.9/code/v4/heat2.py` | `396533233dd59364f106d5de4d40144efc6879ea9f2a6607072d76f6130a7226` | Radial finite-volume solver (verbatim in `solver/v4/`) |
| `2.9/code/v4/draws.py` | `eac6aeccc9141004fa024b9abd52afd5b48878e8924315944e324b20e44173d1` | 500-draw paired & 200-draw design runner (verbatim in `solver/v4/`) |
| `2.9/code/v4/sensitivity.py` | `045492aa90dfab9e047c38f418de704d032ed27a9342b4335dc79aad5dc9f046` | One-factor & paired slope sensitivity runner (verbatim in `solver/v4/`) |
| `2.9/code/v4/bdf_check.py` | `2f9406121556af53ee56b68d5f1e92ec5eb5d2a2f15c8a273c7a1c4add8b42c8` | Independent BDF time-step check (verbatim in `solver/v4/`) |
| `2.9/code/v4/test_heat2.py` | `a9f9edf4c5bffda5b6e4458319f6b612c3f1328adcb2563a64968b49ef2e4e65` | Unit tests for `heat2.py` (verbatim in `solver/v4/`) |
| `2.9/code/v4/dashboard.py` | `4cf633e876eef477f8f5fd5e3de8e03b69a790ba6cca3db10b8a8256510d5f32` | Offline slider generator (verbatim in `solver/v4/`) |
| `2.9/code/v4/run_all.sh` | `46a663e5534e41c4125f1a0028afa959d54a6052df2ab9d1f2c6280c91002d72` | End-to-end v4 runner (verbatim in `solver/v4/`) |
| `2.9/code/v4/draws.json` | `6955e94f60a428debd43e0b6c3da046c7b258ebacd9ea4fd4daab07c3f247848` | Saved v4 paired & design output (projected to CSVs) |
| `2.9/code/v4/sensitivity.json` | `bab219c31b9907bca1b3007fda6c7d02d894d9742b773488555201550ae5b47f` | Saved v4 sensitivity output (projected to `evidence_sensitivity.csv`) |
| `2.9/code/v4/bdf_check.json` | `fabdd09c4e6ba5906fa0c66fbf1206dfc5ff552f7b832936c08c16819bd2da6d` | Saved 301-step BDF check (projected to `evidence_bdf_trajectory.csv`) |
| `2.9/code/earlier/summary.json` | `f3c526b2ea1d871fa040d4cf15647997b6a925d431ac571ee5a06c02b8954cdc` | Separate earlier CW-fitted summary (projected to `evidence_earlier_fit.csv`) |
| `4c8fc35:tasks/2.9/solutions/frane/heat.py` | `9173009e1db80bceb68660c6aa022deeda42405f77d1f830bc518cb493fe6dc5` | Pinned earlier-fit solver on `main` (extract via `git archive`) |

## Verification scope and limitations

- Offline replay verifies integrity and exact arithmetic against the saved v4 draws, measurement-design, sensitivity, 301-step BDF trajectory, and separate earlier-fit rows without requiring third-party libraries or organizer data.
- All v4 results are same-model simulations with no physical measurement of a transition, damage threshold, or transient film temperature.
- Shortening the pulse at fixed 9.2 mW power cuts incident energy by 33.3× (2.76 vs 92.0 uJ); an equal-energy control is missing.
- Absolute temperatures remain unresolved (default coated pulse 105.91 K/mW vs bare 77 K CW 16.86 K/mW; unweighted endpoints 929–4079 K).
- Model simplifications: shared film/membrane temperature, circular geometry, fixed linear properties, linearized radiation, no separate WSex layer or vertical interface resistance, and power likelihoods without draw-dependent scale normalization.
- BDF verification (`6.78e-6 K`) checks time-stepping on the same equations only; the planned explicit RK4 comparison is absent.
- `regions-unverified.py` is excluded pending frame-78 power verification and rights review.

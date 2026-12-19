# Controlled GP + QC improvement tests

**Decision.** Keep the published GP + QC.

## Development

- QC selected by the panel: `previous`.
- Opening + switching center passed on the fixed trajectory: no.
- Opening + switching center exceeded the opening loss margin on the fixed trajectory.
- Selected acquisition policy: `diversity`.

### Quality control

| Variant | Drift accepted at 1.7 µm | Largest loss of uniform-sample retention | Eligible |
|---|---:|---:|---|
| previous | 68.2% | 0.0 pp | No |
| drift-aware | 20.9% | 24.6 pp | No |
| voltage | 77.9% | 1.6 pp | No |
| closure | 71.5% | 0.4 pp | No |
| cycle_residual | 77.5% | 0.8 pp | No |

### Discovery with fixed trajectories and active acquisition

| Stage | Policy | Opening AUC | Switching-center AUC | Accepted artifacts per episode |
|---|---|---:|---:|---:|
| novelty-fixed | combined | 0.2131 | 0.0188 | 0.73 |
| novelty-fixed | opening | 0.2456 | 0.0000 | 0.73 |
| acquisition | both | 0.2382 | 0.0000 | 0.98 |
| acquisition | diversity | 0.2532 | 0.0000 | 0.60 |
| acquisition | gp | 0.2456 | 0.0000 | 0.73 |
| acquisition | maximin | 0.1835 | 0.0000 | 1.03 |
| acquisition | quality_weighted | 0.2191 | 0.0000 | 0.80 |
| acquisition | ungated | 0.2742 | 0.0000 | 17.10 |

## Paired confirmation under mixed faults

Comparison of `confirmed_candidate` with `published_gp_qc`. The interval resamples the same seeds across the maps.

| Metric | Mean difference | 95% CI |
|---|---:|---:|
| Opening AUC | +0.0026 | [-0.0257, +0.0302] |
| Switching-center AUC | -0.0009 | [-0.0027, +0.0000] |
| Fraction discovered at 200 calls | +0.0155 | [-0.0476, +0.0802] |
| Accepted artifacts per episode | -0.1167 | [-0.3833, +0.1500] |

Confirmation uses new seeds on the same PTO recordings. The quick profile checks execution.

## Transfer and processing

PZT transfer: 40 paired cases in `external/`. Calibration uses the PTO maps only.

| PZT under mixed faults | Opening AUC | Switching-center AUC | Accepted artifacts per episode |
|---|---:|---:|---:|
| confirmed_candidate | 0.2153 | 0.0000 | 9.65 |
| maximin | 0.1958 | 0.0000 | 9.35 |
| published_gp_qc | 0.1589 | 0.0000 | 10.00 |
| ungated | 0.2019 | 0.0000 | 20.40 |

| Replay processing | Median (ms) | P95 (ms) |
|---|---:|---:|
| confirmed_candidate | 2.47 | 3.67 |
| published_gp_qc | 2.43 | 3.66 |

Processing time excludes spectroscopy and model fitting.

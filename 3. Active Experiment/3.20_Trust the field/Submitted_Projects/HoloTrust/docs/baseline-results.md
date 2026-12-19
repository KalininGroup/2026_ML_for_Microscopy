# Baseline results

## Synthetic scenes

Reproduce these results with:

```bash
python -m holo_challenge.demo --split validation --output results/demo
```

The six validation scenes include weak and missing fringes. The error tolerance is 0.03 rad, and frame counts include both object and reference acquisitions.

| Policy | Accepted scenes | Mean frames | Accepted-case MAE (rad) | Wrong accepts / all scenes |
|---|---:|---:|---:|---:|
| Fixed 4 pairs | 6/6 | 8.0 | 0.10255 | 3/6 |
| Fixed 16 pairs | 6/6 | 32.0 | 0.06792 | 3/6 |
| Quality gate | 1/6 | 21.3 | 0.00537 | 0/6 |

The quality gate's low accepted-case error comes with low coverage: it accepts only one scene. Compare error, coverage and cost together. All three policies' intervals cover the scalar truth in these six examples; this small sample does not establish interval calibration.

Use `--split validation` while developing. Once your choices are fixed, evaluate with `--split test` and report every scene. The CSV contains per-scene measurements; JSON contains policy summaries and replay decisions. See [the evaluation protocol](evaluation.md) for definitions.

## Public vacuum pair

Enable `RUN_PUBLIC = True` in the notebook to reconstruct the Counting-dose10, exposure-1.0 object/reference pair. The starter finds a reference FFT sideband at **(-73, 14)** bins and uses an aperture radius of **12** bins. The minimum object/reference visibility diagnostic is approximately **0.501**, and the reconstructed phase has spatial standard deviation **0.0433 rad**.

Inspect the marked sideband and window-edge effects in the figure. Spatial phase variation is not a repeated-frame uncertainty estimate. These exposure-labelled pairs support reconstruction comparisons; use independent repeated acquisitions for sequential uncertainty analysis. Dataset contents, checksums and citations are in [the data guide](../data/README.md).

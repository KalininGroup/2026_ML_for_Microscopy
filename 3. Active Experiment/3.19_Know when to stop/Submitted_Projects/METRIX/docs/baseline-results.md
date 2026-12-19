# Baseline results — METRIX starter controls

**dFRYX LAB · METRIX · Challenge 3.19 Know When to Stop.** These frozen controls use the public HCCI subset: 12 regions from three specimens, with common 1024 × 1024 crops. They are reference points for the METRIX v1 method in [`METRIX-v1-results.md`](METRIX-v1-results.md).

## Reproduce the comparison

```bash
python scripts/download_data.py
python scripts/run_baseline.py --data data/processed --output results/public --abstain
python scripts/run_baseline.py --data data/processed --output results/public_otsu --method otsu --abstain
```

Defaults are a 0.5 upgrade fraction, 5 percentage-point error tolerance and random seed 17. Results average regions within each specimen, then average the three held-out specimens. All entries below have full accepted coverage.

| Policy | Fitted-threshold fraction MAE (pp) | Otsu fraction MAE (pp) |
|---|---:|---:|
| Training mean | 14.26 | 14.26 |
| Always low | 20.06 | 15.67 |
| Always high (low plus high charged) | 20.97 | 14.41 |
| Random upgrade, seed 17 | 19.48 | 14.43 |
| Quality gate | 22.35 | 15.09 |

The quality gate does not beat random upgrades, and the training mean beats all image-based controls here. Better segmentation and confidence estimates are useful starting points. Compare random upgrades across several seeds when reporting your own results.

With fitted thresholds, three low-dwell measurements meet the tolerance, and two failed low-dwell measurements become acceptable with high dwell. An extra image helps some regions but does not consistently reduce error.

## Abstention

With optional abstention, fitted mode accepts 1/12 regions, with conditional MAE 50.90 pp; Otsu mode accepts 4/12, with conditional MAE 35.33 pp. The starter risk score fails to identify reliable predictions across specimens. Report accepted coverage alongside conditional error so that rejecting most cases cannot conceal poor performance.

See [evaluation](evaluation.md) for specimen splits, scoring and acquisition costs, and [the data guide](../data/README.md) for annotation limits.

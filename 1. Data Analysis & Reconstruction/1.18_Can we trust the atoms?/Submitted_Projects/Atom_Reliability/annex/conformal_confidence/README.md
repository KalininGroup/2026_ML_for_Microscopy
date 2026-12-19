# Annex: conformal risk control for the image confidence

A separate line of work by Oscar Contreras Carrasco (team Tilcayos). It is **not part of the frozen method** in the repository root; it is kept here as a complementary result.

## Idea
Instead of an empirical reliability score alone, calibrate the `image_confidence` with **conformal risk control** (selective prediction): choose a threshold such that

```
P(image fails | accepted) <= alpha   with probability >= 1 - delta
```

on a calibration set (exact Clopper–Pearson bound plus a Bonferroni correction over the threshold sweep). A failed image is one with image F1 < 0.8, as in the challenge's `evaluation.md`.

## Pipeline
1. **Image features without ground truth** (`src/confstem/features.py`): noise level (MAD of the high-pass), horizontal noise correlation, peak contrast, detection density, and a **panel of views** (`views.py`): smoothing ladder, noise perturbations at the estimated level and sub-pixel shifts, measuring how each column persists and drifts with the same frozen finder.
2. **L2 logistic regression** (`pipeline.py`, SciPy only), fitted on synthetic `ladder` scenes, with splits grouped by scene.
3. **Conformal calibration** on a calibration split (`conformal.py`).
4. **Evaluation**: AUROC, risk–coverage curve, comparison with the official confidence.

## Results reported by the author (16 Dec 2026)
These apply to the **official Gaussian baseline finder**, not to AtomDuo.

| Synthetic `ladder` test | AUROC | Risk at 25 % coverage | 50 % | 75 % |
|---|---:|---:|---:|---:|
| Conformal confidence | 0.984 | 0.2 % | 0.3 % | 5.6 % |
| Official confidence | 0.611 | 19.1 % | 20.8 % | 23.4 % |

| Requested alpha | Accepted | Empirical risk | Guaranteed bound |
|---:|---:|---:|---:|
| 0.10 | 74 % | 4.2 % | 7.7 % |
| 0.20 | 81 % | 10.8 % | 15.3 % |
| 0.30 | 96 % | 24.3 % | 29.6 % |

Caveats stated by the author: the guarantees hold on the synthetic calibration distribution; on experimental images only the **ranking** carries over, not the numeric threshold; the 10 experimental images contain no failed image, so the ranking cannot be validated there. This line was evaluated on the synthetic test split and the 10 experimental images (inference only) before the main method was frozen; see `WRITEUP.md`, section 12, in the repository root.

**Possible next step:** apply the same risk control to AtomDuo's image confidence, to turn its ranking into a guaranteed failure rate on synthetic data.

## Use
```bash
pip install -e ".[dev]"
pip install https://github.com/DL4EM/michack3-trustworthy-atoms/archive/cd3a2869c19a840492ccdd50ed6e9e414465baf3.zip
pytest -q
confstem run --prepared data/prepared/ladder --out outputs/confstem
confstem predict --config outputs/confstem/config.json --prepared data/prepared/experimental --out outputs/predictions.csv
```

`conformal_report.html` is the author's illustrated report (in Spanish).

## References
- Angelopoulos, A. N. et al. Image-to-image regression with distribution-free uncertainty quantification. [arXiv:2202.05265](https://arxiv.org/abs/2202.05265)
- Clopper, C. J. and Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika* 26(4), 404–413.

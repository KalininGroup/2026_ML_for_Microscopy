# Image-only probe-corrector tuning on the TEM-view digital twin

Dry run, Dec 12, 2026. Solo. Code: `dryrun/ronch_baseline.py`, `dryrun/figs.py`.

## Problem

TEM-view's `corrector-ronch` challenge starts a STEM probe corrector with hidden residual aberrations: defocus C1, two-fold astigmatism A1, coma B2, three-fold A2, spherical C3 and four-fold A3. The knob readings don't show the true optics. The score comes from the largest phase error left inside a 30 mrad cone: 100 at π/4 or less, and 75 or more counts as aligned. On seeds 1–8 every run starts at score 0, with up to 1.6 µm of coma and 1.1 µm of three-fold astigmatism.

## Method

The only input is the Ronchigram of amorphous carbon, the same view an operator tunes by eye. The metric is the mean squared image gradient inside a disc, divided by the squared mean intensity. A flat, featureless center means small aberrations there. Setting the knobs to the exact hidden values gives a metric of 0.0, against 0.14 at the start (diagnostic only, seed 1).

Aberration phase grows as angle^(n+1), so low orders dominate near the center. Following the order operators use, the search tunes C1 and A1 on a 10 mrad disc, adds B2 and A2 on 20 mrad, then all ten knob components on 30 mrad, twice. Each stage runs Powell's method from where the last one stopped. `score()` is read only after the search ends.

## Results

| Seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Score (start 0) | 90 | 74 | 44 | 95 | 41 | 81 | 31 | 0 |
| Phase error (π/4) | 2.00 | 2.66 | 3.70 | 1.65 | 3.83 | 2.36 | 4.26 | 17.27 |

Median score 59, 3 of 8 aligned. Each seed took about 1,900 acquisitions and 2 minutes on a laptop CPU. On the seven seeds that converged, C1 ended within 2.1 nm, A1 within 1.6 nm, coma within 8 nm, and A2 between 2 and 18 nm. Seed 8 stalled with 86 nm of coma and 107 nm of A2.

An earlier version without the growing disc ended with phase errors of 64 to 275 and a score of 0 on seeds 1–2.

## Limits

The twin computes the Ronchigram from the aberration function with no drift or detector noise, and acquisitions are free. On a real corrector, 1,900 acquisitions would take far longer and deposit dose. The metric doesn't separate aberrations, so the search can trade one against another (seed 8). The next step is a measured A2 and B2 estimate from local Ronchigram magnification, in place of a blind search.

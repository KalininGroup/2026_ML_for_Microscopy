Map error after n spectra, relative to always guessing the average. Mean of 10 runs, 10 shared starting points each.

**dipole mode, 0.35-0.55 eV**

| Strategy | n = 20 | n = 30 | n = 40 | n = 70 | Runs better than random at n = 40 | Runs that found the strongest pixel |
|---|---|---|---|---|---|---|
| random | 0.370 | 0.322 | 0.275 | 0.245 | - | 1 of 10 |
| spread | 0.363 | 0.309 | 0.273 | 0.234 | 6 of 10 | 1 of 10 |
| uncertainty | 0.325 | 0.278 | 0.254 | 0.233 | 9 of 10 | 2 of 10 |
| ucb | 0.382 | 0.354 | 0.347 | 0.327 | 0 of 10 | 10 of 10 |

**edge mode, 0.60-0.75 eV**

| Strategy | n = 20 | n = 30 | n = 40 | n = 70 | Runs better than random at n = 40 | Runs that found the strongest pixel |
|---|---|---|---|---|---|---|
| random | 0.534 | 0.484 | 0.425 | 0.375 | - | 0 of 10 |
| spread | 0.569 | 0.435 | 0.398 | 0.360 | 8 of 10 | 2 of 10 |
| uncertainty | 0.474 | 0.417 | 0.398 | 0.345 | 7 of 10 | 2 of 10 |
| ucb | 0.644 | 0.571 | 0.566 | 0.557 | 1 of 10 | 9 of 10 |

**bulk mode, 0.80-1.00 eV**

| Strategy | n = 20 | n = 30 | n = 40 | n = 70 | Runs better than random at n = 40 | Runs that found the strongest pixel |
|---|---|---|---|---|---|---|
| random | 0.938 | 0.882 | 0.834 | 0.797 | - | 0 of 10 |
| spread | 0.916 | 0.864 | 0.828 | 0.782 | 6 of 10 | 0 of 10 |
| uncertainty | 0.931 | 0.905 | 0.871 | 0.823 | 2 of 10 | 0 of 10 |
| ucb | 1.022 | 1.048 | 0.987 | 0.927 | 1 of 10 | 7 of 10 |

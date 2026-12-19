| Region | Specimen | Fast dwell (µs) | Reference (%) | Ours: fast err (pp) | Ours: slow err (pp) | Ours: kept | Ours: risk score (pp) | Starter Otsu: fast err (pp) | Starter Otsu: slow err (pp) | Starter Otsu: kept | Starter Otsu: risk score (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AsCast_Detail_Nital | AsCast | 0.3 | 62.0 | 48.4 | 2.1 | slow | 33.7 | 51.1 | 51.4 | fast | 0.0 |
| AsCast_Detail_Vilella | AsCast | 0.5 | 45.8 | 0.1 | 10.6 | slow | 9.8 | 3.3 | 5.3 | slow | 21.6 |
| AsCast_Overview_Nital | AsCast | 0.3 | 41.1 | 6.7 | 4.6 | fast | 4.8 | 3.3 | 0.7 | slow | 16.2 |
| AsCast_Overview_Vilella | AsCast | 0.5 | 32.5 | 10.1 | 2.9 | fast | 15.0 | 4.0 | 3.7 | fast | 6.0 |
| Q980_0h_WC_Detail_Nital | Q980_0h_WC | 0.3 | 41.7 | 8.2 | 3.0 | fast | 10.0 | 12.1 | 13.6 | fast | 0.8 |
| Q980_0h_WC_Detail_Vilella | Q980_0h_WC | 0.5 | 40.0 | 7.8 | 3.1 | fast | 11.0 | 17.0 | 13.9 | slow | 5.5 |
| Q980_0h_WC_Overview_Nital | Q980_0h_WC | 0.3 | 21.8 | 23.7 | 13.0 | slow | 24.1 | 27.0 | 27.0 | fast | 2.5 |
| Q980_0h_WC_Overview_Vilella | Q980_0h_WC | 0.5 | 26.5 | 1.0 | 2.1 | fast | 8.3 | 19.4 | 19.7 | slow | 2.8 |
| Q980_9h_AC_Detail_Nital | Q980_9h_AC | 0.3 | 27.8 | 1.0 | 4.7 | slow | 22.0 | 5.7 | 2.8 | slow | 22.5 |
| Q980_9h_AC_Detail_Vilella | Q980_9h_AC | 0.5 | 19.3 | 3.8 | 1.4 | slow | 15.7 | 20.6 | 22.1 | fast | 10.5 |
| Q980_9h_AC_Overview_Nital | Q980_9h_AC | 0.3 | 20.9 | 3.1 | 4.1 | slow | 30.5 | 13.1 | 1.9 | fast | 16.6 |
| Q980_9h_AC_Overview_Vilella | Q980_9h_AC | 0.5 | 21.6 | 5.6 | 2.7 | slow | 20.6 | 11.5 | 10.8 | slow | 17.9 |

fast err / slow err: |predicted - reference| carbide fraction, measured on the fast / slow BSE scan.
kept: the answer the smart policy kept (our trust rule, or the starter's quality gate).
risk score: computed from the fast scan without the answers. Starter: its predicted error. Ours: the worry score, max(nudge, disagree) (Alexander's step 8b). – = no risk score.
A confident error is a region with a low risk score but a large real error.
Made by scripts/plots_regions.py. Do not edit by hand; rerun the script.

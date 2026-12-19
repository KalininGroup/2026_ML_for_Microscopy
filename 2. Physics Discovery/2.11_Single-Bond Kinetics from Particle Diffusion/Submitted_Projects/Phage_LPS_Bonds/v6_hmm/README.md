# v6: LPS runs out, and each particle has its own rates

**Main solution.** It starts from v5 and fixes what v5 gets wrong. The fit never reads the true bonds.

## What changes from v5

1. **LPS is used up during the movie:** `kon(t) = kon · c(t)`. The loss of LPS follows the bonds that all the
   particles have held so far. v5 returned an average of the movie; the challenge asks for the value at the start.
2. **Landings also measure c(t).** Fewer phages land when less LPS is left, so their timing enters the fit.
3. **Each particle has its own rates**, with a spread of 20 %, the value given in the statement. This adds no
   free parameters.
4. **The noise term of the step is back.** v5 had dropped it. It matters little in these data.

For each movie, BIC tells whether the loss of LPS is detected. `kon` always comes from the model with c(t).

**One fit gives everything.** The first v6 took the bonds from one fit and the constants from another, because
the per-particle rates left room for only 5 values of the diffusion scale. With 9 values, a single fit gives
both, and the bonds improve.

## Splitting koff and kdig

The fit measures their sum. Only digestion uses up LPS, so the loss of LPS gives an estimate of `kdig`:

- where most replicas of a condition show LPS running out, the share is measured and then pulled halfway
  towards 64 %, the value of v1;
- in the other conditions the share stays at 64 %;
- C04 and C12 have `kdig = 0`, as in v1.

This uses one constant taken from the example movies, so the split is an estimate, not a measurement. In the
examples it does not beat the fixed 64 %, which gives 0.086 for `koff` and 0.030 for `kdig`.

## Results on the example movies

| | v5 | v6, two fits | **v6, one fit** |
|---|---|---|---|
| Bonds, exact | 55.8 % | 55.7 % | **56.5 %** |
| Bonds, mean error | 0.475 | 0.475 | **0.464** |
| `kon`, mean \|log10\| error | 0.022 | **0.015** | 0.016 |
| `koff + kdig` | 0.028 | 0.014 | **0.012** |
| `koff` | **0.087** | 0.092 | 0.090 |
| `kdig` | **0.030** | 0.032 | 0.033 |
| `D_anchor` | 0.006 | **0.005** | **0.005** |
| `kon` ratio C08/C09, expected 6 | 3.1 | **5.9** | 6.4 |

We set the minimum for the single fit before running it: 55.5 % of the bonds. With only three movies, small
differences between columns are not conclusive. The last row uses no answers: each condition enters as the
geometric mean of `kon` over its five replicas of `data/`, as in every table of the repository
(`resultados/resumen_v6.json` stores the same check as a ratio of medians, 6.7). The 6 assumes that the two
conditions differ only in their LPS.

## Limitations

- The examples lose little LPS, so they barely test the main change. The evidence for it is the comparison
  between conditions.
- Where few bonds form, the loss of LPS cannot be measured and the 64 % share stays.
- `N` of the test movies comes from the v1 classifier.

## Files and use

| File | What it does |
|---|---|
| `hmm_v6.py`, `fb_numba.py` | the model, and its compiled inner loop |
| `run_v6.sh` | the whole pipeline on one computer |
| `correr_v6.py` | runs all movies in parallel; can be resumed |
| `evaluar_ejemplos.py` | scores the example movies |
| `clasificar_v6.py` | probability of each condition for the test movies |
| `armar_v6.py` | splits `koff` and `kdig`, scores, runs the checks and writes the submission |
| `resultados/` | answers and raw estimates |
| [`visor/`](visor/) | interactive viewer |

## Rebuild it

```bash
pip install -r v6_hmm/requirements.txt
P1_DATOS=/path/to/Phage_tracking_kinetics_hackaton/public  bash v6_hmm/run_v6.sh
```

`run_v6.sh` runs the four steps above in order and writes the answer to `work/v6/submission/`. It starts from
the v5 estimates in `v5_hmm/resultados/` and the v1 features in `v1_hmm/resultados/`, as the submitted run
did. The 156 movies take about 14 CPU hours: roughly 2 h on 8 cores, 1 h on 16. It can be resumed.

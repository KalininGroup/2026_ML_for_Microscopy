# v2: a diffusion scale for each particle, and an exact fit of the rates

Two corrections to the model of v0. The decisions of v1 stay. Full notes in Spanish:
[`README_es.md`](README_es.md).

1. **Each particle has its own diffusion scale.** The statement says particles differ by about ±20 %. The
   scale is integrated over 9 values and only its spread is fitted. The median spread is 0.17, in line with
   the statement.
2. **The rates maximise the exact likelihood** of `expm(Q·s·dt)`. v0 counted net jumps per frame, missed
   those that cancel out, and gave rates that were too low.

Both are needed: with the fitting step of v0, adding the scale made the bonds worse after refitting.

## Results on the example movies

| | v0 / v1 | **v2** |
|---|---|---|
| Bonds, exact | 48.1 % | **55.0 %** |
| Bonds, mean error | 0.596 | **0.487** |
| `kon`, mean \|log10\| error | 0.141 | **0.024** |
| `koff + kdig` | 0.095 | **0.029** |
| `D_anchor` | 0.046 | **0.018** |

The constants use calibration factors, measured leaving one movie out. All 156 movies converge, in 14
minutes on 76 cores.

## What it gets wrong

- The diffusion law `D_anchor / k` is not exact. Fixed in v5, which also removes the calibration factors.
- LPS is treated as constant during the movie. Fixed in v6.

**About `kon`:** it includes the LPS concentration of the movie. The authors of the dataset confirmed it, so
our values are not divided by `rel_lps_conc`.

## Files and use

| File | What it does |
|---|---|
| `hmm_v2.py` | the model, for one movie |
| `correr_v2.py` | runs all movies in parallel; can be resumed |
| `armar_v2.py` | scores the examples and writes the submission |
| `prueba_sintetica.py` | checks the code on simulated movies |
| `resultados/` | answers and raw estimates |

```bash
python3 -I v2_hmm/correr_v2.py                  # needs the v0 and v1 fits
python3 -I v2_hmm/armar_v2.py --calibrar-fino
```

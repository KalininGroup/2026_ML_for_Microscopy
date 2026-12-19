# v5: the corrected diffusion law

Same model as v2 with a different diffusion law. v3 and v4 were side routes and live in
[`tested_models/`](../tested_models/). Full notes in Spanish: [`README_es.md`](README_es.md).

## Why

Every version so far assumed `D = D_anchor / k`. On stretches where the **true** number of bonds is constant,
`k·D(k)` should then be flat. It rises 14 to 23 % from `k = 1` to `k = 6` in the three example movies. A
constant drag in series fits within 0.4 to 3.0 %:

```
1 / D(k) = k / D_anchor + c
```

The number of parameters is the same as in v2, so the likelihoods can be compared: the new law wins in 6 of
6 example movies. It is an empirical law; we did not derive it.

## Results on the example movies

| | v2, calibrated | **v5, no calibration** |
|---|---|---|
| Bonds, exact | 55.0 % | **55.8 %** |
| Bonds, mean error | 0.487 | **0.475** |
| `kon`, mean \|log10\| error | 0.024 | **0.022** |
| `koff` | 0.102 | **0.087** |
| `kdig` | **0.027** | 0.030 |
| `D_anchor` | 0.018 | **0.006** |

**No calibration factors are needed.** With the new law they come out at 1.05, 1.07 and 0.99, not
distinguishable from 1. The split between `koff` and `kdig` still comes from the example movies, as in v1.

## What it gets wrong

It treats LPS as constant, so `kon` is an average of the movie and not its value at the start. With 6 times
the LPS (C08 against C09), `kon` should be 6 times larger and v5 gives 3.1. v6 fixes this.

## Files and use

| File | What it does |
|---|---|
| `hmm_v5.py` | the new law; the rest is reused from `v2_hmm/` |
| `correr_v5.py` | runs all movies in parallel |
| `probar_emision.py` | compares the two laws on the example movies |
| `resultados/` | answers and raw estimates; v6 starts from them |

```bash
python3 -I v5_hmm/correr_v5.py
python3 -I v2_hmm/armar_v2.py --v2 salidas/v5_completo --entrega submission_v5 --sin-calibrar --calibrar-fino
```

The law itself is measured by [`summary/scripts/check_diffusion_law.py`](../summary/scripts/check_diffusion_law.py).

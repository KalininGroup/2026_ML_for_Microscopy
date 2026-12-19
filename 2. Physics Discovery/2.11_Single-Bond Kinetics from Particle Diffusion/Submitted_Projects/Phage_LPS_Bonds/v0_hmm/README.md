# v0: the first hidden Markov model

Each movie gets its own model, fitted only to its tracks. Full notes in Spanish: [`README_es.md`](README_es.md).

- **Hidden state:** number of bonds `k`, from 1 to `N`. At `k = 0` the particle leaves and the track ends.
- **Transitions:** gain at `kon·c·(N − k)`, loss at `(koff + kdig)·k`, with the exact matrix `expm(Q·s·dt)`
  over `s` frames, so missing frames need no interpolation.
- **Observation:** the step between frames, Gaussian with variance `2·D_anchor·s·dt/k + off`.
- **Leaving is data:** a track that ends before the movie does tells us the last bond was lost.
- **Fit:** Baum–Welch, without reading the true bonds. The answer at each position is the posterior median.

## Results on the example movies

| Bonds, exact | Bonds, mean error | `kon` | `koff` | `kdig` | `D_anchor` |
|---|---|---|---|---|---|
| 48.1 % | 0.596 | 0.141 | 0.290 | 0.707 | 0.046 |

Constants: mean \|log10\| error, with calibration factors measured leaving one movie out.

## What it gets wrong

- All particles share the same diffusion. Fixed in v2.
- Counting net jumps per frame makes the rates too low, so they need large calibration factors (1.58 for
  `kon`). Fixed in v2.
- A single share splits `koff` and `kdig` in every movie, and every test movie is given `N = 6`. Fixed in v1.
- LPS is treated as constant during the movie. Fixed in v6.

## Files and use

| File | What it does |
|---|---|
| `hmm_pelicula.py` | fits one movie |
| `correr.py` | runs many movies in parallel; can be resumed |
| `armar_v0.py` | scores the examples and writes the submission |
| `resultados/` | answers and raw estimates |

```bash
export P1_DATOS=/path/to/public
python3 v0_hmm/correr.py data --procs 14
python3 v0_hmm/correr.py test --procs 14 --N-test 6
python3 v0_hmm/armar_v0.py
```
